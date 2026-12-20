"""BF16-native encoder kernels (choice vision.bf16): BF16 activations straight into BF16 WMMA against the projector's BF16
weights, so no row-scale pass and no weight conversion, and a flash attention over the fused f16 q|k|v rows.

- norm_bf16: LayerNorm of f32 rows into BF16 rows (gen_vision.norm's arithmetic, a BF16 store).
- bgemm: Y (+)= epi(A . W^T + bias), A BF16 [rows, K], W BF16 [N, KW] as stored; BM x 128 tiles (BM 64 / 128 / 256), 8 waves
  in a 4 x 2 grid, a K step of 64 staged in workgroup memory with the next step's loads in registers; the bias, GELU and the
  residual add in the epilogue; output f32 (store or add), BF16 or F16. Several weight tensors of N rows each stack along
  the output (the fused q|k|v projection): a 128-column tile reads the one its column origin falls in.
- fa: non-causal flash attention over minicpmv4_7's tiles (gen_vision.mcv_attention's segments), the transposed form of
  gen_flash2 (S^T = K Q^T: each lane's column is one query, softmax in lane plus one xor-16 shuffle, O^T += V^T P^T).
  A wave owns 16 queries, a workgroup QW queries of one tile and one head; K and V^T blocks of KB keys pass through workgroup
  memory once per workgroup, the next block's loads in registers. q (pre-scaled), k, v: f16 columns of one [rows, S] buffer;
  the output is BF16 [rows, NH * D].

bgemm and fa append their gfx12 twins K_rdna4 (same launch signature, target(@rdna4)) unless LOOM_RDNA4=0, as gen_vision's
WMMA kernels do (gen_gemm_rdna4.with_twins); the twin is generated, not rewritten: gfx12 operands are vector<8x...> whose
lane l holds k = 8 * (l / 16) + j, and the result holds rows i + 8 * (l / 16), so in fa the S^T result IS the P^T operand
(no shuffles) and an output element i is head dim 16 d + 8 * (l / 16) + i.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)
import gen_vision as G   # noqa: E402
import gen_gemm_rdna4 as _R4   # noqa: E402

MAXROWS = G.MAXROWS
TY = {"f32": ("f32", 4), "bf16": ("bf16", 2), "f16": ("f16", 2)}


def norm_bf16(W, eps):
    """gen_vision.norm(W, 'ln', eps) with the row stored as BF16. Launch (rows, x, w, b, y) over rows."""
    old, src = G.norm(W, "ln", eps)
    name = f"v_norm_ln_bf16_{W}"
    src = src.replace(old, name)
    G_ = W // 32
    a = f'''    %y_view = buffer.view %y[%zero] : buffer -> view<[%rows]x{G_}x32xf32>
    vector.store %r, %y_view[%row, %bl, %c0] : vector<32xf32>, view<[%rows]x{G_}x32xf32>'''
    b = f'''    %rb = vector.fptrunc %r : vector<32xf32> to vector<32xbf16>
    %y_view = buffer.view %y[%zero] : buffer -> view<[%rows]x{G_}x32xbf16>
    vector.store %rb, %y_view[%row, %bl, %c0] : vector<32xbf16>, view<[%rows]x{G_}x32xbf16>'''
    assert src.count(a) == 1
    return name, src.replace(a, b)


EPIS = ("bias", "bias_gelu_tanh", "bias_acc")


def bgemm(K, N, epi, BM=256, out="f32", NP=None, KW=None, nw=1, qscale=None):
    """The kernel (+ its gfx12 twin unless LOOM_RDNA4=0); see _bgemm."""
    name, src = _bgemm(K, N, epi, BM, out, NP, KW, nw, qscale, False)
    if _R4.enabled():
        src = src.rstrip("\n") + "\n\n" + _bgemm(K, N, epi, BM, out, NP, KW, nw, qscale, True)[1]
    return name, src


def _bgemm(K, N, epi, BM, out, NP, KW, nw, qscale, r4):
    """Y[rows, NW] (+)= epi(A[rows, K] . W[N, KW]^T + bias) with NW = nw * NP, A BF16 (row stride K, columns past KW are 0
    when KW < K), each W BF16 [N, KW] (its rows as stored), bias f32 [N]. epi: bias | bias_gelu_tanh | bias_acc (Y f32 +=).
    NP > N: output columns N..NP are exactly 0 (a zero-padded FFN width; weight rows clamped). qscale: the first weight's
    columns (the q projection) times qscale after the bias, as gen_vision.attention scales q. out: f32 | bf16 | f16.
    Launch (rows, x, w_0..w_nw-1, b_0..b_nw-1, y) over (rows, NW); rows a multiple of BM."""
    assert epi in EPIS and BM in (64, 128, 256) and out in TY
    NP = NP or N; KW = KW or K; NW = nw * NP
    assert K % 64 == 0 and NP % 128 == 0 and KW % 16 == 0 and KW >= 32 and KW <= K and N <= NP and (epi != "bias_acc" or out == "f32")
    assert nw == 1 or NP == N
    oty, ob = TY[out]
    RF = BM // 64                    # 16-row A fragments per wave (waves 4 x 2: BM/4 rows x 64 columns)
    WR = BM // 4
    CS = min(32, BM // 4)            # A values per thread per staging pass
    TPR = 64 // CS                   # threads per A row
    RPP = 256 // TPR                 # A rows per pass
    PASSES = BM // RPP
    name = (f"v_bgemm_{epi}_m{BM}_{KW}x{N}" + (f"_k{K}" if K != KW else "") + (f"_n{NP}" if NP != N else "")
            + (f"_w{nw}" if nw > 1 else "") + ("_qs" if qscale else "") + (f"_{out}" if out != "f32" else ""))
    ws = [f"%w{i}" for i in range(nw)]; bs = [f"%b{i}" for i in range(nw)]
    kn = name + "_rdna4" if r4 else name
    FT = "vector<8xbf16>" if r4 else "vector<16xbf16>"   # WMMA operand fragment
    L = [f'''kernel.def {"target(@rdna4) " if r4 else ""}export("{kn}") @{kn}(%rows: index, %n: index) {{
  %c1 = index.constant 1 : index
  %cbm = index.constant {BM} : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %row_tiles = index.div %rows, %cbm : index
  %out_tiles = index.div %n, %c128 : index
  kernel.launch.config workgroups(%row_tiles, %out_tiles, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%rows_arg: index, %x: buffer, {", ".join(w + ": buffer" for w in ws)}, {", ".join(b + ": buffer" for b in bs)}, %y: buffer) {{
  %rows = index.assume %rows_arg [range(%rows_arg, {BM}, {MAXROWS}), multiple_of(%rows_arg, {BM})] : index
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %cbm = index.constant {BM} : index
  %cwr = index.constant {WR} : index
  %ck = index.constant {K} : index
  %cn = index.constant {N} : index
  %cnp = index.constant {NP} : index
  %cnw = index.constant {NW} : index
  %row_tile_count = index.div %rows, %cbm : index
  %out_tile_count = index.constant {NW // 128} : index
  %row_group_id = kernel.workgroup.id<x> : index
  %out_group_id = kernel.workgroup.id<y> : index
  %row_group = index.assume %row_group_id [lt(%row_group_id, %row_tile_count)] : index
  %out_group = index.assume %out_group_id [lt(%out_group_id, %out_tile_count)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, 255)] : index
  %subgroup = kernel.subgroup.id : index
  %wave = index.assume %subgroup [range(%subgroup, 0, 7)] : index
  %lane = kernel.subgroup.lane.id : index
  %lane_row = index.rem %lane, %c16 : index
  %lane_half = index.div %lane, %c16 : index
  %c8 = index.constant 8 : index
  %lane_h8 = index.mul %lane_half, %c8 : index
  %wave_r = index.div %wave, %c2 : index
  %wave_c = index.rem %wave, %c2 : index
  %wave_row_value = index.mul %wave_r, %cwr : index
  %wave_row = index.assume %wave_row_value [range(%wave_row_value, 0, {BM - WR})] : index
  %wave_col_value = index.mul %wave_c, %c64 : index
  %wave_col = index.assume %wave_col_value [range(%wave_col_value, 0, 64)] : index
  %row_origin = index.mul %row_group, %cbm : index
  %out_origin = index.mul %out_group, %c128 : index''']
    if nw > 1:   # which stacked weight this tile's columns fall in (NP = N: tiles never straddle two)
        L.append(f'''  %which = index.div %out_origin, %cn : index
  %w_local_origin = index.rem %out_origin, %cn : index''')
        wsel, bsel = ws[0], bs[0]
        for i in range(1, nw):
            L.append(f'''  %is{i}_i = index.constant {i} : index
  %is{i} = index.cmp eq, %which, %is{i}_i : index
  %wsel{i} = scf.select %is{i}, {ws[i]}, {wsel} : buffer
  %bsel{i} = scf.select %is{i}, {bs[i]}, {bsel} : buffer''')
            wsel, bsel = f"%wsel{i}", f"%bsel{i}"
    else:
        L.append("  %w_local_origin = index.add %out_origin, %c0 : index")
        wsel, bsel = ws[0], bs[0]
    L.append(f'''  %x_view = buffer.view %x[%origin] : buffer -> view<[%rows]x{K}xbf16>
  %w_view = buffer.view {wsel}[%origin] : buffer -> view<{N}x{KW}xbf16>
  %b_view = buffer.view {bsel}[%origin] : buffer -> view<{N}xf32>
  %xs_bytes = index.constant {BM * 72 * 2} : offset
  %xs = buffer.alloca<workgroup> align(16) %xs_bytes : buffer
  %xs_view = buffer.view %xs[%origin] : buffer -> view<{BM}x72xbf16>
  %ws_bytes = index.constant {128 * 72 * 2} : offset
  %wsb = buffer.alloca<workgroup> align(16) %ws_bytes : buffer
  %ws_view = buffer.view %wsb[%origin] : buffer -> view<128x72xbf16>
  // A: thread t stages {CS} values of rows t/{TPR} (+ {RPP} per pass); W: 32 values of row t/2
  %ctpr = index.constant {TPR} : index
  %ccs = index.constant {CS} : index
  %xa_row = index.div %workitem, %ctpr : index
  %xa_seg = index.rem %workitem, %ctpr : index
  %xa_col = index.mul %xa_seg, %ccs : index''')
    for p in range(PASSES):
        L.append(f'''  %xa_r{p}_c = index.constant {p * RPP} : index
  %xa_rl{p} = index.add %xa_row, %xa_r{p}_c : index
  %xa_rg{p}_v = index.add %row_origin, %xa_rl{p} : index
  %xa_rg{p} = index.assume %xa_rg{p}_v [lt(%xa_rg{p}_v, %rows)] : index''')
    L.append(f'''  %w_srow = index.div %workitem, %c2 : index
  %w_half = index.rem %workitem, %c2 : index
  %w_scol = index.mul %w_half, %c32 : index
  %w_row_raw = index.add %w_local_origin, %w_srow : index
  %w_nlast = index.constant {N - 1} : index
  %w_row_cl = index.min %w_row_raw, %w_nlast : index
  %w_row = index.assume %w_row_cl [lt(%w_row_cl, %cn)] : index
  %kw_last = index.constant {KW - 16} : index
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %k_steps = index.constant {K // 64} : index
  %k_lastc = index.constant {K - 64} : index''')

    def loads(sfx, kvar):
        t = []
        for p in range(PASSES):
            t.append(f'''    %xc{p}{sfx} = index.add {kvar}, %xa_col : index
    %xcb{p}{sfx} = index.assume %xc{p}{sfx} [range(%xc{p}{sfx}, 0, {K - CS}), multiple_of(%xc{p}{sfx}, {CS})] : index
    %xr{p}{sfx} = vector.load %x_view[%xa_rg{p}, %xcb{p}{sfx}] : view<[%rows]x{K}xbf16> -> vector<{CS}xbf16>''')
        if KW == K:   # every column real: one 32-value load
            t.append(f'''    %wcr{sfx} = index.add {kvar}, %w_scol : index
    %wcb{sfx} = index.assume %wcr{sfx} [range(%wcr{sfx}, 0, {KW - 32})] : index
    %wr{sfx} = vector.load %w_view[%w_row, %wcb{sfx}] : view<{N}x{KW}xbf16> -> vector<32xbf16>''')
        else:   # columns past KW (zero activations): two 16-value loads, each clamped to the row's last 16 (real columns keep their place)
            for hh in range(2):
                t.append(f'''    %wcr{hh}{sfx}_o = index.constant {16 * hh} : index
    %wcr{hh}{sfx}_a = index.add {kvar}, %w_scol : index
    %wcr{hh}{sfx} = index.add %wcr{hh}{sfx}_a, %wcr{hh}{sfx}_o : index
    %wcc{hh}{sfx} = index.min %wcr{hh}{sfx}, %kw_last : index
    %wcb{hh}{sfx} = index.assume %wcc{hh}{sfx} [range(%wcc{hh}{sfx}, 0, {KW - 16})] : index
    %wr{hh}{sfx} = vector.load %w_view[%w_row, %wcb{hh}{sfx}] : view<{N}x{KW}xbf16> -> vector<16xbf16>''')
        return "\n".join(t)
    L.append(loads("p", "%c0").replace("\n    ", "\n  ").replace("    ", "  ", 1))
    accs = [f"r{r}c{c}" for r in range(RF) for c in range(4)]
    carried = [(f"%cx{p}", f"%xr{p}p", f"%xr{p}n", f"vector<{CS}xbf16>") for p in range(PASSES)] + ([("%cw", "%wrp", "%wrn", "vector<32xbf16>")] if KW == K else
        [(f"%cw{hh}", f"%wr{hh}p", f"%wr{hh}n", "vector<16xbf16>") for hh in range(2)])
    L.append("  " + ", ".join(f"%o{a}" for a in accs) + ", " + ", ".join(f"%u{i}" for i in range(len(carried)))
             + " = scf.for %step = [%c0 to %k_steps step %c1](" + ", ".join(f"%i{a} = %init : vector<8xf32>" for a in accs) + ", "
             + ", ".join(f"{c[0]} = {c[1]} : {c[3]}" for c in carried) + ") -> (" + ", ".join("vector<8xf32>" for _ in accs) + ", "
             + ", ".join(c[3] for c in carried) + ") {")
    for p in range(PASSES):
        L.append(f"    vector.store %cx{p}, %xs_view[%xa_rl{p}, %xa_col] : vector<{CS}xbf16>, view<{BM}x72xbf16>")
    if KW == K:
        L.append("    vector.store %cw, %ws_view[%w_srow, %w_scol] : vector<32xbf16>, view<128x72xbf16>")
    else:
        L.append("    %w_scol16 = index.add %w_scol, %c16 : index")
        L.append("    vector.store %cw0, %ws_view[%w_srow, %w_scol] : vector<16xbf16>, view<128x72xbf16>")
        L.append("    vector.store %cw1, %ws_view[%w_srow, %w_scol16] : vector<16xbf16>, view<128x72xbf16>")
    L.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    L.append('''    %k_cur = index.mul %step, %c64 : index
    %k_nr = index.add %k_cur, %c64 : index
    %k_next = index.min %k_nr, %k_lastc : index''')
    L.append(loads("n", "%k_next"))
    cur = {a: f"%i{a}" for a in accs}
    for kk in range(4):
        L.append(f"    %fk{kk} = index.constant {kk * 16} : index")
        for r in range(RF):
            L.append(f'''    %ar{r}_{kk}_c = index.constant {r * 16} : index
    %ar{r}_{kk} = index.add %wave_row, %ar{r}_{kk}_c : index
    %l{r}_{kk} = vector.fragment.load<lhs> %xs_view[%ar{r}_{kk}, %fk{kk}] shape [%c16, %c16] : view<{BM}x72xbf16> -> {FT}''')
        for c in range(4):
            L.append(f'''    %bc{c}_{kk}_c = index.constant {c * 16} : index
    %bc{c}_{kk}_b = index.add %wave_col, %bc{c}_{kk}_c : index
    %bc{c}_{kk} = index.add %bc{c}_{kk}_b, %lane_row : index''')
            if r4:   # this lane's 8 of the 16 k
                L.append(f'''    %fh{c}_{kk} = index.add %fk{kk}, %lane_h8 : index
    %rv{c}_{kk} = vector.load %ws_view[%bc{c}_{kk}, %fh{c}_{kk}] : view<128x72xbf16> -> vector<8xbf16>''')
            else:
                L.append(f"    %rv{c}_{kk} = vector.load %ws_view[%bc{c}_{kk}, %fk{kk}] : view<128x72xbf16> -> vector<16xbf16>")
            L.append(f'''    %rf{c}_{kk} = vector.fragment<rhs> %rv{c}_{kk} shape [%c16, %c16] : {FT}''')
            for r in range(RF):
                a = f"r{r}c{c}"
                L.append(f"    %m{a}_{kk} = vector.mma %l{r}_{kk}, %rf{c}_{kk}, {cur[a]} : {FT}, {FT}, vector<8xf32>")
                cur[a] = f"%m{a}_{kk}"
    L.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    L.append("    scf.yield " + ", ".join(cur[a] for a in accs) + ", " + ", ".join(c[2] for c in carried) + " : "
             + ", ".join("vector<8xf32>" for _ in accs) + ", " + ", ".join(c[3] for c in carried) + "\n  }")
    # epilogue: lane's column per 16-column fragment c (both targets); the bias of that column; the result fragments' rows
    # are the target's (fragment.load / store<result>)
    L.append(f'''  %y_layout = encoding.layout.strided [%cnw, %c1] : encoding<layout>
  %tile_first = index.madd %row_origin, %cnw, %out_origin : index
  %ybytes = index.constant {ob} : offset
  %tile_offset = index.scale %tile_first, %ybytes : index, offset -> offset
  %y_view = buffer.view %y[%tile_offset] : buffer -> view<{BM}x128x{oty}, %y_layout>
  %zf = scalar.constant 0.0 : f32''')
    if qscale:
        L.append(f'''  %qs_c = scalar.constant {float(qscale)!r} : f32
  %one_f = scalar.constant 1.0 : f32
  %is_q = index.cmp ult, %out_origin, %cn : index
  %qs = scf.select %is_q, %qs_c, %one_f : f32
  %qs8 = vector.splat %qs : vector<8xf32>''')
    act = {"bias_gelu_tanh": "gelu_tanh"}.get(epi)
    for c in range(4):
        L.append(f'''  %ec{c}_c = index.constant {c * 16} : index
  %ec{c} = index.add %wave_col, %ec{c}_c : index
  %el{c} = index.add %ec{c}, %lane_row : index
  %eg{c} = index.add %w_local_origin, %el{c} : index
  %elive{c} = index.cmp ult, %eg{c}, %cn : index
  %egc{c} = index.min %eg{c}, %w_nlast : index
  %egb{c} = index.assume %egc{c} [lt(%egc{c}, %cn)] : index
  %bias{c} = view.load %b_view[%egb{c}] : view<{N}xf32> -> f32
  %bias{c}v = vector.splat %bias{c} : vector<8xf32>''')
        if NP != N:
            L.append(f"  %elv{c} = vector.splat %elive{c} : vector<8xi1>")
        for r in range(RF):
            a = f"r{r}c{c}"; v = f"%v{a}"
            L.append(f'''  %er{a}_c = index.constant {r * 16} : index
  %er{a} = index.add %wave_row, %er{a}_c : index
  {v}_b = vector.addf %o{a}, %bias{c}v : vector<8xf32>''')
            cur = f"{v}_b"
            if act:
                L.append(G._vec_act(act, cur, f"{v}_a").rstrip("\n")); cur = f"{v}_a"
            if qscale:
                L.append(f"  {v}_q = vector.mulf {cur}, %qs8 : vector<8xf32>"); cur = f"{v}_q"
            if NP != N:
                L.append(f"  {v}_z = vector.select %elv{c}, {cur}, %zero8 : vector<8xf32>"); cur = f"{v}_z"
            if epi == "bias_acc":
                L.append(f'''  {v}_old = vector.fragment.load<result> %y_view[%er{a}, %ec{c}] shape [%c16, %c16] : view<{BM}x128x{oty}, %y_layout> -> vector<8xf32>
  {v}_s = vector.addf {v}_old, {cur} : vector<8xf32>'''); cur = f"{v}_s"
            if out != "f32":
                L.append(f"  {v}_t = vector.fptrunc {cur} : vector<8xf32> to vector<8x{oty}>"); cur = f"{v}_t"
            L.append(f"  vector.fragment.store<result> {cur}, %y_view[%er{a}, %ec{c}] shape [%c16, %c16] : vector<8x{oty}>, view<{BM}x128x{oty}, %y_layout>")
    L.append("  kernel.return\n}\n")
    return name, "\n".join(L)


def fa(D, NH, S, scale_applied=True, QW=128, KB=64, OQ=0, OK=None, OV=None):
    """The kernel (+ its gfx12 twin unless LOOM_RDNA4=0); see _fa."""
    name, src = _fa(D, NH, S, QW, KB, OQ, OK, OV, False)
    if _R4.enabled():
        src = src.rstrip("\n") + "\n\n" + _fa(D, NH, S, QW, KB, OQ, OK, OV, True)[1]
    return name, src


def _fa(D, NH, S, QW, KB, OQ, OK, OV, r4):
    """Flash attention over minicpmv4_7's tiles (token t < tov sees the overview's keys [0, tov), a later token its
    tsl-token slice). q, k, v: f16 columns OQ / OK / OV (+ head * D) of rows S wide, q already scaled; o: BF16 [rows, NH*D].
    Grid [tokens, tov, tsl] (ceil(tov / QW) + slices * ceil(tsl / QW) blocks, NH heads); launch (tokens, tov, tsl, qkv, o)."""
    E = D * NH; OK = E if OK is None else OK; OV = 2 * E if OV is None else OV
    assert QW in (64, 128) and KB in (32, 64) and D % 8 == 0
    DP = -(-D // 16) * 16; ND = DP // 16; NKF = KB // 16; KP = DP + 8; VP = KB + 8
    NWV = QW // 16; NT = 32 * NWV
    CH = D // 8                                  # 8-dim chunks of a key row
    SLOTS = KB * CH; NS = -(-SLOTS // NT)        # staging slots (key, chunk) per thread
    name = f"v_mcv_fa_{D}x{NH}_s{S}_q{QW}_k{KB}"
    kn = name + "_rdna4" if r4 else name
    FT = "vector<8xf16>" if r4 else "vector<16xf16>"   # WMMA operand fragment
    L = [f'''kernel.def {"target(@rdna4) " if r4 else ""}export("{kn}") @{kn}(%tokens: index, %tov: index, %tsl: index) {{
  %c1 = index.constant 1 : index
  %cqw = index.constant {QW} : index
  %cqm = index.constant {QW - 1} : index
  %ov_up = index.add %tov, %cqm : index
  %ov_blocks = index.div %ov_up, %cqw : index
  %tsl1 = index.max %tsl, %c1 : index
  %sl_up = index.add %tsl1, %cqm : index
  %sl_blocks = index.div %sl_up, %cqw : index
  %rest_tt = index.max %tokens, %tov : index
  %rest_raw = index.sub %rest_tt, %tov : index
  %rest = index.assume %rest_raw [range(%rest_raw, 0, 65535)] : index
  %nsl = index.div %rest, %tsl1 : index
  %slb = index.mul %nsl, %sl_blocks : index
  %blocks = index.add %ov_blocks, %slb : index
  %heads = index.constant {NH} : index
  %nt = index.constant {NT} : index
  kernel.launch.config workgroups(%blocks, %heads, %c1) workgroup_size(%nt, %c1, %c1) : index
}} launch(%tokens_arg: index, %tov_arg: index, %tsl_arg: index, %qkv: buffer, %o: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAXROWS})] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %cqw = index.constant {QW} : index
  %ckb = index.constant {KB} : index
  %cd = index.constant {D} : index
  %zero = index.constant 0 : offset
  %blk = kernel.workgroup.id<x> : index
  %h_id = kernel.workgroup.id<y> : index
  %h = index.assume %h_id [range(%h_id, 0, {NH - 1})] : index
  %wid = kernel.workitem.id<x> : index
  %workitem = index.assume %wid [range(%wid, 0, {NT - 1})] : index
  %subgroup = kernel.subgroup.id : index
  %wave = index.assume %subgroup [range(%subgroup, 0, {NWV - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %lane_col = index.rem %lane, %c16 : index
  %lane_half = index.div %lane, %c16 : index
  %lane_h8 = index.mul %lane_half, %c8 : index
  %hi_half = index.cmp uge, %lane, %c16 : index
  %tov = index.assume %tov_arg [range(%tov_arg, 1, {MAXROWS})] : index
  %tsl0 = index.max %tsl_arg, %c1 : index
  %tsl = index.assume %tsl0 [range(%tsl0, 1, {MAXROWS})] : index
  %cqm = index.constant {QW - 1} : index
  %ovb0 = index.add %tov, %cqm : index
  %ovb = index.div %ovb0, %cqw : index
  %slb0 = index.add %tsl, %cqm : index
  %slb = index.div %slb0, %cqw : index
  %b_ov = index.cmp ult, %blk, %ovb : index
  %b_tt = index.max %blk, %ovb : index
  %b2_raw = index.sub %b_tt, %ovb : index
  %b2 = index.assume %b2_raw [range(%b2_raw, 0, 65535)] : index
  %b_s = index.div %b2, %slb : index
  %b_q = index.rem %b2, %slb : index
  %qblk = scf.select %b_ov, %blk, %b_q : index
  %qloc = index.mul %qblk, %cqw : index
  %segs = index.madd %b_s, %tsl, %tov : index
  %segbeg = scf.select %b_ov, %c0, %segs : index
  %seglen = scf.select %b_ov, %tov, %tsl : index
  %seglast = index.sub %seglen, %c1 : index
  %tlast = index.sub %tokens, %c1 : index
  %kv = buffer.view %qkv[%zero] : buffer -> view<[%tokens]x{S}xf16>
  %hcol = index.mul %h, %cd : index
  %qcol0 = index.constant {OQ} : index
  %kcol0 = index.constant {OK} : index
  %vcol0 = index.constant {OV} : index
  %qcol = index.add %hcol, %qcol0 : index
  %kcol = index.add %hcol, %kcol0 : index
  %vcol = index.add %hcol, %vcol0 : index
  %ks_bytes = index.constant {KB * KP * 2} : offset
  %ks_b = buffer.alloca<workgroup> align(16) %ks_bytes : buffer
  %k_view = buffer.view %ks_b[%zero] : buffer -> view<{KB}x{KP}xf16>
  %vs_bytes = index.constant {DP * VP * 2} : offset
  %vs_b = buffer.alloca<workgroup> align(16) %vs_bytes : buffer
  %vt_view = buffer.view %vs_b[%zero] : buffer -> view<{DP}x{VP}xf16>
  %z8h = vector.splatf 0.0 : vector<8xf16>
  %zero_f = scalar.constant 0.0 : f32
  %one = scalar.constant 1.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %neg_v = vector.splat %neg_big : vector<8xf32>
  %zero_v8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero_v8 shape [%c16, %c16] : vector<8xf32>
  %exchange = scalar.constant 16 : i32
  %width = scalar.constant 32 : i32''']
    # zero the padded head dims of K (columns D..DP) and of V^T (rows D..DP) once: they meet q's zero dims / are dropped
    if DP > D:
        L.append(f'''  %pz_n = index.constant {KB * (DP - D) // 8} : index
  scf.for %pz = [%workitem to %pz_n step %nt_c] {{
    %pzk = index.div %pz, %pz_dch : index
    %pzc0 = index.rem %pz, %pz_dch : index
    %pzc1 = index.mul %pzc0, %c8 : index
    %pzc = index.add %pzc1, %cd : index
    %pzkb = index.assume %pzk [range(%pzk, 0, {KB - 1})] : index
    %pzcb = index.assume %pzc [range(%pzc, {D}, {DP - 8})] : index
    vector.store %z8h, %k_view[%pzkb, %pzcb] : vector<8xf16>, view<{KB}x{KP}xf16>
  }}
  %pv_n = index.constant {(DP - D) * KB // 8} : index
  scf.for %pv = [%workitem to %pv_n step %nt_c] {{
    %pvr0 = index.div %pv, %pv_kch : index
    %pvr = index.add %pvr0, %cd : index
    %pvc0 = index.rem %pv, %pv_kch : index
    %pvc = index.mul %pvc0, %c8 : index
    %pvrb = index.assume %pvr [range(%pvr, {D}, {DP - 1})] : index
    %pvcb = index.assume %pvc [range(%pvc, 0, {KB - 8})] : index
    vector.store %z8h, %vt_view[%pvrb, %pvcb] : vector<8xf16>, view<{DP}x{VP}xf16>
  }}'''.replace("%nt_c", "%ntc").replace("%pz_dch", "%pzd").replace("%pv_kch", "%pvk"))
        L.insert(len(L) - 1, f'''  %ntc = index.constant {NT} : index
  %pzd = index.constant {(DP - D) // 8} : index
  %pvk = index.constant {KB // 8} : index''')
    # Q fragments (rhs: lane column = query, 16 head dims), straight from global memory; dims past D zero
    L.append(f'''  %wq0 = index.mul %wave, %c16 : index
  %wq = index.add %qloc, %wq0 : index
  %myq = index.add %wq, %lane_col : index
  %qlive = index.cmp ult, %myq, %seglen : index
  %myq_c = index.min %myq, %seglast : index
  %qrow0 = index.add %segbeg, %myq_c : index
  %qrow_c = index.min %qrow0, %tlast : index
  %qrow = index.assume %qrow_c [lt(%qrow_c, %tokens)] : index
  %c0_i32 = scalar.constant 0 : i32
  %one_i32 = scalar.constant 1 : i32
  %two_i32 = scalar.constant 2 : i32
  %iota16 = vector.iota %c0_i32 step %one_i32 : vector<16xi32>
  %eight_i32 = scalar.constant {D % 16 or 16} : i32
  %eight_v = vector.splat %eight_i32 : vector<16xi32>
  %dmask = vector.cmpi slt, %iota16, %eight_v : vector<16xi32> -> vector<16xi1>
  %z16h = vector.splatf 0.0 : vector<16xf16>''')
    for d in range(ND):
        if r4:   # this lane's 8 of the 16 dims; dims past D (D % 16 == 8: the upper lane half) zero
            L.append(f'''  %qd{d}_c = index.constant {16 * d} : index
  %qd{d}_b = index.add %qcol, %qd{d}_c : index
  %qd{d}_a = index.add %qd{d}_b, %lane_h8 : index
  %qd{d} = index.assume %qd{d}_a [range(%qd{d}_a, 0, {S - 8})] : index
  %qraw{d} = vector.load %kv[%qrow, %qd{d}] : view<[%tokens]x{S}xf16> -> vector<8xf16>''')
            if 16 * (d + 1) > D:
                L.append(f"  %qm{d} = scf.select %hi_half, %z8h, %qraw{d} : vector<8xf16>")
            else:
                L.append(f"  %qm{d} = vector.addf %qraw{d}, %z8h : vector<8xf16>")
        else:
            L.append(f'''  %qd{d}_c = index.constant {16 * d} : index
  %qd{d}_a = index.add %qcol, %qd{d}_c : index
  %qd{d} = index.assume %qd{d}_a [range(%qd{d}_a, 0, {S - 16})] : index
  %qraw{d} = vector.load %kv[%qrow, %qd{d}] : view<[%tokens]x{S}xf16> -> vector<16xf16>''')
            if 16 * (d + 1) > D:
                L.append(f"  %qm{d} = vector.select %dmask, %qraw{d}, %z16h : vector<16xf16>")
            else:
                L.append(f"  %qm{d} = vector.addf %qraw{d}, %z16h : vector<16xf16>")
        L.append(f"  %qf{d} = vector.fragment<rhs> %qm{d} shape [%c16, %c16] : {FT}")
    # staging slots: slot s = workitem + j * NT -> key s / CH, chunk s % CH (8 dims)
    L.append(f'''  %cch = index.constant {CH} : index
  %cslots = index.constant {SLOTS} : index
  %kend0 = index.add %seglen, %ckb : index
  %kend1 = index.sub %kend0, %c1 : index
  %kblocks = index.div %kend1, %ckb : index
  %kblast = index.sub %kblocks, %c1 : index
  %kvn32 = index.cast %seglen : index to i32
  %kvn_v = vector.splat %kvn32 : vector<8xi32>
  %lh32 = index.cast {"%lane_h8" if r4 else "%lane_half"} : index to i32
  %row_off = vector.iota %lh32 step {"%one_i32" if r4 else "%two_i32"} : vector<8xi32>''')
    for j in range(NS):
        L.append(f'''  %sl{j}_c = index.constant {j * NT} : index
  %sl{j}_r = index.add %workitem, %sl{j}_c : index
  %sl{j}_live = index.cmp ult, %sl{j}_r, %cslots : index
  %sl{j}_lim = index.constant {SLOTS - 1} : index
  %sl{j} = index.min %sl{j}_r, %sl{j}_lim : index
  %sk{j}_r = index.div %sl{j}, %cch : index
  %sk{j} = index.assume %sk{j}_r [range(%sk{j}_r, 0, {KB - 1})] : index
  %sc{j}_r = index.rem %sl{j}, %cch : index
  %sd{j}_r = index.mul %sc{j}_r, %c8 : index
  %sd{j} = index.assume %sd{j}_r [range(%sd{j}_r, 0, {D - 8})] : index
  %skc{j} = index.add %kcol, %sd{j} : index
  %skb{j} = index.assume %skc{j} [range(%skc{j}, 0, {S - 8})] : index
  %svc{j} = index.add %vcol, %sd{j} : index
  %svb{j} = index.assume %svc{j} [range(%svc{j}, 0, {S - 8})] : index''')

    def kv_loads(sfx, kb_var):
        t = [f"    %kbase{sfx} = index.mul {kb_var}, %ckb : index"]
        for j in range(NS):
            t.append(f'''    %kr{j}{sfx}_a = index.add %kbase{sfx}, %sk{j} : index
    %kv{j}{sfx}_ok = index.cmp ult, %kr{j}{sfx}_a, %seglen : index
    %kr{j}{sfx}_m = index.min %kr{j}{sfx}_a, %seglast : index
    %kr{j}{sfx}_g = index.add %segbeg, %kr{j}{sfx}_m : index
    %kr{j}{sfx}_c = index.min %kr{j}{sfx}_g, %tlast : index
    %kr{j}{sfx} = index.assume %kr{j}{sfx}_c [lt(%kr{j}{sfx}_c, %tokens)] : index
    %kx{j}{sfx} = vector.load %kv[%kr{j}{sfx}, %skb{j}] : view<[%tokens]x{S}xf16> -> vector<8xf16>
    %vx{j}{sfx}_r = vector.load %kv[%kr{j}{sfx}, %svb{j}] : view<[%tokens]x{S}xf16> -> vector<8xf16>
    %vx{j}{sfx} = scf.select %kv{j}{sfx}_ok, %vx{j}{sfx}_r, %z8h : vector<8xf16>''')
        return "\n".join(t)
    L.append(kv_loads("p", "%c0").replace("\n    ", "\n  ").replace("    ", "  ", 1))
    carried = [(f"%ck{j}", f"%kx{j}p", f"%kx{j}n") for j in range(NS)] + [(f"%cv{j}", f"%vx{j}p", f"%vx{j}n") for j in range(NS)]
    oacc = [f"%o{d}" for d in range(ND)]
    V8 = "vector<8xf32>"; H8 = "vector<8xf16>"
    L.append(f"  %m_f, %l_f, {', '.join(a + '_f' for a in oacc)}, {', '.join(f'%u{i}' for i in range(len(carried)))} = scf.for %kb = [%c0 to %kblocks step %c1]"
             f"(%m_c = %neg_big : f32, %l_c = %zero_f : f32, {', '.join(a + '_c = %init : ' + V8 for a in oacc)}, "
             f"{', '.join(c[0] + ' = ' + c[1] + ' : ' + H8 for c in carried)}) -> (f32, f32, {', '.join(V8 for _ in oacc)}, {', '.join(H8 for _ in carried)}) {{")
    for j in range(NS):
        st = f'''    vector.store %ck{j}, %k_view[%sk{j}, %sd{j}] : vector<8xf16>, view<{KB}x{KP}xf16>'''
        for e in range(8):
            st += f'''
    %ve{j}_{e}_i = index.constant {e} : index
    %ve{j}_{e} = vector.extract %cv{j}[%ve{j}_{e}_i] : vector<8xf16> -> f16
    %vr{j}_{e}_a = index.add %sd{j}, %ve{j}_{e}_i : index
    %vr{j}_{e} = index.assume %vr{j}_{e}_a [range(%vr{j}_{e}_a, 0, {D - 1})] : index
    view.store %ve{j}_{e}, %vt_view[%vr{j}_{e}, %sk{j}] : f16, view<{DP}x{VP}xf16>'''
        L.append(st if (j + 1) * NT <= SLOTS else f"    scf.if %sl{j}_live {{\n" + st.replace("\n    ", "\n      ").replace("    ", "      ", 1) + "\n    }")
    L.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    L.append('''    %kb_nr = index.add %kb, %c1 : index
    %kb_n = index.min %kb_nr, %kblast : index''')
    L.append(kv_loads("n", "%kb_n"))
    L.append('''    %kc = index.mul %kb, %ckb : index
    %kc32 = index.cast %kc : index to i32''')
    # S^T = K Q^T per 16-key fragment; mask keys past the tile
    for n in range(NKF):
        cur = "%init"
        for d in range(ND):
            L.append(f'''    %kl{n}_{d}_r = index.constant {16 * n} : index
    %kl{n}_{d}_c = index.constant {16 * d} : index
    %kl{n}_{d} = vector.fragment.load<lhs> %k_view[%kl{n}_{d}_r, %kl{n}_{d}_c] shape [%c16, %c16] : view<{KB}x{KP}xf16> -> {FT}
    %s{n}_{d} = vector.mma %kl{n}_{d}, %qf{d}, {cur} : {FT}, {FT}, {V8}''')
            cur = f"%s{n}_{d}"
        L.append(f'''    %kfo{n} = scalar.constant {16 * n} : i32
    %kb{n}_0 = scalar.addi %kc32, %kfo{n} : i32
    %kb{n}_v = vector.splat %kb{n}_0 : vector<8xi32>
    %kp{n} = vector.addi %kb{n}_v, %row_off : vector<8xi32>
    %kok{n} = vector.cmpi slt, %kp{n}, %kvn_v : vector<8xi32> -> vector<8xi1>
    %sm{n} = vector.select %kok{n}, {cur}, %neg_v : {V8}
    %lmax{n} = vector.reduce<maxnumf> %sm{n}, %neg_big : {V8}, f32''')
    prev = "%lmax0"
    for n in range(1, NKF):
        L.append(f"    %lmx{n} = scalar.maxnumf {prev}, %lmax{n} : f32"); prev = f"%lmx{n}"
    L.append(f'''    %omax, %omax_u = kernel.subgroup.shuffle<xor> {prev}, %exchange, %width : f32, i32, i32
    %tmax = scalar.maxnumf {prev}, %omax : f32
    %m_n = scalar.maxnumf %m_c, %tmax : f32
    %m_shift = scalar.subf %m_c, %m_n : f32
    %alpha = scalar.expf<afn> %m_shift : f32
    %m_nv = vector.splat %m_n : {V8}''')
    lprev = None
    for n in range(NKF):
        L.append(f'''    %sh{n} = vector.subf %sm{n}, %m_nv : {V8}
    %pe{n} = vector.expf<afn> %sh{n} : {V8}
    %p{n} = vector.select %kok{n}, %pe{n}, %zero_v8 : {V8}
    %ls{n} = vector.reduce<addf> %p{n}, %zero_f : {V8}, f32''')
        L.append(f"    %lsa{n} = scalar.addf {lprev or '%zero_f'}, %ls{n} : f32"); lprev = f"%lsa{n}"
        if r4:   # the S^T result layout is the P^T operand layout
            L.append(f'''    %pt{n}_h = vector.fptrunc %p{n} : {V8} to vector<8xf16>
    %pt{n} = vector.fragment<rhs> %pt{n}_h shape [%c16, %c16] : vector<8xf16>''')
            continue
        for i in range(8):
            L.append(f'''    %pi{n}_{i}_c = index.constant {i} : index
    %pi{n}_{i} = vector.extract %p{n}[%pi{n}_{i}_c] : {V8} -> f32
    %po{n}_{i}, %pu{n}_{i} = kernel.subgroup.shuffle<xor> %pi{n}_{i}, %exchange, %width : f32, i32, i32''')
        L.append(f'''    %pp{n} = vector.from_elements {", ".join(f"%po{n}_{i}" for i in range(8))} : {V8}
    %pev{n} = scf.select %hi_half, %pp{n}, %p{n} : {V8}
    %pod{n} = scf.select %hi_half, %p{n}, %pp{n} : {V8}
    %pt{n}_f = vector.interleave<0> %pev{n}, %pod{n} : {V8}, {V8} -> vector<16xf32>
    %pt{n}_h = vector.fptrunc %pt{n}_f : vector<16xf32> to vector<16xf16>
    %pt{n} = vector.fragment<rhs> %pt{n}_h shape [%c16, %c16] : vector<16xf16>''')
    L.append(f'''    %l_s = scalar.mulf %l_c, %alpha : f32
    %l_n = scalar.addf %l_s, {lprev} : f32
    %alpha_v = vector.splat %alpha : {V8}''')
    outs = []
    for d in range(ND):
        L.append(f"    %os{d} = vector.mulf %o{d}_c, %alpha_v : {V8}")
        cur = f"%os{d}"
        for n in range(NKF):
            L.append(f'''    %vl{d}_{n}_r = index.constant {16 * d} : index
    %vl{d}_{n}_c = index.constant {16 * n} : index
    %vl{d}_{n} = vector.fragment.load<lhs> %vt_view[%vl{d}_{n}_r, %vl{d}_{n}_c] shape [%c16, %c16] : view<{DP}x{VP}xf16> -> {FT}
    %oa{d}_{n} = vector.mma %vl{d}_{n}, %pt{n}, {cur} : {FT}, {FT}, {V8}''')
            cur = f"%oa{d}_{n}"
        outs.append(cur)
    L.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    L.append(f"    scf.yield %m_n, %l_n, {', '.join(outs)}, {', '.join(c[2] for c in carried)} : f32, f32, {', '.join(V8 for _ in outs)}, {', '.join(H8 for _ in carried)}\n  }}")
    # 1 / l (the lane pair's partial sums), O^T columns = this lane's query, rows 2i + lane/16 of each 16-dim fragment
    L.append(f'''  %l_o, %l_ou = kernel.subgroup.shuffle<xor> %l_f, %exchange, %width : f32, i32, i32
  %l_t = scalar.addf %l_f, %l_o : f32
  %invl = scalar.divf %one, %l_t : f32
  %invv = vector.splat %invl : {V8}
  %ov = buffer.view %o[%zero] : buffer -> view<[%tokens]x{E}xbf16>
  %orow_c = index.add %segbeg, %myq_c : index
  %orow_m = index.min %orow_c, %tlast : index
  %orow = index.assume %orow_m [lt(%orow_m, %tokens)] : index
  scf.if %qlive {{''')
    for d in range(ND):
        L.append(f'''    %of{d} = vector.mulf %o{d}_f, %invv : {V8}
    %ofb{d} = vector.fptrunc %of{d} : {V8} to vector<8xbf16>''')
        upper_dead = r4 and 16 * d + 8 >= D   # gfx12: the upper lane half holds dims 16 d + 8.. (past D)
        if upper_dead:
            L.append("    %lo_half = index.cmp ult, %lane, %c16 : index" if d == ND - 1 else "")
            L.append("    scf.if %lo_half {")
        for i in range(8):
            if (16 * d + i if r4 else 16 * d + 2 * i) >= D:
                continue
            ind = "      " if upper_dead else "    "
            L.append(f'''{ind}%oe{d}_{i}_c = index.constant {i} : index
{ind}%oe{d}_{i} = vector.extract %ofb{d}[%oe{d}_{i}_c] : vector<8xbf16> -> bf16
{ind}%oc{d}_{i}_c = index.constant {16 * d + i if r4 else 16 * d + 2 * i} : index
{ind}%oc{d}_{i}_d = index.add %oc{d}_{i}_c, {"%lane_h8" if r4 else "%lane_half"} : index
{ind}%oc{d}_{i}_g = index.add %hcol, %oc{d}_{i}_d : index
{ind}%oc{d}_{i} = index.assume %oc{d}_{i}_g [range(%oc{d}_{i}_g, 0, {E - 1})] : index
{ind}view.store %oe{d}_{i}, %ov[%orow, %oc{d}_{i}] : bf16, view<[%tokens]x{E}xbf16>''')
        if upper_dead:
            L.append("    }")
    L.append("  }\n  kernel.return\n}\n")
    return name, "\n".join(L)
