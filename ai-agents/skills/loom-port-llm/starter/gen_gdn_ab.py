"""GDN_AB_WMMA (choice prefill.gdn.ab_wmma): the gated delta-net alpha / beta projections of GEMM-shape epochs as one WMMA GEMM.

Qwen3.5/3.8 GGUFs keep ssm_alpha / ssm_beta (HV x H each, 48 x 5120 on the 27B) in F32. The default path runs each as the 4-token
f32 matvec g_mv_f32_k<H>_t4 over the f32 norm row %h (weight-restream bound: 1 MB of weights per 4 tokens; ~0.021 ms/token of
the Strix Halo 8k prefill). Here both run as one GEMM on the f16 operand the qkv/z GEMMs already read (%h16 + row scales %s_h):
one workgroup per 64 rows, 8 waves (4 row groups x 2: alpha | beta, 3 16-column fragments each), K step 64, the F32 weights
rounded to F16 while staging (no prepared copy), next step's loads issued before the MMAs. Results: %galpha / %gbeta
([rows] x HV f32, the matvec's layout). Numerics: f16 activations (as every trunk GEMM) and f16-rounded weights instead of f32.

kernel(H, HV) -> gfx11 kernel text + its gfx12 twin (gen_gemm_rdna4.with_twins).
fuse(text) -> (text, layers): @llm_advance's GEMM-epoch alpha matvec becomes the GEMM launch, the beta matvec's GEMM branch is dropped.
"""
import os
import re

NAME = "g_gemm_ab_f32w"
NAMES = {"f32": NAME, "q8_0": "g_gemm_ab_q8_0w", "f16": "g_gemm_ab_f16w"}   # q8_0: unsloth UD (16 int8 codes + the block F16 scale per staging slice); f16: F16 GGUFs, staged as stored
USED = set()   # weight formats fuse() rewrote (gen_llm emits one kernel per format)


def _q8_load(nm, view, row, col):
    """Q8_0 slice of 16 values (half a 34-byte block) at row, col: (lines, [(name, type)]) with all loads; col % 16 == 0."""
    return f'''%{nm}_blk = index.div {col}, %c32 : index
    %{nm}_half = index.rem {col}, %c32 : index
    %{nm}_rb = index.mul {row}, %q8_row_blocks : index
    %{nm}_bi = index.add %{nm}_rb, %{nm}_blk : index
    %{nm}_bo = index.scale %{nm}_bi, %q8_block_bytes : index, offset -> offset
    %{nm}_so = buffer.view {view}[%{nm}_bo] : buffer -> view<1xf16>
    %{nm}_hb = index.cast %{nm}_half : index to offset
    %{nm}_co0 = index.add %{nm}_bo, %two_off : offset
    %{nm}_co = index.add %{nm}_co0, %{nm}_hb : offset
    %{nm}_cv = buffer.view {view}[%{nm}_co] : buffer -> view<16xi8>
    %{nm}_d = view.load %{nm}_so[0] : view<1xf16> -> f16
    %{nm}_q = vector.load %{nm}_cv[0] : view<16xi8> -> vector<16xi8>'''


def kernel(H, HV, fmt="f32"):
    """fmt f32 (rounded to f16 while staging) or f16 (staged as stored). HV <= 32 (WR = 2 HV <= 64 stacked rows): one staging slot,
    thread t stages stacked row (t / 4) % WR (the threads past 4 WR repeat rows: the same values to the same LDS address)."""
    if fmt == "q8_0":
        return _kernel_q8(H, HV, fmt)
    assert fmt in ("f32", "f16"), fmt
    WT = fmt
    assert HV % 16 == 0 and H % 64 == 0, (H, HV)
    NC = 2 * HV            # stacked output columns (alpha | beta)
    FR = HV // 16          # 16-column fragments per wave (one weight per wave column group)
    RT = row_tile() if fmt == "f32" else 64
    if RT != 64:   # prefill.gdn.ab_rows: RT-row tiles; 8 waves = (RT / 16) row groups x NCG column groups of FR fragments
        NRG = RT // 16
        NCG = min(8 // NRG, NC // 16)
        FR = (NC // 16) // NCG
        assert RT in (16, 32) and NCG * FR * 16 == NC and HV % (16 * FR) == 0, (RT, HV)
    # prefill.gdn.ab_ksplit: when the RT-row tile needs only 4 of the 8 waves (NRG * NCG == 4), waves 4-7 repeated waves 0-3's
    # tiles; with the switch they take the second half of each 64-wide K step instead, and the halves add through LDS at the end
    KS2 = RT != 64 and NRG * NCG == 4 and k_split()
    WR = NC                # staged weight rows
    assert WR <= 128 and (WR * 4) <= 512, WR
    s1_rows = WR - 64      # rows staged by the second slot (threads t < s1_rows*4); threads above repeat a valid slot
    one = s1_rows <= 0
    assert one or s1_rows <= 64
    W0R = "%w0_sr" if one else "%stage_row"
    SLOTDOC = f"weight slot = stacked row (t/4) % {WR}" if one else f"weight slot 0 = stacked row t/4, slot 1 = stacked row 64 + (t%{s1_rows * 4})/4"
    W0SEL = (f"\n  %cwr = index.constant {WR} : index\n  %w0_sr_v = index.rem %stage_row, %cwr : index\n"
             f"  %w0_sr = index.assume %w0_sr_v [range(%w0_sr_v, 0, {WR - 1})] : index") if one else ""
    S1 = "" if one else f'''
  %s1_span = index.constant {s1_rows * 4} : index
  %s1_t = index.rem %workitem, %s1_span : index
  %s1_r4 = index.div %s1_t, %c4 : index
  %s1_rv = index.add %s1_r4, %c64 : index
  %s1_row = index.assume %s1_rv [range(%s1_rv, 64, {WR - 1})] : index
  %w1_r = index.sub %s1_row, %chv : index
  %w1_row = index.assume %w1_r [range(%w1_r, 0, {HV - 1})] : index
  %w1_view = buffer.view %wb[%origin] : buffer -> view<{HV}x{H}x{WT}>'''
    W1F = "" if one else f"\n  %w1_first = vector.load %w1_view[%w1_row, %stage_col] : view<{HV}x{H}x{WT}> -> vector<16x{WT}>"
    slots = ["w0"] if one else ["w0", "w1"]
    WV = f"vector<16x{WT}>"
    L = [f'''kernel.def export("{NAMES[fmt]}") @{NAMES[fmt]}(%rows: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %row_tiles = index.div %rows, %c64 : index
  kernel.launch.config workgroups(%row_tiles, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%rows_arg: index, %x: buffer, %scales: buffer, %wa: buffer, %wb: buffer, %ya: buffer, %yb: buffer) {{
  %rows = index.assume %rows_arg [range(%rows_arg, 64, 8192), multiple_of(%rows_arg, 64)] : index
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c16 = index.constant 16 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %chv = index.constant {HV} : index
  %k_steps = index.constant {H // 64} : index
  %k_last = index.constant {H - 64} : index
  %row_tile_count = index.div %rows, %c64 : index
  %row_group_id = kernel.workgroup.id<x> : index
  %row_group = index.assume %row_group_id [lt(%row_group_id, %row_tile_count)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, 255)] : index
  %subgroup = kernel.subgroup.id : index
  %bounded_subgroup = index.assume %subgroup [range(%subgroup, 0, 7)] : index
  %lane = kernel.subgroup.lane.id : index
  %lane_row = index.rem %lane, %c16 : index
  %wave_row_group = index.div %bounded_subgroup, %c2 : index
  %wave_col_group = index.rem %bounded_subgroup, %c2 : index
  %wave_row_v = index.mul %wave_row_group, %c16 : index
  %wave_row = index.assume %wave_row_v [range(%wave_row_v, 0, 48)] : index
  %wave_col = index.mul %wave_col_group, %chv : index
  %row_origin = index.mul %row_group, %c64 : index
  %x_view = buffer.view %x[%origin] : buffer -> view<[%rows]x{H}xf16>
  %s_view = buffer.view %scales[%origin] : buffer -> view<[%rows]x2xf32>
  %x_bytes = index.constant 9216 : offset
  %x_stage = buffer.alloca<workgroup> align(16) %x_bytes : buffer
  %x_stage_view = buffer.view %x_stage[%origin] : buffer -> view<64x72xf16>
  %w_bytes = index.constant {WR * 144} : offset
  %w_stage = buffer.alloca<workgroup> align(16) %w_bytes : buffer
  %w_stage_view = buffer.view %w_stage[%origin] : buffer -> view<{WR}x72xf16>
  // thread t stages x row t/4 (16 values at (t%4)*16); {SLOTDOC}
  %stage_row_v = index.div %workitem, %c4 : index
  %stage_row = index.assume %stage_row_v [range(%stage_row_v, 0, 63)] : index
  %stage_q = index.rem %workitem, %c4 : index
  %stage_col = index.mul %stage_q, %c16 : index
  %x_row_value = index.add %row_origin, %stage_row : index
  %x_row = index.assume %x_row_value [lt(%x_row_value, %rows)] : index{W0SEL}
  %w0_is_b = index.cmp uge, {W0R}, %chv : index
  %w0_rb = index.sub {W0R}, %chv : index
  %w0_r = scf.select %w0_is_b, %w0_rb, {W0R} : index
  %w0_row = index.assume %w0_r [range(%w0_r, 0, {HV - 1})] : index
  %w0_buf = scf.select %w0_is_b, %wb, %wa : buffer
  %w0_view = buffer.view %w0_buf[%origin] : buffer -> view<{HV}x{H}x{WT}>{S1}
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %x_first = vector.load %x_view[%x_row, %stage_col] : view<[%rows]x{H}xf16> -> vector<16xf16>
  %w0_first = vector.load %w0_view[%w0_row, %stage_col] : view<{HV}x{H}x{WT}> -> vector<16x{WT}>{W1F}'''.replace("{W0SEL}", W0SEL).replace("{W0R}", W0R).replace("{S1}", S1).replace("{W1F}", W1F)]
    if KS2:
        L.append("  %c4w = index.constant 4 : index\n  %c32k = index.constant 32 : index\n"
                 "  %khalf_g = index.div %bounded_subgroup, %c4w : index\n  %khalf = index.mul %khalf_g, %c32k : index")
    accs = [f"a{c}" for c in range(FR)]
    # loop-carried values: (result, init, type, yield); f16 weights carry x first so no two f16 operand types are adjacent (the gfx12
    # twin conversion rejects that pattern: it is how an MMA's operand types read)
    carry = [(f"%{a}_raw", f"%{a}_acc = %init", "vector<8xf32>", a) for a in accs]
    xw = [("%x_end", "%x_cur = %x_first", "vector<16xf16>", "%x_nx")] + [(f"%{w}_end", f"%{w}_cur = %{w}_first", WV, f"%{w}_nx") for w in slots]
    carry = (xw[:1] + carry + xw[1:]) if WT == "f16" else (carry + xw)
    L.append("  " + ", ".join(c[0] for c in carry) + " = scf.for %step = [%c0 to %k_steps step %c1]("
             + ", ".join(f"{c[1]} : {c[2]}" for c in carry) + ") -> (" + ", ".join(c[2] for c in carry) + ") {")
    srow = {"w0": W0R, "w1": "%s1_row"}
    L.append("    vector.store %x_cur, %x_stage_view[%stage_row, %stage_col] : vector<16xf16>, view<64x72xf16>")
    if WT == "f32":   # f32 weights round to f16 here; f16 weights are staged as loaded
        for w in slots:
            L.append(f"    %{w}_h = vector.fptrunc %{w}_cur : vector<16xf32> to vector<16xf16>")
    for w in slots:
        L.append(f"    vector.store {'%' + w + '_h' if WT == 'f32' else '%' + w + '_cur'}, %w_stage_view[{srow[w]}, %stage_col] : vector<16xf16>, view<{WR}x72xf16>")
    L.append(f'''    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %k_origin = index.mul %step, %c64 : index
    %k_next_raw = index.add %k_origin, %c64 : index
    %k_next = index.min %k_next_raw, %k_last : index
    %n_col = index.add %k_next, %stage_col : index
    %x_nx = vector.load %x_view[%x_row, %n_col] : view<[%rows]x{H}xf16> -> vector<16xf16>''')
    for w in slots:
        L.append(f"    %{w}_nx = vector.load %{w}_view[%{w}_row, %n_col] : view<{HV}x{H}x{WT}> -> {WV}")
    cur = {a: f"%{a}_acc" for a in accs}
    for c in range(FR):
        L.append(f"    %wr{c}_c = index.constant {c * 16} : index\n    %wr{c}_b = index.add %wave_col, %wr{c}_c : index\n    %wr{c} = index.add %wr{c}_b, %lane_row : index")
    for kk in range(2 if KS2 else 4):
        L.append((f"    %fk{kk}_c = index.constant {kk * 16} : index\n    %fk{kk}_v = index.add %khalf, %fk{kk}_c : index\n"
                  f"    %fk{kk} = index.assume %fk{kk}_v [range(%fk{kk}_v, 0, 48), multiple_of(%fk{kk}_v, 16)] : index\n") if KS2 else
                 f"    %fk{kk} = index.constant {kk * 16} : index")
        L.append(f"    %l{kk} = vector.fragment.load<lhs> %x_stage_view[%wave_row, %fk{kk}] shape [%c16, %c16] : view<64x72xf16> -> vector<16xf16>")
        for c in range(FR):
            L.append(f'''    %rv{c}_{kk} = vector.load %w_stage_view[%wr{c}, %fk{kk}] : view<{WR}x72xf16> -> vector<16xf16>
    %rf{c}_{kk} = vector.fragment<rhs> %rv{c}_{kk} shape [%c16, %c16] : vector<16xf16>
    %m{c}_{kk} = vector.mma %l{kk}, %rf{c}_{kk}, {cur[f"a{c}"]} : vector<16xf16>, vector<16xf16>, vector<8xf32>''')
            cur[f"a{c}"] = f"%m{c}_{kk}"
    L.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    L.append("    scf.yield " + ", ".join(cur[c[3]] if c[3] in cur else c[3] for c in carry) + " : " + ", ".join(c[2] for c in carry) + "\n  }")
    L.append(f'''  %inv_view = buffer.view %x_stage[%origin] : buffer -> view<64x16xf32>
  %writer = index.cmp ult, %workitem, %c64 : index
  scf.if %writer {{
    %bw = index.assume %workitem [range(%workitem, 0, 63)] : index
    %inv_row_value = index.add %row_origin, %bw : index
    %inv_row = index.assume %inv_row_value [lt(%inv_row_value, %rows)] : index
    %inverse = view.load %s_view[%inv_row, %c1] : view<[%rows]x2xf32> -> f32
    %inverse16 = vector.splat %inverse : vector<16xf32>
    vector.store %inverse16, %inv_view[%bw, %c0] : vector<16xf32>, view<64x16xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %inv = vector.fragment.load<result> %inv_view[%wave_row, %c0] shape [%c16, %c16] : view<64x16xf32> -> vector<8xf32>
  %is_b = index.cmp eq, %wave_col_group, %c1 : index
  %y_layout = encoding.layout.strided [%chv, %c1] : encoding<layout>
  %y_first = index.mul %row_origin, %chv : index
  %four = index.constant 4 : offset
  %y_offset = index.scale %y_first, %four : index, offset -> offset''')
    src = "raw"
    if KS2:   # waves 4-7 publish their K-half partials, waves 0-3 add them and store
        L.append(f"  %ks_bytes = index.constant {RT * NC * 4} : offset\n  %ks_buf = buffer.alloca<workgroup> align(16) %ks_bytes : buffer\n"
                 f"  %ks_view = buffer.view %ks_buf[%origin] : buffer -> view<{RT}x{NC}xf32>\n"
                 "  %k_hi = index.cmp eq, %khalf_g, %c1 : index\n  %k_lo = index.cmp eq, %khalf_g, %c0 : index")
        for c in range(FR):
            L.append(f"  %ksc{c}_c = index.constant {c * 16} : index\n  %ksc{c} = index.add %wave_col, %ksc{c}_c : index")
        L.append("  scf.if %k_hi {")
        for c in range(FR):
            L.append(f"    vector.fragment.store<result> %a{c}_raw, %ks_view[%wave_row, %ksc{c}] shape [%c16, %c16] : vector<8xf32>, view<{RT}x{NC}xf32>")
        L.append("  }\n  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
        for c in range(FR):
            L.append(f"  %kp{c} = vector.fragment.load<result> %ks_view[%wave_row, %ksc{c}] shape [%c16, %c16] : view<{RT}x{NC}xf32> -> vector<8xf32>\n"
                     f"  %a{c}_sum = vector.addf %a{c}_raw, %kp{c} : vector<8xf32>")
        src = "sum"
        L.append("  scf.if %k_lo {")
    for c in range(FR):
        L.append(f"  %v{c} = vector.mulf %a{c}_{src}, %inv : vector<8xf32>\n  %oc{c} = index.constant {c * 16} : index")
    for side, buf in (("then", "%yb"), ("else", "%ya")):
        L.append("  scf.if %is_b {" if side == "then" else "  } else {")
        L.append(f"    %y_{side} = buffer.view {buf}[%y_offset] : buffer -> view<64x{HV}xf32, %y_layout>")
        for c in range(FR):
            L.append(f"    vector.fragment.store<result> %v{c}, %y_{side}[%wave_row, %oc{c}] shape [%c16, %c16] : vector<8xf32>, view<64x{HV}xf32, %y_layout>")
    L.append("  }")
    if KS2:
        L.append("  } else {\n  }")
    L.append("  kernel.return\n}\n")
    gfx11 = "\n".join(L)
    if RT != 64:
        gfx11 = _row_tile(gfx11, RT, NRG, NCG, FR, HV)
    import gen_gemm_rdna4 as _r4
    return _r4.with_twins(gfx11)


def row_tile():
    """GDN_AB_RT (choice prefill.gdn.ab_rows): rows per workgroup of the f32-weight kernel (64, 32 or 16). The 64-row form runs one
    workgroup per 64 rows (35 for a 2208-row epoch on 40 CUs, latency-bound: 0.46 ms per layer on the Strix Halo); 32 / 16 rows run 2x / 4x
    the workgroups, each re-reading the 64 stacked weight rows from L2."""
    return int(os.environ.get("GDN_AB_RT", "64"))


def k_split():
    """GDN_AB_KSPLIT (choice prefill.gdn.ab_ksplit): see kernel(); only with a row tile whose waves 4-7 would repeat waves 0-3."""
    return os.environ.get("GDN_AB_KSPLIT", "0").strip().lower() not in ("", "0", "false", "no", "off")


def _row_tile(g, RT, NRG, NCG, FR, HV):
    def rep(old, new, count=1):
        nonlocal g
        assert g.count(old) >= 1, old
        g = g.replace(old, new) if count == 0 else g.replace(old, new, count)
    rep("  %row_tiles = index.div %rows, %c64 : index", f"  %crt = index.constant {RT} : index\n  %row_tiles = index.div %rows, %crt : index")
    rep("  %row_tile_count = index.div %rows, %c64 : index", f"  %crt = index.constant {RT} : index\n  %row_tile_count = index.div %rows, %crt : index")
    rep("  %wave_row_group = index.div %bounded_subgroup, %c2 : index\n  %wave_col_group = index.rem %bounded_subgroup, %c2 : index",
        f"  %cncg = index.constant {NCG} : index\n  %cnrg = index.constant {NRG} : index\n"
        "  %wave_rg_raw = index.div %bounded_subgroup, %cncg : index\n  %wave_row_group = index.rem %wave_rg_raw, %cnrg : index\n"
        "  %wave_col_group = index.rem %bounded_subgroup, %cncg : index")
    rep("[range(%wave_row_v, 0, 48)]", f"[range(%wave_row_v, 0, {RT - 16})]")
    rep("  %wave_col = index.mul %wave_col_group, %chv : index", f"  %cwc = index.constant {16 * FR} : index\n  %wave_col = index.mul %wave_col_group, %cwc : index")
    rep("  %row_origin = index.mul %row_group, %c64 : index", "  %row_origin = index.mul %row_group, %crt : index")
    rep("  %x_bytes = index.constant 9216 : offset", f"  %x_bytes = index.constant {RT * 144} : offset")
    g = "\n".join(l.replace("view<64x72xf16>", f"view<{RT}x72xf16>") if "%x_stage_view" in l else l for l in g.split("\n"))
    rep("  %x_row_value = index.add %row_origin, %stage_row : index",
        f"  %xs_row_v = index.rem %stage_row, %crt : index\n  %xs_row = index.assume %xs_row_v [range(%xs_row_v, 0, {RT - 1})] : index\n"
        "  %x_row_value = index.add %row_origin, %xs_row : index")
    rep("    vector.store %x_cur, %x_stage_view[%stage_row, %stage_col]", "    vector.store %x_cur, %x_stage_view[%xs_row, %stage_col]")
    g = g.replace("view<64x16xf32>", f"view<{RT}x16xf32>")
    rep("  %writer = index.cmp ult, %workitem, %c64 : index", "  %writer = index.cmp ult, %workitem, %crt : index")
    rep("    %bw = index.assume %workitem [range(%workitem, 0, 63)] : index", f"    %bw = index.assume %workitem [range(%workitem, 0, {RT - 1})] : index")
    rep("  %is_b = index.cmp eq, %wave_col_group, %c1 : index", "  %is_b = index.cmp uge, %wave_col, %chv : index\n  %wc_in = index.rem %wave_col, %chv : index")
    for c in range(FR):
        rep(f"  %oc{c} = index.constant {c * 16} : index", f"  %oc{c}_c = index.constant {c * 16} : index\n  %oc{c} = index.add %wc_in, %oc{c}_c : index")
    g = g.replace(f"view<64x{HV}xf32, %y_layout>", f"view<{RT}x{HV}xf32, %y_layout>")
    assert not any("64x72" in l for l in g.split("\n") if "%x_stage_view" in l)
    return g


def _kernel_q8(H, HV, fmt):
    """The Q8_0-weight kernel: the f32 kernel with each weight slot's 16-value load replaced by the Q8_0 half-block (codes + scale,
    carried through the loop) and the staging conversion by codes * d in F16 (one rounding, the value of the f32 path's fptrunc)."""
    assert fmt == "q8_0", fmt
    t = kernel(H, HV, "f32")
    gfx11 = t[: t.index("kernel.def target(")] if "kernel.def target(" in t else t
    name = NAMES[fmt]
    g = gfx11.replace(f'export("{NAME}") @{NAME}(', f'export("{name}") @{name}(')
    g = g.replace("  %w0_view = buffer.view %w0_buf[%origin] : buffer -> view<" + f"{HV}x{H}xf32>\n", "")
    g = g.replace("  %w1_view = buffer.view %wb[%origin] : buffer -> view<" + f"{HV}x{H}xf32>\n", "")
    consts = ("  %c32 = index.constant 32 : index\n" f"  %q8_row_blocks = index.constant {H // 32} : index\n  %q8_block_bytes = index.constant 34 : offset\n"
              "  %two_off = index.constant 2 : offset\n")
    g = g.replace("  %zero8 = vector.splatf 0.0 : vector<8xf32>\n", consts + "  %zero8 = vector.splatf 0.0 : vector<8xf32>\n", 1)
    first = (f"  %w0_first = vector.load %w0_view[%w0_row, %stage_col] : view<{HV}x{H}xf32> -> vector<16xf32>\n"
             f"  %w1_first = vector.load %w1_view[%w1_row, %stage_col] : view<{HV}x{H}xf32> -> vector<16xf32>")
    assert first in g
    g = g.replace(first, "  " + _q8_load("w0f", "%w0_buf", "%w0_row", "%stage_col") + "\n  " + _q8_load("w1f", "%wb", "%w1_row", "%stage_col"))
    loop_in = ", %w0_cur = %w0_first : vector<16xf32>, %w1_cur = %w1_first : vector<16xf32>) -> ("
    assert loop_in in g
    g = g.replace(loop_in, ", %w0_cd = %w0f_d : f16, %w0_cq = %w0f_q : vector<16xi8>, %w1_cd = %w1f_d : f16, %w1_cq = %w1f_q : vector<16xi8>) -> (")
    g = g.replace(", %x_end, %w0_end, %w1_end = scf.for", ", %x_end, %w0_end_d, %w0_end_q, %w1_end_d, %w1_end_q = scf.for")
    g = g.replace(", vector<16xf16>, vector<16xf32>, vector<16xf32>) {", ", vector<16xf16>, f16, vector<16xi8>, f16, vector<16xi8>) {")
    conv = ("    %w0_h = vector.fptrunc %w0_cur : vector<16xf32> to vector<16xf16>\n"
            "    %w1_h = vector.fptrunc %w1_cur : vector<16xf32> to vector<16xf16>\n")
    assert conv in g
    g = g.replace(conv, "".join(f"    %{w}_qf = vector.sitofp %{w}_cq : vector<16xi8> to vector<16xf16>\n    %{w}_ds = vector.splat %{w}_cd : vector<16xf16>\n"
                                f"    %{w}_h = vector.mulf %{w}_qf, %{w}_ds : vector<16xf16>\n" for w in ("w0", "w1")))
    nx = (f"    %w0_nx = vector.load %w0_view[%w0_row, %n_col] : view<{HV}x{H}xf32> -> vector<16xf32>\n"
          f"    %w1_nx = vector.load %w1_view[%w1_row, %n_col] : view<{HV}x{H}xf32> -> vector<16xf32>")
    assert nx in g
    g = g.replace(nx, "    " + _q8_load("w0n", "%w0_buf", "%w0_row", "%n_col").replace("\n    ", "\n    ") + "\n    "
                  + _q8_load("w1n", "%wb", "%w1_row", "%n_col"))
    y_old = ", %x_nx, %w0_nx, %w1_nx : "
    assert y_old in g
    g = g.replace(y_old, ", %x_nx, %w0n_d, %w0n_q, %w1n_d, %w1n_q : ")
    g = g.replace(", vector<16xf16>, vector<16xf32>, vector<16xf32>\n  }", ", vector<16xf16>, f16, vector<16xi8>, f16, vector<16xi8>\n  }")
    assert "xf32> -> vector<16xf32>" not in g.split("%zero8")[1].split("%inv_view")[0], "q8 ab: an f32 weight load left"
    import gen_gemm_rdna4 as _r4
    return _r4.with_twins(g)


_ALPHA = re.compile(r"(?m)^(?P<ind> *)kernel\.launch @g_mv_(?P<fmt>f32|q8_0|f16)_k(?P<k>\d+)_t4\[%nHV, %t\]\(%nHV, %t, %zero_i32, %h, (?P<wa>%walpha_(?P<l>\d+)), %galpha\) : \[index, index\]\(index, index, i32, buffer, (?P<va>view<\d+xi8>), buffer\)\n")


def fuse(text):
    """@llm_advance: per GDN layer, `scf.if %gemm { g_mv_f32_k<H>_t4(alpha) } else {...}` launches the GEMM instead, and the beta block's
    `scf.if %gemm { t4(beta) } else { E }` becomes `scf.if %ab_ngemm { E }`. Returns (text, layers)."""
    a = text.find("command.def public @llm_advance(")
    if a < 0:
        return text, 0
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    body = text[a:b]
    n, out, pos = 0, [], 0
    for m in _ALPHA.finditer(body):
        l = m.group("l")
        assert body[:m.start()].rstrip(" ").endswith("scf.if %gemm {\n"), f"ab: layer {l}: alpha launch not under scf.if %gemm"
        beta = re.compile(r"(?m)^(?P<ind> *)scf\.if %gemm \{\n *kernel\.launch @g_mv_" + m.group("fmt") + r"_k\d+_t4\[%nHV, %t\]\(%nHV, %t, %zero_i32, %h, %wbeta_" + l
                          + r", %gbeta\) : [^\n]*\n *\} else \{\n")
        bm = beta.search(body, m.end())
        assert bm, f"ab: layer {l}: beta block"
        USED.add(m.group("fmt"))
        launch = (f"{m.group('ind')}kernel.launch @{NAMES[m.group('fmt')]}[%tp](%tp, %h16, %s_h, {m.group('wa')}, %wbeta_{l}, %galpha, %gbeta) : "
                  f"[index](index, buffer, buffer, {m.group('va')}, {m.group('va')}, buffer, buffer)\n")
        if m.group("fmt") == "f16":
            # F16 weights: the beta block keeps its `scf.if %gemm { } else { ... }` shape (an empty then-branch), so decode.mv.cat still
            # recognises the decode-shaped beta matvec it folds into the row-concatenated launch
            beta_open = f"{bm.group('ind')}scf.if %gemm {{\n{bm.group('ind')}}} else {{\n"
        else:
            beta_open = f"{bm.group('ind')}scf.if %ab_ngemm {{\n"
        out.append(body[pos:m.start()] + launch + body[m.end():bm.start()] + beta_open)
        # the beta block's else branch stays; its closing `}` now closes scf.if %ab_ngemm (or the kept else)
        pos = bm.end()
        n += 1
    if not n:
        return text, 0
    body = "".join(out) + body[pos:]
    anchor = re.search(r"(?m)^  %gemm = index\.cmp uge, %t, %c64 : index\n", body)
    assert anchor, "ab: %gemm"
    body = body[:anchor.end()] + "  %ab_ngemm = index.cmp ult, %t, %c64 : index\n" + body[anchor.end():]
    body = _pad_rows(body)
    return text[:a] + body + text[b:], n


_TP_SIZED = ("scale_size", "h16_size", "galpha_size", "gbeta_size")   # the buffers the kernel reads / writes: %s_h, %h16, %galpha, %gbeta


def _pad_rows(body):
    """The kernel runs whole 64-row tiles (rows = %tp, the token count padded to 64). A drafting program has %tp and padded scratch
    (gen_draft.small_gemm); a no-draft @llm_advance has neither: define %tp after %t and size the kernel's four buffers for %tp rows
    (the padded rows are never read; the largest epoch, the prefill chunk, is already a multiple of 64)."""
    if re.search(r"(?m)^  %tp = ", body):
        return body
    t_def = "  %t = config.get @llm.tokens : index\n"
    assert t_def in body, "ab: %t"
    body = body.replace(t_def, t_def + "  %c63_tp = index.constant 63 : index\n  %c64_tp = index.constant 64 : index\n"
                        "  %tp_a = index.add %t, %c63_tp : index\n  %tp_b = index.div %tp_a, %c64_tp : index\n"
                        "  %tp = index.mul %tp_b, %c64_tp : index\n", 1)
    for s in _TP_SIZED:
        old = re.compile(r"(?m)^(  %" + s + r" = index\.scale )%t, ")
        assert old.search(body), f"ab: %{s}"
        body = old.sub(r"\g<1>%tp, ", body, count=1)
    return body
