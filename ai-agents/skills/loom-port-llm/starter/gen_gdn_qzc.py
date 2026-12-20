"""GDN_QZ_CONV (choice prefill.gdn.qz_conv; needs prefill.gdn.qkvz_split): the gated delta-net causal conv + SiLU and the q / k
inverse L2 norms in the epilogue of the 256-row qkv+gate GEMM (g_gemm_<fmt>_store_m256_qzc), instead of storing the raw qkv rows and
reading them back in g_gdn_conv (or g_gdn_conv_qkn) + g_gdn_qk_norm_lv.

A 128-column qkv tile is one head. The epilogue walks the tile in four passes of 64 rows: the two waves holding the pass's rows store
their result fragments into LDS (f32 [3 + 64, 128], the first three rows the previous pass's last three), then each wave convolves 8
rows (lane l: columns l + 32 m) with g_gdn_conv's tap order, applies SiLU, stores the conv output and, on q / k heads, reduces the
squares in g_gdn_qk_norm's order and stores the inverse norm. Bit-identical to the unfused kernels.

A row is convolved here when it is live and at least K-1 rows into both its tile and its span (its taps are then the K-1 rows above it
in the same tile and span). The other live rows (the first K-1 rows of each tile and of each span, whose taps cross a tile edge or
reach the span's history) go to g_gdn_conv_fix (gen_gdn_cq.kernel(fix=True)) after the GEMM. The raw qkv row is stored only where
something still reads it: the first and last K-1 rows of each tile (the fix-up kernel's taps) and the first and last K-1 rows of each
live span (the fix-up rows and g_gdn_conv_commit's history). The z tiles are unchanged.

kernel(k, name, new, C, HK, DK, K, eps) -> the _qzc kernel text from the _qz kernel text `k`.
fuse(text, C, HK, DK, K, eps) -> (text, layers): in @llm_advance each _qz launch becomes the _qzc launch; the layer's conv launch
(g_gdn_conv or g_gdn_conv_qkn) becomes `scf.if %huge { g_gdn_conv_fix } else { ... }` and its g_gdn_qk_norm_lv launch
`scf.if %huge { } else { ... }`.
"""
import os
import re


def on():
    return os.environ.get("GDN_QZ_CONV", "0").strip().lower() not in ("", "0", "false", "no", "off")


def epilogue(C, HK, DK, K, eps):
    """Lines replacing the qkv branch's 16 result stores. Uses the _qz kernel's %v{r}{c} / %oc{r}{c}, %wave_row_group, %row_origin,
    %out_origin, %workitem, %rows, %x_stage (>= (K-1+64) x 128 f32) and %w_stage (>= 1 KiB)."""
    assert DK == 128 and C % DK == 0, (DK, C)
    H = K - 1
    L = []
    a = L.append
    a(f"""    // GDN_QZ_CONV: conv + SiLU + q/k inverse norms of this head's rows (gen_gdn_qzc.py)
    %cv_true = scalar.constant true : i1
    %cv_zf = scalar.constant 0.0 : f32
    %cv_eps = scalar.constant {eps!r} : f32
    %cv_c0i = scalar.constant 0 : i32
    %cv_c1i = scalar.constant 1 : i32
    %cv_c2i = scalar.constant 2 : i32
    %cv_spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
    %cv_info = buffer.view %info[%origin] : buffer -> view<[%rows]x4xi32>
    %cv_row_v = index.add %row_origin, %workitem : index
    %cv_row = index.assume %cv_row_v [lt(%cv_row_v, %rows)] : index
    %cv_live32 = view.load %cv_info[%cv_row, 2] : view<[%rows]x4xi32> -> i32
    %cv_span32 = view.load %cv_info[%cv_row, 3] : view<[%rows]x4xi32> -> i32
    %cv_live = scalar.cmpi ne, %cv_live32, %cv_c0i : i32
    %cv_spanb = scalar.assume %cv_span32 [range(%cv_span32, 0, 8191)] : i32
    %cv_spanr = index.cast %cv_spanb : i32 to index
    %cv_span_s = scf.select %cv_live, %cv_spanr, %c0 : index
    %cv_span = index.assume %cv_span_s [range(%cv_span_s, 0, 8191)] : index
    %cv_act, %cv_len, %cv_st32, %cv_srow, %cv_first = func.call @g_gdn_span(%metadata, %cv_spans, %cv_span) : (buffer, index, index) -> (i1, index, i32, index, index)
    %cv_relok = index.cmp uge, %cv_row, %cv_first : index
    %cv_reld = index.sub %cv_row, %cv_first : index
    %cv_rel = scf.select %cv_relok, %cv_reld, %c0 : index
    %cv_ch = index.constant {H} : index
    %cv_cte = index.constant {256 - H} : index
    %cv_in_span = index.cmp uge, %cv_rel, %cv_ch : index
    %cv_in_tile = index.cmp uge, %workitem, %cv_ch : index
    %cv_int0 = scalar.andi %cv_in_span, %cv_in_tile : i1
    %cv_int = scalar.andi %cv_int0, %cv_live : i1
    %cv_relh = index.add %cv_rel, %cv_ch : index
    %cv_tail = index.cmp uge, %cv_relh, %cv_len : index
    %cv_edge0 = index.cmp ult, %workitem, %cv_ch : index
    %cv_edge1 = index.cmp uge, %workitem, %cv_cte : index
    %cv_edge = scalar.ori %cv_edge0, %cv_edge1 : i1
    %cv_headr = scalar.xori %cv_in_span, %cv_true : i1
    %cv_sp0 = scalar.ori %cv_headr, %cv_tail : i1
    %cv_sp = scalar.andi %cv_sp0, %cv_live : i1
    %cv_raw = scalar.ori %cv_edge, %cv_sp : i1
    %cv_fi = scf.select %cv_int, %cv_c1i, %cv_c0i : i32
    %cv_fr = scf.select %cv_raw, %cv_c2i, %cv_c0i : i32
    %cv_flag = scalar.addi %cv_fi, %cv_fr : i32
    %cv_lane_id = kernel.subgroup.lane.id : index
    %cv_lane = index.assume %cv_lane_id [range(%cv_lane_id, 0, 31)] : index
    %cv_wave = index.assume %bounded_subgroup [range(%bounded_subgroup, 0, 7)] : index
    %cv_wview = buffer.view %cw[%origin] : buffer -> view<{C}x{K}xf32>
    %cv_gs = buffer.view %gs[%origin] : buffer -> view<[%rows]x{C}xf32>
    %cv_gq = buffer.view %y[%origin] : buffer -> view<[%rows]x{C}xf32>
    %cv_ginv = buffer.view %ginv[%origin] : buffer -> view<[%rows]x{2 * HK}xf32>
    %cv_cqk = index.constant {2 * HK * DK} : index
    %cv_is_qk = index.cmp ult, %out_origin, %cv_cqk : index
    %cv_cdk = index.constant {DK} : index
    %cv_head = index.div %out_origin, %cv_cdk : index
    %cv_chk = index.constant {HK} : index
    %cv_is_q = index.cmp ult, %cv_head, %cv_chk : index
    %cv_khk = index.sub %cv_head, %cv_chk : index
    %cv_kh = scf.select %cv_is_q, %cv_head, %cv_khk : index
    %cv_sa = index.mul %cv_kh, %c2 : index
    %cv_sk = index.add %cv_sa, %c1 : index
    %cv_sv = scf.select %cv_is_q, %cv_sa, %cv_sk : index
    %cv_slot = index.assume %cv_sv [range(%cv_sv, 0, {2 * HK - 1})] : index
    %cv_leader = index.cmp eq, %cv_lane, %c0 : index""")
    for m in range(4):
        a(f"""    %cv_cl{m}_d = index.constant {32 * m} : index
    %cv_cl{m} = index.add %cv_lane, %cv_cl{m}_d : index
    %cv_chv{m} = index.add %out_origin, %cv_cl{m} : index
    %cv_c{m} = index.assume %cv_chv{m} [range(%cv_chv{m}, 0, {C - 1})] : index""")
        for j in range(K):
            a(f"    %cv_w{m}_{j} = view.load %cv_wview[%cv_c{m}, {j}] : view<{C}x{K}xf32> -> f32")
    a(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %cv_lds = buffer.view %x_stage[%origin] : buffer -> view<{H + 64}x128xf32>
    %cv_fl = buffer.view %w_stage[%origin] : buffer -> view<256xi32>
    view.store %cv_flag, %cv_fl[%workitem] : i32, view<256xi32>
    %cv_c8 = index.constant 8 : index
    %cv_wr0 = index.mul %cv_wave, %cv_c8 : index""")
    for r in range(4):
        a(f"    %cv_fr{r} = index.constant {H + 16 * r} : index")
    for p in range(4):
        a(f"""    %cv_p{p} = index.constant {p} : index
    %cv_isp{p} = index.cmp eq, %wave_row_group, %cv_p{p} : index
    scf.if %cv_isp{p} {{""")
        for r in range(4):
            for c in range(4):
                a(f"      vector.fragment.store<result> %v{r}{c}, %cv_lds[%cv_fr{r}, %oc{r}{c}] shape [%c16, %c16] : vector<8xf32>, view<{H + 64}x128xf32>")
        a("    }\n    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
        for i in range(8):
            s = f"{p}_{i}"
            a(f"""    %cv_li{s}_d = index.constant {i} : index
    %cv_li{s} = index.add %cv_wr0, %cv_li{s}_d : index
    %cv_tro{s} = index.constant {64 * p + i} : index
    %cv_trv{s} = index.add %cv_wr0, %cv_tro{s} : index
    %cv_tr{s} = index.assume %cv_trv{s} [range(%cv_trv{s}, 0, 255)] : index
    %cv_tkv{s} = index.add %row_origin, %cv_tr{s} : index
    %cv_tk{s} = index.assume %cv_tkv{s} [lt(%cv_tkv{s}, %rows)] : index
    %cv_f{s} = view.load %cv_fl[%cv_tr{s}] : view<256xi32> -> i32
    %cv_fa{s} = scalar.andi %cv_f{s}, %cv_c1i : i32
    %cv_fb{s} = scalar.andi %cv_f{s}, %cv_c2i : i32
    %cv_do{s} = scalar.cmpi ne, %cv_fa{s}, %cv_c0i : i32
    %cv_rw{s} = scalar.cmpi ne, %cv_fb{s}, %cv_c0i : i32""")
            for j in range(K):
                a(f"""    %cv_lr{s}_{j}_d = index.constant {j} : index
    %cv_lrv{s}_{j} = index.add %cv_li{s}, %cv_lr{s}_{j}_d : index
    %cv_lr{s}_{j} = index.assume %cv_lrv{s}_{j} [range(%cv_lrv{s}_{j}, 0, {H + 63})] : index""")
                for m in range(4):
                    a(f"    %cv_x{s}_{j}_{m} = view.load %cv_lds[%cv_lr{s}_{j}, %cv_cl{m}] : view<{H + 64}x128xf32> -> f32")
            a(f"    scf.if %cv_do{s} {{")
            for m in range(4):
                for j in range(K):
                    a(f"      %cv_a{s}_{m}_{j} = scalar.fmaf %cv_w{m}_{j}, %cv_x{s}_{j}_{m}, {'%cv_zf' if j == 0 else f'%cv_a{s}_{m}_{j - 1}'} : f32")
                a(f"""      %cv_g{s}_{m} = scalar.logisticf<afn> %cv_a{s}_{m}_{K - 1} : f32
      %cv_e{s}_{m} = scalar.mulf %cv_a{s}_{m}_{K - 1}, %cv_g{s}_{m} : f32
      view.store %cv_e{s}_{m}, %cv_gs[%cv_tk{s}, %cv_c{m}] : f32, view<[%rows]x{C}xf32>""")
            sq = "\n".join(f"        %cv_q{s}_{m} = scalar.fmaf %cv_e{s}_{m}, %cv_e{s}_{m}, {'%cv_zf' if m == 0 else f'%cv_q{s}_{m - 1}'} : f32" for m in range(4))
            a(f"""      scf.if %cv_is_qk {{
{sq}
        %cv_sum{s} = kernel.subgroup.reduce<addf> %cv_q{s}_3 : f32
        %cv_st{s} = scalar.addf %cv_sum{s}, %cv_eps : f32
        %cv_inv{s} = scalar.rsqrtf %cv_st{s} : f32
        scf.if %cv_leader {{
          view.store %cv_inv{s}, %cv_ginv[%cv_tk{s}, %cv_slot] : f32, view<[%rows]x{2 * HK}xf32>
        }}
      }}
    }}
    scf.if %cv_rw{s} {{""")
            for m in range(4):
                a(f"      view.store %cv_x{s}_{K - 1}_{m}, %cv_gq[%cv_tk{s}, %cv_c{m}] : f32, view<[%rows]x{C}xf32>")
            a("    }")
        if p < 3:   # the pass's last K-1 rows become the next pass's first K-1 rows
            a(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %cv_hw{p} = index.add %workitem, %c256 : index
    %cv_hb{p}_in = index.cmp ult, %cv_hw{p}, %cv_hn : index
    %cv_hb{p}_s = scf.select %cv_hb{p}_in, %cv_hw{p}, %c0 : index
    %cv_ha{p}_r = index.div %workitem, %c128 : index
    %cv_ha{p}_c = index.rem %workitem, %c128 : index
    %cv_hb{p}_r = index.div %cv_hb{p}_s, %c128 : index
    %cv_hb{p}_c = index.rem %cv_hb{p}_s, %c128 : index
    %cv_ha{p}_sr = index.add %cv_ha{p}_r, %cv_c64h : index
    %cv_hb{p}_sr = index.add %cv_hb{p}_r, %cv_c64h : index
    %cv_ha{p}_v = view.load %cv_lds[%cv_ha{p}_sr, %cv_ha{p}_c] : view<{H + 64}x128xf32> -> f32
    %cv_hb{p}_v = view.load %cv_lds[%cv_hb{p}_sr, %cv_hb{p}_c] : view<{H + 64}x128xf32> -> f32
    %cv_ha{p}_in = index.cmp ult, %workitem, %cv_hn : index
    scf.if %cv_ha{p}_in {{
      view.store %cv_ha{p}_v, %cv_lds[%cv_ha{p}_r, %cv_ha{p}_c] : f32, view<{H + 64}x128xf32>
    }}
    scf.if %cv_hb{p}_in {{
      view.store %cv_hb{p}_v, %cv_lds[%cv_hb{p}_r, %cv_hb{p}_c] : f32, view<{H + 64}x128xf32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")
    # constants the halo copy uses, defined before the passes
    i = next(n for n, ln in enumerate(L) if ln.startswith("    kernel.barrier<workgroup>"))
    L.insert(i, f"    %cv_hn = index.constant {H * 128} : index\n    %cv_c64h = index.constant 64 : index")
    return L


def kernel(k, name, new, C, HK, DK, K, eps):
    """_qz kernel text `k` (export `name`) -> `new`: extra operands (spans, metadata, info, conv weight, conv out, inverse norms) and
    the qkv branch's stores replaced by epilogue()."""
    def rep(a, b):
        nonlocal k
        assert k.count(a) == 1, (name, a, k.count(a))
        k = k.replace(a, b)
    rep(f'export("{name}") @{name}(', f'export("{new}") @{new}(')
    rep("%w: buffer, %y: buffer, %y2: buffer) {",
        "%w: buffer, %y: buffer, %y2: buffer, %spans_arg: index, %metadata: buffer, %info: buffer, %cw: buffer, %gs: buffer, %ginv: buffer) {")
    lines = k.split("\n")
    a = next(i for i, ln in enumerate(lines) if ln == "  } else {" and lines[i + 1].startswith("    %qzq_layout = "))
    b = a + 1 + 4 + 16
    assert all("vector.fragment.store<result>" in ln and "%qzq_layout" in ln for ln in lines[a + 5:b]) and lines[b] == "  }", (name, lines[b])
    return "\n".join(lines[:a + 1] + epilogue(C, HK, DK, K, eps) + lines[b:])


_QZ = re.compile(r"(?m)^(?P<ind> *)kernel\.launch @(?P<k>g_gemm_\w+_store_m256_qz)\[(?P<g>[^\]]*)\]\((?P<a>[^)]*), %gq, %gz\) : "
                 r"\[(?P<gt>[^\]]*)\]\((?P<at>[^)]*)\)\n")
_CONV = re.compile(r"(?m)^(?P<ind> *)kernel\.launch @g_gdn_conv(?:_qkn)?\[%t\]\(%t, %spans, (?P<layer>%layer_\d+), %metadata, %info, %origins, "
                   r"%arena, %gq, (?P<w>%conv_\d+), %gs(?:, %ginv)?\) : [^\n]*\n")
_QKN = re.compile(r"(?m)^(?P<ind> *)kernel\.launch @g_gdn_qk_norm_lv\[%t\]\(%t, %gs, %ginv, %info\) : [^\n]*\n")


def fuse(text, C, K):
    """@llm_advance only. Returns (text, layers, kernels): kernels = the _qz kernel names whose _qzc twin the program now launches."""
    a = text.find("command.def public @llm_advance(")
    if a < 0:
        return text, 0, set()
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    body = text[a:b]
    out, pos, n, used = [], 0, 0, set()
    for m in _QZ.finditer(body):
        cv = _CONV.search(body, m.end())
        assert cv, "qz_conv: no conv launch after the qkvz GEMM"
        nxt = _QZ.search(body, m.end())
        assert nxt is None or nxt.start() > cv.start(), "qz_conv: conv launch not before the next qkvz GEMM"
        w, ind = cv.group("w"), m.group("ind")
        used.add(m.group("k"))
        gemm = (f"{ind}kernel.launch @{m.group('k')}c[{m.group('g')}]({m.group('a')}, %gq, %gz, %spans, %metadata, %info, {w}, %gs, %ginv) : "
                f"[{m.group('gt')}]({m.group('at')}, index, buffer, buffer, view<{C * K}xf32>, buffer, buffer)\n")
        ci = cv.group("ind")
        conv = (f"{ci}scf.if %huge {{\n"
                f"{ci}  kernel.launch @g_gdn_conv_fix[%t, %spans](%t, %spans, {cv.group('layer')}, %metadata, %info, %origins, %arena, %gq, {w}, %gs, %ginv) : "
                f"[index, index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<{C * K}xf32>, buffer, buffer)\n"
                f"{ci}}} else {{\n{ci}  {cv.group(0)[len(ci):]}{ci}}}\n")
        seg = body[cv.end():nxt.start() if nxt else len(body)]
        q = _QKN.search(seg)
        if q:   # unfused q/k norm: skipped in 256-row epochs (the epilogue and g_gdn_conv_fix wrote %ginv)
            qi = q.group("ind")
            seg = seg[:q.start()] + f"{qi}scf.if %huge {{\n{qi}}} else {{\n{qi}  {q.group(0)[len(qi):]}{qi}}}\n" + seg[q.end():]
        else:
            assert "g_gdn_conv_qkn" in cv.group(0), "qz_conv: no q/k norm launch after the conv"
        out.append(body[pos:m.start()] + gemm + body[m.end():cv.start()] + conv + seg)
        pos = nxt.start() if nxt else len(body)
        n += 1
    if not n:
        return text, 0, set()
    body = "".join(out) + body[pos:]
    return text[:a] + body + text[b:], n, used
