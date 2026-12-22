"""GDN_CONV_QKN (choice prefill.gdn.conv_qkn): the gated delta-net causal conv + SiLU and the q / k inverse L2 norms of GEMM-shape
epochs as one token-tiled launch, g_gdn_conv_qkn, instead of g_gdn_conv + g_gdn_qk_norm_lv.

g_gdn_conv runs one workgroup per token and reads each qkv input row K times (once per tap, from four different workgroups), with a
per-element branch per tap; g_gdn_qk_norm_lv then reads the q / k half of the conv output again. Here one wave owns one 128-channel
head (lane l: channels l + 32 m) for U consecutive tokens: it loads the U + K - 1 input rows its taps touch once (all loads before any
store), computes the U conv outputs with the same tap order (fma w0 x[t-3], w1 x[t-2], w2 x[t-1], w3 x[t]) and the same history /
fresh-slot rule per token as g_gdn_conv, stores them, and for q / k heads reduces the squares in g_gdn_qk_norm's order (lane l sums
channels l + 32 m in m order, one subgroup reduction, + eps, rsqrt) and stores the inverse norm in its slot (2 kh for q, 2 kh + 1 for k).
Bit-identical to the two kernels. The history commit (g_gdn_conv_commit) is unchanged and still runs after it.

kernel(cfg, eps) -> kernel text (arch-neutral: no WMMA, the same text serves gfx11 and gfx12).
fuse(text) -> (text, layers): in @llm_advance each GDN layer's g_gdn_conv launch becomes `scf.if %gemm { g_gdn_conv_qkn } else
{ g_gdn_conv }` and the GEMM branch of its q / k norm launch is emptied.
"""
import os
import re

NAME = "g_gdn_conv_qkn"
NAME_FIX = "g_gdn_conv_fix"


def on():
    return os.environ.get("GDN_CONV_QKN", "0").strip().lower() not in ("", "0", "false", "no", "off")


def tokens_per_wave():
    return int(os.environ.get("GDN_CONV_QKN_U", "8"))


def kernel(cfg, eps, fix=False):
    """fix=True: g_gdn_conv_fix, the rows gen_gdn_qzc's GEMM epilogue leaves (rows 0 .. K-2 of each 256-row tile and of each span):
    workgroups (tokens / 256 + spans) x heads, each K-1 tokens from a tile's first row or a span's first row (a row both kinds cover is
    written twice with the same value). The launch takes the spans count as a second config operand."""
    from gen_gdn import gdn_geometry
    G = gdn_geometry(cfg)
    HK, DK, DV, K, C = G["HK"], G["DK"], G["DV"], G["K"], G["C"]
    NG = len(cfg["recurrent_layers"])
    SB, LB = G["state_bytes"], G["layer_bytes"]
    assert DK == DV and DK % 32 == 0 and C % DK == 0, (DK, DV, C)
    RK = DK // 32
    NH = C // DK                  # 128-channel heads: q (HK), k (HK), v (HV)
    WPG = 8                       # waves (heads) per workgroup
    NHG = (NH + WPG - 1) // WPG
    U = K - 1 if fix else tokens_per_wave()
    name = NAME_FIX if fix else NAME
    R = U + K - 1                 # input rows touched: t0 - (K-1) .. t0 + U - 1
    L = []
    a = L.append
    # ---- input rows (every load before any store)
    for i in range(R):
        d = i - (K - 1)           # row t0 + d
        if d < 0:
            a(f"""  %rb{i} = index.constant {-d} : index
  %rok{i} = index.cmp uge, %t0, %rb{i} : index
  %rs{i} = index.sub %t0, %rb{i} : index
  %rsel{i} = scf.select %rok{i}, %rs{i}, %c0 : index""")
        else:
            a(f"""  %rd{i} = index.constant {d} : index
  %ra{i} = index.add %t0, %rd{i} : index
  %rok{i} = index.cmp ult, %ra{i}, %tokens : index
  %rsel{i} = scf.select %rok{i}, %ra{i}, %tlast : index""")
        a(f"  %row{i} = index.assume %rsel{i} [lt(%rsel{i}, %tokens)] : index")
        for m in range(RK):
            a(f"  %x{i}_{m} = view.load %qkv_view[%row{i}, %ch{m}] : view<[%tokens]x{C}xf32> -> f32")
    loads = "\n".join(L)
    # ---- per token u, phase A (every load before any store: Loom orders a global load after earlier global stores): the token's
    # span record, history slot and tap inputs (row values, or the reader slot's history / zeros at a span start, g_gdn_conv's rule)
    pa, pb = [], []
    for u in range(U):
        A = []
        b = A.append
        b(f"""  %tu{u}_d = index.constant {u} : index
  %tu{u}_v = index.add %t0, %tu{u}_d : index
  %tu{u}_in = index.cmp ult, %tu{u}_v, %tokens : index
  %tu{u}_s = scf.select %tu{u}_in, %tu{u}_v, %tlast : index
  %token{u} = index.assume %tu{u}_s [lt(%tu{u}_s, %tokens)] : index
  %live32_{u} = view.load %info_view[%token{u}, 2] : view<[%tokens]x4xi32> -> i32
  %span32_{u} = view.load %info_view[%token{u}, 3] : view<[%tokens]x4xi32> -> i32
  %live_raw{u} = scalar.cmpi ne, %live32_{u}, %c0_i32 : i32
  %ok{u} = scalar.andi %tu{u}_in, %live_raw{u} : i1
  %span_bound{u} = scalar.assume %span32_{u} [range(%span32_{u}, 0, 8191)] : i32
  %span_raw{u} = index.cast %span_bound{u} : i32 to index
  %span_sel{u} = scf.select %ok{u}, %span_raw{u}, %c0 : index
  %span{u} = index.assume %span_sel{u} [range(%span_sel{u}, 0, 8191)] : index
  %active{u}, %length{u}, %start32_{u}, %srow{u}, %first{u} = func.call @g_gdn_span(%metadata, %spans, %span{u}) : (buffer, index, index) -> (i1, index, i32, index, index)
  %reader{u}, %writer{u}, %fresh{u} = func.call @g_gdn_slots(%origins, %srow{u}, %start32_{u}, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
  %history_at{u} = index.add %reader{u}, %history_skip : offset
  %hist_view{u} = buffer.view %arena[%history_at{u}] : buffer -> view<{K - 1}x{C}xf32>
  %relok{u} = index.cmp uge, %token{u}, %first{u} : index
  %rel_d{u} = index.sub %token{u}, %first{u} : index
  %rel_s{u} = scf.select %relok{u}, %rel_d{u}, %c0 : index
  %rel{u} = index.assume %rel_s{u} [range(%rel_s{u}, 0, 8191)] : index
  %notok{u} = scalar.xori %ok{u}, %true : i1
  %nohist{u} = scalar.ori %fresh{u}, %notok{u} : i1""")
        if fix:   # tile groups: every live row; span groups: live rows K-1 or more into their tile, fewer than K-1 into their span
            b(f"""  %fx_tr{u} = index.rem %token{u}, %c256 : index
  %fx_te{u} = index.cmp uge, %fx_tr{u}, %ckm1 : index
  %fx_rh{u} = index.cmp ult, %rel{u}, %ckm1 : index
  %fx_a{u} = scalar.andi %fx_te{u}, %fx_rh{u} : i1
  %fx_b{u} = scalar.andi %fx_a{u}, %sg_act : i1
  %fx_s{u} = scalar.ori %is_tg, %fx_b{u} : i1
  %okf{u} = scalar.andi %ok{u}, %fx_s{u} : i1""")
        for j in range(K - 1):
            b(f"""  %has_rel{j}_{u} = index.cmp uge, %rel{u}, %back{j} : index
  %has_token{j}_{u} = index.cmp uge, %token{u}, %back{j} : index
  %has{j}_{u} = scalar.andi %has_rel{j}_{u}, %has_token{j}_{u} : i1
  %hk{j}b_{u} = index.add %hk{j}a, %rel{u} : index
  %hkc{j}_{u} = index.cmp ule, %hk{j}b_{u}, %ckm2 : index
  %hks{j}_{u} = scf.select %hkc{j}_{u}, %hk{j}b_{u}, %c0 : index
  %hk{j}_{u} = index.assume %hks{j}_{u} [range(%hks{j}_{u}, 0, {K - 2})] : index""")
            for m in range(RK):
                b(f"""  %xv{j}_{m}_{u} = scf.if %has{j}_{u} -> (f32) {{
    scf.yield %x{u + j}_{m} : f32
  }} else {{
    %hh{j}_{m}_{u} = scf.if %nohist{u} -> (f32) {{
      scf.yield %zero_f : f32
    }} else {{
      %hv{j}_{m}_{u} = view.load %hist_view{u}[%hk{j}_{u}, %ch{m}] : view<{K - 1}x{C}xf32> -> f32
      scf.yield %hv{j}_{m}_{u} : f32
    }}
    scf.yield %hh{j}_{m}_{u} : f32
  }}""")
        pa.append("\n".join(A))
        # phase B: taps in g_gdn_conv's order, SiLU, store; q / k heads: g_gdn_qk_norm's reduction
        B = [f"  scf.if %{'okf' if fix else 'ok'}{u} {{"]
        for m in range(RK):
            for j in range(K):
                xv = f"%x{u + j}_{m}" if j == K - 1 else f"%xv{j}_{m}_{u}"
                B.append(f"    %acc{j}_{m}_{u} = scalar.fmaf %w{m}_{j}, {xv}, {'%zero_f' if j == 0 else f'%acc{j - 1}_{m}_{u}'} : f32")
            B.append(f"""    %sig{m}_{u} = scalar.logisticf<afn> %acc{K - 1}_{m}_{u} : f32
    %e{m}_{u} = scalar.mulf %acc{K - 1}_{m}_{u}, %sig{m}_{u} : f32
    view.store %e{m}_{u}, %out_view[%token{u}, %ch{m}] : f32, view<[%tokens]x{C}xf32>""")
        sq = "\n".join(f"      %s{m}_{u} = scalar.fmaf %e{m}_{u}, %e{m}_{u}, {'%zero_f' if m == 0 else f'%s{m - 1}_{u}'} : f32" for m in range(RK))
        B.append(f"""    scf.if %is_qk {{
{sq}
      %sum{u} = kernel.subgroup.reduce<addf> %s{RK - 1}_{u} : f32
      %stable{u} = scalar.addf %sum{u}, %eps : f32
      %inv{u} = scalar.rsqrtf %stable{u} : f32
      scf.if %leader {{
        view.store %inv{u}, %inv_view[%token{u}, %slot] : f32, view<[%tokens]x{2 * HK}xf32>
      }}
    }}
  }}""")
        pb.append("\n".join(B))
    toks = pa + pb
    wl = "\n".join(f"  %w{m}_{j} = view.load %w_view[%ch{m}, {j}] : view<{C}x{K}xf32> -> f32" for m in range(RK) for j in range(K))
    chs = "\n".join(f"""  %chd{m} = index.constant {32 * m} : index
  %chl{m} = index.add %lane, %chd{m} : index
  %chv{m} = index.add %base, %chl{m} : index
  %ch{m} = index.assume %chv{m} [range(%chv{m}, 0, {C - 1})] : index""" for m in range(RK))
    backs = "\n".join(f"""  %back{j} = index.constant {K - 1 - j} : index
  %hk{j}a = index.constant {j} : index""" for j in range(K - 1))
    head_open = f"  %hok = index.cmp ult, %hv, %cnh : index\n  scf.if %hok {{\n" if NH % WPG else ""
    head_close = "  }\n" if NH % WPG else ""
    if fix:
        cfg_sig, grid = "(%tokens: index, %spans: index)", """  %c256r = index.constant 256 : index
  %rtiles = index.div %tokens, %c256r : index
  %tiles = index.add %rtiles, %spans : index"""
        t0 = f"""  %c256 = index.constant 256 : index
  %rt = index.div %tokens, %c256 : index
  %is_tg = index.cmp ult, %tile, %rt : index
  %sg_raw = index.sub %tile, %rt : index
  %sg_sel = scf.select %is_tg, %c0, %sg_raw : index
  %sg = index.assume %sg_sel [lt(%sg_sel, %spans)] : index
  %sg_act, %sg_len, %sg_st, %sg_row, %sg_first = func.call @g_gdn_span(%metadata, %spans, %sg) : (buffer, index, index) -> (i1, index, i32, index, index)
  %t0_tile = index.mul %tile, %c256 : index
  %t0 = scf.select %is_tg, %t0_tile, %sg_first : index
  %ckm1 = index.constant {K - 1} : index"""
    else:
        cfg_sig, grid = "(%tokens: index)", """  %cu = index.constant {U} : index
  %cum1 = index.constant {U - 1} : index
  %tpad = index.add %tokens, %cum1 : index
  %tiles = index.div %tpad, %cu : index""".replace("{U}", str(U)).replace("{U - 1}", str(U - 1))
        t0 = "  %t0 = index.mul %tile, %cu : index"
    return f"""
// GDN_CONV_QKN: causal conv + SiLU (g_gdn_conv) and the q / k inverse norms (g_gdn_qk_norm) of {U} tokens x one {DK}-channel head per wave.
kernel.def export("{name}") @{name}{cfg_sig} {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
{grid}
  %chg = index.constant {NHG} : index
  kernel.launch.config workgroups(%tiles, %chg, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %qkv: buffer, %weight: buffer, %out: buffer, %inverse: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NG - 1})] : index
  %tile = kernel.workgroup.id<x> : index
  %hgrp = kernel.workgroup.id<y> : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {WPG - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %true = scalar.constant true : i1
  %eps = scalar.constant {eps!r} : f32
  %cwpg = index.constant {WPG} : index
  %cnh = index.constant {NH} : index
  %ckm2 = index.constant {K - 2} : index
  %cu = index.constant {U} : index
  %c1i = index.constant 1 : index
{t0}
  %tlast = index.sub %tokens, %c1i : index
  %hg8 = index.mul %hgrp, %cwpg : index
  %hv = index.add %hg8, %wave : index
{head_open}  %head = index.assume %hv [range(%hv, 0, {NH - 1})] : index
  %cdk = index.constant {DK} : index
  %base = index.mul %head, %cdk : index
  %chk = index.constant {HK} : index
  %cqk = index.constant {2 * HK} : index
  %is_qk = index.cmp ult, %head, %cqk : index
  %is_q = index.cmp ult, %head, %chk : index
  %kh_k = index.sub %head, %chk : index
  %kh = scf.select %is_q, %head, %kh_k : index
  %c2 = index.constant 2 : index
  %slot_a = index.mul %kh, %c2 : index
  %slot_k = index.add %slot_a, %c1i : index
  %slot_v = scf.select %is_q, %slot_a, %slot_k : index
  %slot = index.assume %slot_v [range(%slot_v, 0, {2 * HK - 1})] : index
  %leader = index.cmp eq, %lane, %c0 : index
  %layer_stride = index.constant {LB} : offset
  %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
  %history_skip = index.constant {SB} : offset
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %qkv_view = buffer.view %qkv[%zero] : buffer -> view<[%tokens]x{C}xf32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{C}xf32>
  %w_view = buffer.view %weight[%zero] : buffer -> view<{C}x{K}xf32>
  %inv_view = buffer.view %inverse[%zero] : buffer -> view<[%tokens]x{2 * HK}xf32>
{backs}
{chs}
{wl}
{loads}
{chr(10).join(toks)}
{head_close}  kernel.return
}}
"""


_CONV = re.compile(r"(?m)^(?P<ind> *)kernel\.launch @g_gdn_conv\[%t\]\(%t, %spans, (?P<layer>%layer_\d+), %metadata, %info, %origins, %arena, "
                   r"(?P<q>%\w+), (?P<w>%conv_\d+), (?P<out>%\w+)\) : \[index\]\(index, index, index, buffer, buffer, buffer, buffer, buffer, "
                   r"(?P<wt>view<\d+xf32>), buffer\)\n")
_QKN = re.compile(r"(?m)^(?P<ind> *)scf\.if %gemm \{\n *kernel\.launch @g_gdn_qk_norm_lv\[%t\]\(%t, (?P<x>%\w+), (?P<inv>%\w+), %info\) : "
                  r"\[index\]\(index, buffer, buffer, buffer\)\n(?P<tail> *\} else \{\n| *\}\n)")


def fuse(text):
    """@llm_advance only (GEMM-shape epochs exist there). Returns (text, layers)."""
    a = text.find("command.def public @llm_advance(")
    if a < 0:
        return text, 0
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    body = text[a:b]
    out, pos, n = [], 0, 0
    for m in _CONV.finditer(body):
        q = _QKN.search(body, m.end())
        assert q, f"conv_qkn: no g_gdn_qk_norm_lv after {m.group('layer')}"
        assert q.group("x") == m.group("out"), (q.group("x"), m.group("out"))
        nxt = _CONV.search(body, m.end())
        assert nxt is None or nxt.start() > q.start(), f"conv_qkn: {m.group('layer')}: qk norm not before the next conv"
        ind = m.group("ind")
        new = (f"{ind}scf.if %gemm {{\n"
               f"{ind}  kernel.launch @{NAME}[%t](%t, %spans, {m.group('layer')}, %metadata, %info, %origins, %arena, {m.group('q')}, {m.group('w')}, "
               f"{m.group('out')}, {q.group('inv')}) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, {m.group('wt')}, buffer, buffer)\n"
               f"{ind}}} else {{\n{ind}  {m.group(0)[len(ind):]}{ind}}}\n")
        qi = q.group("ind")
        # decode.gdn.rec_qk leaves no else branch (the short spans' recurrence normalizes q / k itself): the whole block goes
        keep = f"{qi}scf.if %gemm {{\n{qi}}} else {{\n" if "else" in q.group("tail") else ""
        out.append(body[pos:m.start()] + new + body[m.end():q.start()] + keep)
        pos = q.end()
        n += 1
    if not n:
        return text, 0
    body = "".join(out) + body[pos:]
    return text[:a] + body + text[b:], n
