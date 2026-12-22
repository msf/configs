"""Gemma-4-E2B opt-in performance passes (all default OFF; legacy programs byte-identical when unset).

Env switches:
  QUANT_Q8_FAST=1       wave-coalesced 100%-bit-exact g_quant_q8 + prune dead g_quant_q8 launches (70 PLE calls/step)
  POST_ADD_DEAD_NORM=1  post-FFN g_post_add[_lv] when PLE overwrites %h right after (saves 35 dead RMSNorms/step)
  MV_F32_PACK=1         coalesced full-wave F32 matvecs for K=256 (4 rows/wave) and K=1536 (1 row/wave)
  MV_F32_PACK_T=1       fully unrolled K-loop (all weight loads in flight) for the multi-token _t4 f32 matvecs (bit-exact); _U1=1 same for single-token
  PRUNE_SHARED_GATHER=1 gather <=16 span-tail rows at kv_shared_from in @llm_advance prefill, run shared layers on them
  GD512_MT=1            multi-token span-sharing in gd512_attention_split for pos >= 4096 (bit-exact, 2..4 tokens)
Decode/verify launch fusions (bit-exact; only the int8-matvec decode branches change, GEMM/prefill launches stay as they are):
  QKV_FUSE=1            q, k and v matvecs of a layer in one launch (g_mv3_*): -30 launches per decode/verify step
  NORM_Q8_FUSE=1        g_post_add_norm[_s] + the g_quant_q8 of its %h row in one kernel (*_q8): -69 (-68 in @llm_advance)
  PLE_GATE_FUSE=1       PLE inp_gate f32 matvec + g_ple_gate in one kernel (*_pg): -35
  AS_NORM_FUSE=1        assistant g_as_norm chains + g_quant_q8 in one kernel (g_as_norm[2]_q8): -17 per proposal round
  GD_SHORT=1            short-context decode attention (gd256/gd512_attention_split): each wave scores 4-8 keys for all
                        8 query heads (K/V read and converted once per workgroup, no key loop, no 16-way serial loads),
                        in-workgroup LDS merge -> the same split partials, so the combine is unchanged. Taken per token
                        when visible <= GD_SHORT_D256_MAX (2048) / GD_SHORT_D512_MAX (512); longer tokens run the
                        kernel's previous body. Reordered sums (not bit-exact), within the ktest tolerance.
  GD_SHORT_FUSE=1       gd256: the combine runs in the last-arriving split workgroup (device-scope atomic counter per
                        token, zeroed once per command by gd_ctr_zero): one launch per d256 layer instead of two.
  GD_SHORT2=1           d256 sliding layers: gd256s2_attention_split (one wave per 8-key split, <= 64 splits, no
                        in-workgroup merge) + gd256s2_attention_combine (all partial loads at once). Reordered sums.
  GD512_SMAX=N          at most N (default 64) split-K partials per token for the head_dim-512 decode attention (more
                        workgroups at long context; partial buffers sized to match). Reorders the softmax sums vs 64.
  GD512_WMMA=1          gfx11: WMMA flash-decode split for visible >= GD512_WMMA_FROM (4096) on global layers: one
                        workgroup per (aligned group of <= 4 same-row consecutive tokens, split) reads each K/V byte
                        once (b128 loads, staged in LDS), S^T = K Q^T and O^T += V^T P^T on 16x16x16 f16 WMMA for all
                        8 heads x tokens. 16-key page-aligned splits; a token's result does not depend on its span.
                        gfx12 keeps the scalar kernels (`_rdna4` twins). GD512_WMMA_BMIN: min 16-key blocks per split (2).
  GD512_PCOMB=1         gd512_attention_combine with all partial loads in flight (8 waves per token-head, subgroup
                        max/denominator, wave sums in fixed order through LDS). Reordered sums.
Prefill producer fusions (lane L6; GEMM epochs of @llm_advance; bit-exact; see section 8):
  NORM_S_RS=1           layer-end g_post_add_norm_s_lv writes the next layer's h16 + row scales (no f32 h, no row-scale pass)
  POST_ADD_RS=1         post-FFN g_post_add_lv writes the PLE inp_gate GEMM's h16 + row scales (no row-scale re-read of x)
  PLE_GATE_RS=1         g_ple_gate_lv writes the PLE proj GEMM's o16 + row scales (no gated f32 pg, no row-scale pass)
  ATTN_O16=1            prefill attention stores o as f16 into %o16 + g_unit_scales_lv (no f32 o, no row-scale pass)
"""
import os
import re


def on(name):
    return os.environ.get(name, "0").strip().lower() not in ("", "0", "false", "no", "off")


# ======================================================================================================================
# 1. Wave-coalesced bit-exact g_quant_q8 + dead g_quant_q8 launch elimination
# ======================================================================================================================
FAST_QUANT_Q8 = r"""// Planar Q8 activations (wave-per-group, 100% coalesced, bit-exact with scalar g_quant_q8):
// 4 waves (128 threads) per workgroup; each wave quantizes one 32-element group (1 float per lane).
kernel.def export("g_quant_q8") @g_quant_q8(%rows: index, %width: index) {
  %c1 = index.constant 1 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c32 = index.constant 32 : index
  %c128 = index.constant 128 : index
  %groups = index.div %width, %c32 : index
  %gp = index.add %groups, %c3 : index
  %wgs = index.div %gp, %c4 : index
  kernel.launch.config workgroups(%wgs, %rows, %c1) workgroup_size(%c128, %c1, %c1) : index
} launch(%rows_arg: index, %width_arg: index, %x: buffer, %xq: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 32, 262144), multiple_of(%width_arg, 32)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c4 = index.constant 4 : index
  %c32 = index.constant 32 : index
  %zero_f = scalar.constant 0.0 : f32
  %c127 = scalar.constant 127.0 : f32
  %groups = index.div %width, %c32 : index
  %wg = kernel.workgroup.id<x> : index
  %row_id = kernel.workgroup.id<y> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 3)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %gbase = index.mul %wg, %c4 : index
  %gi = index.add %gbase, %wave : index
  %ok = index.cmp ult, %gi, %groups : index
  scf.if %ok {
    %g = index.assume %gi [lt(%gi, %groups)] : index
    %x_view = buffer.view %x[%zero] : buffer -> view<[%rows]x[%groups]x32xf32>
    %q_view = buffer.view %xq[%zero] : buffer -> view<[%rows]x[%groups]x32xi8>
    %m_bytes = index.cast %width : index to offset
    %m_off = index.scale %rows, %m_bytes : index, offset -> offset
    %m_view = buffer.view %xq[%m_off] : buffer -> view<[%rows]x[%groups]x2xf32>
    %v = view.load %x_view[%row, %g, %lane] : view<[%rows]x[%groups]x32xf32> -> f32
    %a = scalar.absf %v : f32
    %amax0 = kernel.subgroup.reduce<maxnumf> %a : f32
    %amax = scalar.maxnumf %amax0, %zero_f : f32
    %d = scalar.divf %amax, %c127 : f32
    %nz = scalar.cmpf one, %amax, %zero_f : f32
    %sc = scalar.divf %v, %d : f32
    %rd = scalar.roundf %sc : f32
    %rs = scf.select %nz, %rd, %zero_f : f32
    %qi = scalar.fptosi %rs : f32 to i32
    %q = scalar.trunci %qi : i32 to i8
    view.store %q, %q_view[%row, %g, %lane] : i8, view<[%rows]x[%groups]x32xi8>
    %qsi = kernel.subgroup.reduce<addi> %qi : i32
    %lead = index.cmp eq, %lane, %c0 : index
    scf.if %lead {
      %qsf = scalar.sitofp %qsi : i32 to f32
      %dh = scalar.fptrunc %d : f32 to f16
      %da = scalar.extf %dh : f16 to f32
      %meta = vector.from_elements %da, %qsf : vector<2xf32>
      vector.store %meta, %m_view[%row, %g, %c0] : vector<2xf32>, view<[%rows]x[%groups]x2xf32>
    }
  }
  kernel.return
}
"""


def _prune_dead_quant_in_cmd(body):
    """Drop `else { kernel.launch @g_quant_q8(... -> %buf) }` when %buf is never read before being overwritten or cmd end."""
    pat = re.compile(
        r"(\} else \{\n\s*kernel\.launch @g_quant_q8\[[^\]]*\]\([^,]+, [^,]+, [^,]+, (%\w+)\) : \[index, index\]\(index, index, buffer, buffer\)\n\s*\})"
    )
    out = []
    pos = 0
    dropped = 0
    for m in pat.finditer(body):
        buf = m.group(2)
        after = body[m.end():]
        # Scan until the next g_quant_q8 writing the SAME buf, or next layer marker, or command.return
        stop = len(after)
        for s_pat in (
            rf"kernel\.launch @g_quant_q8\[[^\]]*\]\([^)]*, {re.escape(buf)}\)",
            r"// ---- layer \d+",
            r"\bcommand\.return\b",
        ):
            sm = re.search(s_pat, after)
            if sm and sm.start() < stop:
                stop = sm.start()
        window = after[:stop]
        if not re.search(rf"{re.escape(buf)}\b", window):
            out.append(body[pos:m.start()])
            out.append("}")
            pos = m.end()
            dropped += 1
    out.append(body[pos:])
    return "".join(out), dropped


def fast_quant_q8(text):
    if not on("QUANT_Q8_FAST"):
        return text
    # Replace @g_quant_q8 definition
    a = text.find('kernel.def export("g_quant_q8")')
    if a >= 0:
        b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
        text = text[:a] + FAST_QUANT_Q8 + text[b:]
    # Prune dead g_quant_q8 launches inside command.def blocks
    parts = re.split(r"(?m)^(?=command\.def )", text)
    total = 0
    for i in range(1, len(parts)):
        parts[i], n = _prune_dead_quant_in_cmd(parts[i])
        total += n
    print(f"e2b_opt fast_quant_q8: replaced g_quant_q8, pruned {total} dead launches")
    return "".join(parts)


# ======================================================================================================================
# 2. Eliminate dead second RMSNorm in post-FFN g_post_add_norm (when PLE immediately overwrites %h)
# ======================================================================================================================
def _post_add_kernels(H, eps, post_eps):
    base = f"""
// x = x + rmsnorm(y) * post_w (no dead second norm: PLE overwrites %h right after).
kernel.def export("g_post_add") @g_post_add(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %y: buffer, %pw: buffer, %x: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [range(%token_id, 0, 2147483646), lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256i = index.constant 256 : index
  %width = index.constant {H} : index
  %zero_f = scalar.constant 0.0 : f32
  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %pw_view = buffer.view %pw[%zero] : buffer -> view<{H}xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %py_sq = scf.for %c0v = [%lane to %width step %c256i](%acc = %zero_f : f32) -> (f32) {{
    %c = index.assume %c0v [range(%c0v, 0, {H - 1})] : index
    %yv = view.load %y_view[%token, %c] : view<[%tokens]x{H}xf32> -> f32
    %next = scalar.fmaf %yv, %yv, %acc : f32
    scf.yield %next : f32
  }}
  %py_sum = kernel.workgroup.reduce<addf> %py_sq : f32
  %count = scalar.constant {float(H)!r} : f32
  %py_mean = scalar.divf %py_sum, %count : f32
  %peps = scalar.constant {post_eps!r} : f32
  %py_st = scalar.addf %py_mean, %peps : f32
  %py_inv = scalar.rsqrtf %py_st : f32
  scf.for %c0v = [%lane to %width step %c256i] {{
    %c = index.assume %c0v [range(%c0v, 0, {H - 1})] : index
    %yv = view.load %y_view[%token, %c] : view<[%tokens]x{H}xf32> -> f32
    %pwv = view.load %pw_view[%c] : view<{H}xf32> -> f32
    %xv = view.load %x_view[%token, %c] : view<[%tokens]x{H}xf32> -> f32
    %yn = scalar.mulf %yv, %py_inv : f32
    %ys = scalar.mulf %yn, %pwv : f32
    %res = scalar.addf %xv, %ys : f32
    view.store %res, %x_view[%token, %c] : f32, view<[%tokens]x{H}xf32>
  }}
  kernel.return
}}
"""
    lv = base.replace('export("g_post_add") @g_post_add(', 'export("g_post_add_lv") @g_post_add_lv(')
    lv = lv.replace("%x: buffer) {", "%x: buffer, %info: buffer) {", 1)
    lv = lv.replace(
        "  %y_view = buffer.view %y[%zero]",
        "  %lv_c0 = scalar.constant 0 : i32\n  %lv_iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"
        "  %lv_l = view.load %lv_iv[%token, 2] : view<[%tokens]x4xi32> -> i32\n"
        "  %lv_ok = scalar.cmpi ne, %lv_l, %lv_c0 : i32\n  scf.if %lv_ok {\n  %y_view = buffer.view %y[%zero]",
        1,
    )
    lv = lv.replace("  kernel.return\n}", "  }\n  kernel.return\n}", 1)
    return base + lv


def remove_dead_post_ffn_norm(text, cfg):
    if not on("POST_ADD_DEAD_NORM") or not cfg.get("ple") or not cfg.get("post_norms"):
        return text
    H = cfg["hidden"]
    eps = cfg.get("rms_eps", 1e-6)
    post_eps = cfg.get("post_norm_eps", eps)
    # Match post-FFN g_post_add_norm[_lv] right before PLE's inp_gate row_scale (never touches post-attn norm!)
    # Pattern:
    #   kernel.launch @g_post_add_norm_lv[%t](%t, %y, %post_ffn_N, %x, %next_norm_N, %h, %info) : ...
    #   kernel.launch @g_post_add_norm[%t](%t, %y, %post_ffn_N, %x, %next_norm_N, %h) : ...
    n_lv = 0
    n_plain = 0

    def sub_lv(m):
        nonlocal n_lv
        n_lv += 1
        return f"kernel.launch @g_post_add_lv[%t](%t, %y, {m.group(1)}, %x, {m.group(2)}) : [index](index, buffer, view<{H}xf32>, buffer, buffer)"

    def sub_plain(m):
        nonlocal n_plain
        n_plain += 1
        return f"kernel.launch @g_post_add[%t](%t, %y, {m.group(1)}, %x) : [index](index, buffer, view<{H}xf32>, buffer)"

    text = re.sub(
        rf"kernel\.launch @g_post_add_norm_lv\[%t\]\(%t, %y, (%post_ffn_\d+), %x, %next_norm_\d+, %h, (%\w+)\) : \[index\]\(index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, buffer, buffer\)",
        sub_lv,
        text,
    )
    text = re.sub(
        rf"kernel\.launch @g_post_add_norm\[%t\]\(%t, %y, (%post_ffn_\d+), %x, %next_norm_\d+, %h\) : \[index\]\(index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, buffer\)",
        sub_plain,
        text,
    )
    if n_lv or n_plain:
        ins = text.index("command.def ")
        ins = text.rfind("\n", 0, ins) + 1
        text = text[:ins] + _post_add_kernels(H, eps, post_eps) + "\n" + text[ins:]
    print(f"e2b_opt remove_dead_post_ffn_norm: replaced {n_lv} lv + {n_plain} plain launches")
    return text


# ======================================================================================================================
# 3. Coalesced full-wave F32 matvecs for K=256 (4 rows/wave) and K=1536 (1 row/wave)
# ======================================================================================================================
def _unrolled_mv_loop(TG, nb, w_idx, x_idx, wv_view, xv_view):
    """Fully unrolled K-loop: every weight and activation load is issued before the first FMA so the wave keeps all
    nb weight loads in flight (the scf.for form serializes one DRAM round trip per iteration). Same per-lane FMA
    order as the loop -> bit-exact. Defines %af0..%af{TG-1}."""
    L = []
    for b in range(nb):
        L.append(f"  %cb{b} = index.constant {b} : index")
    for b in range(nb):
        L.append(f"  %wv{b} = vector.load %wv_all[{w_idx(b)}] : {wv_view} -> vector<4xf32>")
    for b in range(nb):
        for j in range(TG):
            L.append(f"  %x{j}_{b} = vector.load %xv[{x_idx(b, j)}] : {xv_view} -> vector<4xf32>")
    for j in range(TG):
        L.append(f"  %a{j}_0 = vector.splat %zero_f : vector<4xf32>")
    for b in range(nb):
        for j in range(TG):
            dst = f"%af{j}" if b == nb - 1 else f"%a{j}_{b + 1}"
            L.append(f"  {dst} = vector.fmaf %wv{b}, %x{j}_{b}, %a{j}_{b} : vector<4xf32>")
    return "\n".join(L)


def _mv_f32_k256_packed(TG, unroll=False):
    name = f"g_mv_f32_k256{'_t' + str(TG) if TG > 1 else ''}_r1"
    # 1 wave (32 lanes) = 4 rows x 8 lanes/row. Each lane loads vector<4xf32> at b*32 + grp*4 (b=0..7) -> 100% coalesced!
    x_loads = []
    accs_init = []
    accs_types = []
    fma_body = []
    reduces = []
    for j in range(TG):
        accs_init.append(f"%a{j} = %z4 : vector<4xf32>")
        accs_types.append("vector<4xf32>")
        fma_body.append(f"    %x{j} = vector.load %xv[%tok{j}, %b, %grp, %c0] : view<[%tokens]x8x8x4xf32> -> vector<4xf32>")
        fma_body.append(f"    %na{j} = vector.fmaf %wv, %x{j}, %a{j} : vector<4xf32>")
        reduces.append(f"""  %s{j}_0 = vector.reduce<addf> %af{j}, %zero_f : vector<4xf32>, f32
  %s{j}_4, %u{j}_4 = kernel.subgroup.shuffle<xor> %s{j}_0, %c4_i32, %c32_i32 : f32, i32, i32
  %s{j}_a = scalar.addf %s{j}_0, %s{j}_4 : f32
  %s{j}_2, %u{j}_2 = kernel.subgroup.shuffle<xor> %s{j}_a, %c2_i32, %c32_i32 : f32, i32, i32
  %s{j}_b = scalar.addf %s{j}_a, %s{j}_2 : f32
  %s{j}_1, %u{j}_1 = kernel.subgroup.shuffle<xor> %s{j}_b, %c1_i32, %c32_i32 : f32, i32, i32
  %val{j} = scalar.addf %s{j}_b, %s{j}_1 : f32
  %st{j} = scalar.andi %is_g0, %in{j} : i1
  scf.if %st{j} {{
    func.call @g_store_row(%y, %tokens, %n, %tok{j}, %row, %val{j}, %accumulate) : (buffer, index, index, index, index, f32, i32) -> ()
  }}""")
    tok_setup = []
    for j in range(TG):
        tok_setup.append(f"""  %cj_{j} = index.constant {j} : index
  %tr{j} = index.add %tbase, %cj_{j} : index
  %in{j} = index.cmp ult, %tr{j}, %tokens : index
  %tc{j} = scf.select %in{j}, %tr{j}, %c0 : index
  %tok{j} = index.assume %tc{j} [lt(%tc{j}, %tokens)] : index""")
    res_names = ", ".join(f"%af{j}" for j in range(TG))
    yield_names = ", ".join(f"%na{j}" for j in range(TG))
    if unroll:
        loop = _unrolled_mv_loop(TG, 8, lambda b: f"%row, %cb{b}, %grp, %c0", lambda b, j: f"%tok{j}, %cb{b}, %grp, %c0",
                                 "view<[%n]x8x8x4xf32>", "view<[%tokens]x8x8x4xf32>")
    else:
        loop = f"""  {res_names} = scf.for %b = [%c0 to %c8 step %c1]({", ".join(accs_init)}) -> ({", ".join(accs_types)}) {{
    %wv = vector.load %wv_all[%row, %b, %grp, %c0] : view<[%n]x8x8x4xf32> -> vector<4xf32>
{chr(10).join(fma_body)}
    scf.yield {yield_names} : {", ".join(accs_types)}
  }}"""
    return f"""// Coalesced 4-rows-per-wave F32 matvec (K=256, TG={TG}): 100% lane utilization, 128B coalesced loads, zero barriers.
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c32 = index.constant 32 : index
  %cTG = index.constant {TG} : index
  %cTGm1 = index.constant {TG - 1} : index
  %n_wg = index.div %n, %c4 : index
  %tp = index.add %tokens, %cTGm1 : index
  %t_wg = index.div %tp, %cTG : index
  kernel.launch.config workgroups(%n_wg, %t_wg, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, 4, 262144), multiple_of(%n_arg, 4)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %wg = kernel.workgroup.id<x> : index
  %tg = kernel.workgroup.id<y> : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %cTG = index.constant {TG} : index
  %sub_row = index.div %lane, %c8 : index
  %grp_raw = index.rem %lane, %c8 : index
  %grp = index.assume %grp_raw [range(%grp_raw, 0, 7)] : index
  %row0 = index.mul %wg, %c4 : index
  %row_raw = index.add %row0, %sub_row : index
  %row = index.assume %row_raw [lt(%row_raw, %n)] : index
  %tbase = index.mul %tg, %cTG : index
{chr(10).join(tok_setup)}
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x8x8x4xf32>
  %wv_all = buffer.view %w[%zero] : buffer -> view<[%n]x8x8x4xf32>
  %zero_f = scalar.constant 0.0 : f32
  %z4 = vector.splat %zero_f : vector<4xf32>
{loop}
  %c4_i32 = scalar.constant 4 : i32
  %c2_i32 = scalar.constant 2 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c32_i32 = scalar.constant 32 : i32
  %is_g0 = index.cmp eq, %grp, %c0 : index
{chr(10).join(reduces)}
  kernel.return
}}
"""


def _mv_f32_k1536_packed(TG, unroll=False):
    name = f"g_mv_f32_k1536{'_t' + str(TG) if TG > 1 else ''}_r1"
    # 1 wave (32 lanes) = 1 row. K=1536 = 12 chunks of 128 floats (32 lanes x vector<4xf32>) -> 100% coalesced!
    accs_init = []
    accs_types = []
    fma_body = []
    reduces = []
    for j in range(TG):
        accs_init.append(f"%a{j} = %z4 : vector<4xf32>")
        accs_types.append("vector<4xf32>")
        fma_body.append(f"    %x{j} = vector.load %xv[%tok{j}, %b, %lane, %c0] : view<[%tokens]x12x32x4xf32> -> vector<4xf32>")
        fma_body.append(f"    %na{j} = vector.fmaf %wv, %x{j}, %a{j} : vector<4xf32>")
        reduces.append(f"""  %s{j}_0 = vector.reduce<addf> %af{j}, %zero_f : vector<4xf32>, f32
  %val{j} = kernel.subgroup.reduce<addf> %s{j}_0 : f32
  %st{j} = scalar.andi %is_l0, %in{j} : i1
  scf.if %st{j} {{
    func.call @g_store_row(%y, %tokens, %n, %tok{j}, %row, %val{j}, %accumulate) : (buffer, index, index, index, index, f32, i32) -> ()
  }}""")
    tok_setup = []
    for j in range(TG):
        tok_setup.append(f"""  %cj_{j} = index.constant {j} : index
  %tr{j} = index.add %tbase, %cj_{j} : index
  %in{j} = index.cmp ult, %tr{j}, %tokens : index
  %tc{j} = scf.select %in{j}, %tr{j}, %c0 : index
  %tok{j} = index.assume %tc{j} [lt(%tc{j}, %tokens)] : index""")
    res_names = ", ".join(f"%af{j}" for j in range(TG))
    yield_names = ", ".join(f"%na{j}" for j in range(TG))
    if unroll:
        loop = _unrolled_mv_loop(TG, 12, lambda b: f"%row, %cb{b}, %lane, %c0", lambda b, j: f"%tok{j}, %cb{b}, %lane, %c0",
                                 "view<[%n]x12x32x4xf32>", "view<[%tokens]x12x32x4xf32>")
    else:
        loop = f"""  {res_names} = scf.for %b = [%c0 to %c12 step %c1]({", ".join(accs_init)}) -> ({", ".join(accs_types)}) {{
    %wv = vector.load %wv_all[%row, %b, %lane, %c0] : view<[%n]x12x32x4xf32> -> vector<4xf32>
{chr(10).join(fma_body)}
    scf.yield {yield_names} : {", ".join(accs_types)}
  }}"""
    return f"""// Coalesced 1-row-per-wave F32 matvec (K=1536, TG={TG}): 100% lane utilization, 512B coalesced loads, zero barriers.
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %cTG = index.constant {TG} : index
  %cTGm1 = index.constant {TG - 1} : index
  %tp = index.add %tokens, %cTGm1 : index
  %t_wg = index.div %tp, %cTG : index
  kernel.launch.config workgroups(%n, %t_wg, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, 1, 262144)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %n)] : index
  %tg = kernel.workgroup.id<y> : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c12 = index.constant 12 : index
  %cTG = index.constant {TG} : index
  %tbase = index.mul %tg, %cTG : index
{chr(10).join(tok_setup)}
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x12x32x4xf32>
  %wv_all = buffer.view %w[%zero] : buffer -> view<[%n]x12x32x4xf32>
  %zero_f = scalar.constant 0.0 : f32
  %z4 = vector.splat %zero_f : vector<4xf32>
{loop}
  %is_l0 = index.cmp eq, %lane, %c0 : index
{chr(10).join(reduces)}
  kernel.return
}}
"""


def pack_f32_mv(text):
    # MV_F32_PACK_T=1: fully unrolled (all loads in flight) multi-token t4 kernels (bit-exact with MV_F32_PACK).
    # MV_F32_PACK_U1=1: same unrolling for the single-token r1 kernels.
    pack, ut, u1 = on("MV_F32_PACK"), on("MV_F32_PACK_T"), on("MV_F32_PACK_U1")
    if not (pack or ut or u1):
        return text
    replaced = []
    for name, gen, enabled in (
        ("g_mv_f32_k256_r1", lambda: _mv_f32_k256_packed(1, u1), pack or u1),
        ("g_mv_f32_k256_t4_r1", lambda: _mv_f32_k256_packed(4, ut), pack or ut),
        ("g_mv_f32_k1536_r1", lambda: _mv_f32_k1536_packed(1, u1), pack or u1),
        ("g_mv_f32_k1536_t4_r1", lambda: _mv_f32_k1536_packed(4, ut), pack or ut),
    ):
        a = text.find(f'kernel.def export("{name}")')
        if enabled and a >= 0:
            b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
            text = text[:a] + gen() + text[b:]
            replaced.append(name)
    print(f"e2b_opt pack_f32_mv: replaced {replaced}")
    return text


# ======================================================================================================================
# 4. Gathered-tail shared-KV layers in @llm_advance (PRUNE_SHARED_GATHER=1)
# ======================================================================================================================
def _shared_gather_kernels(H, L, P):
    PLE_W = L * P
    return f"""
// Gather each active span's tail token (cursor + length - 1) for KV-shared layers in prefill (@llm_advance).
kernel.def export("g_shared_gather") @g_shared_gather(%ts: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%ts, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%ts_arg: index, %tokens_arg: index, %metadata: buffer, %info: buffer, %x: buffer, %h: buffer, %ple: buffer, %info_s: buffer, %x_s: buffer, %h_s: buffer, %ple_s: buffer) {{
  %ts = index.assume %ts_arg [range(%ts_arg, 1, 16)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %s_id = kernel.workgroup.id<x> : index
  %s = index.assume %s_id [lt(%s_id, %ts)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16_o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c256i = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %zero_f = scalar.constant 0.0 : f32
  %hdr = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %cnt32 = view.load %hdr[0] : view<4xi32> -> i32
  %cnt_b = scalar.assume %cnt32 [range(%cnt32, 0, 8192)] : i32
  %cnt = index.cast %cnt_b : i32 to index
  %in_cnt = index.cmp ult, %s, %cnt : index
  %recs = buffer.view %metadata[%c16_o] : buffer -> view<[%ts]x9xi32>
  %len32 = scf.if %in_cnt -> (i32) {{
    %lv = view.load %recs[%s, 0] : view<[%ts]x9xi32> -> i32
    scf.yield %lv : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %cur32 = scf.if %in_cnt -> (i32) {{
    %cv = view.load %recs[%s, 4] : view<[%ts]x9xi32> -> i32
    scf.yield %cv : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %nonempty = scalar.cmpi sgt, %len32, %c0_i32 : i32
  %end32 = scalar.addi %cur32, %len32 : i32
  %last32 = scalar.subi %end32, %c1_i32 : i32
  %last_b = scalar.assume %last32 [range(%last32, -1, 8191)] : i32
  %last_ok = scalar.cmpi sge, %last32, %c0_i32 : i32
  %last_pos = scalar.maxsi %last_b, %c0_i32 : i32
  %last_i = index.cast %last_pos : i32 to index
  %in_tok = index.cmp ult, %last_i, %tokens : index
  %a0 = scalar.andi %in_cnt, %nonempty : i1
  %a1 = scalar.andi %a0, %last_ok : i1
  %active = scalar.andi %a1, %in_tok : i1
  %last_sel = scf.select %active, %last_i, %c0 : index
  %last = index.assume %last_sel [lt(%last_sel, %tokens)] : index
  %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %ivs = buffer.view %info_s[%zero] : buffer -> view<[%ts]x4xi32>
  %is_i = index.cmp ult, %lane, %c4 : index
  scf.if %is_i {{
    %col = index.assume %lane [range(%lane, 0, 3)] : index
    %v = scf.if %active -> (i32) {{
      %lv = view.load %iv[%last, %col] : view<[%tokens]x4xi32> -> i32
      scf.yield %lv : i32
    }} else {{
      scf.yield %c0_i32 : i32
    }}
    view.store %v, %ivs[%s, %col] : i32, view<[%ts]x4xi32>
  }}
  %nH = index.constant {H} : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %xvs = buffer.view %x_s[%zero] : buffer -> view<[%ts]x{H}xf32>
  %hv = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %hvs = buffer.view %h_s[%zero] : buffer -> view<[%ts]x{H}xf32>
  scf.for %c0v = [%lane to %nH step %c256i] {{
    %c = index.assume %c0v [range(%c0v, 0, {H - 1})] : index
    %dx = scf.if %active -> (f32) {{
      %vx = view.load %xv[%last, %c] : view<[%tokens]x{H}xf32> -> f32
      scf.yield %vx : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    %dh = scf.if %active -> (f32) {{
      %vh = view.load %hv[%last, %c] : view<[%tokens]x{H}xf32> -> f32
      scf.yield %vh : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    view.store %dx, %xvs[%s, %c] : f32, view<[%ts]x{H}xf32>
    view.store %dh, %hvs[%s, %c] : f32, view<[%ts]x{H}xf32>
  }}
  %nPLE = index.constant {PLE_W} : index
  %pv = buffer.view %ple[%zero] : buffer -> view<[%tokens]x{PLE_W}xf32>
  %pvs = buffer.view %ple_s[%zero] : buffer -> view<[%ts]x{PLE_W}xf32>
  scf.for %c0v = [%lane to %nPLE step %c256i] {{
    %c = index.assume %c0v [range(%c0v, 0, {PLE_W - 1})] : index
    %dp = scf.if %active -> (f32) {{
      %vp = view.load %pv[%last, %c] : view<[%tokens]x{PLE_W}xf32> -> f32
      scf.yield %vp : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    view.store %dp, %pvs[%s, %c] : f32, view<[%ts]x{PLE_W}xf32>
  }}
  kernel.return
}}

// Scatter each active span's final normalized hidden state back to %h[cursor + length - 1].
kernel.def export("g_shared_scatter") @g_shared_scatter(%ts: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%ts, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%ts_arg: index, %tokens_arg: index, %metadata: buffer, %h_s: buffer, %h: buffer) {{
  %ts = index.assume %ts_arg [range(%ts_arg, 1, 16)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %s_id = kernel.workgroup.id<x> : index
  %s = index.assume %s_id [lt(%s_id, %ts)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16_o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c256i = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %hdr = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %cnt32 = view.load %hdr[0] : view<4xi32> -> i32
  %cnt_b = scalar.assume %cnt32 [range(%cnt32, 0, 8192)] : i32
  %cnt = index.cast %cnt_b : i32 to index
  %in_cnt = index.cmp ult, %s, %cnt : index
  %recs = buffer.view %metadata[%c16_o] : buffer -> view<[%ts]x9xi32>
  %len32 = scf.if %in_cnt -> (i32) {{
    %lv = view.load %recs[%s, 0] : view<[%ts]x9xi32> -> i32
    scf.yield %lv : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %cur32 = scf.if %in_cnt -> (i32) {{
    %cv = view.load %recs[%s, 4] : view<[%ts]x9xi32> -> i32
    scf.yield %cv : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %nonempty = scalar.cmpi sgt, %len32, %c0_i32 : i32
  %end32 = scalar.addi %cur32, %len32 : i32
  %last32 = scalar.subi %end32, %c1_i32 : i32
  %last_b = scalar.assume %last32 [range(%last32, -1, 8191)] : i32
  %last_ok = scalar.cmpi sge, %last32, %c0_i32 : i32
  %last_pos = scalar.maxsi %last_b, %c0_i32 : i32
  %last_i = index.cast %last_pos : i32 to index
  %in_tok = index.cmp ult, %last_i, %tokens : index
  %a0 = scalar.andi %in_cnt, %nonempty : i1
  %a1 = scalar.andi %a0, %last_ok : i1
  %active = scalar.andi %a1, %in_tok : i1
  scf.if %active {{
    %last = index.assume %last_i [lt(%last_i, %tokens)] : index
    %nH = index.constant {H} : index
    %hvs = buffer.view %h_s[%zero] : buffer -> view<[%ts]x{H}xf32>
    %hv = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>
    scf.for %c0v = [%lane to %nH step %c256i] {{
      %c = index.assume %c0v [range(%c0v, 0, {H - 1})] : index
      %dh = view.load %hvs[%s, %c] : view<[%ts]x{H}xf32> -> f32
      view.store %dh, %hv[%last, %c] : f32, view<[%tokens]x{H}xf32>
    }}
  }}
  kernel.return
}}
"""


def _extract_decode_branch(section):
    """Strip top-level `scf.if %mm { ... } else { ... }` and `scf.if %gemm { ... } else { ... }` from a layer section,
    keeping ONLY the `else` (decode) branch plus all non-conditional statements (constants, comments)."""
    lines = section.splitlines()
    out = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s in ("scf.if %mm {", "scf.if %gemm {"):
            # Find matching `} else {` or `}` at depth 0
            depth = 1
            else_idx = None
            end_idx = None
            j = i + 1
            while j < len(lines):
                sj = lines[j].strip()
                if sj.endswith("{") and not sj.startswith("}"):
                    depth += 1
                elif sj.startswith("} else {"):
                    if depth == 1:
                        else_idx = j
                elif sj == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = j
                        break
                j += 1
            assert end_idx is not None, f"unclosed scf.if at line {i}: {lines[i]}"
            if else_idx is not None:
                for ln in lines[else_idx + 1:end_idx]:
                    # unindent by 2 spaces
                    out.append(ln[2:] if ln.startswith("  ") else ln)
            i = end_idx + 1
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def prune_shared_gather(text, cfg):
    if not on("PRUNE_SHARED_GATHER"):
        return text
    first = cfg.get("kv_shared_from")
    if not first or not cfg.get("ple"):
        return text
    a = text.find("command.def public @llm_advance(")
    b = text.find("\ncommand.def ", a + 1)
    b = len(text) if b < 0 else b
    m = text.find(f"  // ---- layer {first} ", a, b)
    h_end = text.find("\n  %head = command.parameter %weights", m, b)
    assert a >= 0 and m >= 0 and h_end >= 0, "prune_shared_gather: anchors not found"
    # DFlash feature tap guard
    tap = text.rfind("kernel.launch @g_dfl_tap[", a, b)
    if tap >= m:
        raise ValueError("prune_shared_gather: DFlash feature tap inside shared layers")

    tail = text[m:h_end + 1]
    # Hoist all `command.parameter` and layer constant declarations (`%layer_`, `%sliding_`, `%rope_`, `%store_`, `%pl_`)
    # above `scf.if %sg_go` so both branches share them cleanly without duplicating parameters!
    hoisted = []
    body_lines = []
    for ln in tail.splitlines():
        st = ln.strip()
        if " = command.parameter " in st or re.match(r"^%(?:layer|sliding|rope|store|pl)_\d+ = ", st):
            hoisted.append(ln)
        else:
            body_lines.append(ln)
    tail_body = "\n".join(body_lines) + "\n"

    # Extract decode-only body for the gathered `%ts_sg` branch
    dec_body = _extract_decode_branch(tail_body)
    # Rename local SSA defs inside dec_body (e.g. %c4_l91, %le4_l91) to avoid collisions
    local_defs = set()
    for d in re.findall(r"(?m)^\s*((?:%\w+(?:, )?)+) = ", dec_body):
        local_defs.update(n.strip() for n in d.split(","))
    ren = {n: n + "_sg" for n in local_defs}
    ren.update({
        "%t": "%ts_sg",
        "%single": "%single_sg",
        "%x": "%x_sg",
        "%y": "%y_sg",
        "%h": "%h_sg",
        "%h16q": "%h16q_sg",
        "%q": "%q_sg",
        "%o": "%o_sg",
        "%o16q": "%o16q_sg",
        "%f": "%f_sg",
        "%f16q": "%f16q_sg",
        "%pg": "%pg_sg",
        "%ple": "%ple_sg",
        "%info": "%info_sg",
    })
    dec_body = re.sub(r"%\w+", lambda mo: ren.get(mo.group(0), mo.group(0)), dec_body)
    dec_indented = "\n".join(("  " + ln) if ln.strip() else "" for ln in dec_body.splitlines()) + "\n"
    else_indented = "\n".join(("  " + ln) if ln.strip() else "" for ln in tail_body.splitlines()) + "\n"

    H = cfg["hidden"]
    QH = cfg["heads"]
    D = cfg["head_dim"]
    FF = max(cfg["ffn"]) if isinstance(cfg["ffn"], list) else cfg["ffn"]
    L = cfg["layers"]
    P = cfg["ple"]["dim"]

    setup = f"""  // PRUNE_SHARED_GATHER: on prefill epochs (%gemm && %spans <= 16), gather the <=16 span-tail rows
  // and run KV-shared layers {first}..{L - 1} through the decode matvec + split-K path (zero GEMMs / flash2).
  %c16_sg = index.constant 16 : index
  %sp_ok_sg = index.cmp ule, %spans, %c16_sg : index
  %sg_go = scalar.andi %gemm, %sp_ok_sg : i1
  %ts_sg = index.min %spans, %c16_sg : index
  %single_sg = index.cmp eq, %ts_sg, %c1 : index
  %sg_h_b = index.constant {H * 4} : offset
  %sg_hq_b = index.constant {H * 2} : offset
  %sg_q_b = index.constant {QH * D * 4} : offset
  %sg_qq_b = index.constant {QH * D * 2} : offset
  %sg_f_b = index.constant {FF * 4} : offset
  %sg_fq_b = index.constant {FF * 2} : offset
  %sg_pg_b = index.constant {P * 4} : offset
  %sg_ple_b = index.constant {L * P * 4} : offset
  %sg_inf_b = index.constant 16 : offset
  %sg_h_sz = index.scale %ts_sg, %sg_h_b : index, offset -> offset
  %sg_hq_sz = index.scale %ts_sg, %sg_hq_b : index, offset -> offset
  %sg_q_sz = index.scale %ts_sg, %sg_q_b : index, offset -> offset
  %sg_qq_sz = index.scale %ts_sg, %sg_qq_b : index, offset -> offset
  %sg_f_sz = index.scale %ts_sg, %sg_f_b : index, offset -> offset
  %sg_fq_sz = index.scale %ts_sg, %sg_fq_b : index, offset -> offset
  %sg_pg_sz = index.scale %ts_sg, %sg_pg_b : index, offset -> offset
  %sg_ple_sz = index.scale %ts_sg, %sg_ple_b : index, offset -> offset
  %sg_inf_sz = index.scale %ts_sg, %sg_inf_b : index, offset -> offset
  %x_sg = buffer.alloca<global> align(256) %sg_h_sz : buffer
  %y_sg = buffer.alloca<global> align(256) %sg_h_sz : buffer
  %h_sg = buffer.alloca<global> align(256) %sg_h_sz : buffer
  %h16q_sg = buffer.alloca<global> align(256) %sg_hq_sz : buffer
  %q_sg = buffer.alloca<global> align(256) %sg_q_sz : buffer
  %o_sg = buffer.alloca<global> align(256) %sg_q_sz : buffer
  %o16q_sg = buffer.alloca<global> align(256) %sg_qq_sz : buffer
  %f_sg = buffer.alloca<global> align(256) %sg_f_sz : buffer
  %f16q_sg = buffer.alloca<global> align(256) %sg_fq_sz : buffer
  %pg_sg = buffer.alloca<global> align(256) %sg_pg_sz : buffer
  %ple_sg = buffer.alloca<global> align(256) %sg_ple_sz : buffer
  %info_sg = buffer.alloca<global> align(256) %sg_inf_sz : buffer
""" + "\n".join(hoisted) + "\n" + """  scf.if %sg_go {
    kernel.launch @g_shared_gather[%ts_sg](%ts_sg, %t, %metadata, %info, %x, %h, %ple, %info_sg, %x_sg, %h_sg, %ple_sg) : [index](index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
""" + dec_indented + """    kernel.launch @g_shared_scatter[%ts_sg](%ts_sg, %t, %metadata, %h_sg, %h) : [index](index, index, buffer, buffer, buffer)
  } else {
""" + else_indented + "  }\n"

    ins = text.index("command.def ")
    ins = text.rfind("\n", 0, ins) + 1
    kernels_src = _shared_gather_kernels(H, L, P)
    # Splice setup into @llm_advance and prepend kernels before first command.def
    new_text = text[:m] + setup + text[h_end + 1:]
    new_text = new_text[:ins] + kernels_src + "\n" + new_text[ins:]
    print(f"e2b_opt prune_shared_gather: gathered layers {first}..{L - 1} in @llm_advance")
    return new_text


# ======================================================================================================================
# 5. Bit-exact multi-token span-sharing in gd512_attention_split (GD512_MT=1)
# ======================================================================================================================
def _emit_gd512_mt_kernel(orig_kernel, pos_bytes):
    """Build gd512_attention_split with:
    (a) single-token path loading v0..v7 one at a time after butterfly (low VGPRs, bit-exact),
    (b) multi-token span-sharing path for 2..4 consecutive live same-row tokens at pos >= 4096 (bit-exact!)."""
    # Verify expected geometry from original kernel
    assert "%cU = index.constant 8 : index" in orig_kernel, "gd512_mt expects U=8"
    assert "%cg = index.constant 8 : index" in orig_kernel, "gd512_mt expects G=8"
    assert "view<[%tokens]x8x32x16xf32>" in orig_kernel, "gd512_mt expects D=512, QH=8"
    scale_m = re.search(r"%scale = scalar\.constant (\S+) : f32", orig_kernel)
    scale = scale_m.group(1) if scale_m else "1.0"
    kvfn_m = re.search(r"func\.call @(g_kv_offset\w*)\(", orig_kernel)
    kvfn = kvfn_m.group(1) if kvfn_m else "g_kv_offset"
    pb_m = re.search(r"%position_bytes_v = index\.constant (\d+) : offset", orig_kernel)
    pb_v = int(pb_m.group(1)) if pb_m else pos_bytes
    kstride_m = re.search(r"%kd1 = index\.constant (\d+) : offset", orig_kernel)
    kstride = int(kstride_m.group(1)) if kstride_m else pb_v
    layer_max_m = re.search(r"%layer = index\.assume %layer_arg \[range\(%layer_arg, 0, (\d+)\)\]", orig_kernel)
    layer_max = int(layer_max_m.group(1)) if layer_max_m else 51

    # Helper to emit 8-key butterfly reduction on %d{p}0..%d{p}7 -> %sr{p}0..%sr{p}7 (bit-exact with original!)
    def bfly8(p, ind):
        out = []
        # Stage 1: xor 1 -> pair (0,1), (2,3), (4,5), (6,7)
        for j in range(4):
            a, b = 2 * j, 2 * j + 1
            out.append(f"{ind}%{p}x1_{j} = scf.select %ab1, %d{p}{a}, %d{p}{b} : f32")
            out.append(f"{ind}%{p}y1_{j} = scf.select %ab1, %d{p}{b}, %d{p}{a} : f32")
            out.append(f"{ind}%{p}r1_{j}, %{p}u1_{j} = kernel.subgroup.shuffle<xor> %{p}x1_{j}, %ad1, %aw32 : f32, i32, i32")
            out.append(f"{ind}%{p}s1_{j} = scalar.addf %{p}y1_{j}, %{p}r1_{j} : f32")
        # Stage 2: xor 2 -> pairs (0,1), (2,3)
        for j in range(2):
            a, b = 2 * j, 2 * j + 1
            out.append(f"{ind}%{p}x2_{j} = scf.select %ab2, %{p}s1_{a}, %{p}s1_{b} : f32")
            out.append(f"{ind}%{p}y2_{j} = scf.select %ab2, %{p}s1_{b}, %{p}s1_{a} : f32")
            out.append(f"{ind}%{p}r2_{j}, %{p}u2_{j} = kernel.subgroup.shuffle<xor> %{p}x2_{j}, %ad2, %aw32 : f32, i32, i32")
            out.append(f"{ind}%{p}s2_{j} = scalar.addf %{p}y2_{j}, %{p}r2_{j} : f32")
        # Stage 3: xor 4 -> single (0,1)
        out.append(f"{ind}%{p}x4_0 = scf.select %ab4, %{p}s2_0, %{p}s2_1 : f32")
        out.append(f"{ind}%{p}y4_0 = scf.select %ab4, %{p}s2_1, %{p}s2_0 : f32")
        out.append(f"{ind}%{p}r4_0, %{p}u4_0 = kernel.subgroup.shuffle<xor> %{p}x4_0, %ad4, %aw32 : f32, i32, i32")
        out.append(f"{ind}%{p}s4_0 = scalar.addf %{p}y4_0, %{p}r4_0 : f32")
        # Stage 4: xor 8 & xor 16 (full subgroup sum of the 8 keys held across lane % 8)
        out.append(f"{ind}%{p}r8_0, %{p}u8_0 = kernel.subgroup.shuffle<xor> %{p}s4_0, %ad8, %aw32 : f32, i32, i32")
        out.append(f"{ind}%{p}s8_0 = scalar.addf %{p}s4_0, %{p}r8_0 : f32")
        out.append(f"{ind}%{p}r16_0, %{p}u16_0 = kernel.subgroup.shuffle<xor> %{p}s8_0, %ad16, %aw32 : f32, i32, i32")
        out.append(f"{ind}%{p}s16_0 = scalar.addf %{p}s8_0, %{p}r16_0 : f32")
        # Broadcast lane (k) to all lanes (exact 32-lane sum of key k = lane & 7)
        for k in range(8):
            out.append(f"{ind}%{p}c_k{k} = scalar.constant {k} : i32")
            out.append(f"{ind}%sr{p}{k} = kernel.subgroup.broadcast %{p}s16_0 from %{p}c_k{k} : f32, i32")
        return "\n".join(out)

    # Extract original single-token body (keep it 100% bit-exact untouched!)
    anchor = "  %live = scalar.andi %live_token, %needed : i1\n  scf.if %live {\n"
    assert orig_kernel.count(anchor) == 1
    head_part, rest_part = orig_kernel.split(anchor, 1)
    assert rest_part.endswith("  }\n  kernel.return\n}\n")
    single_body = rest_part[:-len("  }\n  kernel.return\n}\n")]

    MT_FROM = int(os.environ.get("GD512_MT_FROM", "4096"))
    # Build multi-token detection (dynamic span length 2..4 starting at span leader)
    # A token t is eligible for MT if: !sliding && live && pos >= MT_FROM.
    # Two consecutive tokens (a, b) are linked if both eligible, same row, and pos[b] == pos[a] + 1.
    # Walk back at most 4 steps to find distance `pred` from span start:
    #   pred in {1, 2, 3} -> covered by leader at (token - pred) -> EXIT (neither single nor mt!)
    #   pred == 0 && linked(token, token+1) -> LEADER for k in {2, 3, 4} -> run mt_body!
    #   else -> run single_body!
    def check_tok(tag, idx_ssa, ind):
        return f"""{ind}%{tag}_in = index.cmp ult, {idx_ssa}, %tokens : index
{ind}%{tag}_cl = scf.select %{tag}_in, {idx_ssa}, %c0 : index
{ind}%{tag}_ti = index.assume %{tag}_cl [lt(%{tag}_cl, %tokens)] : index
{ind}%{tag}_row = view.load %info_view[%{tag}_ti, 0] : view<[%tokens]x4xi32> -> i32
{ind}%{tag}_pos = view.load %info_view[%{tag}_ti, 1] : view<[%tokens]x4xi32> -> i32
{ind}%{tag}_lv = view.load %info_view[%{tag}_ti, 2] : view<[%tokens]x4xi32> -> i32
{ind}%{tag}_lvb = scalar.cmpi ne, %{tag}_lv, %c0_i32 : i32
{ind}%{tag}_far = scalar.cmpi sge, %{tag}_pos, %mt_from : i32
{ind}%{tag}_a0 = scalar.andi %{tag}_in, %{tag}_lvb : i1
{ind}%{tag}_ok = scalar.andi %{tag}_a0, %{tag}_far : i1"""

    def check_prev(d, prev_linked, ind):
        return f"""{ind}%p{d}_has = index.cmp uge, %token, %c{d}u : index
{ind}%p{d}_sub = index.sub %token, %c{d}u : index
{ind}%p{d}_cl = scf.select %p{d}_has, %p{d}_sub, %c0 : index
{ind}%p{d}_ti = index.assume %p{d}_cl [lt(%p{d}_cl, %tokens)] : index
{ind}%p{d}_row = view.load %info_view[%p{d}_ti, 0] : view<[%tokens]x4xi32> -> i32
{ind}%p{d}_pos = view.load %info_view[%p{d}_ti, 1] : view<[%tokens]x4xi32> -> i32
{ind}%p{d}_lv = view.load %info_view[%p{d}_ti, 2] : view<[%tokens]x4xi32> -> i32
{ind}%p{d}_lvb = scalar.cmpi ne, %p{d}_lv, %c0_i32 : i32
{ind}%p{d}_far = scalar.cmpi sge, %p{d}_pos, %mt_from : i32
{ind}%p{d}_rq = scalar.cmpi eq, %p{d}_row, %row32 : i32
{ind}%p{d}_dc = scalar.constant {d} : i32
{ind}%p{d}_ep = scalar.subi %position32, %p{d}_dc : i32
{ind}%p{d}_pq = scalar.cmpi eq, %p{d}_pos, %p{d}_ep : i32
{ind}%p{d}_b0 = scalar.andi %p{d}_has, %p{d}_lvb : i1
{ind}%p{d}_b1 = scalar.andi %p{d}_b0, %p{d}_far : i1
{ind}%p{d}_b2 = scalar.andi %p{d}_b1, %p{d}_rq : i1
{ind}%p{d}_b3 = scalar.andi %p{d}_b2, %p{d}_pq : i1
{ind}%p{d}_lnk = scalar.andi {prev_linked}, %p{d}_b3 : i1"""

    def check_next(d, prev_linked, ind):
        return f"""{ind}%n{d}_raw = index.add %token, %c{d}u : index
{check_tok(f"n{d}", f"%n{d}_raw", ind)}
{ind}%n{d}_rq = scalar.cmpi eq, %n{d}_row, %row32 : i32
{ind}%n{d}_dc = scalar.constant {d} : i32
{ind}%n{d}_ep = scalar.addi %position32, %n{d}_dc : i32
{ind}%n{d}_pq = scalar.cmpi eq, %n{d}_pos, %n{d}_ep : i32
{ind}%n{d}_b0 = scalar.andi %n{d}_ok, %n{d}_rq : i1
{ind}%n{d}_b1 = scalar.andi %n{d}_b0, %n{d}_pq : i1
{ind}%n{d}_lnk = scalar.andi {prev_linked}, %n{d}_b1 : i1"""

    # Inside mt_body: handle up to 4 tokens (m=0,1,2,3); active_m = (m==0 || n{m}_lnk) && (split < s_eff_m)
    mt_tok_setup = []
    for m in range(4):
        idx_raw = "%token" if m == 0 else f"%n{m}_ti"
        idx_s = "%token" if m == 0 else f"%mt_t{m}"
        assume_idx = "" if m == 0 else f"    %mt_t{m} = index.assume {idx_raw} [lt({idx_raw}, %tokens)] : index\n"
        pos_s = "%position32" if m == 0 else f"%n{m}_pos"
        valid_s = "%mt_true" if m == 0 else f"%n{m}_lnk"
        mt_tok_setup.append(f"""{assume_idx}    %mt_pb{m} = scalar.assume {pos_s} [range({pos_s}, 0, 262143)] : i32
    %mt_p{m} = index.cast %mt_pb{m} : i32 to index
    %mt_vis{m}_v = index.add %mt_p{m}, %c1 : index
    %mt_vis{m} = index.assume %mt_vis{m}_v [range(%mt_vis{m}_v, 1, 262144)] : index
    %mt_seff{m} = func.call @gd512_split_count(%mt_vis{m}) : (index) -> (index)
    %mt_spok{m} = index.cmp ult, %split, %mt_seff{m} : index
    %mt_act{m} = scalar.andi {valid_s}, %mt_spok{m} : i1
    %mt_sl{m} = index.sub %mt_seff{m}, %c1 : index
    %mt_pp{m} = index.add %mt_vis{m}, %mt_sl{m} : index
    %mt_per{m} = index.div %mt_pp{m}, %mt_seff{m} : index
    %mt_sr{m} = index.mul %split, %mt_per{m} : index
    %mt_lo{m} = index.min %mt_sr{m}, %mt_vis{m} : index
    %mt_er{m} = index.add %mt_sr{m}, %mt_per{m} : index
    %mt_hi{m} = index.min %mt_er{m}, %mt_vis{m} : index
    %mt_lq{m} = index.div %mt_lo{m}, %cU : index
    %mt_lal{m} = index.mul %mt_lq{m}, %cU : index
    %mt_qr{m} = vector.load %mt_qv[{idx_s}, %bounded_head, %lane, %c0] : view<[%tokens]x8x32x16xf32> -> vector<16xf32>
    %mt_q{m} = vector.mulf %mt_qr{m}, %mt_sv : vector<16xf32>""")

    # Union key range [mt_u_lo, mt_u_hi)
    mt_union = """    %mt_big_i = index.constant 262144 : index
    %mt_lo_e0 = scf.select %mt_act0, %mt_lal0, %mt_big_i : index
    %mt_lo_e1 = scf.select %mt_act1, %mt_lal1, %mt_big_i : index
    %mt_lo_e2 = scf.select %mt_act2, %mt_lal2, %mt_big_i : index
    %mt_lo_e3 = scf.select %mt_act3, %mt_lal3, %mt_big_i : index
    %mt_lo_01 = index.min %mt_lo_e0, %mt_lo_e1 : index
    %mt_lo_23 = index.min %mt_lo_e2, %mt_lo_e3 : index
    %mt_u_lo = index.min %mt_lo_01, %mt_lo_23 : index
    %mt_hi_e0 = scf.select %mt_act0, %mt_hi0, %c0 : index
    %mt_hi_e1 = scf.select %mt_act1, %mt_hi1, %c0 : index
    %mt_hi_e2 = scf.select %mt_act2, %mt_hi2, %c0 : index
    %mt_hi_e3 = scf.select %mt_act3, %mt_hi3, %c0 : index
    %mt_hi_01 = index.max %mt_hi_e0, %mt_hi_e1 : index
    %mt_hi_23 = index.max %mt_hi_e2, %mt_hi_e3 : index
    %mt_u_hi = index.max %mt_hi_01, %mt_hi_23 : index
    %mt_any01 = scalar.ori %mt_act0, %mt_act1 : i1
    %mt_any23 = scalar.ori %mt_act2, %mt_act3 : i1
    %mt_any = scalar.ori %mt_any01, %mt_any23 : i1"""

    # Inside the key loop:
    # 1) Load k0..k7 ONCE, dot with q0..q3 -> d{m}{u} (discard k immediately!)
    k_block = []
    for u in range(8):
        k_block.append(f"""      %mkd{u} = index.constant {u * kstride} : offset
      %mko{u} = index.add %mkb_off, %mkd{u} : offset
      %mkc{u} = buffer.view %arena[%mko{u}] : buffer -> view<1x32x16xf16>
      %mkh{u} = vector.load %mkc{u}[%kv_head, %lane, %c0] : view<1x32x16xf16> -> vector<16xf16>
      %mkf{u} = vector.extf %mkh{u} : vector<16xf16> to vector<16xf32>""")
        for m in range(4):
            k_block.append(f"""      %mp_{m}_{u} = vector.mulf %mt_q{m}, %mkf{u} : vector<16xf32>
      %d{m}{u} = vector.reduce<addf> %mp_{m}_{u}, %zero_f : vector<16xf32>, f32""")

    # 2) Butterfly reduce scores for m=0..3, compute online softmax weights %pw_{m}_{u} and rescale %l_{m}, %acc_{m}
    sf_block = []
    for m in range(4):
        sf_block.append(bfly8(str(m), "      "))
        sf_block.append(f"""      %mj_end = index.add %mj, %cU : index
      %mb_a{m} = index.cmp ugt, %mj_end, %mt_lo{m} : index
      %mb_b{m} = index.cmp ult, %mj, %mt_hi{m} : index
      %mb_c{m} = scalar.andi %mb_a{m}, %mb_b{m} : i1
      %mb_ok{m} = scalar.andi %mb_c{m}, %mt_act{m} : i1""")
        for u in range(8):
            sf_block.append(f"""      %mk_{m}_{u} = index.add %mj, %c{u}u : index
      %mokl_{m}_{u} = index.cmp uge, %mk_{m}_{u}, %mt_lo{m} : index
      %mokh_{m}_{u} = index.cmp ult, %mk_{m}_{u}, %mt_hi{m} : index
      %mok_{m}_{u} = scalar.andi %mokl_{m}_{u}, %mokh_{m}_{u} : i1
      %ms_{m}_{u} = scf.select %mok_{m}_{u}, %sr{m}{u}, %neg_big : f32""")
        sf_block.append(f"""      %mmx_{m}_0 = scalar.maxnumf %mm{m}, %ms_{m}_0 : f32
      %mmx_{m}_1 = scalar.maxnumf %mmx_{m}_0, %ms_{m}_1 : f32
      %mmx_{m}_2 = scalar.maxnumf %mmx_{m}_1, %ms_{m}_2 : f32
      %mmx_{m}_3 = scalar.maxnumf %mmx_{m}_2, %ms_{m}_3 : f32
      %mmx_{m}_4 = scalar.maxnumf %mmx_{m}_3, %ms_{m}_4 : f32
      %mmx_{m}_5 = scalar.maxnumf %mmx_{m}_4, %ms_{m}_5 : f32
      %mmx_{m}_6 = scalar.maxnumf %mmx_{m}_5, %ms_{m}_6 : f32
      %mmx_{m}_7 = scalar.maxnumf %mmx_{m}_6, %ms_{m}_7 : f32
      %msh_{m} = scalar.subf %mm{m}, %mmx_{m}_7 : f32
      %mal_{m} = scalar.expf<afn> %msh_{m} : f32
      %mls_{m} = scalar.mulf %ml{m}, %mal_{m} : f32
      %malv_{m} = vector.splat %mal_{m} : vector<16xf32>
      %maccs_{m} = vector.mulf %macc{m}, %malv_{m} : vector<16xf32>
      %mnm_{m} = scf.select %mb_ok{m}, %mmx_{m}_7, %mm{m} : f32
      %mac_{m}_0 = scf.select %mb_ok{m}, %maccs_{m}, %macc{m} : vector<16xf32>""")
        prev_l = f"%mls_{m}"
        for u in range(8):
            sf_block.append(f"""      %md_{m}_{u} = scalar.subf %ms_{m}_{u}, %mmx_{m}_7 : f32
      %mpw_{m}_{u}_raw = scalar.expf<afn> %md_{m}_{u} : f32
      %mpw_{m}_{u} = scf.select %mb_ok{m}, %mpw_{m}_{u}_raw, %zero_f : f32
      %mla_{m}_{u} = scalar.addf {prev_l}, %mpw_{m}_{u}_raw : f32""")
            prev_l = f"%mla_{m}_{u}"
        sf_block.append(f"      %mnl_{m} = scf.select %mb_ok{m}, %mla_{m}_7, %ml{m} : f32")

    # 3) Load v0..v7 ONE AT A TIME (only 16 VGPRs!) and FMA into all 4 accumulators!
    v_block = []
    for u in range(8):
        v_block.append(f"""      %mvo{u} = index.add %mko{u}, %mt_pstride : offset
      %mvc{u} = buffer.view %arena[%mvo{u}] : buffer -> view<1x32x16xf16>
      %mvh{u} = vector.load %mvc{u}[%kv_head, %lane, %c0] : view<1x32x16xf16> -> vector<16xf16>
      %mvf{u} = vector.extf %mvh{u} : vector<16xf16> to vector<16xf32>""")
        for m in range(4):
            v_block.append(f"""      %mpv_{m}_{u} = vector.splat %mpw_{m}_{u} : vector<16xf32>
      %mac_{m}_{u + 1} = vector.fmaf %mpv_{m}_{u}, %mvf{u}, %mac_{m}_{u} : vector<16xf32>""")

    # Remove duplicate %mj_end definitions (define once before sf_block!)
    sf_text = "\n".join(sf_block).replace("      %mj_end = index.add %mj, %cU : index\n", "")

    iter_args = ", ".join(
        f"%mm{m} = %neg_big : f32, %ml{m} = %zero_f : f32, %macc{m} = %mt_z4 : vector<16xf32>" for m in range(4)
    )
    iter_tys = ", ".join("f32, f32, vector<16xf32>" for _ in range(4))
    res_vars = ", ".join(f"%mf_m{m}, %mf_l{m}, %mf_a{m}" for m in range(4))
    yld_vars = ", ".join(f"%mnm_{m}, %mnl_{m}, %mac_{m}_8" for m in range(4))

    stores = []
    for m in range(4):
        idx_s = "%token" if m == 0 else f"%mt_t{m}"
        stores.append(f"""      scf.if %mt_act{m} {{
        vector.store %mf_a{m}, %mt_av[{idx_s}, %bounded_head, %split, %lane, %c0] : vector<16xf32>, view<[%tokens]x8x64x32x16xf32>
        scf.if %mt_first {{
          view.store %mf_m{m}, %mt_mlv[{idx_s}, %bounded_head, %split, 0] : f32, view<[%tokens]x8x64x2xf32>
          view.store %mf_l{m}, %mt_mlv[{idx_s}, %bounded_head, %split, 1] : f32, view<[%tokens]x8x64x2xf32>
        }}
      }}""")

    det = f"""  %live = scalar.andi %live_token, %needed : i1
  %mt_true = scalar.constant true : i1
  %mt_false = scalar.constant false : i1
  %mt_from = scalar.constant {MT_FROM} : i32
  %mt_is_sl = scalar.cmpi ne, %sliding, %c0_i32 : i32
  %mt_not_sl = scalar.xori %mt_is_sl, %mt_true : i1
  %mt_far = scalar.cmpi sge, %position32, %mt_from : i32
  %mt_el0 = scalar.andi %live, %mt_not_sl : i1
  %mt_elig = scalar.andi %mt_el0, %mt_far : i1
  %mt_skip, %mt_lead, %n1_lnk, %n2_lnk, %n3_lnk, %n1_ti, %n2_ti, %n3_ti, %n1_pos, %n2_pos, %n3_pos = scf.if %mt_elig -> (i1, i1, i1, i1, i1, index, index, index, i32, i32, i32) {{
{check_prev(1, "%mt_true", "    ")}
{check_prev(2, "%p1_lnk", "    ")}
{check_prev(3, "%p2_lnk", "    ")}
{check_prev(4, "%p3_lnk", "    ")}
    %not_p4 = scalar.xori %p4_lnk, %mt_true : i1
    %skip_here = scalar.andi %p1_lnk, %not_p4 : i1
    %no_p1 = scalar.xori %p1_lnk, %mt_true : i1
{check_next(1, "%no_p1", "    ")}
{check_next(2, "%n1_lnk", "    ")}
{check_next(3, "%n2_lnk", "    ")}
    scf.yield %skip_here, %n1_lnk, %n1_lnk, %n2_lnk, %n3_lnk, %n1_ti, %n2_ti, %n3_ti, %n1_pos, %n2_pos, %n3_pos : i1, i1, i1, i1, i1, index, index, index, i32, i32, i32
  }} else {{
    scf.yield %mt_false, %mt_false, %mt_false, %mt_false, %mt_false, %c0, %c0, %c0, %c0_i32, %c0_i32, %c0_i32 : i1, i1, i1, i1, i1, index, index, index, i32, i32, i32
  }}
  %mt_covered = scalar.ori %mt_skip, %mt_lead : i1
  %mt_not_cov = scalar.xori %mt_covered, %mt_true : i1
  %single_live = scalar.andi %live, %mt_not_cov : i1
  scf.if %single_live {{
{single_body}  }}
  scf.if %mt_lead {{
    %mt_rb = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %mt_row = index.cast %mt_rb : i32 to index
    %mt_pad = index.add %context, %c15 : index
    %mt_blocks = index.div %mt_pad, %c16 : index
    %mt_kplane = index.mul %layer, %c2 : index
    %mt_pbv = index.constant {pb_v} : offset
    %mt_pstride = index.scale %pool, %mt_pbv : index, offset -> offset
    %mt_qv = buffer.view %q[%zero] : buffer -> view<[%tokens]x8x32x16xf32>
    %mt_sc = scalar.constant {scale} : f32
    %mt_sv = vector.splat %mt_sc : vector<16xf32>
    %mt_z4 = vector.splat %zero_f : vector<16xf32>
{chr(10).join(mt_tok_setup)}
{mt_union}
    scf.if %mt_any {{
      {res_vars} = scf.for %mj = [%mt_u_lo to %mt_u_hi step %cU]({iter_args}) -> ({iter_tys}) {{
        %mkb_off = func.call @{kvfn}(%origins, %mt_row, %mj, %mt_blocks, %mt_kplane, %pool) : (buffer, index, index, index, index, index) -> (offset)
{chr(10).join(k_block)}
        %mj_end = index.add %mj, %cU : index
{sf_text}
{chr(10).join(v_block)}
        scf.yield {yld_vars} : {iter_tys}
      }}
      %mt_av = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x8x64x32x16xf32>
      %mt_mlv = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x8x64x2xf32>
      %mt_first = index.cmp eq, %lane, %c0 : index
{chr(10).join(stores)}
    }}
  }}
  kernel.return
}}
"""
    return head_part + det


def gd512_mt_split(text, cfg, pos_bytes):
    if not on("GD512_MT"):
        return text
    a = text.find('kernel.def export("gd512_attention_split")')
    if a < 0:
        return text
    b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
    orig = text[a:b]
    new_k = _emit_gd512_mt_kernel(orig, pos_bytes)
    print("e2b_opt gd512_mt_split: enabled multi-token span sharing on gd512_attention_split")
    return text[:a] + new_k + text[b:]


# ======================================================================================================================
# 6. Decode/verify launch fusions (lane L5; all bit-exact, decode branches only; prefill / GEMM branches untouched)
#    QKV_FUSE=1      one launch for a layer's q, k and v int8 matvecs (k/v are 256 rows: latency-bound alone)
#    NORM_Q8_FUSE=1  g_post_add_norm[_s] + the g_quant_q8 of its %h output in one kernel (planar q8 epilogue)
#    AS_NORM_FUSE=1  assistant (@llm_as_propose) g_as_norm chains + their g_quant_q8 in one kernel
# ======================================================================================================================
def _kernel_text(text, name):
    a = text.find(f'kernel.def export("{name}")')
    if a < 0:
        return None
    b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
    return text[a:b]


def _insert_kernels(text, kernels):
    ins = text.index("command.def ")
    ins = text.rfind("\n", 0, ins) + 1
    return text[:ins] + "".join(kernels) + text[ins:]


def _if_block(lines, i):
    """lines[i] opens `scf.if ... {`: (index of its top-level `} else {` or None, index of its closing `}`)."""
    depth, els = 0, None
    for j in range(i, len(lines)):
        s = lines[j].strip()
        if s.startswith("}"):
            depth -= 1
            if depth == 0:
                if s.startswith("} else {"):
                    els = j
                    depth = 1
                    continue
                return els, j
        if s.endswith("{") and not s.startswith("//"):
            depth += 1
    raise AssertionError(f"unclosed block at line {i}: {lines[i]}")


# ---- 6a. QKV_FUSE ----------------------------------------------------------------------------------------------------
_QKV_LAUNCH = re.compile(r"^(\s*)kernel\.launch @(g_mv_\w+)\[(%\w+), %t\]\(\3, %t, %zero_i32, (%\w+), (%w([qkv])_\d+), %([qkv])\) : "
                         r"\[index, index\]\(index, index, i32, buffer, (view<\d+xi8>), buffer\)$")
_MV_CONFIG = """  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  %rows_per = index.constant {rp} : index
  %tg = index.constant {tg} : index
  %tg_less = index.constant {tgl} : index
  %row_groups = index.div %n, %rows_per : index
  %tg_pad = index.add %tokens, %tg_less : index
  %token_groups = index.div %tg_pad, %tg : index
  kernel.launch.config workgroups(%token_groups, %row_groups, %c1) workgroup_size(%lanes, %c1, %c1) : index"""
_KDEF = re.compile(r'kernel\.def export\("(\w+)"\) @\w+\(%n: index, %tokens: index\) \{\n(.*?)\n\} launch\('
                   r'%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer\) \{\n(.*)\n  kernel\.return\n\}\n$', re.S)


def _mv_parts(ktext):
    """(lanes, rows_per, tg, body) of a generated int8 matvec kernel, or None when it is not the expected shape."""
    m = _KDEF.match(ktext)
    if not m:
        return None
    cfg, body = m.group(2), m.group(3)
    v = {k: re.search(rf"%{k} = index\.constant (\d+) : index", cfg) for k in ("lanes", "rows_per", "tg")}
    if not all(v.values()):
        return None
    lanes, rp, tg = (int(v[k].group(1)) for k in ("lanes", "rows_per", "tg"))
    if cfg != _MV_CONFIG.format(lanes=lanes, rp=rp, tg=tg, tgl=tg - 1):
        return None
    if body.count("%group_id = kernel.workgroup.id<y> : index") != 1 or "kernel.return" in body:
        return None
    return lanes, rp, tg, body


def _qkv_kernel(name, parts):
    """One launch over q | k | v row groups: workgroup row-group id picks the matrix; each branch is that matvec's body
    verbatim (its own row base, weights and output), so every output element is computed exactly as unfused."""
    (lanes, _, tg, _), rps = parts[0], [p[1] for p in parts]
    out = [f'// QKV_FUSE: {name} = q | k | v int8 matvecs in one launch (row groups [0, gq) q, [gq, gq + gk) k, then v; bodies verbatim).\n'
           f'kernel.def export("{name}") @{name}(%nq: index, %nk: index, %nv: index, %tokens: index) {{\n'
           f"  %c1 = index.constant 1 : index\n  %lanes = index.constant {lanes} : index\n"
           f"  %rpq = index.constant {rps[0]} : index\n  %rpk = index.constant {rps[1]} : index\n  %rpv = index.constant {rps[2]} : index\n"
           f"  %tg = index.constant {tg} : index\n  %tg_less = index.constant {tg - 1} : index\n"
           "  %gq = index.div %nq, %rpq : index\n  %gk = index.div %nk, %rpk : index\n  %gv = index.div %nv, %rpv : index\n"
           "  %gqk = index.add %gq, %gk : index\n  %row_groups = index.add %gqk, %gv : index\n"
           "  %tg_pad = index.add %tokens, %tg_less : index\n  %token_groups = index.div %tg_pad, %tg : index\n"
           "  kernel.launch.config workgroups(%token_groups, %row_groups, %c1) workgroup_size(%lanes, %c1, %c1) : index\n"
           "} launch(%nq_arg: index, %nk_arg: index, %nv_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, "
           "%wq: buffer, %wk: buffer, %wv: buffer, %yq: buffer, %yk: buffer, %yv: buffer) {\n"
           "  %fz_gid = kernel.workgroup.id<y> : index\n  %fz_b0 = index.constant 0 : index\n"
           f"  %fz_rpq = index.constant {rps[0]} : index\n  %fz_rpk = index.constant {rps[1]} : index\n"
           + "".join(f"  %fz_n{t} = index.assume %n{t}_arg [{re.sub(r'%n_arg', f'%n{t}_arg', a)}] : index\n"
                     for t, a in zip("qk", (re.search(r"%n = index\.assume %n_arg \[(.*)\] : index", p[3]).group(1) for p in parts))) +
           "  %fz_gq = index.div %fz_nq, %fz_rpq : index\n  %fz_gk = index.div %fz_nk, %fz_rpk : index\n"
           "  %fz_gqk = index.add %fz_gq, %fz_gk : index\n  %fz_inq = index.cmp ult, %fz_gid, %fz_gq : index\n"
           "  %fz_ink = index.cmp ult, %fz_gid, %fz_gqk : index\n"]

    def body(p, tag, base, ind):
        b = p[3].replace("%group_id = kernel.workgroup.id<y> : index",
                         f"%fz_rel_{tag} = index.sub %fz_gid, {base} : index\n"
                         f"  %group_id = index.assume %fz_rel_{tag} [range(%fz_rel_{tag}, 0, 262143)] : index")
        b = re.sub(r"%n_arg\b", f"%n{tag}_arg", b)
        b = re.sub(r"%w\b", f"%w{tag}", b)
        b = re.sub(r"%y\b", f"%y{tag}", b)
        return "".join((ind + ln if ln.strip() else ln) + "\n" for ln in b.split("\n"))

    out.append("  scf.if %fz_inq {\n" + body(parts[0], "q", "%fz_b0", "  ") + "  } else {\n"
               "    scf.if %fz_ink {\n" + body(parts[1], "k", "%fz_gq", "    ") + "    } else {\n"
               + body(parts[2], "v", "%fz_gqk", "    ") + "    }\n  }\n  kernel.return\n}\n")
    return "".join(out)


def _qkv_cmd(cmd, text, made):
    lines = cmd.split("\n")
    i, n_fused = 0, 0
    while i < len(lines):
        if lines[i].strip() != "scf.if %mm {":
            i += 1
            continue
        blocks, j = [], i
        for want in ("q", "k", "v"):
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j >= len(lines) or lines[j].strip() != "scf.if %mm {":
                break
            els, end = _if_block(lines, j)
            if els is None:
                break
            ls = [(k, _QKV_LAUNCH.match(lines[k])) for k in range(els + 1, end)]
            ls = [(k, m) for k, m in ls if m]
            if not ls or any(m.group(6) != want or m.group(7) != want for _, m in ls) or \
                    any(ln.strip().startswith("kernel.launch") or ln.strip().startswith("template.apply")
                        for k, ln in enumerate(lines[els + 1:end], els + 1) if k not in dict(ls)):
                break
            blocks.append((j, els, end, ls))
            j = end + 1
        if len(blocks) != 3 or len({len(b[3]) for b in blocks}) != 1 or \
                len({m.group(4) for b in blocks for _, m in b[3]}) != 1:
            i += 1
            continue
        lq = blocks[0][3]
        new = {}
        ok = True
        for pos in range(len(lq)):
            ms = [b[3][pos][1] for b in blocks]
            names = [m.group(2) for m in ms]
            fm = [re.match(r"g_mv_(q\d_k|q\d_0|q8_0)_(k\d+_\w+)$", nm) for nm in names]
            if not all(fm) or len({f.group(2) for f in fm}) != 1:
                ok = False
                break
            fname = "g_mv3_" + "_".join(f.group(1) for f in fm) + "_" + fm[0].group(2)
            if fname not in made:
                parts = [_mv_parts(_kernel_text(text, nm) or "") for nm in names]
                if not all(parts) or len({(p[0], p[2]) for p in parts}) != 1:
                    ok = False
                    break
                made[fname] = _qkv_kernel(fname, parts)
            mq, mk, mv = ms
            new[lq[pos][0]] = (f"{mq.group(1)}kernel.launch @{fname}[{mq.group(3)}, {mk.group(3)}, {mv.group(3)}, %t]"
                               f"({mq.group(3)}, {mk.group(3)}, {mv.group(3)}, %t, %zero_i32, {mq.group(4)}, {mq.group(5)}, {mk.group(5)}, {mv.group(5)}, "
                               f"%q, %k, %v) : [index, index, index, index](index, index, index, index, i32, buffer, {mq.group(8)}, {mk.group(8)}, {mv.group(8)}, "
                               "buffer, buffer, buffer)")
        if not ok:
            i += 1
            continue
        for k, ln in new.items():
            lines[k] = ln
        # k and v: keep only their GEMM (then) branch
        for (_, els, end, _) in reversed(blocks[1:]):
            lines[els:end + 1] = [lines[els].replace("} else {", "}")]
        n_fused += 1
        i = blocks[0][2] + 1
    return "\n".join(lines), n_fused


def fuse_qkv(text):
    if not on("QKV_FUSE"):
        return text
    parts = re.split(r"(?m)^(?=command\.def )", text)
    made, total = {}, 0
    for i in range(1, len(parts)):
        parts[i], n = _qkv_cmd(parts[i], text, made)
        total += n
    text = "".join(parts)
    if made:
        text = _insert_kernels(text, [made[k] for k in sorted(made)])
    print(f"e2b_opt fuse_qkv: fused {total} q/k/v launch groups, kernels {sorted(made)}")
    return text


# ---- 6b. NORM_Q8_FUSE ------------------------------------------------------------------------------------------------
def _q8_epilogue(v, width, groups, tok, grp, rows, out, ind="    "):
    """Planar q8 of one 32-value group held by one lane (`v`: vector<32xf32>), arithmetic of the per-lane g_quant_q8
    (gen_llm; QUANT_Q8_FAST is bit-exact with it): codes at out[rows, groups, 32] i8, (f16-rounded d, sum q) at byte rows * width."""
    L = [f"%qz_c127 = scalar.constant 127.0 : f32", "%qz_zero_f = scalar.constant 0.0 : f32", "%qz_zero_i = scalar.constant 0 : i32",
         "%qz_zero8i = vector.splati 0 : vector<8xi32>", "%qz_ones8 = vector.splati 1 : vector<32xi8>",
         "%qz_zero32 = vector.splatf 0.0 : vector<32xf32>", "%qz_o0 = index.constant 0 : offset", "%qz_c0 = index.constant 0 : index",
         f"%qz_q_view = buffer.view {out}[%qz_o0] : buffer -> view<[{rows}]x{groups}x8xi32>",
         f"%qz_wb = index.constant {width} : offset",
         f"%qz_m_off = index.scale {rows}, %qz_wb : index, offset -> offset",
         f"%qz_m_view = buffer.view {out}[%qz_m_off] : buffer -> view<[{rows}]x{groups}x2xf32>",
         f"%qz_a = vector.absf {v} : vector<32xf32>",
         "%qz_amax = vector.reduce<maxnumf> %qz_a, %qz_zero_f : vector<32xf32>, f32",
         "%qz_d = scalar.divf %qz_amax, %qz_c127 : f32",
         "%qz_nz = scalar.cmpf one, %qz_amax, %qz_zero_f : f32",
         "%qz_dv = vector.splat %qz_d : vector<32xf32>",
         f"%qz_sc = vector.divf {v}, %qz_dv : vector<32xf32>",
         "%qz_rd = vector.roundf %qz_sc : vector<32xf32>",
         "%qz_nzv = vector.splat %qz_nz : vector<32xi1>",
         "%qz_rs = vector.select %qz_nzv, %qz_rd, %qz_zero32 : vector<32xf32>",
         "%qz_q = vector.fptosi %qz_rs : vector<32xf32> to vector<32xi8>",
         "%qz_qw = vector.bitcast %qz_q : vector<32xi8> to vector<8xi32>",
         f"vector.store %qz_qw, %qz_q_view[{tok}, {grp}, %qz_c0] : vector<8xi32>, view<[{rows}]x{groups}x8xi32>",
         "%qz_qs = vector.dot4i<s8s8> %qz_q, %qz_ones8, %qz_zero8i : vector<32xi8>, vector<32xi8>, vector<8xi32>",
         "%qz_qsi = vector.reduce<addi> %qz_qs, %qz_zero_i : vector<8xi32>, i32",
         "%qz_qsf = scalar.sitofp %qz_qsi : i32 to f32",
         "%qz_dh = scalar.fptrunc %qz_d : f32 to f16",
         "%qz_da = scalar.extf %qz_dh : f16 to f32",
         "%qz_meta = vector.from_elements %qz_da, %qz_qsf : vector<2xf32>",
         f"vector.store %qz_meta, %qz_m_view[{tok}, {grp}, %qz_c0] : vector<2xf32>, view<[{rows}]x{groups}x2xf32>"]
    return "".join(ind + ln + "\n" for ln in L)


_H_STORE = "    vector.store %hv, %h_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{G}x32xf32>\n"


def _norm_q8_kernel(ktext, H):
    """g_post_add_norm[_s] -> <name>_q8: same kernel plus %hq (planar q8 of the stored %h row) from the lane's 32 values."""
    G = H // 32
    m = re.match(r'kernel\.def export\("(\w+)"\) @(\w+)\(', ktext)
    name = m.group(1)
    st = _H_STORE.format(G=G)
    if ktext.count(st) != 1 or ktext.count("%h: buffer") != 1:
        return None
    k = ktext.replace(f'export("{name}") @{name}(', f'export("{name}_q8") @{name}_q8(', 1)
    k = re.sub(r"(\} launch\([^)]*)\) \{", r"\1, %hq: buffer) {", k, count=1)
    k = k.replace(st, st + _q8_epilogue("%hv", H, G, "%token", "%bl", "%tokens", "%hq"))
    return f"// NORM_Q8_FUSE: {name} + g_quant_q8 of its %h row (bit-exact with the two launches).\n" + k


def fuse_norm_q8(text, cfg):
    if not on("NORM_Q8_FUSE"):
        return text
    H = cfg["hidden"]
    QL = rf"kernel\.launch @g_quant_q8\[%t, %nH\]\(%t, %nH, %h, %h16q\) : \[index, index\]\(index, index, buffer, buffer\)"
    n_a = n_b = 0
    # (a) decode branch: `g_post_add_norm(..., %h)` then `g_quant_q8(%h -> %h16q)`
    pat_a = re.compile(rf"kernel\.launch @(g_post_add_norm|g_post_add_norm_s)\[%t\]\(%t, ([^)]*), %h\) : \[index\]\(([^)]*), buffer\)\n\s*{QL}")

    def sub_a(m):
        nonlocal n_a
        n_a += 1
        return f"kernel.launch @{m.group(1)}_q8[%t](%t, {m.group(2)}, %h, %h16q) : [index]({m.group(3)}, buffer, buffer)"
    text = pat_a.sub(sub_a, text)
    # (b) unconditional g_post_add_norm_s(..., %h, %lscale) [comment] then `scf.if %mm { row_scale(%h) } else { g_quant_q8(%h) }`
    pat_b = re.compile(rf"(?m)^(\s*)(kernel\.launch @g_post_add_norm_s)(\[%t\]\(%t, [^)]*, %h, %\w+)\) : \[index\]\(([^)]*)\)\n"
                       rf"((?:\s*//[^\n]*\n)?)"
                       rf"(\s*)scf\.if %mm \{{\n(\s*kernel\.launch @g_row_scale_f16\[%t\]\(%t, %nH, %h, %s_h, %h16\)[^\n]*)\n\s*\}} else \{{\n\s*{QL}\n\s*\}}")

    def sub_b(m):
        nonlocal n_b
        n_b += 1
        ind, i2 = m.group(1), m.group(6)
        return (f"{m.group(5)}{i2}scf.if %mm {{\n{i2}  {m.group(2)}{m.group(3)}) : [index]({m.group(4)})\n{m.group(7)}\n"
                f"{i2}}} else {{\n{i2}  kernel.launch @g_post_add_norm_s_q8{m.group(3)}, %h16q) : [index]({m.group(4)}, buffer)\n{i2}}}")
    text = pat_b.sub(sub_b, text)
    # (c) @llm_advance: `scf.if %gemm { g_post_add_norm_s_lv } else { g_post_add_norm_s(..., %h, %lscale) }` [comment]
    #     `scf.if %mm { row_scale(%h) } else { g_quant_q8(%h) }`
    pat_c = re.compile(rf"(?m)^(\s*)scf\.if %gemm \{{\n(\s*kernel\.launch @g_post_add_norm_s_lv\[[^\n]*)\n\s*\}} else \{{\n"
                       rf"(\s*)(kernel\.launch @g_post_add_norm_s)(\[%t\]\(%t, [^)]*, %h, %\w+)\) : \[index\]\(([^)]*)\)\n\s*\}}\n"
                       rf"((?:\s*//[^\n]*\n)?)"
                       rf"(\s*)scf\.if %mm \{{\n(\s*kernel\.launch @g_row_scale_f16\w*\[%t\]\(%t, (?:%info, )?%nH, %h, %s_h, %h16\)[^\n]*)\n\s*\}} else \{{\n\s*{QL}\n\s*\}}")

    def sub_c(m):
        nonlocal n_b
        n_b += 1
        i1, i3, i8 = m.group(1), m.group(3), m.group(8)
        return (f"{i1}scf.if %gemm {{\n{m.group(2)}\n{i1}}} else {{\n{i3}scf.if %mm {{\n{i3}  {m.group(4)}{m.group(5)}) : [index]({m.group(6)})\n"
                f"{i3}}} else {{\n{i3}  kernel.launch @g_post_add_norm_s_q8{m.group(5)}, %h16q) : [index]({m.group(6)}, buffer)\n{i3}}}\n{i1}}}\n"
                f"{m.group(7)}{i8}scf.if %mm {{\n{m.group(9)}\n{i8}}}")
    text = pat_c.sub(sub_c, text)
    ks = []
    for nm in ("g_post_add_norm", "g_post_add_norm_s"):
        if re.search(rf"kernel\.launch @{nm}_q8\[", text):
            k = _norm_q8_kernel(_kernel_text(text, nm), H)
            assert k, nm
            ks.append(k)
    if ks:
        text = _insert_kernels(text, ks)
    print(f"e2b_opt fuse_norm_q8: {n_a} decode-branch + {n_b} split launches fused")
    return text


# ---- 6c. AS_NORM_FUSE ------------------------------------------------------------------------------------------------
_AS_ARGS = ("add", "scaled", "a", "w", "b", "scale", "out")
_AS_HEAD = re.compile(r'kernel\.def export\("g_as_norm"\) @g_as_norm\(%tokens: index\) \{\n(.*?)\n\} launch\(%tokens_arg: index, %add: i32, '
                      r'%scaled: i32, %a: buffer, %w: buffer, %b: buffer, %scale: buffer, %out: buffer\) \{\n(.*)\n  kernel\.return\n\}\n$', re.S)


def _as_stage(body, k):
    """g_as_norm's body as stage k: every SSA name prefixed s{k}_, its arguments -> %{arg}{k}."""
    names = set(re.findall(r"(%\w+)(?=(?:, %\w+)* = )", body)) | set(re.findall(r"scf\.for (%\w+) = ", body)) | \
        set(re.findall(r"\((%\w+) = %\w+ : ", body))
    names -= {f"%{a}" for a in _AS_ARGS} | {"%tokens_arg"}
    out = body
    for nm in sorted(names, key=len, reverse=True):
        out = re.sub(rf"{re.escape(nm)}\b", f"%s{k}_{nm[1:]}", out)
    for a in _AS_ARGS:
        out = re.sub(rf"%{a}\b", f"%{a}{k}", out)
    return out


def _as_norm_q8_kernel(ktext, stages):
    """g_as_norm_q8 (stages=1) / g_as_norm2_q8 (stages=2): g_as_norm bodies back to back (stage 2 reads stage 1's output
    row: one element per lane, the lane's own store), then QUANT_Q8_FAST's arithmetic on the last stage's output row
    (one 32-lane wave per 32-value group). Bit-exact with the 2 / 3 separate launches."""
    m = _AS_HEAD.match(ktext)
    if not m:
        return None
    cfg, body = m.group(1), m.group(2)
    W = int(re.search(r"%width = index\.constant (\d+) : index", body).group(1))
    if W != 256 or "workgroup_size(%c256, %c1, %c1)" not in cfg or "[%lane to %width step %c256i]" not in body:
        return None   # one element per lane is what lets stage 2 / the quant read the lane's own stored value
    name = "g_as_norm_q8" if stages == 1 else "g_as_norm2_q8"
    # stage k > 1 reads stage k - 1's output through the same buffer argument (no cross-argument aliasing to assume)
    args = ", ".join(f"%add{k}: i32, %scaled{k}: i32, " + (f"%a{k}: buffer, " if k == 1 else "") +
                     f"%w{k}: buffer, %b{k}: buffer, %scale{k}: buffer, %out{k}: buffer" for k in range(1, stages + 1))
    s = stages
    q = f"""  %qz_zero = index.constant 0 : offset
  %qz_c0 = index.constant 0 : index
  %qz_c32 = index.constant 32 : index
  %qz_zero_f = scalar.constant 0.0 : f32
  %qz_c127 = scalar.constant 127.0 : f32
  %qz_tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %qz_tid = kernel.workgroup.id<x> : index
  %qz_token = index.assume %qz_tid [range(%qz_tid, 0, 2147483646), lt(%qz_tid, %qz_tokens)] : index
  %qz_wid = kernel.workitem.id<x> : index
  %qz_c = index.assume %qz_wid [range(%qz_wid, 0, 255)] : index
  %qz_g0 = index.div %qz_c, %qz_c32 : index
  %qz_g = index.assume %qz_g0 [range(%qz_g0, 0, 7)] : index
  %qz_l0 = index.rem %qz_c, %qz_c32 : index
  %qz_l = index.assume %qz_l0 [range(%qz_l0, 0, 31)] : index
  %qz_o_view = buffer.view %out{s}[%qz_zero] : buffer -> view<[%qz_tokens]x{W}xf32>
  %qz_q_view = buffer.view %oq[%qz_zero] : buffer -> view<[%qz_tokens]x{W // 32}x32xi8>
  %qz_wb = index.constant {W} : offset
  %qz_m_off = index.scale %qz_tokens, %qz_wb : index, offset -> offset
  %qz_m_view = buffer.view %oq[%qz_m_off] : buffer -> view<[%qz_tokens]x{W // 32}x2xf32>
  %qz_v = view.load %qz_o_view[%qz_token, %qz_c] : view<[%qz_tokens]x{W}xf32> -> f32
  %qz_a = scalar.absf %qz_v : f32
  %qz_amax0 = kernel.subgroup.reduce<maxnumf> %qz_a : f32
  %qz_amax = scalar.maxnumf %qz_amax0, %qz_zero_f : f32
  %qz_d = scalar.divf %qz_amax, %qz_c127 : f32
  %qz_nz = scalar.cmpf one, %qz_amax, %qz_zero_f : f32
  %qz_sc = scalar.divf %qz_v, %qz_d : f32
  %qz_rd = scalar.roundf %qz_sc : f32
  %qz_rs = scf.select %qz_nz, %qz_rd, %qz_zero_f : f32
  %qz_qi = scalar.fptosi %qz_rs : f32 to i32
  %qz_q = scalar.trunci %qz_qi : i32 to i8
  view.store %qz_q, %qz_q_view[%qz_token, %qz_g, %qz_l] : i8, view<[%qz_tokens]x{W // 32}x32xi8>
  %qz_qsi = kernel.subgroup.reduce<addi> %qz_qi : i32
  %qz_lead = index.cmp eq, %qz_l, %qz_c0 : index
  scf.if %qz_lead {{
    %qz_qsf = scalar.sitofp %qz_qsi : i32 to f32
    %qz_dh = scalar.fptrunc %qz_d : f32 to f16
    %qz_da = scalar.extf %qz_dh : f16 to f32
    %qz_meta = vector.from_elements %qz_da, %qz_qsf : vector<2xf32>
    vector.store %qz_meta, %qz_m_view[%qz_token, %qz_g, %qz_c0] : vector<2xf32>, view<[%qz_tokens]x{W // 32}x2xf32>
  }}
"""
    return (f"// AS_NORM_FUSE: {stages} x g_as_norm + g_quant_q8 of the last output in one launch (bit-exact with the separate launches).\n"
            f'kernel.def export("{name}") @{name}(%tokens: index) {{\n{cfg}\n}} launch(%tokens_arg: index, {args}, %oq: buffer) {{\n'
            + "".join((re.sub(rf"%a{k}\b", f"%out{k - 1}", _as_stage(body, k)) if k > 1 else _as_stage(body, k)) + "\n" for k in range(1, stages + 1)) + q + "  kernel.return\n}\n")


def fuse_as_norm(text):
    if not on("AS_NORM_FUSE"):
        return text
    N = rf"kernel\.launch @g_as_norm\[%t\]\(%t, ([^)]*)\) : \[index\]\(index, ([^)]*)\)"
    # second (quantized) norm, then `scf.if %mm { row_scale(out) } else { g_quant_q8(out -> oq) }`
    pat = re.compile(rf"(?m)^(?P<ind>[ ]*)(?:(?P<l1>{N})\n(?P<mid>(?:[ ]*(?://[^\n]*|%\w+ = (?:command\.parameter|index\.constant|scalar\.constant) [^\n]*)\n)*)[ ]*)?"
                     rf"(?P<l2>{N})\n"
                     rf"[ ]*scf\.if %mm \{{\n(?P<rs>[ ]*kernel\.launch @g_row_scale_f16\[%t\]\(%t, (?P<w>%\w+), (?P<o>%\w+), [^\n]*)\n"
                     rf"[ ]*\}} else \{{\n[ ]*kernel\.launch @g_quant_q8\[%t, (?P=w)\]\(%t, (?P=w), (?P=o), (?P<oq>%\w+)\) : [^\n]*\n[ ]*\}}")
    n = {1: 0, 2: 0}

    def sub(m):
        l2 = re.match(N, m.group("l2"))
        args2, types2 = l2.group(1), l2.group(2)
        if args2.split(", ")[-1] != m.group("o"):
            return m.group(0)
        ind = m.group("ind")
        if m.group("l1"):
            l1 = re.match(N, m.group("l1"))
            args1, types1 = l1.group(1), l1.group(2)
            if args1.split(", ")[-1] != args2.split(", ")[2]:   # stage 2 must normalize stage 1's output row
                return m.group(0)
            n[2] += 1
            a2, t2 = args2.split(", "), types2.split(", ")
            a2, t2 = ", ".join(a2[:2] + a2[3:]), ", ".join(t2[:2] + t2[3:])   # stage 2's input row is stage 1's %out1
            return (f"{m.group('mid')}{ind}scf.if %mm {{\n{ind}  {m.group('l1')}\n{ind}  {m.group('l2')}\n{m.group('rs')}\n{ind}}} else {{\n"
                    f"{ind}  kernel.launch @g_as_norm2_q8[%t](%t, {args1}, {a2}, {m.group('oq')}) : [index](index, {types1}, {t2}, buffer)\n{ind}}}")
        n[1] += 1
        return (f"{ind}scf.if %mm {{\n{ind}  {m.group('l2')}\n{m.group('rs')}\n{ind}}} else {{\n"
                f"{ind}  kernel.launch @g_as_norm_q8[%t](%t, {args2}, {m.group('oq')}) : [index](index, {types2}, buffer)\n{ind}}}")
    text = pat.sub(sub, text)
    ks = []
    kt = _kernel_text(text, "g_as_norm")
    for st, nm in ((1, "g_as_norm_q8"), (2, "g_as_norm2_q8")):
        if n[st]:
            k = _as_norm_q8_kernel(kt, st)
            assert k, nm
            ks.append(k)
    if ks:
        text = _insert_kernels(text, ks)
    print(f"e2b_opt fuse_as_norm: {n[2]} two-norm + {n[1]} one-norm chains fused with their g_quant_q8")
    return text


# ---- 6d. PLE_GATE_FUSE -----------------------------------------------------------------------------------------------
_STORE_ROW = re.compile(r"(?m)^(\s*)func\.call @g_store_row\(%y, %tokens, %n, (%\w+), (%\w+), (%\w+), %accumulate\) : "
                        r"\(buffer, index, index, index, index, f32, i32\) -> \(\)$")


def _ple_gate_parts(text):
    """(gelu lines with %x as input, result name, L, P) of the generated g_ple_gate, or None."""
    k = _kernel_text(text, "g_ple_gate")
    if not k:
        return None
    m = re.search(r"\n  %x = view\.load %pg_view\[%token, %lane\] : view<\[%tokens\]x(\d+)xf32> -> f32\n(.*?)\n"
                  r"  %m = view\.load %ple_view\[%token, %layer, %lane\] : view<\[%tokens\]x(\d+)x\1xf32> -> f32\n"
                  r"  %r = scalar\.mulf (%\w+), %m : f32\n  view\.store %r, %pg_view\[%token, %lane\]", k, re.S)
    if not m or "view." in m.group(2):
        return None
    return m.group(2), m.group(4), int(m.group(3)), int(m.group(1))


def _mv_pgate_kernel(ktext, gate):
    """<f32 matvec>_pg: the PLE inp_gate matvec with g_ple_gate applied to each stored element (accumulate=0 launches only:
    the element g_ple_gate would load is exactly the value stored)."""
    gl, gres, L, P = gate
    m = re.match(r'kernel\.def export\("(\w+)"\) @(\w+)\(', ktext)
    name = m.group(1)
    if not re.search(r"\} launch\([^)]*%accumulate: i32, %x: buffer, %w: buffer, %y: buffer\) \{", ktext):
        return None
    k = ktext.replace(f'export("{name}") @{name}(', f'export("{name}_pg") @{name}_pg(', 1)
    k = re.sub(r"(\} launch\([^)]*)\) \{", r"\1, %ple_layer_arg: index, %ple: buffer) {", k, count=1)
    cnt = [0]

    def sub(mm):
        i = cnt[0]
        cnt[0] += 1
        ind, tok, row, val = mm.groups()
        p = f"%pg{i}_"
        g = re.sub(r"%x\b", val, gl)
        g = re.sub(r"%(gx\w*)\b", lambda q: p + q.group(1), g)
        lines = [ln.strip() for ln in g.split("\n")] + [
            f"{p}o0 = index.constant 0 : offset",
            f"{p}layer = index.assume %ple_layer_arg [range(%ple_layer_arg, 0, {L - 1})] : index",
            f"{p}tok = index.assume {tok} [lt({tok}, %tokens)] : index",
            f"{p}row = index.assume {row} [range({row}, 0, {P - 1})] : index",
            f"{p}view = buffer.view %ple[{p}o0] : buffer -> view<[%tokens]x{L}x{P}xf32>",
            f"{p}m = view.load {p}view[{p}tok, {p}layer, {p}row] : view<[%tokens]x{L}x{P}xf32> -> f32",
            f"{p}r = scalar.mulf {p}{gres[1:]}, {p}m : f32",
            f"func.call @g_store_row(%y, %tokens, %n, {tok}, {row}, {p}r, %accumulate) : (buffer, index, index, index, index, f32, i32) -> ()"]
        return "".join(ind + ln + "\n" for ln in lines).rstrip("\n")
    k = _STORE_ROW.sub(sub, k)
    if not cnt[0]:
        return None
    return f"// PLE_GATE_FUSE: {name} + g_ple_gate on its stored elements (launch with accumulate 0; bit-exact with the two launches).\n" + k


def fuse_ple_gate(text):
    if not on("PLE_GATE_FUSE"):
        return text
    gate = _ple_gate_parts(text)
    if not gate:
        print("e2b_opt fuse_ple_gate: g_ple_gate not in the expected shape, skipped")
        return text
    LRE = re.compile(r"^(\s*)kernel\.launch @(g_mv_f32_\w+)\[(%\w+), %t\]\(\3, %t, %zero_i32, (%\w+), (%w_pgate_\d+), %pg\) : "
                     r"\[index, index\]\(index, index, i32, buffer, (view<\d+xi8>), buffer\)$")
    GRE = re.compile(r"^\s*kernel\.launch @g_ple_gate\[%t\]\(%t, (%\w+), %pg, %ple\) : \[index\]\(index, index, buffer, buffer\)$")
    parts = re.split(r"(?m)^(?=command\.def )", text)
    names, total = set(), 0
    for pi in range(1, len(parts)):
        lines = parts[pi].split("\n")
        i = 0
        while i < len(lines):
            if lines[i].strip() != "scf.if %mm {":
                i += 1
                continue
            els, end = _if_block(lines, i)
            gm = GRE.match(lines[end + 1]) if end + 1 < len(lines) else None
            gemm = None   # @llm_advance form: `scf.if %gemm { g_ple_gate_lv } else { g_ple_gate }` right after
            if not gm and end + 1 < len(lines) and lines[end + 1].strip() == "scf.if %gemm {":
                gels, gend = _if_block(lines, end + 1)
                if gels is not None and gend == gels + 2 and GRE.match(lines[gels + 1]):
                    gm, gemm = GRE.match(lines[gels + 1]), gels + 1
            ls = [(k, LRE.match(lines[k])) for k in range(els + 1, end)] if els is not None else []
            ls = [(k, m) for k, m in ls if m]
            others = [k for k in range(els + 1, end) if lines[k].strip().startswith(("kernel.launch", "template.apply"))
                      and k not in dict(ls)] if els is not None else [1]
            if not gm or not ls or others:
                i = end + 1
                continue
            for k, m in ls:
                names.add(m.group(2))
                lines[k] = (f"{m.group(1)}kernel.launch @{m.group(2)}_pg[{m.group(3)}, %t]({m.group(3)}, %t, %zero_i32, {m.group(4)}, {m.group(5)}, %pg, "
                            f"{gm.group(1)}, %ple) : [index, index](index, index, i32, buffer, {m.group(6)}, buffer, index, buffer)")
            if gemm is not None:   # g_ple_gate's branch also serves 17..63-token GEMM epochs: keep it there only
                ind = re.match(r"\s*", lines[gemm]).group(0)
                lines[gemm:gemm + 1] = [f"{ind}scf.if %mm {{", "  " + lines[gemm], f"{ind}}}"]
            else:
                gl = lines[end + 1]
                ind = re.match(r"\s*", lines[els]).group(0)
                lines[end + 1:end + 2] = []
                lines[els:els] = [ind + "  " + gl.strip()]   # the GEMM branch keeps the separate g_ple_gate
            total += 1
            i = end + 2
        parts[pi] = "\n".join(lines)
    text = "".join(parts)
    ks = []
    for nm in sorted(names):
        k = _mv_pgate_kernel(_kernel_text(text, nm), gate)
        assert k, nm
        ks.append(k)
    if ks:
        text = _insert_kernels(text, ks)
    print(f"e2b_opt fuse_ple_gate: {total} launches fused into {sorted(names)}")
    return text


# 7. Short-context decode attention (GD_SHORT=1) and the fused d256 combine (GD_SHORT_FUSE=1)
# ======================================================================================================================
# Each split workgroup (token, split) of gd{256,512}_attention_split keeps its 8 waves and its key range, but the waves
# split the KEYS instead of the query heads: wave w = (key group kg, dim slice hf) scores KPW consecutive keys of the
# range for all 8 query heads over 256 dims (lane l holds dims 8l..8l+7 of the slice, all 8 heads in registers), so each
# K/V element is loaded and converted once per workgroup and every load of the wave is issued before the first use (no
# 16-key loop with serial waits). d512: two dim slices exchange their half-dot partials through LDS. Per-wave online
# softmax, then an LDS merge across the key groups (common max first, then a 3/2-round add tree) writes the SAME
# (m, l, acc) partial of the split, so the combine kernel is unchanged. Tokens above the threshold (and dead tokens) run
# the kernel's previous body verbatim.
GS_KPW = {256: 4, 512: 8}   # keys per wave: 8 waves x KPW / (D / 256) = 32 keys per workgroup chunk


class _GsEmit:
    def __init__(self):
        self.lines = []
        self.n = 0
        self.depth = 1
        self.ci_set, self.cl_set = set(), set()

    def __call__(self, s):
        self.lines.append("  " * self.depth + s)

    def v(self, tag):
        self.n += 1
        return f"%gs_{tag}_{self.n}"

    def ci(self, v):   # index constant
        self.ci_set.add(v)
        return f"%gs_i{v}"

    def cl(self, v):   # i32 constant (lanes, shuffle distances)
        self.cl_set.add(v)
        return f"%gs_l{v}"

    def open(self, s):
        self(s)
        self.depth += 1

    def close(self, s="}"):
        self.depth -= 1
        self(s)


def _gs_parse(orig, text):
    def one(pat, default=None):
        m = re.search(pat, orig)
        if m:
            return m.group(1)
        assert default is not None, pat
        return default
    D = 512 if "gd512_attention_split" in orig[:200] else 256
    cnt = one(r"func\.call @(g\w*split_count)\(")
    kvfn = one(r"func\.call @(g_kv_offset\w*)\(")
    a = text.index(f"func.def inline @{kvfn}(")
    kvdef = text[a:text.index("func.return", a)]
    rec = int(re.search(r"%record_stride = index\.constant (\d+) : offset", kvdef).group(1))
    posb = int(re.search(r"%position_bytes = index\.constant (\d+) : offset", kvdef).group(1))
    assert "view<5xi64>" in kvdef and "view.load %records[4]" in kvdef and "%page_base = index.mul %physical, %c16" in kvdef, kvfn
    pbv = int(one(r"%position_bytes_v = index\.constant (\d+) : offset"))
    assert pbv == posb, (pbv, posb)
    p = dict(D=D, cnt=cnt, kvfn=kvfn, rec=rec, posb=posb,
             window=int(one(r"%window = index\.constant (\d+) : index")),
             wless=int(one(r"%window_less = index\.constant (\d+) : index")),
             scale=one(r"%scale = scalar\.constant (\S+) : f32", "1.0"))
    assert f"view<[%tokens]x8x32x{D // 32}xf32>" in orig, "GD_SHORT expects 8 query heads, 32 lanes x D/32"
    assert "%kv_head = index.assume %kv_id [range(%kv_id, 0, 0)]" in orig, "GD_SHORT expects one KV head"
    assert "workgroups(%tokens, %ckvh, %cS) workgroup_size(%clanes, %c1, %c1)" in orig and "%clanes = index.constant 256" in orig
    assert "%cS = index.constant 64 : index" in orig and f"view<[%tokens]x8x64x32x{D // 32}xf32>" in orig
    return p


def _gs_bfly(E, vals, tag):
    """Transposed butterfly over xor 1, 2, 4, 8, 16: 32 per-lane values -> lane l holds the 32-lane sum of value
    j(l) = 16*b0 + 8*b1 + 4*b2 + 2*b3 + b4 (b_i = bit i of l). Only the last stage crosses half-waves."""
    n = len(vals)
    assert n == 32
    for m in (1, 2, 4, 8, 16):
        half = n // 2
        new = []
        for i in range(half):
            sd, kp, r, u, o = (E.v(f"{tag}{x}") for x in ("sd", "kp", "r", "u", "o"))
            E(f"{sd} = scf.select %gs_ab{m}, {vals[i]}, {vals[i + half]} : f32")
            E(f"{kp} = scf.select %gs_ab{m}, {vals[i + half]}, {vals[i]} : f32")
            E(f"{r}, {u} = kernel.subgroup.shuffle<xor> {sd}, {E.cl(m)}, %gs_l32 : f32, i32, i32")
            E(f"{o} = scalar.addf {kp}, {r} : f32")
            new.append(o)
        vals, n = new, half
    return vals[0]


def _gs_xor(E, x, m, op, tag):
    r, u, o = E.v(tag + "r"), E.v(tag + "u"), E.v(tag)
    E(f"{r}, {u} = kernel.subgroup.shuffle<xor> {x}, {E.cl(m)}, %gs_l32 : f32, i32, i32")
    E(f"{o} = scalar.{op} {x}, {r} : f32")
    return o


def _gs_short_split(E, p, W=8, KPW=None, cnt=None):
    """The short path for one (token, split) workgroup; runs inside `scf.if %gs_short`. Writes the split's partial.
    Lane l after a butterfly holds key kq = b1 + 2*b0 of its 4-key group and head hd = b4 + 2*b3 + 4*b2, so per-head
    reductions over keys are xor 1 / xor 2 (DPP). Values every lane needs (alpha, p, m, l per head) go through LDS
    (one store, vector loads) instead of per-value cross-lane broadcasts."""
    D = p["D"]
    NS = D // 256
    KG = W // NS
    KPW = KPW or GS_KPW[D]
    cnt = cnt or p["cnt"]
    CH = KG * KPW   # keys per chunk of the workgroup
    NG = KPW // 4
    assert NG * 4 == KPW and (W == 8 and CH == 32 or W == 1)
    SLOTS = max(KG // 2, 1) * NS
    V8 = "vector<8xf32>"
    V4 = "vector<4xf32>"
    BAR = "kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)"
    E(f"%gs_seff = func.call @{cnt}(%gs_visb) : (index) -> (index)")
    E("%gs_act = index.cmp ult, %gs_split, %gs_seff : index")
    E.open("scf.if %gs_act {")
    E("%gs_rb = scalar.assume %gs_row32 [range(%gs_row32, 0, 2147483646)] : i32")
    E("%gs_row = index.cast %gs_rb : i32 to index")
    E(f"%gs_padded = index.add %gs_context, {E.ci(15)} : index")
    E(f"%gs_blocks = index.div %gs_padded, {E.ci(16)} : index")
    E(f"%gs_last = index.sub %gs_blocks, {E.ci(1)} : index")
    E(f"%gs_kplane = index.mul %gs_layer, {E.ci(2)} : index")
    E(f"%gs_posb = index.constant {p['posb']} : offset")
    E("%gs_pstride = index.scale %gs_pool, %gs_posb : index, offset -> offset")
    # the split's key range (exactly the previous body's)
    E(f"%gs_sless = index.sub %gs_seff, {E.ci(1)} : index")
    E("%gs_perp = index.add %gs_visb, %gs_sless : index")
    E("%gs_per = index.div %gs_perp, %gs_seff : index")
    E("%gs_str = index.mul %gs_split, %gs_per : index")
    E("%gs_start = index.min %gs_str, %gs_visb : index")
    E("%gs_spr = index.add %gs_str, %gs_per : index")
    E("%gs_stop = index.min %gs_spr, %gs_visb : index")
    E("%gs_lo = index.add %gs_wlowb, %gs_start : index")
    E("%gs_hi = index.add %gs_wlowb, %gs_stop : index")
    E(f"%gs_hi1v = index.max %gs_hi, {E.ci(1)} : index")
    E(f"%gs_hi1 = index.sub %gs_hi1v, {E.ci(1)} : index")
    # wave roles
    if NS == 1:
        E(f"%gs_kg = index.assume %gs_wave [range(%gs_wave, 0, {W - 1})] : index")
        E("%gs_hf = index.constant 0 : index")
    else:
        E(f"%gs_kgv = index.div %gs_wave, {E.ci(NS)} : index")
        E(f"%gs_kg = index.assume %gs_kgv [range(%gs_kgv, 0, {KG - 1})] : index")
        E(f"%gs_hfv = index.rem %gs_wave, {E.ci(NS)} : index")
        E(f"%gs_hf = index.assume %gs_hfv [range(%gs_hfv, 0, {NS - 1})] : index")
        E("%gs_hfb = index.constant 512 : offset")
        E("%gs_hfoff = index.scale %gs_hf, %gs_hfb : index, offset -> offset")
    E(f"%gs_kgoff = index.mul %gs_kg, {E.ci(KPW)} : index")
    E(f"%gs_slw = index.madd %gs_hf, {E.ci(32)}, %gs_lane : index")
    E(f"%gs_sl = index.assume %gs_slw [range(%gs_slw, 0, {NS * 32 - 1})] : index")
    # this lane's (key, head) after a butterfly
    E(f"%gs_kqv = index.madd %gs_ar1, {E.ci(2)}, %gs_ar2 : index")
    E("%gs_kq = index.assume %gs_kqv [range(%gs_kqv, 0, 3)] : index")
    E(f"%gs_hd0 = index.madd %gs_ar4, {E.ci(2)}, %gs_ar8 : index")
    E(f"%gs_hdv = index.madd %gs_hd0, {E.ci(2)}, %gs_ar16 : index")
    E("%gs_hd = index.assume %gs_hdv [range(%gs_hdv, 0, 7)] : index")
    E(f"%gs_hkv = index.madd %gs_hd, {E.ci(4)}, %gs_kq : index")
    E("%gs_hk = index.assume %gs_hkv [range(%gs_hkv, 0, 31)] : index")
    E(f"%gs_kq0 = index.cmp eq, %gs_kq, {E.ci(0)} : index")
    # q of the 8 heads (this lane's 8 dims of the slice), scaled
    E(f"%gs_qview = buffer.view %q[%gs_zero] : buffer -> view<[%gs_tokens]x8x{NS * 32}x8xf32>")
    E(f"%gs_sc = scalar.constant {p['scale']} : f32")
    E(f"%gs_scv = vector.splat %gs_sc : {V8}")
    for h in range(8):
        E(f"%gs_qr{h} = vector.load %gs_qview[%gs_token, {E.ci(h)}, %gs_sl, {E.ci(0)}] : view<[%gs_tokens]x8x{NS * 32}x8xf32> -> {V8}")
        E(f"%gs_q{h} = vector.mulf %gs_qr{h}, %gs_scv : {V8}")
    # the row's page map
    E(f"%gs_recb = index.constant {p['rec']} : offset")
    E("%gs_recoff = index.scale %gs_row, %gs_recb : index, offset -> offset")
    E("%gs_recs = buffer.view %origins[%gs_recoff] : buffer -> view<5xi64>")
    E("%gs_map64 = view.load %gs_recs[4] : view<5xi64> -> i64")
    E("%gs_mapb = scalar.assume %gs_map64 [range(%gs_map64, 0, 9223372036854775807)] : i64")
    E("%gs_mapo = index.cast %gs_mapb : i64 to offset")
    E("%gs_map = buffer.view %origins[%gs_mapo] : buffer -> view<[%gs_blocks]xi32>")
    # per-wave LDS rows: p of each 4-key group and alpha, [head*4 + key]
    E(f"%gs_pv = buffer.view %gs_lds[%gs_po] : buffer -> view<{W}x{NG + 1}x32xf32>")
    # key loop over 32-key chunks of the split (one trip for every split of <= 32 keys)
    accs = [f"%gs_acc{h}" for h in range(8)]
    ia = ", ".join(["%gs_mr = %gs_nbig : f32", "%gs_lr = %gs_zf : f32"] + [f"{a} = %gs_zv4 : {V8}" for a in accs])
    rt = ", ".join(["f32", "f32"] + [V8] * 8)
    res = ", ".join(["%gs_mf", "%gs_lf"] + [f"%gs_af{h}" for h in range(8)])
    E.open(f"{res} = scf.for %gs_c = [%gs_lo to %gs_hi step {E.ci(CH)}]({ia}) -> ({rt}) {{")
    E("%gs_base = index.add %gs_c, %gs_kgoff : index")
    kcs = []
    for kk in range(KPW):
        key, kc = E.v(f"key{kk}_"), E.v(f"kc{kk}_")
        E(f"{key} = index.add %gs_base, {E.ci(kk)} : index")
        E(f"{kc}v = index.min {key}, %gs_hi1 : index")
        E(f"{kc} = index.assume {kc}v [range({kc}v, 0, 262143)] : index")
        kcs.append(kc)
    for nm, kc in (("a", kcs[0]), ("b", kcs[-1])):
        E(f"%gs_pg{nm}v = index.div {kc}, {E.ci(16)} : index")
        E(f"%gs_pg{nm} = index.assume %gs_pg{nm}v [range(%gs_pg{nm}v, 0, %gs_last), lt(%gs_pg{nm}v, %gs_blocks)] : index")
        E(f"%gs_ph{nm}32 = view.load %gs_map[%gs_pg{nm}] : view<[%gs_blocks]xi32> -> i32")
        E(f"%gs_ph{nm}b = scalar.assume %gs_ph{nm}32 [range(%gs_ph{nm}32, 0, 134217727)] : i32")
        E(f"%gs_ph{nm} = index.cast %gs_ph{nm}b : i32 to index")
    kh, vh = [], []
    for kk, kc in enumerate(kcs):
        pg, same, ph, pb, wi, slot, ps, kb = (E.v(f"{x}{kk}_") for x in ("pg", "same", "ph", "pb", "wi", "slot", "ps", "kb"))
        E(f"{pg} = index.div {kc}, {E.ci(16)} : index")
        E(f"{same} = index.cmp eq, {pg}, %gs_pgav : index")
        E(f"{ph} = scf.select {same}, %gs_pha, %gs_phb : index")
        E(f"{pb} = index.mul {ph}, {E.ci(16)} : index")
        E(f"{wi} = index.rem {kc}, {E.ci(16)} : index")
        E(f"{slot} = index.add {pb}, {wi} : index")
        E(f"{ps} = index.madd %gs_kplane, %gs_pool, {slot} : index")
        E(f"{kb} = index.scale {ps}, %gs_posb : index, offset -> offset")
        if NS > 1:
            kb2 = E.v(f"kbh{kk}_")
            E(f"{kb2} = index.add {kb}, %gs_hfoff : offset")
            kb = kb2
        kv, vo, vv, k_, v_ = (E.v(f"{x}{kk}_") for x in ("kvw", "vo", "vvw", "kh", "vh"))
        E(f"{kv} = buffer.view %arena[{kb}] : buffer -> view<32x8xf16>")
        E(f"{k_} = vector.load {kv}[%gs_lane, {E.ci(0)}] : view<32x8xf16> -> vector<8xf16>")
        E(f"{vo} = index.add {kb}, %gs_pstride : offset")
        E(f"{vv} = buffer.view %arena[{vo}] : buffer -> view<32x8xf16>")
        E(f"{v_} = vector.load {vv}[%gs_lane, {E.ci(0)}] : view<32x8xf16> -> vector<8xf16>")
        kh.append(k_)
        vh.append(v_)
    # scores: group g = keys 4g..4g+3 x 8 heads, value index j = 8*key + head
    sraw = []
    for g in range(NG):
        vals = []
        for kq in range(4):
            kf = E.v(f"kf{g}{kq}_")
            E(f"{kf} = vector.extf {kh[4 * g + kq]} : vector<8xf16> to {V8}")
            for h in range(8):
                pr, d = E.v("pr"), E.v("d")
                E(f"{pr} = vector.mulf %gs_q{h}, {kf} : {V8}")
                E(f"{d} = vector.reduce<addf> {pr}, %gs_zf : {V8}, f32")
                vals.append(d)
        sraw.append(_gs_bfly(E, vals, f"b{g}"))
    if NS > 1:   # the two dim slices exchange half-dot partials; both add slice 0's first (identical scores)
        E(f"%gs_exv = buffer.view %gs_lds[%gs_exo] : buffer -> view<8x{NG}x32xf32>")
        for g in range(NG):
            E(f"view.store {sraw[g]}, %gs_exv[%gs_wave, {E.ci(g)}, %gs_lane] : f32, view<8x{NG}x32xf32>")
        E(BAR)
        E(f"%gs_pw0v = index.mul %gs_kg, {E.ci(NS)} : index")
        E("%gs_pw0 = index.assume %gs_pw0v [range(%gs_pw0v, 0, 7)] : index")
        E(f"%gs_pw1v = index.add %gs_pw0, {E.ci(1)} : index")
        E("%gs_pw1 = index.assume %gs_pw1v [range(%gs_pw1v, 0, 7)] : index")
        full = []
        for g in range(NG):
            a_, b_, f = E.v("sa"), E.v("sb"), E.v("sfull")
            E(f"{a_} = view.load %gs_exv[%gs_pw0, {E.ci(g)}, %gs_lane] : view<8x{NG}x32xf32> -> f32")
            E(f"{b_} = view.load %gs_exv[%gs_pw1, {E.ci(g)}, %gs_lane] : view<8x{NG}x32xf32> -> f32")
            E(f"{f} = scalar.addf {a_}, {b_} : f32")
            full.append(f)
        sraw = full
    # masks (lane's key), online softmax per head (reductions over the 4 lanes of a head: xor 1, xor 2)
    s, oks = [], []
    for g in range(NG):
        kl0, kl, ok, sm = E.v("klb"), E.v("kl"), E.v("ok"), E.v("s")
        E(f"{kl0} = index.add %gs_base, %gs_kq : index")
        E(f"{kl} = index.add {kl0}, {E.ci(4 * g)} : index")
        E(f"{ok} = index.cmp ult, {kl}, %gs_hi : index")
        E(f"{sm} = scf.select {ok}, {sraw[g]}, %gs_nbig : f32")
        s.append(sm)
        oks.append(ok)
    mx = s[0]
    for g in range(1, NG):
        o = E.v("mx")
        E(f"{o} = scalar.maxnumf {mx}, {s[g]} : f32")
        mx = o
    mx = _gs_xor(E, mx, 1, "maxnumf", "mx1")
    mx = _gs_xor(E, mx, 2, "maxnumf", "mx2")
    E(f"%gs_mn = scalar.maxnumf %gs_mr, {mx} : f32")
    E("%gs_msh = scalar.subf %gs_mr, %gs_mn : f32")
    E("%gs_al = scalar.expf<afn> %gs_msh : f32")
    ps = []
    for g in range(NG):
        dd, pe, pp = E.v("dd"), E.v("pe"), E.v("p")
        E(f"{dd} = scalar.subf {s[g]}, %gs_mn : f32")
        E(f"{pe} = scalar.expf<afn> {dd} : f32")
        E(f"{pp} = scf.select {oks[g]}, {pe}, %gs_zf : f32")
        ps.append(pp)
    sm = ps[0]
    for g in range(1, NG):
        o = E.v("ps")
        E(f"{o} = scalar.addf {sm}, {ps[g]} : f32")
        sm = o
    sm = _gs_xor(E, sm, 1, "addf", "ps1")
    sm = _gs_xor(E, sm, 2, "addf", "ps2")
    E("%gs_lsc = scalar.mulf %gs_lr, %gs_al : f32")
    E(f"%gs_ln = scalar.addf %gs_lsc, {sm} : f32")
    # p of every (key, head) and alpha of every head to all lanes through this wave's LDS rows
    for g in range(NG):
        E(f"view.store {ps[g]}, %gs_pv[%gs_wave, {E.ci(g)}, %gs_hk] : f32, view<{W}x{NG + 1}x32xf32>")
    E(f"view.store %gs_al, %gs_pv[%gs_wave, {E.ci(NG)}, %gs_hk] : f32, view<{W}x{NG + 1}x32xf32>")
    E(BAR)
    cur = []
    for h in range(8):
        av4, ah, av, ac = E.v(f"alq{h}_"), E.v(f"al{h}_"), E.v(f"alv{h}_"), E.v(f"acs{h}_")
        E(f"{av4} = vector.load %gs_pv[%gs_wave, {E.ci(NG)}, {E.ci(4 * h)}] : view<{W}x{NG + 1}x32xf32> -> {V4}")
        E(f"{ah} = vector.extract {av4}[0] : {V4} -> f32")
        E(f"{av} = vector.splat {ah} : {V8}")
        E(f"{ac} = vector.mulf {accs[h]}, {av} : {V8}")
        cur.append(ac)
    pq = {}
    for g in range(NG):
        for h in range(8):
            pq[g, h] = E.v(f"pq{g}{h}_")
            E(f"{pq[g, h]} = vector.load %gs_pv[%gs_wave, {E.ci(g)}, {E.ci(4 * h)}] : view<{W}x{NG + 1}x32xf32> -> {V4}")
    for kk in range(KPW):
        vf = E.v(f"vf{kk}_")
        E(f"{vf} = vector.extf {vh[kk]} : vector<8xf16> to {V8}")
        for h in range(8):
            pk, pv, na = E.v("pk"), E.v("pv"), E.v(f"ac{h}_")
            E(f"{pk} = vector.extract {pq[kk // 4, h]}[{kk % 4}] : {V4} -> f32")
            E(f"{pv} = vector.splat {pk} : {V8}")
            E(f"{na} = vector.fmaf {pv}, {vf}, {cur[h]} : {V8}")
            cur[h] = na
    E(BAR)   # the LDS rows are rewritten by the next chunk / read by nobody after the last
    E(f"scf.yield %gs_mn, %gs_ln, {', '.join(cur)} : {rt}")
    E.close()
    if KG == 1:   # one wave per workgroup: the wave's state is the split partial
        E(f"%gs_pav = buffer.view %part_acc[%gs_zero] : buffer -> view<[%gs_tokens]x8x64x{NS * 32}x8xf32>")
        for h in range(8):
            E(f"vector.store %gs_af{h}, %gs_pav[%gs_token, {E.ci(h)}, %gs_split, %gs_sl, {E.ci(0)}] : {V8}, view<[%gs_tokens]x8x64x{NS * 32}x8xf32>")
        E.open("scf.if %gs_kq0 {")
        E("%gs_pmv = buffer.view %part_ml[%gs_zero] : buffer -> view<[%gs_tokens]x8x64x2xf32>")
        E("view.store %gs_mf, %gs_pmv[%gs_token, %gs_hd, %gs_split, 0] : f32, view<[%gs_tokens]x8x64x2xf32>")
        E("view.store %gs_lf, %gs_pmv[%gs_token, %gs_hd, %gs_split, 1] : f32, view<[%gs_tokens]x8x64x2xf32>")
        E.close()
        E.close()   # scf.if %gs_act
        return dict(p=W * (NG + 1) * 32 * 4)
    # merge across the key groups of the slice: common max, scale, then an add tree in LDS
    E("%gs_mv = buffer.view %gs_lds[%gs_mo] : buffer -> view<8x8xf32>")
    E("%gs_lwv = buffer.view %gs_lds[%gs_lwo] : buffer -> view<8x8xf32>")
    E.open("scf.if %gs_kq0 {")
    E("view.store %gs_mf, %gs_mv[%gs_wave, %gs_hd] : f32, view<8x8xf32>")
    E("view.store %gs_lf, %gs_lwv[%gs_wave, %gs_hd] : f32, view<8x8xf32>")
    E.close()
    E(BAR)
    mrows = []
    for k in range(KG):
        w, wb, x, y = E.v(f"wv{k}_"), E.v(f"wb{k}_"), E.v(f"mrow{k}_"), E.v(f"lrow{k}_")
        E(f"{w} = index.madd {E.ci(k)}, {E.ci(NS)}, %gs_hf : index")
        E(f"{wb} = index.assume {w} [range({w}, 0, 7)] : index")
        E(f"{x} = vector.load %gs_mv[{wb}, {E.ci(0)}] : view<8x8xf32> -> {V8}")
        mrows.append(x)
    E(f"%gs_mown = vector.load %gs_mv[%gs_wave, {E.ci(0)}] : view<8x8xf32> -> {V8}")
    E(f"%gs_lown = vector.load %gs_lwv[%gs_wave, {E.ci(0)}] : view<8x8xf32> -> {V8}")
    acc, lw = [], []
    for h in range(8):
        M = None
        for k in range(KG):
            x = E.v(f"mg{h}_{k}_")
            E(f"{x} = vector.extract {mrows[k]}[{h}] : {V8} -> f32")
            if M is None:
                M = x
            else:
                o = E.v(f"M{h}_")
                E(f"{o} = scalar.maxnumf {M}, {x} : f32")
                M = o
        E(f"%gs_M{h} = scalar.addf {M}, %gs_zf : f32")
        E(f"%gs_mo{h} = vector.extract %gs_mown[{h}] : {V8} -> f32")
        E(f"%gs_lo{h}x = vector.extract %gs_lown[{h}] : {V8} -> f32")
        E(f"%gs_wd{h} = scalar.subf %gs_mo{h}, %gs_M{h} : f32")
        E(f"%gs_ws{h} = scalar.expf<afn> %gs_wd{h} : f32")
        E(f"%gs_wsv{h} = vector.splat %gs_ws{h} : {V8}")
        E(f"%gs_t0a{h} = vector.mulf %gs_af{h}, %gs_wsv{h} : {V8}")
        E(f"%gs_t0l{h} = scalar.mulf %gs_lo{h}x, %gs_ws{h} : f32")
        acc.append(f"%gs_t0a{h}")
        lw.append(f"%gs_t0l{h}")
    E(f"%gs_av = buffer.view %gs_lds[%gs_ao] : buffer -> view<{SLOTS}x8x32x8xf32>")
    E(f"%gs_lv = buffer.view %gs_lds[%gs_lo2] : buffer -> view<{SLOTS}x8xf32>")
    E(f"%gs_lane0 = index.cmp eq, %gs_lane, {E.ci(0)} : index")
    r = KG // 2
    rnd = 0
    while r >= 1:
        rnd += 1
        E(f"%gs_wr{rnd}a = index.cmp uge, %gs_kg, {E.ci(r)} : index")
        E(f"%gs_wr{rnd}b = index.cmp ult, %gs_kg, {E.ci(2 * r)} : index")
        E(f"%gs_wr{rnd} = scalar.andi %gs_wr{rnd}a, %gs_wr{rnd}b : i1")
        E.open(f"scf.if %gs_wr{rnd} {{")
        E(f"%gs_ws{rnd}k = index.sub %gs_kg, {E.ci(r)} : index")
        E(f"%gs_ws{rnd}v = index.madd %gs_ws{rnd}k, {E.ci(NS)}, %gs_hf : index")
        E(f"%gs_ws{rnd}s = index.assume %gs_ws{rnd}v [range(%gs_ws{rnd}v, 0, {SLOTS - 1})] : index")
        for h in range(8):
            E(f"vector.store {acc[h]}, %gs_av[%gs_ws{rnd}s, {E.ci(h)}, %gs_lane, {E.ci(0)}] : {V8}, view<{SLOTS}x8x32x8xf32>")
        E.open("scf.if %gs_lane0 {")
        for h in range(8):
            E(f"view.store {lw[h]}, %gs_lv[%gs_ws{rnd}s, {E.ci(h)}] : f32, view<{SLOTS}x8xf32>")
        E.close()
        E.close()
        E(BAR)
        E(f"%gs_rd{rnd} = index.cmp ult, %gs_kg, {E.ci(r)} : index")
        rts = ", ".join([V8] * 8 + ["f32"] * 8)
        nacc = [f"%gs_r{rnd}a{h}" for h in range(8)]
        nlw = [f"%gs_r{rnd}l{h}" for h in range(8)]
        E.open(f"{', '.join(nacc + nlw)} = scf.if %gs_rd{rnd} -> ({rts}) {{")
        E(f"%gs_rs{rnd}v = index.madd %gs_kg, {E.ci(NS)}, %gs_hf : index")
        E(f"%gs_rs{rnd}s = index.assume %gs_rs{rnd}v [range(%gs_rs{rnd}v, 0, {SLOTS - 1})] : index")
        E(f"%gs_rl{rnd} = vector.load %gs_lv[%gs_rs{rnd}s, {E.ci(0)}] : view<{SLOTS}x8xf32> -> {V8}")
        ya, yl = [], []
        for h in range(8):
            oa, sa, ol, sl = E.v("oa"), E.v("sa"), E.v("ol"), E.v("sl")
            E(f"{oa} = vector.load %gs_av[%gs_rs{rnd}s, {E.ci(h)}, %gs_lane, {E.ci(0)}] : view<{SLOTS}x8x32x8xf32> -> {V8}")
            E(f"{sa} = vector.addf {acc[h]}, {oa} : {V8}")
            E(f"{ol} = vector.extract %gs_rl{rnd}[{h}] : {V8} -> f32")
            E(f"{sl} = scalar.addf {lw[h]}, {ol} : f32")
            ya.append(sa)
            yl.append(sl)
        E(f"scf.yield {', '.join(ya + yl)} : {rts}")
        E.close("} else {")
        E.depth += 1
        E(f"scf.yield {', '.join(acc + lw)} : {rts}")
        E.close()
        acc, lw = nacc, nlw
        r //= 2
        if r >= 1:
            E(BAR)
    # key group 0 of each slice writes the split partial (the previous layout: dims 8*(32*hf + lane) .. +7)
    E(f"%gs_kg0 = index.cmp eq, %gs_kg, {E.ci(0)} : index")
    E.open("scf.if %gs_kg0 {")
    E(f"%gs_pav = buffer.view %part_acc[%gs_zero] : buffer -> view<[%gs_tokens]x8x64x{NS * 32}x8xf32>")
    for h in range(8):
        E(f"vector.store {acc[h]}, %gs_pav[%gs_token, {E.ci(h)}, %gs_split, %gs_sl, {E.ci(0)}] : {V8}, view<[%gs_tokens]x8x64x{NS * 32}x8xf32>")
    E(f"%gs_hf0 = index.cmp eq, %gs_hf, {E.ci(0)} : index")
    E("%gs_mlw = scalar.andi %gs_hf0, %gs_lane0 : i1")
    E.open("scf.if %gs_mlw {")
    E("%gs_pmv = buffer.view %part_ml[%gs_zero] : buffer -> view<[%gs_tokens]x8x64x2xf32>")
    for h in range(8):
        E(f"view.store %gs_M{h}, %gs_pmv[%gs_token, {E.ci(h)}, %gs_split, 0] : f32, view<[%gs_tokens]x8x64x2xf32>")
        E(f"view.store {lw[h]}, %gs_pmv[%gs_token, {E.ci(h)}, %gs_split, 1] : f32, view<[%gs_tokens]x8x64x2xf32>")
    E.close()
    E.close()
    E.close()   # scf.if %gs_act
    return dict(ex=8 * NG * 32 * 4 if NS > 1 else 0, p=8 * (NG + 1) * 32 * 4, m=8 * 8 * 4, lw=8 * 8 * 4,
                l=SLOTS * 8 * 4, a=SLOTS * 8 * 32 * 8 * 4)


def _gs_fused_tail(E, p):
    """GD_SHORT_FUSE (d256): the last split workgroup of a live token to arrive combines the token's partials into out
    (the combine kernel's arithmetic, in its order); dead tokens get zeros from their split-0 workgroup."""
    V8 = "vector<8xf32>"
    E(f"%gs_seff0 = func.call @{p['cnt']}(%gs_visb) : (index) -> (index)")
    E("%gs_spok = index.cmp ult, %gs_split, %gs_seff0 : index")
    E("%gs_arr = scalar.andi %gs_live, %gs_spok : i1")
    E("%gs_head = index.assume %gs_wave [range(%gs_wave, 0, 7)] : index")
    E("%gs_ov = buffer.view %out[%gs_zero] : buffer -> view<[%gs_tokens]x8x32x8xf32>")
    E(f"%gs_lead0 = index.cmp eq, %gs_wave, {E.ci(0)} : index")
    E(f"%gs_lead1 = index.cmp eq, %gs_lane, {E.ci(0)} : index")
    E("%gs_lead = scalar.andi %gs_lead0, %gs_lead1 : i1")
    E("%gs_ctrv = buffer.view %ctr[%gs_zero] : buffer -> view<[%gs_tokens]xi32>")
    E("%gs_flv = buffer.view %gs_lds[%gs_fo] : buffer -> view<4xi32>")
    E.open("scf.if %gs_arr {")
    E("buffer.fence scope(device) ordering(release)")
    E("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    E.open("scf.if %gs_lead {")
    E("%gs_one = scalar.constant 1 : i32")
    E("%gs_old = view.atomic.rmw<addi> %gs_one, %gs_ctrv[%gs_token] {ordering = acq_rel, scope = device} : i32, view<[%gs_tokens]xi32> -> i32")
    E("%gs_new = scalar.addi %gs_old, %gs_one : i32")
    E("%gs_se32 = index.cast %gs_seff0 : index to i32")
    E("%gs_islast = scalar.cmpi eq, %gs_new, %gs_se32 : i32")
    E("%gs_flag = scf.select %gs_islast, %gs_one, %gs_c0i : i32")
    E("view.store %gs_flag, %gs_flv[0] : i32, view<4xi32>")
    E.close()
    E("kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    E("%gs_fl = view.load %gs_flv[0] : view<4xi32> -> i32")
    E("%gs_last_wg = scalar.cmpi ne, %gs_fl, %gs_c0i : i32")
    E.open("scf.if %gs_last_wg {")
    E("buffer.fence scope(device) ordering(acquire)")
    E("%gs_cml = buffer.view %part_ml[%gs_zero] : buffer -> view<[%gs_tokens]x8x64x2xf32>")
    E("%gs_cacc = buffer.view %part_acc[%gs_zero] : buffer -> view<[%gs_tokens]x8x64x32x8xf32>")
    E(f"%gs_cmx = scf.for %gs_s = [{E.ci(0)} to %gs_seff0 step {E.ci(1)}](%gs_x = %gs_nbig : f32) -> (f32) {{")
    E("  %gs_bs = index.assume %gs_s [range(%gs_s, 0, 63)] : index")
    E("  %gs_ms = view.load %gs_cml[%gs_token, %gs_head, %gs_bs, 0] : view<[%gs_tokens]x8x64x2xf32> -> f32")
    E("  %gs_nx = scalar.maxnumf %gs_x, %gs_ms : f32")
    E("  scf.yield %gs_nx : f32")
    E("}")
    E(f"%gs_cden, %gs_ctot = scf.for %gs_s2 = [{E.ci(0)} to %gs_seff0 step {E.ci(1)}](%gs_d = %gs_zf : f32, %gs_ca = %gs_zv4 : {V8}) -> (f32, {V8}) {{")
    E("  %gs_bs2 = index.assume %gs_s2 [range(%gs_s2, 0, 63)] : index")
    E("  %gs_ms2 = view.load %gs_cml[%gs_token, %gs_head, %gs_bs2, 0] : view<[%gs_tokens]x8x64x2xf32> -> f32")
    E("  %gs_ls2 = view.load %gs_cml[%gs_token, %gs_head, %gs_bs2, 1] : view<[%gs_tokens]x8x64x2xf32> -> f32")
    E("  %gs_sh2 = scalar.subf %gs_ms2, %gs_cmx : f32")
    E("  %gs_w2 = scalar.expf<afn> %gs_sh2 : f32")
    E("  %gs_wl2 = scalar.mulf %gs_w2, %gs_ls2 : f32")
    E("  %gs_dn2 = scalar.addf %gs_d, %gs_wl2 : f32")
    E(f"  %gs_pt2 = vector.load %gs_cacc[%gs_token, %gs_head, %gs_bs2, %gs_lane, {E.ci(0)}] : view<[%gs_tokens]x8x64x32x8xf32> -> {V8}")
    E(f"  %gs_wv2 = vector.splat %gs_w2 : {V8}")
    E(f"  %gs_an2 = vector.fmaf %gs_wv2, %gs_pt2, %gs_ca : {V8}")
    E(f"  scf.yield %gs_dn2, %gs_an2 : f32, {V8}")
    E("}")
    E("%gs_one_f = scalar.constant 1.0 : f32")
    E("%gs_inv = scalar.divf %gs_one_f, %gs_cden : f32")
    E(f"%gs_invv = vector.splat %gs_inv : {V8}")
    E(f"%gs_att = vector.mulf %gs_ctot, %gs_invv : {V8}")
    E(f"%gs_res = vector.addf %gs_att, %gs_zv4 : {V8}")
    E(f"vector.store %gs_res, %gs_ov[%gs_token, %gs_head, %gs_lane, {E.ci(0)}] : {V8}, view<[%gs_tokens]x8x32x8xf32>")
    E.open("scf.if %gs_lead {")
    E("view.store %gs_c0i, %gs_ctrv[%gs_token] : i32, view<[%gs_tokens]xi32>")
    E.close()
    E.close()
    E.close()
    E("%gs_dead = scalar.xori %gs_live, %gs_true : i1")
    E(f"%gs_sp0 = index.cmp eq, %gs_split, {E.ci(0)} : index")
    E("%gs_zo = scalar.andi %gs_dead, %gs_sp0 : i1")
    E.open("scf.if %gs_zo {")
    E(f"vector.store %gs_zv4, %gs_ov[%gs_token, %gs_head, %gs_lane, {E.ci(0)}] : {V8}, view<[%gs_tokens]x8x32x8xf32>")
    E.close()


def _gs_kernel(orig, text, cmax, fused=False, name=None, s2=False):
    """orig split kernel -> the same kernel with the GD_SHORT path in front (or, fused, the d256 fused kernel; or, s2,
    GD_SHORT2's one-wave 8-key split kernel: every live token, no previous body)."""
    p = _gs_parse(orig, text)
    W = 1 if s2 else 8
    D = p["D"]
    i = orig.index("} launch(")
    j = orig.index(") {\n", i)
    cfg_part = orig[:i] + "} launch("
    launch_args = orig[i + len("} launch("):j]
    rest = orig[j + 4:]
    assert rest.endswith("  kernel.return\n}\n") and rest.count("kernel.return") == 1
    body = rest[:-len("  kernel.return\n}\n")]
    assumes = {}
    for nm in ("tokens", "layer", "context", "pool"):
        m = re.search(rf"  %{nm} = index\.assume %{nm}_arg (\[[^\]]*\]) : index\n", body)
        assumes[nm] = m.group(1)
    E = _GsEmit()
    pro = _GsEmit()
    if fused:
        assert D == 256
        launch_args = launch_args.replace("%part_ml: buffer", "%part_ml: buffer, %out: buffer, %ctr: buffer", 1)
    for nm in ("tokens", "layer", "context", "pool"):
        pro(f"%gs_{nm} = index.assume %{nm}_arg {assumes[nm].replace(f'%{nm}_arg', f'%{nm}_arg')} : index")
    pro("%gs_token_id = kernel.workgroup.id<x> : index")
    pro("%gs_token = index.assume %gs_token_id [lt(%gs_token_id, %gs_tokens)] : index")
    pro("%gs_split_id = kernel.workgroup.id<z> : index")
    pro("%gs_split = index.assume %gs_split_id [range(%gs_split_id, 0, 63)] : index")
    pro("%gs_wave_id = kernel.subgroup.id : index")
    pro(f"%gs_wave = index.assume %gs_wave_id [range(%gs_wave_id, 0, {W - 1})] : index")
    pro("%gs_lane_id = kernel.subgroup.lane.id : index")
    pro("%gs_lane = index.assume %gs_lane_id [range(%gs_lane_id, 0, 31)] : index")
    pro("%gs_zero = index.constant 0 : offset")
    pro("%gs_c0i = scalar.constant 0 : i32")
    pro("%gs_zf = scalar.constant 0.0 : f32")
    pro("%gs_nbig = scalar.constant -3.0e38 : f32")
    pro("%gs_true = scalar.constant true : i1")
    pro("%gs_false = scalar.constant false : i1")
    pro("%gs_zv4 = vector.splat %gs_zf : vector<8xf32>")
    pro(f"%gs_cmax = index.constant {cmax} : index")
    # lane bits for the butterflies
    for m in (16, 8, 4, 2, 1):
        pro(f"%gs_aq{m} = index.div %gs_lane, %gs_i{m} : index")
        pro(f"%gs_ar{m} = index.rem %gs_aq{m}, %gs_i2 : index")
        pro(f"%gs_ab{m} = index.cmp ne, %gs_ar{m}, %gs_i0 : index")
    for m in (16, 8, 4, 2, 1):
        pro.ci(m)
    pro.ci(2)
    pro.ci(0)
    pro.ci(1)
    pro.cl(32)
    # token info and the visible key count (only for live tokens: dead tokens carry garbage positions)
    pro("%gs_info_view = buffer.view %info[%gs_zero] : buffer -> view<[%gs_tokens]x4xi32>")
    pro("%gs_row32 = view.load %gs_info_view[%gs_token, 0] : view<[%gs_tokens]x4xi32> -> i32")
    pro("%gs_pos32 = view.load %gs_info_view[%gs_token, 1] : view<[%gs_tokens]x4xi32> -> i32")
    pro("%gs_live32 = view.load %gs_info_view[%gs_token, 2] : view<[%gs_tokens]x4xi32> -> i32")
    pro("%gs_live = scalar.cmpi ne, %gs_live32, %gs_c0i : i32")
    pro.open("%gs_short, %gs_vis, %gs_wlow = scf.if %gs_live -> (i1, index, index) {")
    pro("%gs_pb = scalar.assume %gs_pos32 [range(%gs_pos32, 0, 262143)] : i32")
    pro("%gs_pos = index.cast %gs_pb : i32 to index")
    pro(f"%gs_window = index.constant {p['window']} : index")
    pro(f"%gs_wless = index.constant {p['wless']} : index")
    pro("%gs_issl = scalar.cmpi ne, %sliding, %gs_c0i : i32")
    pro("%gs_far = index.cmp uge, %gs_pos, %gs_window : index")
    pro("%gs_usew = scalar.andi %gs_issl, %gs_far : i1")
    pro("%gs_wst = index.sub %gs_pos, %gs_wless : index")
    pro("%gs_wl = scf.select %gs_usew, %gs_wst, %gs_i0 : index")
    pro("%gs_end = index.add %gs_pos, %gs_i1 : index")
    pro("%gs_visv = index.sub %gs_end, %gs_wl : index")
    pro("%gs_sm = index.cmp ule, %gs_visv, %gs_cmax : index")
    pro("scf.yield %gs_sm, %gs_visv, %gs_wl : i1, index, index")
    pro.close("} else {")
    pro.depth += 1
    pro("scf.yield %gs_false, %gs_i1, %gs_i0 : i1, index, index")
    pro.close()
    pro("%gs_visb = index.assume %gs_vis [range(%gs_vis, 1, 262144)] : index")
    pro("%gs_wlowb = index.assume %gs_wlow [range(%gs_wlow, 0, 262143)] : index")
    E.depth = 2
    lds = _gs_short_split(E, p, W=1, KPW=8, cnt="gs2_split_count") if s2 else _gs_short_split(E, p)
    offs, o = {}, 0
    for nm in ("ex", "p", "m", "lw", "l", "a", "f"):
        offs[nm] = o
        o = (o + lds.get(nm, 16) + 15) // 16 * 16
    pro(f"%gs_ldsb = index.constant {o} : offset")
    pro("%gs_lds = buffer.alloca<workgroup> align(16) %gs_ldsb : buffer")
    for nm, key in (("exo", "ex"), ("po", "p"), ("mo", "m"), ("lwo", "lw"), ("lo2", "l"), ("ao", "a"), ("fo", "f")):
        pro(f"%gs_{nm} = index.constant {offs[key]} : offset")
    T = _GsEmit()
    T.ci_set, T.cl_set = E.ci_set, E.cl_set
    if fused:
        _gs_fused_tail(T, p)
    consts = sorted(E.ci_set | pro.ci_set | T.ci_set)
    lconsts = sorted(E.cl_set | pro.cl_set | T.cl_set)
    cdecl = [f"  %gs_i{v} = index.constant {v} : index" for v in consts] + [f"  %gs_l{v} = scalar.constant {v} : i32" for v in lconsts]
    orig_body = "".join("  " + ln + "\n" if ln.strip() else "\n" for ln in body.split("\n")[:-1])
    nm = name or re.search(r'export\("(\w+)"\)', orig).group(1)
    cfg_part = cfg_part.replace(re.search(r'export\("(\w+)"\) @\w+\(', cfg_part).group(0), f'export("{nm}") @{nm}(', 1)
    if s2:
        assert "%clanes = index.constant 256 : index" in cfg_part
        cfg_part = cfg_part.replace("%clanes = index.constant 256 : index", "%clanes = index.constant 32 : index", 1)
        return ("// GD_SHORT2 (e2b_opt.py): one wave per split of <= 8 keys (sliding layers: <= 64 splits), no in-workgroup merge.\n"
                + cfg_part + launch_args + ") {\n" + "\n".join(cdecl) + "\n" + "\n".join(pro.lines) + "\n"
                + "  scf.if %gs_short {\n" + "\n".join(E.lines) + "\n  }\n  kernel.return\n}\n")
    out = (f"// GD_SHORT (e2b_opt.py): tokens with visible <= {cmax} take the key-split path, others the previous body.\n"
           + cfg_part + launch_args + ") {\n" + "\n".join(cdecl) + "\n" + "\n".join(pro.lines) + "\n"
           + "  scf.if %gs_short {\n" + "\n".join(E.lines) + "\n  } else {\n" + orig_body + "  }\n"
           + ("\n".join(T.lines) + "\n" if fused else "") + "  kernel.return\n}\n")
    return out


GS_CTR_ZERO = """// GD_SHORT_FUSE: zero the per-token arrival counters (once per command, before the first fused attention).
kernel.def export("gd_ctr_zero") @gd_ctr_zero(%tokens: index) {
  %c1 = index.constant 1 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %tp = index.add %tokens, %c63 : index
  %wgs = index.div %tp, %c64 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c64, %c1, %c1) : index
} launch(%tokens_arg: index, %ctr: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %zero = index.constant 0 : offset
  %c64 = index.constant 64 : index
  %z = scalar.constant 0 : i32
  %wg = kernel.workgroup.id<x> : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 63)] : index
  %i = index.madd %wg, %c64, %lane : index
  %ok = index.cmp ult, %i, %tokens : index
  scf.if %ok {
    %ib = index.assume %i [lt(%i, %tokens)] : index
    %cv = buffer.view %ctr[%zero] : buffer -> view<[%tokens]xi32>
    view.store %z, %cv[%ib] : i32, view<[%tokens]xi32>
  }
  kernel.return
}
"""


GS2_FUNCS = """func.def inline @gs2_split_count(%visible: index) -> (index) {
  %c1 = index.constant 1 : index
  %c7 = index.constant 7 : index
  %c8 = index.constant 8 : index
  %cmax = index.constant 64 : index
  %padded = index.add %visible, %c7 : index
  %target = index.div %padded, %c8 : index
  %capped = index.min %target, %cmax : index
  %count_value = index.max %capped, %c1 : index
  %count = index.assume %count_value [range(%count_value, 1, 64)] : index
  func.return %count : index
}

"""


def _gs2_combine(comb):
    """GD_SHORT2's combine: workgroup (token, head) of 8 waves; all partial loads issued at once (no serial split loop):
    lane j reads m/l of splits j and j + 32 (max and denominator by subgroup reductions), wave w sums the acc of splits
    w, w + 8, ..., w + 56, the 8 wave sums are added in wave order through LDS."""
    i = comb.index("} launch(")
    j = comb.index(") {\n", i)
    sig = comb[i + len("} launch("):j]
    assert sig == "%tokens_arg: index, %sliding: i32, %info: buffer, %part_acc: buffer, %part_ml: buffer, %gate: buffer, %out: buffer", sig
    win = int(re.search(r"%window = index\.constant (\d+) : index", comb).group(1))
    wl = int(re.search(r"%window_less = index\.constant (\d+) : index", comb).group(1))
    L = [f"""// GD_SHORT2 combine of gd256s2_attention_split's <= 64 partials (8-key splits).
kernel.def export("gd256s2_attention_combine") @gd256s2_attention_combine(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cqh = index.constant 8 : index
  kernel.launch.config workgroups(%tokens, %cqh, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch({sig}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %head_id = kernel.workgroup.id<y> : index
  %head = index.assume %head_id [range(%head_id, 0, 7)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1i = index.constant 1 : index
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %zero8 = vector.splat %zero_f : vector<8xf32>
  %lds_b = index.constant 8192 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_b : buffer
  %lv = buffer.view %lds[%zero] : buffer -> view<8x32x8xf32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x8x32x8xf32>
  %w0 = index.cmp eq, %wave, %c0 : index
  scf.if %live {{
    %position32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
    %position_bound = scalar.assume %position32 [range(%position32, 0, 262143)] : i32
    %position = index.cast %position_bound : i32 to index
    %window = index.constant {win} : index
    %window_less = index.constant {wl} : index
    %is_sliding = scalar.cmpi ne, %sliding, %c0_i32 : i32
    %far = index.cmp uge, %position, %window : index
    %use_window = scalar.andi %is_sliding, %far : i1
    %window_start = index.sub %position, %window_less : index
    %window_low = scf.select %use_window, %window_start, %c0 : index
    %end = index.add %position, %c1i : index
    %visible_value = index.sub %end, %window_low : index
    %visible = index.assume %visible_value [range(%visible_value, 1, 262144)] : index
    %s_eff = func.call @gs2_split_count(%visible) : (index) -> (index)
    %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x8x64x2xf32>
    %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x8x64x32x8xf32>"""]
    for k in range(2):
        L.append(f"""    %s{k}_c = index.constant {32 * k} : index
    %s{k}_r = index.add %lane, %s{k}_c : index
    %s{k}_ok = index.cmp ult, %s{k}_r, %s_eff : index
    %s{k}_s = scf.select %s{k}_ok, %s{k}_r, %c0 : index
    %s{k} = index.assume %s{k}_s [range(%s{k}_s, 0, 63)] : index
    %m{k}_r = view.load %ml_view[%token, %head, %s{k}, 0] : view<[%tokens]x8x64x2xf32> -> f32
    %l{k} = view.load %ml_view[%token, %head, %s{k}, 1] : view<[%tokens]x8x64x2xf32> -> f32
    %m{k} = scf.select %s{k}_ok, %m{k}_r, %neg_big : f32""")
    for i in range(8):
        L.append(f"""    %a{i}_c = index.constant {8 * i} : index
    %a{i}_r = index.add %wave, %a{i}_c : index
    %a{i}_ok = index.cmp ult, %a{i}_r, %s_eff : index
    %a{i}_s = scf.select %a{i}_ok, %a{i}_r, %c0 : index
    %a{i} = index.assume %a{i}_s [range(%a{i}_s, 0, 63)] : index
    %am{i}_r = view.load %ml_view[%token, %head, %a{i}, 0] : view<[%tokens]x8x64x2xf32> -> f32
    %av{i} = vector.load %acc_view[%token, %head, %a{i}, %lane, %c0] : view<[%tokens]x8x64x32x8xf32> -> vector<8xf32>""")
    L.append("""    %mx01 = scalar.maxnumf %m0, %m1 : f32
    %maximum = kernel.subgroup.reduce<maxnumf> %mx01 : f32
    %d0 = scalar.subf %m0, %maximum : f32
    %e0 = scalar.expf<afn> %d0 : f32
    %w0s = scf.select %s0_ok, %e0, %zero_f : f32
    %d1 = scalar.subf %m1, %maximum : f32
    %e1 = scalar.expf<afn> %d1 : f32
    %w1s = scf.select %s1_ok, %e1, %zero_f : f32
    %wl0 = scalar.mulf %w0s, %l0 : f32
    %wl01 = scalar.fmaf %w1s, %l1, %wl0 : f32
    %den = kernel.subgroup.reduce<addf> %wl01 : f32""")
    prev = "%zero8"
    for i in range(8):
        L.append(f"""    %ad{i} = scalar.subf %am{i}_r, %maximum : f32
    %ae{i} = scalar.expf<afn> %ad{i} : f32
    %aw{i} = scf.select %a{i}_ok, %ae{i}, %zero_f : f32
    %awv{i} = vector.splat %aw{i} : vector<8xf32>
    %acc{i} = vector.fmaf %awv{i}, %av{i}, {prev} : vector<8xf32>""")
        prev = f"%acc{i}"
    L.append(f"""    vector.store {prev}, %lv[%wave, %lane, %c0] : vector<8xf32>, view<8x32x8xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.if %w0 {{""")
    prev = None
    for w in range(8):
        L.append(f"""      %wc{w} = index.constant {w} : index
      %ws{w} = vector.load %lv[%wc{w}, %lane, %c0] : view<8x32x8xf32> -> vector<8xf32>""")
        if prev is None:
            prev = f"%ws{w}"
        else:
            L.append(f"""      %wt{w} = vector.addf {prev}, %ws{w} : vector<8xf32>""")
            prev = f"%wt{w}"
    L.append(f"""      %one = scalar.constant 1.0 : f32
      %inv = scalar.divf %one, %den : f32
      %inv_v = vector.splat %inv : vector<8xf32>
      %res = vector.mulf {prev}, %inv_v : vector<8xf32>
      vector.store %res, %out_view[%token, %head, %lane, %c0] : vector<8xf32>, view<[%tokens]x8x32x8xf32>
    }}
  }} else {{
    scf.if %w0 {{
      vector.store %zero8, %out_view[%token, %head, %lane, %c0] : vector<8xf32>, view<[%tokens]x8x32x8xf32>
    }}
  }}
  kernel.return
}}
""")
    return "\n".join(L)


def gd_short2(text, cfg):
    """GD_SHORT2=1: the d256 sliding-layer split/combine launches (sliding argument a constant 1: visible <= window 512)
    use gd256s2_attention_split (grid tokens x 64 one-wave workgroups, 8 keys each: no in-workgroup merge, no barrier
    round, every K/V load in flight) and gd256s2_attention_combine (all partial loads at once)."""
    if not on("GD_SHORT2"):
        return text
    sp = _kernel_span(text, "gd256_attention_split")
    cp = _kernel_span(text, "gd256_attention_combine")
    if sp is None or cp is None:
        return text
    base = text[sp[0]:sp[1]]
    assert "%gs_" not in base, "gd_short2 runs before gd_short_split"
    assert _gs_parse(base, text)["window"] <= 512, "GD_SHORT2 needs a sliding window <= 512 (<= 64 splits of 8 keys)"
    k2 = _gs_kernel(base, text, 262144, name="gd256s2_attention_split", s2=True)
    c2 = _gs2_combine(text[cp[0]:cp[1]])
    pat = re.compile(r"(?m)^( *)kernel\.launch @gd256_attention_split\[(%\w+)\]\((%\w+), (%\w+), (%\w+), (.*)\n"
                     r"( *)kernel\.launch @gd256_attention_combine\[")
    n = [0]

    def rep(m):
        sl = m.group(5)
        if not re.search(r"(?m)^\s*" + re.escape(sl) + r" = scalar\.constant 1 : i32$", text):
            return m.group(0)
        n[0] += 1
        return (f"{m.group(1)}kernel.launch @gd256s2_attention_split[{m.group(2)}]({m.group(3)}, {m.group(4)}, {m.group(5)}, {m.group(6)}\n"
                f"{m.group(7)}kernel.launch @gd256s2_attention_combine[")
    text = pat.sub(rep, text)
    cp = _kernel_span(text, "gd256_attention_combine")
    text = text[:cp[1]] + "\n" + k2 + "\n" + c2 + text[cp[1]:]
    fa = text.index("func.def inline @gd256_split_count(")
    fb = text.index("\n}\n", fa) + 3
    text = text[:fb] + "\n" + GS2_FUNCS + text[fb:]
    print(f"e2b_opt gd_short2: {n[0]} sliding d256 launch pairs on gd256s2 split/combine")
    return text


def _kernel_span(text, name):
    a = text.find(f'kernel.def export("{name}")')
    if a < 0:
        return None
    b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
    return a, b


def gd_short_split(text, cfg):
    fuse = on("GD_SHORT_FUSE")
    if not on("GD_SHORT") and not fuse:
        return text
    lims = {256: int(os.environ.get("GD_SHORT_D256_MAX", "2048")), 512: int(os.environ.get("GD_SHORT_D512_MAX", "512"))}
    if not on("GD_SHORT"):
        lims = {256: 0, 512: 0}
    sp256 = _kernel_span(text, "gd256_attention_split")
    orig256 = text[sp256[0]:sp256[1]] if sp256 else None
    for D in (512, 256):
        name = f"gd{D}_attention_split"
        sp = _kernel_span(text, name)
        if sp is None or lims[D] <= 0:
            continue
        assert lims[D] <= 2048, "GD_SHORT_D*_MAX above 2048 would need more than 64 splits of <= 32 keys"
        new = _gs_kernel(text[sp[0]:sp[1]], text, lims[D])
        text = text[:sp[0]] + new + text[sp[1]:]
        print(f"e2b_opt gd_short_split: {name} short path for visible <= {lims[D]}")
    if fuse and orig256:
        assert 'vector.addf %attended, %zero4' in text[_kernel_span(text, "gd256_attention_combine")[0]:], "fused combine expects no gate"
        fk = _gs_kernel(orig256, text, lims[256], fused=True, name="gd256_attention_fused")
        pat = re.compile(r"(?m)^( *)kernel\.launch @gd256_attention_split\[(%\w+)\]\((%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+)\) : \[index\]\(index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer\)\n"
                         r" *kernel\.launch @gd256_attention_combine\[\2\]\(\3, \5, \9, \12, \13, (%\w+), (%\w+)\) : \[index\]\(index, i32, buffer, buffer, buffer, buffer, buffer\)\n")
        n = [0]

        def rep(m):
            n[0] += 1
            ind = m.group(1)
            args = ", ".join(m.group(i) for i in range(3, 14))
            return (f"{ind}kernel.launch @gd256_attention_fused[{m.group(2)}]({args}, {m.group(15)}, %gs_ctr) : [index](index, index, i32, index, index, "
                    "buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n")
        parts = re.split(r"(?m)^(?=command\.def )", text)
        for i in range(1, len(parts)):
            before = n[0]
            parts[i] = pat.sub(rep, parts[i])
            if n[0] > before:   # this command launches fused attention: its counters, zeroed at the start
                anchor = re.search(r"(?m)^  %info = buffer\.alloca<global> align\(256\) %info_size : buffer\n", parts[i])
                assert anchor, "GD_SHORT_FUSE: command without %info alloca"
                parts[i] = (parts[i][:anchor.end()] + "  %gs_ctr = buffer.alloca<global> align(256) %info_size : buffer\n"
                            "  kernel.launch @gd_ctr_zero[%t](%t, %gs_ctr) : [index](index, buffer)\n" + parts[i][anchor.end():])
        text = "".join(parts)
        sp = _kernel_span(text, "gd256_attention_combine")
        text = text[:sp[1]] + "\n" + fk + "\n" + GS_CTR_ZERO + text[sp[1]:]
        print(f"e2b_opt gd_short_split: fused d256 combine at {n[0]} launch sites")
    return text


# ======================================================================================================================
# 8. More split-K partials for the head_dim-512 decode attention (GD512_SMAX=N)
# ======================================================================================================================
_GD512_KERNELS = ("gd512_attention_split", "gd512_attention_combine")


def _smax():
    n = int(os.environ.get("GD512_SMAX") or 64)
    assert 1 <= n <= 1024, "GD512_SMAX: 1..1024"
    return n


def gd512_smax(text):
    """GD512_SMAX=N: gd512_split_count caps at N, the gd512 split / combine kernels (GD_SHORT's paths included) index
    partials with stride N, and the decode workspaces (llm programs' %pacc_dec/%pml_dec, the assistant's
    %pacc_bytes/%pml_bytes) hold N partials per head."""
    n = _smax()
    if n == 64 or 'export("gd512_attention_split")' not in text:
        return text
    fa = text.index("func.def inline @gd512_split_count(")
    fb = text.index("\n}\n", fa) + 3
    f = text[fa:fb]
    f2 = f.replace("%cmax = index.constant 64 : index", f"%cmax = index.constant {n} : index").replace(
        "[range(%count_value, 1, 64)]", f"[range(%count_value, 1, {n})]")
    assert f2.count(str(n)) >= 2 and f2 != f
    text = text[:fa] + f2 + text[fb:]
    for k in ("gd512_attention_split", "gd512_attention_combine"):
        a, b = _kernel_span(text, k)
        body = text[a:b]
        nb = body.replace("x8x64x", f"x8x{n}x").replace("%cS = index.constant 64 : index", f"%cS = index.constant {n} : index")
        nb = nb.replace("%cSc = index.constant 64 : index", f"%cSc = index.constant {n} : index")
        nb = re.sub(r"\[range\((%\w+), 0, 63\)\]", lambda m: f"[range({m.group(1)}, 0, {n - 1})]", nb)
        assert "x8x64x" not in nb and ", 0, 63)]" not in nb, k
        text = text[:a] + nb + text[b:]
    D, QH = 512, 8
    old_acc, old_ml = QH * 64 * D * 4, QH * 64 * 2 * 4
    reps = [(f"%pacc_dec = index.constant {old_acc} : offset", f"%pacc_dec = index.constant {QH * n * D * 4} : offset"),
            (f"%pml_dec = index.constant {old_ml} : offset", f"%pml_dec = index.constant {QH * n * 2 * 4} : offset"),
            (f"%pacc_bytes = index.constant {old_acc} : offset", f"%pacc_bytes = index.constant {QH * n * D * 4} : offset"),
            (f"%pml_bytes = index.constant {old_ml} : offset", f"%pml_bytes = index.constant {QH * n * 2 * 4} : offset")]
    counts = []
    for o, r in reps:
        counts.append(text.count(o))
        text = text.replace(o, r)
    assert counts[0] >= 1 and counts[0] == counts[1] and counts[2] == counts[3], counts
    print(f"e2b_opt gd512_smax: {n} split-K partials per head (workspaces: {counts[0]} decode + {counts[2]} assistant)")
    return text


# ======================================================================================================================
# 9. WMMA flash-decode split for the head_dim-512 global layers on gfx11 (GD512_WMMA=1)
# ======================================================================================================================
# gd512w: workgroup (token, query block qb, split) of 256 threads = 8 waves. A token's aligned group (the token and up to
# 3 next tokens of the same row at consecutive positions, never across a token index multiple of 4) is served by the
# group's first token; qb 0 takes its token slots 0-1, qb 1 slots 2-3 (16 MMA columns = 2 tokens x 8 heads); the other
# workgroups exit. Each token keeps its own 16-key (one KV page) aligned split plan (@gd512w_plan: nb blocks, bps blocks
# per split, cnt splits), so its m/l/acc partials are a function of its own position only. Per 16-key block: all 256
# threads stage K (row-major, 16-byte pieces rotated by key & 7) and V^T in 32 KiB of LDS from b128 global loads that
# were issued one block ahead (page index two blocks ahead); wave w owns dims 64w..64w+63: S^T partial on 4 WMMAs (Q^T
# rhs fragments kept in registers), the 8 partials summed in wave order through LDS (over the K tile), softmax per lane
# column, P^T from one xor-16 exchange, O^T[own dims] += V^T P^T on 4 WMMAs. A column whose token does not own the block
# keeps m/l/acc (alpha 1, select); the block holding a token's last key runs once per token slot with V^T zeroed past
# that token's position (a weight of exactly 0 does not hide a key's V in the WMMA sum, see gen_flash2s.py).
def _gd512w_funcs(smax, wfrom, bmin):
    return f"""func.def inline @gd512w_plan(%visible: index) -> (index, index, index) {{
  %c1 = index.constant 1 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %cbl = index.constant {bmin - 1} : index
  %cb = index.constant {bmin} : index
  %cmax = index.constant {smax} : index
  %vp = index.add %visible, %c15 : index
  %nb_v = index.div %vp, %c16 : index
  %nb = index.assume %nb_v [range(%nb_v, 1, 16384)] : index
  %t0 = index.add %nb, %cbl : index
  %t1 = index.div %t0, %cb : index
  %t2 = index.min %t1, %cmax : index
  %t3 = index.max %t2, %c1 : index
  %s0 = index.assume %t3 [range(%t3, 1, {smax})] : index
  %s0l = index.sub %s0, %c1 : index
  %bp = index.add %nb, %s0l : index
  %bps_v = index.div %bp, %s0 : index
  %bps = index.assume %bps_v [range(%bps_v, 1, 16384)] : index
  %bl = index.sub %bps, %c1 : index
  %cp = index.add %nb, %bl : index
  %cnt_v = index.div %cp, %bps : index
  %cnt = index.assume %cnt_v [range(%cnt_v, 1, {smax})] : index
  func.return %nb, %bps, %cnt : index, index, index
}}

func.def inline @gd512w_split_count(%visible: index, %is_sliding: i1) -> (index) {{
  %orig = func.call @gd512_split_count(%visible) : (index) -> (index)
  %nb, %bps, %cnt = func.call @gd512w_plan(%visible) : (index) -> (index, index, index)
  %cfrom = index.constant {wfrom} : index
  %far = index.cmp uge, %visible, %cfrom : index
  %t = scalar.constant true : i1
  %ns = scalar.xori %is_sliding, %t : i1
  %use = scalar.andi %far, %ns : i1
  %r = scf.select %use, %cnt, %orig : index
  %ra = index.assume %r [range(%r, 1, {smax})] : index
  func.return %ra : index
}}

"""


def _gd512w_region(smax, wfrom, kvfn, pb_v, scale):
    """The WMMA body (inside `scf.if %w_elig`) of a kernel whose prelude is gd512_attention_split's (token, split, wave,
    lane, info loads) and whose grid y is the query block (0: token slots 0-1, 1: slots 2-3 of the group)."""
    L = []
    A = L.append
    NF = 4   # 16-dim fragments per wave (64 dims)
    VT = ", ".join(["vector<8xf32>"] * NF)
    A("""  scf.if %w_elig {
    %wc3 = index.constant 3 : index
    %wc4 = index.constant 4 : index
    %wc8 = index.constant 8 : index
    %wc32 = index.constant 32 : index
    %wc64 = index.constant 64 : index
    %w_big = index.constant 262144 : index
    %w_one_i32 = scalar.constant 1 : i32
    %w_rb = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %w_row = index.cast %w_rb : i32 to index
    // group: aligned (token % 4 == 0) or not continuing the previous token -> this token leads
    %w_t4 = index.rem %token, %wc4 : index
    %w_al = index.cmp eq, %w_t4, %c0 : index
    %w_hp = index.cmp uge, %token, %c1 : index
    %w_ps = index.sub %token, %c1 : index
    %w_pc = scf.select %w_hp, %w_ps, %c0 : index
    %w_pi = index.assume %w_pc [lt(%w_pc, %tokens)] : index
    %w_prow = view.load %info_view[%w_pi, 0] : view<[%tokens]x4xi32> -> i32
    %w_ppos = view.load %info_view[%w_pi, 1] : view<[%tokens]x4xi32> -> i32
    %w_plv = view.load %info_view[%w_pi, 2] : view<[%tokens]x4xi32> -> i32
    %w_plvb = scalar.cmpi ne, %w_plv, %c0_i32 : i32
    %w_prq = scalar.cmpi eq, %w_prow, %row32 : i32
    %w_pnext = scalar.addi %w_ppos, %w_one_i32 : i32
    %w_ppq = scalar.cmpi eq, %w_pnext, %position32 : i32
    %w_pfar = scalar.cmpi sge, %w_ppos, %w_fromi : i32
    %w_pl0 = scalar.andi %w_hp, %w_plvb : i1
    %w_pl1 = scalar.andi %w_pl0, %w_prq : i1
    %w_pl2 = scalar.andi %w_pl1, %w_ppq : i1
    %w_plink = scalar.andi %w_pl2, %w_pfar : i1
    %w_nal = scalar.xori %w_al, %w_true : i1
    %w_member = scalar.andi %w_plink, %w_nal : i1
    %w_lead = scalar.xori %w_member, %w_true : i1""")
    for k in range(1, 4):
        prev = "%w_true" if k == 1 else f"%w_lnk{k - 1}"
        A(f"""    %w_n{k}k = index.constant {k} : index
    %w_n{k}r = index.add %token, %w_n{k}k : index
    %w_n{k}in = index.cmp ult, %w_n{k}r, %tokens : index
    %w_n{k}c = scf.select %w_n{k}in, %w_n{k}r, %token : index
    %w_t{k} = index.assume %w_n{k}c [lt(%w_n{k}c, %tokens)] : index
    %w_n{k}row = view.load %info_view[%w_t{k}, 0] : view<[%tokens]x4xi32> -> i32
    %w_n{k}pos = view.load %info_view[%w_t{k}, 1] : view<[%tokens]x4xi32> -> i32
    %w_n{k}lv = view.load %info_view[%w_t{k}, 2] : view<[%tokens]x4xi32> -> i32
    %w_n{k}lvb = scalar.cmpi ne, %w_n{k}lv, %c0_i32 : i32
    %w_n{k}rq = scalar.cmpi eq, %w_n{k}row, %row32 : i32
    %w_n{k}dc = scalar.constant {k} : i32
    %w_n{k}ep = scalar.addi %position32, %w_n{k}dc : i32
    %w_n{k}pq = scalar.cmpi eq, %w_n{k}pos, %w_n{k}ep : i32
    %w_n{k}m4 = index.rem %w_n{k}r, %wc4 : index
    %w_n{k}na = index.cmp ne, %w_n{k}m4, %c0 : index
    %w_n{k}a = scalar.andi %w_n{k}in, %w_n{k}lvb : i1
    %w_n{k}b = scalar.andi %w_n{k}a, %w_n{k}rq : i1
    %w_n{k}cc = scalar.andi %w_n{k}b, %w_n{k}pq : i1
    %w_n{k}d = scalar.andi %w_n{k}cc, %w_n{k}na : i1
    %w_lnk{k} = scalar.andi {prev}, %w_n{k}d : i1""")
    A("""    %w_t0 = index.assume %token [lt(%token, %tokens)] : index
    %w_lnk0 = scalar.constant true : i1
    %w_n0pos = scalar.addi %position32, %c0_i32 : i32""")
    # each token of the group: its own split plan (16-key blocks [blo, bhi) of split `split`)
    for k in range(4):
        A(f"""    %w_n{k}ps = scf.select %w_lnk{k}, %w_n{k}pos, %position32 : i32
    %w_pb{k} = scalar.assume %w_n{k}ps [range(%w_n{k}ps, 0, 262143)] : i32
    %w_p{k} = index.cast %w_pb{k} : i32 to index
    %w_vis{k} = index.add %w_p{k}, %c1 : index
    %w_nb{k}, %w_bps{k}, %w_cnt{k} = func.call @gd512w_plan(%w_vis{k}) : (index) -> (index, index, index)
    %w_sok{k} = index.cmp ult, %split, %w_cnt{k} : index
    %w_act{k} = scalar.andi %w_lnk{k}, %w_sok{k} : i1
    %w_blo{k} = index.mul %split, %w_bps{k} : index
    %w_bhr{k} = index.add %w_blo{k}, %w_bps{k} : index
    %w_bhi{k} = index.min %w_bhr{k}, %w_nb{k} : index""")
    # this workgroup's query block: token slots 2 qb, 2 qb + 1
    A("""    %w_qb_id = kernel.workgroup.id<y> : index
    %w_qb = index.assume %w_qb_id [range(%w_qb_id, 0, 1)] : index
    %w_q1 = index.cmp ne, %w_qb, %c0 : index
    %w_sa_act = scf.select %w_q1, %w_act2, %w_act0 : i1
    %w_sb_act = scf.select %w_q1, %w_act3, %w_act1 : i1
    %w_sa_t = scf.select %w_q1, %w_t2, %w_t0 : index
    %w_sb_t = scf.select %w_q1, %w_t3, %w_t1 : index
    %w_sa_p = scf.select %w_q1, %w_pb2, %w_pb0 : i32
    %w_sb_p = scf.select %w_q1, %w_pb3, %w_pb1 : i32
    %w_sa_lo = scf.select %w_q1, %w_blo2, %w_blo0 : index
    %w_sb_lo = scf.select %w_q1, %w_blo3, %w_blo1 : index
    %w_sa_hi = scf.select %w_q1, %w_bhi2, %w_bhi0 : index
    %w_sb_hi = scf.select %w_q1, %w_bhi3, %w_bhi1 : index
    %w_lo_a = scf.select %w_sa_act, %w_sa_lo, %w_big : index
    %w_lo_b = scf.select %w_sb_act, %w_sb_lo, %w_big : index
    %w_ulo = index.min %w_lo_a, %w_lo_b : index
    %w_hi_a = scf.select %w_sa_act, %w_sa_hi, %c0 : index
    %w_hi_b = scf.select %w_sb_act, %w_sb_hi, %c0 : index
    %w_uhi = index.max %w_hi_a, %w_hi_b : index
    %w_any = scalar.ori %w_sa_act, %w_sb_act : i1
    %w_go = scalar.andi %w_any, %w_lead : i1
    scf.if %w_go {""")
    A(f"""    %w_tid_id = kernel.workitem.id<x> : index
    %w_tid = index.assume %w_tid_id [range(%w_tid_id, 0, 255)] : index
    %w_col = index.rem %lane, %c16 : index
    %w_half = index.div %lane, %c16 : index
    %w_hi = index.cmp ne, %w_half, %c0 : index
    // lane column c: token slot 2 qb + c / 8 (a or b), head c % 8
    %w_cb_v = index.div %w_col, %wc8 : index
    %w_cisb = index.cmp ne, %w_cb_v, %c0 : index
    %w_hd_v = index.rem %w_col, %wc8 : index
    %w_hd = index.assume %w_hd_v [range(%w_hd_v, 0, 7)] : index
    %w_cact = scf.select %w_cisb, %w_sb_act, %w_sa_act : i1
    %w_ct_v = scf.select %w_cisb, %w_sb_t, %w_sa_t : index
    %w_ctok = index.assume %w_ct_v [lt(%w_ct_v, %tokens)] : index
    %w_cpos = scf.select %w_cisb, %w_sb_p, %w_sa_p : i32
    %w_cblo = scf.select %w_cisb, %w_sb_lo, %w_sa_lo : index
    %w_cbhi = scf.select %w_cisb, %w_sb_hi, %w_sa_hi : index
    %w_padded = index.add %context, %c15 : index
    %w_blocks = index.div %w_padded, %c16 : index
    %w_kplane = index.mul %layer, %c2 : index
    %w_pbv = index.constant {pb_v} : offset
    %w_pstride = index.scale %pool, %w_pbv : index, offset -> offset
    %w_dbase = index.mul %wave, %wc64 : index
    // LDS (32 KiB): K block [16 keys x 512] (16-byte pieces rotated by key & 7; reused for the S^T partials) and
    // V^T [512 x 16]; before the key loop the first 16 KiB hold this block's Q^T in f16 [16 columns x 512]
    %w_ldsb = index.constant 32768 : offset
    %w_lds = buffer.alloca<workgroup> align(16) %w_ldsb : buffer
    %w_kview = buffer.view %w_lds[%zero] : buffer -> view<16x512xf16>
    %w_sview = buffer.view %w_lds[%zero] : buffer -> view<128x16xf32>
    %w_vto = index.constant 16384 : offset
    %w_vtview = buffer.view %w_lds[%w_vto] : buffer -> view<512x16xf16>
    %w_qtv = buffer.view %w_lds[%zero] : buffer -> view<16x512xf16>
    // Q^T staging: column c = tid / 16, dims 32 (tid % 16) .. + 31
    %w_qview = buffer.view %q[%zero] : buffer -> view<[%tokens]x8x512xf32>
    %w_qc_v = index.div %w_tid, %c16 : index
    %w_qc = index.assume %w_qc_v [range(%w_qc_v, 0, 15)] : index
    %w_qcs = index.div %w_qc, %wc8 : index
    %w_qcb = index.cmp ne, %w_qcs, %c0 : index
    %w_qch_v = index.rem %w_qc, %wc8 : index
    %w_qch = index.assume %w_qch_v [range(%w_qch_v, 0, 7)] : index
    %w_qt_v = scf.select %w_qcb, %w_sb_t, %w_sa_t : index
    %w_qtok = index.assume %w_qt_v [lt(%w_qt_v, %tokens)] : index
    %w_qsg = index.rem %w_tid, %c16 : index
    %w_qdb = index.mul %w_qsg, %wc32 : index""")
    for c in range(2):
        A(f"""    %w_qo{c} = index.constant {16 * c} : index
    %w_qe{c}_v = index.add %w_qdb, %w_qo{c} : index
    %w_qe{c} = index.assume %w_qe{c}_v [range(%w_qe{c}_v, 0, 496)] : index
    %w_qr{c} = vector.load %w_qview[%w_qtok, %w_qch, %w_qe{c}] : view<[%tokens]x8x512xf32> -> vector<16xf32>
    %w_qh{c} = vector.fptrunc %w_qr{c} : vector<16xf32> to vector<16xf16>
    vector.store %w_qh{c}, %w_qtv[%w_qc, %w_qe{c}] : vector<16xf16>, view<16x512xf16>""")
    A("""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")
    for f in range(NF):
        A(f"""    %w_qfo{f} = index.constant {f * 16} : index
    %w_qd{f}_v = index.add %w_dbase, %w_qfo{f} : index
    %w_qd{f} = index.assume %w_qd{f}_v [range(%w_qd{f}_v, 0, 496)] : index
    %w_qhf{f} = vector.load %w_qtv[%w_col, %w_qd{f}] : view<16x512xf16> -> vector<16xf16>
    %w_qf{f} = vector.fragment<rhs> %w_qhf{f} shape [%c16, %c16] : vector<16xf16>""")
    A(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %w_zero8 = vector.splatf 0.0 : vector<8xf32>
    %w_init = vector.fragment<init> %w_zero8 shape [%c16, %c16] : vector<8xf32>
    %w_zero16h = vector.splatf 0.0 : vector<16xf16>
    %w_scale = scalar.constant {scale} : f32
    %w_scale_v = vector.splat %w_scale : vector<8xf32>
    %w_neg_v = vector.splat %neg_big : vector<8xf32>
    %w_xch = scalar.constant 16 : i32
    %w_wid = scalar.constant 32 : i32
    %w_two_i32 = scalar.constant 2 : i32
    %w_half32 = index.cast %w_half : index to i32
    %w_rowoff = vector.iota %w_half32 step %w_two_i32 : vector<8xi32>
    %w_c1_i32 = scalar.constant 1 : i32
    %w_c15_i32 = scalar.constant 15 : i32
    %w_iota16 = vector.iota %c0_i32 step %w_c1_i32 : vector<16xi32>
    %w_one_f = scalar.constant 1.0 : f32
    // staging slot: key r = tid % 16, dims 32 g .. 32 g + 31 (g = tid / 16): 64 bytes of K and of V per thread
    %w_sr_v = index.rem %w_tid, %c16 : index
    %w_sr = index.assume %w_sr_v [range(%w_sr_v, 0, 15)] : index
    %w_sg_v = index.div %w_tid, %c16 : index
    %w_sg = index.assume %w_sg_v [range(%w_sg_v, 0, 15)] : index
    %w_d0_v = index.mul %w_sg, %wc32 : index
    %w_d0 = index.assume %w_d0_v [range(%w_d0_v, 0, 480)] : index
    // K: 16-byte pieces 4g .. 4g+3 of row r, rotated within their aligned 8-piece group by r & 7
    %w_sr7 = index.rem %w_sr, %wc8 : index
    %w_pg = index.div %w_sg, %c2 : index
    %w_pgb = index.mul %w_pg, %wc8 : index
    %w_pl = index.rem %w_sg, %c2 : index
    %w_pl4 = index.mul %w_pl, %wc4 : index""")
    for h in range(4):
        A(f"""    %w_kq{h}a = index.constant {h} : index
    %w_kq{h}b = index.add %w_pl4, %w_kq{h}a : index
    %w_kq{h}c = index.add %w_kq{h}b, %w_sr7 : index
    %w_kq{h}d = index.rem %w_kq{h}c, %wc8 : index
    %w_kq{h}e = index.add %w_pgb, %w_kq{h}d : index
    %w_kc{h}_v = index.mul %w_kq{h}e, %wc8 : index
    %w_kc{h} = index.assume %w_kc{h}_v [range(%w_kc{h}_v, 0, 504)] : index""")
    for j in range(8):
        A(f"""    %w_e{j} = index.constant {j} : index""")
    # K fragment f of this wave (lane row = lane % 16): pieces 8 wave + 2f + h, rotated by row & 7
    A("""    %w_lr7 = index.rem %w_col, %wc8 : index""")
    for f in range(NF):
        for h in (0, 1):
            A(f"""    %w_fc{f}{h}a = index.constant {2 * f + h} : index
    %w_fc{f}{h}b = index.add %w_fc{f}{h}a, %w_lr7 : index
    %w_fc{f}{h}c = index.rem %w_fc{f}{h}b, %wc8 : index
    %w_fc{f}{h}d = index.mul %w_fc{f}{h}c, %wc8 : index
    %w_fcol{f}{h}_v = index.add %w_dbase, %w_fc{f}{h}d : index
    %w_fcol{f}{h} = index.assume %w_fcol{f}{h}_v [range(%w_fcol{f}{h}_v, 0, 504)] : index""")
        A(f"""    %w_vrow{f}_v = index.add %w_dbase, %w_qfo{f} : index
    %w_vrow{f} = index.assume %w_vrow{f}_v [range(%w_vrow{f}_v, 0, 496)] : index""")
    A("""    %w_mys = index.mul %wave, %c16 : index""")
    for j in range(8):
        A(f"""    %w_ps{j} = index.constant {16 * j} : index""")
    # paged KV: the row's page map is looked up once; the page index of block b + 2 and the K/V of block b + 1 are
    # loaded while block b is computed
    A(f"""    %w_rec_stride = index.constant 40 : offset
    %w_rec_off = index.scale %w_row, %w_rec_stride : index, offset -> offset
    %w_recs = buffer.view %origins[%w_rec_off] : buffer -> view<5xi64>
    %w_map64 = view.load %w_recs[4] : view<5xi64> -> i64
    %w_mapb = scalar.assume %w_map64 [range(%w_map64, 0, 9223372036854775807)] : i64
    %w_mapo = index.cast %w_mapb : i64 to offset
    %w_map = buffer.view %origins[%w_mapo] : buffer -> view<[%w_blocks]xi32>
    %w_blast = index.sub %w_blocks, %c1 : index
    %w_plane_k = index.mul %w_kplane, %pool : index
    %w_uhl = index.sub %w_uhi, %c1 : index
    %w_pg0_c = index.min %w_ulo, %w_blast : index
    %w_pg0 = index.assume %w_pg0_c [range(%w_pg0_c, 0, %w_blast), lt(%w_pg0_c, %w_blocks)] : index
    %w_ph0 = view.load %w_map[%w_pg0] : view<[%w_blocks]xi32> -> i32
    %w_u1 = index.add %w_ulo, %c1 : index
    %w_u1c = index.min %w_u1, %w_uhl : index
    %w_pg1_c = index.min %w_u1c, %w_blast : index
    %w_pg1 = index.assume %w_pg1_c [range(%w_pg1_c, 0, %w_blast), lt(%w_pg1_c, %w_blocks)] : index
    %w_ph1 = view.load %w_map[%w_pg1] : view<[%w_blocks]xi32> -> i32""")
    def page_view(tag, ph, ind):
        return f"""{ind}%w_phb{tag} = scalar.assume {ph} [range({ph}, 0, 134217727)] : i32
{ind}%w_phi{tag} = index.cast %w_phb{tag} : i32 to index
{ind}%w_pgs{tag} = index.mul %w_phi{tag}, %c16 : index
{ind}%w_psl{tag} = index.add %w_plane_k, %w_pgs{tag} : index
{ind}%w_kbo{tag} = index.scale %w_psl{tag}, %w_pbv : index, offset -> offset
{ind}%w_vbo{tag} = index.add %w_kbo{tag}, %w_pstride : offset
{ind}%w_kpg{tag} = buffer.view %arena[%w_kbo{tag}] : buffer -> view<16x512xf16>
{ind}%w_vpg{tag} = buffer.view %arena[%w_vbo{tag}] : buffer -> view<16x512xf16>
{ind}%w_kr{tag} = vector.load %w_kpg{tag}[%w_sr, %w_d0] : view<16x512xf16> -> vector<32xf16>
{ind}%w_vv{tag} = vector.load %w_vpg{tag}[%w_sr, %w_d0] : view<16x512xf16> -> vector<32xf16>"""
    accs = ", ".join(f"%w_a{f} = %w_init : vector<8xf32>" for f in range(NF))
    A(page_view("i", "%w_ph0", "    "))
    A(f"""    %w_mf, %w_lf, {", ".join(f"%w_of{f}" for f in range(NF))}, %w_phx, %w_krx, %w_vvx = scf.for %w_b = [%w_ulo to %w_uhi step %c1](%w_m = %neg_big : f32, %w_l = %zero_f : f32, {accs}, %w_phn = %w_ph1 : i32, %w_kr = %w_kri : vector<32xf16>, %w_vv = %w_vvi : vector<32xf16>) -> (f32, f32, {VT}, i32, vector<32xf16>, vector<32xf16>) {{
      %w_bpos = index.mul %w_b, %c16 : index""")
    # stage block b, then start block b+1's loads and block b+2's page lookup
    for h in range(4):
        A(f"""      %w_ks{h} = vector.slice %w_kr[{8 * h}] : vector<32xf16> -> vector<8xf16>
      vector.store %w_ks{h}, %w_kview[%w_sr, %w_kc{h}] : vector<8xf16>, view<16x512xf16>""")
    A("""      scf.for %w_j = [%c0 to %wc32 step %c1] unroll {
        %w_vj = vector.extract %w_vv[%w_j] : vector<32xf16> -> f16
        %w_vtr_v = index.add %w_d0, %w_j : index
        %w_vtr = index.assume %w_vtr_v [range(%w_vtr_v, 0, 511)] : index
        view.store %w_vj, %w_vtview[%w_vtr, %w_sr] : f16, view<512x16xf16>
      }
      %w_b2 = index.add %w_b, %c2 : index
      %w_b2c = index.min %w_b2, %w_uhl : index
      %w_pg2_c = index.min %w_b2c, %w_blast : index
      %w_pg2 = index.assume %w_pg2_c [range(%w_pg2_c, 0, %w_blast), lt(%w_pg2_c, %w_blocks)] : index
      %w_ph2 = view.load %w_map[%w_pg2] : view<[%w_blocks]xi32> -> i32""")
    A(page_view("n", "%w_phn", "      "))
    A("""      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      // S^T partial over this wave's 64 dims""")

    acc = "%w_init"
    for f in range(NF):
        A(f"""      %w_kl{f}a = vector.load %w_kview[%w_col, %w_fcol{f}0] : view<16x512xf16> -> vector<8xf16>
      %w_kl{f}b = vector.load %w_kview[%w_col, %w_fcol{f}1] : view<16x512xf16> -> vector<8xf16>
      %w_kl{f}v = vector.concat<0> %w_kl{f}a, %w_kl{f}b : vector<8xf16>, vector<8xf16> -> vector<16xf16>
      %w_kf{f} = vector.fragment<lhs> %w_kl{f}v shape [%c16, %c16] : vector<16xf16>
      %w_s{f} = vector.mma %w_kf{f}, %w_qf{f}, {acc} : vector<16xf16>, vector<16xf16>, vector<8xf32>""")
        acc = f"%w_s{f}"
    A(f"""      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      vector.fragment.store<result> {acc}, %w_sview[%w_mys, %c0] shape [%c16, %c16] : vector<8xf32>, view<128x16xf32>
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      // S^T = the 8 partials in wave order (every wave gets the same bits)""")
    A("\n".join(f"      %w_sp{j} = vector.fragment.load<result> %w_sview[%w_ps{j}, %c0] shape [%c16, %c16] : view<128x16xf32> -> vector<8xf32>" for j in range(8)))
    A("""      %w_st1 = vector.addf %w_sp0, %w_sp1 : vector<8xf32>""")
    for j in range(2, 8):
        A(f"""      %w_st{j} = vector.addf %w_st{j - 1}, %w_sp{j} : vector<8xf32>""")
    A("""      %w_sc = vector.mulf %w_st7, %w_scale_v : vector<8xf32>
      %w_bge = index.cmp uge, %w_b, %w_cblo : index
      %w_blt = index.cmp ult, %w_b, %w_cbhi : index
      %w_bin = scalar.andi %w_bge, %w_blt : i1
      %w_on = scalar.andi %w_bin, %w_cact : i1
      %w_bpos32 = index.cast %w_bpos : index to i32
      %w_thr = scalar.subi %w_cpos, %w_bpos32 : i32
      %w_thr_v = vector.splat %w_thr : vector<8xi32>
      %w_vis_k = vector.cmpi sle, %w_rowoff, %w_thr_v : vector<8xi32> -> vector<8xi1>
      %w_on_v = vector.splat %w_on : vector<8xi1>
      %w_valid = vector.andi %w_vis_k, %w_on_v : vector<8xi1>
      %w_msk = vector.select %w_valid, %w_sc, %w_neg_v : vector<8xf32>
      %w_lmax = vector.reduce<maxnumf> %w_msk, %neg_big : vector<8xf32>, f32
      %w_omax, %w_omax_u = kernel.subgroup.shuffle<xor> %w_lmax, %w_xch, %w_wid : f32, i32, i32
      %w_tmax = scalar.maxnumf %w_lmax, %w_omax : f32
      %w_mnew = scalar.maxnumf %w_m, %w_tmax : f32
      %w_msh = scalar.subf %w_m, %w_mnew : f32
      %w_alpha = scalar.expf<afn> %w_msh : f32
      %w_mnew_v = vector.splat %w_mnew : vector<8xf32>
      %w_sh = vector.subf %w_msk, %w_mnew_v : vector<8xf32>
      %w_pe = vector.expf<afn> %w_sh : vector<8xf32>
      %w_p = vector.select %w_valid, %w_pe, %w_zero8 : vector<8xf32>
      %w_ls = vector.reduce<addf> %w_p, %zero_f : vector<8xf32>, f32
      %w_osum, %w_osum_u = kernel.subgroup.shuffle<xor> %w_ls, %w_xch, %w_wid : f32, i32, i32
      %w_tsum = scalar.addf %w_ls, %w_osum : f32
      %w_lsc = scalar.mulf %w_l, %w_alpha : f32
      %w_lnew = scalar.addf %w_lsc, %w_tsum : f32""")
    for i in range(8):
        A(f"""      %w_pi{i} = vector.extract %w_p[%w_e{i}] : vector<8xf32> -> f32
      %w_po{i}, %w_pu{i} = kernel.subgroup.shuffle<xor> %w_pi{i}, %w_xch, %w_wid : f32, i32, i32""")
    A(f"""      %w_pp = vector.from_elements {", ".join(f"%w_po{i}" for i in range(8))} : vector<8xf32>
      %w_even = scf.select %w_hi, %w_pp, %w_p : vector<8xf32>
      %w_odd = scf.select %w_hi, %w_p, %w_pp : vector<8xf32>
      %w_ptf = vector.interleave<0> %w_even, %w_odd : vector<8xf32>, vector<8xf32> -> vector<16xf32>
      %w_pth = vector.fptrunc %w_ptf : vector<16xf32> to vector<16xf16>
      %w_pt = vector.fragment<rhs> %w_pth shape [%c16, %c16] : vector<16xf16>
      // a column whose token does not own this block keeps m, l (alpha 1) and its acc (select)
      %w_alpha_on = scf.select %w_on, %w_alpha, %w_one_f : f32
      %w_alpha_v = vector.splat %w_alpha_on : vector<8xf32>""")
    for f in range(NF):
        A(f"""      %w_os{f} = vector.mulf %w_a{f}, %w_alpha_v : vector<8xf32>""")
    # tokens of this block (a, b) whose last key lies inside it: that token's columns take V^T zeroed past its position
    for k, nm in ((0, "a"), (1, "b")):
        A(f"""      %w_g{nm}0 = index.cmp uge, %w_b, %w_s{nm}_lo : index
      %w_g{nm}1 = index.cmp ult, %w_b, %w_s{nm}_hi : index
      %w_g{nm}2 = scalar.andi %w_g{nm}0, %w_g{nm}1 : i1
      %w_on{nm} = scalar.andi %w_g{nm}2, %w_s{nm}_act : i1
      %w_thr{nm} = scalar.subi %w_s{nm}_p, %w_bpos32 : i32
      %w_part{nm}0 = scalar.cmpi slt, %w_thr{nm}, %w_c15_i32 : i32
      %w_part{nm} = scalar.andi %w_part{nm}0, %w_on{nm} : i1""")
    A(f"""      %w_need = scalar.ori %w_parta, %w_partb : i1
      {", ".join(f"%w_ar{f}" for f in range(NF))} = scf.if %w_need -> ({VT}) {{""")
    cur = [f"%w_os{f}" for f in range(NF)]
    for nm, isb in (("a", "false"), ("b", "true")):
        nxt = [f"%w_x{nm}{f}" for f in range(NF)]
        A(f"""        %w_mk{nm}_v = vector.splat %w_thr{nm} : vector<16xi32>
        %w_mk{nm} = vector.cmpi sle, %w_iota16, %w_mk{nm}_v : vector<16xi32> -> vector<16xi1>
        %w_ck{nm}d = {"scalar.andi" if isb == "true" else "scalar.xori"} %w_cisb, %w_true : i1
        %w_ck{nm} = scalar.andi %w_ck{nm}d, %w_on : i1
        {", ".join(nxt)} = scf.if %w_on{nm} -> ({VT}) {{""")
        for f in range(NF):
            A(f"""          %w_vl{nm}{f} = vector.fragment.load<lhs> %w_vtview[%w_vrow{f}, %c0] shape [%c16, %c16] : view<512x16xf16> -> vector<16xf16>
          %w_vs{nm}{f} = vector.select %w_mk{nm}, %w_vl{nm}{f}, %w_zero16h : vector<16xf16>
          %w_vm{nm}{f} = vector.fragment<lhs> %w_vs{nm}{f} shape [%c16, %c16] : vector<16xf16>
          %w_rm{nm}{f} = vector.mma %w_vm{nm}{f}, %w_pt, {cur[f]} : vector<16xf16>, vector<16xf16>, vector<8xf32>
          %w_sel{nm}{f} = scf.select %w_ck{nm}, %w_rm{nm}{f}, {cur[f]} : vector<8xf32>""")
        A(f"""          scf.yield {", ".join(f"%w_sel{nm}{f}" for f in range(NF))} : {VT}
        }} else {{
          scf.yield {", ".join(cur)} : {VT}
        }}""")
        cur = nxt
    A(f"""        scf.yield {", ".join(cur)} : {VT}
      }} else {{""")
    for f in range(NF):
        A(f"""        %w_vl{f} = vector.fragment.load<lhs> %w_vtview[%w_vrow{f}, %c0] shape [%c16, %c16] : view<512x16xf16> -> vector<16xf16>
        %w_rp{f} = vector.mma %w_vl{f}, %w_pt, %w_os{f} : vector<16xf16>, vector<16xf16>, vector<8xf32>
        %w_rs{f} = scf.select %w_on, %w_rp{f}, %w_os{f} : vector<8xf32>""")
    A(f"""        scf.yield {", ".join(f"%w_rs{f}" for f in range(NF))} : {VT}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.yield %w_mnew, %w_lnew, {", ".join(f"%w_ar{f}" for f in range(NF))}, %w_ph2, %w_krn, %w_vvn : f32, f32, {VT}, i32, vector<32xf16>, vector<32xf16>
    }}
    // partials of the lane's column for this split: O^T row 2i + half of fragment f is dim 64 wave + 16 f + 2i + half
    scf.if %w_cact {{
      %w_av = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x8x{smax}x512xf32>
      %w_mlv = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x8x{smax}x2xf32>""")
    for f in range(NF):
        for i in range(8):
            A(f"""      %w_x{f}_{i} = vector.extract %w_of{f}[%w_e{i}] : vector<8xf32> -> f32
      %w_dt{f}_{i} = index.constant {16 * f + 2 * i} : index
      %w_du{f}_{i} = index.add %w_dt{f}_{i}, %w_half : index
      %w_dy{f}_{i} = index.add %w_dbase, %w_du{f}_{i} : index
      %w_dd{f}_{i} = index.assume %w_dy{f}_{i} [range(%w_dy{f}_{i}, 0, 511)] : index
      view.store %w_x{f}_{i}, %w_av[%w_ctok, %w_hd, %split, %w_dd{f}_{i}] : f32, view<[%tokens]x8x{smax}x512xf32>""")
    A(f"""      %w_lead_lane = index.cmp eq, %w_half, %c0 : index
      %w_w0 = index.cmp eq, %wave, %c0 : index
      %w_mlw = scalar.andi %w_lead_lane, %w_w0 : i1
      scf.if %w_mlw {{
        view.store %w_mf, %w_mlv[%w_ctok, %w_hd, %split, 0] : f32, view<[%tokens]x8x{smax}x2xf32>
        view.store %w_lf, %w_mlv[%w_ctok, %w_hd, %split, 1] : f32, view<[%tokens]x8x{smax}x2xf32>
      }}
    }}
    }}
  }}
""")
    return "\n".join(L)


def _launch_lines(text, kernel):
    return re.compile(r"^(?P<ind>[ \t]*)kernel\.launch @" + kernel + r"\[(?P<rest>.*)$", re.M)


def _gd512w_kernel(split, name, smax, wfrom, kvfn, pb_v, scale, rdna3_tag):
    """A standalone WMMA kernel with gd512_attention_split's launch signature; grid (tokens, 2 query blocks, smax)."""
    i = split.index("} launch(")
    j = split.index(") {\n", i)
    sig = split[i + len("} launch("):j]
    asm = {}
    for nm in ("tokens", "layer", "context", "pool"):
        asm[nm] = re.search(rf"(?m)^ *(%{nm} = index\.assume %{nm}_arg \[[^\]]*\] : index)$", split).group(1)
    tag = "target(@rdna3) " if rdna3_tag else ""
    head = f"""// gd512w (e2b_opt.py GD512_WMMA): WMMA flash-decode split for global-layer tokens with visible >= {wfrom}.
kernel.def {tag}export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %cqb = index.constant 2 : index
  %cS = index.constant {smax} : index
  %clanes = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %cqb, %cS) workgroup_size(%clanes, %c1, %c1) : index
}} launch({sig}) {{
  {asm["tokens"]}
  {asm["layer"]}
  {asm["context"]}
  {asm["pool"]}
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %split_id = kernel.workgroup.id<z> : index
  %split = index.assume %split_id [range(%split_id, 0, {smax - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %row32 = view.load %info_view[%token, 0] : view<[%tokens]x4xi32> -> i32
  %position32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live_token = scalar.cmpi ne, %live32, %c0_i32 : i32
  %needed = scalar.constant true : i1
"""
    return head + _gd512w_elig("  ", wfrom) + _gd512w_region(smax, wfrom, kvfn, pb_v, scale) + "  kernel.return\n}\n"


def _gd512w_elig(ind, wfrom):
    return "".join(ind + l + "\n" for l in f"""%w_live0 = scalar.andi %live_token, %needed : i1
%w_true = scalar.constant true : i1
%w_fromi = scalar.constant {wfrom - 1} : i32
%w_is_sl = scalar.cmpi ne, %sliding, %c0_i32 : i32
%w_not_sl = scalar.xori %w_is_sl, %w_true : i1
%w_far = scalar.cmpi sge, %position32, %w_fromi : i32
%w_e0 = scalar.andi %w_live0, %w_not_sl : i1
%w_elig = scalar.andi %w_e0, %w_far : i1""".split("\n"))


def gd512_wmma(text, pos_bytes):
    """GD512_WMMA=1 (after GD512_MT, GD_SHORT and GD512_SMAX). gfx11 only; the `_rdna4` twins keep the kernels as they
    were. GD512_WMMA_FROM=1: the WMMA kernel is gd512_attention_split itself (one launch). FROM > 1: the scalar
    gd512_attention_split leaves tokens with visible >= FROM to gd512w_attention_split (a second launch per layer, in a
    dual-group: gfx12 launches only the scalar twin). The combine's split count follows (@gd512w_split_count)."""
    if not on("GD512_WMMA"):
        return text
    if 'export("gd512_attention_split")' not in text:
        return text
    smax = _smax()
    wfrom = int(os.environ.get("GD512_WMMA_FROM") or 4096)
    bmin = int(os.environ.get("GD512_WMMA_BMIN") or 2)
    assert wfrom >= 1 and bmin >= 1
    if on("GD512_MT") and wfrom > 1:   # the scalar multi-token path must never claim a token the WMMA path serves
        assert wfrom <= int(os.environ.get("GD512_MT_FROM", "4096")) + 1, "GD512_WMMA_FROM must be <= GD512_MT_FROM + 1"
    if on("GD_SHORT") and wfrom > 1:   # GD_SHORT's short path runs before the scalar body: it must not take WMMA tokens
        assert wfrom > int(os.environ.get("GD_SHORT_D512_MAX", "512")), "GD512_WMMA_FROM must exceed GD_SHORT_D512_MAX"
    sa, sb = _kernel_span(text, "gd512_attention_split")
    split = text[sa:sb]
    ca, cb = _kernel_span(text, "gd512_attention_combine")
    comb = text[ca:cb]
    assert sb <= ca, "split precedes combine"
    assert "%cg = index.constant 8 : index" in split and "view<[%tokens]x8x" in split, "gd512_wmma expects D=512, QH=8"
    assert re.search(r"%ckvh = index\.constant 1 : index", split) and "%clanes = index.constant 256 : index" in split, "gd512_wmma expects 1 KV head"
    scale_m = re.search(r"%scale = scalar\.constant (\S+) : f32", split)
    scale = scale_m.group(1) if scale_m else "1.0"
    kvfn = re.search(r"func\.call @(g_kv_offset\w*)\(", split).group(1)
    fk = text[text.index(f"func.def inline @{kvfn}("):]
    fk = fk[:fk.index("\n}\n")]
    assert kvfn == "g_kv_offset" and "%record_stride = index.constant 40 : offset" in fk and "view<5xi64>" in fk, \
        "gd512_wmma reads the page map itself: expects g_kv_offset's 40-byte records and plain 16-position pages"
    pb_m = re.search(r"%position_bytes_v = index\.constant (\d+) : offset", split)
    pb_v = int(pb_m.group(1)) if pb_m else pos_bytes
    assert f"%position_bytes = index.constant {pb_v} : offset" in fk and pb_v == 1024, "gd512_wmma: 1 KV head x 512 f16 per position"
    call = "%s_eff = func.call @gd512_split_count(%visible) : (index) -> (index)"
    assert comb.count(call) == 1 and "%is_sliding = scalar.cmpi ne, %sliding, %c0_i32 : i32" in comb
    new_comb = comb.replace(call, "%s_eff = func.call @gd512w_split_count(%visible, %is_sliding) : (index, i1) -> (index)")
    # gfx12 keeps the kernels as they were, as the `_rdna4` twins (dual_target.py routes every launch)
    tw_split = split.replace('export("gd512_attention_split") @gd512_attention_split(', 'export("gd512_attention_split_rdna4") @gd512_attention_split_rdna4(', 1)
    tw_comb = comb.replace('export("gd512_attention_combine") @gd512_attention_combine(', 'export("gd512_attention_combine_rdna4") @gd512_attention_combine_rdna4(', 1)
    assert tw_split != split and tw_comb != comb
    launches = 0
    if wfrom <= 1:
        # every gd512 launch is a global (non-sliding) layer: the WMMA kernel serves all of them
        for m in _launch_lines(text, "gd512_attention_split").finditer(text):
            sl = m.group("rest").split("(", 1)[1].split(",")[2].strip()
            assert re.search(r"^\s*" + re.escape(sl) + r" = scalar\.constant 0 : i32$", text, re.M), f"gd512_wmma FROM=1 needs non-sliding gd512 layers ({sl})"
        new_split = _gd512w_kernel(split, "gd512_attention_split", smax, wfrom, kvfn, pb_v, scale, False)
    else:
        # the scalar kernel skips the WMMA tokens: its `%live` (the token's liveness in the per-token body) excludes them
        am = list(re.finditer(r"(?m)^( *)%live = scalar\.andi %live_token, %needed : i1\n", split))
        assert len(am) == 1, "gd512_wmma: one %live definition in gd512_attention_split"
        ind = am[0].group(1)
        excl = _gd512w_elig(ind, wfrom) + f"{ind}%w_nel = scalar.xori %w_elig, %w_true : i1\n{ind}%live = scalar.andi %w_live0, %w_nel : i1\n"
        new_split = split[:am[0].start()] + excl + split[am[0].end():]
        new_split += "\n" + _gd512w_kernel(split, "gd512w_attention_split", smax, wfrom, kvfn, pb_v, scale, True)
        pat = _launch_lines(text, "gd512_attention_split")
        launches = len(pat.findall(text))
        text = pat.sub(lambda m: (f"{m.group('ind')}// dual-group: rdna4 kernel.launch @gd512_attention_split_rdna4[{m.group('rest')}\n"
                                  f"{m.group('ind')}kernel.launch @gd512_attention_split[{m.group('rest')}\n"
                                  f"{m.group('ind')}kernel.launch @gd512w_attention_split[{m.group('rest')}\n"
                                  f"{m.group('ind')}// dual-group: end"), text)
        sa, sb = _kernel_span(text, "gd512_attention_split")
        ca, cb = _kernel_span(text, "gd512_attention_combine")
    text = text[:sa] + new_split + "\n" + tw_split + text[sb:ca] + new_comb + "\n" + tw_comb + text[cb:]
    fa = text.index("func.def inline @gd512_split_count(")
    fb = text.index("\n}\n", fa) + 3
    text = text[:fb] + "\n" + _gd512w_funcs(smax, wfrom, bmin) + text[fb:]
    print(f"e2b_opt gd512_wmma: WMMA split from visible {wfrom} (splits <= {smax}, >= {bmin} blocks each)"
          + (f"; {launches} launches add gd512w_attention_split" if launches else "; one launch") + "; gfx12 twins keep the previous kernels")
    return text


# ======================================================================================================================
# 10. Parallel combine for the head_dim-512 decode attention (GD512_PCOMB=1)
# ======================================================================================================================
def _gd512_pcomb_kernel(comb, S):
    """gd512_attention_combine with every partial load issued at once: workgroup (token, head) of 8 waves; lane j reads
    m/l of splits j, j + 32, ... (max and denominator by subgroup reductions), wave w sums the acc of splits w, w + 8,
    ... (64 per round, all loads of a round in flight), the 8 wave sums are added in wave order through LDS. Any split
    count up to the stride S; the split count is the original combine's (@gd512_split_count or @gd512w_split_count)."""
    i = comb.index("} launch(")
    j = comb.index(") {\n", i)
    sig = comb[i + len("} launch("):j]
    assert sig == "%tokens_arg: index, %sliding: i32, %info: buffer, %part_acc: buffer, %part_ml: buffer, %gate: buffer, %out: buffer", sig
    assert "%result = vector.addf %attended, %zero4 : vector<16xf32>" in comb, "GD512_PCOMB: no attention gate expected"
    win = int(re.search(r"%window = index\.constant (\d+) : index", comb).group(1))
    wl = int(re.search(r"%window_less = index\.constant (\d+) : index", comb).group(1))
    cnt = re.search(r"(?m)^ *(%s_eff = func\.call @\w+\(%visible(?:, %is_sliding)?\) : \([^)]*\) -> \(index\))$", comb).group(1)
    ML, AC = f"view<[%tokens]x8x{S}x2xf32>", f"view<[%tokens]x8x{S}x32x16xf32>"
    NR = -(-S // 32)
    L = [f"""// GD512_PCOMB (e2b_opt.py): o[t, head] = sum_s e^(m_s - M) acc_s / sum_s e^(m_s - M) l_s, all partial loads in flight.
kernel.def export("gd512_attention_combine") @gd512_attention_combine(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cqh = index.constant 8 : index
  kernel.launch.config workgroups(%tokens, %cqh, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch({sig}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %head_id = kernel.workgroup.id<y> : index
  %head = index.assume %head_id [range(%head_id, 0, 7)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c64 = index.constant 64 : index
  %cSc = index.constant {S} : index
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %zero16 = vector.splat %zero_f : vector<16xf32>
  %lds_b = index.constant 16384 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_b : buffer
  %lv = buffer.view %lds[%zero] : buffer -> view<8x32x16xf32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x8x32x16xf32>
  %w0 = index.cmp eq, %wave, %c0 : index
  scf.if %live {{
    %position32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
    %position_bound = scalar.assume %position32 [range(%position32, 0, 262143)] : i32
    %position = index.cast %position_bound : i32 to index
    %window = index.constant {win} : index
    %window_less = index.constant {wl} : index
    %is_sliding = scalar.cmpi ne, %sliding, %c0_i32 : i32
    %far = index.cmp uge, %position, %window : index
    %use_window = scalar.andi %is_sliding, %far : i1
    %window_start = index.sub %position, %window_less : index
    %window_low = scf.select %use_window, %window_start, %c0 : index
    %end = index.add %position, %c1 : index
    %visible_value = index.sub %end, %window_low : index
    %visible = index.assume %visible_value [range(%visible_value, 1, 262144)] : index
    {cnt}
    %ml_view = buffer.view %part_ml[%zero] : buffer -> {ML}
    %acc_view = buffer.view %part_acc[%zero] : buffer -> {AC}"""]
    for k in range(NR):
        L.append(f"""    %s{k}_c = index.constant {32 * k} : index
    %s{k}_r = index.add %lane, %s{k}_c : index
    %s{k}_ok = index.cmp ult, %s{k}_r, %s_eff : index
    %s{k}_s = scf.select %s{k}_ok, %s{k}_r, %c0 : index
    %s{k} = index.assume %s{k}_s [range(%s{k}_s, 0, {S - 1})] : index
    %m{k}_r = view.load %ml_view[%token, %head, %s{k}, 0] : {ML} -> f32
    %l{k} = view.load %ml_view[%token, %head, %s{k}, 1] : {ML} -> f32
    %m{k} = scf.select %s{k}_ok, %m{k}_r, %neg_big : f32""")
    prev = "%m0"
    for k in range(1, NR):
        L.append(f"    %mx{k} = scalar.maxnumf {prev}, %m{k} : f32")
        prev = f"%mx{k}"
    L.append(f"    %maximum = kernel.subgroup.reduce<maxnumf> {prev} : f32")
    prev = "%zero_f"
    for k in range(NR):
        L.append(f"""    %d{k} = scalar.subf %m{k}, %maximum : f32
    %e{k} = scalar.expf<afn> %d{k} : f32
    %w{k}s = scf.select %s{k}_ok, %e{k}, %zero_f : f32
    %wl{k} = scalar.fmaf %w{k}s, %l{k}, {prev} : f32""")
        prev = f"%wl{k}"
    L.append(f"""    %den = kernel.subgroup.reduce<addf> {prev} : f32
    %rounds_p = index.add %s_eff, %c64 : index
    %rounds_m = index.sub %rounds_p, %c1 : index
    %rounds = index.div %rounds_m, %c64 : index
    %wsum = scf.for %rd = [%c0 to %rounds step %c1](%acc = %zero16 : vector<16xf32>) -> (vector<16xf32>) {{
      %rbase = index.mul %rd, %c64 : index
      %rw = index.add %rbase, %wave : index""")
    prev = "%acc"
    for i in range(8):
        L.append(f"""      %a{i}_c = index.constant {8 * i} : index
      %a{i}_r = index.add %rw, %a{i}_c : index
      %a{i}_ok = index.cmp ult, %a{i}_r, %s_eff : index
      %a{i}_s = scf.select %a{i}_ok, %a{i}_r, %c0 : index
      %a{i} = index.assume %a{i}_s [range(%a{i}_s, 0, {S - 1})] : index
      %am{i} = view.load %ml_view[%token, %head, %a{i}, 0] : {ML} -> f32
      %av{i} = vector.load %acc_view[%token, %head, %a{i}, %lane, %c0] : {AC} -> vector<16xf32>""")
    for i in range(8):
        L.append(f"""      %ad{i} = scalar.subf %am{i}, %maximum : f32
      %ae{i} = scalar.expf<afn> %ad{i} : f32
      %aw{i} = scf.select %a{i}_ok, %ae{i}, %zero_f : f32
      %awv{i} = vector.splat %aw{i} : vector<16xf32>
      %acn{i} = vector.fmaf %awv{i}, %av{i}, {prev} : vector<16xf32>""")
        prev = f"%acn{i}"
    L.append(f"""      scf.yield {prev} : vector<16xf32>
    }}
    vector.store %wsum, %lv[%wave, %lane, %c0] : vector<16xf32>, view<8x32x16xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.if %w0 {{""")
    prev = None
    for w in range(8):
        L.append(f"""      %wc{w} = index.constant {w} : index
      %ws{w} = vector.load %lv[%wc{w}, %lane, %c0] : view<8x32x16xf32> -> vector<16xf32>""")
        if prev is None:
            prev = f"%ws{w}"
        else:
            L.append(f"      %wt{w} = vector.addf {prev}, %ws{w} : vector<16xf32>")
            prev = f"%wt{w}"
    L.append(f"""      %one = scalar.constant 1.0 : f32
      %inv = scalar.divf %one, %den : f32
      %inv_v = vector.splat %inv : vector<16xf32>
      %res = vector.mulf {prev}, %inv_v : vector<16xf32>
      vector.store %res, %out_view[%token, %head, %lane, %c0] : vector<16xf32>, view<[%tokens]x8x32x16xf32>
    }}
  }} else {{
    scf.if %w0 {{
      vector.store %zero16, %out_view[%token, %head, %lane, %c0] : vector<16xf32>, view<[%tokens]x8x32x16xf32>
    }}
  }}
  kernel.return
}}
""")
    return "\n".join(L)


def gd512_pcomb(text):
    """GD512_PCOMB=1: gd512_attention_combine (after GD512_SMAX / GD512_WMMA: on gfx11 when the `_rdna4` twin exists,
    everywhere otherwise) loads all of a token-head's partials at once. Reordered sums vs the serial combine."""
    if not on("GD512_PCOMB"):
        return text
    sp = _kernel_span(text, "gd512_attention_combine")
    if sp is None:
        return text
    comb = text[sp[0]:sp[1]]
    S = int(re.search(r"%cSc = index\.constant (\d+) : index", comb).group(1))
    text = text[:sp[0]] + _gd512_pcomb_kernel(comb, S) + text[sp[1]:]
    print(f"e2b_opt gd512_pcomb: parallel gd512 combine ({S} partials per head max)")
    return text



def apply_all(text, cfg, pos_bytes):
    text = fast_quant_q8(text)
    text = remove_dead_post_ffn_norm(text, cfg)
    text = pack_f32_mv(text)
    text = prune_shared_gather(text, cfg)
    text = gd512_mt_split(text, cfg, pos_bytes)
    text = fuse_qkv(text)
    text = fuse_norm_q8(text, cfg)
    text = fuse_as_norm(text)
    text = fuse_ple_gate(text)
    text = gd_short2(text, cfg)
    text = gd_short_split(text, cfg)
    text = gd512_smax(text)
    text = gd512_wmma(text, pos_bytes)
    text = gd512_pcomb(text)
    text = prefill_rs_fuse(text, cfg)
    return text


# ======================================================================================================================
# 8. Prefill producer fusions (lane L6; GEMM epochs of @llm_advance only, bit-exact): the f16 copy + row scale the next
#    GEMM reads is written by the kernel that produces the row, instead of a separate g_row_scale_f16_live_lv pass.
# ======================================================================================================================
#   NORM_S_RS=1    layer-end g_post_add_norm_s_lv + the next layer's row scale of %h -> g_post_add_norm_s_rs_noh_lv (x, h16, scales;
#                  the f32 %h row is not stored: no GEMM-epoch launch reads it before the next norm rewrites it)
#   POST_ADD_RS=1  post-FFN g_post_add_lv + the PLE inp_gate GEMM's row scale of %x -> g_post_add_rs_lv (x, h16, scales)
#   PLE_GATE_RS=1  g_ple_gate_lv + the PLE proj GEMM's row scale of %pg -> g_ple_gate_rs_lv (o16, scales; gated f32 %pg not stored)
#   ATTN_O16=1     prefill attention (flash2, flash2 partial, listed combine; d256 + d512) stores o as f16 into %o16 and
#                  g_unit_scales_lv writes the o-proj GEMM's scales (1, 1) live / (0, 0) padding instead of f32 %o + the row scale.
#                  Exact: o is a softmax average of RMS-normed V rows (no weight), |o| <= sqrt(head_dim) <= 22.7 < 8192, so
#                  g_row_scale_f16 would compute scale 1 and f16(o) for every live row.
def _adv_span(text):
    a = re.search(r"(?m)^command\.def public (?:target\(@\w+\) )?@llm_advance\(", text).start()
    b = text.find("\ncommand.def ", a + 10)
    return a, (len(text) if b < 0 else b + 1)


def _ctx_safe(lines):
    """Per line: True when it only runs in non-GEMM (decode / < 64-row) epochs: under `scf.if %single` then or
    the else branch of `scf.if %mm` / `scf.if %gemm`."""
    stack, out = [], []
    for line in lines:
        s = line.strip()
        mi = re.match(r"scf\.if (%\w+) \{$", s)
        if mi:
            stack.append([mi.group(1), "then"])
        elif s == "} else {" and stack:
            stack[-1][1] = "else"
        elif s == "}" and stack:
            stack.pop()
        out.append(any((c == "%single" and br == "then") or (c in ("%mm", "%gemm") and br == "else") for c, br in stack))
    return out


def _dead_after(lines, start, buf, writes):
    """True when no GEMM-epoch launch reads `buf` from lines[start:] before one that rewrites it (`writes(line)`:
    True = rewrites it, None = neither reads nor writes it, False = reads it)."""
    safe = _ctx_safe(lines)
    use = re.compile(re.escape(buf) + r"(?![\w])")
    for k in range(start, len(lines)):
        s = lines[k].strip()
        if safe[k] or not s.startswith(("kernel.launch", "template.apply")) or not use.search(s.split(" : ")[0]):
            continue
        w = writes(s)
        if w is None:
            continue
        return bool(w)
    return True


def _expo(text):
    """Exponent code of g_row_scale_f16_live_lv (max |x| -> %scale, %inverse) for a live row."""
    k = _kernel_text(text, "g_row_scale_f16_live_lv")
    e = k[k.index("  %bits = scalar.bitcast %maximum : f32 to i32\n"):k.index("  %scale4 = vector.splat")]
    sel = "  %scale = scf.select %row_live, %scale_l, %zero_f : f32\n  %inverse = scf.select %row_live, %inverse_l, %zero_f : f32\n"
    assert sel in e, e
    return e.replace(sel, "").replace("%scale_l", "%scale").replace("%inverse_l", "%inverse")


_DEAD_SCALES = """  }} else {{
    %rz_lane = kernel.workitem.id<x> : index
    %rz_c0 = index.constant 0 : index
    %rz_c1 = index.constant 1 : index
    %rz_first = index.cmp eq, %rz_lane, %rz_c0 : index
    scf.if %rz_first {{
      %rz_o = index.constant 0 : offset
      %rz_zf = scalar.constant 0.0 : f32
      %rz_s = buffer.view %scales[%rz_o] : buffer -> view<[%tokens]x2xf32>
      view.store %rz_zf, %rz_s[{tok}, %rz_c0] : f32, view<[%tokens]x2xf32>
      view.store %rz_zf, %rz_s[{tok}, %rz_c1] : f32, view<[%tokens]x2xf32>
    }}
  }}
  kernel.return
}}
"""

_SCALE_STORE = """  %rs_c0 = index.constant 0 : index
  %rs_c1 = index.constant 1 : index
  %rs_first = index.cmp eq, %lane, %rs_c0 : index
  scf.if %rs_first {{
    %rs_o = index.constant 0 : offset
    %rs_s = buffer.view %scales[%rs_o] : buffer -> view<[%tokens]x2xf32>
    view.store %scale, %rs_s[{tok}, %rs_c0] : f32, view<[%tokens]x2xf32>
    view.store %inverse, %rs_s[{tok}, %rs_c1] : f32, view<[%tokens]x2xf32>
  }}
"""


def _norm_s_rs_kernel(text, H):
    k = _kernel_text(text, "g_post_add_norm_s_lv")
    G = H // 32
    k = k.replace('export("g_post_add_norm_s_lv") @g_post_add_norm_s_lv(', 'export("g_post_add_norm_s_rs_noh_lv") @g_post_add_norm_s_rs_noh_lv(', 1)
    sig = "%w_next: buffer, %h: buffer, %lscale: buffer, %lv_info: buffer) {"
    assert sig in k
    k = k.replace(sig, "%w_next: buffer, %lscale: buffer, %lv_info: buffer, %scales: buffer, %h16: buffer) {", 1)
    tail = k[k.rindex("  scf.if %active {"):]
    old_body = f"""  scf.if %active {{
    %bl = index.assume %lane [range(%lane, 0, {G - 1})] : index
    %wn = vector.load %w_next_view[%bl, %c0] : view<{G}x32xf32> -> vector<32xf32>
    %xnn = vector.mulf %xn, %xinvs : vector<32xf32>
    %hv = vector.mulf %xnn, %wn : vector<32xf32>
    %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{G}x32xf32>
    vector.store %hv, %h_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{G}x32xf32>
  }}
  }}
  kernel.return
}}
"""
    assert tail == old_body, tail
    new = f"""  %hfin = scf.if %active -> (vector<32xf32>) {{
    %bl = index.assume %lane [range(%lane, 0, {G - 1})] : index
    %wn = vector.load %w_next_view[%bl, %c0] : view<{G}x32xf32> -> vector<32xf32>
    %xnn = vector.mulf %xn, %xinvs : vector<32xf32>
    %hv = vector.mulf %xnn, %wn : vector<32xf32>
    scf.yield %hv : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
  %habs = vector.absf %hfin : vector<32xf32>
  %hlocal = vector.reduce<maxnumf> %habs, %zero_f : vector<32xf32>, f32
  %maximum = kernel.workgroup.reduce<maxnumf> %hlocal : f32
{_expo(text)}  %scale32 = vector.splat %scale : vector<32xf32>
  scf.if %active {{
    %bl16 = index.assume %lane [range(%lane, 0, {G - 1})] : index
    %hsv = vector.mulf %hfin, %scale32 : vector<32xf32>
    %h16v = vector.fptrunc %hsv : vector<32xf32> to vector<32xf16>
    %h16_view = buffer.view %h16[%zero] : buffer -> view<[%tokens]x{G}x32xf16>
    vector.store %h16v, %h16_view[%token, %bl16, %c0] : vector<32xf16>, view<[%tokens]x{G}x32xf16>
  }}
{_SCALE_STORE.format(tok="%token")}{_DEAD_SCALES.format(tok="%token")}"""
    return ("// NORM_S_RS (e2b_opt.py): g_post_add_norm_s_lv + g_row_scale_f16_live_lv of its h row, no f32 h store (bit-exact).\n"
            + k[:k.rindex("  scf.if %active {")] + new)


def _post_add_rs_kernel(text, H, post_eps):
    assert H % 256 == 0
    n = H // 256
    L = []
    for i in range(n):
        L.append(f"""    %ci{i} = index.constant {256 * i} : index
    %cv{i} = index.add %lane, %ci{i} : index
    %c{i} = index.assume %cv{i} [range(%cv{i}, {256 * i}, {256 * i + 255})] : index
    %y{i} = view.load %y_view[%token, %c{i}] : view<[%tokens]x{H}xf32> -> f32""")
    acc = "%zero_f"
    for i in range(n):
        L.append(f"    %acc{i} = scalar.fmaf %y{i}, %y{i}, {acc} : f32")
        acc = f"%acc{i}"
    L.append(f"""    %py_sum = kernel.workgroup.reduce<addf> {acc} : f32
    %count = scalar.constant {float(H)!r} : f32
    %py_mean = scalar.divf %py_sum, %count : f32
    %peps = scalar.constant {post_eps!r} : f32
    %py_st = scalar.addf %py_mean, %peps : f32
    %py_inv = scalar.rsqrtf %py_st : f32""")
    mx = "%zero_f"
    for i in range(n):
        L.append(f"""    %pw{i} = view.load %pw_view[%c{i}] : view<{H}xf32> -> f32
    %x{i} = view.load %x_view[%token, %c{i}] : view<[%tokens]x{H}xf32> -> f32
    %yn{i} = scalar.mulf %y{i}, %py_inv : f32
    %ys{i} = scalar.mulf %yn{i}, %pw{i} : f32
    %res{i} = scalar.addf %x{i}, %ys{i} : f32
    view.store %res{i}, %x_view[%token, %c{i}] : f32, view<[%tokens]x{H}xf32>
    %ab{i} = scalar.absf %res{i} : f32
    %mx{i} = scalar.maxnumf %ab{i}, {mx} : f32""")
        mx = f"%mx{i}"
    L.append(f"    %maximum = kernel.workgroup.reduce<maxnumf> {mx} : f32")
    L.append("".join("  " + ln + "\n" for ln in _expo(text).rstrip("\n").split("\n")).rstrip("\n"))
    for i in range(n):
        L.append(f"""    %hs{i} = scalar.mulf %res{i}, %scale : f32
    %hh{i} = scalar.fptrunc %hs{i} : f32 to f16
    view.store %hh{i}, %h16_view[%token, %c{i}] : f16, view<[%tokens]x{H}xf16>""")
    body = "\n".join(L)
    return f"""// POST_ADD_RS (e2b_opt.py): g_post_add_lv + g_row_scale_f16_live_lv of the updated x row (bit-exact: the same per-lane fma order).
kernel.def export("g_post_add_rs_lv") @g_post_add_rs_lv(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %y: buffer, %pw: buffer, %x: buffer, %info: buffer, %scales: buffer, %h16: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [range(%token_id, 0, 2147483646), lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %lv_c0 = scalar.constant 0 : i32
  %lv_iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %lv_l = view.load %lv_iv[%token, 2] : view<[%tokens]x4xi32> -> i32
  %lv_ok = scalar.cmpi ne, %lv_l, %lv_c0 : i32
  scf.if %lv_ok {{
    %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>
    %pw_view = buffer.view %pw[%zero] : buffer -> view<{H}xf32>
    %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
    %h16_view = buffer.view %h16[%zero] : buffer -> view<[%tokens]x{H}xf16>
{body}
{_SCALE_STORE.format(tok="%token")}{_DEAD_SCALES.format(tok="%token")}"""


def _ple_gate_rs_kernel(text):
    k = _kernel_text(text, "g_ple_gate_lv")
    k = k.replace('export("g_ple_gate_lv") @g_ple_gate_lv(', 'export("g_ple_gate_rs_lv") @g_ple_gate_rs_lv(', 1)
    sig = "%pg: buffer, %ple: buffer, %lv_info: buffer) {"
    assert sig in k
    k = k.replace(sig, "%pg: buffer, %ple: buffer, %lv_info: buffer, %scales: buffer, %o16: buffer) {", 1)
    m = re.search(r"%pg_view = buffer\.view %pg\[%zero\] : buffer -> view<\[%tokens\]x(\d+)xf32>", k)
    P = int(m.group(1))
    assert P == 256 and "workgroup_size(%c256, %c1, %c1)" in k, "g_ple_gate_rs_lv: one lane per PLE column"
    old = f"  view.store %r, %pg_view[%token, %lane] : f32, view<[%tokens]x{P}xf32>\n  }}\n  kernel.return\n}}\n"
    assert k.endswith(old), k[-200:]
    new = f"""  %rg_zf = scalar.constant 0.0 : f32
  %rg_a = scalar.absf %r : f32
  %rg_l = scalar.maxnumf %rg_a, %rg_zf : f32
  %maximum = kernel.workgroup.reduce<maxnumf> %rg_l : f32
{_expo(text)}  %rg_s = scalar.mulf %r, %scale : f32
  %rg_h = scalar.fptrunc %rg_s : f32 to f16
  %o16_view = buffer.view %o16[%zero] : buffer -> view<[%tokens]x{P}xf16>
  view.store %rg_h, %o16_view[%token, %lane] : f16, view<[%tokens]x{P}xf16>
{_SCALE_STORE.format(tok="%token")}{_DEAD_SCALES.format(tok="%token")}"""
    return ("// PLE_GATE_RS (e2b_opt.py): g_ple_gate_lv + g_row_scale_f16_live_lv of the gated row; the f32 row is not stored (bit-exact).\n"
            + k[:-len(old)] + new)


UNIT_SCALES = """// ATTN_O16 (e2b_opt.py): row scales (1, 1) per live row, (0, 0) per padding row, for an f16 operand stored unscaled.
kernel.def export("g_unit_scales_lv") @g_unit_scales_lv(%tokens: index) {
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %tpad = index.add %tokens, %c255 : index
  %wgs = index.div %tpad, %c256 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %info: buffer, %scales: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %wg = kernel.workgroup.id<x> : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %c256 = index.constant 256 : index
  %base = index.mul %wg, %c256 : index
  %row_v = index.add %base, %lane : index
  %ok = index.cmp ult, %row_v, %tokens : index
  scf.if %ok {
    %row = index.assume %row_v [lt(%row_v, %tokens)] : index
    %zero = index.constant 0 : offset
    %c0 = index.constant 0 : index
    %c1i = index.constant 1 : index
    %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
    %lw = view.load %iv[%row, 2] : view<[%tokens]x4xi32> -> i32
    %dz = scalar.constant 0 : i32
    %live = scalar.cmpi ne, %lw, %dz : i32
    %one = scalar.constant 1.0 : f32
    %zf = scalar.constant 0.0 : f32
    %s = scf.select %live, %one, %zf : f32
    %sv = buffer.view %scales[%zero] : buffer -> view<[%tokens]x2xf32>
    view.store %s, %sv[%row, %c0] : f32, view<[%tokens]x2xf32>
    view.store %s, %sv[%row, %c1i] : f32, view<[%tokens]x2xf32>
  }
  kernel.return
}
"""


def _o16_kernel(ktext):
    """<attention kernel>_o16: every store into %out goes to an f16 view (f32 fragments narrow on store; scalar / vector
    stores fptrunc first, round to nearest even like g_row_scale_f16's vector.fptrunc)."""
    m = re.match(r'kernel\.def (?:target\(@\w+\) )?export\("(\w+)"\) @(\w+)\(', ktext)
    name = m.group(1)
    nn = name[:-len("_rdna4")] + "_o16_rdna4" if name.endswith("_rdna4") else name + "_o16"
    k = ktext.replace(f'export("{name}") @{name}(', f'export("{nn}") @{nn}(', 1)
    views = re.findall(r"(?m)^\s*(%\w+) = buffer\.view %out\[(%\w+)\] : buffer -> view<([^>]*?)xf32((?:, %\w+)?)>$", k)
    assert views and len(re.findall(r"buffer\.view %out\[", k)) == len(views), name
    n = [0]
    for v, off, shape, lay in views:
        vt, nt = f"view<{shape}xf32{lay}>", f"view<{shape}xf16{lay}>"
        k = k.replace(f"{v} = buffer.view %out[{off}] : buffer -> {vt}", f"{v} = buffer.view %out[{off}] : buffer -> {nt}", 1)
        if off not in ("%origin", "%zero"):   # byte offset = element index * 4 -> * 2
            mm = re.search(rf"(?m)^(\s*){re.escape(off)} = index\.scale (%\w+), (%\w+) : index, offset -> offset$", k)
            assert mm and re.search(rf"(?m)^\s*{re.escape(mm.group(3))} = index\.constant 4 : offset$", k), (name, off)
            two = f"%o16_two{v[1:]}"
            k = k[:mm.start()] + f"{mm.group(1)}{two} = index.constant 2 : offset\n{mm.group(1)}{off} = index.scale {mm.group(2)}, {two} : index, offset -> offset" + k[mm.end():]
        vre = re.escape(v)
        k, nf = re.subn(rf"(?m)^(\s*vector\.fragment\.store<result> %\w+, {vre}\[[^\]]*\] shape \[[^\]]*\] : vector<8xf32>, ){re.escape(vt)}$", rf"\g<1>{nt}", k)

        def sst(mm):
            n[0] += 1
            h = f"%o16_h{n[0]}"
            return f"{mm.group(1)}{h} = scalar.fptrunc {mm.group(2)} : f32 to f16\n{mm.group(1)}view.store {h}, {v}[{mm.group(3)}] : f16, {nt}"
        k, ns = re.subn(rf"(?m)^(\s*)view\.store (%\w+), {vre}\[([^\]]*)\] : f32, {re.escape(vt)}$", sst, k)

        def vst(mm):
            n[0] += 1
            h = f"%o16_h{n[0]}"
            return (f"{mm.group(1)}{h} = vector.fptrunc {mm.group(2)} : vector<{mm.group(4)}xf32> to vector<{mm.group(4)}xf16>\n"
                    f"{mm.group(1)}vector.store {h}, {v}[{mm.group(3)}] : vector<{mm.group(4)}xf16>, {nt}")
        k, nv = re.subn(rf"(?m)^(\s*)vector\.store (%\w+), {vre}\[([^\]]*)\] : vector<(\d+)xf32>, {re.escape(vt)}$", vst, k)
        assert nf + ns + nv > 0, (name, v)
        assert not [ln for ln in k.split("\n") if f"{v}[" in ln and (vt in ln or "view.load" in ln or "vector.load" in ln)], (name, v)
    return f"// ATTN_O16 (e2b_opt.py): {name} storing o as f16 (unit row scale; see g_unit_scales_lv).\n" + k


_RS_LAUNCH = r"kernel\.launch @g_row_scale_f16_live_lv\[%t\]\(%t, %info, (%\w+), {buf}, {s}, {h16}\) : \[index\]\(index, buffer, index, buffer, buffer, buffer\)$"


def _rs_block(lines, j, buf, s, h16):
    """lines[j] opens `scf.if %mm {{ g_row_scale_f16_live_lv(buf -> s, h16) }} [else {{ ... }}]`: (width var, end) or None."""
    if j >= len(lines) or lines[j].strip() != "scf.if %mm {":
        return None
    m = re.match(_RS_LAUNCH.format(buf=re.escape(buf), s=re.escape(s), h16=re.escape(h16)), lines[j + 1].strip())
    if not m:
        return None
    els, end = _if_block(lines, j)
    if (els if els is not None else end) != j + 2:
        return None
    return m.group(1), end


def _gemm_skip(lines, j, end, launch=None):
    """Replace the row-scale block lines[j..end] by `scf.if %gemm { [launch] } else { <block> }`."""
    ind = re.match(r"\s*", lines[j]).group(0)
    new = [f"{ind}scf.if %gemm {{"] + ([f"{ind}  {launch}"] if launch else []) + [f"{ind}}} else {{"]
    new += ["  " + ln for ln in lines[j:end + 1]] + [f"{ind}}}"]
    lines[j:end + 1] = new


def _skip_comments(lines, j):
    while j < len(lines) and lines[j].strip().startswith("//"):
        j += 1
    return j


def prefill_rs_fuse(text, cfg):
    sw = {"ATTN_O16": on("ATTN_O16"), "NORM_S_RS": on("NORM_S_RS"), "POST_ADD_RS": on("POST_ADD_RS"), "PLE_GATE_RS": on("PLE_GATE_RS")}
    if sw["ATTN_O16"] and (not cfg.get("v_norm") or cfg.get("attn_gate") or cfg.get("attn_sinks")):
        print("e2b_opt prefill_rs_fuse: ATTN_O16 needs RMS-normed V and no output gate (|o| < 8192), skipped")
        sw["ATTN_O16"] = False
    if not any(sw.values()):
        return text
    H = cfg["hidden"]
    post_eps = cfg.get("post_norm_eps", cfg.get("rms_eps", 1e-6))
    a, b = _adv_span(text)
    lines = text[a:b].split("\n")
    cnt = {s: 0 for s in sw}
    o16k = set()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s != "scf.if %gemm {":
            i += 1
            continue
        els, end = _if_block(lines, i)
        then = [ln.strip() for ln in lines[i + 1:(els if els is not None else end)]]
        j = _skip_comments(lines, end + 1)
        # ATTN_O16: `scf.if %gemm { flash2 / partial / listed split + combine -> %o } else { ... }` then row_scale(%o)
        if sw["ATTN_O16"] and then and all(re.match(r"kernel\.launch @(g_attention_flash2\w*|g16d\d+_attention_(split|combine)_listed)\[", t) for t in then):
            rs = _rs_block(lines, j, "%o", "%s_o", "%o16")
            writers = [k for k in range(i + 1, els) if re.search(r", %o\) : ", lines[k])]
            if rs and writers and _dead_after(lines, rs[1] + 1, "%o", lambda t: bool(re.search(r"attention\w*\[.*, %o\) : ", t))):
                for k in writers:
                    mk = re.search(r"kernel\.launch @(\w+)\[", lines[k])
                    assert mk.group(1).startswith("g_attention_flash2") or mk.group(1).endswith("_combine_listed"), lines[k]
                    o16k.add(mk.group(1))
                    lines[k] = lines[k].replace(f"@{mk.group(1)}[", f"@{mk.group(1)}_o16[", 1).replace(", %o) : ", ", %o16) : ", 1)
                _gemm_skip(lines, j, rs[1], "kernel.launch @g_unit_scales_lv[%t](%t, %info, %s_o) : [index](index, buffer, buffer)")
                cnt["ATTN_O16"] += 1
            i = end + 1
            continue
        if len(then) != 1:
            i += 1
            continue
        # NORM_S_RS: layer-end norm writing %h, then the next layer's row scale of %h
        m = re.match(r"kernel\.launch @g_post_add_norm_s_lv\[%t\]\(%t, %y, (%\w+), %x, (%\w+), %h, (%\w+), %info\) : ", then[0])
        if sw["NORM_S_RS"] and m:
            rs = _rs_block(lines, j, "%h", "%s_h", "%h16")
            if rs and rs[0] == "%nH" and _dead_after(lines, rs[1] + 1, "%h", lambda t: None if "_noh" in t else (True if re.match(r"kernel\.launch @g_post_add_norm", t) else False)):
                ind = re.match(r"\s*", lines[i + 1]).group(0)
                lines[i + 1] = (f"{ind}kernel.launch @g_post_add_norm_s_rs_noh_lv[%t](%t, %y, {m.group(1)}, %x, {m.group(2)}, {m.group(3)}, %info, %s_h, %h16) : "
                                f"[index](index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, view<1xf32>, buffer, buffer, buffer)")
                _gemm_skip(lines, j, rs[1])
                cnt["NORM_S_RS"] += 1
        # POST_ADD_RS: post-FFN residual add, then the PLE inp_gate GEMM's row scale of %x
        m = re.match(r"kernel\.launch @g_post_add_lv\[%t\]\(%t, %y, (%\w+), %x, %info\) : ", then[0])
        if sw["POST_ADD_RS"] and m:
            rs = _rs_block(lines, j, "%x", "%s_h", "%h16")
            if rs and rs[0] == "%nH":
                ind = re.match(r"\s*", lines[i + 1]).group(0)
                lines[i + 1] = (f"{ind}kernel.launch @g_post_add_rs_lv[%t](%t, %y, {m.group(1)}, %x, %info, %s_h, %h16) : "
                                f"[index](index, buffer, view<{H}xf32>, buffer, buffer, buffer, buffer)")
                _gemm_skip(lines, j, rs[1])
                cnt["POST_ADD_RS"] += 1
        # PLE_GATE_RS: gelu gate of the inp_gate GEMM output, then the proj GEMM's row scale of %pg
        m = re.match(r"kernel\.launch @g_ple_gate_lv\[%t\]\(%t, (%\w+), %pg, %ple, %info\) : ", then[0])
        if sw["PLE_GATE_RS"] and m:
            rs = _rs_block(lines, j, "%pg", "%s_o", "%o16")
            if rs and _dead_after(lines, rs[1] + 1, "%pg", lambda t: bool(re.match(r"kernel\.launch @g_gemm_f32_store\w*\[.*, %pg\)$", t.split(" : ")[0]))):
                ind = re.match(r"\s*", lines[i + 1]).group(0)
                lines[i + 1] = (f"{ind}kernel.launch @g_ple_gate_rs_lv[%t](%t, {m.group(1)}, %pg, %ple, %info, %s_o, %o16) : "
                                f"[index](index, index, buffer, buffer, buffer, buffer, buffer)")
                _gemm_skip(lines, j, rs[1])
                cnt["PLE_GATE_RS"] += 1
        i += 1
    text = text[:a] + "\n".join(lines) + text[b:]
    ks = []
    if cnt["ATTN_O16"]:
        for kn in sorted(o16k):   # the gfx12 twin K_rdna4 (dual_target.py) becomes K_o16_rdna4
            ks.append(_o16_kernel(_kernel_text_any(text, kn)))
            if _kernel_exists(text, kn + "_rdna4"):
                ks.append(_o16_kernel(_kernel_text_any(text, kn + "_rdna4")))
        ks.append(UNIT_SCALES)
    if cnt["NORM_S_RS"]:
        ks.append(_norm_s_rs_kernel(text, H))
    if cnt["POST_ADD_RS"]:
        ks.append(_post_add_rs_kernel(text, H, post_eps))
    if cnt["PLE_GATE_RS"]:
        ks.append(_ple_gate_rs_kernel(text))
    if ks:
        text = _insert_kernels(text, [k + "\n" for k in ks])
    print(f"e2b_opt prefill_rs_fuse: {cnt}, o16 kernels {sorted(o16k)}")
    return text


def _kernel_exists(text, name):
    return re.search(r'(?m)^kernel\.def (?:target\(@\w+\) )?export\("' + name + r'"\)', text) is not None


def _kernel_text_any(text, name):
    m = re.search(r'(?m)^kernel\.def (?:target\(@\w+\) )?export\("' + name + r'"\)', text)
    assert m, name
    b = text.index("\n  kernel.return\n}\n", m.start()) + len("\n  kernel.return\n}\n")
    return text[m.start():b]
