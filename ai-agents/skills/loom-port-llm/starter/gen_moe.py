"""MoE FFN kernels, wired by gen_llm.py from cfg["moe"] (inspect_gguf.py): a router (gating 1: softmax, Qwen3 /
Qwen3.5 MoE; gating 2: sigmoid with an optional selection bias, flint / LFM2-MoE; gating 3: llama.cpp's SOFTMAX_WEIGHT,
the top-k of the logits plus the router's own bias, weighted by a softmax over the k picked logits, gpt-oss), top-k weights
(normalized or not),
per-assignment expert matvecs (assignment a = token * KU + slot), weighted combine, and the prefill path (tokens
bucketed by expert into 64-row tiles, grouped WMMA GEMMs). Shared experts are the starter's dense FFN (gen_llm.py);
a Qwen-style shared-expert gate (sigmoid(h . w) per token) scales them inside the combine.

g_moe_route        h[t] -> ids[t, KU] (i32), wts[t, KU] (f32)   (g_moe_route_tr: the same for prefill epochs)
g_moe_gu_<fmt>     act[a, FE] = silu(Wg[e] h[t]) * (Wu[e] h[t])     (e = ids[a], t = a / KU)
g_moe_dn_<fmt>     ys[a, H]  = Wd[e] act[a]
g_moe_shared_gate  sg[t]     = sigmoid(h[t] . w)                    (Qwen shared-expert gate; optional)
g_moe_combine      y[t, H]   = sg[t] * y[t, :] + sum_k wts[t, k] ys[t*KU + k, :]   (y: the shared experts' output)
"""
import os
import re
FMT = {"q4_0": 18, "q4_k": 144, "q5_k": 176, "q6_k": 210, "q8_0": 34, "q5_0": 22, "mxfp4": 17}
ROUTE_TR = int(__import__("os").environ.get("ROUTE_TR", "0"))   # router tokens per workgroup (0: largest of 1/2/4/8 whose LDS fits 48 KiB)
SB = {"q4_0": 32, "q4_k": 256, "q5_k": 256, "q6_k": 256, "q8_0": 32, "q5_0": 32, "mxfp4": 32}
GATE_NAME = {1: "softmax(logits)", 2: "sigmoid(logit)", 3: "logit"}   # llama.cpp's expert_gating_func values
# gating 3 (SOFTMAX_WEIGHT): `bias` is the router's own bias (ffn_gate_inp.bias, added to the logits before the top-k)
# and the k weights are a softmax over the k picked logits.
# Expert activations (cfg moe.act): "silu" (silu(g) * u), "swiglu_oai" (gpt-oss: x = min(g, limit),
# y = clamp(u, -limit, limit), x * sigmoid(alpha x) * (y + 1); llama.cpp ggml_swiglu_oai).


def act_scalar(act, g, u, out, pre):
    """Loom lines computing %out = act(%g, %u) on f32 scalars (act: None/"silu" or ("swiglu_oai", alpha, limit))."""
    if not act or act == "silu":
        return f"""    %{pre}silu = scalar.siluf<afn> {g} : f32
    %{out} = scalar.mulf %{pre}silu, {u} : f32"""
    _, alpha, limit = act
    return f"""    %{pre}lim = scalar.constant {float(limit)!r} : f32
    %{pre}nlim = scalar.constant {-float(limit)!r} : f32
    %{pre}alpha = scalar.constant {float(alpha)!r} : f32
    %{pre}one = scalar.constant 1.0 : f32
    %{pre}x = scalar.minnumf {g}, %{pre}lim : f32
    %{pre}y0 = scalar.minnumf {u}, %{pre}lim : f32
    %{pre}y = scalar.maxnumf %{pre}y0, %{pre}nlim : f32
    %{pre}ax = scalar.mulf %{pre}x, %{pre}alpha : f32
    %{pre}sg = scalar.logisticf<afn> %{pre}ax : f32
    %{pre}glu = scalar.mulf %{pre}x, %{pre}sg : f32
    %{pre}y1 = scalar.addf %{pre}y, %{pre}one : f32
    %{out} = scalar.mulf %{pre}glu, %{pre}y1 : f32"""


def act_vector(act, g, u, out, pre, n=8):
    """The same on vector<nxf32> values (the grouped GEMM epilogue)."""
    if not act or act == "silu":
        return f"""  %{pre}sg = vector.siluf<afn> {g} : vector<{n}xf32>
  %{out} = vector.mulf %{pre}sg, {u} : vector<{n}xf32>"""
    _, alpha, limit = act
    return f"""  %{pre}lim = vector.splatf {float(limit)!r} : vector<{n}xf32>
  %{pre}nlim = vector.splatf {-float(limit)!r} : vector<{n}xf32>
  %{pre}alpha = vector.splatf {float(alpha)!r} : vector<{n}xf32>
  %{pre}one = vector.splatf 1.0 : vector<{n}xf32>
  %{pre}x = vector.minnumf {g}, %{pre}lim : vector<{n}xf32>
  %{pre}y0 = vector.minnumf {u}, %{pre}lim : vector<{n}xf32>
  %{pre}y = vector.maxnumf %{pre}y0, %{pre}nlim : vector<{n}xf32>
  %{pre}ax = vector.mulf %{pre}x, %{pre}alpha : vector<{n}xf32>
  %{pre}sgm = vector.logisticf<afn> %{pre}ax : vector<{n}xf32>
  %{pre}glu = vector.mulf %{pre}x, %{pre}sgm : vector<{n}xf32>
  %{pre}y1 = vector.addf %{pre}y, %{pre}one : vector<{n}xf32>
  %{out} = vector.mulf %{pre}glu, %{pre}y1 : vector<{n}xf32>"""


def row_bytes(fmt, k):
    return k // SB[fmt] * FMT[fmt]


def _rep1(text, a, b):
    assert text.count(a) == 1, (a, text.count(a))
    return text.replace(a, b)


def _softmax_weight_decode(text):
    """g_moe_route for gating 3 from the sigmoid router's text: the score is the logit (+ the router bias), and the
    winners' weights are a softmax over their scores (workgroup max and sum after the top-k rounds)."""
    text = _rep1(text, "%prob_v = scalar.logisticf<afn> %lgt : f32", "%prob_v = scalar.addf %lgt, %zero_f : f32")
    text = _rep1(text, "scf.yield %prob_v, %score_v : f32, f32", "scf.yield %score_v, %score_v : f32, f32")
    text = _rep1(text, "of sigmoid(logit)", "of logit")
    text = _rep1(text, "  %wsum = scalar.constant 1.0 : f32\n", """  %sel_none = scalar.constant 0 : i32
  %sel = scalar.cmpi sge, %my_k, %sel_none : i32
  %sel_l = scf.select %sel, %my_w, %removed : f32
  %sel_max = kernel.workgroup.reduce<maxnumf> %sel_l : f32
  %sel_sh = scalar.subf %my_w, %sel_max : f32
  %sel_e0 = scalar.expf<afn> %sel_sh : f32
  %sel_e = scf.select %sel, %sel_e0, %zero_f : f32
  %wsum = kernel.workgroup.reduce<addf> %sel_e : f32
""")
    return _rep1(text, "    %wn = scalar.divf %my_w, %wsum : f32", "    %wn = scalar.divf %sel_e, %wsum : f32")


def _softmax_weight_prefill(text, KU):
    """g_moe_route_tr for gating 3 from the sigmoid router's text: score = logit (+ router bias), and the weights a
    softmax over the KU picked scores (round 0 holds the largest)."""
    text, n = re.subn(r"%pr(\d+) = scalar\.logisticf<afn> %lgt\1 : f32", r"%pr\1 = scalar.addf %lgt\1, %zero_f : f32", text)
    assert n, "gating 3: no router probabilities found"
    text, n = re.subn(r"(%m\d+_\d+ = scf\.select %w\d+_)(\d+), %pr\2,", r"\1\2, %sv\2,", text)
    assert n, "gating 3: no winner weights found"
    text = _rep1(text, "of sigmoid(logit)", "of logit")
    soft = "".join(f"""    %wsh{k} = scalar.subf %wp{k}, %wp0 : f32
    %wex{k} = scalar.expf<afn> %wsh{k} : f32
""" + (f"    %wes{k} = scalar.addf %wes{k - 1}, %wex{k} : f32\n" if k else "    %wes0 = scalar.addf %wex0, %zero_f : f32\n") for k in range(KU))
    text = _rep1(text, "    %wsum = scalar.constant 1.0 : f32\n", soft + f"    %wsum = scalar.addf %wes{KU - 1}, %zero_f : f32\n")
    for k in range(KU):
        text = _rep1(text, f"      %wn{k} = scalar.divf %wp{k}, %wsum : f32", f"      %wn{k} = scalar.divf %wex{k}, %wsum : f32")
    return text


def scaled(v, ind, scale):
    """llama.cpp's expert_weights_scale after the normalization (laguna: 2.5): %{v}s = %{v} * scale (empty at 1)."""
    return "" if scale == 1.0 else f"\n{ind}%{v}_k = scalar.constant {float(scale)!r} : f32\n{ind}%{v}s = scalar.mulf %{v}, %{v}_k : f32"


def route_decode(H, E, KU, gating, norm, bias, wty="f32", scale=1.0):
    """Decode-shaped epochs (t < 64): one workgroup per token. Router logits (f32 or bf16 weights) into LDS, then a
    parallel top-k: one thread per expert, KU rounds of workgroup max/min-index reductions (flint_router_topk pattern).
    Each lane reads 32-value chunks: few, wide loads in flight, which suits one latency-bound workgroup."""
    HG = H // 32
    assert E % 8 == 0 and E <= 256 and KU <= 8
    EPW = E // 8
    load = (f"""      %wraw = vector.load %w_view[%e, %bg, %c0] : view<{E}x{HG}x32xbf16> -> vector<32xbf16>
      %wv = vector.extf %wraw : vector<32xbf16> to vector<32xf32>""" if wty == "bf16" else
            f"""      %wv = vector.load %w_view[%e, %bg, %c0] : view<{E}x{HG}x32xf32> -> vector<32xf32>""")
    assert gating in (1, 2, 3) and not (gating == 1 and bias), f"expert gating {gating} (bias {bias}): 1 softmax, 2 sigmoid, 3 softmax of the picked"
    prob = "scalar.logisticf<afn> %lgt : f32" if gating == 2 else "scalar.addf %lgt, %zero_f : f32"
    score = "scalar.addf %prob, %bias_v : f32" if bias else "scalar.addf %prob, %zero_f : f32"
    bias_load = f"""    %b_view = buffer.view %b[%zero] : buffer -> view<{E}xf32>
    %bias_v = view.load %b_view[%be] : view<{E}xf32> -> f32""" if bias else ""
    if gating == 3:   # the biased logit is both the selection score and the weight's logit
        return _softmax_weight_decode(route_decode(H, E, KU, 2, False, bias, wty))
    norm_text = f"""  %min_sum = scalar.constant 6.103515625e-05 : f32
  %wsum = scalar.maxnumf %total, %min_sum : f32""" if norm else "  %wsum = scalar.constant 1.0 : f32"
    # softmax: thread e holds logit e (out of range: -3e38); probabilities over all E experts (workgroup max and
    # sum), and the top-k picks on them, as llama.cpp does
    pn, sn = ("%prob", "%score0") if gating == 2 else ("%prob_r", "%raw")
    softmax = "" if gating == 2 else """  %lmax = kernel.workgroup.reduce<maxnumf> %raw : f32
  %lsh = scalar.subf %raw, %lmax : f32
  %lex = scalar.expf<afn> %lsh : f32
  %lex_in = scf.select %in_range, %lex, %zero_f : f32
  %lden = kernel.workgroup.reduce<addf> %lex_in : f32
  %prob = scalar.divf %lex_in, %lden : f32
  %score0 = scf.select %in_range, %prob, %removed : f32
"""
    U = int(os.environ.get("MOE_ROUTE_U", "4"))   # experts per wave scored together: U independent weight loads in flight
    assert EPW % U == 0
    loads = "\n".join(load.replace("%wv", f"%wv{u}").replace("%wraw", f"%wraw{u}").replace("%e,", f"%ex{u},") for u in range(U))
    rloop = f"""  %cU = index.constant {U} : index
  scf.for %j = [%c0 to %cEPW step %cU] {{
    %e_raw = index.add %e0, %j : index
""" + "".join(f"""    %ex{u}_raw = index.add %e_raw, %c{u} : index
    %ex{u} = index.assume %ex{u}_raw [range(%ex{u}_raw, 0, {E - 1})] : index
""" for u in range(U)) + f"""    {", ".join(f"%part{u}" for u in range(U))} = scf.for %g = [%lane to %cHG step %c32]({", ".join(f"%acc{u} = %zero_f : f32" for u in range(U))}) -> ({", ".join("f32" for _ in range(U))}) {{
      %bg = index.assume %g [range(%g, 0, {HG - 1})] : index
      %xv = vector.load %x_view[%token, %bg, %c0] : view<[%tokens]x{HG}x32xf32> -> vector<32xf32>
""" + loads + "\n" + "".join(f"""      %d{u} = vector.dotf<reassoc|contract> %wv{u}, %xv, %zero_f : vector<32xf32>, vector<32xf32>, f32
      %nx{u} = scalar.addf %acc{u}, %d{u} : f32
""" for u in range(U)) + f"""      scf.yield {", ".join(f"%nx{u}" for u in range(U))} : {", ".join("f32" for _ in range(U))}
    }}
""" + "".join(f"""    %logit{u} = kernel.subgroup.reduce<addf> %part{u} : f32
""" for u in range(U)) + """    scf.if %first {
""" + "".join(f"""      view.store %logit{u}, %lg_view[%ex{u}] : f32, view<{E}xf32>
""" for u in range(U)) + """    }
  }
"""
    return f"""
// Router: wave w scores experts w*{EPW}..; then thread e holds expert e and {KU} rounds of
// workgroup reductions pick the top {KU} (ties: lowest index) of {GATE_NAME[gating]}{' + bias' if bias else ''}.
kernel.def export("g_moe_route") @g_moe_route(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %x: buffer, %w: buffer, %b: buffer, %ids: buffer, %wts: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
{"".join(f"  %c{u} = index.constant {u} : index" + chr(10) for u in range(2, U))}  %cHG = index.constant {HG} : index
  %cE = index.constant {E} : index
  %zero_f = scalar.constant 0.0 : f32
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
  %w_view = buffer.view %w[%zero] : buffer -> view<{E}x{HG}x32x{wty}>
  %lg_bytes = index.constant {E * 4} : offset
  %lg = buffer.alloca<workgroup> align(16) %lg_bytes : buffer
  %lg_view = buffer.view %lg[%zero] : buffer -> view<{E}xf32>
  %first = index.cmp eq, %lane, %c0 : index
  %cEPW = index.constant {EPW} : index
  %e0 = index.mul %wave, %cEPW : index
{rloop}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %t0 = kernel.workitem.id<x> : index
  %tb = index.assume %t0 [range(%t0, 0, 255)] : index
  %in_range = index.cmp ult, %tb, %cE : index
  %removed = scalar.constant -3.0e38 : f32
  {pn}, {sn} = scf.if %in_range -> (f32, f32) {{
    %be = index.assume %tb [range(%tb, 0, {E - 1})] : index
    %lgt = view.load %lg_view[%be] : view<{E}xf32> -> f32
    %prob_v = {prob.replace('%lgt', '%lgt')}
{bias_load.replace('%prob', '%prob_v')}
    %score_v = {score.replace('%prob', '%prob_v')}
    scf.yield %prob_v, %score_v : f32, f32
  }} else {{
    scf.yield %zero_f, %removed : f32, f32
  }}
{softmax}  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]x{KU}xi32>
  %wts_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>
  %t32 = index.cast %tb : index to i32
  %big_id = scalar.constant 1000000 : i32
  %cKU = index.constant {KU} : index
  %minus1 = scalar.constant -1 : i32
  %rest, %total, %my_w, %my_k = scf.for %round = [%c0 to %cKU step %c1](%sc = %score0 : f32, %sum = %zero_f : f32, %mw = %zero_f : f32, %mk = %minus1 : i32) -> (f32, f32, f32, i32) {{
    %best = kernel.workgroup.reduce<maxnumf> %sc : f32
    %is_best = scalar.cmpf oeq, %sc, %best : f32
    %cand = scf.select %is_best, %t32, %big_id : i32
    %winner = kernel.workgroup.reduce<minsi> %cand : i32
    %won = scalar.cmpi eq, %winner, %t32 : i32
    %br = index.assume %round [range(%round, 0, {KU - 1})] : index
    scf.if %won {{
      view.store %t32, %ids_view[%token, %br] : i32, view<[%tokens]x{KU}xi32>
    }}
    %mine = scf.select %won, %prob, %zero_f : f32
    %wp = kernel.workgroup.reduce<addf> %mine : f32
    %round32 = index.cast %br : index to i32
    %next_mw = scf.select %won, %prob, %mw : f32
    %next_mk = scf.select %won, %round32, %mk : i32
    %next_sc = scf.select %won, %removed, %sc : f32
    %next_sum = scalar.addf %sum, %wp : f32
    scf.yield %next_sc, %next_sum, %next_mw, %next_mk : f32, f32, f32, i32
  }}
{norm_text}
  // The winner thread of each round keeps its prob in registers and writes the normalized weight
  // itself: reading back other threads' global stores raced through the per-WGP cache when
  // neighboring tokens' workgroups share a cache line (prefill outputs varied run to run).
  %c0_i32r = scalar.constant 0 : i32
  %writer = scalar.cmpi sge, %my_k, %c0_i32r : i32
  scf.if %writer {{
    %kb = scalar.assume %my_k [range(%my_k, 0, {KU - 1})] : i32
    %bk = index.cast %kb : i32 to index
    %wn = scalar.divf %my_w, %wsum : f32{scaled("wn", "    ", scale)}
    view.store %wn{"s" if scale != 1.0 else ""}, %wts_view[%token, %bk] : f32, view<[%tokens]x{KU}xf32>
  }}
  kernel.return
}}
"""


def route_prefill(H, E, KU, gating, norm, bias, wty="f32", scale=1.0):
    """g_moe_route_tr, for prefill epochs (t >= 64; decode keeps g_moe_route: one token per workgroup, wide loads in
    flight, was 34 % faster per decode step). Router logits (f32 or bf16 weights) into LDS, then the top-k per token.
    Logits: TR tokens per workgroup, their h rows staged in LDS; lane l reads the 4-value chunks l, l+32, ... of each
    128-value block, so a wave's weight load is 512 contiguous bytes and its LDS reads are conflict-free (the earlier
    32-value chunk per lane cost 4.4 ms per 2048-token layer on Flint, now 0.96 ms).
    Top-k: wave r takes token r, lane l holds experts l, l+32, ...: KU rounds of subgroup max / min-index reductions
    (ties: lowest index), no workgroup barriers. The winners' weights stay in registers (see README: a global
    write/read-back of them raced)."""
    HG = H // 32
    assert E % 8 == 0 and E <= 256 and KU <= 8 and H % 32 == 0
    assert gating in (1, 2, 3) and not (gating == 1 and bias), f"expert gating {gating} (bias {bias}): 1 softmax, 2 sigmoid, 3 softmax of the picked"
    if gating == 3:
        return _softmax_weight_prefill(route_prefill(H, E, KU, 2, False, bias, wty), KU)
    EPW = E // 8
    TR = ROUTE_TR or max(t for t in (1, 2, 4, 8) if t * (H + E) * 4 <= 48 * 1024)
    prob = "scalar.logisticf<afn> %lgt : f32" if gating == 2 else "scalar.addf %lgt, %zero_f : f32"
    score = "scalar.addf %prob_v, %bias_v : f32" if bias else "scalar.addf %prob_v, %zero_f : f32"
    bias_load = f"""    %b_view = buffer.view %b[%zero] : buffer -> view<{E}xf32>
    %bias_v = view.load %b_view[%be] : view<{E}xf32> -> f32
""" if bias else ""
    norm_text = f"""    %min_sum = scalar.constant 6.103515625e-05 : f32
    %wsum = scalar.maxnumf %total, %min_sum : f32""" if norm else "    %wsum = scalar.constant 1.0 : f32"
    acc_in = ", ".join(f"%a{r} = %zero_f : f32" for r in range(TR))
    acc_ty = ", ".join(["f32"] * TR)
    acc_out = ", ".join(f"%p{r}" for r in range(TR))
    HB = H // 128
    wl = (f"""      %wraw = vector.load %w4_view[%e, %bb, %lane, %c0] : view<{E}x{HB}x32x4xbf16> -> vector<4xbf16>
      %wv = vector.extf %wraw : vector<4xbf16> to vector<4xf32>""" if wty == "bf16" else
          f"""      %wv = vector.load %w4_view[%e, %bb, %lane, %c0] : view<{E}x{HB}x32x4xf32> -> vector<4xf32>""")
    dots = "".join(f"""      %xv{r} = vector.load %xs4_view[{r}, %bb, %lane, %c0] : view<{TR}x{HB}x32x4xf32> -> vector<4xf32>
      %d{r} = vector.dotf<reassoc|contract> %wv, %xv{r}, %zero_f : vector<4xf32>, vector<4xf32>, f32
      %n{r} = scalar.addf %a{r}, %d{r} : f32
""" for r in range(TR))
    W4 = f"view<{E}x{HB}x32x4x{wty}>"
    X4 = f"view<{TR}x{HB}x32x4xf32>"
    if H % 128:   # a partial last 128-value block (gpt-oss: 2880): chunk c = 32 bq + lane; lanes past the row's chunks add 0
        HC, HB = H // 4, -(-H // 128)
        W4, X4 = f"view<{E}x{HC}x4x{wty}>", f"view<{TR}x{HC}x4xf32>"
        chunk = f"""      %cv = index.madd %bq, %c32, %lane : index
      %cHC = index.constant {HC} : index
      %c_in = index.cmp ult, %cv, %cHC : index
      %c_c = scf.select %c_in, %cv, %c0 : index
      %bc = index.assume %c_c [range(%c_c, 0, {HC - 1})] : index
      %zero4w = vector.splatf 0.0 : vector<4xf32>
"""
        wl = chunk + (f"""      %wraw = vector.load %w4_view[%e, %bc, %c0] : {W4} -> vector<4xbf16>
      %wv0 = vector.extf %wraw : vector<4xbf16> to vector<4xf32>""" if wty == "bf16" else
                      f"""      %wv0 = vector.load %w4_view[%e, %bc, %c0] : {W4} -> vector<4xf32>""") + """
      %wv = scf.select %c_in, %wv0, %zero4w : vector<4xf32>"""
        dots = "".join(f"""      %xv{r} = vector.load %xs4_view[{r}, %bc, %c0] : {X4} -> vector<4xf32>
      %d{r} = vector.dotf<reassoc|contract> %wv, %xv{r}, %zero_f : vector<4xf32>, vector<4xf32>, f32
      %n{r} = scalar.addf %a{r}, %d{r} : f32
""" for r in range(TR))
    nxt = ", ".join(f"%n{r}" for r in range(TR))
    stores = "".join(f"""    %logit{r} = kernel.subgroup.reduce<addf> %p{r} : f32
    scf.if %first {{
      view.store %logit{r}, %lg_view[{r}, %e] : f32, view<{TR}x{E}xf32>
    }}
""" for r in range(TR))

    # Phase 2: wave r (< TR) takes token r; lane l holds experts l, l+32, ...: KU rounds of subgroup
    # reductions (max score, then the lowest expert id at that score) instead of workgroup reductions.
    EPL = (E + 31) // 32
    T2 = [f"""  %c0_i32r = scalar.constant 0 : i32
  %removed = scalar.constant -3.0e38 : f32
  %big_id = scalar.constant 1000000 : i32
  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]x{KU}xi32>
  %wts_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>
  %wave_tok = index.cmp ult, %wave, %cTR : index
  scf.if %wave_tok {{
    %r = index.assume %wave [range(%wave, 0, {TR - 1})] : index
    %tok_value = index.add %token0, %r : index
    %tok_live = index.cmp ult, %tok_value, %tokens : index
    %tok_c = scf.select %tok_live, %tok_value, %c0 : index
    %token = index.assume %tok_c [lt(%tok_c, %tokens)] : index
    %store_lane = scalar.andi %first, %tok_live : i1
"""]
    load_lines = lambda i: f"""    %ce{i} = index.constant {32 * i} : index
    %e{i}_v = index.add %lane, %ce{i} : index
    %e{i}_in = index.cmp ult, %e{i}_v, %cE : index
    %e{i}_c = scf.select %e{i}_in, %e{i}_v, %c0 : index
    %be{i} = index.assume %e{i}_c [range(%e{i}_c, 0, {E - 1})] : index
    %id{i} = index.cast %e{i}_v : index to i32
    %lgt{i} = view.load %lg_view[%r, %be{i}] : view<{TR}x{E}xf32> -> f32
"""
    if gating == 1:   # softmax over the token's E logits (subgroup max and sum; lane l holds experts l, l+32, ...)
        for i in range(EPL):
            T2.append(load_lines(i) + f"    %lm{i} = scf.select %e{i}_in, %lgt{i}, %removed : f32\n"
                      + (f"    %lmx{i} = scalar.maxnumf %lmx{i - 1}, %lm{i} : f32\n" if i else "    %lmx0 = scalar.addf %lm0, %zero_f : f32\n"))
        T2.append(f"    %smax = kernel.subgroup.reduce<maxnumf> %lmx{EPL - 1} : f32\n")
        for i in range(EPL):
            T2.append(f"""    %lsh{i} = scalar.subf %lm{i}, %smax : f32
    %lex{i} = scalar.expf<afn> %lsh{i} : f32
    %lexm{i} = scf.select %e{i}_in, %lex{i}, %zero_f : f32
""" + (f"    %lsum{i} = scalar.addf %lsum{i - 1}, %lexm{i} : f32\n" if i else "    %lsum0 = scalar.addf %lexm0, %zero_f : f32\n"))
        T2.append(f"    %sden = kernel.subgroup.reduce<addf> %lsum{EPL - 1} : f32\n")
        for i in range(EPL):
            T2.append(f"""    %pr{i} = scalar.divf %lexm{i}, %sden : f32
    %s{i}_0 = scf.select %e{i}_in, %pr{i}, %removed : f32
""")
    for i in range(EPL if gating == 2 else 0):
        T2.append(load_lines(i) + f"""    %pr{i} = {prob.replace('%lgt', f'%lgt{i}')}
""" + (f"""    %b_view{i} = buffer.view %b[%zero] : buffer -> view<{E}xf32>
    %bias{i} = view.load %b_view{i}[%be{i}] : view<{E}xf32> -> f32
    %sv{i} = scalar.addf %pr{i}, %bias{i} : f32
""" if bias else f"""    %sv{i} = scalar.addf %pr{i}, %zero_f : f32
""") + f"""    %s{i}_0 = scf.select %e{i}_in, %sv{i}, %removed : f32
""")
    T2.append("    %sum_0 = scalar.addf %zero_f, %zero_f : f32\n")
    for k in range(KU):
        T2.append(f"    %lb{k}_0 = scalar.addf %s0_{k}, %zero_f : f32\n    %li{k}_0 = scalar.addi %id0, %c0_i32r : i32\n")
        for i in range(1, EPL):
            T2.append(f"""    %gt{k}_{i} = scalar.cmpf ogt, %s{i}_{k}, %lb{k}_{i - 1} : f32
    %lb{k}_{i} = scf.select %gt{k}_{i}, %s{i}_{k}, %lb{k}_{i - 1} : f32
    %li{k}_{i} = scf.select %gt{k}_{i}, %id{i}, %li{k}_{i - 1} : i32
""")
        L = EPL - 1
        T2.append(f"""    %best{k} = kernel.subgroup.reduce<maxnumf> %lb{k}_{L} : f32
    %isb{k} = scalar.cmpf oeq, %lb{k}_{L}, %best{k} : f32
    %cand{k} = scf.select %isb{k}, %li{k}_{L}, %big_id : i32
    %win{k} = kernel.subgroup.reduce<minsi> %cand{k} : i32
    %m{k}_0 = scalar.addf %zero_f, %zero_f : f32
""")
        for i in range(EPL):
            T2.append(f"""    %w{k}_{i} = scalar.cmpi eq, %id{i}, %win{k} : i32
    %m{k}_{i + 1} = scf.select %w{k}_{i}, %pr{i}, %m{k}_{i} : f32
    %s{i}_{k + 1} = scf.select %w{k}_{i}, %removed, %s{i}_{k} : f32
""")
        T2.append(f"""    %wp{k} = kernel.subgroup.reduce<addf> %m{k}_{EPL} : f32
    %sum_{k + 1} = scalar.addf %sum_{k}, %wp{k} : f32
    scf.if %store_lane {{
      view.store %win{k}, %ids_view[%token, {k}] : i32, view<[%tokens]x{KU}xi32>
    }}
""")
    T2.append(f"    %total = scalar.addf %sum_{KU}, %zero_f : f32\n" + norm_text.replace("    %", "    %") + "\n")
    T2.append(f"""    scf.if %store_lane {{
""" + "".join(f"""      %wn{k} = scalar.divf %wp{k}, %wsum : f32{scaled(f"wn{k}", "      ", scale)}
      view.store %wn{k}{"s" if scale != 1.0 else ""}, %wts_view[%token, {k}] : f32, view<[%tokens]x{KU}xf32>
""" for k in range(KU)) + """    }
  }
""")
    topk = "".join(T2)
    return f"""
// Router: TR={TR} tokens per workgroup, their h rows staged in LDS; wave w scores experts w*{EPW}.. for
// all {TR} tokens (one weight load serves {TR} tokens); then per token, thread e holds expert e and {KU}
// rounds of workgroup reductions pick the top {KU} (ties: lowest index) of {GATE_NAME[gating]}{' + bias' if bias else ''}.
kernel.def export("g_moe_route_tr") @g_moe_route_tr(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cTRm1 = index.constant {TR - 1} : index
  %cTR = index.constant {TR} : index
  %padded = index.add %tokens, %cTRm1 : index
  %groups = index.div %padded, %cTR : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %x: buffer, %w: buffer, %b: buffer, %ids: buffer, %wts: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %group_id = kernel.workgroup.id<x> : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %c256 = index.constant 256 : index
  %cHG = index.constant {HG} : index
  %cE = index.constant {E} : index
  %cTR = index.constant {TR} : index
  %zero_f = scalar.constant 0.0 : f32
  %token0 = index.mul %group_id, %cTR : index
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
  %xs_bytes = index.constant {TR * H * 4} : offset
  %xs = buffer.alloca<workgroup> align(16) %xs_bytes : buffer
  %xs_view = buffer.view %xs[%zero] : buffer -> view<{TR}x{HG}x32xf32>
  %xs4_view = buffer.view %xs[%zero] : buffer -> {X4}
  %w4_view = buffer.view %w[%zero] : buffer -> {W4}
  %cHB = index.constant {HB} : index
  %lg_bytes = index.constant {TR * E * 4} : offset
  %lg = buffer.alloca<workgroup> align(16) %lg_bytes : buffer
  %lg_view = buffer.view %lg[%zero] : buffer -> view<{TR}x{E}xf32>
  %tid0 = kernel.workitem.id<x> : index
  %tid = index.assume %tid0 [range(%tid0, 0, 255)] : index
  %cvec = index.constant {TR * HG} : index
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  scf.for %v = [%tid to %cvec step %c256] {{
    %r_value = index.div %v, %cHG : index
    %r = index.assume %r_value [range(%r_value, 0, {TR - 1})] : index
    %g_value = index.rem %v, %cHG : index
    %g = index.assume %g_value [range(%g_value, 0, {HG - 1})] : index
    %tok_value = index.add %token0, %r : index
    %tok_in = index.cmp ult, %tok_value, %tokens : index
    %tok_c = scf.select %tok_in, %tok_value, %c0 : index
    %tok = index.assume %tok_c [lt(%tok_c, %tokens)] : index
    %xg = vector.load %x_view[%tok, %g, %c0] : view<[%tokens]x{HG}x32xf32> -> vector<32xf32>
    %xsel = scf.select %tok_in, %xg, %zero32 : vector<32xf32>
    vector.store %xsel, %xs_view[%r, %g, %c0] : vector<32xf32>, view<{TR}x{HG}x32xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %first = index.cmp eq, %lane, %c0 : index
  %cEPW = index.constant {EPW} : index
  %e0 = index.mul %wave, %cEPW : index
  scf.for %j = [%c0 to %cEPW step %c1] {{
    %e_raw = index.add %e0, %j : index
    %e = index.assume %e_raw [range(%e_raw, 0, {E - 1})] : index
    {acc_out} = scf.for %bq = [%c0 to %cHB step %c1]({acc_in}) -> ({acc_ty}) {{
      %bb = index.assume %bq [range(%bq, 0, {HB - 1})] : index
{wl}
{dots}      scf.yield {nxt} : {acc_ty}
    }}
{stores}  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{topk}  kernel.return
}}
"""


def route_prefill_live(H, E, KU, gating, norm, bias, wty="f32", scale=1.0):
    """g_moe_route_tr_live: g_moe_route_tr given the epoch's %info; a workgroup whose tokens are all padding (info
    word 2 = 0; a 1026-token prompt at chunk 4096 runs as a 2048-row epoch) does nothing. g_moe_bucket takes live
    tokens only, so their ids / weights are never read."""
    text = route_prefill(H, E, KU, gating, norm, bias, wty, scale)
    text = text[text.index('kernel.def export("g_moe_route_tr")'):]
    TR = int(re.search(r"%cTR = index.constant (\d+) : index", text).group(1))
    def rep(a, b):
        nonlocal text
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    rep('export("g_moe_route_tr") @g_moe_route_tr(', 'export("g_moe_route_tr_live") @g_moe_route_tr_live(')
    rep("%ids: buffer, %wts: buffer) {", "%ids: buffer, %wts: buffer, %info: buffer) {")
    live = ["  %gl_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n  %gl_dead = scalar.constant 0 : i32\n"]
    for r in range(TR):
        live.append(f"""  %gl_c{r} = index.constant {r} : index
  %gl_t{r}v = index.add %token0, %gl_c{r} : index
  %gl_in{r} = index.cmp ult, %gl_t{r}v, %tokens : index
  %gl_t{r}c = scf.select %gl_in{r}, %gl_t{r}v, %c0 : index
  %gl_t{r} = index.assume %gl_t{r}c [lt(%gl_t{r}c, %tokens)] : index
  %gl_w{r} = view.load %gl_view[%gl_t{r}, 2] : view<[%tokens]x4xi32> -> i32
  %gl_l{r} = scalar.cmpi ne, %gl_w{r}, %gl_dead : i32
  %gl_a{r} = scalar.andi %gl_in{r}, %gl_l{r} : i1
""" + (f"  %gl_any{r} = scalar.ori %gl_any{r - 1}, %gl_a{r} : i1\n" if r else "  %gl_any0 = scalar.andi %gl_a0, %gl_a0 : i1\n"))
    live.append(f"  scf.if %gl_any{TR - 1} {{\n")
    rep("  %token0 = index.mul %group_id, %cTR : index\n", "  %token0 = index.mul %group_id, %cTR : index\n" + "".join(live))
    rep("  kernel.return\n}\n", "  }\n  kernel.return\n}\n")
    return "\n" + text


def row_scale_tiles(row_scale):
    """g_row_scale_f16_tiles: the starter's g_row_scale_f16 over the bucketed expert rows (max_tiles x 64), skipping
    the rows of unused tiles (tile_info expert < 0; g_moe_gdn skips those tiles). max_tiles is sized for the worst
    case (t*KU/64 + E tiles), so most of them are unused."""
    text = row_scale[row_scale.index('kernel.def export("g_row_scale_f16")'):]
    def rep(a, b):
        nonlocal text
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    rep('export("g_row_scale_f16") @g_row_scale_f16(', 'export("g_row_scale_f16_tiles") @g_row_scale_f16_tiles(')
    rep("%scales: buffer, %x16: buffer) {", "%scales: buffer, %x16: buffer, %tile_info: buffer) {")
    rep("  %row = index.assume %row_id [lt(%row_id, %rows)] : index\n", f"""  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %rt_zero = index.constant 0 : offset
  %rt_c64 = index.constant {TILE} : index
  %rt_tiles = index.div %rows, %rt_c64 : index
  %rt_tile_v = index.div %row, %rt_c64 : index
  %rt_tile = index.assume %rt_tile_v [lt(%rt_tile_v, %rt_tiles)] : index
  %rt_view = buffer.view %tile_info[%rt_zero] : buffer -> view<[%rt_tiles]x2xi32>
  %rt_expert = view.load %rt_view[%rt_tile, 0] : view<[%rt_tiles]x2xi32> -> i32
  %rt_none = scalar.constant 0 : i32
  %rt_used = scalar.cmpi sge, %rt_expert, %rt_none : i32
  scf.if %rt_used {{
""")
    rep("  kernel.return\n}\n", "  }\n  kernel.return\n}\n")
    return "\n" + text


def route(H, E, KU, gating, norm, bias, wty="f32", scale=1.0):
    """Both routers: g_moe_route (decode epochs) and g_moe_route_tr (prefill epochs); same outputs."""
    return route_decode(H, E, KU, gating, norm, bias, wty, scale) + route_prefill(H, E, KU, gating, norm, bias, wty, scale)


def expert_mv(fmt, K, N, E, KU, R, mode, fused=False, bias=False, act=None, iq=None):
    """mode 'gu': act[a] = silu(Wg[e] x[a/KU]) * Wu[e] x[a/KU]; mode 'dn': ys[a] = Wd[e] x[a].
    fmt "GATE+UP" ('gu'): gate and up weights in different formats, each with its own strides and dequant.
    fused ('gu'): one gate_up tensor passed as both weights, expert e's N gate rows then its N up rows.
    bias: per-expert output biases (gpt-oss ffn_{gate,up,down}_exps.bias, [E, N] f32) added before the activation;
    act: the gate/up activation (see act_scalar).
    iq: (iq_decode, iq_dot, iq_load) of gen_llm (ACT_Q8): the activation is read as int8 codes + (scale, code sum) written by
    g_quant_q8 (layout: rows x groups x 32 int8, then rows x groups x (d, sum)) and contracted with the weight codes by
    integer dot4, as llama.cpp's mul_mat_vec_q does for expert matvecs; kernel name g_moe_{mode}_{fmt}_q8_k{K}_r{R}."""
    fmt, _, fmt2 = fmt.partition("+")
    assert iq is None or (not fmt2 and not bias), "int8 expert matvecs: one weight format, no biases"
    if iq and dedup_on(mode, fmt):   # choice moe.decode.dedup: same kernel name and signature, one workgroup per distinct expert
        return expert_mv_dd(fmt, K, N, E, KU, R, mode, fused=fused, iq=iq)
    groups = K // 32
    lanes = (groups + 31) // 32 * 32
    waves = lanes // 32
    rb = row_bytes(fmt, K)
    eb = rb * N
    nw = 2 if mode == "gu" else 1
    # choice moe.decode.half_rows (env MOE_HALF: 1 = every such down kernel, else a comma list of formats, e.g. q6_k): a down
    # kernel with 16 groups (K = 512) on one wave leaves lanes 16-31 idle; with it both half-waves work, each on R/2 of the
    # rows (lane % 16 = group), reduced by xor 1/2/4/8 shuffles (expert_mv_dd's MOE_DD_HALF without the dedup): half the
    # serial decode work per wave, same weight bytes.
    hv = os.environ.get("MOE_HALF", "0").strip().lower()
    half = bool(iq) and (mode == "dn" and groups == 16 and R % 2 == 0 and hv not in ("", "0")
                         and (hv == "1" or fmt in {x.strip() for x in hv.split(",")}))
    RH = R // 2 if half else R
    name = f"g_moe_{mode}_{fmt}{'_' + fmt2 if fmt2 else ''}{'_fused' if fused else ''}{'_q8' if iq else ''}_k{K}_r{R}"
    wargs = "%w: buffer, %w2: buffer" if nw == 2 else "%w: buffer"
    if bias:
        wargs += ", %bg: buffer, %bu: buffer" if nw == 2 else ", %bd: buffer"
    xrows = "%xrows" if mode == "gu" else "%tokens"
    L = [f"""
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  %rows_per = index.constant {R} : index
  %row_groups = index.div %n, %rows_per : index
  kernel.launch.config workgroups(%tokens, %row_groups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %ids: buffer, %x: buffer, {wargs}, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, {R}, 262144), multiple_of(%n_arg, {R})] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 65536)] : index
  %group_id = kernel.workgroup.id<y> : index
  %a_id = kernel.workgroup.id<x> : index
  %a = index.assume %a_id [lt(%a_id, %tokens)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {lanes - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {waves - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cKU = index.constant {KU} : index
  %rows_per = index.constant {R} : index
  %cW = index.constant {waves} : index
  %row_bytes = index.constant {rb} : offset
  %expert_bytes = index.constant {2 * eb if fused else eb} : offset
  %block_bytes = index.constant {FMT[fmt]} : offset
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %c0_i32 = scalar.constant 0 : i32
  %cE1_i32 = scalar.constant {E - 1} : i32
  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]xi32>
  %eid = view.load %ids_view[%a] : view<[%tokens]xi32> -> i32
  %elo = scalar.maxsi %eid, %c0_i32 : i32
  %ehi = scalar.minsi %elo, %cE1_i32 : i32
  %eb32 = scalar.assume %ehi [range(%ehi, 0, {E - 1})] : i32
  %e = index.cast %eb32 : i32 to index
  %e_off = index.scale %e, %expert_bytes : index, offset -> offset"""]
    if mode == "gu":
        L.append(f"""  %xrows = index.div %tokens, %cKU : index
  %xr_v = index.div %a, %cKU : index
  %xr = index.assume %xr_v [lt(%xr_v, %xrows)] : index""")
    else:
        L.append("  %xr = index.assume %a [lt(%a, %tokens)] : index")
    xview = (f"""  %xq_view = buffer.view %x[%zero] : buffer -> view<[{xrows}]x{groups}x8xi32>
  %cK = index.constant {K} : index
  %xm_bytes = index.cast %cK : index to offset
  %xm_off = index.scale {xrows}, %xm_bytes : index, offset -> offset
  %xm_view = buffer.view %x[%xm_off] : buffer -> view<[{xrows}]x{groups}x2xf32>
  %zero32i8 = vector.splati 0 : vector<32xi8>
  %zero1i = vector.splati 0 : vector<1xi32>""" if iq else f"""  %x_view = buffer.view %x[%zero] : buffer -> view<[{xrows}]x{groups}x32xf32>""")
    L.append(f"""{xview}
  %row_base = index.mul %group_id, %rows_per : index
  %ok = index.cmp ult, %workitem, %groups_c : index""".replace("%groups_c", "%lanes_c" if half else "%cgroups"))
    if half:
        L.insert(-1, "  %lanes_c = index.constant 32 : index")
    L.insert(-1, f"  %cgroups = index.constant {groups} : index")
    xload = (iq[2](0, "%ok", "%xr", groups, xrows) if iq else """  %xg = scf.if %ok -> (vector<32xf32>) {
    %v = vector.load %x_view[%xr, %g, %c0] : view<[XROWS]xGROUPSx32xf32> -> vector<32xf32>
    scf.yield %v : vector<32xf32>
  } else {
    scf.yield %zero32 : vector<32xf32>
  }
  %xs = vector.reduce<addf> %xg, %zero_f : vector<32xf32>, f32""".replace("XROWS", xrows).replace("GROUPS", str(groups)))
    g_def = (f"""  %c16h = index.constant 16 : index
  %g_c = index.rem %workitem, %c16h : index
  %hf = index.div %workitem, %c16h : index
  %cRH = index.constant {RH} : index""" if half else "  %g_c = index.min %workitem, %g_last : index")
    L.append(f"""  %g_last = index.constant {groups - 1} : index
{g_def}
  %g = index.assume %g_c [range(%g_c, 0, {groups - 1})] : index
  %cgpb = index.constant {SB[fmt] // 32} : index
  %blk = index.div %g, %cgpb : index
  %within = index.rem %g, %cgpb : index
  %ba = index.scale %blk, %block_bytes : index, offset -> offset
{xload}
  %part_bytes = index.constant {waves * R * nw * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{nw}x{waves}x{R}xf32>
  %first = index.cmp eq, {"%g" if half else "%lane"}, %c0 : index
""" + (f"""  scf.for %r = [%c0 to %cRH step %c1] {{
    %rl = index.madd %hf, %cRH, %r : index
    %rb = index.assume %rl [range(%rl, 0, {R - 1})] : index
    %row_value = index.add %row_base, %rb : index
    %row = index.assume %row_value [lt(%row_value, %n)] : index
    %ro = index.scale %row, %row_bytes : index, offset -> offset""" if half else f"""  scf.for %r = [%c0 to %rows_per step %c1] {{
    %row_value = index.add %row_base, %r : index
    %row = index.assume %row_value [lt(%row_value, %n)] : index
    %ro = index.scale %row, %row_bytes : index, offset -> offset
    %rb = index.assume %r [range(%r, 0, {R - 1})] : index""") + f"""
    %o0 = index.add %ro, %ba : offset
    %o = index.add %o0, %e_off : offset""")
    import os as _os
    fold = _os.environ.get("MOE_FOLD", "1") != "0"
    for wi, w in enumerate(["w", "w2"][:nw]):
        fw, o, within = fmt, "%o", "%within"
        if wi and fmt2:   # the up weight in its own format: its row, expert and block strides
            fw, o, within = fmt2, "%o_u", "%within_u"
            L.append(f"""    %row_bytes_u = index.constant {row_bytes(fmt2, K)} : offset
    %expert_bytes_u = index.constant {row_bytes(fmt2, K) * N} : offset
    %block_bytes_u = index.constant {FMT[fmt2]} : offset
    %e_off_u = index.scale %e, %expert_bytes_u : index, offset -> offset
    %cgpb_u = index.constant {SB[fmt2] // 32} : index
    %blk_u = index.div %g, %cgpb_u : index
    %within_u = index.rem %g, %cgpb_u : index
    %ba_u = index.scale %blk_u, %block_bytes_u : index, offset -> offset
    %ro_u = index.scale %row, %row_bytes_u : index, offset -> offset
    %o0_u = index.add %ro_u, %ba_u : offset
    %o_u = index.add %o0_u, %e_off_u : offset""")
        elif wi and fused:   # the up rows follow the expert's gate rows
            o = "%o_u"
            L.append(f"""    %up_bytes = index.constant {eb} : offset
    %o_u = index.add %o, %up_bytes : offset""")
        if iq:
            L.append(iq[0](fw, wi, w, "%ok", o, within))
            L.append(iq[1](fw, wi, 0, f"%d{wi}"))
        elif fold and fw == "q4_k":
            L.append(f"""    %wv{wi}, %sc{wi}, %mn{wi} = scf.if %ok -> (vector<32xf32>, f32, f32) {{
      %v, %sa, %sb = func.call @g_q4_k_codes(%{w}, {o}, {within}) : (buffer, offset, index) -> (vector<32xf32>, f32, f32)
      scf.yield %v, %sa, %sb : vector<32xf32>, f32, f32
    }} else {{
      scf.yield %zero32, %zero_f, %zero_f : vector<32xf32>, f32, f32
    }}
    %qd{wi} = vector.dotf<reassoc|contract> %wv{wi}, %xg, %zero_f : vector<32xf32>, vector<32xf32>, f32
    %qm{wi} = scalar.mulf %mn{wi}, %xs : f32
    %qs{wi} = scalar.mulf %qd{wi}, %sc{wi} : f32
    %d{wi} = scalar.subf %qs{wi}, %qm{wi} : f32""")
        elif fold:
            L.append(f"""    %wv{wi} = scf.if %ok -> (vector<32xf32>) {{
      %v = func.call @g_{fw}_values(%{w}, {o}, {within}) : (buffer, offset, index) -> (vector<32xf32>)
      scf.yield %v : vector<32xf32>
    }} else {{
      scf.yield %zero32 : vector<32xf32>
    }}
    %d{wi} = vector.dotf<reassoc|contract> %wv{wi}, %xg, %zero_f : vector<32xf32>, vector<32xf32>, f32""")
        else:
          L.append(f"""    %d{wi} = scf.if %ok -> (f32) {{
      %dv = func.call @g_{fw}_dot(%{w}, {o}, {within}, %xg) : (buffer, offset, index, vector<32xf32>) -> (f32)
      scf.yield %dv : f32
    }} else {{
      scf.yield %zero_f : f32
    }}""")
        if half:
            prev = f"%d{wi}"
            L.append("""    %x1 = scalar.constant 1 : i32
    %x2 = scalar.constant 2 : i32
    %x4 = scalar.constant 4 : i32
    %x8 = scalar.constant 8 : i32
    %xw = scalar.constant 32 : i32""")
            for st in (1, 2, 4, 8):
                L.append(f"""    %h{wi}_{st}o, %h{wi}_{st}u = kernel.subgroup.shuffle<xor> {prev}, %x{st}, %xw : f32, i32, i32
    %h{wi}_{st} = scalar.addf {prev}, %h{wi}_{st}o : f32""")
                prev = f"%h{wi}_{st}"
            red = f"    %s{wi} = scalar.addf {prev}, %zero_f : f32"
        else:
            red = f"    %s{wi} = kernel.subgroup.reduce<addf> %d{wi} : f32"
        L.append(red + f"""
    scf.if %first {{
      view.store %s{wi}, %pv[{wi}, %wave, %rb] : f32, view<{nw}x{waves}x{R}xf32>
    }}""")
    L.append(f"""  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %outputs = index.constant {R} : index
  %lanes_step = index.constant {lanes} : index
  scf.for %wr0 = [%workitem to %outputs step %lanes_step] {{
    %rr = index.assume %wr0 [range(%wr0, 0, {R - 1})] : index""")
    for wi in range(nw):
        L.append(f"""    %t{wi} = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
      %bw = index.assume %ww [range(%ww, 0, {waves - 1})] : index
      %p = view.load %pv[{wi}, %bw, %rr] : view<{nw}x{waves}x{R}xf32> -> f32
      %nx = scalar.addf %acc, %p : f32
      scf.yield %nx : f32
    }}""")
    if bias:   # bias[e, row] of each weight, added to its dot product
        L.append(f"""    %out_row_b = index.add %row_base, %rr : index
    %brow = index.assume %out_row_b [range(%out_row_b, 0, {N - 1})] : index""")
        for wi, bv in enumerate(["%bg", "%bu"] if nw == 2 else ["%bd"]):
            L.append(f"""    %bview{wi} = buffer.view {bv}[%zero] : buffer -> view<{E}x{N}xf32>
    %bval{wi} = view.load %bview{wi}[%e, %brow] : view<{E}x{N}xf32> -> f32
    %tb{wi} = scalar.addf %t{wi}, %bval{wi} : f32""")
    t0, t1 = ("%tb0", "%tb1") if bias else ("%t0", "%t1")
    if nw == 2 and act and act != "silu":
        L.append(act_scalar(act, t0, t1, "value", "oa_"))
    elif nw == 2:
        L.append(f"""    %silu = scalar.siluf<afn> {t0} : f32
    %value = scalar.mulf %silu, {t1} : f32""")
    else:
        L.append(f"    %value = scalar.addf {t0}, %zero_f : f32")
    L.append("""    %out_row = index.add %row_base, %rr : index
    func.call @g_store_row(%y, %tokens, %n, %a, %out_row, %value, %c0_i32) : (buffer, index, index, index, index, f32, i32)
  }
  kernel.return
}
""")
    return "\n".join(L)


def dedup():
    """choice moe.decode.dedup (MOE_DD, opt-in; dedup_on picks the kernels): the int8 decode expert matvecs run one workgroup per
    DISTINCT expert of the launch (per row group). One lane per token finds the token's slot holding the workgroup's expert; the
    workgroup of the first assignment of an expert (rank 0 mod MOE_DD_M) lists the assignments of it (subgroup scan), decodes
    its R weight rows once into registers and contracts every listed assignment; the others skip the weights and store
    nothing. Each (assignment, row) dot, its wave reduction and the wave sum are expert_mv's, in the same order: same values.
    Verify rows and concurrent streams pick the same experts, so each weight row streams once per launch. Port of the UD-XL
    package's le15 expert kernels' dedup (sawansri). MOE_DD_EARLY=gu: the weight loads go before the scan in every workgroup
    (the duplicates read them from cache): the 2-wave gate/up wins with it, the 1-wave down loses."""
    v = os.environ.get("MOE_DD", "0").strip().lower()
    return v not in ("", "0", "false", "no", "off")


def dedup_on(mode, fmt):
    """Whether expert matvec (mode 'gu' / 'dn', weight format fmt) is a dedup kernel: MOE_DD=1 all of them, else a comma list
    of modes or mode:format entries (dn = every down kernel, dn:q6_k = the Q6_K down only)."""
    v = os.environ.get("MOE_DD", "0").strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return False
    # the dedup scan covers DEDUP_T tokens: NO_GEMM keeps larger epochs on the matvecs, whose later tokens would go unwritten
    assert not os.environ.get("NO_GEMM"), "MOE_DD needs the GEMM epochs at 64+ tokens (unset NO_GEMM or MOE_DD)"
    if v in ("1", "true", "yes", "on"):
        return True
    items = {x.strip() for x in v.split(",")}
    return mode in items or f"{mode}:{fmt}" in items


DEDUP_M = int(os.environ.get("MOE_DD_M", "16"))   # assignments one workgroup contracts per weight read (more: the next chunk's owner)
DEDUP_T = 64   # tokens one dedup launch covers: the decode expert matvecs run below the 64-token GEMM epochs (gen_llm %gemm)


def expert_mv_dd(fmt, K, N, E, KU, R, mode, fused=False, iq=None):
    """expert_mv's int8 kernel with expert dedup (choice moe.decode.dedup, see dedup()), under expert_mv's name.
    Workgroup (a, row group): rank = the assignments before a with a's expert; it owns ranks [rank, rank + M) when rank % M == 0
    (M = DEDUP_M), lists them in LDS, decodes the R x (gate, up | down) weight groups once and loops over the listed
    assignments (activation row a / KU for gate/up, a for down)."""
    from formats import SPLIT
    assert iq and fmt not in SPLIT and "+" not in fmt
    groups = K // 32
    lanes = (groups + 31) // 32 * 32
    waves = lanes // 32
    rb = row_bytes(fmt, K)
    eb = rb * N
    nw = 2 if mode == "gu" else 1
    MM = DEDUP_M
    early = mode in os.environ.get("MOE_DD_EARLY", "").split(",")   # weight loads before the dedup scan (overlap its latency)
    # MOE_DD_HALF (down with 16 groups, K = 512): both half-waves work, each on half of the R rows (lane % 16 = group), reduced
    # by xor 1/2/4/8 shuffles: the order of the full-wave reduction over 16 live lanes, so the same values
    # MOE_DD_HALF=1: every such down kernel; else a comma list of formats (q6_k)
    hv = os.environ.get("MOE_DD_HALF", "0").strip().lower()
    half = (mode == "dn" and groups == 16 and R % 2 == 0 and hv not in ("", "0")
            and (hv == "1" or fmt in {x.strip() for x in hv.split(",")}))
    RH = R // 2 if half else R
    g_def = ("""  %c16h = index.constant 16 : index
  %g_c = index.rem %workitem, %c16h : index
  %hf = index.div %workitem, %c16h : index
  %cRH = index.constant """ + str(RH) + """ : index
""") if half else "  %g_c = index.min %workitem, %g_last : index\n"
    name = f"g_moe_{mode}_{fmt}{'_fused' if fused else ''}_q8_k{K}_r{R}"
    wargs = "%w: buffer, %w2: buffer" if nw == 2 else "%w: buffer"
    xrows = "%xrows" if mode == "gu" else "%tokens"
    outs = R * MM
    L = [f"""
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  %rows_per = index.constant {R} : index
  %row_groups = index.div %n, %rows_per : index
  kernel.launch.config workgroups(%tokens, %row_groups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %ids: buffer, %x: buffer, {wargs}, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, {R}, 262144), multiple_of(%n_arg, {R})] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 65536)] : index
  %group_id = kernel.workgroup.id<y> : index
  %a_id = kernel.workgroup.id<x> : index
  %a = index.assume %a_id [lt(%a_id, %tokens)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {lanes - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {waves - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %rows_per = index.constant {R} : index
  %cKU = index.constant {KU} : index
  %cMM = index.constant {MM} : index
  %cW = index.constant {waves} : index
  %row_bytes = index.constant {rb} : offset
  %expert_bytes = index.constant {2 * eb if fused else eb} : offset
  %block_bytes = index.constant {FMT[fmt]} : offset
  %zero_f = scalar.constant 0.0 : f32
  %c0_i32 = scalar.constant 0 : i32
  %cE1_i32 = scalar.constant {E - 1} : i32
  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]xi32>
  %eid = view.load %ids_view[%a] : view<[%tokens]xi32> -> i32
  %elo = scalar.maxsi %eid, %c0_i32 : i32
  %ehi = scalar.minsi %elo, %cE1_i32 : i32
  %eb32 = scalar.assume %ehi [range(%ehi, 0, {E - 1})] : i32
  %e = index.cast %eb32 : i32 to index
  %e_off = index.scale %e, %expert_bytes : index, offset -> offset
  %lst_bytes = index.constant {MM * 4} : offset
  %lst = buffer.alloca<workgroup> align(16) %lst_bytes : buffer
  %lv = buffer.view %lst[%zero] : buffer -> view<{MM}xi32>
  %ntok_v = index.div %tokens, %cKU : index
  %ntok = index.assume %ntok_v [range(%ntok_v, 0, 8191)] : index
  %my_tok = index.div %a, %cKU : index
  %wave0 = index.cmp eq, %wave, %c0 : index
  %cm1_i32 = scalar.constant -1 : i32
  %c1_i32 = scalar.constant 1 : i32
  %cMM_i32 = scalar.constant {MM} : i32"""]
    # one lane per token (DEDUP_T tokens: the < 64-token decode launches): the token's slot holding expert e (or -1), the
    # tokens before a's that hold it (a's rank) and the compacted list of those from a's token on
    i_scan = len(L)
    carry_b, carry_c = "%c0_i32", "%c0_i32"
    for ps in range(DEDUP_T // 32):
        L.append(f"""  %pt{ps}_c = index.constant {32 * ps} : index
  %pt{ps} = index.add %lane, %pt{ps}_c : index
  %pin{ps} = index.cmp ult, %pt{ps}, %ntok : index
  %pslot{ps} = scf.if %pin{ps} -> (i32) {{
    %ptb{ps} = index.assume %pt{ps} [range(%pt{ps}, 0, {32 * ps + 31})] : index
    %pbase{ps} = index.mul %ptb{ps}, %cKU : index
    %pf{ps} = scf.for %s = [%c0 to %cKU step %c1](%fs = %cm1_i32 : i32) -> (i32) unroll {{
      %slv = index.add %pbase{ps}, %s : index
      %slb = index.assume %slv [lt(%slv, %tokens)] : index
      %ew = view.load %ids_view[%slb] : view<[%tokens]xi32> -> i32
      %eq = scalar.cmpi eq, %ew, %eid : i32
      %sl32 = index.cast %slb : index to i32
      %fn = scf.select %eq, %sl32, %fs : i32
      scf.yield %fn : i32
    }}
    scf.yield %pf{ps} : i32
  }} else {{
    scf.yield %cm1_i32 : i32
  }}
  %phas{ps} = scalar.cmpi sge, %pslot{ps}, %c0_i32 : i32
  %plt{ps} = index.cmp ult, %pt{ps}, %my_tok : index
  %pge{ps} = index.cmp uge, %pt{ps}, %my_tok : index
  %pbf{ps} = scalar.andi %phas{ps}, %plt{ps} : i1
  %pgf{ps} = scalar.andi %phas{ps}, %pge{ps} : i1
  %pbi{ps} = scf.select %pbf{ps}, %c1_i32, %c0_i32 : i32
  %pgi{ps} = scf.select %pgf{ps}, %c1_i32, %c0_i32 : i32
  %pbs{ps} = kernel.subgroup.reduce<addi> %pbi{ps} : i32
  %pgs{ps} = kernel.subgroup.reduce<addi> %pgi{ps} : i32
  %prk0{ps} = kernel.subgroup.scan<addi> %pgi{ps} {{mode = exclusive, direction = forward}} : i32
  %prk{ps} = scalar.addi %prk0{ps}, {carry_c} : i32
  %proom{ps} = scalar.cmpi slt, %prk{ps}, %cMM_i32 : i32
  %pput0{ps} = scalar.andi %pgf{ps}, %proom{ps} : i1
  %pput{ps} = scalar.andi %pput0{ps}, %wave0 : i1
  scf.if %pput{ps} {{
    %prki{ps} = index.cast %prk{ps} : i32 to index
    %prkb{ps} = index.assume %prki{ps} [range(%prki{ps}, 0, {MM - 1})] : index
    view.store %pslot{ps}, %lv[%prkb{ps}] : i32, view<{MM}xi32>
  }}
  %bcar{ps} = scalar.addi {carry_b}, %pbs{ps} : i32
  %ccar{ps} = scalar.addi {carry_c}, %pgs{ps} : i32""")
        carry_b, carry_c = f"%bcar{ps}", f"%ccar{ps}"
    L.append(f"""  %before_i = index.cast {carry_b} : i32 to index
  %before = index.assume %before_i [range(%before_i, 0, 65535)] : index
  %brem = index.rem %before, %cMM : index
  %own = index.cmp eq, %brem, %c0 : index
  %cnt_i = index.cast {carry_c} : i32 to index
  %cntb = index.assume %cnt_i [range(%cnt_i, 0, 65535)] : index
  %mcount_o = index.min %cntb, %cMM : index
  %mcount = scf.select %own, %mcount_o, %c0 : index
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")
    i_setup = len(L)
    if mode == "gu":
        L.append("  %xrows = index.div %tokens, %cKU : index")
    L.append(f"""  %cgroups = index.constant {groups} : index
  %xq_view = buffer.view %x[%zero] : buffer -> view<[{xrows}]x{groups}x8xi32>
  %cK = index.constant {K} : index
  %xm_bytes = index.cast %cK : index to offset
  %xm_off = index.scale {xrows}, %xm_bytes : index, offset -> offset
  %xm_view = buffer.view %x[%xm_off] : buffer -> view<[{xrows}]x{groups}x2xf32>
  %zero32i8 = vector.splati 0 : vector<32xi8>
  %zero1i = vector.splati 0 : vector<1xi32>
  %row_base = index.mul %group_id, %rows_per : index
{"  %lanes_h = index.constant 32 : index" + chr(10) if half else ""}  %ok = index.cmp ult, %workitem, {"%lanes_h" if half else "%cgroups"} : index
{"" if early else "  %okw = scalar.andi %ok, %own : i1" + chr(10)}  %g_last = index.constant {groups - 1} : index
{g_def}  %g = index.assume %g_c [range(%g_c, 0, {groups - 1})] : index
  %cgpb = index.constant {SB[fmt] // 32} : index
  %blk = index.div %g, %cgpb : index
  %within = index.rem %g, %cgpb : index
  %ba = index.scale %blk, %block_bytes : index, offset -> offset
  %part_bytes = index.constant {nw * waves * R * MM * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{nw}x{waves}x{R}x{MM}xf32>
  %first = index.cmp eq, {"%g" if half else "%lane"}, %c0 : index""")
    # the R x nw weight groups of this lane (half: rows hf * R/2 + r of its half-wave), decoded once
    for r in range(RH):
        rcd = (f"  %rcc{r} = index.constant {r} : index\n  %rcv{r} = index.madd %hf, %cRH, %rcc{r} : index\n"
               f"  %rc{r} = index.assume %rcv{r} [range(%rcv{r}, 0, {R - 1})] : index") if half else f"  %rc{r} = index.constant {r} : index"
        L.append(f"""{rcd}
  %row_v{r} = index.add %row_base, %rc{r} : index
  %row{r} = index.assume %row_v{r} [lt(%row_v{r}, %n)] : index
  %ro{r} = index.scale %row{r}, %row_bytes : index, offset -> offset
  %o0_{r} = index.add %ro{r}, %ba : offset
  %o_{r} = index.add %o0_{r}, %e_off : offset""")
        if fused and nw == 2:
            L.append(f"""  %up_bytes{r} = index.constant {eb} : offset
  %ou_{r} = index.add %o_{r}, %up_bytes{r} : offset""")
        for wi, w in enumerate(["w", "w2"][:nw]):
            o = f"%ou_{r}" if (wi and fused) else f"%o_{r}"
            dec = iq[0](fmt, r * nw + wi, w, "%ok" if early else "%okw", o, "%within")
            L.append("\n".join(ln[2:] if ln.startswith("  ") else ln for ln in dec.split("\n")))
    if early:   # weights first (every workgroup, its expert's rows: the duplicates read them from cache), then the scan
        L[i_scan:] = L[i_setup:] + L[i_scan:i_setup]
    xl = iq[2]("m", "%ok", "%xr_m", groups, xrows)
    L.append(f"""  scf.for %m = [%c0 to %mcount step %c1] {{
    %mb = index.assume %m [range(%m, 0, {MM - 1})] : index
    %am32 = view.load %lv[%mb] : view<{MM}xi32> -> i32
    %am_i = index.cast %am32 : i32 to index
    %am = index.assume %am_i [range(%am_i, 0, 65535), lt(%am_i, %tokens)] : index""")
    if mode == "gu":
        L.append("""    %xr_d = index.div %am, %cKU : index
    %xr_m = index.assume %xr_d [lt(%xr_d, %xrows)] : index""")
    else:
        L.append("    %xr_m = index.assume %am [lt(%am, %tokens)] : index")
    L.append("\n".join("  " + ln for ln in xl.split("\n")))
    if half:
        L.append("""    %x1 = scalar.constant 1 : i32
    %x2 = scalar.constant 2 : i32
    %x4 = scalar.constant 4 : i32
    %x8 = scalar.constant 8 : i32
    %xw = scalar.constant 32 : i32""")
    for r in range(RH):
        for wi in range(nw):
            k = r * nw + wi
            L.append("\n".join(("  " + ln) for ln in iq[1](fmt, k, "m", f"%d{k}").split("\n")))
            if half:
                prev = f"%d{k}"
                for st in (1, 2, 4, 8):
                    L.append(f"""    %h{k}_{st}o, %h{k}_{st}u = kernel.subgroup.shuffle<xor> {prev}, %x{st}, %xw : f32, i32, i32
    %h{k}_{st} = scalar.addf {prev}, %h{k}_{st}o : f32""")
                    prev = f"%h{k}_{st}"
                L.append(f"    %s{k} = scalar.addf {prev}, %zero_f : f32")
            else:
                L.append(f"    %s{k} = kernel.subgroup.reduce<addf> %d{k} : f32")
            L.append(f"""    scf.if %first {{
      view.store %s{k}, %pv[{wi}, %wave, %rc{r}, %mb] : f32, view<{nw}x{waves}x{R}x{MM}xf32>
    }}""")
    L.append(f"""  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %outputs = index.constant {outs} : index
  %lanes_step = index.constant {lanes} : index
  scf.for %wr0 = [%workitem to %outputs step %lanes_step] {{
    %ob = index.assume %wr0 [range(%wr0, 0, {outs - 1})] : index
    %om_v = index.div %ob, %rows_per : index
    %om = index.assume %om_v [range(%om_v, 0, {MM - 1})] : index
    %orr_v = index.rem %ob, %rows_per : index
    %rr = index.assume %orr_v [range(%orr_v, 0, {R - 1})] : index
    %live = index.cmp ult, %om, %mcount : index
    scf.if %live {{""")
    for wi in range(nw):
        L.append(f"""      %t{wi} = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
        %bw = index.assume %ww [range(%ww, 0, {waves - 1})] : index
        %p = view.load %pv[{wi}, %bw, %rr, %om] : view<{nw}x{waves}x{R}x{MM}xf32> -> f32
        %nx = scalar.addf %acc, %p : f32
        scf.yield %nx : f32
      }}""")
    if nw == 2:
        L.append("""      %silu = scalar.siluf<afn> %t0 : f32
      %value = scalar.mulf %silu, %t1 : f32""")
    else:
        L.append("      %value = scalar.addf %t0, %zero_f : f32")
    L.append(f"""      %oa32 = view.load %lv[%om] : view<{MM}xi32> -> i32
      %oa_i = index.cast %oa32 : i32 to index
      %oa = index.assume %oa_i [range(%oa_i, 0, 65535), lt(%oa_i, %tokens)] : index
      %out_row = index.add %row_base, %rr : index
      func.call @g_store_row(%y, %tokens, %n, %oa, %out_row, %value, %c0_i32) : (buffer, index, index, index, index, f32, i32)
    }}
  }}
  kernel.return
}}
""")
    return "\n".join(L)


def combine(H, KU, acc=False):
    return f"""
kernel.def export("g_moe_combine") @g_moe_combine(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cb = index.constant {(H + 255) // 256} : index
  kernel.launch.config workgroups(%tokens, %cb, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %ys: buffer, %wts: buffer, %y: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %blk_id = kernel.workgroup.id<y> : index
  %c256 = index.constant 256 : index
  %boff = index.mul %blk_id, %c256 : index
  %c_raw = index.add %thread_id, %boff : index
  %cH = index.constant {H} : index
  %in = index.cmp ult, %c_raw, %cH : index
  scf.if %in {{
    %ch = index.assume %c_raw [range(%c_raw, 0, {H - 1})] : index
    %zero = index.constant 0 : offset
    %zero_f = scalar.constant 0.0 : f32
    %ys_view = buffer.view %ys[%zero] : buffer -> view<[%tokens]x{KU}x{H}xf32>
    %w_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>
    %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>
""" + (f"    %y_old = view.load %y_view[%token, %ch] : view<[%tokens]x{H}xf32> -> f32\n" if acc else "") + "\n".join(f"""    %w{k} = view.load %w_view[%token, {k}] : view<[%tokens]x{KU}xf32> -> f32
    %v{k} = view.load %ys_view[%token, {k}, %ch] : view<[%tokens]x{KU}x{H}xf32> -> f32
    %a{k} = scalar.fmaf %w{k}, %v{k}, {("%y_old" if acc else "%zero_f") if k == 0 else f"%a{k - 1}"} : f32""" for k in range(KU)) + f"""
    view.store %a{KU - 1}, %y_view[%token, %ch] : f32, view<[%tokens]x{H}xf32>
  }}
  kernel.return
}}
"""


def shared_gated(text):
    """A combine kernel (combine / combine_sorted with acc=True) that scales the shared experts' output already in y
    by the token's gate sg[t] (g_moe_shared_gate) before adding the routed experts: y = sg * y + sum_k w_k ys_k."""
    def rep(a, b):
        nonlocal text
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    rep("%wts: buffer, %y: buffer) {", "%wts: buffer, %sg: buffer, %y: buffer) {")
    rep("    %y_old = view.load %y_view[%token, %ch]", """    %sg_view = buffer.view %sg[%zero] : buffer -> view<[%tokens]xf32>
    %sg_t = view.load %sg_view[%token] : view<[%tokens]xf32> -> f32
    %y_sh = view.load %y_view[%token, %ch]""")
    rep(" -> f32\n    %w0 = ", " -> f32\n    %y_old = scalar.mulf %y_sh, %sg_t : f32\n    %w0 = ")
    return text


def shared_gate(H, wty="f32"):
    """g_moe_shared_gate: sg[t] = sigmoid(h[t] . w) (Qwen2/3/3.5-MoE ffn_gate_inp_shexp: one output per token, f32 or
    bf16), one 256-thread workgroup per token, f32 accumulation."""
    HG = H // 32
    load = (f"""    %wraw = vector.load %w_view[%bg, %c0] : view<{HG}x32xbf16> -> vector<32xbf16>
    %wv = vector.extf %wraw : vector<32xbf16> to vector<32xf32>""" if wty == "bf16" else
            f"""    %wv = vector.load %w_view[%bg, %c0] : view<{HG}x32xf32> -> vector<32xf32>""")
    return f"""
kernel.def export("g_moe_shared_gate") @g_moe_shared_gate(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %x: buffer, %w: buffer, %sg: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %t0 = kernel.workitem.id<x> : index
  %tid = index.assume %t0 [range(%t0, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c256 = index.constant 256 : index
  %cHG = index.constant {HG} : index
  %zero_f = scalar.constant 0.0 : f32
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
  %w_view = buffer.view %w[%zero] : buffer -> view<{HG}x32x{wty}>
  %part = scf.for %g = [%tid to %cHG step %c256](%acc = %zero_f : f32) -> (f32) {{
    %bg = index.assume %g [range(%g, 0, {HG - 1})] : index
    %xv = vector.load %x_view[%token, %bg, %c0] : view<[%tokens]x{HG}x32xf32> -> vector<32xf32>
{load}
    %d = vector.dotf<reassoc|contract> %wv, %xv, %zero_f : vector<32xf32>, vector<32xf32>, f32
    %nx = scalar.addf %acc, %d : f32
    scf.yield %nx : f32
  }}
  %dot = kernel.workgroup.reduce<addf> %part : f32
  %first = index.cmp eq, %tid, %c0 : index
  scf.if %first {{
    %gate = scalar.logisticf<afn> %dot : f32
    %sg_view = buffer.view %sg[%zero] : buffer -> view<[%tokens]xf32>
    view.store %gate, %sg_view[%token] : f32, view<[%tokens]xf32>
  }}
  kernel.return
}}
"""


# ---------------------------------------------------------------- prefill: grouped expert GEMMs
TILE = 64


def bucket(E, KU):
    """Assignments a = t*KU + k bucketed by expert into 64-row tiles (flint_moe_bucket pattern)."""
    assert E <= 256
    return f"""
kernel.def export("g_moe_bucket") @g_moe_bucket(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %max_tiles_arg: index, %info: buffer, %ids: buffer, %tile_info: buffer, %rowmap: buffer, %pos: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %max_tiles = index.assume %max_tiles_arg [range(%max_tiles_arg, 1, 65536)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cKU = index.constant {KU} : index
  %cT = index.constant {TILE} : index
  %c256 = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %cshift = scalar.constant 6 : i32
  %cTm1 = scalar.constant {TILE - 1} : i32
  %minus_one = scalar.constant -1 : i32
  %cEm1 = scalar.constant {E - 1} : i32
  %cE = index.constant {E} : index
  %lane32 = index.cast %lane : index to i32
  %assignments = index.mul %tokens, %cKU : index
  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]x{KU}xi32>
  %token_info = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %counter_bytes = index.constant 2048 : offset
  %counters = buffer.alloca<workgroup> align(16) %counter_bytes : buffer
  %count_view = buffer.view %counters[%zero] : buffer -> view<256xi32>
  %cursor_origin = index.constant 1024 : offset
  %cursor_view = buffer.view %counters[%cursor_origin] : buffer -> view<256xi32>
  view.store %c0_i32, %count_view[%lane] : i32, view<256xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %a = [%lane to %assignments step %c256] {{
    %t_value = index.div %a, %cKU : index
    %t = index.assume %t_value [lt(%t_value, %tokens)] : index
    %s_value = index.rem %a, %cKU : index
    %s = index.assume %s_value [range(%s_value, 0, {KU - 1})] : index
    %id = view.load %ids_view[%t, %s] : view<[%tokens]x{KU}xi32> -> i32
    %low = scalar.maxsi %id, %c0_i32 : i32
    %clamped = scalar.minsi %low, %cEm1 : i32
    %bounded = scalar.assume %clamped [range(%clamped, 0, {E - 1})] : i32
    %e = index.cast %bounded : i32 to index
    %live32 = view.load %token_info[%t, 2] : view<[%tokens]x4xi32> -> i32
    %live = scalar.cmpi ne, %live32, %c0_i32 : i32
    scf.if %live {{
      %old = view.atomic.rmw<addi> %c1_i32, %count_view[%e] {{ordering = relaxed, scope = workgroup}} : i32, view<256xi32> -> i32
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %count32 = view.load %count_view[%lane] : view<256xi32> -> i32
  %padded = scalar.addi %count32, %cTm1 : i32
  %tiles32 = scalar.shrui %padded, %cshift : i32
  %base32 = kernel.workgroup.scan<addi> %tiles32 {{direction = forward, mode = exclusive}} : i32
  %total32 = kernel.workgroup.reduce<addi> %tiles32 : i32
  %info_view = buffer.view %tile_info[%zero] : buffer -> view<[%max_tiles]x2xi32>
  %rowmap_rows = index.mul %max_tiles, %cT : index
  %rowmap_view = buffer.view %rowmap[%zero] : buffer -> view<[%rowmap_rows]xi32>
  %pos_view = buffer.view %pos[%zero] : buffer -> view<[%assignments]xi32>
  %base_bound = scalar.assume %base32 [range(%base32, 0, 65535)] : i32
  %base = index.cast %base_bound : i32 to index
  %tiles_bound = scalar.assume %tiles32 [range(%tiles32, 0, 65535)] : i32
  %tiles = index.cast %tiles_bound : i32 to index
  %count_bound = scalar.assume %count32 [range(%count32, 0, 2097152)] : i32
  %count = index.cast %count_bound : i32 to index
  scf.for %j = [%c0 to %tiles step %c1] {{
    %tile_value = index.add %base, %j : index
    %tile = index.assume %tile_value [lt(%tile_value, %max_tiles)] : index
    %first = index.mul %j, %cT : index
    %remaining = index.sub %count, %first : index
    %full = index.cmp uge, %remaining, %cT : index
    %rows = scf.select %full, %cT, %remaining : index
    %rows32 = index.cast %rows : index to i32
    view.store %lane32, %info_view[%tile, 0] : i32, view<[%max_tiles]x2xi32>
    view.store %rows32, %info_view[%tile, 1] : i32, view<[%max_tiles]x2xi32>
  }}
  %total_bound = scalar.assume %total32 [range(%total32, 0, 65535)] : i32
  %total = index.cast %total_bound : i32 to index
  %unused_start = index.add %total, %lane : index
  scf.for %u = [%unused_start to %max_tiles step %c256] {{
    %bu = index.assume %u [lt(%u, %max_tiles)] : index
    view.store %minus_one, %info_view[%bu, 0] : i32, view<[%max_tiles]x2xi32>
    view.store %c0_i32, %info_view[%bu, 1] : i32, view<[%max_tiles]x2xi32>
  }}
  %first_row = index.mul %base, %cT : index
  %first_row32 = index.cast %first_row : index to i32
  view.store %first_row32, %cursor_view[%lane] : i32, view<256xi32>
  %used_end = index.add %first_row, %count : index
  %tile_rows = index.mul %tiles, %cT : index
  %end_row = index.add %first_row, %tile_rows : index
  scf.for %r = [%used_end to %end_row step %c1] {{
    %row = index.assume %r [range(%r, 0, 2097151), lt(%r, %rowmap_rows)] : index
    view.store %minus_one, %rowmap_view[%row] : i32, view<[%rowmap_rows]xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %a = [%lane to %assignments step %c256] {{
    %t_value = index.div %a, %cKU : index
    %t = index.assume %t_value [lt(%t_value, %tokens)] : index
    %s_value = index.rem %a, %cKU : index
    %s = index.assume %s_value [range(%s_value, 0, {KU - 1})] : index
    %id = view.load %ids_view[%t, %s] : view<[%tokens]x{KU}xi32> -> i32
    %low = scalar.maxsi %id, %c0_i32 : i32
    %clamped = scalar.minsi %low, %cEm1 : i32
    %bounded = scalar.assume %clamped [range(%clamped, 0, {E - 1})] : i32
    %e = index.cast %bounded : i32 to index
    %live32p = view.load %token_info[%t, 2] : view<[%tokens]x4xi32> -> i32
    %livep = scalar.cmpi ne, %live32p, %c0_i32 : i32
    %ba = index.assume %a [lt(%a, %assignments)] : index
    scf.if %livep {{
      %row32 = view.atomic.rmw<addi> %c1_i32, %cursor_view[%e] {{ordering = relaxed, scope = workgroup}} : i32, view<256xi32> -> i32
      %row_bound = scalar.assume %row32 [range(%row32, 0, 2097151)] : i32
      %row_value = index.cast %row_bound : i32 to index
      %row = index.assume %row_value [lt(%row_value, %rowmap_rows)] : index
      %a32 = index.cast %a : index to i32
      view.store %a32, %rowmap_view[%row] : i32, view<[%rowmap_rows]xi32>
      view.store %row32, %pos_view[%ba] : i32, view<[%assignments]xi32>
    }} else {{
      view.store %minus_one, %pos_view[%ba] : i32, view<[%assignments]xi32>
    }}
  }}
  kernel.return
}}
"""


def _gemm_bias_act(text, mode, N, E, bias, act):
    """grouped_gemm's epilogue with per-expert output biases ([E, N] f32, staged as 16 equal rows so a result
    fragment load gives each lane its columns' bias) and the expert activation (act_vector)."""
    names = (["bg", "bu"] if mode == "swiglu" else ["bd"]) if bias else []
    if names:
        text = _rep1(text, "%w2: buffer, %y: buffer) {" if mode == "swiglu" else "%w: buffer, %y: buffer) {",
                     ("%w2: buffer, " if mode == "swiglu" else "%w: buffer, ") + ", ".join(f"%{n}: buffer" for n in names) + ", %y: buffer) {")
        stage = [f"""  %bst_c = index.rem %workitem, %c64 : index
  %bst_r0 = index.div %workitem, %c64 : index
  %bst_col_v = index.add %out_origin, %bst_c : index
  %bst_col = index.assume %bst_col_v [range(%bst_col_v, 0, {N - 1})] : index
  %bst_bytes = index.constant 4096 : offset
""" + "".join(f"  %bst_q{q} = index.constant {4 * q} : index\n" for q in range(4))]
        loads = []
        for n in names:
            stage.append(f"""  %{n}_tile = buffer.alloca<workgroup> align(16) %bst_bytes : buffer
  %{n}_tv = buffer.view %{n}_tile[%origin] : buffer -> view<16x64xf32>
  %{n}_src = buffer.view %{n}[%origin] : buffer -> view<{E}x{N}xf32>
  %{n}_val = view.load %{n}_src[%expert, %bst_col] : view<{E}x{N}xf32> -> f32
""" + "".join(f"""  %{n}_r{q}v = index.add %bst_r0, %bst_q{q} : index
  %{n}_r{q} = index.assume %{n}_r{q}v [range(%{n}_r{q}v, 0, 15)] : index
  view.store %{n}_val, %{n}_tv[%{n}_r{q}, %bst_c] : f32, view<16x64xf32>
""" for q in range(4)))
            loads.append(f"""  %{n}_f0 = vector.fragment.load<result> %{n}_tv[%c0, %bounded_wave_out] shape [%c16, %c16] : view<16x64xf32> -> vector<8xf32>
  %{n}_f1 = vector.fragment.load<result> %{n}_tv[%c0, %wave_out1] shape [%c16, %c16] : view<16x64xf32> -> vector<8xf32>
""")
        text = _rep1(text, "  %inv_bytes = index.constant 4096 : offset\n", "".join(stage) + "  %inv_bytes = index.constant 4096 : offset\n")
        anchor = "  %inv_frag = vector.fragment.load<result> %inv_view[%wave_row, %c0] shape [%c16, %c16] : view<64x16xf32> -> vector<8xf32>\n"
        text = _rep1(text, anchor, anchor + "".join(loads))
    if mode == "swiglu":
        g0, g1, u0, u1 = "%g0", "%g1", "%u0", "%u1"
        pre = ""
        if bias:
            pre = """  %g0b = vector.addf %g0, %bg_f0 : vector<8xf32>
  %g1b = vector.addf %g1, %bg_f1 : vector<8xf32>
  %u0b = vector.addf %u0, %bu_f0 : vector<8xf32>
  %u1b = vector.addf %u1, %bu_f1 : vector<8xf32>
"""
            g0, g1, u0, u1 = "%g0b", "%g1b", "%u0b", "%u1b"
        text = _rep1(text, """  %sg0 = vector.siluf<afn> %g0 : vector<8xf32>
  %sg1 = vector.siluf<afn> %g1 : vector<8xf32>
  %act0 = vector.mulf %sg0, %u0 : vector<8xf32>
  %act1 = vector.mulf %sg1, %u1 : vector<8xf32>
""", pre + act_vector(act, g0, u0, "act0", "oa0_") + "\n" + act_vector(act, g1, u1, "act1", "oa1_") + "\n")
    elif bias:
        text = _rep1(text, "  vector.fragment.store<result> %a0, %y_view", """  %a0b = vector.addf %a0, %bd_f0 : vector<8xf32>
  %a1b = vector.addf %a1, %bd_f1 : vector<8xf32>
  vector.fragment.store<result> %a0b, %y_view""")
        text = _rep1(text, "  vector.fragment.store<result> %a1, %y_view", "  vector.fragment.store<result> %a1b, %y_view")
    return text


def wscale(E, KU):
    """g_moe_wscale: wts[t, k] *= scale[ids[t, k]], a per-expert output scale (llama.cpp build_moe_ffn down_exps_s,
    ffn_down_exps.scale) folded into the combine weights."""
    return f"""
kernel.def export("g_moe_wscale") @g_moe_wscale(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%tokens_arg: index, %ids: buffer, %wts: buffer, %scale: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %ku = index.constant {KU} : index
  %on = index.cmp ult, %lane_id, %ku : index
  scf.if %on {{
    %k = index.assume %lane_id [range(%lane_id, 0, {KU - 1})] : index
    %zero = index.constant 0 : offset
    %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]x{KU}xi32>
    %wts_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>
    %s_view = buffer.view %scale[%zero] : buffer -> view<{E}xf32>
    %e32 = view.load %ids_view[%token, %k] : view<[%tokens]x{KU}xi32> -> i32
    %c0_i32 = scalar.constant 0 : i32
    %cE1 = scalar.constant {E - 1} : i32
    %elo = scalar.maxsi %e32, %c0_i32 : i32
    %ehi = scalar.minsi %elo, %cE1 : i32
    %eb = scalar.assume %ehi [range(%ehi, 0, {E - 1})] : i32
    %e = index.cast %eb : i32 to index
    %s = view.load %s_view[%e] : view<{E}xf32> -> f32
    %w = view.load %wts_view[%token, %k] : view<[%tokens]x{KU}xf32> -> f32
    %ws = scalar.mulf %w, %s : f32
    view.store %ws, %wts_view[%token, %k] : f32, view<[%tokens]x{KU}xf32>
  }}
  kernel.return
}}
"""


def _skip_empty_waves(text):
    """A wave whose 16 rows of the row tile hold no assignment skips its fragment loads and MMAs (it still stages
    and meets every barrier). bucket fills a tile's rows from the top, so a tile of r rows keeps ceil(r/16) of its 4
    row waves busy. With many experts and a short prompt most tiles are partly empty (256 experts, top-8, 1k
    tokens: 32 rows per expert on average), and the grouped GEMMs then did twice the MMA work they needed."""
    m = re.search(r"\n    kernel\.barrier<workgroup> scope\(workgroup\) ordering\(acq_rel\)\n(    %fc0 = .*?)"
                  r"\n    kernel\.barrier<workgroup> scope\(workgroup\) ordering\(acq_rel\)\n    scf\.yield ([^\n]*) : ([^\n]*)\n  \}\n",
                  text, re.S)
    body, outs, types = m.group(1), m.group(2), m.group(3)
    accs = re.search(r"scf\.for %step = \[%c0 to %k_steps step %c1\]\((.*?)\) -> ", text).group(1)
    olds = ", ".join(a.split(" = ")[0] for a in accs.split(", "))
    news = ", ".join(f"%live_{o[1:]}" for o in outs.split(", "))
    live = """  %wave_rows32 = view.load %ti_view[%row_group, 1] : view<[%row_tile_count]x2xi32> -> i32
  %wave_rows_b = scalar.assume %wave_rows32 [range(%wave_rows32, 0, 64)] : i32
  %wave_rows = index.cast %wave_rows_b : i32 to index
  %wave_live = index.cmp ult, %wave_row, %wave_rows : index
"""
    bar = "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    new = (f"\n{bar}    {news} = scf.if %wave_live -> ({types}) {{\n" + "\n".join("  " + ln for ln in body.split("\n")) +
           f"\n      scf.yield {outs} : {types}\n    }} else {{\n      scf.yield {olds} : {types}\n    }}\n"
           f"{bar}    scf.yield {news} : {types}\n  }}\n")
    text = text[:m.start()] + new + text[m.end():]
    anchor = "  %zero8 = vector.splatf 0.0 : vector<8xf32>\n"
    assert text.count(anchor) == 1
    return text.replace(anchor, live + anchor)


def _prefetch_stages(text):
    """Software-pipeline the 64x64 GEMM's K loop: the global loads of step s+1 (the A row, the weight blocks and
    the address math they need) are issued after step s's staging barrier and carried into the next iteration, so
    their latency hides behind the MMAs (gen_gemm.gemm_big does the same). At a short prompt a 256-expert layer
    gives each expert about one row tile, so the grouped GEMMs stream every expert's weights once per layer and
    were bound by the latency of those loads."""
    lines = text.split("\n")
    head = next(i for i, ln in enumerate(lines) if " = scf.for %step = [%c0 to %k_steps step %c1](" in ln)
    bar = next(i for i in range(head, len(lines)) if lines[i].strip().startswith("kernel.barrier"))
    body = lines[head + 1:bar]
    defs = lambda ln: re.findall(r"%\w+", ln.split(" = ", 1)[0]) if " = " in ln else []
    is_load = lambda ln: ".load " in ln   # helper-decoded formats (func.call @g_<fmt>_values) keep their weight loads in place
    need, chain = set(), []
    for ln in reversed(body):   # backward slice of the loads: the lines they (transitively) depend on
        if is_load(ln) or need.intersection(defs(ln)):
            chain.append(ln)
            need.update(re.findall(r"%\w+", ln.split(" = ", 1)[1]))
    chain.reverse()
    loads = [(n, re.search(r"-> \(?([^()]+?)\)?$", ln.strip()).group(1)) for ln in chain if is_load(ln) for n in defs(ln)]
    assert all(len(defs(ln)) == 1 for ln in chain if is_load(ln)), "one result per load"
    mine = sorted({n for ln in chain for n in defs(ln)}, key=len, reverse=True)

    def copy(sfx, step):
        out = []
        for ln in chain:
            for n in mine:
                ln = re.sub(re.escape(n) + r"\b", n + sfx, ln)
            out.append(re.sub(r"%step\b", step, ln))
        return out
    kept = []
    for ln in body:
        if is_load(ln):
            continue
        for n, _ in loads:
            ln = re.sub(re.escape(n) + r"\b", "%cr_" + n[1:], ln)
        kept.append(ln)
    m = re.match(r"(\s*)(.*) = scf\.for %step = \[%c0 to %k_steps step %c1\]\((.*)\) -> \((.*)\) \{$", lines[head])
    ind, res, iters, types = m.groups()
    hdr = (f"{ind}{res}, " + ", ".join(f"%pf_unused{i}" for i in range(len(loads))) + " = scf.for %step = [%c0 to %k_steps step %c1]("
           + iters + ", " + ", ".join(f"%cr_{n[1:]} = {n}_p : {t}" for n, t in loads) + ") -> (" + types + ", "
           + ", ".join(t for _, t in loads) + ") {")
    pre = ["  %pf_last = index.sub %k_steps, %c1 : index"] + ["  " + ln.strip() for ln in copy("_p", "%c0")]
    nxt = ["    %pf_step1 = index.add %step, %c1 : index", "    %pf_min = index.min %pf_step1, %pf_last : index",
           "    %pf_next = index.assume %pf_min [lt(%pf_min, %k_steps)] : index"] + \
          ["    " + ln.strip() for ln in copy("_n", "%pf_next")]
    end = next(i for i in range(bar + 1, len(lines)) if lines[i].startswith("    scf.yield ") and lines[i + 1] == "  }")
    y = re.match(r"    scf\.yield (.*) : (.*)$", lines[end])
    yld = f"    scf.yield {y.group(1)}, " + ", ".join(f"{n}_n" for n, _ in loads) + f" : {y.group(2)}, " + ", ".join(t for _, t in loads)
    return "\n".join(lines[:head] + pre + [hdr] + kept + [lines[bar]] + nxt + lines[bar + 1:end] + [yld] + lines[end + 1:])


def f16_chain():
    """choice moe.prefill.f16_chain (MOE_F16_CHAIN, opt-in): the grouped expert GEMMs pass f16 rows instead of f32 + a row-scale pass:
    the gate/up GEMM stores silu(g) * u as f16 (no g_row_scale_f16_tiles), the down GEMM reads it unscaled and stores the expert rows
    as f16, and g_moe_combine_sorted16 sums them (4 channels per lane). Numerics: the activation and the expert rows are rounded to
    f16 (no rescale: a value above 65504 becomes inf). Kernel names get the _f16o suffix."""
    return os.environ.get("MOE_F16_CHAIN", "0").lower() not in ("", "0", "false", "no", "off")


def _f16o_out(text, name, mode):
    """grouped_gemm's f16-output form (f16_chain): the 64 x 64 result tile is stored as f16 (fptrunc before each fragment store);
    the down GEMM ('store') also drops its unscale by the rows' inverse scales (the f16 activations carry none)."""
    def rep(a, b, cnt=1):
        nonlocal text
        assert text.count(a) == cnt, (name, a, text.count(a))
        text = text.replace(a, b)
    rep("  %four = index.constant 4 : offset\n  %tile_offset", "  %four = index.constant 2 : offset\n  %tile_offset")
    n = text.count("view<64x64xf32, %y_layout>")
    assert n >= 2, name
    stores = re.findall(r"(?m)^(\s*)vector\.fragment\.store<result> (%\w+), %y_view\[([^\]]*)\] shape \[([^\]]*)\] : vector<8xf32>, view<64x64xf32, %y_layout>$", text)
    assert len(stores) == n - 1, (name, len(stores), n)
    for ind, v, idx, shp in stores:
        rep(f"{ind}vector.fragment.store<result> {v}, %y_view[{idx}] shape [{shp}] : vector<8xf32>, view<64x64xf32, %y_layout>",
            f"{ind}{v}_h = vector.fptrunc {v} : vector<8xf32> to vector<8xf16>\n"
            f"{ind}vector.fragment.store<result> {v}_h, %y_view[{idx}] shape [{shp}] : vector<8xf16>, view<64x64xf16, %y_layout>")
    rep("view<64x64xf32, %y_layout>", "view<64x64xf16, %y_layout>")
    if mode == "store":
        m = re.search(r"(?ms)^  %inv_bytes = index\.constant \d+ : offset\n.*?^  %inv_frag = [^\n]*\n", text)
        assert m, name
        text = text[:m.start()] + text[m.end():]
        outs = re.findall(r"(?m)^  (%\w+) = vector\.mulf (%\w+)_raw, %inv_frag : vector<8xf32>\n", text)
        assert outs and all(a == b for a, b in outs), (name, outs)
        text = re.sub(r"(?m)^  %\w+ = vector\.mulf %\w+_raw, %inv_frag : vector<8xf32>\n", "", text)
        for a, _ in outs:
            text = re.sub(re.escape(a + "_raw") + r"\b", a, text)
        assert "%inv_frag" not in text, name
    return text


def grouped_gemm(fmt, mode, N, K, E, KU, gemm_fn, fused=False, bias=False, act=None):
    """64x64-tile WMMA GEMM over the bucketed rows of one expert per row tile (rows = max_tiles*64).
    mode 'swiglu' (gate/up): A rows gathered from x16[token = rowmap/KU]; 'store' (down): A = sorted rows.
    fmt "GATE+UP" (swiglu): gate and up weights in different formats (gen_gemm.gemm's fmt2).
    fused (swiglu): one gate_up tensor as both weights (expert_mv's layout).
    bias / act: as expert_mv (per-expert output biases, the gate/up activation)."""
    import gen_gemm
    fmt, _, fmt2 = fmt.partition("+")
    rb = N and (K // SB[fmt] * FMT[fmt])
    eb = rb * N
    text = gemm_fn(fmt, mode, fmt2) if fmt2 else gemm_fn(fmt, mode)
    if "q4_0" in (fmt, fmt2):
        from moe_q4_0 import specialize_grouped
        text = specialize_grouped(text, fmt, mode, fmt2)
    base = f"g_gemm_{fmt}_{fmt2}_{mode}" if fmt2 else f"g_gemm_{fmt}_{mode}"
    name = f"g_moe_g{'gu' if mode == 'swiglu' else 'dn'}_{fmt}{'_' + fmt2 if fmt2 else ''}{'_fused' if fused else ''}_k{K}"
    def rep(a, b, cnt=1):
        nonlocal text
        assert text.count(a) == cnt, (name, a, text.count(a))
        text = text.replace(a, b)
    rep(f'export("{base}") @{base}(', f'export("{name}") @{name}(')
    rep("launch(%rows_arg: index, %k_arg: index, %n_arg: index, %x: buffer, %scales: buffer,",
        "launch(%rows_arg: index, %k_arg: index, %n_arg: index, %xrows_arg: index, %tile_info: buffer, %rowmap: buffer, %x: buffer, %scales: buffer,")
    # rows = max_tiles * 64 <= 8192 tokens * KU + 64 * E; n is this kernel's N. Tight bounds keep the output tile's
    # dynamic-stride extent (rows * n * 4 bytes) inside what the AMDGPU fragment store accepts (rows 2^20 x n 2^18 failed).
    max_rows = 8192 * KU + TILE * E
    rep("[range(%rows_arg, 64, 8192), multiple_of(%rows_arg, 64)]", f"[range(%rows_arg, 64, {max_rows}), multiple_of(%rows_arg, 64)]")
    rep("[range(%n_arg, 64, 262144), multiple_of(%n_arg, 64)]", f"[range(%n_arg, 64, {N}), multiple_of(%n_arg, 64)]")
    rep("  %origin = index.constant 0 : offset\n", "  %origin = index.constant 0 : offset\n  %xrows = index.assume %xrows_arg [range(%xrows_arg, 1, 1048576)] : index\n")
    # skip tiles of no expert; expert weight offset
    rep("  %workitem_id = kernel.workitem.id<x> : index\n", f"""  %ti_view = buffer.view %tile_info[%origin] : buffer -> view<[%row_tile_count]x2xi32>
  %tile_expert = view.load %ti_view[%row_group, 0] : view<[%row_tile_count]x2xi32> -> i32
  %c0_i32g = scalar.constant 0 : i32
  %tile_used = scalar.cmpi sge, %tile_expert, %c0_i32g : i32
  scf.if %tile_used {{
  %cEm1g = scalar.constant {E - 1} : i32
  %e_lo = scalar.minsi %tile_expert, %cEm1g : i32
  %e_b = scalar.assume %e_lo [range(%e_lo, 0, {E - 1})] : i32
  %expert = index.cast %e_b : i32 to index
  %expert_bytes = index.constant {2 * eb if fused else eb} : offset
  %expert_off = index.scale %expert, %expert_bytes : index, offset -> offset
  %workitem_id = kernel.workitem.id<x> : index
""")
    rep("  %w_row_origin = index.scale %bounded_w_out_row, %row_bytes : index, offset -> offset\n",
        "  %w_row_origin0 = index.scale %bounded_w_out_row, %row_bytes : index, offset -> offset\n  %w_row_origin = index.add %w_row_origin0, %expert_off : offset\n")
    if fmt2:   # the up weight's own expert stride
        rep("  %w2_row_origin = index.scale %bounded_w_out_row, %row_bytes2 : index, offset -> offset\n",
            f"""  %w2_row_origin0 = index.scale %bounded_w_out_row, %row_bytes2 : index, offset -> offset
  %expert_bytes2 = index.constant {K // SB[fmt2] * FMT[fmt2] * N} : offset
  %expert_off2 = index.scale %expert, %expert_bytes2 : index, offset -> offset
  %w2_row_origin = index.add %w2_row_origin0, %expert_off2 : offset
""")
    elif fused:   # the up weight's dequant (gen_gemm.dequant16 out "deq1") reads the expert's up rows
        assert mode == "swiglu" and "index.add %w_row_origin, %deq1_" in text
        text = text.replace("  %w_row_origin = index.add %w_row_origin0, %expert_off : offset\n",
                            f"  %w_row_origin = index.add %w_row_origin0, %expert_off : offset\n  %up_bytes = index.constant {eb} : offset\n"
                            "  %w2_row_origin = index.add %w_row_origin, %up_bytes : offset\n")
        text = text.replace("index.add %w_row_origin, %deq1_", "index.add %w2_row_origin, %deq1_")
    rep("  %x_view = buffer.view %x[%origin] : buffer -> view<[%rows]x[%k]xf16>", "  %x_view = buffer.view %x[%origin] : buffer -> view<[%xrows]x[%k]xf16>")
    rep("view<[%rows]x[%k]xf16>", "view<[%xrows]x[%k]xf16>", text.count("view<[%rows]x[%k]xf16>"))
    rep("view<[%rows]x2xf32>", "view<[%xrows]x2xf32>", text.count("view<[%rows]x2xf32>"))
    if mode == "swiglu":
        gather = lambda pre, row_expr, out: f"""  %{pre}_prow_v = {row_expr}
  %{pre}_rm_rows = index.mul %row_tile_count, %c64 : index
  %{pre}_prow = index.assume %{pre}_prow_v [lt(%{pre}_prow_v, %{pre}_rm_rows)] : index
  %{pre}_rm_view = buffer.view %rowmap[%origin] : buffer -> view<[%{pre}_rm_rows]xi32>
  %{pre}_a32 = view.load %{pre}_rm_view[%{pre}_prow] : view<[%{pre}_rm_rows]xi32> -> i32
  %{pre}_valid = scalar.cmpi sge, %{pre}_a32, %c0_i32g : i32
  %{pre}_ac = scalar.maxsi %{pre}_a32, %c0_i32g : i32
  %{pre}_ab = scalar.assume %{pre}_ac [range(%{pre}_ac, 0, 1048575)] : i32
  %{pre}_a = index.cast %{pre}_ab : i32 to index
  %{pre}_cKU = index.constant {KU} : index
  %{pre}_t = index.div %{pre}_a, %{pre}_cKU : index
  %{out} = index.assume %{pre}_t [lt(%{pre}_t, %xrows)] : index
"""
        rep("  %x_row = index.add %row_origin, %stage_row : index\n  %bounded_x_row = index.assume %x_row [lt(%x_row, %rows)] : index\n",
            gather("gx", "index.add %row_origin, %stage_row : index", "bounded_x_row"))
        rep("    %x_half = vector.load %x_view[%bounded_x_row, %x_col] : view<[%xrows]x[%k]xf16> -> vector<16xf16>\n",
            """    %x_half_raw = vector.load %x_view[%bounded_x_row, %x_col] : view<[%xrows]x[%k]xf16> -> vector<16xf16>
    %zero16h = vector.splatf 0.0 : vector<16xf16>
    %x_half = scf.select %gx_valid, %x_half_raw, %zero16h : vector<16xf16>
""")
        rep("    %inv_row = index.assume %inv_row_value [lt(%inv_row_value, %rows)] : index\n",
            gather("gi", "index.add %inv_row_value, %c0 : index", "inv_row"))
    else:
        rep("  %bounded_x_row = index.assume %x_row [lt(%x_row, %rows)] : index", "  %bounded_x_row = index.assume %x_row [lt(%x_row, %xrows)] : index")
        rep("    %inv_row = index.assume %inv_row_value [lt(%inv_row_value, %rows)] : index", "    %inv_row = index.assume %inv_row_value [lt(%inv_row_value, %xrows)] : index")
    rep("  kernel.return\n}\n", "  }\n  kernel.return\n}\n")
    if os.environ.get("MOE_SKIP_EMPTY", "1") not in ("", "0"):
        text = _skip_empty_waves(text)
    if os.environ.get("MOE_PREFETCH", "1") not in ("", "0"):
        text = _prefetch_stages(text)
    if mode in os.environ.get("MOE_N_FASTEST", "swiglu,store").split(","):
        # output-column tiles fastest, on by default (MOE_N_FASTEST=0 off): consecutive workgroups share one expert row
        # tile, so A and that expert's weights stay in L2. Prefill +74 % at 1k on Qwen3.6-35B-A3B (lfm2moe: +24-30 %);
        # the same tiles in another order, so the same results
        rep("workgroups(%row_tiles, %out_tiles, %c1)", "workgroups(%out_tiles, %row_tiles, %c1)")
        rep("  %row_group_id = kernel.workgroup.id<x> : index\n  %out_group_id = kernel.workgroup.id<y> : index",
            "  %row_group_id = kernel.workgroup.id<y> : index\n  %out_group_id = kernel.workgroup.id<x> : index")
    if bias or (act and act != "silu"):
        text = _gemm_bias_act(text, mode, N, E, bias, act)
    if f16_chain() and not bias and not act:
        text = _f16o_out(text, name, mode).replace(f'export("{name}") @{name}(', f'export("{name}_f16o") @{name}_f16o(', 1)
    import gen_gemm_rdna4
    return text + "\n" + gen_gemm_rdna4.twin(text) if gen_gemm_rdna4.enabled() else text   # the gfx12 twin K_rdna4 beside K


def combine_sorted(H, KU, acc=False):
    """y[t] (+)= sum_k w[t, k] ys[pos[t, k]], one workgroup per token looping over 256-channel blocks, so a token's
    KU expert rows are read whole and at once (with a workgroup per (token, block) and tokens fastest, each row was
    fetched in H/256 pieces far apart: Qwen3.5-35B-A3B, 1k tokens, 10 % of the prefill). The row loads are
    unconditional (a dead assignment reads row 0 and selects 0) so they are in flight together."""
    return f"""
kernel.def export("g_moe_combine_sorted") @g_moe_combine_sorted(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %rows_arg: index, %ys: buffer, %pos: buffer, %wts: buffer, %y: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 1048576)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %c0b = index.constant 0 : index
  %c1b = index.constant 1 : index
  %cb = index.constant {(H + 255) // 256} : index
  %c256 = index.constant 256 : index
  scf.for %blk_id = [%c0b to %cb step %c1b] {{
  %boff = index.mul %blk_id, %c256 : index
  %c_raw = index.add %thread_id, %boff : index
  %cH = index.constant {H} : index
  %in = index.cmp ult, %c_raw, %cH : index
  scf.if %in {{
    %ch = index.assume %c_raw [range(%c_raw, 0, {H - 1})] : index
    %zero = index.constant 0 : offset
    %zero_f = scalar.constant 0.0 : f32
    %c0_i32 = scalar.constant 0 : i32
    %ys_view = buffer.view %ys[%zero] : buffer -> view<[%rows]x{H}xf32>
    %pos_view = buffer.view %pos[%zero] : buffer -> view<[%tokens]x{KU}xi32>
    %w_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>
    %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>
""" + (f"    %y_old = view.load %y_view[%token, %ch] : view<[%tokens]x{H}xf32> -> f32\n" if acc else "") + "\n".join(f"""    %w{k} = view.load %w_view[%token, {k}] : view<[%tokens]x{KU}xf32> -> f32
    %p{k} = view.load %pos_view[%token, {k}] : view<[%tokens]x{KU}xi32> -> i32
    %ok{k} = scalar.cmpi sge, %p{k}, %c0_i32 : i32
    %pc{k} = scalar.maxsi %p{k}, %c0_i32 : i32
    %pb{k} = scalar.assume %pc{k} [range(%pc{k}, 0, 1048575)] : i32
    %pi{k} = index.cast %pb{k} : i32 to index
    %pr{k} = index.assume %pi{k} [lt(%pi{k}, %rows)] : index
    %vv{k} = view.load %ys_view[%pr{k}, %ch] : view<[%rows]x{H}xf32> -> f32
    %v{k} = scf.select %ok{k}, %vv{k}, %zero_f : f32
    %a{k} = scalar.fmaf %w{k}, %v{k}, {("%y_old" if acc else "%zero_f") if k == 0 else f"%a{k - 1}"} : f32""" for k in range(KU)) + f"""
    view.store %a{KU - 1}, %y_view[%token, %ch] : f32, view<[%tokens]x{H}xf32>
  }}
  }}
  kernel.return
}}
"""



def combine_sorted16_chain(H, KU, acc=False, gated=False):
    """g_moe_combine_sorted16 (f16_chain): combine_sorted over f16 expert rows, 4 channels per lane (vector loads), one workgroup per
    token. gated: the shared_gated form (y = sg[t] * y + sum_k w_k ys_k; needs acc)."""
    assert H % 1024 == 0, H
    assert acc or not gated
    nb = H // 1024
    sig = "%wts: buffer, %sg: buffer, %y: buffer" if gated else "%wts: buffer, %y: buffer"
    L = [f"""
kernel.def export("g_moe_combine_sorted16") @g_moe_combine_sorted16(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %rows_arg: index, %ys: buffer, %pos: buffer, {sig}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 1048576)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %c4 = index.constant 4 : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero4 = vector.splatf 0.0 : vector<4xf32>
  %ys_view = buffer.view %ys[%zero] : buffer -> view<[%rows]x{H}xf16>
  %pos_view = buffer.view %pos[%zero] : buffer -> view<[%tokens]x{KU}xi32>
  %w_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>
  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %lane4 = index.mul %thread_id, %c4 : index"""]
    if gated:
        L.append("""  %sg_view = buffer.view %sg[%zero] : buffer -> view<[%tokens]xf32>
  %sg_t = view.load %sg_view[%token] : view<[%tokens]xf32> -> f32
  %sg_v = vector.splat %sg_t : vector<4xf32>""")
    for k in range(KU):
        L.append(f"""  %w{k} = view.load %w_view[%token, {k}] : view<[%tokens]x{KU}xf32> -> f32
  %p{k} = view.load %pos_view[%token, {k}] : view<[%tokens]x{KU}xi32> -> i32
  %ok{k} = scalar.cmpi sge, %p{k}, %c0_i32 : i32
  %wv{k} = vector.splat %w{k} : vector<4xf32>
  %pc{k} = scalar.maxsi %p{k}, %c0_i32 : i32
  %pb{k} = scalar.assume %pc{k} [range(%pc{k}, 0, 1048575)] : i32
  %pi{k} = index.cast %pb{k} : i32 to index
  %pr{k} = index.assume %pi{k} [lt(%pi{k}, %rows)] : index""")
    for blk in range(nb):
        L.append(f"""  %bo{blk} = index.constant {blk * 1024} : index
  %cr{blk} = index.add %lane4, %bo{blk} : index
  %ch{blk} = index.assume %cr{blk} [range(%cr{blk}, 0, {H - 4}), multiple_of(%cr{blk}, 4)] : index""")
        if acc:
            L.append(f"  %yo{blk} = vector.load %y_view[%token, %ch{blk}] : view<[%tokens]x{H}xf32> -> vector<4xf32>")
            if gated:
                L.append(f"  %ys{blk} = vector.mulf %yo{blk}, %sg_v : vector<4xf32>")
        start = (f"%ys{blk}" if gated else f"%yo{blk}") if acc else "%zero4"
        for k in range(KU):
            L.append(f"""  %vh{blk}_{k} = vector.load %ys_view[%pr{k}, %ch{blk}] : view<[%rows]x{H}xf16> -> vector<4xf16>
  %vx{blk}_{k} = vector.extf %vh{blk}_{k} : vector<4xf16> to vector<4xf32>
  %vf{blk}_{k} = scf.select %ok{k}, %vx{blk}_{k}, %zero4 : vector<4xf32>
  %a{blk}_{k} = vector.fmaf %wv{k}, %vf{blk}_{k}, {start if k == 0 else f"%a{blk}_{k - 1}"} : vector<4xf32>""")
        L.append(f"  vector.store %a{blk}_{KU - 1}, %y_view[%token, %ch{blk}] : vector<4xf32>, view<[%tokens]x{H}xf32>")
    L.append("  kernel.return\n}\n")
    return "\n".join(L)


# ---- qwen4exp fork routing path for GEMM-shape epochs (cfg moe.route_gemm, opt-in; gen_llm wires it): the router as a WMMA GEMM
# over the f16 row-scaled hidden rows (h16 + s_h: the operand the expert GEMMs already read) into f32 logits, then a per-token
# top-k kernel on those logits, instead of g_moe_route_tr(_live) recomputing the dot products from the f32 rows; and the shared
# expert gate from the same f16 rows (g_moe_shared_gate_f16_lv). Softmax / top-k / normalization as g_moe_route (gating 1, norm):
# only the logits' operand rounding differs (h as f16 x row scale, the router rounded to f16).
# LIVENESS: these kernels (as the fork wrote them) read the token info as [tokens] x 2 i32 and test word 0 >= 0. The record is
# [tokens] x 4 (row, position, live, span), so token t tests word 2 t (the row of token t / 2, or the live flag of token
# (t - 1) / 2). Padding is the tail of an epoch, so this only ever skips padding, never a live token: fewer skips, same results.
# info_fix=True reads the record as the _lv kernels do (word 2 of token t, != 0).
RG_M, RG_N, RG_K, RG_WG = 128, 64, 64, 256   # route GEMM tile: tokens x experts per workgroup, k step, lanes (8 waves: 4 M x 2 N)
RG_PAD = 8                                     # LDS row padding (f16 elements) of the A / B tiles
TK_WAVES = 8                                   # g_moe_topk_live / g_moe_shared_gate_f16_lv: one token per wave, 8 waves per workgroup


def _info_words(info_fix):
    return (4, 2, "ne") if info_fix else (2, 0, "sge")


def _live_tag(tok, ind, info_fix, ok):
    """The per-token liveness test of the fork's route kernels (see the LIVENESS note)."""
    w, col, cmp_ = _info_words(info_fix)
    return (f"{ind}%info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x{w}xi32>\n"
            f"{ind}%tag = view.load %info_view[{tok}, {col}] : view<[%tokens]x{w}xi32> -> i32\n"
            f"{ind}%c0_i32 = scalar.constant 0 : i32\n"
            f"{ind}{ok} = scalar.cmpi {cmp_}, %tag, %c0_i32 : i32\n")


def route_gemm_live(H, E, wty="bf16", arch="rdna3", info_fix=False):
    """g_moe_route_gemm_live (arch rdna3, target(@rdna3)) / g_moe_route_gemm_live_rdna4: rt_lg[t, e] = h16[t, :] . W[e, :] (f32
    accumulate of f16 x f16, unscaled: g_moe_topk_live applies the row's inverse scale). Workgroup (n, m) computes the 128-token x
    64-expert tile (4 x 2 waves of 32 x 32, 16 x 16 WMMA fragments) over k steps of 64 through LDS (router rows rounded to f16); a
    workgroup whose 128 tokens are all padding returns. %rt_lg must hold ceil(tokens / 128) * 128 rows of E f32 (unguarded stores).
    Launch [tokens](tokens, h16 [tokens, H] f16, W [E, H] bf16|f32 (view<E*H x wty>), rt_lg [*, E] f32, info)."""
    assert arch in ("rdna3", "rdna4") and wty in ("bf16", "f32")
    assert E % RG_N == 0 and H % RG_K == 0, f"route GEMM: E {E} % {RG_N}, H {H} % {RG_K}"
    W8 = RG_WG // 32
    MW, NW = 4, 2                       # wave grid over the tile
    assert MW * NW == W8 and RG_M == MW * 32 and RG_N == NW * 32
    AT, BT = RG_WG // RG_M, RG_WG // RG_N   # lanes per A row (2 x 32 f16), per B row (4 x 16 values)
    AV, BV = RG_K // AT, RG_K // BT
    assert AV == 32 and BV == 16
    LD = RG_K + RG_PAD
    a_bytes, b_bytes = RG_M * LD * 2, RG_N * LD * 2
    FH = "vector<16xf16>" if arch == "rdna3" else "vector<8xf16>"
    name = "g_moe_route_gemm_live" + ("_rdna4" if arch == "rdna4" else "")
    w4, col, cmp_ = _info_words(info_fix)
    nl = "\n"
    NB = BV // 4
    bload = []
    for j in range(NB):
        bk = "%bk0_r = index.add %k0, %b_c : index" if j == 0 else f"%bk{j}_r = index.add %bk0, %c{4 * j} : index"
        bload.append(f"      {bk}\n      %bk{j} = index.assume %bk{j}_r [range(%bk{j}_r, {4 * j}, {H - BV + 4 * j}), multiple_of(%bk{j}_r, {BV if j == 0 else 4})] : index")
    if wty == "bf16":
        wl = ([f"      %wb{j} = vector.load %w_view[%b_e, %bk{j}] : view<{E}x{H}xbf16> -> vector<4xbf16>" for j in range(NB)]
              + [f"      %wf{j} = vector.extf %wb{j} : vector<4xbf16> to vector<4xf32>" for j in range(NB)])
    else:
        wl = [f"      %wf{j} = vector.load %w_view[%b_e, %bk{j}] : view<{E}x{H}xf32> -> vector<4xf32>" for j in range(NB)]
    wl += [f"      %wh{j} = vector.fptrunc %wf{j} : vector<4xf32> to vector<4xf16>" for j in range(NB)]
    bcol = ["%b_c"] + [f"%b_c_{4 * j}" for j in range(1, NB)]
    wl += [f"      vector.store %wh{j}, %b_lds[%b_r, {bcol[j]}] : vector<4xf16>, view<{RG_N}x{LD}xf16>" for j in range(NB)]
    mma = []
    prev = {"00": "%p00", "01": "%p01", "10": "%p10", "11": "%p11"}
    for s in range(RG_K // 16):
        mma.append(f"""      %af0_{s} = vector.fragment.load<lhs> %a_lds[%mr0, %c{16 * s}] shape [%c16, %c16] : view<{RG_M}x{LD}xf16> -> {FH}
      %af1_{s} = vector.fragment.load<lhs> %a_lds[%mr1, %c{16 * s}] shape [%c16, %c16] : view<{RG_M}x{LD}xf16> -> {FH}
      %bf0_{s} = vector.fragment.load<rhs> %b_t[%c{16 * s}, %nc0] shape [%c16, %c16] : view<{LD}x{RG_N}xf16, %b_tl> -> {FH}
      %bf1_{s} = vector.fragment.load<rhs> %b_t[%c{16 * s}, %nc1] shape [%c16, %c16] : view<{LD}x{RG_N}xf16, %b_tl> -> {FH}""")
        for i in "01":
            for j in "01":
                mma.append(f"      %m{i}{j}_{s} = vector.mma %af{i}_{s}, %bf{j}_{s}, {prev[i + j]} : {FH}, {FH}, vector<8xf32>")
                prev[i + j] = f"%m{i}{j}_{s}"
    last = RG_K // 16 - 1
    consts = sorted({1, AT, BT, 8, *(4 * j for j in range(1, NB)), 16, 32, *(16 * s for s in range(1, RG_K // 16)), RG_K, LD, RG_M})
    return f"""kernel.def target(@{arch}) export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c{RG_M - 1} = index.constant {RG_M - 1} : index
  %c{RG_M} = index.constant {RG_M} : index
  %c{RG_WG} = index.constant {RG_WG} : index
  %n_tiles = index.constant {E // RG_N} : index
  %tp = index.add %tokens, %c{RG_M - 1} : index
  %m_tiles = index.div %tp, %c{RG_M} : index
  kernel.launch.config workgroups(%n_tiles, %m_tiles, %c1) workgroup_size(%c{RG_WG}, %c1, %c1) : index
}} launch(%tokens_arg: index, %h16: buffer, %w: buffer, %rt_lg: buffer, %info: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %n_wg = kernel.workgroup.id<x> : index
  %m_wg = kernel.workgroup.id<y> : index
  %c0 = index.constant 0 : index
{nl.join(f"  %c{c} = index.constant {c} : index" for c in consts)}
  %cH = index.constant {H} : index
  %cE = index.constant {E} : index
  %zero = index.constant 0 : offset
  %tok0 = index.mul %m_wg, %c{RG_M} : index
  %e0_raw = index.mul %n_wg, %c{RG_N} : index
  %e0 = index.assume %e0_raw [range(%e0_raw, 0, {E - RG_N}), multiple_of(%e0_raw, {RG_N})] : index
  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, {RG_WG - 1})] : index
  %wave_r = index.div %tid, %c32 : index
  %wave = index.assume %wave_r [range(%wave_r, 0, {W8 - 1})] : index

  // Live check: skip workgroup if all {RG_M} tokens are padding (info[t, 0] < 0)
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x{w4}xi32>
  %chk_r = index.rem %tid, %c{RG_M} : index
  %chk_t = index.add %tok0, %chk_r : index
  %chk_in = index.cmp ult, %chk_t, %tokens : index
  %chk_c = scf.select %chk_in, %chk_t, %c0 : index
  %chk_b = index.assume %chk_c [lt(%chk_c, %tokens)] : index
  %tag = view.load %info_view[%chk_b, {col}] : view<[%tokens]x{w4}xi32> -> i32
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %tag_ok = scalar.cmpi {cmp_}, %tag, %c0_i32 : i32
  %live_ok = scalar.andi %chk_in, %tag_ok : i1
  %live_i = scf.select %live_ok, %c1_i32, %c0_i32 : i32
  %any_live = kernel.workgroup.reduce<addi> %live_i : i32
  %is_live = scalar.cmpi sgt, %any_live, %c0_i32 : i32
  scf.if %is_live {{
    // {(a_bytes + b_bytes) // 1024} KB LDS: A[{RG_M}, {LD}]xf16 ({a_bytes} B) + B[{RG_N}, {LD}]xf16 ({b_bytes} B)
    %lds_bytes = index.constant {a_bytes + b_bytes} : offset
    %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
    %b_off = index.constant {a_bytes} : offset
    %a_lds = buffer.view %lds[%zero] : buffer -> view<{RG_M}x{LD}xf16>
    %b_lds = buffer.view %lds[%b_off] : buffer -> view<{RG_N}x{LD}xf16>
    %b_tl = encoding.layout.strided [%c1, %c{LD}] : encoding<layout>
    %b_t = buffer.view %lds[%b_off] : buffer -> view<{LD}x{RG_N}xf16, %b_tl>
    %h16_view = buffer.view %h16[%zero] : buffer -> view<[%tokens]x{H}xf16>
    %w_view = buffer.view %w[%zero] : buffer -> view<{E}x{H}x{wty}>

    // Cooperative A[{RG_M}, {RG_K}]: {AT} threads/row x {AV} f16 ({AV // 16} x vector<16xf16>)
    %a_r_raw = index.div %tid, %c{AT} : index
    %a_r = index.assume %a_r_raw [range(%a_r_raw, 0, {RG_M - 1})] : index
    %a_c2 = index.rem %tid, %c{AT} : index
    %a_c_raw = index.mul %a_c2, %c32 : index
    %a_c = index.assume %a_c_raw [range(%a_c_raw, 0, {RG_K - AV}), multiple_of(%a_c_raw, 32)] : index
    %a_c16_raw = index.add %a_c, %c16 : index
    %a_c16 = index.assume %a_c16_raw [range(%a_c16_raw, 16, {RG_K - 16}), multiple_of(%a_c16_raw, 16)] : index
    %a_tok_raw = index.add %tok0, %a_r : index
    %a_in = index.cmp ult, %a_tok_raw, %tokens : index
    %a_tok_c = scf.select %a_in, %a_tok_raw, %c0 : index
    %a_tok = index.assume %a_tok_c [lt(%a_tok_c, %tokens)] : index
    %zero16h = vector.splatf 0.0 : vector<16xf16>

    // Cooperative B[{RG_N}, {RG_K}]: {BT} threads/row x {BV} f32 ({NB} x vector<4xf32>) -> f16
    %b_r_raw = index.div %tid, %c{BT} : index
    %b_r = index.assume %b_r_raw [range(%b_r_raw, 0, {RG_N - 1})] : index
    %b_c4 = index.rem %tid, %c{BT} : index
    %b_c_raw = index.mul %b_c4, %c{BV} : index
    %b_c = index.assume %b_c_raw [range(%b_c_raw, 0, {RG_K - BV}), multiple_of(%b_c_raw, {BV})] : index
{nl.join(f"    %b_c_{4 * j} = index.add %b_c, %c{4 * j} : index" for j in range(1, NB))}
    %b_e_raw = index.add %e0, %b_r : index
    %b_e = index.assume %b_e_raw [range(%b_e_raw, 0, {E - 1})] : index

    // Wave tile coordinates: {MW} M-waves (rows {",".join(str(32 * i) for i in range(MW))}) x {NW} N-waves (cols {",".join(str(32 * i) for i in range(NW))})
    %mw_r = index.div %wave, %c{NW} : index
    %mw = index.assume %mw_r [range(%mw_r, 0, {MW - 1})] : index
    %nw_r = index.rem %wave, %c{NW} : index
    %nw = index.assume %nw_r [range(%nw_r, 0, {NW - 1})] : index
    %mr0_r = index.mul %mw, %c32 : index
    %mr0 = index.assume %mr0_r [range(%mr0_r, 0, {RG_M - 32}), multiple_of(%mr0_r, 32)] : index
    %mr1_r = index.add %mr0, %c16 : index
    %mr1 = index.assume %mr1_r [range(%mr1_r, 16, {RG_M - 16}), multiple_of(%mr1_r, 16)] : index
    %nc0_r = index.mul %nw, %c32 : index
    %nc0 = index.assume %nc0_r [range(%nc0_r, 0, {RG_N - 32}), multiple_of(%nc0_r, 32)] : index
    %nc1_r = index.add %nc0, %c16 : index
    %nc1 = index.assume %nc1_r [range(%nc1_r, 16, {RG_N - 16}), multiple_of(%nc1_r, 16)] : index

    %z8_raw = vector.splatf 0.0 : vector<8xf32>
    %z8 = vector.fragment<result> %z8_raw shape [%c16, %c16] : vector<8xf32>

    %acc00, %acc01, %acc10, %acc11 = scf.for %k0 = [%c0 to %cH step %c{RG_K}](
        %p00 = %z8 : vector<8xf32>, %p01 = %z8 : vector<8xf32>,
        %p10 = %z8 : vector<8xf32>, %p11 = %z8 : vector<8xf32>
    ) -> (vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>) {{
      %ak0_r = index.add %k0, %a_c : index
      %ak0 = index.assume %ak0_r [range(%ak0_r, 0, {H - 32}), multiple_of(%ak0_r, 16)] : index
      %ak1_r = index.add %k0, %a_c16 : index
      %ak1 = index.assume %ak1_r [range(%ak1_r, 16, {H - 16}), multiple_of(%ak1_r, 16)] : index
      %av0_raw = vector.load %h16_view[%a_tok, %ak0] : view<[%tokens]x{H}xf16> -> vector<16xf16>
      %av1_raw = vector.load %h16_view[%a_tok, %ak1] : view<[%tokens]x{H}xf16> -> vector<16xf16>
      %av0 = scf.select %a_in, %av0_raw, %zero16h : vector<16xf16>
      %av1 = scf.select %a_in, %av1_raw, %zero16h : vector<16xf16>
      vector.store %av0, %a_lds[%a_r, %a_c] : vector<16xf16>, view<{RG_M}x{LD}xf16>
      vector.store %av1, %a_lds[%a_r, %a_c16] : vector<16xf16>, view<{RG_M}x{LD}xf16>

{nl.join(bload)}
{nl.join(wl)}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{nl.join(mma)}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.yield %m00_{last}, %m01_{last}, %m10_{last}, %m11_{last} : vector<8xf32>, vector<8xf32>, vector<8xf32>, vector<8xf32>
    }}

    // Store [{RG_M}, {RG_N}]xf32 tile into %rt_lg (allocated rounded up to multiple of {RG_M} rows so no OOB!)
    %y_layout = encoding.layout.strided [%cE, %c1] : encoding<layout>
    %tile_first = index.madd %tok0, %cE, %e0 : index
    %four = index.constant 4 : offset
    %tile_off = index.scale %tile_first, %four : index, offset -> offset
    %y_view = buffer.view %rt_lg[%tile_off] : buffer -> view<{RG_M}x{RG_N}xf32, %y_layout>
""" + "".join(f"    vector.fragment.store<result> %acc{i}{j}, %y_view[%mr{i}, %nc{j}] shape [%c16, %c16] : vector<8xf32>, view<{RG_M}x{RG_N}xf32, %y_layout>\n"
              for i in "01" for j in "01") + """  }
  kernel.return
}
"""


def _wave_kernel_head(name, args, consts, tid, info_fix):
    """Config + prologue of the one-token-per-wave kernels (g_moe_topk_live, g_moe_shared_gate_f16_lv) up to the live token's body."""
    nl = "\n"
    return f"""kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c{TK_WAVES - 1} = index.constant {TK_WAVES - 1} : index
  %c{TK_WAVES} = index.constant {TK_WAVES} : index
  %c{32 * TK_WAVES} = index.constant {32 * TK_WAVES} : index
  %tp = index.add %tokens, %c{TK_WAVES - 1} : index
  %wg = index.div %tp, %c{TK_WAVES} : index
  kernel.launch.config workgroups(%wg, %c1, %c1) workgroup_size(%c{32 * TK_WAVES}, %c1, %c1) : index
}} launch(%tokens_arg: index, {args}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %wg_id = kernel.workgroup.id<x> : index
  {tid} = kernel.workitem.id<x> : index
  %tid = index.assume {tid} [range({tid}, 0, {32 * TK_WAVES - 1})] : index
{nl.join(consts)}
  %zero = index.constant 0 : offset
  %wave_r = index.div %tid, %c32 : index
  %wave = index.assume %wave_r [range(%wave_r, 0, {TK_WAVES - 1})] : index
  %lane_r = index.rem %tid, %c32 : index
  %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %first = index.cmp eq, %lane, %c0 : index
  %tok_v = index.madd %wg_id, %c{TK_WAVES}, %wave : index
  %tok_in = index.cmp ult, %tok_v, %tokens : index
  scf.if %tok_in {{
    %tok = index.assume %tok_v [lt(%tok_v, %tokens)] : index
{_live_tag("%tok", "    ", info_fix, "%is_live")}    scf.if %is_live {{
"""


def _topk_lines(E, KU, load, ind):
    """The per-token body of g_moe_topk_live (one wave, lane l holds experts l + 32 j): logits LOAD(j) (an f32 op for expert
    %be{j}) times %inv_s -> softmax -> KU picks -> (lines, the first lane's stores of %ids_view / %wts_view at %tok).
    Shared with g_moe_route_topk_live, so both pick bit-identically."""
    NE = E // 32
    L = []
    for j in range(NE):
        L.append(f"""      %ce{j} = index.constant {32 * j} : index
      %be{j}_r = index.add %lane, %ce{j} : index
      %be{j} = index.assume %be{j}_r [range(%be{j}_r, {32 * j}, {32 * j + 31})] : index
      %id{j} = index.cast %be{j} : index to i32
      %raw{j} = {load(j)}
      %lgt{j} = scalar.mulf %raw{j}, %inv_s : f32""")
    L += ["      %lm1 = scalar.maxnumf %lgt0, %lgt1 : f32"] + [f"      %lm{j} = scalar.maxnumf %lm{j - 1}, %lgt{j} : f32" for j in range(2, NE)]
    L.append(f"      %rmax = kernel.subgroup.reduce<maxnumf> %lm{NE - 1} : f32")
    for j in range(NE):
        L.append(f"""      %sh{j} = scalar.subf %lgt{j}, %rmax : f32
      %ex{j} = scalar.expf<afn> %sh{j} : f32
      %es{j} = scalar.addf {"%zero_f" if j == 0 else f"%es{j - 1}"}, %ex{j} : f32""")
    L.append(f"      %rsum = kernel.subgroup.reduce<addf> %es{NE - 1} : f32")
    L += [f"      %pr{j} = scalar.divf %ex{j}, %rsum : f32" for j in range(NE)]
    cur = [f"%pr{j}" for j in range(NE)]
    for r in range(KU):
        L.append(f"      %km{r}_1 = scalar.maxnumf {cur[0]}, {cur[1]} : f32")
        L += [f"      %km{r}_{j} = scalar.maxnumf %km{r}_{j - 1}, {cur[j]} : f32" for j in range(2, NE)]
        L.append(f"      %best{r} = kernel.subgroup.reduce<maxnumf> %km{r}_{NE - 1} : f32")
        for j in range(NE):
            L.append(f"""      %eq{r}_{j} = scalar.cmpf oeq, {cur[j]}, %best{r} : f32
      %ci{r}_{j} = scf.select %eq{r}_{j}, %id{j}, %big_id : i32
      %mi{r}_{j} = scalar.minsi {"%big_id" if j == 0 else f"%mi{r}_{j - 1}"}, %ci{r}_{j} : i32""")
        L.append(f"      %win{r} = kernel.subgroup.reduce<minsi> %mi{r}_{NE - 1} : i32")
        if r < KU - 1:   # the last pick removes nothing
            for j in range(NE):
                L.append(f"""      %rm{r}_{j} = scalar.cmpi eq, %id{j}, %win{r} : i32
      %nv{r}_{j} = scf.select %rm{r}_{j}, %removed, {cur[j]} : f32""")
            cur = [f"%nv{r}_{j}" for j in range(NE)]
    L.append("      %ws1 = scalar.addf %best0, %best1 : f32")
    L += [f"      %ws{k} = scalar.addf %ws{k - 1}, %best{k} : f32" for k in range(2, KU)]
    L.append(f"      %wden = scalar.maxnumf %ws{KU - 1}, %min_sum : f32")
    st = "\n".join(f"""        %nw{k} = scalar.divf %best{k}, %wden : f32
        view.store %win{k}, %ids_view[%tok, {k}] : i32, view<[%tokens]x{KU}xi32>
        view.store %nw{k}, %wts_view[%tok, {k}] : f32, view<[%tokens]x{KU}xf32>""" for k in range(KU))
    if ind != "      ":
        L = ["\n".join(ind + ln[6:] if ln.startswith("      ") else ln for ln in x.split("\n")) for x in L]
        st = "\n".join(ind + "  " + ln[8:] if ln.startswith("        ") else ln for ln in st.split("\n"))
    return L, st


def topk_live(E, KU, info_fix=False):
    """g_moe_topk_live: per token (one wave), the logits rt_lg[t, :] (g_moe_route_gemm_live) times the row's inverse scale
    s_h[t, 1] -> softmax over the E experts -> KU rounds of (max, lowest index among the maxima, remove it) -> ids[t, k] and
    wts[t, k] = p_k / max(sum_k p_k, 2^-14) (llama.cpp softmax gating + norm_w with its clamp; g_moe_route gating 1, norm).
    Lane l holds experts l + 32 j (j < E / 32). Padding tokens are skipped (see the LIVENESS note).
    Launch [tokens](tokens, rt_lg [*, E] f32, s_h [tokens, 2] f32 (scale, inverse), ids [tokens, KU] i32, wts [tokens, KU] f32, info)."""
    assert E % 32 == 0 and E // 32 >= 2 and KU >= 2, f"topk_live: E {E} a multiple of 32 (>= 64), KU {KU} >= 2"
    L, st = _topk_lines(E, KU, lambda j: f"view.load %lg_view[%tok, %be{j}] : view<[%tokens]x{E}xf32> -> f32", "      ")
    consts = ["  %c0 = index.constant 0 : index", "  %c1 = index.constant 1 : index", f"  %c{TK_WAVES} = index.constant {TK_WAVES} : index",
              "  %c32 = index.constant 32 : index"]
    nl = "\n"
    return _wave_kernel_head("g_moe_topk_live", "%rt_lg: buffer, %s_h: buffer, %ids: buffer, %wts: buffer, %info: buffer", consts, "%tid_raw", info_fix) + f"""      %lg_view = buffer.view %rt_lg[%zero] : buffer -> view<[%tokens]x{E}xf32>
      %s_view = buffer.view %s_h[%zero] : buffer -> view<[%tokens]x2xf32>
      %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]x{KU}xi32>
      %wts_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>
      %inv_s = view.load %s_view[%tok, %c1] : view<[%tokens]x2xf32> -> f32
      %removed = scalar.constant -3.0e38 : f32
      %big_id = scalar.constant 1000000 : i32
      %zero_f = scalar.constant 0.0 : f32
      %min_sum = scalar.constant 6.103515625e-05 : f32
{nl.join(L)}
      scf.if %first {{
{st}
      }}
    }}
  }}
  kernel.return
}}
"""


RT_M = 32   # g_moe_route_topk_live: tokens per workgroup
RT_PASS = 16   # g_moe_route_topk_live: tokens per top-k pass through LDS (16 or 32)


def route_topk_live(H, E, KU, wty="bf16", PR=None):
    """g_moe_route_topk_live (gfx11): g_moe_route_gemm_live + g_moe_topk_live in one launch, bit-identical to the pair. Workgroup m
    holds RT_M tokens x all E experts (E / 32 waves; wave w the experts [32 w, 32 w + 32) as RT_M / 16 x 2 WMMA fragments). Per k
    step of 64: the token rows (f16) go through a double-buffered LDS stage (one barrier per step), the router rows come straight from
    global into registers (lane l: expert row l % 16 of each fragment, 16 consecutive k, rounded to f16 as the GEMM's LDS copy), and
    both are prefetched one step ahead; k runs in steps of 16 in order, so every logit is the same chain of f16 x f16 -> f32 WMMAs.
    The logits tile then goes to LDS ([RT_M, E] f32, over the stage buffers) and wave w runs g_moe_topk_live's body
    (_topk_lines) on tokens w, w + E / 32, ... A workgroup whose tokens are all padding returns; padding tokens are skipped
    (info word 2 != 0, as info_fix). No %rt_lg.
    Launch [tokens](tokens, h16 [tokens, H] f16, W [E, H] bf16|f32, s_h [tokens, 2] f32, ids [tokens, KU] i32, wts [tokens, KU] f32, info)."""
    M = RT_M
    PR = PR or RT_PASS
    assert PR in (16, 32) and M % PR == 0
    assert wty in ("bf16", "f32", "f16") and M == 32 and E % 32 == 0 and E // 32 == 8 and H % 64 == 0 and H // 64 >= 2 and KU >= 2
    NWV = E // 32
    WG = 32 * NWV
    MF = M // 16
    EP = E                                   # logits row (f32): unpadded, so the tile is 32 KiB (4 workgroups per WGP)
    LD = 64 + 8                              # A stage row (f16), padded
    st_bytes = M * LD * 2
    lds_bytes = max(PR * EP * 4, 2 * st_bytes)   # the logits go through LDS PR tokens at a time
    assert lds_bytes <= 65536 and M * 64 == WG * 8
    nl = "\n"
    S = 4                                    # k16 substeps per step (64 values)
    WT = f"vector<16x{wty}>"
    accs = [(i, j) for i in range(MF) for j in range(2)]
    wregs = [(j, s) for j in range(2) for s in range(S)]
    V8 = ", ".join("vector<8xf32>" for _ in accs)

    def wload(kb, pfx, ind):
        out = []
        for j, s in wregs:
            out.append(f"{ind}%{pfx}k{j}{s}_r = index.add {kb}, %c{16 * s} : index\n"
                       f"{ind}%{pfx}k{j}{s} = index.assume %{pfx}k{j}{s}_r [range(%{pfx}k{j}{s}_r, {16 * s}, {H - 64 + 16 * s}), multiple_of(%{pfx}k{j}{s}_r, 16)] : index\n"
                       f"{ind}%{pfx}w{j}{s} = vector.load %w_view[%b_e{j}, %{pfx}k{j}{s}] : view<{E}x{H}x{wty}> -> {WT}")
        return out

    def aload(kb, pfx, ind):
        return [f"{ind}%{pfx}ak_r = index.add {kb}, %a_c : index",
                f"{ind}%{pfx}ak = index.assume %{pfx}ak_r [range(%{pfx}ak_r, 0, {H - 8}), multiple_of(%{pfx}ak_r, 8)] : index",
                f"{ind}%{pfx}ar = vector.load %h16_view[%a_tok, %{pfx}ak] : view<[%tokens]x{H}xf16> -> vector<8xf16>",
                f"{ind}%{pfx}a = scf.select %a_in, %{pfx}ar, %zero8h : vector<8xf16>"]

    body = []
    # prefetch the next step (the last step reloads step 0: harmless, never used)
    body += [f"      %kn_r = index.add %k0, %c64 : index",
             f"      %has_n = index.cmp ult, %kn_r, %cH : index",
             f"      %kn_s = scf.select %has_n, %kn_r, %c0 : index",
             f"      %kn = index.assume %kn_s [range(%kn_s, 0, {H - 64}), multiple_of(%kn_s, 64)] : index"]
    body += aload("%kn", "n", "      ")
    nxt = wload("%kn", "n", "      ")   # each router register is reloaded for the next step right after its last use
    # this step: A from LDS buffer %buf, W from the carried registers
    body += [f"      %st_i = index.div %k0, %c64 : index",
             f"      %buf_r = index.rem %st_i, %c2 : index",
             f"      %buf = index.assume %buf_r [range(%buf_r, 0, 1)] : index",
             f"      %boff = index.scale %buf, %stb : index, offset -> offset",
             f"      %a_cur = buffer.view %lds[%boff] : buffer -> view<{M}x{LD}xf16>"]
    prev = {(i, j): f"%p{i}{j}" for i, j in accs}
    for s in range(S):
        body += [f"      %af{i}_{s} = vector.fragment.load<lhs> %a_cur[%cm{i}, %c{16 * s}] shape [%c16, %c16] : view<{M}x{LD}xf16> -> vector<16xf16>" for i in range(MF)]
        for j in range(2):
            if wty == "bf16":
                body.append(f"      %bx{j}_{s} = vector.extf %pw{j}{s} : {WT} to vector<16xf32>")
                body.append(f"      %bh{j}_{s} = vector.fptrunc %bx{j}_{s} : vector<16xf32> to vector<16xf16>")
            elif wty == "f32":
                body.append(f"      %bh{j}_{s} = vector.fptrunc %pw{j}{s} : vector<16xf32> to vector<16xf16>")
            bh = f"%pw{j}{s}" if wty == "f16" else f"%bh{j}_{s}"
            body.append(f"      %rb{j}_{s} = vector.fragment<rhs> {bh} shape [%c16, %c16] : vector<16xf16>")
        for i, j in accs:
            body.append(f"      %m{i}{j}_{s} = vector.mma %af{i}_{s}, %rb{j}_{s}, {prev[(i, j)]} : vector<16xf16>, vector<16xf16>, vector<8xf32>")
            prev[(i, j)] = f"%m{i}{j}_{s}"
        body += [nxt[wregs.index((j, s))] for j in range(2)]
    # publish the next step's A into the other buffer, one barrier
    body += [f"      %nbuf_r = index.sub %c1, %buf : index",
             f"      %nboff = index.scale %nbuf_r, %stb : index, offset -> offset",
             f"      %a_nxt = buffer.view %lds[%nboff] : buffer -> view<{M}x{LD}xf16>",
             f"      vector.store %na, %a_nxt[%a_r, %a_c] : vector<8xf16>, view<{M}x{LD}xf16>",
             f"      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)",
             f"      scf.yield {', '.join(prev[a] for a in accs)}, {', '.join(f'%nw{j}{s}' for j, s in wregs)} : {V8}, {', '.join(WT for _ in wregs)}"]
    pre = aload("%c0", "f", "    ") + wload("%c0", "f", "    ")
    L, st = _topk_lines(E, KU, lambda j: f"view.load %lg_lds[%r, %be{j}] : view<{PR}x{EP}xf32> -> f32", "          ")
    # Top-k: the U = 16 / (E / 32) tokens a wave owns per 16-token pass run as U interleaved copies of the body (independent
    # chains of subgroup reductions; each copy's arithmetic is g_moe_topk_live's), stores guarded per token.
    U = PR // NWV
    import re as _re
    ext = {"%lane", "%inv_s", "%zero_f", "%removed", "%big_id", "%min_sum", "%lg_lds", "%r", "%tok", "%ids_view", "%wts_view", "%first"}
    defs = set(_re.findall(r"(%\w+) = ", "\n".join(L))) - ext
    def ren(txt, u):
        return _re.sub(r"%\w+", lambda m: m.group(0) + f"_u{u}" if m.group(0) in defs or m.group(0) in ("%r", "%tok", "%inv_s") else m.group(0), txt)
    LU = [[ren(x, u) for x in L] for u in range(U)]
    body_t = []
    for k in range(len(L)):
        for u in range(U):
            body_t.append(LU[u][k])
    epi = []
    NP = M // PR
    for i in range(NP):   # PR tokens at a time: their fragments -> LDS -> top-k (U tokens per wave)
        epi += [f"    vector.fragment.store<result> %acc{f}{j}, %y_view[%cm{f - i * (PR // 16)}, %n{j}] shape [%c16, %c16] : vector<8xf32>, view<{PR}x{EP}xf32, %y_layout>"
                for f in range(i * (PR // 16), (i + 1) * (PR // 16)) for j in range(2)]
        epi.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
        hd = []
        for u in range(U):
            hd.append(f"""    %cq{i}_{u} = index.constant {NWV * u} : index
    %r_r{i}_{u} = index.add %wave, %cq{i}_{u} : index
    %r_u{u}_{i} = index.assume %r_r{i}_{u} [range(%r_r{i}_{u}, 0, {PR - 1})] : index
    %tr{i}_{u} = index.add %tok0, %r_u{u}_{i} : index
    %tv{i}_{u} = index.add %tr{i}_{u}, %cp{i} : index
    %ti{i}_{u} = index.cmp ult, %tv{i}_{u}, %tokens : index
    %tc{i}_{u} = scf.select %ti{i}_{u}, %tv{i}_{u}, %c0 : index
    %tok_u{u}_{i} = index.assume %tc{i}_{u} [lt(%tc{i}_{u}, %tokens)] : index
    %tg{i}_{u} = view.load %info_view[%tok_u{u}_{i}, 2] : view<[%tokens]x4xi32> -> i32
    %tl{i}_{u} = scalar.cmpi ne, %tg{i}_{u}, %c0_i32 : i32
    %ok{i}_{u} = scalar.andi %ti{i}_{u}, %tl{i}_{u} : i1
    %st{i}_{u} = scalar.andi %ok{i}_{u}, %first : i1
    %inv_s_u{u}_{i} = view.load %s_view[%tok_u{u}_{i}, %c1] : view<[%tokens]x2xf32> -> f32""")
        bt = "\n".join(body_t)
        sts = []
        for u in range(U):
            sts.append(f"    scf.if %st{i}_{u} {{\n" + "\n".join("  " + ln[10:] if ln.startswith("            ") else ln for ln in ren(st, u).split("\n")) + "\n    }")
        blk = "\n".join(hd) + "\n" + bt + "\n" + "\n".join(sts)
        # pass i: names of the shared body get a pass suffix too
        blk = _re.sub(r"(%\w+_u\d)\b(?!_)", lambda m: m.group(1) + f"_{i}", blk)
        epi.append(blk)
        if i < NP - 1:
            epi.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    epi = nl.join(epi)
    return f"""kernel.def export("g_moe_route_topk_live") @g_moe_route_topk_live(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c{M - 1} = index.constant {M - 1} : index
  %c{M} = index.constant {M} : index
  %c{WG} = index.constant {WG} : index
  %tp = index.add %tokens, %c{M - 1} : index
  %m_tiles = index.div %tp, %c{M} : index
  kernel.launch.config workgroups(%m_tiles, %c1, %c1) workgroup_size(%c{WG}, %c1, %c1) : index
}} launch(%tokens_arg: index, %h16: buffer, %w: buffer, %s_h: buffer, %ids: buffer, %wts: buffer, %info: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %m_wg = kernel.workgroup.id<x> : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c48 = index.constant 48 : index
  %c64 = index.constant 64 : index
  %c{EP} = index.constant {EP} : index
  %stb = index.constant {st_bytes} : offset
  %cH = index.constant {H} : index
  %zero = index.constant 0 : offset
  %tok0 = index.mul %m_wg, %c{M} : index
  %tid_raw = kernel.workitem.id<x> : index
  %tid = index.assume %tid_raw [range(%tid_raw, 0, {WG - 1})] : index
  %wave_r = index.div %tid, %c32 : index
  %wave = index.assume %wave_r [range(%wave_r, 0, {NWV - 1})] : index
  %lane_r = index.rem %tid, %c32 : index
  %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %lid_r = index.rem %lane, %c16 : index
  %lid = index.assume %lid_r [range(%lid_r, 0, 15)] : index
  %first = index.cmp eq, %lane, %c0 : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  // Live check: skip the workgroup if all {M} tokens are padding (info[t, 2] == 0)
  %chk_r = index.rem %tid, %c{M} : index
  %chk_t = index.add %tok0, %chk_r : index
  %chk_in = index.cmp ult, %chk_t, %tokens : index
  %chk_c = scf.select %chk_in, %chk_t, %c0 : index
  %chk_b = index.assume %chk_c [lt(%chk_c, %tokens)] : index
  %wtag = view.load %info_view[%chk_b, 2] : view<[%tokens]x4xi32> -> i32
  %tag_ok = scalar.cmpi ne, %wtag, %c0_i32 : i32
  %live_ok = scalar.andi %chk_in, %tag_ok : i1
  %live_i = scf.select %live_ok, %c1_i32, %c0_i32 : i32
  %any_live = kernel.workgroup.reduce<addi> %live_i : i32
  %is_any = scalar.cmpi sgt, %any_live, %c0_i32 : i32
  scf.if %is_any {{
    // {lds_bytes} B LDS: two A stages [{M}, {LD}] f16 during the GEMM, then the logits [{M}, {EP}] f32
    %lds_bytes = index.constant {lds_bytes} : offset
    %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
    %h16_view = buffer.view %h16[%zero] : buffer -> view<[%tokens]x{H}xf16>
    %w_view = buffer.view %w[%zero] : buffer -> view<{E}x{H}x{wty}>
    %zero8h = vector.splatf 0.0 : vector<8xf16>
    // A stage: thread t loads row t / 8, k (t % 8) * 8 .. + 8
    %a_r_raw = index.div %tid, %c8 : index
    %a_r = index.assume %a_r_raw [range(%a_r_raw, 0, {M - 1})] : index
    %a_c8 = index.rem %tid, %c8 : index
    %a_c_raw = index.mul %a_c8, %c8 : index
    %a_c = index.assume %a_c_raw [range(%a_c_raw, 0, 56), multiple_of(%a_c_raw, 8)] : index
    %a_t_raw = index.add %tok0, %a_r : index
    %a_in = index.cmp ult, %a_t_raw, %tokens : index
    %a_t_c = scf.select %a_in, %a_t_raw, %c0 : index
    %a_tok = index.assume %a_t_c [lt(%a_t_c, %tokens)] : index
{nl.join(f"    %cm{i} = index.constant {16 * i} : index" for i in range(MF) if i)}
    %cm0 = index.constant 0 : index
    %n0_r = index.mul %wave, %c32 : index
    %n0 = index.assume %n0_r [range(%n0_r, 0, {E - 32}), multiple_of(%n0_r, 32)] : index
    %b_e0_r = index.add %n0, %lid : index
    %b_e0 = index.assume %b_e0_r [range(%b_e0_r, 0, {E - 17})] : index
    %b_e1_r = index.add %b_e0, %c16 : index
    %b_e1 = index.assume %b_e1_r [range(%b_e1_r, 16, {E - 1})] : index
    %n1_r = index.add %n0, %c16 : index
    %n1 = index.assume %n1_r [range(%n1_r, 16, {E - 16}), multiple_of(%n1_r, 16)] : index
{nl.join(pre)}
    %a_first = buffer.view %lds[%zero] : buffer -> view<{M}x{LD}xf16>
    vector.store %fa, %a_first[%a_r, %a_c] : vector<8xf16>, view<{M}x{LD}xf16>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %z8_raw = vector.splatf 0.0 : vector<8xf32>
    %z8 = vector.fragment<result> %z8_raw shape [%c16, %c16] : vector<8xf32>
    {", ".join(f"%acc{i}{j}" for i, j in accs)}, {", ".join(f"%_w{j}{s}" for j, s in wregs)} = scf.for %k0 = [%c0 to %cH step %c64](
        {", ".join(f"%p{i}{j} = %z8 : vector<8xf32>" for i, j in accs)},
        {", ".join(f"%pw{j}{s} = %fw{j}{s} : {WT}" for j, s in wregs)}
    ) -> ({V8}, {", ".join(WT for _ in wregs)}) {{
{nl.join(body)}
    }}
    %y_layout = encoding.layout.strided [%c{EP}, %c1] : encoding<layout>
    %y_view = buffer.view %lds[%zero] : buffer -> view<{PR}x{EP}xf32, %y_layout>
    %lg_lds = buffer.view %lds[%zero] : buffer -> view<{PR}x{EP}xf32>
{nl.join(f"    %cp{i} = index.constant {PR * i} : index" for i in range(M // PR))}
    %s_view = buffer.view %s_h[%zero] : buffer -> view<[%tokens]x2xf32>
    %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]x{KU}xi32>
    %wts_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>
    %removed = scalar.constant -3.0e38 : f32
    %big_id = scalar.constant 1000000 : i32
    %zero_f = scalar.constant 0.0 : f32
    %min_sum = scalar.constant 6.103515625e-05 : f32
{epi}
  }}
  kernel.return
}}
"""


SG_VEC = 4   # g_moe_shared_gate_f16_lv: f16 vector width per load; each lane reads 2 x SG_VEC values per step


def shared_gate_f16_lv(H, info_fix=False):
    """g_moe_shared_gate_f16_lv: sg[t] = sigmoid((h16[t, :] . w) * s_h[t, 1]) from the f16 row-scaled hidden row (one wave per token,
    each lane 8 values per 256-value step, f32 accumulate), for live tokens of GEMM epochs (padding skipped, see the LIVENESS note):
    g_moe_shared_gate_f32(_lv) without the f32 row. Launch [tokens](tokens, h16 [tokens, H] f16, s_h [tokens, 2] f32, w [H] f32,
    sg [tokens] f32, info)."""
    LV = 2 * SG_VEC          # values per lane per step
    STEP = 32 * LV           # values per wave step
    assert H % STEP == 0, f"shared_gate_f16_lv: H {H} % {STEP}"
    consts = ["  %c0 = index.constant 0 : index", "  %c1 = index.constant 1 : index", f"  %c{SG_VEC} = index.constant {SG_VEC} : index",
              f"  %c{LV} = index.constant {LV} : index", "  %c32 = index.constant 32 : index", f"  %c{STEP} = index.constant {STEP} : index",
              f"  %cH = index.constant {H} : index"]
    V = f"vector<{SG_VEC}xf16>"
    VF = f"vector<{SG_VEC}xf32>"
    return _wave_kernel_head("g_moe_shared_gate_f16_lv", "%h16: buffer, %s_h: buffer, %w: buffer, %sg: buffer, %info: buffer", consts, "%tid_r", info_fix) + f"""      %h_view = buffer.view %h16[%zero] : buffer -> view<[%tokens]x{H}xf16>
      %s_view = buffer.view %s_h[%zero] : buffer -> view<[%tokens]x2xf32>
      %w_view = buffer.view %w[%zero] : buffer -> view<{H}xf32>
      %sg_view = buffer.view %sg[%zero] : buffer -> view<[%tokens]xf32>
      %zero_f = scalar.constant 0.0 : f32
      %l8 = index.mul %lane, %c{LV} : index
      %sum = scf.for %b = [%c0 to %cH step %c{STEP}](%acc = %zero_f : f32) -> (f32) {{
        %c0_r = index.add %b, %l8 : index
        %ch0 = index.assume %c0_r [range(%c0_r, 0, {H - LV}), multiple_of(%c0_r, {LV})] : index
        %c4_r = index.add %ch0, %c{SG_VEC} : index
        %ch4 = index.assume %c4_r [range(%c4_r, {SG_VEC}, {H - SG_VEC}), multiple_of(%c4_r, {SG_VEC})] : index
        %xh0 = vector.load %h_view[%tok, %ch0] : view<[%tokens]x{H}xf16> -> {V}
        %xh1 = vector.load %h_view[%tok, %ch4] : view<[%tokens]x{H}xf16> -> {V}
        %xf0 = vector.extf %xh0 : {V} to {VF}
        %xf1 = vector.extf %xh1 : {V} to {VF}
        %wf0 = vector.load %w_view[%ch0] : view<{H}xf32> -> {VF}
        %wf1 = vector.load %w_view[%ch4] : view<{H}xf32> -> {VF}
        %d0 = vector.dotf<reassoc|contract> %xf0, %wf0, %acc : {VF}, {VF}, f32
        %d1 = vector.dotf<reassoc|contract> %xf1, %wf1, %d0 : {VF}, {VF}, f32
        scf.yield %d1 : f32
      }}
      %dot = kernel.subgroup.reduce<addf> %sum : f32
      scf.if %first {{
        %inv_s = view.load %s_view[%tok, %c1] : view<[%tokens]x2xf32> -> f32
        %z = scalar.mulf %dot, %inv_s : f32
        %g = scalar.logisticf<afn> %z : f32
        view.store %g, %sg_view[%tok] : f32, view<[%tokens]xf32>
      }}
    }}
  }}
  kernel.return
}}
"""


_ROUTE_A32 = r"""kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c31 = index.constant 31 : index
  %c32 = index.constant 32 : index
  %c256 = index.constant 256 : index
  %n_tiles = index.constant {NT} : index
  %rt0 = index.add %tokens, %c31 : index
  %batches = index.div %rt0, %c32 : index
  kernel.launch.config workgroups(%n_tiles, %batches, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %input_arg: buffer, %weight_arg: buffer, %logits_arg: buffer, %info: buffer) {{
  %input, %weight, %logits = buffer.assume.noalias %input_arg, %weight_arg, %logits_arg : buffer, buffer, buffer
  %capacity = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %end = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %inputs = index.constant {H} : index
  %experts = index.constant {E} : index
  %o0 = index.constant 0 : offset
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index %c16 = index.constant 16 : index %c32 = index.constant 32 : index %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %wgx = kernel.workgroup.id<x> : index %wgy = kernel.workgroup.id<y> : index
  %first_m = index.mul %wgy, %c32 : index %first_n = index.mul %wgx, %c256 : index
  %tid0 = kernel.workitem.id<x> : index
  %chk_r = index.rem %tid0, %c32 : index
  %chk_t = index.add %first_m, %chk_r : index
  %chk_in = index.cmp ult, %chk_t, %end : index
  %chk_c = scf.select %chk_in, %chk_t, %c0 : index
  %chk_b = index.assume %chk_c [lt(%chk_c, %capacity)] : index
  %info_view = buffer.view %info[%o0] : buffer -> view<[%capacity]x4xi32>
  %wtag = view.load %info_view[%chk_b, 2] : view<[%capacity]x4xi32> -> i32
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %tag_ok = scalar.cmpi ne, %wtag, %c0_i32 : i32
  %live_ok = scalar.andi %chk_in, %tag_ok : i1
  %live_i = scf.select %live_ok, %c1_i32, %c0_i32 : i32
  %any_live = kernel.workgroup.reduce<addi> %live_i : i32
  %live_m = scalar.cmpi sgt, %any_live, %c0_i32 : i32
  scf.if %live_m {{
    %tid = kernel.workitem.id<x> : index %wave = kernel.subgroup.id : index %lane = kernel.subgroup.lane.id : index
    %lid = index.rem %lane, %c16 : index %x_r_in_8 = index.div %lid, %c2 : index %lhalf = index.div %lane, %c16 : index
    %lds_b = index.constant 8448 : offset
    %a_lds = buffer.alloca<workgroup> align(16) %lds_b : buffer
    %a_v = buffer.view %a_lds[%o0] : buffer -> view<2x8x33x8xf16>
    %ar = index.div %tid, %c8 : index %ak = index.rem %tid, %c8 : index %ak_off = index.mul %ak, %c8 : index
    %gm_a = index.add %first_m, %ar : index %vm_a = index.cmp ult, %gm_a, %end : index
    %sm_a0 = scf.select %vm_a, %gm_a, %c0 : index %sm_a = index.assume %sm_a0 [ge(%sm_a0, 0), lt(%sm_a0, %capacity)] : index
    %in_v = buffer.view %input[%o0] : buffer -> view<[%capacity]x[%inputs]xf16>
    %w_eb = index.constant 2 : offset %w_rb = index.scale %inputs, %w_eb : index, offset -> offset
    %in_m8 = index.sub %inputs, %c8 : index %in_m16 = index.sub %inputs, %c16 : index
    %k_steps = index.constant {KS} : index
    %z8 = vector.splatf 0.0 : vector<8xf16> %z16 = vector.splatf 0.0 : vector<16xbf16>
    %acc_seed = vector.splatf 0.0 : vector<4x8xf32> %w_seed4 = vector.splatf 0.0 : vector<4x16xbf16>
    %w_col = index.madd %wave, %c32, %first_n : index %my_n = index.add %w_col, %lane : index
    %vn = index.cmp ult, %my_n, %experts : index %sn0 = scf.select %vn, %my_n, %c0 : index
    %sn = index.assume %sn0 [ge(%sn0, 0), lt(%sn0, %experts)] : index
    %wo = index.scale %sn, %w_rb : index, offset -> offset
    %wr = buffer.view %weight[%wo] : buffer -> view<[%inputs]xbf16>
    %ak_b0 = index.assume %ak_off [ge(%ak_off, 0), le(%ak_off, %in_m8)] : index
    %av0 = vector.load %in_v[%sm_a, %ak_b0] : view<[%capacity]x[%inputs]xf16> -> vector<8xf16>
    %fa0 = scf.select %vm_a, %av0, %z8 : vector<8xf16>
    %fw0 = scf.for %p = [%c0 to %c4 step %c1](%wb = %w_seed4 : vector<4x16xbf16>) -> (vector<4x16xbf16>) unroll schedule(linear) {{
      %pk = index.mul %p, %c16 : index %pk_b = index.assume %pk [ge(%pk, 0), le(%pk, %in_m16)] : index
      %wv = vector.load %wr[%pk_b] : view<[%inputs]xbf16> -> vector<16xbf16>
      %ws = scf.select %vn, %wv, %z16 : vector<16xbf16>
      %wn = vector.insert %ws into %wb[%p] : vector<16xbf16>, vector<4x16xbf16> scf.yield %wn : vector<4x16xbf16>
    }}
    %tot, %_pa, %_pw = scf.for %ks = [%c0 to %k_steps step %c1](
        %acc_s = %acc_seed : vector<4x8xf32>, %pa = %fa0 : vector<8xf16>, %pw = %fw0 : vector<4x16xbf16>
    ) -> (vector<4x8xf32>, vector<8xf16>, vector<4x16xbf16>) {{
        %pbuf = index.rem %ks, %c2 : index
        vector.store %pa, %a_v[%pbuf, %ak, %ar, 0] : vector<8xf16>, view<2x8x33x8xf16>
        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
        %nks0 = index.add %ks, %c1 : index %has_n = index.cmp ult, %nks0, %k_steps : index
        %nks = scf.select %has_n, %nks0, %c0 : index %nkb = index.mul %nks, %c64 : index
        %gk0 = index.add %nkb, %ak_off : index %gk_b = index.assume %gk0 [ge(%gk0, 0), le(%gk0, %in_m8)] : index
        %av_n = vector.load %in_v[%sm_a, %gk_b] : view<[%capacity]x[%inputs]xf16> -> vector<8xf16>
        %na = scf.select %vm_a, %av_n, %z8 : vector<8xf16>
        %nw = scf.for %p = [%c0 to %c4 step %c1](%wb = %w_seed4 : vector<4x16xbf16>) -> (vector<4x16xbf16>) unroll schedule(linear) {{
          %pk0 = index.madd %p, %c16, %nkb : index %pk_b = index.assume %pk0 [ge(%pk0, 0), le(%pk0, %in_m16)] : index
          %wv = vector.load %wr[%pk_b] : view<[%inputs]xbf16> -> vector<16xbf16>
          %ws = scf.select %vn, %wv, %z16 : vector<16xbf16>
          %wn = vector.insert %ws into %wb[%p] : vector<16xbf16>, vector<4x16xbf16> scf.yield %wn : vector<4x16xbf16>
        }}
        %nacc_s = scf.for %p = [%c0 to %c4 step %c1](%ca = %acc_s : vector<4x8xf32>) -> (vector<4x8xf32>) unroll schedule(linear) {{
          %ws = vector.extract %pw[%p] : vector<4x16xbf16> -> vector<16xbf16>
          %wsf = vector.extf %ws : vector<16xbf16> to vector<16xf32>
          %wsh = vector.fptrunc %wsf : vector<16xf32> to vector<16xf16>
          %rw = vector.fragment<rhs> %wsh shape [%c16, %c16] : vector<16xf16>
          %ck0 = index.mul %p, %c2 : index %ck1 = index.add %ck0, %c1 : index
          %t = scf.for %mc = [%c0 to %c4 step %c1](%aa = %ca : vector<4x8xf32>) -> (vector<4x8xf32>) unroll schedule(linear) {{
            %row = index.madd %mc, %c8, %x_r_in_8 : index
            %q0 = vector.load %a_v[%pbuf, %ck0, %row, 0] : view<2x8x33x8xf16> -> vector<8xf16>
            %q1 = vector.load %a_v[%pbuf, %ck1, %row, 0] : view<2x8x33x8xf16> -> vector<8xf16>
            %x16 = vector.concat<0> %q0, %q1 : vector<8xf16>, vector<8xf16> -> vector<16xf16>
            %lx = vector.fragment<lhs> %x16 shape [%c16, %c16] : vector<16xf16>
            %old = vector.extract %aa[%mc] : vector<4x8xf32> -> vector<8xf32>
            %pr = vector.fragment<init> %old shape [%c16, %c16] : vector<8xf32>
            %dn = vector.mma %lx, %rw, %pr : vector<16xf16>, vector<16xf16>, vector<8xf32>
            %nu = vector.insert %dn into %aa[%mc] : vector<8xf32>, vector<4x8xf32> scf.yield %nu : vector<4x8xf32>
          }}
          scf.yield %t : vector<4x8xf32>
        }}
        scf.yield %nacc_s, %na, %nw : vector<4x8xf32>, vector<8xf16>, vector<4x16xbf16>
    }}
    %out_v = buffer.view %logits[%o0] : buffer -> view<[%capacity]x[%experts]xf32>
    scf.if %vn {{
      scf.for %mc = [%c0 to %c4 step %c1] unroll schedule(linear) {{
        %fv = vector.extract %tot[%mc] : vector<4x8xf32> -> vector<8xf32> %mb = index.madd %mc, %c8, %first_m : index
        scf.for %el = [%c0 to %c8 step %c1] unroll schedule(linear) {{
          %row = index.add %mb, %el : index %ok = index.cmp ult, %row, %end : index
          scf.if %ok {{
            %rb = index.assume %row [ge(%row, 0), lt(%row, %capacity)] : index
            %val = vector.extract %fv[%el] : vector<8xf32> -> f32 view.store %val, %out_v[%rb, %sn] : f32, view<[%capacity]x[%experts]xf32>
          }}
        }}
      }}
    }}
  }}
  kernel.return
}}
"""


def route_gemm_a32(H, E):
    """g_moe_route_gemm_a32 (gfx11, choice moe.route.prefill_a32): the prefill router GEMM as one 32-token x 256-expert tile per
    workgroup (the UD-XL q4_route_sk8_32x256 shape without its K slices): 8 waves, wave w owns experts [32 w, 32 w + 32) as 2 x 2
    16x16 fragments; the 32 x 64 h16 stage goes through a double-buffered LDS tile (one barrier per k64 step, the next stage in
    registers), each lane streams its expert row (bf16, rounded to f16 in registers) one stage ahead. One f16 x f16 -> f32 WMMA chain
    per logit in k16 order from 0: bit-identical to g_moe_route_gemm_live. A workgroup whose 32 rows are all padding (info word 2 ==
    0) returns; only rows < tokens are stored. Launch [tokens](tokens, h16 [tokens, H] f16, W [E, H] bf16 (view<E*H x bf16>), rt_lg [*, E] f32, info)."""
    assert E % 256 == 0 and H % 64 == 0
    return _ROUTE_A32.format(name="g_moe_route_gemm_a32", NT=E // 256, H=H, E=E, KS=H // 64)


def route_gemm_group(router, rty, ind="    ", h16="%h16", logits="%rt_lg", info="%info"):
    """gen_llm launch lines of the GEMM-epoch router: a dual_target.py launch group, so the pass turns it into
    template.apply<@grpN_g_moe_route_gemm_live_rdna4> with an @rdna3 provider launching g_moe_route_gemm_live and an @rdna4 one
    launching g_moe_route_gemm_live_rdna4 (the fork's grp2 / grp7 wrappers). rty: the router parameter's view type
    (view<E*Hxbf16> on Strix with the f32e -> bf16_copy prep, view<E*Hxf32> without it)."""
    sig = f"[index](index, buffer, {rty}, buffer, buffer)"
    a = f"[%t](%t, {h16}, {router}, {logits}, {info}) : {sig}"
    return (f"{ind}// dual-group: rdna4 kernel.launch @g_moe_route_gemm_live_rdna4{a}\n"
            f"{ind}kernel.launch @g_moe_route_gemm_live{a}\n"
            f"{ind}// dual-group: end\n")


def moe_route_gemm_kernels(H, E, KU, wty, shared_f16=False, info_fix=False):
    """Every kernel of the option (cfg moe.route_gemm): the router GEMM and its gfx12 twin, the top-k, and (shared_f16: Strix, where
    the shared expert's gate reads the f16 rows) g_moe_shared_gate_f16_lv."""
    return "\n".join([route_gemm_live(H, E, wty, "rdna3", info_fix), route_gemm_live(H, E, wty, "rdna4", info_fix), topk_live(E, KU, info_fix)]
                     + ([shared_gate_f16_lv(H, info_fix)] if shared_f16 else []))



# ---- numpy references of the route-GEMM path (numpy imported lazily)
def ref_g_moe_route_gemm_live(h16, W):
    """g_moe_route_gemm_live(_rdna4): logits [tokens, E] f32 = f16(h16) [tokens, H] @ f16(W)^T (W [E, H] bf16 or f32, rounded to f16
    in LDS), f32 accumulate, unscaled (the row scale is applied by g_moe_topk_live). Padding tiles are left unwritten."""
    import numpy as np
    return (np.asarray(h16, np.float16).astype(np.float32) @ np.asarray(W, np.float32).astype(np.float16).astype(np.float32).T)


def ref_g_moe_topk_live(logits, inv_s, KU):
    """g_moe_topk_live: z = logits * inv_s (s_h[:, 1]), p = softmax(z) over the E experts, the KU largest p (ties: lowest index),
    weights p_k / max(sum_k p_k, 2^-14) (llama.cpp LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX + norm_w, qwen4exp.cpp build_moe_ffn).
    Returns (ids [tokens, KU] i32, wts [tokens, KU] f32)."""
    import numpy as np
    z = np.asarray(logits, np.float32) * np.asarray(inv_s, np.float32)[:, None]
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    ids = np.argsort(-p, -1, kind="stable")[:, :KU].astype(np.int32)
    top = np.take_along_axis(p, ids, -1)
    return ids, (top / np.maximum(top.sum(-1, keepdims=True), np.float32(2.0 ** -14))).astype(np.float32)


def ref_g_moe_shared_gate_f16_lv(h16, inv_s, w):
    """g_moe_shared_gate_f16_lv: sg [tokens] = sigmoid((f16 h16 [tokens, H] . w [H] f32) * inv_s) (the shared expert's gate,
    qwen4exp.cpp ffn_gate_inp_shexp + ggml_sigmoid), for live tokens."""
    import numpy as np
    zz = (np.asarray(h16, np.float16).astype(np.float32) @ np.asarray(w, np.float32)) * np.asarray(inv_s, np.float32)
    return (1 / (1 + np.exp(-zz))).astype(np.float32)
