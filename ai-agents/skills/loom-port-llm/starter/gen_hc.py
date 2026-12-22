"""Hyper-connection (HC) pointwise kernels of the qwen4exp port (Qwen4-35B-A3B, Qwen3.8-Flash-Next geometry family).

qwen4exp keeps HC parallel residual streams per token ([HC x H], stream s = columns s*H .. s*H+H-1) in place of the
pre-norm residual (llama.cpp qwen4exp.cpp build_hc_mix / build_hc_combine). One layer half (attention or FFN) is

    xn      = rmsnorm_per_stream(x) * w_norm                    (w_norm [HC*H], the converter folded 1 + w)
    lo|inj  = (W_down_inject @ xn) / HC                         (W_down_inject: rank rows of down, then HC inject rows)
    gate    = W_up @ silu(lo)                                   ([HC*H])
    mixed   = (1/HC) sum_s sigmoid(gate_s) * xn_s               ([H], the block input)
    y       = block(mixed)
    x_s    += y * 2 * sigmoid(inj_s)                            (combine)

and the fork splits it into these kernels (the GEMMs are gen_hc_gemm.py):

    g_hc_spread    x_s = e for every stream (hc_init: the residual starts as HC copies of the embedding)
    g_hc_pp*       [post: x_s += y * 2 sigmoid(inj_prev_s)] then xn = per-stream rmsnorm(x) * w (stored f32 / f16 / f16
                   K-tiled / f32 + int8 rows) and [inject: per-stream partial dots xn_s . iw_j -> pout[t, s, j]]
    g_hc_act*      silu(lo / HC) of the down projection (optionally summing k-split partials, int8 rows or a scaled f16 row)
    g_hc_mix*      mixed = (1/HC) sum_s sigmoid(m_s) * xn_s (optionally int8 rows of mixed)
    g_hc_post_pin  x_s += y * 2 sigmoid(inj_s) only (the last combine before an epoch ends)
    g_mtp_hc_concat cat[t, s] = [e_norm[t] ; h_norm[t, s]] (the MTP eh_proj input)
    g_split_qkv_gate  GDN fused qkv|z projection rows -> qkv rows + z rows
    g_mtp_hc_in, g_spec_rmsnorm_w: library kernels of the fork (not launched by the fork's programs)

Public API: emit(name, geo) -> kernel text; names(geo) -> supported names; ref_<kernel>(...) numpy references.

geo keys: hidden (H), hc (HC), rank (HC low rank), eps (rms eps), ssm_state, ssm_groups, ssm_inner (GDN: head dim, k heads,
v heads * head dim; only g_split_qkv_gate), ks (k-split count of the g_hcks GEMM, default 4).
QWEN4 / FLASH_NEXT are the two geometries this module is verified for.

Residual format (the fork's flag x16): the HC*H residual lives in F16 between kernels; every kernel loads f16, widens to
f32, computes in f32 and rounds back to f16 when it stores (llama.cpp keeps it F32). x16o: read the f16 residual, write
the combined f32 residual to a separate buffer (the last layer's output, read by the MTP head) and leave x16 untouched.
"""
import re

import numpy as np

# ---- design constants
WG = 256                 # lanes per workgroup
VEC = 4                  # f32 values per lane per access
SPAN = WG * VEC          # columns one workgroup pass covers
KT = 64                  # K tile of the kt layout: hn[k // KT][token][k % KT] (the g_hcmx / g_hcks GEMM input)
Q8_GROUP = 32            # int8 activation group (codes + (f16-rounded d, code sum) per 32 values)
Q8_LANES = Q8_GROUP // VEC
F16_LIMIT = 8192.0       # g_hc_act_ks_f16: rows whose max |value| exceeds this are scaled down before the f16 store
MAX_TOKENS = 8192        # index.assume upper bound of the token count
X16_PAD = 64             # geo x16_pad of choice prefill.hc.rebuild: f16 residual row stride HC*H + 64 (a 16 KiB stride was 2.4x slower)

QWEN4 = {"hidden": 2048, "hc": 4, "rank": 256, "eps": 9.999999974752427e-07, "ks": 4,
         "ssm_state": 128, "ssm_groups": 16, "ssm_inner": 4096}
FLASH_NEXT = {"hidden": 2560, "hc": 4, "rank": 320, "eps": 9.999999974752427e-07, "ks": 4,
              "ssm_state": 128, "ssm_groups": 16, "ssm_inner": 6144}


def _g(geo):
    H, HC, R = int(geo["hidden"]), int(geo["hc"]), int(geo["rank"])
    assert H % Q8_GROUP == 0, f"gen_hc: hidden {H} must be a multiple of {Q8_GROUP} (int8 groups, vector width)"
    assert R % Q8_GROUP == 0, f"gen_hc: rank {R} must be a multiple of {Q8_GROUP}"
    assert HC >= 2, "gen_hc: HC must be at least 2"
    assert (HC * H) % KT == 0
    eps = repr(float(np.float32(geo["eps"])))
    return H, HC, R, eps


def _f(x):
    return repr(float(x))


# ======================================================================================================================
# shared text pieces
# ======================================================================================================================
def _head_tok(name, params, tok="token", lane="lane"):
    """One workgroup per token, WG lanes."""
    t_id, l_id = ("tok_id", "tid_raw") if tok == "tok" else ("token_id", "lane_id")
    return (f'kernel.def export("{name}") @{name}(%tokens: index) {{\n'
            f"  %c1 = index.constant 1 : index\n"
            f"  %c{WG} = index.constant {WG} : index\n"
            f"  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c{WG}, %c1, %c1) : index\n"
            f"}} launch(%tokens_arg: index, {params}) {{\n"
            f"  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_TOKENS})] : index\n"
            f"  %{t_id} = kernel.workgroup.id<x> : index\n"
            f"  %{tok} = index.assume %{t_id} [lt(%{t_id}, %tokens)] : index\n"
            f"  %{l_id} = kernel.workitem.id<x> : index\n"
            f"  %{lane} = index.assume %{l_id} [range(%{l_id}, 0, {WG - 1})] : index\n")


def _head_stream(name, params, HC):
    """One workgroup per (token, stream): workgroup id = token * HC + s."""
    return (f'kernel.def export("{name}") @{name}(%tokens: index) {{\n'
            f"  %c1 = index.constant 1 : index\n"
            f"  %cs = index.constant {HC} : index\n"
            f"  %cL = index.constant {WG} : index\n"
            f"  %rows = index.mul %tokens, %cs : index\n"
            f"  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%cL, %c1, %c1) : index\n"
            f"}} launch(%tokens_arg: index, {params}) {{\n"
            f"  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_TOKENS})] : index\n"
            f"  %wg = kernel.workgroup.id<x> : index\n"
            f"  %ns_c = index.constant {HC} : index\n"
            f"  %token_id = index.div %wg, %ns_c : index\n"
            f"  %token = index.assume %token_id [lt(%token_id, %tokens)] : index\n"
            f"  %s_id = index.rem %wg, %ns_c : index\n"
            f"  %s = index.assume %s_id [range(%s_id, 0, {HC - 1})] : index\n"
            f"  %lane_id = kernel.workitem.id<x> : index\n"
            f"  %lane = index.assume %lane_id [range(%lane_id, 0, {WG - 1})] : index\n")


def _pass_lines(first, W):
    """Unrolled passes over W columns with lane column `first` + k * SPAN: [(k, offset, remaining columns or None)];
    the remaining count is set on a last, partial pass (W not a multiple of SPAN)."""
    out = []
    for k in range((W + SPAN - 1) // SPAN):
        rem = W - k * SPAN
        out.append((k, k * SPAN, rem if rem < SPAN else None))
    return out


def _ind(lines, n=2):
    return "".join((" " * n + ln if ln.strip() else ln) for ln in lines.splitlines(True))


def _guard(k, rem, first, body):
    """A partial last pass: only lanes whose column `first` < rem run `body` (no results)."""
    return (f"  %crem{k} = index.constant {rem} : index\n"
            f"  %tl{k} = index.cmp ult, {first}, %crem{k} : index\n"
            f"  scf.if %tl{k} {{\n" + _ind(body) + "  }\n")


def _q8_consts(W):
    G = W // Q8_GROUP
    return (f"  %q8_c0 = index.constant 0 : index\n"
            f"  %q8_c{VEC} = index.constant {VEC} : index\n"
            f"  %q8_c{Q8_GROUP} = index.constant {Q8_GROUP} : index\n"
            f"  %q8_127 = scalar.constant 127.0 : f32\n"
            + "".join(f"  %q8_d{d} = scalar.constant {d} : i32\n" for d in _q8_dists())
            + f"  %q8_w32 = scalar.constant 32 : i32\n"
            f"  %q8_zf = scalar.constant 0.0 : f32\n"
            f"  %q8_zi = scalar.constant 0 : i32\n"
            f"  %q8_zero4 = vector.splatf 0.0 : vector<{VEC}xf32>\n"
            f"  %q8_mbytes = index.constant {W} : offset\n"
            f"  %q8_moff = index.scale %tokens, %q8_mbytes : index, offset -> offset\n"
            f"  %q8_codes = buffer.view %hq[%zero] : buffer -> view<[%tokens]x{G}x{Q8_LANES}xi32>\n"
            f"  %q8_meta = buffer.view %hq[%q8_moff] : buffer -> view<[%tokens]x{G}x2xf32>\n")


def _q8_dists():
    d, out = 1, []
    while d < Q8_LANES:
        out.append(d)
        d *= 2
    return out


def _q8_lines(p, v, idx, W, i):
    """int8 rows of the f32 values `v` (VEC per lane, column idx): the Q8_LANES lanes of a group reduce max |v| and the code
    sum with xor shuffles (width 32), d = amax / 127, codes = round(v / d) (0 when amax == 0), the group's first lane
    stores (f32(f16(d)), code sum)."""
    G = W // Q8_GROUP
    s = f"{i}%{p}_a = vector.absf {v} : vector<4xf32>\n{i}%{p}_am = vector.reduce<maxnumf> %{p}_a, %q8_zf : vector<4xf32>, f32\n"
    prev = f"%{p}_am"
    for d in _q8_dists():
        s += (f"{i}%{p}_s{d}, %{p}_u{d} = kernel.subgroup.shuffle<xor> {prev}, %q8_d{d}, %q8_w32 : f32, i32, i32\n"
              f"{i}%{p}_m{d} = scalar.maxnumf {prev}, %{p}_s{d} : f32\n")
        prev = f"%{p}_m{d}"
    s += (f"{i}%{p}_d = scalar.divf {prev}, %q8_127 : f32\n"
          f"{i}%{p}_nz = scalar.cmpf one, {prev}, %q8_zf : f32\n"
          f"{i}%{p}_dv = vector.splat %{p}_d : vector<4xf32>\n"
          f"{i}%{p}_sc = vector.divf {v}, %{p}_dv : vector<4xf32>\n"
          f"{i}%{p}_rd = vector.roundf %{p}_sc : vector<4xf32>\n"
          f"{i}%{p}_nzv = vector.splat %{p}_nz : vector<4xi1>\n"
          f"{i}%{p}_rs = vector.select %{p}_nzv, %{p}_rd, %q8_zero4 : vector<4xf32>\n"
          f"{i}%{p}_q = vector.fptosi %{p}_rs : vector<4xf32> to vector<4xi8>\n"
          f"{i}%{p}_qw = vector.bitcast %{p}_q : vector<4xi8> to vector<1xi32>\n"
          f"{i}%{p}_g = index.div {idx}, %q8_c{Q8_GROUP} : index\n"
          f"{i}%{p}_gb = index.assume %{p}_g [range(%{p}_g, 0, {G - 1})] : index\n"
          f"{i}%{p}_gi = index.rem {idx}, %q8_c{Q8_GROUP} : index\n"
          f"{i}%{p}_wi = index.div %{p}_gi, %q8_c{VEC} : index\n"
          f"{i}%{p}_wb = index.assume %{p}_wi [range(%{p}_wi, 0, {Q8_LANES - 1})] : index\n"
          f"{i}vector.store %{p}_qw, %q8_codes[%token, %{p}_gb, %{p}_wb] : vector<1xi32>, view<[%tokens]x{G}x{Q8_LANES}xi32>\n"
          f"{i}%{p}_qi = vector.fptosi %{p}_rs : vector<4xf32> to vector<4xi32>\n"
          f"{i}%{p}_qs = vector.reduce<addi> %{p}_qi, %q8_zi : vector<4xi32>, i32\n"
          f"{i}%{p}_qf = scalar.sitofp %{p}_qs : i32 to f32\n")
    prev = f"%{p}_qf"
    for d in _q8_dists():
        s += (f"{i}%{p}_t{d}, %{p}_v{d} = kernel.subgroup.shuffle<xor> {prev}, %q8_d{d}, %q8_w32 : f32, i32, i32\n"
              f"{i}%{p}_a{d} = scalar.addf {prev}, %{p}_t{d} : f32\n")
        prev = f"%{p}_a{d}"
    s += (f"{i}%{p}_dh = scalar.fptrunc %{p}_d : f32 to f16\n"
          f"{i}%{p}_da = scalar.extf %{p}_dh : f16 to f32\n"
          f"{i}%{p}_first = index.cmp eq, %{p}_wi, %q8_c0 : index\n"
          f"{i}scf.if %{p}_first {{\n"
          f"{i}  %{p}_meta = vector.from_elements %{p}_da, {prev} : vector<2xf32>\n"
          f"{i}  vector.store %{p}_meta, %q8_meta[%token, %{p}_gb, %q8_c0] : vector<2xf32>, view<[%tokens]x{G}x2xf32>\n"
          f"{i}}}\n")
    return s


def _tok_prologue(zero_f=True):
    return ("  %zero = index.constant 0 : offset\n" + ("  %zero_f = scalar.constant 0.0 : f32\n" if zero_f else "")
            + f"  %c{VEC} = index.constant {VEC} : index\n  %c{SPAN} = index.constant {SPAN} : index\n"
            f"  %first = index.mul %lane, %c{VEC} : index\n")


def _loop(hi_name, hi, body, var="c", idx="cc"):
    return (f"  {hi_name} = index.constant {hi} : index\n"
            f"  scf.for %{var} = [%first to {hi_name} step %c{SPAN}] {{\n"
            f"    %{idx} = index.assume %{var} [range(%{var}, 0, {hi - VEC}), multiple_of(%{var}, {VEC})] : index\n"
            + body + "  }\n")


# ======================================================================================================================
# g_hc_spread(_x16): x[t, s*H + c] = e[t, c]
# ======================================================================================================================
def hc_spread(geo, x16=False):
    H, HC, R, eps = _g(geo)
    name = "g_hc_spread" + ("_x16" if x16 else "")
    xt = "f16" if x16 else "f32"
    b = f"    %ev = vector.load %e_view[%token, %cc] : view<[%tokens]x{H}xf32> -> vector<4xf32>\n"
    for s in range(HC):
        b += (f"    %off{s} = index.constant {s * H} : index\n"
              f"    %cs{s}_raw = index.add %cc, %off{s} : index\n"
              f"    %cs{s} = index.assume %cs{s}_raw [range(%cs{s}_raw, {s * H}, {s * H + H - VEC}), multiple_of(%cs{s}_raw, {VEC})] : index\n")
        if x16:
            b += (f"    %ev_h{s} = vector.fptrunc %ev : vector<4xf32> to vector<4xf16>\n"
                  f"    vector.store %ev_h{s}, %x_view[%token, %cs{s}] : vector<4xf16>, view<[%tokens]x{HC * H}xf16>\n")
        else:
            b += f"    vector.store %ev, %x_view[%token, %cs{s}] : vector<4xf32>, view<[%tokens]x{HC * H}xf32>\n"
    return (_head_tok(name, "%e: buffer, %x: buffer") + _tok_prologue()
            + f"  %e_view = buffer.view %e[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
            f"  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{HC * H}x{xt}>\n"
            + _loop("%hi", H, b) + "  kernel.return\n}\n")


# ======================================================================================================================
# g_hc_act(_ks)(_q8), g_hc_act_ks_f16: d = silu(lo / HC)
# ======================================================================================================================
def _ks_sum(R, KS, i):
    s = ""
    for k in range(KS):
        s += (f"{i}%zo{k} = index.constant {k * R} : index\n"
              f"{i}%pc{k}_raw = index.add %cc, %zo{k} : index\n"
              f"{i}%pc{k} = index.assume %pc{k}_raw [range(%pc{k}_raw, {k * R}, {k * R + R - VEC}), multiple_of(%pc{k}_raw, {VEC})] : index\n"
              f"{i}%pv{k} = vector.load %p_view[%token, %pc{k}] : view<[%tokens]x{KS * R}xf32> -> vector<4xf32>\n")
    acc = "%pv0"
    for k in range(1, KS):
        s += f"{i}%ps{k} = vector.addf {acc}, %pv{k} : vector<4xf32>\n"
        acc = f"%ps{k}"
    return s, acc


def hc_act(geo, ks=False, q8=False):
    H, HC, R, eps = _g(geo)
    KS = int(geo.get("ks", 4))
    assert not (ks and q8), "gen_hc: g_hc_act_ks_q8 does not exist"
    name = "g_hc_act" + ("_ks" if ks else "") + ("_q8" if q8 else "")
    params = ("%p: buffer" if ks else "%dr: buffer") + ", %d: buffer" + (", %hq: buffer" if q8 else "")
    t = _head_tok(name, params) + _tok_prologue() + (_q8_consts(R) if q8 else "")
    if ks:
        assert KS >= 2, "gen_hc: the k-split sums at least 2 partials"
        t += f"  %p_view = buffer.view %p[%zero] : buffer -> view<[%tokens]x{KS * R}xf32>\n"
        body, acc = _ks_sum(R, KS, "    ")
    else:
        t += f"  %dr_view = buffer.view %dr[%zero] : buffer -> view<[%tokens]x{R}xf32>\n"
        body, acc = f"    %v = vector.load %dr_view[%token, %cc] : view<[%tokens]x{R}xf32> -> vector<4xf32>\n", "%v"
    t += (f"  %d_view = buffer.view %d[%zero] : buffer -> view<[%tokens]x{R}xf32>\n"
          f"  %scale = vector.splatf {_f(1.0 / HC)} : vector<4xf32>\n")
    body += (f"    %g = vector.mulf {acc}, %scale : vector<4xf32>\n"
             f"    %sg = vector.logisticf<afn> %g : vector<4xf32>\n"
             f"    %o = vector.mulf %g, %sg : vector<4xf32>\n"
             f"    vector.store %o, %d_view[%token, %cc] : vector<4xf32>, view<[%tokens]x{R}xf32>\n")
    if q8:
        body += _q8_lines("q8a", "%o", "%cc", R, "    ")
    return t + _loop("%hi", R, body) + "  kernel.return\n}\n"


def hc_act_ks_f16(geo):
    """k-split partial sum -> silu(lo / HC) as a scaled f16 row + (scale, 1/scale); tag info[t, 0] < 0 = dead row."""
    H, HC, R, eps = _g(geo)
    KS = int(geo.get("ks", 4))
    assert R <= SPAN, f"gen_hc: g_hc_act_ks_f16 holds the rank row in one pass (rank {R} <= {SPAN})"
    name = "g_hc_act_ks_f16"
    body, acc = _ks_sum(R, KS, "    ")
    return (_head_tok(name, "%p: buffer, %s: buffer, %d16: buffer, %info: buffer") + _tok_prologue()
            + f"  %p_view = buffer.view %p[%zero] : buffer -> view<[%tokens]x{KS * R}xf32>\n"
            f"  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"   # g_token_info rows: [row, position, live, span]
            f"  %tag = view.load %info_view[%token, 0] : view<[%tokens]x4xi32> -> i32\n"
            f"  %c0_i32 = scalar.constant 0 : i32\n"
            f"  %is_live = scalar.cmpi sge, %tag, %c0_i32 : i32\n"
            f"  %s_view = buffer.view %s[%zero] : buffer -> view<[%tokens]x2xf32>\n"
            f"  %d16_view = buffer.view %d16[%zero] : buffer -> view<[%tokens]x{R}xf16>\n"
            f"  %one_f = scalar.constant 1.0 : f32\n"
            f"  %lim_f = scalar.constant {_f(F16_LIMIT)} : f32\n"
            f"  %c0_idx = index.constant 0 : index\n"
            f"  %is_l0 = index.cmp eq, %lane, %c0_idx : index\n"
            f"  scf.if %is_live {{\n"
            f"  %scale = vector.splatf {_f(1.0 / HC)} : vector<4xf32>\n"
            f"  %hi = index.constant {R} : index\n"
            f"  %in{R} = index.cmp ult, %first, %hi : index\n"
            f"  %zero4f = vector.splatf 0.0 : vector<4xf32>\n"
            f"  %oval, %lmax = scf.if %in{R} -> (vector<4xf32>, f32) {{\n"
            f"    %c = index.add %first, %c0_idx : index\n\n"
            f"    %cc = index.assume %c [range(%c, 0, {R - VEC}), multiple_of(%c, {VEC})] : index\n"
            + body
            + f"    %g = vector.mulf {acc}, %scale : vector<4xf32>\n"
            f"    %sg = vector.logisticf<afn> %g : vector<4xf32>\n"
            f"    %o = vector.mulf %g, %sg : vector<4xf32>\n"
            f"    %ab = vector.absf %o : vector<4xf32>\n"
            f"    %lm = vector.reduce<maxnumf> %ab, %zero_f : vector<4xf32>, f32\n"
            f"    scf.yield %o, %lm : vector<4xf32>, f32\n"
            f"  }} else {{\n"
            f"    scf.yield %zero4f, %zero_f : vector<4xf32>, f32\n"
            f"  }}\n"
            f"  %rmax = kernel.workgroup.reduce<maxnumf> %lmax : f32\n"
            f"  %need = scalar.cmpf ogt, %rmax, %lim_f : f32\n"
            f"  %sc_div = scalar.divf %lim_f, %rmax : f32\n"
            f"  %sc = scf.select %need, %sc_div, %one_f : f32\n"
            f"  %inv_div = scalar.divf %rmax, %lim_f : f32\n"
            f"  %inv = scf.select %need, %inv_div, %one_f : f32\n"
            f"  scf.if %is_l0 {{\n"
            f"    view.store %sc, %s_view[%token, 0] : f32, view<[%tokens]x2xf32>\n"
            f"    view.store %inv, %s_view[%token, 1] : f32, view<[%tokens]x2xf32>\n"
            f"  }}\n"
            f"  scf.if %in{R} {{\n"
            f"    %cc2 = index.assume %first [range(%first, 0, {R - VEC}), multiple_of(%first, {VEC})] : index\n"
            f"    %scv = vector.splat %sc : vector<4xf32>\n"
            f"    %os = vector.mulf %oval, %scv : vector<4xf32>\n"
            f"    %oh = vector.fptrunc %os : vector<4xf32> to vector<4xf16>\n"
            f"    vector.store %oh, %d16_view[%token, %cc2] : vector<4xf16>, view<[%tokens]x{R}xf16>\n"
            f"  }}\n"
            f"  }} else {{\n"
            f"    scf.if %is_l0 {{\n"
            f"      view.store %zero_f, %s_view[%token, 0] : f32, view<[%tokens]x2xf32>\n"
            f"      view.store %zero_f, %s_view[%token, 1] : f32, view<[%tokens]x2xf32>\n"
            f"    }}\n"
            f"  }}\n"
            f"  kernel.return\n}}\n")


# ======================================================================================================================
# g_hc_mix(_h16)(_q8): h = (1/HC) sum_s sigmoid(m_s) * hn_s
# ======================================================================================================================
def hc_mix(geo, h16=False, q8=False):
    H, HC, R, eps = _g(geo)
    assert not (h16 and q8), "gen_hc: g_hc_mix_h16_q8 does not exist"
    name = "g_hc_mix" + ("_h16" if h16 else "") + ("_q8" if q8 else "")
    W = HC * H
    ht = "f16" if h16 else "f32"
    t = (_head_tok(name, "%m: buffer, %hn: buffer, %h: buffer" + (", %hq: buffer" if q8 else "")) + _tok_prologue()
         + f"  %m_view = buffer.view %m[%zero] : buffer -> view<[%tokens]x{W}xf32>\n"
         f"  %hn_view = buffer.view %hn[%zero] : buffer -> view<[%tokens]x{W}x{ht}>\n"
         + (_q8_consts(H) if q8 else "")
         + f"  %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
         + f"  %scale = vector.splatf {_f(1.0 / HC)} : vector<4xf32>\n"
         f"  %zero4 = vector.splatf 0.0 : vector<4xf32>\n")
    b, acc = "", "%zero4"
    for s in range(HC):
        b += (f"    %off{s} = index.constant {s * H} : index\n"
              f"    %cs{s}_raw = index.add %cc, %off{s} : index\n"
              f"    %cs{s} = index.assume %cs{s}_raw [range(%cs{s}_raw, {s * H}, {s * H + H - VEC}), multiple_of(%cs{s}_raw, {VEC})] : index\n"
              f"    %mv{s} = vector.load %m_view[%token, %cs{s}] : view<[%tokens]x{W}xf32> -> vector<4xf32>\n")
        if h16:
            b += (f"    %hh{s} = vector.load %hn_view[%token, %cs{s}] : view<[%tokens]x{W}xf16> -> vector<4xf16>\n"
                  f"    %hv{s} = vector.extf %hh{s} : vector<4xf16> to vector<4xf32>\n")
        else:
            b += f"    %hv{s} = vector.load %hn_view[%token, %cs{s}] : view<[%tokens]x{W}xf32> -> vector<4xf32>\n"
        b += (f"    %sg{s} = vector.logisticf<afn> %mv{s} : vector<4xf32>\n"
              f"    %p{s} = vector.mulf %sg{s}, %hv{s} : vector<4xf32>\n"
              f"    %acc{s} = vector.addf {acc}, %p{s} : vector<4xf32>\n")
        acc = f"%acc{s}"
    b += (f"    %o = vector.mulf {acc}, %scale : vector<4xf32>\n"
          f"    vector.store %o, %h_view[%token, %cc] : vector<4xf32>, view<[%tokens]x{H}xf32>\n")
    if q8:
        b += _q8_lines("q8m", "%o", "%cc", H, "    ")
    return t + _loop("%hi", H, b) + "  kernel.return\n}\n"


# ======================================================================================================================
# g_hc_pp[_post][_ni][_h16|_q8][_live][_kt][_x16|_x16o]: [combine] + per-stream rmsnorm + [inject partials]
# ======================================================================================================================
PP_FLAGS = ("post", "cmb", "ni", "h16", "q8", "inv", "live", "kt", "x16", "x16o")


def _cmb_lines(k, KU, H):
    """hc_pp cmb: the combined MoE row of pass k (g_moe_combine_sorted16 gated arithmetic)."""
    s = (f"  %cb_yo{k} = vector.load %y_view[%token, %yc{k}] : view<[%tokens]x{H}xf32> -> vector<4xf32>\n"
         f"  %cb_s{k} = vector.mulf %cb_yo{k}, %cb_sg4 : vector<4xf32>\n")
    prev = f"%cb_s{k}"
    for j in range(KU):
        s += (f"  %cb_vh{k}_{j} = vector.load %cb_ys[%cb_pr{j}, %yc{k}] : view<[%cb_rows]x{H}xf16> -> vector<4xf16>\n"
              f"  %cb_vx{k}_{j} = vector.extf %cb_vh{k}_{j} : vector<4xf16> to vector<4xf32>\n"
              f"  %cb_vf{k}_{j} = scf.select %cb_ok{j}, %cb_vx{k}_{j}, %cb_z4 : vector<4xf32>\n"
              f"  %cb_a{k}_{j} = vector.fmaf %cb_wv{j}, %cb_vf{k}_{j}, {prev} : vector<4xf32>\n")
        prev = f"%cb_a{k}_{j}"
    return s + f"  %y{k} = scf.select %cb_live, {prev}, %cb_yo{k} : vector<4xf32>\n"


def pp_name(post=False, ni=False, h16=False, q8=False, live=False, kt=False, x16=False, x16o=False, inv=False, cmb=False):
    return ("g_hc_pp" + ("_post" if post else "") + ("_cmb" if cmb else "") + ("_ni" if ni else "") + ("_h16" if h16 else "") + ("_q8" if q8 else "")
            + ("_inv" if inv else "")
            + ("_live" if live else "") + ("_kt" if kt else "") + ("_x16" if x16 else "") + ("_x16o" if x16o else ""))


def _post_gate(HC, inv, two, z, sg, g):
    """gv = 2 sigmoid((1/HC) sum_k pin[t, k, s]): the inject weight of stream s from the HC per-stream partials."""
    s = f"  %pin_view = buffer.view %pin[%zero] : buffer -> view<[%tokens]x{HC}x{HC}xf32>\n"
    acc = "%zero_f"
    for k in range(HC):
        s += (f"  %pi{k} = view.load %pin_view[%token, {k}, %s] : view<[%tokens]x{HC}x{HC}xf32> -> f32\n"
              f"  %ps{k} = scalar.addf {acc}, %pi{k} : f32\n")
        acc = f"%ps{k}"
    s += (f"  %{inv} = scalar.constant {_f(1.0 / HC)} : f32\n"
          f"  %{two} = scalar.constant 2.0 : f32\n"
          f"  %{z} = scalar.mulf {acc}, %{inv} : f32\n"
          f"  %{sg} = scalar.logisticf<afn> %{z} : f32\n"
          f"  %{g} = scalar.mulf %{sg}, %{two} : f32\n"
          f"  %gv = vector.splat %{g} : vector<4xf32>\n")
    return s


def hc_pp(geo, post=False, ni=False, h16=False, q8=False, live=False, kt=False, x16=False, x16o=False, inv=False, cmb=False):
    """inv (prefill.hc.rebuild): no normalized row is stored; the kernel writes the per-stream 1/rms (ir[t, s], 0 on a dead
    row: the fused GEMMs' liveness) and the inject partials only. The g_hc*_xr GEMMs rebuild x_s * ir_s * w from the f16
    residual. Same combine / sum of squares / inject arithmetic as the h16 kernels.
    cmb (choice moe.prefill.hc_combine): the layer's MoE output row is not read from y but combined here, exactly as
    g_moe_combine_sorted16_lv (gated): y = sg[t] * y_shared + sum_k w[t, k] * ys[pos[t, k]] (f16 expert rows, fma chain in k
    order; a dead token keeps y_shared); extra launch args (rows, ys, pos, wts, sg). geo["moe_used"]: k."""
    H, HC, R, eps = _g(geo)
    assert not inv or (live and x16 and not (h16 or q8 or kt or ni)), "gen_hc: inv is the live x16 form with no hn store"
    assert not (h16 and q8), "gen_hc: hn is either f16 (h16) or f32 + int8 rows (q8)"
    assert not live or h16 or inv, "gen_hc: live zeroes the f16 hn row of dead tokens (needs h16)"
    assert not kt or h16, "gen_hc: the K-tiled hn layout is f16 (needs h16)"
    assert not (x16 and x16o), "gen_hc: x16 and x16o exclude each other"
    assert not x16o or post, "gen_hc: x16o writes the combined residual (needs post)"
    W = HC * H
    inj = not ni
    assert not cmb or (post and live), "gen_hc: cmb folds the MoE combine into the live post kernels"
    name = pp_name(post, ni, h16, q8, live, kt, x16, x16o, inv, cmb)
    params = ("%y: buffer, %pin: buffer, " if post else "") + "%x: buffer, " + ("%xout: buffer, " if x16o else "") + "%w: buffer, "
    params += ("%iw: buffer, " if inj else "") + ("%ir: buffer" if inv else "%hn: buffer") + (", %hq: buffer" if q8 else "") + (", %pout: buffer" if inj else "")
    params += (", %scales: buffer" if h16 else "") + (", %info: buffer" if live else "")
    params += ", %cb_rows_arg: index, %ys: buffer, %pos: buffer, %wts: buffer, %sg: buffer" if cmb else ""
    xt = "f16" if (x16 or x16o) else "f32"
    t = (_head_stream(name, params, HC)
         + "  %zero = index.constant 0 : offset\n  %zero_f = scalar.constant 0.0 : f32\n"
         f"  %one4 = vector.splatf 1.0 : vector<4xf32>\n"
         f"  %c{VEC} = index.constant {VEC} : index\n  %first = index.mul %lane, %c{VEC} : index\n"
         f"  %nh = index.constant {H} : index\n  %sbase = index.mul %s, %nh : index\n  %base = index.add %sbase, %first : index\n"
         f"  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{W}x{xt}>\n"
         + (f"  %xout_view = buffer.view %xout[%zero] : buffer -> view<[%tokens]x{W}xf32>\n" if x16o else "")
         + (_q8_consts(W) if q8 else ""))
    if inv:
        t += f"  %ir_view = buffer.view %ir[%zero] : buffer -> view<[%tokens]x{HC}xf32>\n"
    elif kt:
        t += (f"  %hn_view = buffer.view %hn[%zero] : buffer -> view<{W // KT}x[%tokens]x{KT}xf16>\n"
              f"  %c{KT}kt = index.constant {KT} : index\n")
    else:
        t += f"  %hn_view = buffer.view %hn[%zero] : buffer -> view<[%tokens]x{W}x{'f16' if h16 else 'f32'}>\n  \n"
    t += (f"  %w_view = buffer.view %w[%zero] : buffer -> view<{W}xf32>\n"
          f"  %count = scalar.constant {_f(H)} : f32\n"
          f"  %eps = scalar.constant {eps} : f32\n")
    if post:
        t += f"  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>\n" + _post_gate(HC, "inv_ns_in", "two_in", "zin", "sin", "gin")
    if cmb:
        KU = int(geo["moe_used"])
        t += (f"  %cb_rows = index.assume %cb_rows_arg [range(%cb_rows_arg, 1, 1048576)] : index\n"
              f"  %cb_ys = buffer.view %ys[%zero] : buffer -> view<[%cb_rows]x{H}xf16>\n"
              f"  %cb_pos = buffer.view %pos[%zero] : buffer -> view<[%tokens]x{KU}xi32>\n"
              f"  %cb_w = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>\n"
              f"  %cb_sgv = buffer.view %sg[%zero] : buffer -> view<[%tokens]xf32>\n"
              f"  %cb_sg = view.load %cb_sgv[%token] : view<[%tokens]xf32> -> f32\n"
              f"  %cb_sg4 = vector.splat %cb_sg : vector<4xf32>\n"
              f"  %cb_i0 = scalar.constant 0 : i32\n"
              f"  %cb_z4 = vector.splatf 0.0 : vector<4xf32>\n"
              f"  %cb_info = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"
              f"  %cb_word = view.load %cb_info[%token, 2] : view<[%tokens]x4xi32> -> i32\n"
              f"  %cb_live = scalar.cmpi ne, %cb_word, %cb_i0 : i32\n")
        for j in range(KU):
            t += (f"  %cb_w{j} = view.load %cb_w[%token, {j}] : view<[%tokens]x{KU}xf32> -> f32\n"
                  f"  %cb_p{j} = view.load %cb_pos[%token, {j}] : view<[%tokens]x{KU}xi32> -> i32\n"
                  f"  %cb_ok{j} = scalar.cmpi sge, %cb_p{j}, %cb_i0 : i32\n"
                  f"  %cb_wv{j} = vector.splat %cb_w{j} : vector<4xf32>\n"
                  f"  %cb_pc{j} = scalar.maxsi %cb_p{j}, %cb_i0 : i32\n"
                  f"  %cb_pb{j} = scalar.assume %cb_pc{j} [range(%cb_pc{j}, 0, 1048575)] : i32\n"
                  f"  %cb_pi{j} = index.cast %cb_pb{j} : i32 to index\n"
                  f"  %cb_pr{j} = index.assume %cb_pi{j} [lt(%cb_pi{j}, %cb_rows)] : index\n")
    passes = _pass_lines("%first", H)
    if any(r is not None for _, _, r in passes):
        t += "  %zero4t = vector.splatf 0.0 : vector<4xf32>\n"
    # ---- phase 1: [combine], sum of squares
    for k, off, rem in passes:
        ss_prev = "%zero_f" if k == 0 else f"%ss{k - 1}"
        t += f"  %o{k} = index.constant {off} : index\n  %ci{k}_raw = index.add %base, %o{k} : index\n"
        b = f"  %ci{k} = index.assume %ci{k}_raw [range(%ci{k}_raw, 0, {W - VEC}), multiple_of(%ci{k}_raw, {VEC})] : index\n"
        if x16 or x16o:
            b += (f"  %x{k}_in_h = vector.load %x_view[%token, %ci{k}] : view<[%tokens]x{W}xf16> -> vector<4xf16>\n"
                  f"  %x{k}_in = vector.extf %x{k}_in_h : vector<4xf16> to vector<4xf32>\n")
        else:
            b += f"  %x{k}_in = vector.load %x_view[%token, %ci{k}] : view<[%tokens]x{W}xf32> -> vector<4xf32>\n"
        if post:
            b += (f"  %yc{k}_raw = index.add %first, %o{k} : index\n"
                  f"  %yc{k} = index.assume %yc{k}_raw [range(%yc{k}_raw, 0, {H - VEC}), multiple_of(%yc{k}_raw, {VEC})] : index\n"
                  + (f"  %y{k} = vector.load %y_view[%token, %yc{k}] : view<[%tokens]x{H}xf32> -> vector<4xf32>\n" if not cmb else
                     _cmb_lines(k, int(geo["moe_used"]), H))
                  + f"  %iy{k} = vector.mulf %y{k}, %gv : vector<4xf32>\n"
                  f"  %x{k} = vector.addf %x{k}_in, %iy{k} : vector<4xf32>\n")
            if x16:
                b += (f"  %x{k}_h = vector.fptrunc %x{k} : vector<4xf32> to vector<4xf16>\n"
                      f"  vector.store %x{k}_h, %x_view[%token, %ci{k}] : vector<4xf16>, view<[%tokens]x{W}xf16>\n")
            elif x16o:
                b += f"  vector.store %x{k}, %xout_view[%token, %ci{k}] : vector<4xf32>, view<[%tokens]x{W}xf32>\n"
            else:
                b += f"  vector.store %x{k}, %x_view[%token, %ci{k}] : vector<4xf32>, view<[%tokens]x{W}xf32>\n"
        else:
            b += f"  %x{k} = vector.mulf %x{k}_in, %one4 : vector<4xf32>\n"
        b += (f"  %q{k} = vector.mulf %x{k}, %x{k} : vector<4xf32>\n"
              f"  %ss{k} = vector.reduce<addf> %q{k}, {ss_prev} : vector<4xf32>, f32\n")
        if rem is None:
            t += b
        else:   # partial last pass: inactive lanes contribute x = 0, ss unchanged
            b = re.sub(rf"%x{k}\b", f"%x{k}v", b)
            b = re.sub(rf"%ss{k}\b", f"%ss{k}v", b)
            t += (f"  %crem{k} = index.constant {rem} : index\n  %tl{k} = index.cmp ult, %first, %crem{k} : index\n"
                  f"  %x{k}, %ss{k} = scf.if %tl{k} -> (vector<4xf32>, f32) {{\n" + _ind(b)
                  + f"    scf.yield %x{k}v, %ss{k}v : vector<4xf32>, f32\n  }} else {{\n"
                  f"    scf.yield %zero4t, {ss_prev} : vector<4xf32>, f32\n  }}\n")
    last = passes[-1][0]
    t += (f"  %sum = kernel.workgroup.reduce<addf> %ss{last} : f32\n"
          f"  %mean = scalar.divf %sum, %count : f32\n"
          f"  %stable = scalar.addf %mean, %eps : f32\n"
          f"  %inv = scalar.rsqrtf %stable : f32\n"
          f"  %invv = vector.splat %inv : vector<4xf32>\n")
    if live:
        t += (f"  %lv_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"
              f"  %lv_word = view.load %lv_view[%token, 2] : view<[%tokens]x4xi32> -> i32\n"
              f"  %lv_dead = scalar.constant 0 : i32\n"
              f"  %row_live = scalar.cmpi ne, %lv_word, %lv_dead : i32\n"
              f"  %zero4h = vector.splatf 0.0 : vector<4xf32>\n")
    if inv:
        t += ("  %c0s = index.constant 0 : index\n  %lane_first = index.cmp eq, %lane, %c0s : index\n"
              "  %ir_out = scf.select %row_live, %inv, %zero_f : f32\n"
              "  scf.if %lane_first {\n    view.store %ir_out, %ir_view[%token, %s] : f32, view<[%tokens]x" + str(HC) + "xf32>\n  }\n")
    if h16:
        t += ("  %one_f = scalar.constant 1.0 : f32\n"
              + ("  %sc = scf.select %row_live, %one_f, %zero_f : f32\n" if live else "  %sc = scalar.addf %one_f, %zero_f : f32\n")
              + "  %s0 = index.constant 0 : index\n  %c0s = index.constant 0 : index\n  %c1s = index.constant 1 : index\n"
              "  %lane_first = index.cmp eq, %lane, %c0s : index\n  %s_first = index.cmp eq, %s, %s0 : index\n"
              "  %write_scale = scalar.andi %lane_first, %s_first : i1\n  scf.if %write_scale {\n"
              "    %sv_view = buffer.view %scales[%zero] : buffer -> view<[%tokens]x2xf32>\n"
              "    view.store %sc, %sv_view[%token, %c0s] : f32, view<[%tokens]x2xf32>\n"
              "    view.store %sc, %sv_view[%token, %c1s] : f32, view<[%tokens]x2xf32>\n  }\n")
    if inj:
        t += f"  %iw_view = buffer.view %iw[%zero] : buffer -> view<{HC}x{W}xf32>\n"
    # ---- phase 2: hn, [int8 rows], [inject partials]
    for k, off, rem in passes:
        ci = f"%ci{k}" if rem is None else f"%ci{k}p"
        b = "" if rem is None else f"  {ci} = index.assume %ci{k}_raw [range(%ci{k}_raw, 0, {W - VEC}), multiple_of(%ci{k}_raw, {VEC})] : index\n"
        b += (f"  %wv{k} = vector.load %w_view[{ci}] : view<{W}xf32> -> vector<4xf32>\n"
              f"  %n{k} = vector.mulf %x{k}, %invv : vector<4xf32>\n"
              f"  %h{k} = vector.mulf %n{k}, %wv{k} : vector<4xf32>\n")
        if inv:
            pass
        elif h16:
            src = f"%h{k}"
            if live:
                b += f"  %hl{k} = scf.select %row_live, %h{k}, %zero4h : vector<4xf32>\n"
                src = f"%hl{k}"
            b += f"  %hh{k} = vector.fptrunc {src} : vector<4xf32> to vector<4xf16>\n"
            if kt:
                b += (f"  %kc{k} = index.div {ci}, %c{KT}kt : index\n"
                      f"  %ko{k}_raw = index.rem {ci}, %c{KT}kt : index\n"
                      f"  %ko{k} = index.assume %ko{k}_raw [range(%ko{k}_raw, 0, {KT - VEC}), multiple_of(%ko{k}_raw, {VEC})] : index\n"
                      f"  vector.store %hh{k}, %hn_view[%kc{k}, %token, %ko{k}] : vector<4xf16>, view<{W // KT}x[%tokens]x{KT}xf16>\n")
            else:
                b += f"  vector.store %hh{k}, %hn_view[%token, {ci}] : vector<4xf16>, view<[%tokens]x{W}xf16>\n"
        else:
            b += f"  vector.store %h{k}, %hn_view[%token, {ci}] : vector<4xf32>, view<[%tokens]x{W}xf32>\n"
        if q8:
            b += _q8_lines(f"q8s{k}", f"%h{k}", ci, W, "  ")
        if inj:
            for j in range(HC):
                ap = "%zero_f" if k == 0 else f"%a{k - 1}_{j}"
                b += (f"  %iw{k}_{j} = vector.load %iw_view[{j}, {ci}] : view<{HC}x{W}xf32> -> vector<4xf32>\n"
                      f"  %p{k}_{j} = vector.mulf %h{k}, %iw{k}_{j} : vector<4xf32>\n"
                      f"  %a{k}_{j} = vector.reduce<addf> %p{k}_{j}, {ap} : vector<4xf32>, f32\n")
        if rem is None:
            t += b
        elif inj:
            res = [f"%a{k}_{j}" for j in range(HC)]
            for r in res:
                b = re.sub(re.escape(r) + r"\b", r + "v", b)
            prev = ["%zero_f" if k == 0 else f"%a{k - 1}_{j}" for j in range(HC)]
            tys = ", ".join("f32" for _ in res)
            t += (f"  {', '.join(res)} = scf.if %tl{k} -> ({tys}) {{\n" + _ind(b)
                  + f"    scf.yield {', '.join(r + 'v' for r in res)} : {tys}\n  }} else {{\n"
                  f"    scf.yield {', '.join(prev)} : {tys}\n  }}\n")
        else:
            t += f"  scf.if %tl{k} {{\n" + _ind(b) + "  }\n"
    if inj:
        t += (f"  %pout_view = buffer.view %pout[%zero] : buffer -> view<[%tokens]x{HC}x{HC}xf32>\n"
              f"  %c0 = index.constant 0 : index\n  %lane0 = index.cmp eq, %lane, %c0 : index\n")
        for j in range(HC):
            t += f"  %tot{j} = kernel.workgroup.reduce<addf> %a{last}_{j} : f32\n"
        t += "  scf.if %lane0 {\n"
        for j in range(HC):
            t += f"    view.store %tot{j}, %pout_view[%token, %s, {j}] : f32, view<[%tokens]x{HC}x{HC}xf32>\n"
        t += "  }\n"
    return t + "  kernel.return\n}\n"


def hc_pt(geo, cmb=False):
    """g_hc_pt_post[_cmb]_inv_live_x16 (choice prefill.hc.post_tok): the live x16 inv post kernel with one workgroup per token
    instead of per (token, stream). Same launch arguments as g_hc_pp_post[_cmb]_inv_live_x16; every lane owns the same columns
    of each stream in the same pass order, so the residual is bit-identical and the per-lane sums of squares / inject partials
    accumulate in the same order (the four streams' totals go through one vector<4> workgroup reduce each). y (or, with cmb, the
    token's expert rows) is read once per token instead of once per stream, and a token takes 5 workgroup reductions instead of
    20 (4 workgroups x 5)."""
    H, HC, R, eps = _g(geo)
    W = HC * H
    assert HC == 4 and H % (WG * VEC) == 0, "gen_hc: hc_pt is the HC=4, H % 1024 == 0 form"
    name = "g_hc_pt_post" + ("_cmb" if cmb else "") + "_inv_live_x16"
    params = "%y: buffer, %pin: buffer, %x: buffer, %w: buffer, %iw: buffer, %ir: buffer, %pout: buffer, %info: buffer"
    params += ", %cb_rows_arg: index, %ys: buffer, %pos: buffer, %wts: buffer, %sg: buffer" if cmb else ""
    P = H // (WG * VEC)
    t = (f'kernel.def export("{name}") @{name}(%tokens: index) {{\n'
         f"  %c1 = index.constant 1 : index\n  %cL = index.constant {WG} : index\n"
         f"  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%cL, %c1, %c1) : index\n"
         f"}} launch(%tokens_arg: index, {params}) {{\n"
         f"  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_TOKENS})] : index\n"
         f"  %token_id = kernel.workgroup.id<x> : index\n"
         f"  %token = index.assume %token_id [lt(%token_id, %tokens)] : index\n"
         f"  %lane_id = kernel.workitem.id<x> : index\n"
         f"  %lane = index.assume %lane_id [range(%lane_id, 0, {WG - 1})] : index\n"
         f"  %zero = index.constant 0 : offset\n  %zero_f = scalar.constant 0.0 : f32\n"
         f"  %c{VEC} = index.constant {VEC} : index\n  %first = index.mul %lane, %c{VEC} : index\n"
         f"  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{W}xf16>\n"
         f"  %ir_view = buffer.view %ir[%zero] : buffer -> view<[%tokens]x{HC}xf32>\n"
         f"  %w_view = buffer.view %w[%zero] : buffer -> view<{W}xf32>\n"
         f"  %iw_view = buffer.view %iw[%zero] : buffer -> view<{HC}x{W}xf32>\n"
         f"  %count = scalar.constant {_f(H)} : f32\n  %eps = scalar.constant {eps} : f32\n"
         f"  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
         f"  %pin_view = buffer.view %pin[%zero] : buffer -> view<[%tokens]x{HC}x{HC}xf32>\n"
         f"  %inv_ns_in = scalar.constant {_f(1.0 / HC)} : f32\n  %two_in = scalar.constant 2.0 : f32\n")
    for s_ in range(HC):   # the inject gate of stream s (as _post_gate)
        acc = "%zero_f"
        for k in range(HC):
            t += (f"  %pi{s_}_{k} = view.load %pin_view[%token, {k}, {s_}] : view<[%tokens]x{HC}x{HC}xf32> -> f32\n"
                  f"  %ps{s_}_{k} = scalar.addf {acc}, %pi{s_}_{k} : f32\n")
            acc = f"%ps{s_}_{k}"
        t += (f"  %zin{s_} = scalar.mulf {acc}, %inv_ns_in : f32\n  %sin{s_} = scalar.logisticf<afn> %zin{s_} : f32\n"
              f"  %gin{s_} = scalar.mulf %sin{s_}, %two_in : f32\n  %gv{s_} = vector.splat %gin{s_} : vector<4xf32>\n")
    if cmb:
        KU = int(geo["moe_used"])
        t += (f"  %cb_rows = index.assume %cb_rows_arg [range(%cb_rows_arg, 1, 1048576)] : index\n"
              f"  %cb_ys = buffer.view %ys[%zero] : buffer -> view<[%cb_rows]x{H}xf16>\n"
              f"  %cb_pos = buffer.view %pos[%zero] : buffer -> view<[%tokens]x{KU}xi32>\n"
              f"  %cb_w = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>\n"
              f"  %cb_sgv = buffer.view %sg[%zero] : buffer -> view<[%tokens]xf32>\n"
              f"  %cb_sg = view.load %cb_sgv[%token] : view<[%tokens]xf32> -> f32\n"
              f"  %cb_sg4 = vector.splat %cb_sg : vector<4xf32>\n  %cb_i0 = scalar.constant 0 : i32\n"
              f"  %cb_z4 = vector.splatf 0.0 : vector<4xf32>\n"
              f"  %cb_info = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"
              f"  %cb_word = view.load %cb_info[%token, 2] : view<[%tokens]x4xi32> -> i32\n"
              f"  %cb_live = scalar.cmpi ne, %cb_word, %cb_i0 : i32\n")
        for j in range(KU):
            t += (f"  %cb_w{j} = view.load %cb_w[%token, {j}] : view<[%tokens]x{KU}xf32> -> f32\n"
                  f"  %cb_p{j} = view.load %cb_pos[%token, {j}] : view<[%tokens]x{KU}xi32> -> i32\n"
                  f"  %cb_ok{j} = scalar.cmpi sge, %cb_p{j}, %cb_i0 : i32\n"
                  f"  %cb_wv{j} = vector.splat %cb_w{j} : vector<4xf32>\n"
                  f"  %cb_pc{j} = scalar.maxsi %cb_p{j}, %cb_i0 : i32\n"
                  f"  %cb_pb{j} = scalar.assume %cb_pc{j} [range(%cb_pc{j}, 0, 1048575)] : i32\n"
                  f"  %cb_pi{j} = index.cast %cb_pb{j} : i32 to index\n"
                  f"  %cb_pr{j} = index.assume %cb_pi{j} [lt(%cb_pi{j}, %cb_rows)] : index\n")
    # ---- phase 1: y once per pass, then the four streams' residual update and sums of squares
    for k in range(P):
        off = k * WG * VEC
        t += (f"  %o{k} = index.constant {off} : index\n  %yc{k}_raw = index.add %first, %o{k} : index\n"
              f"  %yc{k} = index.assume %yc{k}_raw [range(%yc{k}_raw, 0, {H - VEC}), multiple_of(%yc{k}_raw, {VEC})] : index\n")
        t += (f"  %y{k} = vector.load %y_view[%token, %yc{k}] : view<[%tokens]x{H}xf32> -> vector<4xf32>\n" if not cmb
              else _cmb_lines(k, int(geo["moe_used"]), H))
        for s_ in range(HC):
            ss_prev = "%zero_f" if k == 0 else f"%ss{k - 1}_{s_}"
            t += (f"  %sb{k}_{s_} = index.constant {s_ * H} : index\n  %ci{k}_{s_}_raw = index.add %yc{k}, %sb{k}_{s_} : index\n"
                  f"  %ci{k}_{s_} = index.assume %ci{k}_{s_}_raw [range(%ci{k}_{s_}_raw, 0, {W - VEC}), multiple_of(%ci{k}_{s_}_raw, {VEC})] : index\n"
                  f"  %xi{k}_{s_}_h = vector.load %x_view[%token, %ci{k}_{s_}] : view<[%tokens]x{W}xf16> -> vector<4xf16>\n"
                  f"  %xi{k}_{s_} = vector.extf %xi{k}_{s_}_h : vector<4xf16> to vector<4xf32>\n"
                  f"  %iy{k}_{s_} = vector.mulf %y{k}, %gv{s_} : vector<4xf32>\n"
                  f"  %x{k}_{s_} = vector.addf %xi{k}_{s_}, %iy{k}_{s_} : vector<4xf32>\n"
                  f"  %x{k}_{s_}_h = vector.fptrunc %x{k}_{s_} : vector<4xf32> to vector<4xf16>\n"
                  f"  vector.store %x{k}_{s_}_h, %x_view[%token, %ci{k}_{s_}] : vector<4xf16>, view<[%tokens]x{W}xf16>\n"
                  f"  %q{k}_{s_} = vector.mulf %x{k}_{s_}, %x{k}_{s_} : vector<4xf32>\n"
                  f"  %ss{k}_{s_} = vector.reduce<addf> %q{k}_{s_}, {ss_prev} : vector<4xf32>, f32\n")
    L = P - 1
    t += (f"  %ssv = vector.from_elements {', '.join(f'%ss{L}_{s_}' for s_ in range(HC))} : vector<4xf32>\n"
          f"  %sumv = kernel.workgroup.reduce<addf> %ssv : vector<4xf32>\n"
          f"  %lv_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"
          f"  %lv_word = view.load %lv_view[%token, 2] : view<[%tokens]x4xi32> -> i32\n"
          f"  %lv_dead = scalar.constant 0 : i32\n  %row_live = scalar.cmpi ne, %lv_word, %lv_dead : i32\n"
          f"  %c0s = index.constant 0 : index\n  %lane_first = index.cmp eq, %lane, %c0s : index\n")
    for s_ in range(HC):
        t += (f"  %sum{s_} = vector.extract %sumv[{s_}] : vector<4xf32> -> f32\n"
              f"  %mean{s_} = scalar.divf %sum{s_}, %count : f32\n  %stable{s_} = scalar.addf %mean{s_}, %eps : f32\n"
              f"  %inv{s_} = scalar.rsqrtf %stable{s_} : f32\n  %invv{s_} = vector.splat %inv{s_} : vector<4xf32>\n"
              f"  %ir_out{s_} = scf.select %row_live, %inv{s_}, %zero_f : f32\n")
    t += "  scf.if %lane_first {\n" + "".join(
        f"    view.store %ir_out{s_}, %ir_view[%token, {s_}] : f32, view<[%tokens]x{HC}xf32>\n" for s_ in range(HC)) + "  }\n"
    # ---- phase 2: inject partials a[s][j] = sum h_s * iw[j] (per-lane order as hc_pp)
    for k in range(P):
        for s_ in range(HC):
            ci = f"%ci{k}_{s_}"
            t += (f"  %wv{k}_{s_} = vector.load %w_view[{ci}] : view<{W}xf32> -> vector<4xf32>\n"
                  f"  %n{k}_{s_} = vector.mulf %x{k}_{s_}, %invv{s_} : vector<4xf32>\n"
                  f"  %h{k}_{s_} = vector.mulf %n{k}_{s_}, %wv{k}_{s_} : vector<4xf32>\n")
            for j in range(HC):
                ap = "%zero_f" if k == 0 else f"%a{k - 1}_{s_}_{j}"
                t += (f"  %iw{k}_{s_}_{j} = vector.load %iw_view[{j}, {ci}] : view<{HC}x{W}xf32> -> vector<4xf32>\n"
                      f"  %p{k}_{s_}_{j} = vector.mulf %h{k}_{s_}, %iw{k}_{s_}_{j} : vector<4xf32>\n"
                      f"  %a{k}_{s_}_{j} = vector.reduce<addf> %p{k}_{s_}_{j}, {ap} : vector<4xf32>, f32\n")
    t += f"  %pout_view = buffer.view %pout[%zero] : buffer -> view<[%tokens]x{HC}x{HC}xf32>\n"
    for s_ in range(HC):
        t += (f"  %av{s_} = vector.from_elements {', '.join(f'%a{L}_{s_}_{j}' for j in range(HC))} : vector<4xf32>\n"
              f"  %tv{s_} = kernel.workgroup.reduce<addf> %av{s_} : vector<4xf32>\n")
    t += "  scf.if %lane_first {\n"
    for s_ in range(HC):
        for j in range(HC):
            t += (f"    %tt{s_}_{j} = vector.extract %tv{s_}[{j}] : vector<4xf32> -> f32\n"
                  f"    view.store %tt{s_}_{j}, %pout_view[%token, {s_}, {j}] : f32, view<[%tokens]x{HC}x{HC}xf32>\n")
    return t + "  }\n  kernel.return\n}\n"


# ======================================================================================================================
# g_hc_post_pin(_x16): x_s += y * 2 sigmoid(inj_s)
# ======================================================================================================================
def hc_post_pin(geo, x16=False):
    H, HC, R, eps = _g(geo)
    W = HC * H
    name = "g_hc_post_pin" + ("_x16" if x16 else "")
    xt = "f16" if x16 else "f32"
    t = (_head_stream(name, "%y: buffer, %pin: buffer, %x: buffer", HC)
         + "  %zero = index.constant 0 : offset\n  %zero_f = scalar.constant 0.0 : f32\n"
         f"  %c{VEC} = index.constant {VEC} : index\n  %first = index.mul %lane, %c{VEC} : index\n"
         f"  %nh = index.constant {H} : index\n  %sbase = index.mul %s, %nh : index\n  %base = index.add %sbase, %first : index\n"
         f"  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{W}x{xt}>\n"
         f"  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
         + _post_gate(HC, "inv_ns", "two", "z", "sg", "g"))
    for k, off, rem in _pass_lines("%first", H):
        t += f"  %o{k} = index.constant {off} : index\n"
        b = (f"  %ci{k}_r = index.add %base, %o{k} : index\n"
             f"  %ci{k} = index.assume %ci{k}_r [range(%ci{k}_r, 0, {W - VEC}), multiple_of(%ci{k}_r, {VEC})] : index\n"
             f"  %yc{k}_r = index.add %first, %o{k} : index\n"
             f"  %yc{k} = index.assume %yc{k}_r [range(%yc{k}_r, 0, {H - VEC}), multiple_of(%yc{k}_r, {VEC})] : index\n")
        if x16:
            b += (f"  %xi{k}_h = vector.load %x_view[%token, %ci{k}] : view<[%tokens]x{W}xf16> -> vector<4xf16>\n"
                  f"  %xi{k} = vector.extf %xi{k}_h : vector<4xf16> to vector<4xf32>\n")
        else:
            b += f"  %xi{k} = vector.load %x_view[%token, %ci{k}] : view<[%tokens]x{W}xf32> -> vector<4xf32>\n"
        b += (f"  %yv{k} = vector.load %y_view[%token, %yc{k}] : view<[%tokens]x{H}xf32> -> vector<4xf32>\n"
              f"  %iy{k} = vector.mulf %yv{k}, %gv : vector<4xf32>\n"
              f"  %xo{k} = vector.addf %xi{k}, %iy{k} : vector<4xf32>\n")
        if x16:
            b += (f"  %xo{k}_h = vector.fptrunc %xo{k} : vector<4xf32> to vector<4xf16>\n"
                  f"  vector.store %xo{k}_h, %x_view[%token, %ci{k}] : vector<4xf16>, view<[%tokens]x{W}xf16>\n")
        else:
            b += f"  vector.store %xo{k}, %x_view[%token, %ci{k}] : vector<4xf32>, view<[%tokens]x{W}xf32>\n"
        t += b if rem is None else _guard(k, rem, "%first", b)
    return t + "  kernel.return\n}\n"


# ======================================================================================================================
# g_mtp_hc_concat: cat[t, s] = [e[t] ; mh[t, s]]   (eh_proj input, [HC x 2H] per token)
# ======================================================================================================================
def mtp_hc_concat(geo):
    H, HC, R, eps = _g(geo)
    name = "g_mtp_hc_concat"
    t = (_head_tok(name, "%e: buffer, %mh: buffer, %cat: buffer", tok="tok", lane="tid")
         + f"  %c{VEC} = index.constant {VEC} : index\n  %cH = index.constant {H} : index\n  %cNS = index.constant {HC} : index\n"
         f"  %col0 = index.mul %tid, %c{VEC} : index\n  %zero = index.constant 0 : offset\n"
         f"  %ev = buffer.view %e[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
         f"  %mv = buffer.view %mh[%zero] : buffer -> view<[%tokens]x{HC}x{H}xf32>\n"
         f"  %cv = buffer.view %cat[%zero] : buffer -> view<[%tokens]x{HC}x{2 * H}xf32>\n")
    for k, off, rem in _pass_lines("%col0", H):
        t += f"  %o{k} = index.constant {off} : index\n"
        b = (f"  %c_{k} = index.add %col0, %o{k} : index\n"
             f"  %cb_{k} = index.assume %c_{k} [range(%c_{k}, 0, {H - VEC}), multiple_of(%c_{k}, {VEC})] : index\n"
             f"  %ch_{k} = index.add %cb_{k}, %cH : index\n"
             f"  %chb_{k} = index.assume %ch_{k} [range(%ch_{k}, {H}, {2 * H - VEC}), multiple_of(%ch_{k}, {VEC})] : index\n"
             f"  %ve_{k} = vector.load %ev[%tok, %cb_{k}] : view<[%tokens]x{H}xf32> -> vector<4xf32>\n")
        for s in range(HC):
            b += (f"  %vm_{s}_{k} = vector.load %mv[%tok, {s}, %cb_{k}] : view<[%tokens]x{HC}x{H}xf32> -> vector<4xf32>\n"
                  f"  vector.store %ve_{k}, %cv[%tok, {s}, %cb_{k}] : vector<4xf32>, view<[%tokens]x{HC}x{2 * H}xf32>\n"
                  f"  vector.store %vm_{s}_{k}, %cv[%tok, {s}, %chb_{k}] : vector<4xf32>, view<[%tokens]x{HC}x{2 * H}xf32>\n")
        t += b if rem is None else _guard(k, rem, "%col0", b)
    return t + "  kernel.return\n}\n"


# ======================================================================================================================
# g_mtp_hc_in (library, unlaunched): x[t, s*H + c] = e[t, c] + hs[t, s*H + c]
# ======================================================================================================================
def mtp_hc_in(geo):
    H, HC, R, eps = _g(geo)
    W = HC * H
    b = (f"    %ec_raw = index.rem %cc, %nh : index\n"
         f"    %ec = index.assume %ec_raw [range(%ec_raw, 0, {H - VEC}), multiple_of(%ec_raw, {VEC})] : index\n"
         f"    %ev = vector.load %e_view[%token, %ec] : view<[%tokens]x{H}xf32> -> vector<4xf32>\n"
         f"    %hv = vector.load %hs_view[%token, %cc] : view<[%tokens]x{W}xf32> -> vector<4xf32>\n"
         f"    %o = vector.addf %ev, %hv : vector<4xf32>\n"
         f"    vector.store %o, %x_view[%token, %cc] : vector<4xf32>, view<[%tokens]x{W}xf32>\n")
    loop = _loop("%hi", W, b)
    hi_line, rest = loop.split("\n", 1)
    return (_head_tok("g_mtp_hc_in", "%e: buffer, %hs: buffer, %x: buffer") + _tok_prologue(zero_f=False) + hi_line + "\n"
            + f"  %e_view = buffer.view %e[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
            f"  %hs_view = buffer.view %hs[%zero] : buffer -> view<[%tokens]x{W}xf32>\n"
            f"  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{W}xf32>\n"
            f"  %nh = index.constant {H} : index\n" + rest + "  kernel.return\n}\n")


# ======================================================================================================================
# g_split_qkv_gate: GDN [qkv C | z Z] rows -> qkv rows, z rows
# ======================================================================================================================
def split_qkv_gate(geo):
    H, HC, R, eps = _g(geo)
    dk, nk, Z = int(geo["ssm_state"]), int(geo["ssm_groups"]), int(geo["ssm_inner"])
    C = 2 * nk * dk + Z
    name = "g_split_qkv_gate"
    t = (_head_tok(name, "%src: buffer, %gq: buffer, %gz: buffer", tok="tok", lane="tid")
         + f"  %c{VEC} = index.constant {VEC} : index\n  %cC = index.constant {C} : index\n"
         f"  %col0 = index.mul %tid, %c{VEC} : index\n  %zero = index.constant 0 : offset\n"
         f"  %src_v = buffer.view %src[%zero] : buffer -> view<[%tokens]x{C + Z}xf32>\n"
         f"  %q_v = buffer.view %gq[%zero] : buffer -> view<[%tokens]x{C}xf32>\n"
         f"  %z_v = buffer.view %gz[%zero] : buffer -> view<[%tokens]x{Z}xf32>\n")
    for k, off, rem in _pass_lines("%col0", C):
        t += f"  %oc{k} = index.constant {off} : index\n"
        b = (f"  %cc{k} = index.add %col0, %oc{k} : index\n"
             f"  %cc{k}b = index.assume %cc{k} [range(%cc{k}, 0, {C - VEC}), multiple_of(%cc{k}, {VEC})] : index\n"
             f"  %vc{k} = vector.load %src_v[%tok, %cc{k}b] : view<[%tokens]x{C + Z}xf32> -> vector<4xf32>\n"
             f"  vector.store %vc{k}, %q_v[%tok, %cc{k}b] : vector<4xf32>, view<[%tokens]x{C}xf32>\n")
        t += b if rem is None else _guard(k, rem, "%col0", b).replace(f"%crem{k}", f"%cremq{k}").replace(f"%tl{k}", f"%tlq{k}")
    for k, off, rem in _pass_lines("%col0", Z):
        t += f"  %oz{k} = index.constant {off} : index\n"
        b = (f"  %cz{k} = index.add %col0, %oz{k} : index\n"
             f"  %cz{k}b = index.assume %cz{k} [range(%cz{k}, 0, {Z - VEC}), multiple_of(%cz{k}, {VEC})] : index\n"
             f"  %sz{k} = index.add %cz{k}b, %cC : index\n"
             f"  %sz{k}b = index.assume %sz{k} [range(%sz{k}, {C}, {C + Z - VEC}), multiple_of(%sz{k}, {VEC})] : index\n"
             f"  %vz{k} = vector.load %src_v[%tok, %sz{k}b] : view<[%tokens]x{C + Z}xf32> -> vector<4xf32>\n"
             f"  vector.store %vz{k}, %z_v[%tok, %cz{k}b] : vector<4xf32>, view<[%tokens]x{Z}xf32>\n")
        t += b if rem is None else _guard(k, rem, "%col0", b).replace(f"%crem{k}", f"%cremz{k}").replace(f"%tl{k}", f"%tlz{k}")
    return t + "  kernel.return\n}\n"


# ======================================================================================================================
# g_spec_rmsnorm_w (library, unlaunched): main's draft/gen_draft.py g_spec_rmsnorm at width HC*H (one rmsnorm over all streams)
# ======================================================================================================================
def spec_rmsnorm_w(geo):
    H, HC, R, eps = _g(geo)
    W = HC * H
    HG = W // Q8_GROUP
    assert HG <= WG, (f"gen_hc: g_spec_rmsnorm_w holds one 32-value group per lane: HC*H = {W} needs {HG} lanes > {WG} "
                      "(the kernel is not launched by the fork; it does not exist for this geometry)")
    return f"""kernel.def export("g_spec_rmsnorm_w") @g_spec_rmsnorm_w(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c{WG} = index.constant {WG} : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c{WG}, %c1, %c1) : index
}} launch(%tokens_arg: index, %input: buffer, %w: buffer, %output: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_TOKENS})] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [range(%token_id, 0, 2147483646), lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {WG - 1})] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %groups = index.constant {HG} : index
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %count = scalar.constant {_f(W)} : f32
  %active = index.cmp ult, %lane, %groups : index
  %in_view = buffer.view %input[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
  %xv = scf.if %active -> (vector<32xf32>) {{
    %bl = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %a = vector.load %in_view[%token, %bl, %c0] : view<[%tokens]x{HG}x32xf32> -> vector<32xf32>
    scf.yield %a : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
  %sq = vector.mulf %xv, %xv : vector<32xf32>
  %local = vector.reduce<addf> %sq, %zero_f : vector<32xf32>, f32
  %sum = kernel.workgroup.reduce<addf> %local : f32
  %mean = scalar.divf %sum, %count : f32
  %eps = scalar.constant {eps} : f32
  %stable = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %stable : f32
  %invs = vector.splat %inv : vector<32xf32>
  scf.if %active {{
    %bl = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %w_view = buffer.view %w[%zero] : buffer -> view<{HG}x32xf32>
    %out_view = buffer.view %output[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
    %wv = vector.load %w_view[%bl, %c0] : view<{HG}x32xf32> -> vector<32xf32>
    %n = vector.mulf %xv, %invs : vector<32xf32>
    %o = vector.mulf %n, %wv : vector<32xf32>
    vector.store %o, %out_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{HG}x32xf32>
  }}
  kernel.return
}}
"""


# ======================================================================================================================
# names / emit
# ======================================================================================================================
_LIVE_SKIP = None


def _live_skip_kernel():
    """gen_llm.live_skip_kernel without importing gen_llm (its import reads a model config): the function and the
    _TOKEN_ROW pattern it uses are compiled from gen_llm.py's source."""
    global _LIVE_SKIP
    if _LIVE_SKIP is None:
        import ast
        import os
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_llm.py"), encoding="utf-8").read()
        keep = [n for n in ast.parse(src).body
                if (isinstance(n, ast.FunctionDef) and n.name == "live_skip_kernel")
                or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "_TOKEN_ROW" for t in n.targets))]
        assert len(keep) == 2, "gen_hc: gen_llm.py no longer defines live_skip_kernel / _TOKEN_ROW"
        ns = {"re": re}
        exec(compile(ast.Module(body=keep, type_ignores=[]), "gen_llm.py", "exec"), ns)
        _LIVE_SKIP = ns["live_skip_kernel"]
    return _LIVE_SKIP


def _lv(text, name):
    """main's live-row post pass (gen_llm.live_skip_kernel): guard the body with info[t, 2] != 0, add %lv_info."""
    return _live_skip_kernel()(text, name)[0]


# the g_hc_pp flag combinations the fork carries (launched ones and the library ones of the same flag function)
PP_VARIANTS = [
    {}, {"h16": 1}, {"h16": 1, "kt": 1}, {"h16": 1, "kt": 1, "x16": 1}, {"h16": 1, "live": 1}, {"h16": 1, "live": 1, "kt": 1},
    {"h16": 1, "live": 1, "kt": 1, "x16": 1}, {"h16": 1, "live": 1, "x16": 1}, {"h16": 1, "x16": 1}, {"q8": 1}, {"q8": 1, "x16": 1},
    {"ni": 1}, {"ni": 1, "h16": 1}, {"ni": 1, "h16": 1, "live": 1},
]
PP_VARIANTS += [dict(v, post=1) for v in PP_VARIANTS if "ni" not in v]
PP_VARIANTS += [{"post": 1, "ni": 1}, {"post": 1, "ni": 1, "h16": 1}, {"post": 1, "ni": 1, "h16": 1, "kt": 1},
                {"post": 1, "ni": 1, "h16": 1, "kt": 1, "x16o": 1}, {"post": 1, "ni": 1, "h16": 1, "live": 1},
                {"post": 1, "ni": 1, "h16": 1, "live": 1, "kt": 1}, {"post": 1, "ni": 1, "h16": 1, "live": 1, "kt": 1, "x16o": 1},
                {"post": 1, "ni": 1, "h16": 1, "live": 1, "x16o": 1}, {"post": 1, "ni": 1, "h16": 1, "x16o": 1},
                {"post": 1, "ni": 1, "q8": 1}, {"post": 1, "ni": 1, "q8": 1, "x16o": 1}]
PP_VARIANTS += [{"inv": 1, "live": 1, "x16": 1}, {"post": 1, "inv": 1, "live": 1, "x16": 1}]   # prefill.hc.rebuild

OTHER = ["g_hc_spread", "g_hc_spread_x16", "g_hc_spread_lv", "g_hc_spread_lv_x16",
         "g_hc_act", "g_hc_act_lv", "g_hc_act_ks", "g_hc_act_q8", "g_hc_act_ks_f16",
         "g_hc_mix", "g_hc_mix_lv", "g_hc_mix_h16", "g_hc_mix_q8",
         "g_hc_post_pin", "g_hc_post_pin_x16", "g_mtp_hc_concat", "g_mtp_hc_in",
         "g_split_qkv_gate", "g_split_qkv_gate_lv", "g_spec_rmsnorm_w"]


def names(geo=None):
    out = OTHER + [pp_name(**v) for v in PP_VARIANTS]
    if geo is not None and (int(geo["hc"]) * int(geo["hidden"])) // Q8_GROUP > WG:
        out.remove("g_spec_rmsnorm_w")
    return out


def x16_stride(text, W, pad):
    """geo x16_pad (prefill.hc.rebuild, hc_llm): the f16 residual's rows are W + pad values apart. Every x16 kernel views it
    through %x_view (columns < W are the streams, the pad is never read). pad 64 = 16512-byte rows: with 16 KiB rows the fused
    GEMMs' 256 row reads of one K block hit the same DRAM channels (2.4x slower than a contiguous tile)."""
    if not pad:
        return text
    return "\n".join(l.replace(f"[%tokens]x{W}xf16>", f"[%tokens]x{W + pad}xf16>") if "%x_view" in l else l
                     for l in text.split("\n"))


def emit(name, geo):
    """Full kernel.def text of the kernel `name` for geometry `geo` (flags parsed from the name)."""
    text = _emit(name, geo)
    if re.search(r"_x16o?$", name):
        text = x16_stride(text, int(geo["hc"]) * int(geo["hidden"]), int(geo.get("x16_pad", 0)))
    return text


def _dead_skip(text, name, HC, per_token, h16=None):
    """choice prefill.hc.post_skip (_dsk): a dead row (info word 2 == 0: a finished or padding row of the chunk) writes only its
    1/rms = 0 (the fused GEMMs' liveness) and zero inject partials, and skips the residual update and both reductions.
    h16 = (H, kt) for the h16 live post kernels (prefill.hc.rebuild off): a dead row writes what the full kernel's live mask
    makes of it (its f16 hn row zero, both row scales 0) plus zero inject partials, without reading x, y or the weights."""
    head, rest = text.split(" launch(", 1)
    head = head.replace(re.search(r'export\("(\w+)"\)', head).group(1), name)
    anchor = re.search(r"  %lane = index\.assume [^\n]*\n", rest)
    cut = anchor.end()
    body = rest[cut:]
    assert body.count("  kernel.return\n}\n") == 1 and body.endswith("  kernel.return\n}\n"), name
    body = body[:-len("  kernel.return\n}\n")]
    streams = range(HC) if per_token else ["%s"]
    st = "".join(("" if h16 else f"      view.store %ds_zf, %ds_ir[%token, {s_}] : f32, view<[%tokens]x{HC}xf32>\n")
                 + "".join(f"      view.store %ds_zf, %ds_po[%token, {s_}, {j}] : f32, view<[%tokens]x{HC}x{HC}xf32>\n" for j in range(HC))
                 for s_ in streams)
    guard = ("  %ds_zero = index.constant 0 : offset\n"
             "  %ds_info = buffer.view %info[%ds_zero] : buffer -> view<[%tokens]x4xi32>\n"
             "  %ds_word = view.load %ds_info[%token, 2] : view<[%tokens]x4xi32> -> i32\n"
             "  %ds_i0 = scalar.constant 0 : i32\n  %ds_live = scalar.cmpi ne, %ds_word, %ds_i0 : i32\n  scf.if %ds_live {\n")
    if h16:
        H, kt = h16
        W = HC * H
        assert H % SPAN == 0 and not per_token, "gen_hc: the h16 dead-row skip is the per-(token, stream), H % 1024 == 0 form"
        st += ("      %ds_s0 = index.cmp eq, %s, %ds_c0 : index\n      scf.if %ds_s0 {\n"
               "        %ds_c1 = index.constant 1 : index\n"
               "        %ds_sv = buffer.view %scales[%ds_zero] : buffer -> view<[%tokens]x2xf32>\n"
               "        view.store %ds_zf, %ds_sv[%token, %ds_c0] : f32, view<[%tokens]x2xf32>\n"
               "        view.store %ds_zf, %ds_sv[%token, %ds_c1] : f32, view<[%tokens]x2xf32>\n      }\n")
        hz = ("    %ds_z4 = vector.splatf 0.0 : vector<4xf32>\n    %ds_zh = vector.fptrunc %ds_z4 : vector<4xf32> to vector<4xf16>\n"
              f"    %ds_cv = index.constant {VEC} : index\n    %ds_fc = index.mul %lane, %ds_cv : index\n"
              f"    %ds_nh = index.constant {H} : index\n    %ds_sb = index.mul %s, %ds_nh : index\n"
              "    %ds_base = index.add %ds_sb, %ds_fc : index\n")
        hz += (f"    %ds_hn = buffer.view %hn[%ds_zero] : buffer -> view<{W // KT}x[%tokens]x{KT}xf16>\n    %ds_ckt = index.constant {KT} : index\n"
               if kt else f"    %ds_hn = buffer.view %hn[%ds_zero] : buffer -> view<[%tokens]x{W}xf16>\n")
        for k, off, _ in _pass_lines("%ds_fc", H):
            hz += (f"    %ds_o{k} = index.constant {off} : index\n    %ds_ci{k}_raw = index.add %ds_base, %ds_o{k} : index\n"
                   f"    %ds_ci{k} = index.assume %ds_ci{k}_raw [range(%ds_ci{k}_raw, 0, {W - VEC}), multiple_of(%ds_ci{k}_raw, {VEC})] : index\n")
            if kt:
                hz += (f"    %ds_kc{k} = index.div %ds_ci{k}, %ds_ckt : index\n    %ds_ko{k}_raw = index.rem %ds_ci{k}, %ds_ckt : index\n"
                       f"    %ds_ko{k} = index.assume %ds_ko{k}_raw [range(%ds_ko{k}_raw, 0, {KT - VEC}), multiple_of(%ds_ko{k}_raw, {VEC})] : index\n"
                       f"    vector.store %ds_zh, %ds_hn[%ds_kc{k}, %token, %ds_ko{k}] : vector<4xf16>, view<{W // KT}x[%tokens]x{KT}xf16>\n")
            else:
                hz += f"    vector.store %ds_zh, %ds_hn[%token, %ds_ci{k}] : vector<4xf16>, view<[%tokens]x{W}xf16>\n"
    els = ("  } else {\n    %ds_c0 = index.constant 0 : index\n    %ds_first = index.cmp eq, %lane, %ds_c0 : index\n"
           "    scf.if %ds_first {\n      %ds_zf = scalar.constant 0.0 : f32\n"
           + ("" if h16 else f"      %ds_ir = buffer.view %ir[%ds_zero] : buffer -> view<[%tokens]x{HC}xf32>\n")
           + f"      %ds_po = buffer.view %pout[%ds_zero] : buffer -> view<[%tokens]x{HC}x{HC}xf32>\n" + st + "    }\n"
           + (hz if h16 else "") + "  }\n")
    return head + " launch(" + rest[:cut] + guard + body + els + "  kernel.return\n}\n"


def _emit(name, geo):
    if "_dsk_" in name:   # choice prefill.hc.post_skip: the dead-row early-out form of an inv post kernel
        base = name.replace("_dsk_", "_", 1)
        if re.fullmatch(r"g_hc_pp_post(_cmb)?_h16_live(_kt)?_x16", base):   # prefill.hc.rebuild off: the h16 live post kernels
            return _dead_skip(_emit(base, geo), name, int(geo["hc"]), False, h16=(int(geo["hidden"]), "_kt_" in base))
        assert re.fullmatch(r"g_hc_p[pt]_post(_cmb)?_inv_live_x16", base), name
        return _dead_skip(_emit(base, geo), name, int(geo["hc"]), base.startswith("g_hc_pt"))
    m = re.fullmatch(r"g_hc_pp((?:_(?:post|cmb|ni|h16|q8|inv|live|kt|x16o|x16))*)", name)
    if m:
        flags = m.group(1).split("_")[1:]
        assert len(set(flags)) == len(flags) and set(flags) <= set(PP_FLAGS), name
        text = hc_pp(geo, **{f: True for f in flags})
        canon = re.search(r'export\("(\w+)"\)', text).group(1)
        assert canon == name, f"gen_hc: flag order of {name} (expected {canon})"
        return text
    if name in ("g_hc_pt_post_inv_live_x16", "g_hc_pt_post_cmb_inv_live_x16"):
        return hc_pt(geo, cmb="_cmb_" in name)
    if name in ("g_hc_spread", "g_hc_spread_x16"):
        return hc_spread(geo, x16=name.endswith("_x16"))
    if name == "g_hc_spread_lv":
        return _lv(hc_spread(geo), "g_hc_spread")
    if name == "g_hc_spread_lv_x16":
        # lv of the x16 kernel, named with the lv flag before x16
        return _lv(hc_spread(geo, x16=True), "g_hc_spread_x16").replace("g_hc_spread_x16_lv", "g_hc_spread_lv_x16")
    if name in ("g_hc_act", "g_hc_act_ks", "g_hc_act_q8"):
        return hc_act(geo, ks="_ks" in name, q8="_q8" in name)
    if name == "g_hc_act_lv":
        return _lv(hc_act(geo), "g_hc_act")
    if name == "g_hc_act_ks_f16":
        return hc_act_ks_f16(geo)
    if name in ("g_hc_mix", "g_hc_mix_h16", "g_hc_mix_q8"):
        return hc_mix(geo, h16="_h16" in name, q8="_q8" in name)
    if name == "g_hc_mix_lv":
        return _lv(hc_mix(geo), "g_hc_mix")
    if name in ("g_hc_post_pin", "g_hc_post_pin_x16"):
        return hc_post_pin(geo, x16=name.endswith("_x16"))
    if name == "g_mtp_hc_concat":
        return mtp_hc_concat(geo)
    if name == "g_mtp_hc_in":
        return mtp_hc_in(geo)
    if name == "g_split_qkv_gate":
        return split_qkv_gate(geo)
    if name == "g_split_qkv_gate_lv":
        return _lv(split_qkv_gate(geo), "g_split_qkv_gate")
    if name == "g_spec_rmsnorm_w":
        return spec_rmsnorm_w(geo)
    raise KeyError(f"gen_hc: unknown kernel {name}")


# ======================================================================================================================
# numpy references (f32 math as the kernels round; f16 storage where the kernel stores f16)
# ======================================================================================================================
f32, f16 = np.float32, np.float16


def _sig(x):
    x = np.asarray(x, f32)
    return (f32(1) / (f32(1) + np.exp(-x))).astype(f32)


def _rms(x, eps, n):
    """x [..., n] f32 -> 1 / sqrt(mean(x^2) + eps) per row (f32)."""
    ss = np.sum(x.astype(f32) * x.astype(f32), axis=-1, dtype=f32)
    return (f32(1) / np.sqrt(ss / f32(n) + f32(eps))).astype(f32)


def ref_q8_rows(v):
    """int8 activation rows of v [T, W] (W % 32 == 0): returns (codes int8 [T, W], d [T, W/32] f32 (f16-rounded),
    code sums [T, W/32] f32). Buffer layout: codes as [T][W/32][8] i32 words (4 codes per word, little endian), then at
    byte offset T*W the meta [T][W/32][2] f32 = (d, sum). d = amax / 127 (f32); codes = round_half_away(v / d), 0 if amax=0."""
    T, W = v.shape
    g = v.astype(f32).reshape(T, W // Q8_GROUP, Q8_GROUP)
    am = np.max(np.abs(g), axis=-1)
    d = (am / f32(127)).astype(f32)
    with np.errstate(divide="ignore", invalid="ignore"):
        sc = g / d[..., None]
    rd = np.where(sc >= 0, np.floor(sc + f32(0.5)), np.ceil(sc - f32(0.5)))   # roundf
    rd = np.where(am[..., None] != 0, rd, 0).astype(f32)
    codes = rd.astype(np.int8)
    return codes.reshape(T, W), d.astype(f16).astype(f32), rd.sum(-1).astype(f32)


def ref_g_hc_spread(e, geo, x16=False):
    """e [T, H] f32 -> x [T, HC*H] (f32, or f16 with x16): every stream is a copy of the embedding (llama hc_init)."""
    x = np.tile(e.astype(f32), (1, int(geo["hc"])))
    return x.astype(f16) if x16 else x


def ref_g_hc_act(dr, geo, ks=False, q8=False):
    """dr [T, rank] f32 (ks: p [T, KS*rank], KS k-split partials summed in order 0..KS-1) -> d = silu(dr / HC) [T, rank] f32
    (q8: also ref_q8_rows(d)). llama: lo = silu((W_down @ xn) * (1/hc)). The kernel multiplies by 0.25 (exact for HC=4)."""
    R, HC = int(geo["rank"]), int(geo["hc"])
    if ks:
        KS = int(geo.get("ks", 4))
        acc = dr[:, :R].astype(f32)
        for k in range(1, KS):
            acc = (acc + dr[:, k * R:(k + 1) * R].astype(f32)).astype(f32)
        dr = acc
    g = (dr.astype(f32) * f32(1.0 / HC)).astype(f32)
    o = (g * _sig(g)).astype(f32)
    return (o, ref_q8_rows(o)) if q8 else o


def ref_g_hc_act_ks_f16(p, info, geo):
    """p [T, KS*rank] partials, info [T, 4] i32 (g_token_info rows; tag info[t,0] >= 0 = live) -> (s [T, 2] f32 = (scale, 1/scale),
    d16 [T, rank] f16 = f16(silu(sum/HC) * scale)); scale = 8192 / rowmax|o| when rowmax > 8192 else 1; dead rows: s = 0,
    d16 untouched (returned as zeros here)."""
    o = ref_g_hc_act(p, geo, ks=True)
    rmax = np.max(np.abs(o), axis=-1)
    need = rmax > f32(F16_LIMIT)
    sc = np.where(need, f32(F16_LIMIT) / rmax, f32(1)).astype(f32)
    inv = np.where(need, rmax / f32(F16_LIMIT), f32(1)).astype(f32)
    live = info[:, 0] >= 0
    s = np.where(live[:, None], np.stack([sc, inv], -1), 0).astype(f32)
    d16 = np.where(live[:, None], (o * sc[:, None]).astype(f32), 0).astype(f16)
    return s, d16


def ref_g_hc_mix(m, hn, geo, q8=False):
    """m [T, HC*H] f32 (the up projection, gate logits), hn [T, HC*H] (f32, or f16 for _h16) -> h [T, H] f32 =
    (sum_s sigmoid(m_s) * hn_s) * (1/HC), summed in stream order (llama build_hc_mix 'mixed'); q8: + ref_q8_rows(h)."""
    H, HC = int(geo["hidden"]), int(geo["hc"])
    acc = np.zeros((m.shape[0], H), f32)
    for s in range(HC):
        acc = (acc + (_sig(m[:, s * H:(s + 1) * H]) * hn[:, s * H:(s + 1) * H].astype(f32)).astype(f32)).astype(f32)
    o = (acc * f32(1.0 / HC)).astype(f32)
    return (o, ref_q8_rows(o)) if q8 else o


def _combine(x, y, pin, H, HC):
    """x_s + y * 2 sigmoid((1/HC) sum_k pin[t, k, s])"""
    z = (np.sum(pin.astype(f32), axis=1, dtype=f32) * f32(1.0 / HC)).astype(f32)     # [T, HC]
    g = (_sig(z) * f32(2)).astype(f32)
    xs = x.astype(f32).reshape(-1, HC, H)
    return (xs + (y.astype(f32)[:, None, :] * g[:, :, None]).astype(f32)).astype(f32).reshape(-1, HC * H)


def ref_g_hc_pp(x, w, geo, iw=None, y=None, pin=None, info=None, post=False, ni=False, h16=False, q8=False, live=False,
                kt=False, x16=False, x16o=False):
    """g_hc_pp* contract. Inputs: x [T, HC*H] residual (f16 with x16/x16o, else f32), w [HC*H] f32 (hc_*_norm, 1 + w folded),
    iw [HC, HC*H] f32 (the inject rows of hc_*_down_inject, f32), post: y [T, H] f32 block output and pin [T, HC, HC] f32
    (the previous mixer's per-stream inject partials), info [T, 4] i32 (live: info[t, 2] != 0).
    Computes (llama build_hc_combine then build_hc_mix's grouped rmsnorm + the inject partials):
      post: x_s += y * 2 sigmoid((1/HC) sum_k pin[t, k, s]); stored back to x (f16 with x16), or to xout f32 (x16o)
      hn = x_s * rsqrt(mean_s(x_s^2) + eps) * w   per stream s (mean over H)
      inject: pout[t, s, j] = sum_{c in stream s} hn[c] * iw[j, c] (per-stream partial: inj_j = (1/HC) sum_s pout[s, j])
    hn storage: f32 [T, HC*H]; h16: f16 [T, HC*H] + scales [T, 2] = (1, 1) (live: dead rows hn = 0, scales = 0);
    kt: f16 [HC*H/64][T][64]; q8: f32 + ref_q8_rows(hn). Returns dict of outputs."""
    H, HC, eps = int(geo["hidden"]), int(geo["hc"]), geo["eps"]
    xf = x.astype(f32)
    out = {}
    if post:
        xf = _combine(xf, y, pin, H, HC)
        if x16:
            out["x"] = xf.astype(f16)
        elif x16o:
            out["xout"] = xf
        else:
            out["x"] = xf
    xs = xf.reshape(-1, HC, H)
    inv = _rms(xs, eps, H)
    hn = ((xs * inv[..., None]).astype(f32) * w.astype(f32).reshape(HC, H)).astype(f32).reshape(-1, HC * H)
    if h16:
        lv = (info[:, 2] != 0) if live else np.ones(len(x), bool)
        h = np.where(lv[:, None], hn, 0).astype(f16)
        out["scales"] = np.where(lv, 1.0, 0.0).astype(f32)[:, None].repeat(2, 1)
        out["hn"] = h.reshape(-1, HC * H // KT, KT).transpose(1, 0, 2) if kt else h
    else:
        out["hn"] = hn
        if q8:
            out["hq"] = ref_q8_rows(hn)
    if not ni:
        out["pout"] = np.einsum("tsc,jsc->tsj", hn.reshape(-1, HC, H), iw.astype(f32).reshape(HC, HC, H)).astype(f32)
    return out


def ref_g_hc_post_pin(x, y, pin, geo, x16=False):
    """x [T, HC*H] (f16 with x16), y [T, H] f32, pin [T, HC, HC] f32 -> x_s + y * 2 sigmoid((1/HC) sum_k pin[t, k, s])
    (llama build_hc_combine), stored in x's format."""
    o = _combine(x.astype(f32), y, pin, int(geo["hidden"]), int(geo["hc"]))
    return o.astype(f16) if x16 else o


def ref_g_mtp_hc_concat(e, mh, geo):
    """e [T, H] f32 (enorm(embedding)), mh [T, HC, H] f32 (hnorm per stream) -> cat [T, HC, 2H] = [e ; mh_s]
    (llama graph_mtp: ggml_concat(e_norm repeated over streams, h_norm), the eh_proj input)."""
    HC = int(geo["hc"])
    return np.concatenate([np.repeat(e.astype(f32)[:, None, :], HC, 1), mh.astype(f32)], -1)


def ref_g_mtp_hc_in(e, hs, geo):
    """e [T, H] f32, hs [T, HC*H] f32 -> x [T, HC*H] = e + hs_s per stream (eh_proj split into a shared embedding half and
    a per-stream hidden half)."""
    return (np.tile(e.astype(f32), (1, int(geo["hc"]))) + hs.astype(f32)).astype(f32)


def ref_g_split_qkv_gate(src, geo):
    """src [T, C + Z] f32 (fused GDN projection: qkv C = 2*groups*state + inner, then z Z = inner) -> (qkv [T, C], z [T, Z])."""
    C = 2 * int(geo["ssm_groups"]) * int(geo["ssm_state"]) + int(geo["ssm_inner"])
    return src[:, :C].astype(f32), src[:, C:].astype(f32)


def ref_g_spec_rmsnorm_w(x, w, geo):
    """x [T, HC*H] f32, w [HC*H] f32 -> rmsnorm over the whole HC*H row * w (not the per-stream norm)."""
    W = int(geo["hc"]) * int(geo["hidden"])
    return ((x.astype(f32) * _rms(x, geo["eps"], W)[:, None]).astype(f32) * w.astype(f32)).astype(f32)
