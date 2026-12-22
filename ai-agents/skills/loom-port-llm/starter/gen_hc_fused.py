"""Fused decode hyper-connection mixer (choice decode.hc.fused, HC_DECODE_FUSED): the whole decode-shaped mixer of a qwen4exp
trunk layer (gen_hc.py's g_hc_pp[_post]_q8_x16 + down matvec + g_hc_act_q8 + up matvec + g_hc_mix_q8, five launches) for
packets of at most 4 tokens, as one launch of R/4 workgroups with two grid-wide barriers (HC_DECODE_FUSED=1), or as three
launches split at those barriers (HC_DECODE_FUSED=3). The grid barriers are split (arrive, then wait), and every workgroup issues
the loads of its slice of the next phase's weights in between, so they stream while the slowest workgroup arrives; the
mixer streams its 4.4 MB of Q8_0 weights once.

Workgroup w (NWG = rank / 4 workgroups of 256 lanes; needs HC = 4 and hidden = 8 * rank, so w owns 32 features):
  phase 1  columns {s*H + 32w + i : s < 4, i < 32} of every token: [post: x_s += y * 2 sigmoid(inj_prev_s), stored f16],
           xw = x * norm (f32, kept in registers), int8 rows of xw per 32-column group (q8: codes + d, scratch), and the
           per-(token, stream) partials sum x^2 and xw . inject_j (scratch [NWG][4][4][8]).
  barrier
  phase 2  inv_s = rsqrt(sum x^2 / H + eps) from the 64 partials in a fixed order (every workgroup); workgroup 0 writes
           the inject partials pout[t, s, j] = inv_s * sum xw . inject_j; rows 4w..4w+3 of the down projection
           lo = sum_s inv_s * (W_down,s . q8(xw_s)) (integer dot4 per 32-group), silu(lo / 4) -> scratch [4][rank] f32.
  barrier
  phase 3  the 128 up rows {s*H + 32w + i} against int8 rows of lo (as g_hc_act_q8 makes them, in LDS), gate; mixed h = (1/4) sum_s
           sigmoid(gate_s) * xw_s * inv_s for the 32 features, stored f32 and as int8 rows (the block's matvec input).

Numerics (moved, not bit-identical to the five kernels): the down projection contracts int8 codes of x * norm before the
per-stream 1/rms (the base quantizes the normalized row: the same codes up to float rounding; the block scale is the
base's f16-rounded d of the normalized row), lo is quantized as g_hc_act_q8 does, and the sums run in another order.

The grid barrier: arrive = device release fence, then lane 0 adds 1 to a device counter (acq_rel) and keeps the next
multiple of NWG; wait = lane 0 spins on an acquire load until the counter reaches it, then a device acquire fence. The
counter is zeroed once per command execution (g_hc_fd_zero); NWG workgroups must be co-resident (64 x 256 lanes on
gfx1151's 40 CUs: the kernel's register budget keeps two workgroups per CU).
"""
import numpy as np

WG = 256
TMAX = 4          # tokens per launch (decode / verify packets of at most 4 tokens)
Q8B = 34          # bytes of a Q8_0 block
f32, f16 = np.float32, np.float16


def geo_ok(geo):
    H, HC, R = int(geo["hidden"]), int(geo["hc"]), int(geo["rank"])
    return HC == 4 and R % 64 == 0 and H == 8 * R


def _g(geo):
    assert geo_ok(geo), f"gen_hc_fused: needs hc 4, rank % 64 == 0 and hidden == 8 * rank ({geo})"
    H, HC, R = int(geo["hidden"]), int(geo["hc"]), int(geo["rank"])
    eps = repr(float(np.float32(geo["eps"])))
    return H, HC, R, eps


def scratch_bytes(geo):
    """(xq, part, lo, sync) byte sizes of the fixed scratch (allocated once per program by hc_llm.prologue)."""
    H, HC, R, _ = _g(geo)
    W = HC * H
    nwg = R // 4
    return (TMAX * W + TMAX * (W // 32) * 4, nwg * TMAX * HC * 8 * 4, TMAX * R * 4, 256)


def names(mode):
    """Kernel names a mode launches (mode 1: one launch; 3: three launches)."""
    if mode == 1:
        return ["g_hc_fd_zero", "g_hc_fd_q8_post_x16", "g_hc_fd_q8_pp_x16"]
    return ["g_hc_fd1_q8_post_x16", "g_hc_fd1_q8_pp_x16", "g_hc_fd2_q8", "g_hc_fd3_q8"]


# ------------------------------------------------------------------------------------------------------------ text pieces
def _consts(geo):
    H, HC, R, eps = _g(geo)
    W = HC * H
    nwg = R // 4
    return (
        "  %zero = index.constant 0 : offset\n"
        "  %c0 = index.constant 0 : index\n  %c1 = index.constant 1 : index\n  %c2 = index.constant 2 : index\n"
        "  %c3 = index.constant 3 : index\n  %c4 = index.constant 4 : index\n  %c8 = index.constant 8 : index\n"
        "  %c16 = index.constant 16 : index\n  %c32 = index.constant 32 : index\n  %c64 = index.constant 64 : index\n"
        f"  %cH = index.constant {H} : index\n  %cG = index.constant {H // 32} : index\n"
        "  %zf = scalar.constant 0.0 : f32\n  %zi = scalar.constant 0 : i32\n  %onef = scalar.constant 1.0 : f32\n"
        "  %qf = scalar.constant 0.25 : f32\n  %twof = scalar.constant 2.0 : f32\n  %f127 = scalar.constant 127.0 : f32\n"
        f"  %countf = scalar.constant {float(H)!r} : f32\n  %eps = scalar.constant {eps} : f32\n"
        "  %d1 = scalar.constant 1 : i32\n  %d2 = scalar.constant 2 : i32\n  %d4 = scalar.constant 4 : i32\n"
        "  %d8 = scalar.constant 8 : i32\n  %w32 = scalar.constant 32 : i32\n"
        "  %z2 = vector.splatf 0.0 : vector<2xf32>\n  %z4 = vector.splatf 0.0 : vector<4xf32>\n"
        "  %z1i = vector.splati 0 : vector<1xi32>\n"
        "  %wg_id = kernel.workgroup.id<x> : index\n"
        f"  %wg = index.min %wg_id, %c{nwg - 1}x : index\n"
        "  %lane_id = kernel.workitem.id<x> : index\n"
        f"  %lane = index.assume %lane_id [range(%lane_id, 0, {WG - 1})] : index\n"
        "  %wave = index.div %lane, %c32 : index\n  %wl = index.rem %lane, %c32 : index\n"
        # phase-1 / mix lane layout: token, stream, first of two columns
        "  %p_tok = index.div %lane, %c64 : index\n  %p_s16 = index.div %lane, %c16 : index\n"
        "  %p_s = index.rem %p_s16, %c4 : index\n  %p_l16 = index.rem %lane, %c16 : index\n"
        "  %p_i = index.mul %p_l16, %c2 : index\n  %p_wf = index.mul %wg, %c32 : index\n"
        "  %p_f = index.add %p_wf, %p_i : index\n  %p_sb = index.mul %p_s, %cH : index\n"
        "  %p_col = index.add %p_sb, %p_f : index\n  %p_bs = index.mul %p_s, %cG : index\n"
        "  %p_b = index.add %p_bs, %wg : index\n"
        "  %p_live = index.cmp ult, %p_tok, %tokens : index\n")


def _views(geo, lo=True):
    H, HC, R, _ = _g(geo)
    W = HC * H
    G = W // 32
    nwg = R // 4
    return (f"  %xqc_v = buffer.view %xq[%zero] : buffer -> view<{TMAX}x{G}x32xi8>\n"
            f"  %xqw_v = buffer.view %xq[%zero] : buffer -> view<{TMAX}x{G}x8xi32>\n"
            f"  %xqd_off = index.constant {TMAX * W} : offset\n"
            f"  %xqd_v = buffer.view %xq[%xqd_off] : buffer -> view<{TMAX}x{G}xf32>\n"
            f"  %part_v = buffer.view %part[%zero] : buffer -> view<{nwg}x{TMAX}x{HC}x8xf32>\n"
            + (f"  %lo_v = buffer.view %lo[%zero] : buffer -> view<{TMAX}x{R}xf32>\n" if lo else ""))


def _xor_sum(v, p, dists, op="addf"):
    """xor-shuffle reduce (width 32) of the f32 %v over the lanes `dists` span; returns (text, result)."""
    s, prev = "", v
    for d in dists:
        s += (f"  %{p}_s{d}, %{p}_u{d} = kernel.subgroup.shuffle<xor> {prev}, %d{d}, %w32 : f32, i32, i32\n"
              f"  %{p}_r{d} = scalar.{op} {prev}, %{p}_s{d} : f32\n")
        prev = f"%{p}_r{d}"
    return s, prev


def _phase1_load(geo, post):
    """Phase-1 loads (issued before the weight prefetch): x (2 f16), [y (2 f32), pin (4)], norm (2), inject (4 x 2)."""
    H, HC, R, _ = _g(geo)
    W = HC * H
    rt = ["vector<2xf16>", "vector<2xf32>"] + ["vector<2xf32>"] * 4 + (["vector<2xf32>", "f32", "f32", "f32", "f32"] if post else [])
    names_ = ["%l_x", "%l_w"] + [f"%l_iw{j}" for j in range(4)] + (["%l_y", "%l_p0", "%l_p1", "%l_p2", "%l_p3"] if post else [])
    t = (f"  %x_v = buffer.view %x[%zero] : buffer -> view<[%tokens]x{W}xf16>\n"
         f"  %w_v = buffer.view %w[%zero] : buffer -> view<{W}xf32>\n"
         f"  %iw_v = buffer.view %iw[%zero] : buffer -> view<{HC}x{W}xf32>\n")
    if post:
        t += (f"  %y_v = buffer.view %y[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
              f"  %pin_v = buffer.view %pin[%zero] : buffer -> view<[%tokens]x{HC}x{HC}xf32>\n")
    t += f"  %pc = index.assume %p_col [range(%p_col, 0, {W - 2}), multiple_of(%p_col, 2)] : index\n"
    t += f"  {', '.join(names_)} = scf.if %p_live -> ({', '.join(rt)}) {{\n"
    t += "    %pt = index.assume %p_tok [lt(%p_tok, %tokens)] : index\n"
    t += f"    %a_x = vector.load %x_v[%pt, %pc] : view<[%tokens]x{W}xf16> -> vector<2xf16>\n"
    t += f"    %a_w = vector.load %w_v[%pc] : view<{W}xf32> -> vector<2xf32>\n"
    for j in range(4):
        t += f"    %a_iw{j} = vector.load %iw_v[{j}, %pc] : view<{HC}x{W}xf32> -> vector<2xf32>\n"
    ys = ""
    if post:
        t += (f"    %pf = index.assume %p_f [range(%p_f, 0, {H - 2}), multiple_of(%p_f, 2)] : index\n"
              f"    %a_y = vector.load %y_v[%pt, %pf] : view<[%tokens]x{H}xf32> -> vector<2xf32>\n")
        for k in range(4):
            t += f"    %a_p{k} = view.load %pin_v[%pt, {k}, %p_s] : view<[%tokens]x{HC}x{HC}xf32> -> f32\n"
        ys = ", %a_y, %a_p0, %a_p1, %a_p2, %a_p3"
    t += f"    scf.yield %a_x, %a_w, %a_iw0, %a_iw1, %a_iw2, %a_iw3{ys} : {', '.join(rt)}\n  }} else {{\n"
    t += "    %zh2 = vector.splatf 0.0 : vector<2xf16>\n"
    t += "    scf.yield %zh2, %z2, %z2, %z2, %z2, %z2" + (", %z2, %zf, %zf, %zf, %zf" if post else "") + f" : {', '.join(rt)}\n  }}\n"
    return t


def _down_prefetch(geo):
    """Lane's 4 down blocks (row 4w + lane/64, block lane%64 + 64 s of stream s): codes + scale."""
    H, HC, R, _ = _g(geo)
    W = HC * H
    G = W // 32
    wb = W * R // 32 * Q8B
    t = ("  %dn_r = index.div %lane, %c64 : index\n  %dn_l = index.rem %lane, %c64 : index\n"
         "  %dn_row0 = index.mul %wg, %c4 : index\n  %dn_row = index.add %dn_row0, %dn_r : index\n"
         f"  %dn_rb = index.constant {G * Q8B} : offset\n  %dn_ro = index.scale %dn_row, %dn_rb : index, offset -> offset\n"
         f"  %q8b = index.constant {Q8B} : offset\n  %two_b = index.constant 2 : offset\n")
    for s in range(4):
        t += (f"  %dn_bo{s} = index.constant {64 * s} : index\n  %dn_b{s} = index.add %dn_l, %dn_bo{s} : index\n"
              f"  %dn_bb{s} = index.scale %dn_b{s}, %q8b : index, offset -> offset\n"
              f"  %dn_o{s} = index.add %dn_ro, %dn_bb{s} : offset\n"
              f"  %dn_sv{s} = buffer.view %wd[%dn_o{s}] : buffer -> view<1xf16>\n"
              f"  %dn_sh{s} = view.load %dn_sv{s}[0] : view<1xf16> -> f16\n"
              f"  %dn_co{s} = index.add %dn_o{s}, %two_b : offset\n"
              f"  %dn_cv{s} = buffer.view %wd[%dn_co{s}] : buffer -> view<32xi8>\n"
              f"  %dn_q{s} = vector.load %dn_cv{s}[0] : view<32xi8> -> vector<32xi8>\n")
    return t


def _up_prefetch(geo):
    """Lane's up blocks: row s*H + 32w + i (q = lane/2: s = q/32, i = q%32), blocks half*KBL .. +KBL (KBL = rank/64)."""
    H, HC, R, _ = _g(geo)
    KB = R // 32
    KBL = KB // 2
    t = ("  %up_q = index.div %lane, %c2 : index\n  %up_h = index.rem %lane, %c2 : index\n"
         "  %up_s = index.div %up_q, %c32 : index\n  %up_i = index.rem %up_q, %c32 : index\n"
         "  %up_sb = index.mul %up_s, %cH : index\n  %up_wf = index.mul %wg, %c32 : index\n"
         "  %up_n0 = index.add %up_sb, %up_wf : index\n  %up_n = index.add %up_n0, %up_i : index\n"
         f"  %up_rb = index.constant {KB * Q8B} : offset\n  %up_ro = index.scale %up_n, %up_rb : index, offset -> offset\n"
         f"  %up_kbl = index.constant {KBL} : index\n  %up_kbase = index.mul %up_h, %up_kbl : index\n"
         f"  %q8b_u = index.constant {Q8B} : offset\n  %two_bu = index.constant 2 : offset\n")
    for m in range(KBL):
        t += (f"  %up_mo{m} = index.constant {m} : index\n  %up_kb{m} = index.add %up_kbase, %up_mo{m} : index\n"
              f"  %up_bb{m} = index.scale %up_kb{m}, %q8b_u : index, offset -> offset\n"
              f"  %up_o{m} = index.add %up_ro, %up_bb{m} : offset\n"
              f"  %up_sv{m} = buffer.view %wu[%up_o{m}] : buffer -> view<1xf16>\n"
              f"  %up_sh{m} = view.load %up_sv{m}[0] : view<1xf16> -> f16\n"
              f"  %up_co{m} = index.add %up_o{m}, %two_bu : offset\n"
              f"  %up_cv{m} = buffer.view %wu[%up_co{m}] : buffer -> view<32xi8>\n"
              f"  %up_q{m} = vector.load %up_cv{m}[0] : view<32xi8> -> vector<32xi8>\n")
    return t


def _phase1_compute(geo, post, keep_xw_store=False):
    """Combine, xw, int8 codes of xw, partials. Leaves %xw (vector<2xf32>) for the mix."""
    H, HC, R, _ = _g(geo)
    W = HC * H
    G = W // 32
    nwg = R // 4
    t = "  %xf0 = vector.extf %l_x : vector<2xf16> to vector<2xf32>\n"
    if post:
        t += ("  %pg0 = scalar.addf %zf, %l_p0 : f32\n  %pg1 = scalar.addf %pg0, %l_p1 : f32\n"
              "  %pg2 = scalar.addf %pg1, %l_p2 : f32\n  %pg3 = scalar.addf %pg2, %l_p3 : f32\n"
              "  %pgz = scalar.mulf %pg3, %qf : f32\n  %pgs = scalar.logisticf<afn> %pgz : f32\n"
              "  %pgg = scalar.mulf %pgs, %twof : f32\n  %pgv = vector.splat %pgg : vector<2xf32>\n"
              "  %piy = vector.mulf %l_y, %pgv : vector<2xf32>\n  %xf = vector.addf %xf0, %piy : vector<2xf32>\n"
              "  scf.if %p_live {\n"
              "    %pt2 = index.assume %p_tok [lt(%p_tok, %tokens)] : index\n"
              "    %xh = vector.fptrunc %xf : vector<2xf32> to vector<2xf16>\n"
              f"    vector.store %xh, %x_v[%pt2, %pc] : vector<2xf16>, view<[%tokens]x{W}xf16>\n"
              "  }\n")
    else:
        t += "  %xf = vector.addf %xf0, %z2 : vector<2xf32>\n"
    t += ("  %xw = vector.mulf %xf, %l_w : vector<2xf32>\n"
          "  %xsq = vector.mulf %xf, %xf : vector<2xf32>\n"
          "  %ss_l = vector.reduce<addf> %xsq, %zf : vector<2xf32>, f32\n")
    for j in range(4):
        t += (f"  %ip{j} = vector.mulf %xw, %l_iw{j} : vector<2xf32>\n"
              f"  %ia_l{j} = vector.reduce<addf> %ip{j}, %zf : vector<2xf32>, f32\n")
    t += ("  %xa = vector.absf %xw : vector<2xf32>\n"
          "  %am_l = vector.reduce<maxnumf> %xa, %zf : vector<2xf32>, f32\n")
    dists = (1, 2, 4, 8)
    s, ss = _xor_sum("%ss_l", "ssr", dists)
    t += s
    ias = []
    for j in range(4):
        s, r = _xor_sum(f"%ia_l{j}", f"iar{j}", dists)
        t += s
        ias.append(r)
    s, am = _xor_sum("%am_l", "amr", dists, op="maxnumf")
    t += s
    t += (f"  %qd = scalar.divf {am}, %f127 : f32\n"
          f"  %qnz = scalar.cmpf one, {am}, %zf : f32\n"
          "  %qdv = vector.splat %qd : vector<2xf32>\n"
          "  %qsc = vector.divf %xw, %qdv : vector<2xf32>\n"
          "  %qrd = vector.roundf %qsc : vector<2xf32>\n"
          "  %qnzv = vector.splat %qnz : vector<2xi1>\n"
          "  %qrs = vector.select %qnzv, %qrd, %z2 : vector<2xf32>\n"
          "  %qc = vector.fptosi %qrs : vector<2xf32> to vector<2xi8>\n"
          "  %p_first = index.cmp eq, %p_l16, %c0 : index\n"
          "  %p_pub = scalar.andi %p_live, %p_first : i1\n"
          "  scf.if %p_live {\n"
          "    %pt3 = index.assume %p_tok [lt(%p_tok, %c4)] : index\n"
          f"    %pb3 = index.assume %p_b [range(%p_b, 0, {G - 1})] : index\n"
          "    %pi3 = index.assume %p_i [range(%p_i, 0, 30), multiple_of(%p_i, 2)] : index\n"
          f"    vector.store %qc, %xqc_v[%pt3, %pb3, %pi3] : vector<2xi8>, view<{TMAX}x{G}x32xi8>\n"
          "  }\n"
          "  scf.if %p_pub {\n"
          "    %pt4 = index.assume %p_tok [lt(%p_tok, %c4)] : index\n"
          f"    %pb4 = index.assume %p_b [range(%p_b, 0, {G - 1})] : index\n"
          f"    %ps4 = index.assume %p_s [range(%p_s, 0, 3)] : index\n"
          f"    view.store %qd, %xqd_v[%pt4, %pb4] : f32, view<{TMAX}x{G}xf32>\n"
          f"    view.store {ss}, %part_v[%wg, %pt4, %ps4, 0] : f32, view<{nwg}x{TMAX}x{HC}x8xf32>\n")
    for j in range(4):
        t += f"    view.store {ias[j]}, %part_v[%wg, %pt4, %ps4, {j + 1}] : f32, view<{nwg}x{TMAX}x{HC}x8xf32>\n"
    t += "  }\n"
    if keep_xw_store:   # three-launch form: the mix's xw goes through scratch (%xwb [4][W] f32)
        t += ("  scf.if %p_live {\n"
              "    %pt5 = index.assume %p_tok [lt(%p_tok, %c4)] : index\n"
              f"    %xwb_v = buffer.view %xwb[%zero] : buffer -> view<{TMAX}x{W}xf32>\n"
              f"    vector.store %xw, %xwb_v[%pt5, %pc] : vector<2xf32>, view<{TMAX}x{W}xf32>\n"
              "  }\n")
    return t


def _inv_block(geo, write_pout):
    """inv[t, s] from the partials (lane c = lane/16 is (t, s), sub = lane%16 sums workgroups sub + 16 k), into LDS %inv_l;
    write_pout: workgroup 0 also writes pout[t, s, j]."""
    H, HC, R, _ = _g(geo)
    nwg = R // 4
    K = nwg // 16
    assert nwg % 16 == 0
    t = ("  %iv_c = index.div %lane, %c16 : index\n  %iv_sub = index.rem %lane, %c16 : index\n"
         "  %iv_t = index.div %iv_c, %c4 : index\n  %iv_s = index.rem %iv_c, %c4 : index\n"
         "  %iv_live = index.cmp ult, %iv_t, %tokens : index\n"
         "  %is_wg0 = index.cmp eq, %wg_id, %c0 : index\n")
    nv = 5 if write_pout else 1
    rt = ", ".join(["f32"] * nv)
    t += f"  {', '.join(f'%iv_a{k}' for k in range(nv))} = scf.if %iv_live -> ({rt}) {{\n"
    t += ("    %ivt = index.assume %iv_t [lt(%iv_t, %c4)] : index\n"
          "    %ivs = index.assume %iv_s [range(%iv_s, 0, 3)] : index\n")
    accs = ["%zf"] * nv
    for k in range(K):
        t += (f"    %ivo{k} = index.constant {16 * k} : index\n    %ivw{k}_r = index.add %iv_sub, %ivo{k} : index\n"
              f"    %ivw{k} = index.assume %ivw{k}_r [range(%ivw{k}_r, 0, {nwg - 1})] : index\n")
        for v in range(nv):
            t += (f"    %ivl{k}_{v} = view.load %part_v[%ivw{k}, %ivt, %ivs, {v}] : view<{nwg}x{TMAX}x{HC}x8xf32> -> f32\n"
                  f"    %iva{k}_{v} = scalar.addf {accs[v]}, %ivl{k}_{v} : f32\n")
            accs[v] = f"%iva{k}_{v}"
    t += f"    scf.yield {', '.join(accs)} : {rt}\n  }} else {{\n    scf.yield {', '.join(['%zf'] * nv)} : {rt}\n  }}\n"
    s, ss = _xor_sum("%iv_a0", "ivr0", (1, 2, 4, 8))
    t += s
    t += (f"  %iv_mean = scalar.divf {ss}, %countf : f32\n  %iv_st = scalar.addf %iv_mean, %eps : f32\n"
          "  %iv_inv = scalar.rsqrtf %iv_st : f32\n"
          "  %inv_bytes = index.constant 64 : offset\n  %inv_buf = buffer.alloca<workgroup> align(16) %inv_bytes : buffer\n"
          "  %inv_l = buffer.view %inv_buf[%zero] : buffer -> view<16xf32>\n"
          "  %iv_first = index.cmp eq, %iv_sub, %c0 : index\n"
          "  scf.if %iv_first {\n"
          "    %ivc = index.assume %iv_c [range(%iv_c, 0, 15)] : index\n"
          "    view.store %iv_inv, %inv_l[%ivc] : f32, view<16xf32>\n  }\n")
    if write_pout:
        injs = []
        for v in range(1, 5):
            s, r = _xor_sum(f"%iv_a{v}", f"ivr{v}", (1, 2, 4, 8))
            t += s
            injs.append(r)
        t += ("  %iv_p0 = scalar.andi %iv_first, %iv_live : i1\n  %iv_pub = scalar.andi %iv_p0, %is_wg0 : i1\n"
              "  scf.if %iv_pub {\n"
              "    %ivt2 = index.assume %iv_t [lt(%iv_t, %tokens)] : index\n"
              "    %ivs2 = index.assume %iv_s [range(%iv_s, 0, 3)] : index\n"
              f"    %pout_v = buffer.view %pout[%zero] : buffer -> view<[%tokens]x{HC}x{HC}xf32>\n")
        for j in range(4):
            t += (f"    %pv{j} = scalar.mulf {injs[j]}, %iv_inv : f32\n"
                  f"    view.store %pv{j}, %pout_v[%ivt2, %ivs2, {j}] : f32, view<[%tokens]x{HC}x{HC}xf32>\n")
        t += "  }\n"
    t += "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    return t


def _down_block(geo):
    """Rows 4w..4w+3 of the down projection for the live tokens, silu(lo / 4) -> %lo scratch."""
    H, HC, R, _ = _g(geo)
    W = HC * H
    G = W // 32
    t = "  %dsc0 = scalar.extf %dn_sh0 : f16 to f32\n  %dsc1 = scalar.extf %dn_sh1 : f16 to f32\n"
    t += "  %dsc2 = scalar.extf %dn_sh2 : f16 to f32\n  %dsc3 = scalar.extf %dn_sh3 : f16 to f32\n"
    for s in range(4):
        for k in range(8):
            t += f"  %dk{s}_{k} = vector.slice %dn_q{s}[{4 * k}] : vector<32xi8> -> vector<4xi8>\n"
    t += ("  %red_bytes = index.constant 128 : offset\n  %red_buf = buffer.alloca<workgroup> align(16) %red_bytes : buffer\n"
          "  %red_l = buffer.view %red_buf[%zero] : buffer -> view<8x4xf32>\n"
          "  %wl0 = index.cmp eq, %wl, %c0 : index\n")
    for tk in range(TMAX):
        t += (f"  %ct{tk} = index.constant {tk} : index\n  %lt{tk} = index.cmp ult, %ct{tk}, %tokens : index\n"
              f"  %da{tk} = scf.if %lt{tk} -> (f32) {{\n")
        acc = "%zf"
        for s in range(4):
            t += (f"    %xb{tk}_{s} = index.assume %dn_b{s} [range(%dn_b{s}, 0, {G - 1})] : index\n"
                  f"    %xw{tk}_{s} = vector.load %xqw_v[{tk}, %xb{tk}_{s}, 0] : view<{TMAX}x{G}x8xi32> -> vector<8xi32>\n"
                  f"    %xc{tk}_{s} = vector.bitcast %xw{tk}_{s} : vector<8xi32> to vector<32xi8>\n"
                  f"    %xd{tk}_{s} = view.load %xqd_v[{tk}, %xb{tk}_{s}] : view<{TMAX}x{G}xf32> -> f32\n"
                  f"    %iv{tk}_{s} = view.load %inv_l[{4 * tk + s}] : view<16xf32> -> f32\n")
            a = "%z1i"
            for k in range(8):
                t += (f"    %xk{tk}_{s}_{k} = vector.slice %xc{tk}_{s}[{4 * k}] : vector<32xi8> -> vector<4xi8>\n"
                      f"    %ac{tk}_{s}_{k} = vector.dot4i<s8s8> %dk{s}_{k}, %xk{tk}_{s}_{k}, {a} : vector<4xi8>, vector<4xi8>, vector<1xi32>\n")
                a = f"%ac{tk}_{s}_{k}"
            t += (f"    %ie{tk}_{s} = vector.extract {a}[0] : vector<1xi32> -> i32\n"
                  f"    %if{tk}_{s} = scalar.sitofp %ie{tk}_{s} : i32 to f32\n"
                  # the base's activation scale: d of the normalized row, f16-rounded (d(x w) / rms = d(x w / rms))
                  f"    %xn{tk}_{s} = scalar.mulf %xd{tk}_{s}, %iv{tk}_{s} : f32\n"
                  f"    %xnh{tk}_{s} = scalar.fptrunc %xn{tk}_{s} : f32 to f16\n"
                  f"    %xne{tk}_{s} = scalar.extf %xnh{tk}_{s} : f16 to f32\n"
                  f"    %wi{tk}_{s} = scalar.mulf %dsc{s}, %xne{tk}_{s} : f32\n"
                  f"    %dacc{tk}_{s} = scalar.fmaf %if{tk}_{s}, %wi{tk}_{s}, {acc} : f32\n")
            acc = f"%dacc{tk}_{s}"
        t += (f"    scf.yield {acc} : f32\n  }} else {{\n    scf.yield %zf : f32\n  }}\n"
              f"  %dr{tk} = kernel.subgroup.reduce<addf> %da{tk} : f32\n"
              f"  scf.if %wl0 {{\n"
              f"    %wv{tk} = index.assume %wave [range(%wave, 0, 7)] : index\n"
              f"    view.store %dr{tk}, %red_l[%wv{tk}, {tk}] : f32, view<8x4xf32>\n  }}\n")
    t += ("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
          "  %lo_q = index.div %lane, %c4 : index\n  %lo_t = index.rem %lane, %c4 : index\n"
          "  %lo_in = index.cmp ult, %lane, %c16 : index\n  %lo_tl = index.cmp ult, %lo_t, %tokens : index\n"
          "  %lo_ok = scalar.andi %lo_in, %lo_tl : i1\n"
          "  scf.if %lo_ok {\n"
          "    %lq = index.assume %lo_q [range(%lo_q, 0, 3)] : index\n"
          "    %lt = index.assume %lo_t [range(%lo_t, 0, 3)] : index\n"
          "    %lw0 = index.mul %lq, %c2 : index\n    %lw1 = index.add %lw0, %c1 : index\n"
          "    %lw0b = index.assume %lw0 [range(%lw0, 0, 6)] : index\n    %lw1b = index.assume %lw1 [range(%lw1, 1, 7)] : index\n"
          "    %lr0 = view.load %red_l[%lw0b, %lt] : view<8x4xf32> -> f32\n"
          "    %lr1 = view.load %red_l[%lw1b, %lt] : view<8x4xf32> -> f32\n"
          "    %lsum = scalar.addf %lr0, %lr1 : f32\n"
          "    %lg = scalar.mulf %lsum, %qf : f32\n    %lsg = scalar.logisticf<afn> %lg : f32\n"
          "    %lact = scalar.mulf %lg, %lsg : f32\n"
          "    %lrow0 = index.mul %wg, %c4 : index\n    %lrow_r = index.add %lrow0, %lq : index\n"
          f"    %lrow = index.assume %lrow_r [range(%lrow_r, 0, {R - 1})] : index\n"
          f"    view.store %lact, %lo_v[%lt, %lrow] : f32, view<{TMAX}x{R}xf32>\n"
          "  }\n")
    return t


def _up_mix_block(geo, xw_from_scratch=False):
    """lo -> LDS, the lane's up blocks against it, gate rows -> LDS, mixed h (f32 + int8 rows) of the 32 features."""
    H, HC, R, _ = _g(geo)
    W = HC * H
    KB = R // 32
    KBL = KB // 2
    KG = R // 32
    t = (f"  %lol_bytes = index.constant {TMAX * R + TMAX * KG * 4} : offset\n"
         "  %lol_buf = buffer.alloca<workgroup> align(16) %lol_bytes : buffer\n"
         f"  %lolc = buffer.view %lol_buf[%zero] : buffer -> view<{TMAX}x{R}xi8>\n"
         f"  %lolw = buffer.view %lol_buf[%zero] : buffer -> view<{TMAX}x{KG}x8xi32>\n"
         f"  %lold_o = index.constant {TMAX * R} : offset\n"
         f"  %lold = buffer.view %lol_buf[%lold_o] : buffer -> view<{TMAX}x{KG}xf32>\n"
         "  %wl_0 = index.cmp eq, %wl, %c0 : index\n  %d16 = scalar.constant 16 : i32\n")
    # int8 rows of lo (per 32-group = one wave's values), as the base's g_hc_act_q8 makes them (codes from the f32 d, f16-rounded d in the dot)
    for tk in range(TMAX):
        t += (f"  %ut{tk} = index.constant {tk} : index\n  %ul{tk} = index.cmp ult, %ut{tk}, %tokens : index\n"
              f"  scf.if %ul{tk} {{\n")
        for c in range((R + WG - 1) // WG):
            p = f"lq{tk}_{c}"
            body = (f"    %{p}_ir = index.add %lane, %c{c * WG}x : index\n"
                    f"    %{p}_i = index.assume %{p}_ir [range(%{p}_ir, 0, {R - 1})] : index\n"
                    f"    %{p}_v = view.load %lo_v[{tk}, %{p}_i] : view<{TMAX}x{R}xf32> -> f32\n"
                    f"    %{p}_a = scalar.absf %{p}_v : f32\n")
            sx, am = _xor_sum(f"%{p}_a", f"{p}m", (1, 2, 4, 8, 16), op="maxnumf")
            body += "".join("  " + ln + "\n" for ln in sx.splitlines())
            body += (f"    %{p}_d = scalar.divf {am}, %f127 : f32\n"
                     f"    %{p}_nz = scalar.cmpf one, {am}, %zf : f32\n"
                     f"    %{p}_sc = scalar.divf %{p}_v, %{p}_d : f32\n"
                     f"    %{p}_rd = scalar.roundf %{p}_sc : f32\n"
                     f"    %{p}_rs = scf.select %{p}_nz, %{p}_rd, %zf : f32\n"
                     f"    %{p}_q = scalar.fptosi %{p}_rs : f32 to i8\n"
                     f"    view.store %{p}_q, %lolc[{tk}, %{p}_i] : i8, view<{TMAX}x{R}xi8>\n"
                     f"    %{p}_dh = scalar.fptrunc %{p}_d : f32 to f16\n"
                     f"    %{p}_da = scalar.extf %{p}_dh : f16 to f32\n"
                     f"    scf.if %wl_0 {{\n"
                     f"      %{p}_g = index.div %{p}_i, %c32 : index\n"
                     f"      %{p}_gb = index.assume %{p}_g [range(%{p}_g, 0, {KG - 1})] : index\n"
                     f"      view.store %{p}_da, %lold[{tk}, %{p}_gb] : f32, view<{TMAX}x{KG}xf32>\n"
                     "    }\n")
            if (c + 1) * WG > R:   # partial pass: whole waves (R % 32 == 0) beyond R skip
                body = (f"    %{p}_lim = index.constant {R - c * WG} : index\n    %{p}_in = index.cmp ult, %lane, %{p}_lim : index\n"
                        f"    scf.if %{p}_in {{\n" + "".join("  " + ln + "\n" for ln in body.splitlines()) + "    }\n")
            t += body
        t += "  }\n"
    t += "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    for m in range(KBL):
        t += f"  %usc{m} = scalar.extf %up_sh{m} : f16 to f32\n"
        for k in range(8):
            t += f"  %uw{m}_{k} = vector.slice %up_q{m}[{4 * k}] : vector<32xi8> -> vector<4xi8>\n"
    t += (f"  %gate_bytes = index.constant {TMAX * 128 * 4} : offset\n  %gate_buf = buffer.alloca<workgroup> align(16) %gate_bytes : buffer\n"
          f"  %gate_l = buffer.view %gate_buf[%zero] : buffer -> view<{TMAX}x128xf32>\n"
          "  %up_h0 = index.cmp eq, %up_h, %c0 : index\n")
    for tk in range(TMAX):
        t += f"  %ug{tk} = scf.if %ul{tk} -> (f32) {{\n"
        acc = "%zf"
        for m in range(KBL):
            t += (f"    %ukb{tk}_{m} = index.assume %up_kb{m} [range(%up_kb{m}, 0, {KG - 1})] : index\n"
                  f"    %uxw{tk}_{m} = vector.load %lolw[{tk}, %ukb{tk}_{m}, 0] : view<{TMAX}x{KG}x8xi32> -> vector<8xi32>\n"
                  f"    %uxc{tk}_{m} = vector.bitcast %uxw{tk}_{m} : vector<8xi32> to vector<32xi8>\n"
                  f"    %uxd{tk}_{m} = view.load %lold[{tk}, %ukb{tk}_{m}] : view<{TMAX}x{KG}xf32> -> f32\n")
            a = "%z1i"
            for k in range(8):
                t += (f"    %uxk{tk}_{m}_{k} = vector.slice %uxc{tk}_{m}[{4 * k}] : vector<32xi8> -> vector<4xi8>\n"
                      f"    %uac{tk}_{m}_{k} = vector.dot4i<s8s8> %uw{m}_{k}, %uxk{tk}_{m}_{k}, {a} : vector<4xi8>, vector<4xi8>, vector<1xi32>\n")
                a = f"%uac{tk}_{m}_{k}"
            t += (f"    %uie{tk}_{m} = vector.extract {a}[0] : vector<1xi32> -> i32\n"
                  f"    %uif{tk}_{m} = scalar.sitofp %uie{tk}_{m} : i32 to f32\n"
                  f"    %uwd{tk}_{m} = scalar.mulf %usc{m}, %uxd{tk}_{m} : f32\n"
                  f"    %ua{tk}_{m} = scalar.fmaf %uif{tk}_{m}, %uwd{tk}_{m}, {acc} : f32\n")
            acc = f"%ua{tk}_{m}"
        t += (f"    scf.yield {acc} : f32\n  }} else {{\n    scf.yield %zf : f32\n  }}\n"
              f"  %ugs{tk}, %ugu{tk} = kernel.subgroup.shuffle<xor> %ug{tk}, %d1, %w32 : f32, i32, i32\n"
              f"  %ugt{tk} = scalar.addf %ug{tk}, %ugs{tk} : f32\n"
              f"  %ugp{tk} = scalar.andi %up_h0, %ul{tk} : i1\n"
              f"  scf.if %ugp{tk} {{\n"
              f"    %uq{tk} = index.assume %up_q [range(%up_q, 0, 127)] : index\n"
              f"    view.store %ugt{tk}, %gate_l[{tk}, %uq{tk}] : f32, view<{TMAX}x128xf32>\n  }}\n")
    t += ("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
          f"  %prod_bytes = index.constant {TMAX * 4 * 32 * 4} : offset\n  %prod_buf = buffer.alloca<workgroup> align(16) %prod_bytes : buffer\n"
          f"  %prod_l = buffer.view %prod_buf[%zero] : buffer -> view<{TMAX}x4x32xf32>\n"
          "  scf.if %p_live {\n"
          "    %mt = index.assume %p_tok [range(%p_tok, 0, 3)] : index\n"
          "    %ms = index.assume %p_s [range(%p_s, 0, 3)] : index\n"
          "    %mi = index.assume %p_i [range(%p_i, 0, 30), multiple_of(%p_i, 2)] : index\n"
          "    %mg0 = index.mul %ms, %c32 : index\n    %mg_r = index.add %mg0, %mi : index\n"
          "    %mg = index.assume %mg_r [range(%mg_r, 0, 126), multiple_of(%mg_r, 2)] : index\n"
          f"    %mgv = vector.load %gate_l[%mt, %mg] : view<{TMAX}x128xf32> -> vector<2xf32>\n"
          "    %msg = vector.logisticf<afn> %mgv : vector<2xf32>\n"
          "    %mc = index.mul %mt, %c4 : index\n    %mcs_r = index.add %mc, %ms : index\n"
          "    %mcs = index.assume %mcs_r [range(%mcs_r, 0, 15)] : index\n"
          "    %minv = view.load %inv_l[%mcs] : view<16xf32> -> f32\n"
          "    %minvv = vector.splat %minv : vector<2xf32>\n")
    if xw_from_scratch:
        t += (f"    %xwb_v = buffer.view %xwb[%zero] : buffer -> view<{TMAX}x{W}xf32>\n"
              f"    %pcx = index.assume %p_col [range(%p_col, 0, {W - 2}), multiple_of(%p_col, 2)] : index\n"
              f"    %xw = vector.load %xwb_v[%mt, %pcx] : view<{TMAX}x{W}xf32> -> vector<2xf32>\n")
    t += ("    %mhn = vector.mulf %xw, %minvv : vector<2xf32>\n"
          "    %mp = vector.mulf %msg, %mhn : vector<2xf32>\n"
          f"    vector.store %mp, %prod_l[%mt, %ms, %mi] : vector<2xf32>, view<{TMAX}x4x32xf32>\n"
          "  }\n"
          "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n")
    # output: wave 0, lane l: token l/8, features (l%8)*4 .. +4 (one int8 group of h per token)
    t += ("  %o_w0 = index.cmp eq, %wave, %c0 : index\n"
          "  scf.if %o_w0 {\n"
          "    %o_t = index.div %wl, %c8 : index\n    %o_j8 = index.rem %wl, %c8 : index\n"
          "    %o_j = index.mul %o_j8, %c4 : index\n"
          "    %o_live = index.cmp ult, %o_t, %tokens : index\n"
          "    %o_v = scf.if %o_live -> (vector<4xf32>) {\n"
          "      %ot = index.assume %o_t [range(%o_t, 0, 3)] : index\n"
          "      %oj = index.assume %o_j [range(%o_j, 0, 28), multiple_of(%o_j, 4)] : index\n")
    acc = "%z4"
    for s in range(4):
        t += (f"      %op{s} = vector.load %prod_l[%ot, {s}, %oj] : view<{TMAX}x4x32xf32> -> vector<4xf32>\n"
              f"      %oa{s} = vector.addf {acc}, %op{s} : vector<4xf32>\n")
        acc = f"%oa{s}"
    t += (f"      %osc = vector.splatf 0.25 : vector<4xf32>\n      %oo = vector.mulf {acc}, %osc : vector<4xf32>\n"
          "      scf.yield %oo : vector<4xf32>\n    } else {\n      scf.yield %z4 : vector<4xf32>\n    }\n")
    G = H // 32
    t += ("    %o_a = vector.absf %o_v : vector<4xf32>\n"
          "    %o_am = vector.reduce<maxnumf> %o_a, %zf : vector<4xf32>, f32\n")
    s, am = _xor_sum("%o_am", "oam", (1, 2, 4), op="maxnumf")
    t += "".join("  " + ln + "\n" for ln in s.splitlines())
    t += (f"    %o_d = scalar.divf {am}, %f127 : f32\n"
          f"    %o_nz = scalar.cmpf one, {am}, %zf : f32\n"
          "    %o_dv = vector.splat %o_d : vector<4xf32>\n"
          "    %o_sc = vector.divf %o_v, %o_dv : vector<4xf32>\n"
          "    %o_rd = vector.roundf %o_sc : vector<4xf32>\n"
          "    %o_nzv = vector.splat %o_nz : vector<4xi1>\n"
          "    %o_rs = vector.select %o_nzv, %o_rd, %z4 : vector<4xf32>\n"
          "    %o_q = vector.fptosi %o_rs : vector<4xf32> to vector<4xi8>\n"
          "    %o_qw = vector.bitcast %o_q : vector<4xi8> to vector<1xi32>\n"
          "    %o_qi = vector.fptosi %o_rs : vector<4xf32> to vector<4xi32>\n"
          "    %o_qs = vector.reduce<addi> %o_qi, %zi : vector<4xi32>, i32\n"
          "    %o_qsf = scalar.sitofp %o_qs : i32 to f32\n")
    s, qs = _xor_sum("%o_qsf", "oqs", (1, 2, 4))
    t += "".join("  " + ln + "\n" for ln in s.splitlines())
    t += ("    %o_dh = scalar.fptrunc %o_d : f32 to f16\n    %o_da = scalar.extf %o_dh : f16 to f32\n"
          "    scf.if %o_live {\n"
          "      %ot2 = index.assume %o_t [lt(%o_t, %tokens)] : index\n"
          "      %oj2 = index.assume %o_j [range(%o_j, 0, 28), multiple_of(%o_j, 4)] : index\n"
          "      %ohf_r = index.add %p_wf, %oj2 : index\n"
          f"      %ohf = index.assume %ohf_r [range(%ohf_r, 0, {H - 4}), multiple_of(%ohf_r, 4)] : index\n"
          f"      %h_v = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
          f"      vector.store %o_v, %h_v[%ot2, %ohf] : vector<4xf32>, view<[%tokens]x{H}xf32>\n"
          f"      %hqc_v = buffer.view %hq[%zero] : buffer -> view<[%tokens]x{G}x8xi32>\n"
          f"      %hqm_b = index.constant {H} : offset\n      %hqm_o = index.scale %tokens, %hqm_b : index, offset -> offset\n"
          f"      %hqm_v = buffer.view %hq[%hqm_o] : buffer -> view<[%tokens]x{G}x2xf32>\n"
          f"      %og = index.assume %wg [range(%wg, 0, {G - 1})] : index\n"
          "      %oj8 = index.assume %o_j8 [range(%o_j8, 0, 7)] : index\n"
          f"      vector.store %o_qw, %hqc_v[%ot2, %og, %oj8] : vector<1xi32>, view<[%tokens]x{G}x8xi32>\n"
          "      %o_f0 = index.cmp eq, %o_j8, %c0 : index\n"
          "      scf.if %o_f0 {\n"
          f"        %o_meta = vector.from_elements %o_da, {qs} : vector<2xf32>\n"
          f"        vector.store %o_meta, %hqm_v[%ot2, %og, %c0] : vector<2xf32>, view<[%tokens]x{G}x2xf32>\n"
          "      }\n    }\n  }\n")
    return t


def _grid_arrive(geo, k):
    """First half of a split grid barrier: release this workgroup's writes and add 1 to the counter (lane 0 keeps the target).
    Loads issued between _grid_arrive and _grid_wait (the next phase's weights) overlap the wait for the other workgroups."""
    nwg = _g(geo)[2] // 4
    return ("  buffer.fence scope(device) ordering(release)\n"
            "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
            f"  %gb{k}_l0 = index.cmp eq, %lane, %c0 : index\n"
            f"  %gtgt{k} = scf.if %gb{k}_l0 -> (i32) {{\n"
            f"    %sync_v{k} = buffer.view %sync[%zero] : buffer -> view<64xi32>\n"
            "    %gone{k} = scalar.constant 1 : i32\n".replace("{k}", str(k)) +
            f"    %gold{k} = view.atomic.rmw<addi> %gone{k}, %sync_v{k}[0] {{ordering = acq_rel, scope = device}} : i32, view<64xi32> -> i32\n"
            f"    %gnwg{k} = scalar.constant {nwg} : i32\n"
            f"    %gq{k} = scalar.divsi %gold{k}, %gnwg{k} : i32\n"
            f"    %gq1{k} = scalar.addi %gq{k}, %gone{k} : i32\n"
            f"    %gt{k} = scalar.muli %gq1{k}, %gnwg{k} : i32\n"
            f"    scf.yield %gt{k} : i32\n  }} else {{\n    scf.yield %zi : i32\n  }}\n")


def _grid_wait(geo, k):
    """Second half: lane 0 spins until the counter reaches the target, then the workgroup acquires the others' writes."""
    return (f"  scf.if %gb{k}_l0 {{\n"
            f"    %sync_w{k} = buffer.view %sync[%zero] : buffer -> view<64xi32>\n"
            f"    %gfin{k} = scf.while(%gcur{k} = %zi : i32) -> (i32) {{\n"
            f"      %gv{k} = view.atomic.load %sync_w{k}[0] {{ordering = acquire, scope = device}} : view<64xi32> -> i32\n"
            f"      %gdf{k} = scalar.subi %gv{k}, %gtgt{k} : i32\n"
            f"      %gwait{k} = scalar.cmpi slt, %gdf{k}, %zi : i32\n"
            f"      scf.condition %gwait{k}, %gv{k} : i1, i32\n"
            f"    }} do(%gb{k}: i32) {{\n      scf.yield %gb{k} : i32\n    }}\n"
            "  }\n"
            "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
            "  buffer.fence scope(device) ordering(acquire)\n")


def _head(name, params, nwg):
    return (f'kernel.def export("{name}") @{name}(%tokens: index) {{\n'
            "  %k1 = index.constant 1 : index\n"
            f"  %kn = index.constant {nwg} : index\n  %kw = index.constant {WG} : index\n"
            "  kernel.launch.config workgroups(%kn, %k1, %k1) workgroup_size(%kw, %k1, %k1) : index\n"
            f"}} launch(%tokens_arg: index, {params}) {{\n"
            f"  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {TMAX})] : index\n")


def _fix(t, geo):
    """`%cNx` placeholders -> constants defined once."""
    import re
    need = sorted(set(re.findall(r"%c(\d+)x\b", t)), key=int)
    defs = "".join(f"  %c{n}x = index.constant {n} : index\n" for n in need)
    i = t.index("  %zero = index.constant 0 : offset\n")
    t = t[:i] + defs + t[i:]
    H, HC, _, _ = _g(geo)
    pad = int(geo.get("x16_pad", 0))   # prefill.hc.rebuild: the f16 residual's rows are HC * H + pad values apart
    if pad:
        W = HC * H
        t = t.replace(f"view<[%tokens]x{W}xf16>", f"view<[%tokens]x{W + pad}xf16>")
    return t


def emit(name, geo):
    H, HC, R, _ = _g(geo)
    W = HC * H
    nwg = R // 4
    if name == "g_hc_fd_zero":
        return (f'kernel.def export("{name}") @{name}(%tokens: index) {{\n  %k1 = index.constant 1 : index\n  %k64 = index.constant 64 : index\n'
                "  kernel.launch.config workgroups(%k1, %k1, %k1) workgroup_size(%k64, %k1, %k1) : index\n"
                "} launch(%tokens_arg: index, %sync: buffer) {\n  %zero = index.constant 0 : offset\n  %l_id = kernel.workitem.id<x> : index\n"
                "  %l = index.assume %l_id [range(%l_id, 0, 63)] : index\n  %z = scalar.constant 0 : i32\n"
                "  %v = buffer.view %sync[%zero] : buffer -> view<64xi32>\n"
                "  view.store %z, %v[%l] : i32, view<64xi32>\n  kernel.return\n}\n")
    post = "_post" in name
    if name in ("g_hc_fd_q8_post_x16", "g_hc_fd_q8_pp_x16"):
        params = (("%y: buffer, %pin: buffer, " if post else "") + "%x: buffer, %w: buffer, %iw: buffer, %wd: buffer, %wu: buffer, "
                  "%h: buffer, %hq: buffer, %pout: buffer, %xq: buffer, %part: buffer, %lo: buffer, %sync: buffer")
        # split grid barriers: each phase's weight loads go between the barrier's arrive (release + counter add) and its wait,
        # so they stream while the other workgroups arrive. Issuing them at kernel start instead (before phase 1, or both phases'
        # loads at barrier 1) measured 1-15 % slower per mixer on gfx1151 (more live registers; the release fence drains them)
        t = (_head(name, params, nwg) + _consts(geo) + _views(geo) + _phase1_load(geo, post) + _phase1_compute(geo, post)
             + _grid_arrive(geo, 1) + _down_prefetch(geo) + _grid_wait(geo, 1) + _inv_block(geo, True) + _down_block(geo)
             + _grid_arrive(geo, 2) + _up_prefetch(geo) + _grid_wait(geo, 2) + _up_mix_block(geo))
        return _fix(t + "  kernel.return\n}\n", geo)
    if name in ("g_hc_fd1_q8_post_x16", "g_hc_fd1_q8_pp_x16"):
        params = (("%y: buffer, %pin: buffer, " if post else "") + "%x: buffer, %w: buffer, %iw: buffer, %xq: buffer, %part: buffer, %xwb: buffer")
        t = _head(name, params, nwg) + _consts(geo) + _views(geo, lo=False) + _phase1_load(geo, post) + _phase1_compute(geo, post, keep_xw_store=True)
        return _fix(t + "  kernel.return\n}\n", geo)
    if name == "g_hc_fd2_q8":
        params = "%wd: buffer, %pout: buffer, %xq: buffer, %part: buffer, %lo: buffer"
        t = _head(name, params, nwg) + _consts(geo) + _views(geo) + _down_prefetch(geo) + _inv_block(geo, True) + _down_block(geo)
        return _fix(t + "  kernel.return\n}\n", geo)
    if name == "g_hc_fd3_q8":
        params = "%wu: buffer, %h: buffer, %hq: buffer, %xq: buffer, %part: buffer, %lo: buffer, %xwb: buffer"
        t = (_head(name, params, nwg) + _consts(geo) + _views(geo) + _up_prefetch(geo) + _inv_block(geo, False)
             + _up_mix_block(geo, xw_from_scratch=True))
        return _fix(t + "  kernel.return\n}\n", geo)
    raise KeyError(name)


# ------------------------------------------------------------------------------------------------------------ reference
def ref(x16, w, iw, wd, wu, geo, y=None, pin=None):
    """f64 reference of the mixer (the math, not the base kernels' rounding): returns dict x (f16, post only), h [T, H] f32,
    pout [T, HC, HC] f32. wd [R, W], wu [W, R]: dequantized f32 matrices."""
    H, HC, R, _ = _g(geo)
    eps = float(geo["eps"])
    x = x16.astype(np.float64)
    out = {}
    if y is not None:
        z = pin.astype(np.float64).sum(1) * 0.25
        g = 2.0 / (1.0 + np.exp(-z))
        x = (x.reshape(-1, HC, H) + y.astype(np.float64)[:, None, :] * g[:, :, None]).reshape(-1, HC * H)
        out["x"] = x.astype(f16)
    xs = x.reshape(-1, HC, H)
    inv = 1.0 / np.sqrt((xs * xs).mean(-1) + eps)
    hn = (xs * inv[..., None]).reshape(-1, HC * H) * w.astype(np.float64)
    out["pout"] = np.einsum("tsc,jsc->tsj", hn.reshape(-1, HC, H), iw.astype(np.float64).reshape(HC, HC, H)).astype(f32)
    lo = hn @ wd.astype(np.float64).T * 0.25
    a = lo / (1.0 + np.exp(-lo))
    gate = a @ wu.astype(np.float64).T
    sg = 1.0 / (1.0 + np.exp(-gate))
    out["h"] = ((sg * hn).reshape(-1, HC, H).sum(1) * 0.25).astype(f32)
    return out
