"""Kernel unit test cases for e2b_opt and gen_assist fused head kernels (100% ktest coverage); fix_cases resizes the gd512
partial buffers of the generic attention cases to the program's split stride (GD512_SMAX)."""
import os
import re
import numpy as np


def cases(llm_text, cfg, save, rng, KS, cover_sources, q8_ref):
    if not llm_text:
        return []
    out = []
    H = cfg["hidden"]
    L = cfg["layers"]
    PLE = cfg.get("ple")
    eps = float(cfg.get("post_norm_eps", cfg.get("rms_eps", 1e-6)))

    # 1. g_post_add and g_post_add_lv
    if 'export("g_post_add")' in llm_text:
        y = rng.standard_normal((3, H)).astype(np.float32)
        x = rng.standard_normal((3, H)).astype(np.float32)
        wp = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
        rms = np.sqrt(np.mean(y.astype(np.float64) ** 2, axis=1, keepdims=True) + eps)
        xe = (x.astype(np.float64) + (y.astype(np.float64) / rms) * wp.astype(np.float64)).astype(np.float32)
        save("e2b_pa_y", y); save("e2b_pa_x", x); save("e2b_pa_wp", wp); save("e2b_pa_xe", xe)
        out.append(f"""check.case public @e2b_post_add {{
  %t = check.literal value(3) : index
  %y = check.file.read.npy path("e2b_pa_y{KS}.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("e2b_pa_x{KS}.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("e2b_pa_wp{KS}.npy") : tensor<{H}xf32>
  %ex = check.file.read.npy path("e2b_pa_xe{KS}.npy") : tensor<3x{H}xf32>
  kernel.launch @g_post_add[%t](%t, %y, %wp, %x) : [index](index, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H}xf32>
  check.return
}}
""")
    if 'export("g_post_add_lv")' in llm_text:
        info = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [0, 2, 1, 0]], dtype=np.int32)
        xe_lv = xe.copy(); xe_lv[1] = x[1]
        save("e2b_pa_info", info); save("e2b_pa_xe_lv", xe_lv)
        out.append(f"""check.case public @e2b_post_add_lv {{
  %t = check.literal value(3) : index
  %y = check.file.read.npy path("e2b_pa_y{KS}.npy") : tensor<3x{H}xf32>
  %x = check.file.read.npy path("e2b_pa_x{KS}.npy") : tensor<3x{H}xf32>
  %wp = check.file.read.npy path("e2b_pa_wp{KS}.npy") : tensor<{H}xf32>
  %info = check.file.read.npy path("e2b_pa_info{KS}.npy") : tensor<3x4xi32>
  %ex = check.file.read.npy path("e2b_pa_xe_lv{KS}.npy") : tensor<3x{H}xf32>
  kernel.launch @g_post_add_lv[%t](%t, %y, %wp, %x, %info) : [index](index, tensor<3x{H}xf32>, tensor<{H}xf32>, tensor<3x{H}xf32>, tensor<3x4xi32>)
  check.expect.close actual(%x) expected(%ex) atol(1.0e-3) rtol(1.0e-3) nan(different) : tensor<3x{H}xf32>
  check.return
}}
""")

    # 2. g_shared_gather and g_shared_scatter
    if 'export("g_shared_gather")' in llm_text and PLE:
        P = PLE["dim"]
        PW = L * P
        T_tok, TS = 8, 3
        meta = np.zeros(4 + TS * 9, dtype=np.int32)
        meta[0] = 2  # 2 active spans, 3rd inactive
        # span 0: cursor=0, len=5 -> last=4; span 1: cursor=5, len=3 -> last=7
        meta[4 + 0 * 9 + 0] = 5; meta[4 + 0 * 9 + 4] = 0
        meta[4 + 1 * 9 + 0] = 3; meta[4 + 1 * 9 + 4] = 5
        info = np.arange(T_tok * 4, dtype=np.int32).reshape(T_tok, 4) + 1
        x = rng.standard_normal((T_tok, H)).astype(np.float32)
        h = rng.standard_normal((T_tok, H)).astype(np.float32)
        ple = rng.standard_normal((T_tok, PW)).astype(np.float32)
        e_info = np.zeros((TS, 4), dtype=np.int32); e_info[0] = info[4]; e_info[1] = info[7]
        e_x = np.zeros((TS, H), dtype=np.float32); e_x[0] = x[4]; e_x[1] = x[7]
        e_h = np.zeros((TS, H), dtype=np.float32); e_h[0] = h[4]; e_h[1] = h[7]
        e_ple = np.zeros((TS, PW), dtype=np.float32); e_ple[0] = ple[4]; e_ple[1] = ple[7]
        hs_in = rng.standard_normal((TS, H)).astype(np.float32)
        e_h_sc = h.copy(); e_h_sc[4] = hs_in[0]; e_h_sc[7] = hs_in[1]
        for nm, arr in [
            ("e2b_sg_meta", meta), ("e2b_sg_info", info), ("e2b_sg_x", x), ("e2b_sg_h", h), ("e2b_sg_ple", ple),
            ("e2b_sg_einfo", e_info), ("e2b_sg_ex", e_x), ("e2b_sg_eh", e_h), ("e2b_sg_eple", e_ple),
            ("e2b_sg_hsin", hs_in), ("e2b_sg_ehsc", e_h_sc),
        ]:
            save(nm, arr)
        out.append(f"""check.case public @e2b_shared_gather_scatter {{
  %ts = check.literal value({TS}) : index
  %tok = check.literal value({T_tok}) : index
  %meta = check.file.read.npy path("e2b_sg_meta{KS}.npy") : tensor<{len(meta)}xi32>
  %info = check.file.read.npy path("e2b_sg_info{KS}.npy") : tensor<{T_tok}x4xi32>
  %x = check.file.read.npy path("e2b_sg_x{KS}.npy") : tensor<{T_tok}x{H}xf32>
  %h = check.file.read.npy path("e2b_sg_h{KS}.npy") : tensor<{T_tok}x{H}xf32>
  %ple = check.file.read.npy path("e2b_sg_ple{KS}.npy") : tensor<{T_tok}x{PW}xf32>
  %is = check.generate.fill value(99) : tensor<{TS}x4xi32>
  %xs = check.generate.fill value(99.0) : tensor<{TS}x{H}xf32>
  %hs = check.generate.fill value(99.0) : tensor<{TS}x{H}xf32>
  %ps = check.generate.fill value(99.0) : tensor<{TS}x{PW}xf32>
  %eis = check.file.read.npy path("e2b_sg_einfo{KS}.npy") : tensor<{TS}x4xi32>
  %exs = check.file.read.npy path("e2b_sg_ex{KS}.npy") : tensor<{TS}x{H}xf32>
  %ehs = check.file.read.npy path("e2b_sg_eh{KS}.npy") : tensor<{TS}x{H}xf32>
  %eps = check.file.read.npy path("e2b_sg_eple{KS}.npy") : tensor<{TS}x{PW}xf32>
  kernel.launch @g_shared_gather[%ts](%ts, %tok, %meta, %info, %x, %h, %ple, %is, %xs, %hs, %ps) : [index](index, index, tensor<{len(meta)}xi32>, tensor<{T_tok}x4xi32>, tensor<{T_tok}x{H}xf32>, tensor<{T_tok}x{H}xf32>, tensor<{T_tok}x{PW}xf32>, tensor<{TS}x4xi32>, tensor<{TS}x{H}xf32>, tensor<{TS}x{H}xf32>, tensor<{TS}x{PW}xf32>)
  check.expect.equal actual(%is) expected(%eis) : tensor<{TS}x4xi32>
  check.expect.close actual(%xs) expected(%exs) atol(0.0) rtol(0.0) nan(different) : tensor<{TS}x{H}xf32>
  check.expect.close actual(%hs) expected(%ehs) atol(0.0) rtol(0.0) nan(different) : tensor<{TS}x{H}xf32>
  check.expect.close actual(%ps) expected(%eps) atol(0.0) rtol(0.0) nan(different) : tensor<{TS}x{PW}xf32>
  %hsin = check.file.read.npy path("e2b_sg_hsin{KS}.npy") : tensor<{TS}x{H}xf32>
  %ehsc = check.file.read.npy path("e2b_sg_ehsc{KS}.npy") : tensor<{T_tok}x{H}xf32>
  kernel.launch @g_shared_scatter[%ts](%ts, %tok, %meta, %hsin, %h) : [index](index, index, tensor<{len(meta)}xi32>, tensor<{TS}x{H}xf32>, tensor<{T_tok}x{H}xf32>)
  check.expect.close actual(%h) expected(%ehsc) atol(0.0) rtol(0.0) nan(different) : tensor<{T_tok}x{H}xf32>
  check.return
}}
""")

    # 3. g_as_head_mv_q8 + g_as_head_select
    if 'export("g_as_head_mv_q8")' in llm_text and 'export("g_as_head_select")' in llm_text:
        m_ch = re.search(r'export\("g_as_head_mv_q8"\)[\s\S]*?%chunks = index\.constant (\d+) : index', llm_text)
        CH = int(m_ch.group(1))
        V = CH * 128
        # Find assistant token_embd.weight in cover_sources()
        srcs = cover_sources()
        as_src = next((s for s, _ in srcs[1:] if "token_embd.weight" in s["T"]), None)
        if as_src is not None:
            w_raw = as_src["raw"]("token_embd.weight")
            w_deq = as_src["deq"]("token_embd.weight")  # [V, 256]
            E = w_deq.shape[1]
            T_tok = 2
            x = rng.standard_normal((T_tok, E)).astype(np.float32)
            xa = q8_ref(x).astype(np.float64)
            logits = xa @ w_deq.astype(np.float64).T
            exp_ids = np.argmax(logits, axis=1).astype(np.int32)
            save("e2b_ash_x", x); save("e2b_ash_w", w_raw); save("e2b_ash_e", exp_ids)
            out.append(f"""check.case public @e2b_as_head_argmax {{
  %t = check.literal value({T_tok}) : index
  %k = check.literal value({E}) : index
  %x = check.file.read.npy path("e2b_ash_x{KS}.npy") : tensor<{T_tok}x{E}xf32>
  %w = check.file.read.npy path("e2b_ash_w{KS}.npy") : tensor<{len(w_raw)}xi8>
  %xq = check.generate.fill value(0) : tensor<{T_tok}x{2 * E}xi8>
  %partials = check.generate.fill value(0.0) : tensor<{T_tok}x{CH}x2xf32>
  %out = check.generate.fill value(-1) : tensor<{T_tok}xi32>
  %exp = check.file.read.npy path("e2b_ash_e{KS}.npy") : tensor<{T_tok}xi32>
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{T_tok}x{E}xf32>, tensor<{T_tok}x{2 * E}xi8>)
  kernel.launch @g_as_head_mv_q8[%t](%t, %xq, %w, %partials) : [index](index, tensor<{T_tok}x{2 * E}xi8>, tensor<{len(w_raw)}xi8>, tensor<{T_tok}x{CH}x2xf32>)
  kernel.launch @g_as_head_select[%t](%t, %partials, %out) : [index](index, tensor<{T_tok}x{CH}x2xf32>, tensor<{T_tok}xi32>)
  check.expect.equal actual(%out) expected(%exp) : tensor<{T_tok}xi32>
  check.return
}}
""")

    # 4. PLE f32 matvecs (g_mv_f32_k256 / k1536, r1 and t4): token counts 1..5 (partial / multiple token groups),
    # accumulate on/off, vs NumPy float64 (tolerance of the generic f32 matvec cases: atol 2e-3, rtol 2e-3).
    # E2B_KTEST_NEG=1 adds a negative control per kernel whose expected output is perturbed (must FAIL).
    import os
    for K, n, kb in ((256, H, "k256"), (1536, PLE["dim"] if PLE else 0, "k1536")):
        if not n:
            continue
        w = (rng.standard_normal((n, K)) / np.sqrt(K)).astype(np.float32)
        save(f"e2b_mvf32_{kb}_w", w)
        for tg, kern in ((1, f"g_mv_f32_{kb}_r1"), (2, f"g_mv_f32_{kb}_t4_r1"), (3, f"g_mv_f32_{kb}_t4_r1"),
                         (4, f"g_mv_f32_{kb}_t4_r1"), (5, f"g_mv_f32_{kb}_t4_r1")):
            if f'export("{kern}")' not in llm_text:
                continue
            for acc in (0, 1):
                xs = rng.standard_normal((tg, K)).astype(np.float32)
                y0 = rng.standard_normal((tg, n)).astype(np.float32) if acc else np.zeros((tg, n), np.float32)
                ye = (xs.astype(np.float64) @ w.T.astype(np.float64) + y0).astype(np.float32)
                tag = f"e2b_mvf32_{kb}_t{tg}_a{acc}"
                save(f"{tag}_x", xs); save(f"{tag}_y0", y0); save(f"{tag}_e", ye)
                negs = [("", ye, False)]
                if os.environ.get("E2B_KTEST_NEG") == "1" and acc == 0:
                    bad = ye.copy(); bad[-1, -1] += 0.5
                    save(f"{tag}_bad", bad); negs.append(("_negctl", bad, True))
                for suffix, _, neg in negs:
                    efile = f"{tag}_bad" if neg else f"{tag}_e"
                    out.append(f"""check.case public @{tag}{suffix} {{
  %n = check.literal value({n}) : index
  %t = check.literal value({tg}) : index
  %acc = check.literal value({acc}) : i32
  %w = check.file.read.npy path("e2b_mvf32_{kb}_w{KS}.npy") : tensor<{n}x{K}xf32>
  %x = check.file.read.npy path("{tag}_x{KS}.npy") : tensor<{tg}x{K}xf32>
  %y = check.file.read.npy path("{tag}_y0{KS}.npy") : tensor<{tg}x{n}xf32>
  %e = check.file.read.npy path("{efile}{KS}.npy") : tensor<{tg}x{n}xf32>
  kernel.launch @{kern}[%n, %t](%n, %t, %acc, %x, %w, %y) : [index, index](index, index, i32, tensor<{tg}x{K}xf32>, tensor<{n}x{K}xf32>, tensor<{tg}x{n}xf32>)
  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : tensor<{tg}x{n}xf32>
  check.return
}}
""")

    # 5. ASSIST_HEAD_Q4=1 / ASSIST_HEAD_Q5=1: g_prep_q8_0_q<n>_0 converts the assistant's Q8_0 head at load, g_as_head_mv_q<n> + g_as_head_select
    # read the copy. x is a scaled large-norm row of the head itself, so the argmax is that row with a margin (a code at a rounding boundary
    # moves a logit by ~d x |x|, never the winner); the generator checks the case separates a nibble-order error (negative control) and,
    # for Q5_0, a lost high bit (the qh word).
    for qn, qmax, half, qbytes in (("q4", 15, 8, 18), ("q5", 31, 16, 22)):
        if not ('export("g_as_head_mv_%s")' % qn in llm_text and 'export("g_prep_q8_0_%s_0")' % qn in llm_text):
            continue
        m_ch = re.search(r'export\("g_as_head_mv_%s"\)[\s\S]*?%%chunks = index\.constant (\d+) : index' % qn, llm_text)
        CH = int(m_ch.group(1))
        srcs = cover_sources()
        as_src = next((s for s, _ in srcs[1:] if "token_embd.weight" in s["T"]), None)
        if as_src is not None:
            w_raw = as_src["raw"]("token_embd.weight")
            w_deq = as_src["deq"]("token_embd.weight").astype(np.float32)  # [V, 256]
            V, E = w_deq.shape
            nb = V * E // 32
            T_tok = 2
            blk = w_deq.reshape(-1, 32)
            m = blk[np.arange(nb), np.abs(blk).argmax(1)]
            d4 = m / np.float32(-half)
            id4 = np.divide(np.float32(1), d4, out=np.zeros_like(d4), where=d4 != 0)
            c4 = np.minimum(np.float32(qmax), np.floor(blk * id4[:, None] + np.float32(half + 0.5)))
            d16 = d4.astype(np.float16).astype(np.float32)[:, None]
            W4 = ((c4 - half) * d16).reshape(V, E)
            controls = [(((np.roll(c4.reshape(-1, 2, 16), 1, axis=1).reshape(-1, 32)) - half) * d16).reshape(V, E)]   # low/high nibbles swapped
            if qn == "q5":
                controls.append((((c4 % 16) - half) * d16).reshape(V, E))   # the high bit (qh) dropped
            norms = np.linalg.norm(w_deq, axis=1)
            top = np.sort(norms)[::-1][:T_tok + 1]
            if not (top[0] > 0 and np.all(np.diff(top) < 0)):   # stub weights (fleet build's GGUF stubs): no row separates; the case needs a real head
                print(f"e2b_ktest: e2b_as_head_argmax_{qn} skipped: the assistant head's largest-norm rows tie (stub or degenerate weights)")
                continue
            rows = np.argsort(-norms)[:T_tok].astype(np.int32)   # the largest-norm rows: no other row's logit beats x . x
            x = (2.0 * w_deq[rows]).astype(np.float32)
            xa = q8_ref(x).astype(np.float64)
            ids = np.argmax(xa @ W4.astype(np.float64).T, axis=1).astype(np.int32)
            assert (ids == rows).all(), (ids, rows)
            for Wbad in controls:
                bad = np.argmax(xa @ Wbad.astype(np.float64).T, axis=1).astype(np.int32)
                assert not (bad == rows).any(), (qn, bad, rows)
            save(f"e2b_ash{qn}_x", x); save(f"e2b_ash{qn}_w", w_raw); save(f"e2b_ash{qn}_e", ids)
            out.append(f"""check.case public @e2b_as_head_argmax_{qn} {{
  %t = check.literal value({T_tok}) : index
  %k = check.literal value({E}) : index
  %b = check.literal value({nb}) : index
  %o = check.literal value(0) : i64
  %x = check.file.read.npy path("e2b_ash{qn}_x{KS}.npy") : tensor<{T_tok}x{E}xf32>
  %w = check.file.read.npy path("e2b_ash{qn}_w{KS}.npy") : tensor<{len(w_raw)}xi8>
  %w4 = check.generate.fill value(0) : tensor<{nb * qbytes}xi8>
  %xq = check.generate.fill value(0) : tensor<{T_tok}x{2 * E}xi8>
  %partials = check.generate.fill value(0.0) : tensor<{T_tok}x{CH}x2xf32>
  %out = check.generate.fill value(-1) : tensor<{T_tok}xi32>
  %exp = check.file.read.npy path("e2b_ash{qn}_e{KS}.npy") : tensor<{T_tok}xi32>
  kernel.launch @g_prep_q8_0_{qn}_0[%b](%b, %o, %w4, %w) : [index](index, i64, tensor<{nb * qbytes}xi8>, tensor<{len(w_raw)}xi8>)
  kernel.launch @g_quant_q8[%t, %k](%t, %k, %x, %xq) : [index, index](index, index, tensor<{T_tok}x{E}xf32>, tensor<{T_tok}x{2 * E}xi8>)
  kernel.launch @g_as_head_mv_{qn}[%t](%t, %xq, %w4, %partials) : [index](index, tensor<{T_tok}x{2 * E}xi8>, tensor<{nb * qbytes}xi8>, tensor<{T_tok}x{CH}x2xf32>)
  kernel.launch @g_as_head_select[%t](%t, %partials, %out) : [index](index, tensor<{T_tok}x{CH}x2xf32>, tensor<{T_tok}xi32>)
  check.expect.equal actual(%out) expected(%exp) : tensor<{T_tok}xi32>
  check.return
}}
""")
    # 6. Lane L5 decode fusions (QKV_FUSE, NORM_Q8_FUSE, AS_NORM_FUSE, PLE_GATE_FUSE): each case runs the unfused launches and the fused
    # kernel on copies of the same inputs and requires identical outputs (atol 0 / equal), with serving shapes (several tokens, partial
    # token groups). E2B_KTEST_NEG=1 adds one negative control per fused kernel: the unfused reference run on a perturbed input (must FAIL).
    out += _l5_cases(llm_text, cfg, save, rng, KS, cover_sources)
    out = fix_cases(out, llm_text) + gd512_cases(llm_text, save, KS) + gd512_pcomb_cases(llm_text, save, KS)
    return out


def _exact(a, ref, ty):
    """f32 tensors: bit-for-bit (atol 0, rtol 0); int tensors: equal."""
    if "xf32>" in ty:
        return f"  check.expect.close actual({a}) expected({ref}) atol(0.0) rtol(0.0) nan(different) : {ty}\n"
    return f"  check.expect.equal actual({a}) expected({ref}) : {ty}\n"


def _l5_cases(llm_text, cfg, save, rng, KS, cover_sources):
    import os
    out = []
    H = cfg["hidden"]
    neg = os.environ.get("E2B_KTEST_NEG") == "1"
    G = H // 32
    QB = H + G * 8   # planar q8 row: H codes, then (d, sum) f32 pairs per group; the buffers hold H * 2 bytes per row
    exports = set(re.findall(r'kernel\.def export\("(\w+)"\)', llm_text))

    def rd(name, arr, var):
        save(name, arr)
        dt = {np.float32: "f32", np.int8: "i8", np.int32: "i32"}[arr.dtype.type]
        return f'  {var} = check.file.read.npy path("{name}{KS}.npy") : tensor<{"x".join(map(str, arr.shape))}x{dt}>\n'

    # 6a. QKV_FUSE: g_mv3_<fq>_<fk>_<fv>_<rest> vs g_mv_<fq>_<rest>, g_mv_<fk>_<rest>, g_mv_<fv>_<rest> (the model's own q/k/v rows)
    srcs = cover_sources()
    TT, raw = srcs[0][0]["T"], srcs[0][0]["raw"]
    for kn in sorted(e for e in exports if e.startswith("g_mv3_")):
        m = re.match(r"g_mv3_(q\d_k|q\d_0|q8_0)_(q\d_k|q\d_0|q8_0)_(q\d_k|q\d_0|q8_0)_(k(\d+)_\w+)$", kn)
        if not m:
            continue
        fq, fk, fv, rest, K = m.group(1), m.group(2), m.group(3), m.group(4), int(m.group(5))
        tg = int((re.search(r"_t(\d+)", rest) or [None, 1])[1])
        layer = next((li for li in range(cfg["layers"]) if all(
            f"blk.{li}.attn_{p}.weight" in TT and TT[f"blk.{li}.attn_{p}.weight"].tensor_type.name.lower() == f
            for p, f in (("q", fq), ("k", fk), ("v", fv)))), None)
        if layer is None:
            continue
        W = {p: raw(f"blk.{layer}.attn_{p}.weight") for p in "qkv"}
        N = {p: int(TT[f"blk.{layer}.attn_{p}.weight"].shape[1]) for p in "qkv"}
        for t in sorted({1, 3, 5} if tg == 1 else {tg - 1, tg + 1} if tg > 4 else {3, 5}):
            tag = f"e2b_qkv_{fq}{fk}{fv}_{rest}_t{t}"
            xs = rng.standard_normal((t, K)).astype(np.float32)
            body = f"  %t = check.literal value({t}) : index\n  %k = check.literal value({K}) : index\n  %acc = check.literal value(0) : i32\n"
            body += "".join(f"  %n{p} = check.literal value({N[p]}) : index\n" for p in "qkv")
            body += rd(f"{tag}_x", xs, "%xf")
            if neg:
                bad = xs.copy(); bad[-1, 7] += 1.0
                body += rd(f"{tag}_xbad", bad, "%xbad")
            body += "".join(rd(f"e2b_qkv_L{layer}_{p}", W[p], f"%w{p}") for p in "qkv")
            XQ = f"tensor<{t}x{2 * K}xi8>"
            body += f"  %xq = check.generate.fill value(0) : {XQ}\n"
            body += f"  kernel.launch @g_quant_q8[%t, %k](%t, %k, %xf, %xq) : [index, index](index, index, tensor<{t}x{K}xf32>, {XQ})\n"
            if neg:
                body += f"  %xqb = check.generate.fill value(0) : {XQ}\n"
                body += f"  kernel.launch @g_quant_q8[%t, %k](%t, %k, %xbad, %xqb) : [index, index](index, index, tensor<{t}x{K}xf32>, {XQ})\n"
            for p in "qkv":
                for v in ("r", "f") + (("b",) if neg else ()):
                    body += f"  %{v}{p} = check.generate.fill value(7.0) : tensor<{t}x{N[p]}xf32>\n"
            WT = {p: f"tensor<{len(W[p])}xi8>" for p in "qkv"}
            for p, f in (("q", fq), ("k", fk), ("v", fv)):
                body += (f"  kernel.launch @g_mv_{f}_{rest}[%n{p}, %t](%n{p}, %t, %acc, %xq, %w{p}, %r{p}) : [index, index](index, index, i32, {XQ}, {WT[p]}, "
                         f"tensor<{t}x{N[p]}xf32>)\n")
                if neg:
                    body += (f"  kernel.launch @g_mv_{f}_{rest}[%n{p}, %t](%n{p}, %t, %acc, %xqb, %w{p}, %b{p}) : [index, index](index, index, i32, {XQ}, "
                             f"{WT[p]}, tensor<{t}x{N[p]}xf32>)\n")
            body += (f"  kernel.launch @{kn}[%nq, %nk, %nv, %t](%nq, %nk, %nv, %t, %acc, %xq, %wq, %wk, %wv, %fq, %fk, %fv) : "
                     f"[index, index, index, index](index, index, index, index, i32, {XQ}, {WT['q']}, {WT['k']}, {WT['v']}, "
                     + ", ".join(f"tensor<{t}x{N[p]}xf32>" for p in "qkv") + ")\n")
            cmp = "".join(_exact(f"%f{p}", f"%r{p}", f"tensor<{t}x{N[p]}xf32>") for p in "qkv")
            out.append(f"check.case public @{tag} {{\n{body}{cmp}  check.return\n}}\n")
            if neg:   # the fused q/k/v must differ from a reference computed on a perturbed activation (last token)
                out.append(f"check.case public @{tag}_negctl {{\n{body}" + _exact("%fv", "%bv", f"tensor<{t}x{N['v']}xf32>") + "  check.return\n}\n")

    # 6b. NORM_Q8_FUSE: g_post_add_norm[_s]_q8 vs g_post_add_norm[_s] + g_quant_q8 (row 1 all zero: the amax = 0 branch)
    for kn in ("g_post_add_norm_q8", "g_post_add_norm_s_q8"):
        if kn not in exports:
            continue
        base = kn[:-3]
        scaled = base.endswith("_s")
        for t in (1, 4):
            tag = f"e2b_nq8_{base}_t{t}"
            y = rng.standard_normal((t, H)).astype(np.float32) * 3
            x = rng.standard_normal((t, H)).astype(np.float32)
            if t > 1:
                y[1] = 0; x[1] = 0
            wp = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
            wn = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
            F = f"tensor<{t}x{H}xf32>"
            QT = f"tensor<{t}x{2 * H}xi8>"
            body = f"  %t = check.literal value({t}) : index\n  %hw = check.literal value({H}) : index\n"
            body += rd(f"{tag}_y", y, "%y") + rd(f"{tag}_wp", wp, "%wp") + rd(f"{tag}_wn", wn, "%wn")
            body += f'  %x1 = check.file.read.npy path("{tag}_x{KS}.npy") : {F}\n' + rd(f"{tag}_x", x, "%x2")
            if neg:
                xb = x.copy(); xb[0, 5] += 1.0
                body += rd(f"{tag}_xb", xb, "%xb")
            ls_t = ""
            if scaled:
                body += rd(f"{tag}_ls", np.array([0.73], np.float32), "%ls")
                ls_t = ", tensor<1xf32>"
            for v in ("1", "2") + (("b",) if neg else ()):
                body += f"  %h{v} = check.generate.fill value(7.0) : {F}\n  %q{v} = check.generate.fill value(0) : {QT}\n"
            ls_a = ", %ls" if scaled else ""
            for v in ("1",) + (("b",) if neg else ()):
                xv = "%x1" if v == "1" else "%xb"
                body += (f"  kernel.launch @{base}[%t](%t, %y, %wp, {xv}, %wn, %h{v}{ls_a}) : [index](index, {F}, tensor<{H}xf32>, {F}, tensor<{H}xf32>, {F}{ls_t})\n"
                         f"  kernel.launch @g_quant_q8[%t, %hw](%t, %hw, %h{v}, %q{v}) : [index, index](index, index, {F}, {QT})\n")
            body += (f"  kernel.launch @{kn}[%t](%t, %y, %wp, %x2, %wn, %h2{ls_a}, %q2) : [index](index, {F}, tensor<{H}xf32>, {F}, tensor<{H}xf32>, {F}{ls_t}, {QT})\n")
            cmp = _exact("%x2", "%x1", F) + _exact("%h2", "%h1", F) + _exact("%q2", "%q1", QT)
            out.append(f"check.case public @{tag} {{\n{body}{cmp}  check.return\n}}\n")
            if neg:
                out.append(f"check.case public @{tag}_negctl {{\n{body}" + _exact("%q2", "%qb", QT) + "  check.return\n}\n")

    # 6c. AS_NORM_FUSE: g_as_norm2_q8 vs 2 x g_as_norm + g_quant_q8 (add+scale and add-only first stages), g_as_norm_q8 vs 1 + quant
    if "g_as_norm" in exports and ("g_as_norm_q8" in exports or "g_as_norm2_q8" in exports):
        E = int(re.search(r'export\("g_as_norm"\)[\s\S]*?%width = index\.constant (\d+) : index', llm_text).group(1))
        F1 = f"tensor<{E}xf32>"
        for kn, add, sc in (("g_as_norm2_q8", 1, 1), ("g_as_norm2_q8", 1, 0), ("g_as_norm_q8", 0, 0)):
            if kn not in exports:
                continue
            t = 3
            tag = f"e2b_asq8_{kn}_a{add}s{sc}"
            F = f"tensor<{t}x{E}xf32>"
            QT = f"tensor<{t}x{2 * E}xi8>"
            ST = "tensor<1xf32>"
            y = rng.standard_normal((t, E)).astype(np.float32) * 2
            cur = rng.standard_normal((t, E)).astype(np.float32)
            y[2] = 0; cur[2] = 0
            w1 = (1.0 + 0.2 * rng.standard_normal(E)).astype(np.float32)
            w2 = (1.0 + 0.2 * rng.standard_normal(E)).astype(np.float32)
            body = f"  %t = check.literal value({t}) : index\n  %ew = check.literal value({E}) : index\n"
            body += f"  %one = check.literal value(1) : i32\n  %zero = check.literal value(0) : i32\n  %fa = check.literal value({add}) : i32\n  %fs = check.literal value({sc}) : i32\n"
            body += rd(f"{tag}_y", y, "%y") + rd(f"{tag}_w1", w1, "%w1") + rd(f"{tag}_w2", w2, "%w2")
            body += rd(f"{tag}_s", np.array([0.61], np.float32), "%s") + f'  %ns = check.generate.fill value(1.0) : {ST}\n'
            body += f'  %c1 = check.file.read.npy path("{tag}_c{KS}.npy") : {F}\n' + rd(f"{tag}_c", cur, "%c2")
            if neg:
                cb = cur.copy(); cb[0, 3] += 1.0
                body += rd(f"{tag}_cb", cb, "%cb")
            for v in ("1", "2") + (("b",) if neg else ()):
                body += f"  %n{v} = check.generate.fill value(7.0) : {F}\n  %q{v} = check.generate.fill value(0) : {QT}\n"
            for v in ("1",) + (("b",) if neg else ()):
                cv = "%c1" if v == "1" else "%cb"
                if kn == "g_as_norm2_q8":
                    body += (f"  kernel.launch @g_as_norm[%t](%t, %fa, %fs, %y, %w1, {cv}, %s, {cv}) : [index](index, i32, i32, {F}, {F1}, {F}, {ST}, {F})\n"
                             f"  kernel.launch @g_as_norm[%t](%t, %zero, %zero, {cv}, %w2, {cv}, %ns, %n{v}) : [index](index, i32, i32, {F}, {F1}, {F}, {ST}, {F})\n")
                else:
                    body += f"  kernel.launch @g_as_norm[%t](%t, %zero, %zero, {cv}, %w2, {cv}, %ns, %n{v}) : [index](index, i32, i32, {F}, {F1}, {F}, {ST}, {F})\n"
                body += f"  kernel.launch @g_quant_q8[%t, %ew](%t, %ew, %n{v}, %q{v}) : [index, index](index, index, {F}, {QT})\n"
            if kn == "g_as_norm2_q8":
                body += (f"  kernel.launch @{kn}[%t](%t, %fa, %fs, %y, %w1, %c2, %s, %c2, %zero, %zero, %w2, %c2, %ns, %n2, %q2) : "
                         f"[index](index, i32, i32, {F}, {F1}, {F}, {ST}, {F}, i32, i32, {F1}, {F}, {ST}, {F}, {QT})\n")
            else:
                body += (f"  kernel.launch @{kn}[%t](%t, %zero, %zero, %c2, %w2, %c2, %ns, %n2, %q2) : "
                         f"[index](index, i32, i32, {F}, {F1}, {F}, {ST}, {F}, {QT})\n")
            cmp = _exact("%c2", "%c1", F) + _exact("%n2", "%n1", F) + _exact("%q2", "%q1", QT)
            out.append(f"check.case public @{tag} {{\n{body}{cmp}  check.return\n}}\n")
            if neg:
                out.append(f"check.case public @{tag}_negctl {{\n{body}" + _exact("%q2", "%qb", QT) + "  check.return\n}\n")

    # 6d. PLE_GATE_FUSE: <f32 inp_gate matvec>_pg vs the matvec + g_ple_gate (layer 7 of the PLE table)
    PLE = cfg.get("ple")
    for kn in sorted(e for e in exports if e.startswith("g_mv_f32_") and e.endswith("_pg")):
        if not PLE or "g_ple_gate" not in exports:
            continue
        base = kn[:-3]
        K = int(re.search(r"_k(\d+)_", base).group(1))
        P, L = PLE["dim"], cfg["layers"]
        w = (rng.standard_normal((P, K)) / np.sqrt(K)).astype(np.float32) * 2
        for t in ((1, 2) if "_t" not in base else (3, 5)):
            tag = f"e2b_pg_{base}_t{t}"
            F = f"tensor<{t}x{P}xf32>"
            xs = rng.standard_normal((t, K)).astype(np.float32)
            ple = rng.standard_normal((t, L, P)).astype(np.float32)
            body = (f"  %t = check.literal value({t}) : index\n  %n = check.literal value({P}) : index\n  %acc = check.literal value(0) : i32\n"
                    f"  %layer = check.literal value(7) : index\n")
            body += rd(f"{tag}_w", w, "%w") + rd(f"{tag}_x", xs, "%x") + rd(f"{tag}_ple", ple, "%ple")
            if neg:
                lb = 8
                body += f"  %lb = check.literal value({lb}) : index\n"
            for v in ("1", "2") + (("b",) if neg else ()):
                body += f"  %g{v} = check.generate.fill value(7.0) : {F}\n"
            MV = f"[index, index](index, index, i32, tensor<{t}x{K}xf32>, tensor<{P}x{K}xf32>, {F}"
            for v, lay in (("1", "%layer"),) + ((("b", "%lb"),) if neg else ()):
                body += (f"  kernel.launch @{base}[%n, %t](%n, %t, %acc, %x, %w, %g{v}) : {MV})\n"
                         f"  kernel.launch @g_ple_gate[%t](%t, {lay}, %g{v}, %ple) : [index](index, index, {F}, tensor<{t}x{L}x{P}xf32>)\n")
            body += f"  kernel.launch @{kn}[%n, %t](%n, %t, %acc, %x, %w, %g2, %layer, %ple) : {MV}, index, tensor<{t}x{L}x{P}xf32>)\n"
            out.append(f"check.case public @{tag} {{\n{body}" + _exact("%g2", "%g1", F) + "  check.return\n}\n")
            if neg:
                out.append(f"check.case public @{tag}_negctl {{\n{body}" + _exact("%g2", "%gb", F) + "  check.return\n}\n")
    out += gd_short_cases(llm_text, save, KS)
    out += l6_cases(llm_text, cfg, save, rng, KS)
    return out


# ======================================================================================================================
# 4. GD_SHORT / GD_SHORT_FUSE decode attention (serving-shaped: 4 rows, 3-token verify spans, a dead row in the
#    middle, more configured tokens than live ones, shuffled KV pages, visible 1 / 17 / 255 / 511 / 512 / 513 / 2046-2048,
#    tokens on both sides of the short-path threshold in one launch; the output starts at 99 so dead rows must be zeroed)
# ======================================================================================================================
GS_CTX = 2064   # context arg: 129 KV pages per row


def _gs_world():
    rng = np.random.default_rng(4501)   # this section's own stream
    R, blocks = 4, (GS_CTX + 15) // 16
    pages = R * blocks
    pool = pages * 16
    perm = rng.permutation(pages)
    orig = np.zeros(R * 10 + R * blocks, np.int32)
    for r in range(R):
        orig[r * 10 + 8] = (R * 10 + r * blocks) * 4   # record[4] (i64, little-endian low word): byte origin of the row's map
        orig[R * 10 + r * blocks: R * 10 + (r + 1) * blocks] = perm[r * blocks:(r + 1) * blocks]
    # arena: plane 0 = K, plane 1 = V (layer 0), 512 f16 per position slot. Unwritten slots hold finite noise.
    arena = (rng.standard_normal((2, pool, 512)) * 4.0).astype(np.float16)
    kv = rng.standard_normal((2, R, blocks * 16, 512)).astype(np.float16)
    for r in range(R):
        for pos in range(blocks * 16):
            slot = perm[r * blocks + pos // 16] * 16 + pos % 16
            arena[:, slot] = kv[:, r, pos]
    return rng, R, pool, orig, arena.reshape(-1), kv


def _gs_ref(kv, info, q, D, sliding):
    t = info.shape[0]
    o = np.zeros((t, 8, D))
    for i in range(t):
        r, pos, live = info[i, :3]
        if not live:
            continue
        lo = pos - 511 if (sliding and pos >= 512) else 0
        K = kv[0, r, lo:pos + 1, :D].astype(np.float64)
        V = kv[1, r, lo:pos + 1, :D].astype(np.float64)
        for h in range(8):
            sc = K @ q[i, h].astype(np.float64)
            pr = np.exp(sc - sc.max())
            o[i, h] = (pr / pr.sum()) @ V
    return o.reshape(t, 8 * D).astype(np.float32)


def gd_short_cases(llm_text, save, KS):
    if "// GD_SHORT (e2b_opt.py)" not in llm_text and "// GD_SHORT2 (e2b_opt.py)" not in llm_text:
        return []
    rng, R, pool, orig, arena, kv = _gs_world()
    save("gs_orig", orig); save("gs_arena", arena)
    # (row, pos, live): verify spans (row 0 long, row 1 across 511/512/513), single tokens, a dead row with a garbage
    # position in the middle, and two configured-but-dead tokens at the end
    serve = [(0, 2045, 1), (0, 2046, 1), (0, 2047, 1), (1, 510, 1), (1, 511, 1), (1, 512, 1), (2, 0, 1), (3, 7, 0),
             (2, 16, 1), (3, 254, 1), (0, 0, 0), (0, 0, 0)]
    c4 = [(0, 1500, 1), (1, 3, 1), (2, 511, 1), (3, 200, 1)]
    out, neg = [], {}
    for tag, toks in (("serve", serve), ("c4", c4)):
        info = np.zeros((len(toks), 4), np.int32)
        for i, (r, pos, live) in enumerate(toks):
            info[i] = (r, pos if live else 123456789, live, r)
        save(f"gs_info_{tag}", info)
        t = len(toks)
        for D, sliding, kn in ((256, 1, ""), (512, 0, ""), (256, 0, ""), (512, 1, ""), (256, 1, "s2"), (256, 0, "s2")):
            kpre = f"gd{D}{kn}_attention"
            if f'export("{kpre}_split")' not in llm_text:
                continue
            m = re.search(rf'export\("{kpre}_split"\)[^\n]*\n(?:(?!kernel\.def )[^\n]*\n)*?\s*%gs_sc = scalar\.constant (\S+) : f32', llm_text)
            if not m:
                continue
            scale = float(m.group(1))
            q = (rng.standard_normal((t, 8, D)) * (1.9 / np.sqrt(D))).astype(np.float32)
            e = _gs_ref(kv, info, q * np.float32(scale), D, sliding)
            nm = f"gs{kn}_{tag}_d{D}_s{sliding}"
            save(nm + "_q", q.reshape(t, -1)); save(nm + "_e", e)
            pa, pm = t * 8 * 64 * D, t * 8 * 64 * 2
            ins = f"""  %t = check.literal value({t}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value({sliding}) : i32
  %ctx = check.literal value({GS_CTX}) : index
  %pool = check.literal value({pool}) : index
  %q = check.file.read.npy path("{nm}_q{KS}.npy") : tensor<{t}x{8 * D}xf32>
  %info = check.file.read.npy path("gs_info_{tag}{KS}.npy") : tensor<{t}x4xi32>
  %orig = check.file.read.npy path("gs_orig{KS}.npy") : tensor<{orig.size}xi32>
  %arena = check.file.read.npy path("gs_arena{KS}.npy") : tensor<{arena.size}xf16>
  %e = check.file.read.npy path("{nm}_e{KS}.npy") : tensor<{t}x{8 * D}xf32>
  %pacc = check.generate.fill value(7.0) : tensor<{pa}xf32>
  %pml = check.generate.fill value(7.0) : tensor<{pm}xf32>
  %o = check.generate.fill value(99.0) : tensor<{t}x{8 * D}xf32>
"""
            split = (f"  kernel.launch @{kpre}_split[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml) : "
                     f"[index](index, index, i32, index, index, tensor<{t}x{8 * D}xf32>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, "
                     f"tensor<{arena.size}xf16>, tensor<{pa}xf32>, tensor<{pm}xf32>)\n"
                     f"  kernel.launch @{kpre}_combine[%t](%t, %sliding, %info, %pacc, %pml, %q, %o) : [index](index, i32, "
                     f"tensor<{t}x4xi32>, tensor<{pa}xf32>, tensor<{pm}xf32>, tensor<{t}x{8 * D}xf32>, tensor<{t}x{8 * D}xf32>)\n")
            chk = f"  check.expect.approximate actual(%o) expected(%e) atol(3.0e-3) rtol(3.0e-3) nan(different) : tensor<{t}x{8 * D}xf32>, tensor<{t}x{8 * D}xf32>\n"
            out.append(f"check.case public @e2b_{nm} {{\n{ins}{split}{chk}  check.return\n}}\n")
            if kn not in neg and D == 256:   # negative control per kernel pair: the same launch vs its 99-fill (must FAIL)
                fill = f"  %f = check.generate.fill value(99.0) : tensor<{t}x{8 * D}xf32>\n"
                nchk = chk.replace("expected(%e)", "expected(%f)").replace("atol(3.0e-3) rtol(3.0e-3)", "atol(0.0) rtol(0.0)")
                neg[kn] = f"check.case public @e2b_gs{kn}_negative_control {{\n{ins}{fill}{split}{nchk}  check.return\n}}\n"
            if D == 256 and not kn and 'export("gd256_attention_fused")' in llm_text:
                fused = "".join(
                    f"  kernel.launch @gd256_attention_fused[%t](%t, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml, {o}, %ctr) : "
                    f"[index](index, index, i32, index, index, tensor<{t}x{8 * D}xf32>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, "
                    f"tensor<{arena.size}xf16>, tensor<{pa}xf32>, tensor<{pm}xf32>, tensor<{t}x{8 * D}xf32>, tensor<{t}xi32>)\n"
                    for o in ("%o", "%o2"))   # twice: the second launch needs the counters the first one reset
                fchk = chk + chk.replace("actual(%o)", "actual(%o2)")
                out.append(f"check.case public @e2b_{nm}_fused {{\n{ins}  %o2 = check.generate.fill value(99.0) : tensor<{t}x{8 * D}xf32>\n"
                           f"  %ctr = check.generate.fill value(77) : tensor<{t}xi32>\n"
                           f"  kernel.launch @gd_ctr_zero[%t](%t, %ctr) : [index](index, tensor<{t}xi32>)\n{fused}{fchk}  check.return\n}}\n")
    if neg:   # run apart: loom-test <llm.loom + this file> --device=amdgpu --xfail=@e2b_gs[s2]_negative_control=EXPECT/003
        import __main__
        d = getattr(__main__, "out", None)
        if isinstance(d, str) and os.path.isdir(d):
            open(os.path.join(d, "gs_negative.loom-test"), "w").write("".join(neg.values()))
    return out


# ======================================================================================================================
# head_dim-512 decode attention (GD512_SMAX / GD512_WMMA): partial-buffer stride of the older cases + serving-shaped cases
# ======================================================================================================================
def _gd512_stride(llm_text):
    t = llm_text or ""
    a = t.find('export("gd512_attention_combine")')
    if a < 0:
        return 64
    m = re.search(r"%cSc = index\.constant (\d+) : index", t[a:t.find("kernel.return", a)])
    return int(m.group(1)) if m else 64


def fix_cases(cases, llm_text):
    """Cases that launch the gd512 kernels size their partial buffers for 64 splits per head: resize them to the
    program's stride (GD512_SMAX). Unchanged at 64."""
    n = _gd512_stride(llm_text)
    if n == 64:
        return cases
    out = []
    for c in cases:
        if re.search(r"kernel\.launch @gd512w?_attention_(split|combine)\[", c):
            t = int(re.search(r"%t = check\.literal value\((\d+)\) : index", c).group(1))
            c = c.replace(f"tensor<{t * 8 * 64 * 512}xf32>", f"tensor<{t * 8 * n * 512}xf32>").replace(
                f"tensor<{t * 8 * 64 * 2}xf32>", f"tensor<{t * 8 * n * 2}xf32>")
        out.append(c)
    return out


def gd512_cases(llm_text, save, KS):
    """Serving-shaped cases for the head_dim-512 decode attention when GD512_WMMA, GD512_SMAX or GD512_PCOMB changed it: 18
    configured tokens (dead slots, verify spans of 2-4 tokens that break at a token index multiple of 4, a span whose
    tokens have different split plans, a span across the WMMA threshold, contexts 1, 17, 511, 4094-4098, 20004, 32767
    (partial last page) and 32768), K/V pages aliased in a small paged arena. vs float64 NumPy; the same epoch with
    every span broken up (rows with identical page maps) and different stale K/V past each row's last position must
    give the same bits; a negative control expects a stale key to be attended."""
    if ("func.def inline @gd512w_plan(" not in (llm_text or "") and "// GD512_PCOMB (e2b_opt.py)" not in (llm_text or "")
            and _gd512_stride(llm_text) == 64):
        return []
    S = _gd512_stride(llm_text)
    wsplit = 'export("gd512w_attention_split")' in llm_text
    mf = re.search(r"func\.def inline @gd512w_split_count\([\s\S]*?%cfrom = index\.constant (\d+) : index", llm_text)
    wfrom = int(mf.group(1)) if mf else 1 << 30
    ms = re.search(r'export\("gd512_attention_split"\)[\s\S]*?%(?:w_)?scale = scalar\.constant (\S+) : f32', llm_text)
    scale = float(ms.group(1)) if ms else 1.0
    rng = np.random.default_rng(512)
    D, QH, NPH = 512, 8, 128
    POOL = NPH * 16
    CTX = 32784
    B = -(-CTX // 16)
    # (row, position) per token slot; None = dead
    toks = [(0, 32766), None, (1, 4095), (1, 4096), (1, 4097), (2, 20000), (2, 20001), (2, 20002), (2, 20003),
            (3, 15), (3, 16), (4, 0), (5, 510), (6, 4093), (6, 4094), (6, 4095), (11, 32767), None]
    # the same epoch with each span broken up: rows 7-10 have the page maps of rows 1, 2, 6, 3
    alias = {7: 1, 8: 2, 9: 6, 10: 3}
    toks_b = list(toks)
    for i, r in ((3, 7), (6, 8), (8, 8), (10, 10), (14, 9)):
        toks_b[i] = (r, toks[i][1])
    T, R = len(toks), 12
    pmax = {}
    for tk in toks:
        if tk:
            pmax[tk[0]] = max(pmax.get(tk[0], -1), tk[1])
    maps = np.zeros((R, B), np.int32)
    uniq = iter(range(96, NPH))
    for r in range(R):
        if r in alias:
            continue
        maps[r] = (np.arange(B) * 13 + 7 * r) % 96
        if r in pmax:
            lo = min(p for tk in toks if tk and tk[0] == r for p in [tk[1]]) // 16
            for blk in range(lo, (pmax[r] + 1) // 16 + 1):
                maps[r, blk] = next(uniq)
    for r, s in alias.items():
        maps[r] = maps[s]
    orig = np.zeros(10 * R + R * B, np.int32)
    for r in range(R):
        orig[10 * r + 8] = (10 * R + r * B) * 4
        orig[10 * R + r * B: 10 * R + (r + 1) * B] = maps[r]
    kv = rng.standard_normal((2, POOL, D)).astype(np.float16)
    q = (rng.standard_normal((T, QH, D)) * 0.15).astype(np.float32)
    # stale keys right after each row's last position: K aligned with the last token's head 0 query, V = 50
    stale = []
    for r, p in pmax.items():
        if (p + 1) % 16:
            last = max(i for i, tk in enumerate(toks) if tk and tk[0] == r and tk[1] == p)
            slot = maps[r, (p + 1) // 16] * 16 + (p + 1) % 16
            kv[0, slot] = (2.0 * q[last, 0]).astype(np.float16)
            kv[1, slot] = 50.0
            stale.append((r, p))
    kv_b = kv.copy()   # other stale values past every row's last position (the rest of its last page)
    for r, p in pmax.items():
        for k in range(p + 1, (p // 16 + 1) * 16):
            slot = maps[r, k // 16] * 16 + k % 16
            kv_b[:, slot] = (rng.standard_normal((2, D)) * 1000).astype(np.float16)

    def ref(spike):
        out = np.zeros((T, QH * D), np.float32)
        for i, tk in enumerate(toks):
            if not tk:
                continue
            r, p = tk
            n = p + 1 + (1 if spike and (r, p) in stale else 0)
            keys = np.arange(n)
            slots = maps[r, keys // 16] * 16 + keys % 16
            Kf, Vf = kv[0, slots].astype(np.float64), kv[1, slots].astype(np.float64)
            sc = q[i].astype(np.float64) @ Kf.T * scale
            pr = np.exp(sc - sc.max(-1, keepdims=True))
            pr /= pr.sum(-1, keepdims=True)
            out[i] = (pr @ Vf).reshape(-1)
        return out

    def info(tl):
        a = np.zeros((T, 4), np.int32)
        for i, tk in enumerate(tl):
            if tk:
                a[i, 0], a[i, 1], a[i, 2] = tk[0], tk[1], 1
            else:
                a[i, 0], a[i, 1], a[i, 2] = 0, 7, 0
        return a

    for nm, a in (("e2b_g5_q", q.reshape(T, -1)), ("e2b_g5_info", info(toks)), ("e2b_g5_infob", info(toks_b)), ("e2b_g5_orig", orig),
                  ("e2b_g5_arena", kv.reshape(-1)), ("e2b_g5_arenab", kv_b.reshape(-1)), ("e2b_g5_o", ref(False)), ("e2b_g5_on", ref(True)),
                  ("e2b_g5_q1", q[:1].reshape(1, -1)), ("e2b_g5_info1", info(toks)[:1]), ("e2b_g5_o1", ref(False)[:1])):
        save(nm, a)
    QD = QH * D
    TO, TA = f"tensor<{orig.size}xi32>", f"tensor<{kv.size}xf16>"

    def run(tag, t, qf, infof, arenaf, out):
        TQ, TI = f"tensor<{t}x{QD}xf32>", f"tensor<{t}x4xi32>"
        TP, TM = f"tensor<{t * QH * S * D}xf32>", f"tensor<{t * QH * S * 2}xf32>"
        args = f"(%t{tag}, %layer, %sliding, %ctx, %pool, %q{tag}, %info{tag}, %orig, %arena{tag}, %pacc{tag}, %pml{tag}) : [index](index, index, i32, index, index, {TQ}, {TI}, {TO}, {TA}, {TP}, {TM})"
        txt = f"""  %t{tag} = check.literal value({t}) : index
  %q{tag} = check.file.read.npy path("{qf}{KS}.npy") : {TQ}
  %info{tag} = check.file.read.npy path("{infof}{KS}.npy") : {TI}
  %arena{tag} = check.file.read.npy path("{arenaf}{KS}.npy") : {TA}
  %pacc{tag} = check.generate.fill value(0.0) : {TP}
  %pml{tag} = check.generate.fill value(0.0) : {TM}
  %{out} = check.generate.fill value(0.0) : {TQ}
  kernel.launch @gd512_attention_split[%t{tag}]{args}
"""
        if wsplit:
            txt += f"  kernel.launch @gd512w_attention_split[%t{tag}]{args}\n"
        txt += f"  kernel.launch @gd512_attention_combine[%t{tag}](%t{tag}, %sliding, %info{tag}, %pacc{tag}, %pml{tag}, %q{tag}, %{out}) : [index](index, i32, {TI}, {TP}, {TM}, {TQ}, {TQ})\n"
        return txt

    head = f"""  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %ctx = check.literal value({CTX}) : index
  %pool = check.literal value({POOL}) : index
  %orig = check.file.read.npy path("e2b_g5_orig{KS}.npy") : {TO}
"""
    TQ, TQ1 = f"tensor<{T}x{QD}xf32>", f"tensor<1x{QD}xf32>"
    out = []
    out.append(f"""check.case public @e2b_gd512_serving {{
{head}{run("", T, "e2b_g5_q", "e2b_g5_info", "e2b_g5_arena", "o")}  %eo = check.file.read.npy path("e2b_g5_o{KS}.npy") : {TQ}
  check.expect.close actual(%o) expected(%eo) atol(3.0e-3) rtol(3.0e-3) nan(different) : {TQ}
  check.return
}}
""")
    out.append(f"""check.case public @e2b_gd512_span_invariance {{
{head}{run("", T, "e2b_g5_q", "e2b_g5_info", "e2b_g5_arena", "o")}{run("b", T, "e2b_g5_q", "e2b_g5_infob", "e2b_g5_arenab", "ob")}  check.expect.close actual(%ob) expected(%o) atol(0.0) rtol(0.0) nan(different) : {TQ}
  check.return
}}
""")
    out.append(f"""check.case public @e2b_gd512_single {{
{head}{run("", 1, "e2b_g5_q1", "e2b_g5_info1", "e2b_g5_arena", "o")}  %eo = check.file.read.npy path("e2b_g5_o1{KS}.npy") : {TQ1}
  check.expect.close actual(%o) expected(%eo) atol(3.0e-3) rtol(3.0e-3) nan(different) : {TQ1}
  check.return
}}
""")
    out.append(f"""check.case public @e2b_gd512_negcontrol {{
{head}{run("", T, "e2b_g5_q", "e2b_g5_info", "e2b_g5_arena", "o")}  %eo = check.file.read.npy path("e2b_g5_on{KS}.npy") : {TQ}
  check.expect.close actual(%o) expected(%eo) atol(3.0e-3) rtol(3.0e-3) nan(different) : {TQ}
  check.return
}}
""")
    return out


# 5. Lane L6 prefill producer fusions (NORM_S_RS, POST_ADD_RS, PLE_GATE_RS, ATTN_O16): each fused kernel vs the unfused
#    launches + g_row_scale_f16_live_lv on the same inputs, bit-for-bit (x, f16 rows, scales); a padding row, a row whose
#    max |value| >= 8192 (the row-scale path), several workgroups. E2B_KTEST_NEG=1 adds a negative control per case.
# ======================================================================================================================
def _ex(a, ref, ty):
    return f"  check.expect.approximate actual({a}) expected({ref}) atol(0.0) rtol(0.0) nan(different) : {ty}, {ty}\n"


def l6_cases(llm_text, cfg, save, rng, KS):
    exports = set(re.findall(r'kernel\.def (?:target\(@\w+\) )?export\("(\w+)"\)', llm_text))
    if "g_row_scale_f16_live_lv" not in exports:
        return []
    out = []
    H = cfg["hidden"]
    neg = os.environ.get("E2B_KTEST_NEG") == "1"

    def rd(name, arr, var):
        save(name, arr)
        dt = {np.float32: "f32", np.float16: "f16", np.int32: "i32"}[arr.dtype.type]
        return f'  {var} = check.file.read.npy path("{name}{KS}.npy") : tensor<{"x".join(map(str, arr.shape))}x{dt}>\n'

    def live_info(t, dead):
        info = np.zeros((t, 4), np.int32); info[:, 1] = np.arange(t); info[:, 2] = 1
        info[list(dead), 2] = 0
        return info

    def rs(t, k, src, s, h, FT):
        return (f"  kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, {k}, {src}, {s}, {h}) : "
                f"[index](index, tensor<{t}x4xi32>, index, {FT}, tensor<{t}x2xf32>, tensor<{t}x{k_of[k]}xf16>)\n")
    k_of = {}

    # 5a. NORM_S_RS: g_post_add_norm_s_rs_noh_lv vs g_post_add_norm_s_lv + row scale of h
    if "g_post_add_norm_s_rs_noh_lv" in exports:
        t = 5
        tag = "l6_nsrs"
        y = rng.standard_normal((t, H)).astype(np.float32) * 3
        x = rng.standard_normal((t, H)).astype(np.float32)
        x[3, 5] = 1000.0   # row 3's normalized x is ~sqrt(H) at column 5: h = 39 * 500 >= 8192 (scale 2^-1)
        wp = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
        wn = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32); wn[5] = 500.0
        F, F16, ST = f"tensor<{t}x{H}xf32>", f"tensor<{t}x{H}xf16>", f"tensor<{t}x2xf32>"
        k_of["%hw"] = H
        body = f"  %t = check.literal value({t}) : index\n  %hw = check.literal value({H}) : index\n"
        body += rd(f"{tag}_y", y, "%y") + rd(f"{tag}_wp", wp, "%wp") + rd(f"{tag}_wn", wn, "%wn") + rd(f"{tag}_ls", np.array([0.73], np.float32), "%ls")
        body += rd(f"{tag}_info", live_info(t, [1]), "%info")
        body += f'  %x1 = check.file.read.npy path("{tag}_x{KS}.npy") : {F}\n' + rd(f"{tag}_x", x, "%x2")
        xb = x.copy(); xb[0, 9] += 1.0
        body += rd(f"{tag}_xb", xb, "%xb")
        for v in ("1", "2", "b"):
            body += f"  %h{v} = check.generate.fill value(7.0) : {F}\n  %s{v} = check.generate.fill value(5.0) : {ST}\n  %g{v} = check.generate.fill value(0.0) : {F16}\n"
        for v, xv in (("1", "%x1"),) + ((("b", "%xb"),) if neg else ()):
            body += (f"  kernel.launch @g_post_add_norm_s_lv[%t](%t, %y, %wp, {xv}, %wn, %h{v}, %ls, %info) : [index](index, {F}, tensor<{H}xf32>, {F}, tensor<{H}xf32>, {F}, tensor<1xf32>, tensor<{t}x4xi32>)\n"
                     + rs(t, "%hw", f"%h{v}", f"%s{v}", f"%g{v}", F))
        body += (f"  kernel.launch @g_post_add_norm_s_rs_noh_lv[%t](%t, %y, %wp, %x2, %wn, %ls, %info, %s2, %g2) : "
                 f"[index](index, {F}, tensor<{H}xf32>, {F}, tensor<{H}xf32>, tensor<1xf32>, tensor<{t}x4xi32>, {ST}, {F16})\n")
        out.append(f"check.case public @{tag} {{\n{body}" + _ex("%x2", "%x1", F) + _ex("%s2", "%s1", ST) + _ex("%g2", "%g1", F16) + "  check.return\n}\n")
        if neg:
            out.append(f"check.case public @{tag}_negctl {{\n{body}" + _ex("%g2", "%gb", F16) + "  check.return\n}\n")

    # 5b. POST_ADD_RS: g_post_add_rs_lv vs g_post_add_lv + row scale of x
    if "g_post_add_rs_lv" in exports:
        t = 5
        tag = "l6_pars"
        y = rng.standard_normal((t, H)).astype(np.float32) * 3
        x = rng.standard_normal((t, H)).astype(np.float32)
        x[3] *= 9000.0   # max |x| >= 8192 on row 3
        wp = (1.0 + 0.2 * rng.standard_normal(H)).astype(np.float32)
        F, F16, ST = f"tensor<{t}x{H}xf32>", f"tensor<{t}x{H}xf16>", f"tensor<{t}x2xf32>"
        k_of["%hw"] = H
        body = f"  %t = check.literal value({t}) : index\n  %hw = check.literal value({H}) : index\n"
        body += rd(f"{tag}_y", y, "%y") + rd(f"{tag}_wp", wp, "%wp") + rd(f"{tag}_info", live_info(t, [1]), "%info")
        body += f'  %x1 = check.file.read.npy path("{tag}_x{KS}.npy") : {F}\n' + rd(f"{tag}_x", x, "%x2")
        xb = x.copy(); xb[2, 9] += 1.0
        body += rd(f"{tag}_xb", xb, "%xb")
        for v in ("1", "2", "b"):
            body += f"  %s{v} = check.generate.fill value(5.0) : {ST}\n  %g{v} = check.generate.fill value(0.0) : {F16}\n"
        for v, xv in (("1", "%x1"),) + ((("b", "%xb"),) if neg else ()):
            body += (f"  kernel.launch @g_post_add_lv[%t](%t, %y, %wp, {xv}, %info) : [index](index, {F}, tensor<{H}xf32>, {F}, tensor<{t}x4xi32>)\n"
                     + rs(t, "%hw", xv, f"%s{v}", f"%g{v}", F))
        body += (f"  kernel.launch @g_post_add_rs_lv[%t](%t, %y, %wp, %x2, %info, %s2, %g2) : "
                 f"[index](index, {F}, tensor<{H}xf32>, {F}, tensor<{t}x4xi32>, {ST}, {F16})\n")
        out.append(f"check.case public @{tag} {{\n{body}" + _ex("%x2", "%x1", F) + _ex("%s2", "%s1", ST) + _ex("%g2", "%g1", F16) + "  check.return\n}\n")
        if neg:
            out.append(f"check.case public @{tag}_negctl {{\n{body}" + _ex("%g2", "%gb", F16) + "  check.return\n}\n")

    # 5c. PLE_GATE_RS: g_ple_gate_rs_lv vs g_ple_gate_lv + row scale of pg (layer 7 of the table)
    PLE = cfg.get("ple")
    if "g_ple_gate_rs_lv" in exports and PLE:
        P, L, t = PLE["dim"], cfg["layers"], 5
        tag = "l6_pgrs"
        pg = rng.standard_normal((t, P)).astype(np.float32) * 2
        ple = rng.standard_normal((t, L, P)).astype(np.float32)
        ple[3, 7] *= 20000.0   # gelu(pg) * ple >= 8192 on row 3
        F, F16, ST = f"tensor<{t}x{P}xf32>", f"tensor<{t}x{P}xf16>", f"tensor<{t}x2xf32>"
        PT = f"tensor<{t}x{L}x{P}xf32>"
        k_of["%pw"] = P
        body = f"  %t = check.literal value({t}) : index\n  %pw = check.literal value({P}) : index\n  %layer = check.literal value(7) : index\n  %lb = check.literal value(8) : index\n"
        body += rd(f"{tag}_ple", ple, "%ple") + rd(f"{tag}_info", live_info(t, [1]), "%info")
        body += f'  %p1 = check.file.read.npy path("{tag}_pg{KS}.npy") : {F}\n' + rd(f"{tag}_pg", pg, "%p2")
        body += f'  %pb = check.file.read.npy path("{tag}_pg{KS}.npy") : {F}\n'
        for v in ("1", "2", "b"):
            body += f"  %s{v} = check.generate.fill value(5.0) : {ST}\n  %g{v} = check.generate.fill value(0.0) : {F16}\n"
        for v, lay in (("1", "%layer"),) + ((("b", "%lb"),) if neg else ()):
            body += (f"  kernel.launch @g_ple_gate_lv[%t](%t, {lay}, %p{v}, %ple, %info) : [index](index, index, {F}, {PT}, tensor<{t}x4xi32>)\n"
                     + rs(t, "%pw", f"%p{v}", f"%s{v}", f"%g{v}", F))
        body += (f"  kernel.launch @g_ple_gate_rs_lv[%t](%t, %layer, %p2, %ple, %info, %s2, %g2) : "
                 f"[index](index, index, {F}, {PT}, tensor<{t}x4xi32>, {ST}, {F16})\n")
        out.append(f"check.case public @{tag} {{\n{body}" + _ex("%s2", "%s1", ST) + _ex("%g2", "%g1", F16) + "  check.return\n}\n")
        if neg:
            out.append(f"check.case public @{tag}_negctl {{\n{body}" + _ex("%g2", "%gb", F16) + "  check.return\n}\n")

    # 5d. ATTN_O16: g_unit_scales_lv vs the row scale of rows below 8192 (300 rows: two workgroups, padding rows in both)
    if "g_unit_scales_lv" in exports:
        t, K = 300, 256
        tag = "l6_unit"
        xs = (rng.standard_normal((t, K)) * 100).astype(np.float32)
        F, ST = f"tensor<{t}x{K}xf32>", f"tensor<{t}x2xf32>"
        k_of["%kw"] = K
        body = f"  %t = check.literal value({t}) : index\n  %kw = check.literal value({K}) : index\n"
        body += rd(f"{tag}_x", xs, "%x") + rd(f"{tag}_info", live_info(t, [0, 7, 255, 256, 299]), "%info")
        body += rd(f"{tag}_infob", live_info(t, [0, 7, 255, 299]), "%infob")
        body += f"  %s1 = check.generate.fill value(5.0) : {ST}\n  %s2 = check.generate.fill value(5.0) : {ST}\n  %sb = check.generate.fill value(5.0) : {ST}\n"
        body += f"  %g1 = check.generate.fill value(0.0) : tensor<{t}x{K}xf16>\n"
        body += rs(t, "%kw", "%x", "%s1", "%g1", F)
        body += f"  kernel.launch @g_unit_scales_lv[%t](%t, %info, %s2) : [index](index, tensor<{t}x4xi32>, {ST})\n"
        if neg:
            body += f"  kernel.launch @g_unit_scales_lv[%t](%t, %infob, %sb) : [index](index, tensor<{t}x4xi32>, {ST})\n"
        out.append(f"check.case public @{tag} {{\n{body}" + _ex("%s2", "%s1", ST) + "  check.return\n}\n")
        if neg:
            out.append(f"check.case public @{tag}_negctl {{\n{body}" + _ex("%sb", "%s1", ST) + "  check.return\n}\n")
    out += _l6_attn_cases(llm_text, cfg, save, rng, KS, exports, neg, rd, live_info)
    return out


def _l6_listed_copy(llm_text, name):
    m = re.search(r'(?ms)^kernel\.def[^\n]*export\("' + re.escape(name) + r'"\).*?^\} launch\(.*?^  kernel\.return\n\}\n', llm_text)
    t = m.group(0)
    t2 = re.sub(r"\(%count_buffer: buffer\) \{\n  %origin_c = .*?\n  %count = index\.cast %bounded : i32 to index\n", "(%count: index) {\n", t, count=1, flags=re.S)
    assert t2 != t, name
    return t2.replace(f'export("{name}") @{name}(', f'export("l6_{name}") @l6_{name}(', 1)


def _l6_attn_cases(llm_text, cfg, save, rng, KS, exports, neg, rd, live_info):
    """ATTN_O16: each prefill attention kernel K_o16 (f16 o) + g_unit_scales_lv vs K (f32 o) + g_row_scale_f16_live_lv: same f16 rows
    and scales. Flash: 64 tokens of two KV rows (a 37-token run, so the tile 32..47 holds a 5- and an 11-token run: flash2 takes the
    uniform tiles, flash2_partial the 11-run). Listed: rope + store, split, then the combine of 6 tokens with a padding token."""
    out = []
    QH = cfg["heads"]
    KVW = max(cfg["kv_heads"] * cfg["head_dim"], cfg["kv_heads"] * cfg.get("head_dim_swa", cfg["head_dim"]))
    kinds = [(cfg.get("head_dim_swa", cfg["head_dim"]), "", 1), (cfg["head_dim"], "_d512", 0)]
    for D, sfx, sliding in kinds:
        QD = QH * D
        fk, pk = f"g_attention_flash2{sfx}", f"g_attention_flash2{sfx}_partial"
        if f"{fk}_o16" in exports and f"{pk}_o16" in exports and "g_attention_fallback_list" in exports:
            tag = f"l6_fo16_d{D}"
            t, ctx = 64, 1024
            blocks = ctx // 16
            pool = 2 * ctx
            arena = (rng.standard_normal(2 * pool * KVW)).astype(np.float16)
            orig = np.zeros(20 + 2 * blocks, np.int32); orig[8] = 80; orig[18] = 80 + 4 * blocks; orig[20:] = np.arange(2 * blocks)
            row = (np.arange(t) < 37).astype(np.int32)
            pos = np.where(row == 1, ctx - 37, ctx - t) + np.arange(t)
            info = np.zeros((t, 4), np.int32); info[:, 0] = row; info[:, 1] = pos; info[:, 2] = 1
            q = (rng.standard_normal((t, QD)) * 2.5).astype(np.float32)
            qb = q.copy(); qb[50, 3] += 4.0
            FQ, F16, ST = f"tensor<{t}x{QD}xf32>", f"tensor<{t}x{QD}xf16>", f"tensor<{t}x2xf32>"
            OT, AT = f"tensor<{len(orig)}xi32>", f"tensor<{arena.size}xf16>"
            body = (f"  %t = check.literal value({t}) : index\n  %qd = check.literal value({QD}) : index\n  %layer = check.literal value(0) : index\n"
                    f"  %sliding = check.literal value({sliding}) : i32\n  %ctx = check.literal value({ctx}) : index\n  %pool = check.literal value({pool}) : index\n")
            body += rd(f"{tag}_q", q, "%q") + rd(f"{tag}_qb", qb, "%qb") + rd(f"{tag}_info", info, "%info") + rd(f"{tag}_orig", orig, "%orig") + rd(f"{tag}_arena", arena, "%arena")
            body += (f"  %tiles = check.generate.fill value(1073741823) : tensor<{t}xi32>\n  %flist = check.generate.fill value(0) : tensor<{t}xi32>\n"
                     f"  %fcount = check.generate.fill value(0) : tensor<64xi32>\n"
                     f"  kernel.launch @g_attention_fallback_list[%t](%t, %info, %tiles, %flist, %fcount) : [index](index, tensor<{t}x4xi32>, tensor<{t}xi32>, tensor<{t}xi32>, tensor<64xi32>)\n")
            for v in ("1", "2", "b"):
                body += f"  %o{v} = check.generate.fill value(0.0) : {FQ}\n  %s{v} = check.generate.fill value(5.0) : {ST}\n  %g{v} = check.generate.fill value(0.0) : {F16}\n"
            FT = f"[index](index, index, i32, index, index, {FQ}, {FQ}, tensor<{t}x4xi32>, tensor<{t}xi32>, {OT}, {AT}, {{}})"
            for v, qv in (("1", "%q"),) + ((("b", "%qb"),) if neg else ()):
                for k in (fk, pk):
                    body += f"  kernel.launch @{k}[%t](%t, %layer, %sliding, %ctx, %pool, {qv}, {qv}, %info, %tiles, %orig, %arena, %o{v}) : " + FT.format(FQ) + "\n"
                body += (f"  kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %qd, %o{v}, %s{v}, %g{v}) : "
                         f"[index](index, tensor<{t}x4xi32>, index, {FQ}, {ST}, {F16})\n")
            for k in (fk, pk):
                body += f"  kernel.launch @{k}_o16[%t](%t, %layer, %sliding, %ctx, %pool, %q, %q, %info, %tiles, %orig, %arena, %g2) : " + FT.format(F16) + "\n"
            body += f"  kernel.launch @g_unit_scales_lv[%t](%t, %info, %s2) : [index](index, tensor<{t}x4xi32>, {ST})\n"
            out.append(f"check.case public @{tag} {{\n{body}" + _ex("%s2", "%s1", ST) + _ex("%g2", "%g1", F16) + "  check.return\n}\n")
            if neg:
                out.append(f"check.case public @{tag}_negctl {{\n{body}" + _ex("%g2", "%gb", F16) + "  check.return\n}\n")
        sk, ck = f"g16d{D}_attention_split_listed", f"g16d{D}_attention_combine_listed"
        rk = f"g_qk_rope_store_d{D}"
        if f"{ck}_o16" in exports and sk in exports and rk in exports:
            kdefs = "".join("\n" + _l6_listed_copy(llm_text, k) for k in (sk, ck, f"{ck}_o16"))   # in this case's block (ktest_select)
            tag = f"l6_lo16_d{D}"
            t, ctx = 6, 64
            blocks = ctx // 16
            orig = np.zeros(10 + blocks, np.int32); orig[8] = 40; orig[10:] = np.arange(blocks)
            info = live_info(t, [4])
            q = (rng.standard_normal((t, QD)) * 2.5).astype(np.float32)
            kk = rng.standard_normal((t, cfg["kv_heads"] * D)).astype(np.float32)
            vv = rng.standard_normal((t, cfg["kv_heads"] * D)).astype(np.float32)
            qn = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float32)
            kn = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float32)
            FQ, F16, ST, KV = f"tensor<{t}x{QD}xf32>", f"tensor<{t}x{QD}xf16>", f"tensor<{t}x2xf32>", f"tensor<{t}x{cfg['kv_heads'] * D}xf32>"
            OT, AT = f"tensor<{len(orig)}xi32>", f"tensor<{2 * ctx * KVW}xf16>"
            PA, PM = f"tensor<{t * 8 * 64 * D}xf32>", f"tensor<{t * 8 * 64 * 2}xf32>"
            body = (f"  %t = check.literal value({t}) : index\n  %qd = check.literal value({QD}) : index\n  %layer = check.literal value(0) : index\n"
                    f"  %rope = check.literal value(1) : i32\n  %store = check.literal value(1) : i32\n  %sliding = check.literal value({sliding}) : i32\n"
                    f"  %ctx = check.literal value({ctx}) : index\n  %pool = check.literal value({ctx}) : index\n")
            body += rd(f"{tag}_klist", np.arange(t, dtype=np.int32), "%klist")
            body += rd(f"{tag}_q", q, "%q") + rd(f"{tag}_k", kk, "%k") + rd(f"{tag}_v", vv, "%v") + rd(f"{tag}_qn", qn, "%qn") + rd(f"{tag}_kn", kn, "%kn")
            body += rd(f"{tag}_info", info, "%info") + rd(f"{tag}_orig", orig, "%orig")
            body += (f"  %arena = check.generate.fill value(0.0) : {AT}\n  %pacc = check.generate.fill value(0.0) : {PA}\n  %pml = check.generate.fill value(0.0) : {PM}\n"
                     f"  %pmlb = check.generate.fill value(0.0) : {PM}\n")
            for v in ("1", "2", "b"):
                body += f"  %o{v} = check.generate.fill value(3.0) : {FQ}\n  %s{v} = check.generate.fill value(5.0) : {ST}\n  %g{v} = check.generate.fill value(0.0) : {F16}\n"
            body += (f"  kernel.launch @{rk}[%t](%t, %layer, %rope, %store, %ctx, %pool, %q, %k, %v, %qn, %kn, %info, %orig, %arena) : "
                     f"[index](index, index, i32, i32, index, index, {FQ}, {KV}, {KV}, tensor<{D}xf32>, tensor<{D}xf32>, tensor<{t}x4xi32>, {OT}, {AT})\n")
            body += (f"  kernel.launch @l6_{sk}[%t](%t, %klist, %layer, %sliding, %ctx, %pool, %q, %info, %orig, %arena, %pacc, %pml) : "
                     f"[index](index, tensor<{t}xi32>, index, i32, index, index, {FQ}, tensor<{t}x4xi32>, {OT}, {AT}, {PA}, {PM})\n")
            CT = f"[index](index, tensor<{t}xi32>, i32, tensor<{t}x4xi32>, {PA}, {PM}, {FQ}, {{}})"
            for v, ml in (("1", "%pml"),) + ((("b", "%pmlb"),) if neg else ()):
                body += f"  kernel.launch @l6_{ck}[%t](%t, %klist, %sliding, %info, %pacc, {ml}, %q, %o{v}) : " + CT.format(FQ) + "\n"
                body += (f"  kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %qd, %o{v}, %s{v}, %g{v}) : "
                         f"[index](index, tensor<{t}x4xi32>, index, {FQ}, {ST}, {F16})\n")
            body += f"  kernel.launch @l6_{ck}_o16[%t](%t, %klist, %sliding, %info, %pacc, %pml, %q, %g2) : " + CT.format(F16) + "\n"
            body += f"  kernel.launch @g_unit_scales_lv[%t](%t, %info, %s2) : [index](index, tensor<{t}x4xi32>, {ST})\n"
            out.append(f"check.case public @{tag} {{\n{body}" + _ex("%s2", "%s1", ST) + _ex("%g2", "%g1", F16) + "  check.return\n}\n" + kdefs)
            if neg:
                out.append(f"check.case public @{tag}_negctl {{\n{body}" + _ex("%g2", "%gb", F16) + "  check.return\n}\n")
    return out


def gd512_pcomb_cases(llm_text, save, KS):
    """GD512_PCOMB: the parallel gd512_attention_combine vs the serial combine's formula (float64) on random partials:
    live tokens whose split counts are 1, 2, 17, 63/64 and the maximum, dead tokens in between (zero rows); a negative
    control expects one split fewer for every token."""
    if "// GD512_PCOMB (e2b_opt.py)" not in (llm_text or ""):
        return []
    S = _gd512_stride(llm_text)
    mf = re.search(r"func\.def inline @gd512w_split_count\([\s\S]*?%cfrom = index\.constant (\d+) : index", llm_text)
    wfrom = int(mf.group(1)) if mf else None
    mb = re.search(r"func\.def inline @gd512w_plan\([\s\S]*?%cb = index\.constant (\d+) : index", llm_text)
    bmin = int(mb.group(1)) if mb else 2

    def count(vis):
        if wfrom is not None and vis >= wfrom:
            nb = (vis + 15) // 16
            s0 = max(1, min(S, (nb + bmin - 1) // bmin))
            bps = (nb + s0 - 1) // s0
            return (nb + bps - 1) // bps
        return max(1, min(S, (vis + 31) // 32))
    rng = np.random.default_rng(5120)
    poss = [0, 40, None, 543, 2015, 2047, None, 4095, 4100, 32766, 131071, None]
    T = len(poss)
    info = np.zeros((T, 4), np.int32)
    for i, p in enumerate(poss):
        info[i] = (i, p if p is not None else 123456789, 1 if p is not None else 0, 0)
    m = (rng.standard_normal((T, 8, S)) * 3).astype(np.float32)
    lsum = rng.uniform(0.5, 5.0, (T, 8, S)).astype(np.float32)
    acc = rng.standard_normal((T, 8, S, 512)).astype(np.float32)
    ml = np.stack([m, lsum], -1)

    def ref(drop):
        out = np.zeros((T, 8 * 512), np.float32)
        for i, p in enumerate(poss):
            if p is None:
                continue
            n = max(1, count(p + 1) - drop)
            mm = m[i, :, :n].astype(np.float64)
            w = np.exp(mm - mm.max(-1, keepdims=True))
            o = (w[..., None] * acc[i, :, :n]).sum(1) / (w * lsum[i, :, :n]).sum(-1)[:, None]
            out[i] = o.reshape(-1)
        return out
    for nm, a in (("e2b_pc_info", info), ("e2b_pc_ml", ml.reshape(-1)), ("e2b_pc_acc", acc.reshape(-1)),
                  ("e2b_pc_e", ref(0)), ("e2b_pc_en", ref(1))):
        save(nm, a)
    TI, TM, TA, TO = f"tensor<{T}x4xi32>", f"tensor<{ml.size}xf32>", f"tensor<{acc.size}xf32>", f"tensor<{T}x4096xf32>"
    out = []
    for case, ef in (("e2b_gd512_pcomb", "e2b_pc_e"), ("e2b_gd512_pcomb_negcontrol", "e2b_pc_en")):
        # the expectation uses this build's gfx11 split plan (gd512w_split_count past GD512_WMMA_FROM); the gfx12 twin of the
        # combine keeps the serial kernel and its own plan, so the case runs on gfx11 only
        out.append(f"""check.case public @{case} {{
  // ktest: gfx11-only
  %t = check.literal value({T}) : index
  %sliding = check.literal value(0) : i32
  %info = check.file.read.npy path("e2b_pc_info{KS}.npy") : {TI}
  %ml = check.file.read.npy path("e2b_pc_ml{KS}.npy") : {TM}
  %acc = check.file.read.npy path("e2b_pc_acc{KS}.npy") : {TA}
  %g = check.generate.fill value(0.0) : {TO}
  %o = check.generate.fill value(99.0) : {TO}
  %e = check.file.read.npy path("{ef}{KS}.npy") : {TO}
  kernel.launch @gd512_attention_combine[%t](%t, %sliding, %info, %acc, %ml, %g, %o) : [index](index, i32, {TI}, {TA}, {TM}, {TO}, {TO})
  check.expect.close actual(%o) expected(%e) atol(1.0e-4) rtol(1.0e-3) nan(different) : {TO}
  check.return
}}
""")
    return out
