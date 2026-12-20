"""Whole-encoder test: plan -> check.case with real mmproj weights; compares to ref_vit. usage: test_encoder.py MMPROJ H W [atol]
A safetensors checkpoint instead of an mmproj: test_encoder.py [--nowrite] LLM_CONFIG.json CHECKPOINT.safetensors H W [atol] (the config's vision block,
inspect_safetensors.py): the weights are the checkpoint's own bytes (bf16 matrices, the f32 prepared copies of the small tensors)."""
import sys, os, json, numpy as np, gguf, re
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import encoder as EN, vk_common as V, ref_vit as R
NOWRITE_ARG = "--nowrite" in sys.argv
if NOWRITE_ARG:
    sys.argv.remove("--nowrite")
ST = sys.argv[1].endswith(".json")   # a safetensors checkpoint (see above)
if ST:
    import st_load
    vis = json.load(open(sys.argv[1]))["vision"]; sys.argv[1:3] = [sys.argv[2]]
path, H, Wd = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
c = EN.config_st(vis) if ST else EN.config(path); p = EN.build(c); P = c["patch"]
ANY = c["family"] in (EN.GRANITE, EN.MINICPM)   # tiles: H x W is the source image; the encoder sees its stacked tiles
MCV = c["family"] == EN.MINICPM
d = os.environ.get("VISION_TEST_DIR", os.path.join(__import__("tempfile").gettempdir(), "loom_vision_tests")) + "/encoder"; os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(5)
# smooth synthetic image (u8)
yy, xx = np.mgrid[0:H, 0:Wd]; img = np.stack([(127 + 120 * np.sin(xx / 7.0)), (127 + 120 * np.cos(yy / 5.0)), ((xx + yy) % 256)], -1).astype(np.uint8)
if MCV:   # llava-uhd: the overview, then the slices, stacked vertically (left-aligned) in one image
    import preprocess as PP
    plan = PP.mcv_plan(Wd, H, c["tile"], c["align"], c["max_slices"]); tiles = PP.mcv_preprocess(img, plan)
    iw = max(t.shape[1] for t in tiles); img = np.zeros((sum(t.shape[0] for t in tiles), iw, 3), np.uint8); y0 = 0
    for t in tiles:
        img[y0:y0 + t.shape[0], :t.shape[1]] = t; y0 += t.shape[0]
    H, Wd = img.shape[:2]
elif ANY:
    import preprocess as PP
    geo = PP.anyres_geometry(Wd, H, c["pinpoints"], c["tile"], c["out_side"]); img = PP.anyres_preprocess(img, c["pinpoints"], c["tile"]); H, Wd = img.shape[:2]
gh, gw = H // P, Wd // P; T = gh * gw; M = T // c["merge"] ** 2
vals = dict(T=T, Tp=-(-T // 256) * 256, M=M, Mp=-(-M // 64) * 64, gw=gw, gh=gh, img_w=Wd, n_pix=H * Wd * 3, NH=c["NH"])
OUT, ROWS = "out", M
if MCV:
    (ow, oh), (gx, gy), (sw, sh) = plan["ov"], plan["grid"], plan["slice"]; ns = gx * gy
    tov, tsl = (ow // P) * (oh // P), (sw // P) * (sh // P); T = tov + ns * tsl; M = T // 16; T1 = T // 4
    OUT, ROWS = "final", PP.mcv_rows(plan, c["align"])
    vals.update(T=T, Tp=-(-T // 256) * 256, M=M, Mp=-(-M // 64) * 64, T1=T1, T1p=-(-T1 // 64) * 64, T1q=-(-T1 // 128) * 128, tov=tov, tsl=tsl, tov1=tov // 4,
                tsl1=tsl // 4, opw=ow // P, oph=oh // P, spw=sw // P, sph=sh // P, gx=gx, ns=ns, mov=tov // 16, msl=tsl // 16, R=ROWS, gw=1)
elif ANY:
    OUT, ROWS = "final", geo["rows"]
    vals.update(R=geo["rows"], gx=geo["grid"][0], uw=geo["unpad"][0], uox=geo["unpad"][2], uoy=geo["unpad"][3])
def ev(expr):
    return int(eval(expr, {}, dict(vals)))
raw = st_load.raw_weights([path], vis) if ST else {t.name: np.array(t.data).reshape(-1).view(np.int8) for t in gguf.GGUFReader(path).tensors}
cs = V.Case("t_encoder_" + c["family"].replace("-", "_"), d)
bufs = {n: cs.out((sz,), "f16" if n == "x16" else "f32") for n, sz in EN.buffers(c, T, M).items()}
bufs["pix"] = cs.arr(img.reshape(-1)); bufs["pixf"] = cs.out((H * Wd * 3,))
if ANY:
    bufs["final"] = cs.out((ROWS * c["out_row"],))
wts = {}; lits = {}
def arg(a):
    kind, n = a
    if kind == "B": return bufs[n]
    if kind == "W":
        if n not in wts: wts[n] = cs.arr(np.ascontiguousarray(raw[n]))
        return wts[n]
    v = ev(n)
    if v not in lits: lits[v] = cs.lit(v)
    return lits[v]
for kern, grid, args in p.ops:
    cs.launch(kern, [arg(g) for g in grid], [arg(a) for a in args])
pre = img.astype(np.float32) / 255.0
W_, KV = st_load.load([path], vis) if ST else R.load(path)
if MCV:
    ref = R.minicpmv4_7(W_, KV, [t.astype(np.float32) / 255.0 for t in tiles], suffixes=R.mcv_suffixes(gx, gy)).astype(np.float32)
elif ANY:
    ref = R.granite4_vision(W_, KV, pre, grid=geo["grid"], unpad=geo["unpad"]).astype(np.float32)
else:
    ref = {"gemma4v": R.gemma4v, "muse-glimmer": R.muse_glimmer}.get(c["family"], R.qwen_vl)(W_, KV, pre).astype(np.float32)
np.save(os.path.join(d, "ref.npy"), ref)
atol = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
RTOL = sys.argv[5] if len(sys.argv) > 5 else "5.0e-2"
print("kernels:", len(p.kernels), "launches:", len(p.ops), "T", T, "M", M, "ref |max|", np.abs(ref).max())
# expectation over the full padded buffer: rows >= M are never written (buffers start at 0), so expect zeros there
full = np.zeros(ROWS * c["out_row"] if ANY else EN.buffers(c, T, M)["out"], np.float32); full[: ROWS * c["out_row"]] = ref.reshape(-1)
ea = cs.arr(full)
NOWRITE = NOWRITE_ARG   # --nowrite: judge by tolerance levels only (no output file: the SDK's loom-test may not execute check.file.write.npy)
if not NOWRITE:
    cs.lines.append(f'  check.file.write.npy value({bufs[OUT][0]}) path("got.npy") mode(always) : {bufs[OUT][1]}')
    cs.lines.append(f"  check.expect.approximate actual({bufs[OUT][0]}) expected({ea[0]}) atol({atol:e}) rtol({RTOL}) nan(different) : {bufs[OUT][1]}, {ea[1]}")
else:   # the case fails when any element is outside atol + rtol |ref|; three levels say how far the output is from the reference (a layout or weight bug is far off at every level)
    for lvl_atol, lvl_rtol in ((1.0, 3.0e-2), (0.25, 2.0e-2), (4.0, 1.0e-1)):
        cs.lines.append(f"  check.expect.approximate actual({bufs[OUT][0]}) expected({ea[0]}) atol({lvl_atol:e}) rtol({lvl_rtol:e}) nan(different) : {bufs[OUT][1]}, {ea[1]}")
ok = V.run("\n".join(p.kernels.values()), [cs], d)
if NOWRITE:
    print("ENCODER", "PASS" if ok else "FAIL", f"{H}x{Wd}: |got - ref| <= 1.0 + 0.03 |ref| for all {ROWS * c['out_row']} outputs (ref |max| {np.abs(ref).max():.1f}, mean |x| {np.abs(ref).mean():.3f})" if ok else "(see the failures above: levels 1.0/3%, 0.25/2%, 4.0/10%)")
    sys.exit(0 if ok else 1)

got = np.load(os.path.join(d, "got.npy"))[: ROWS * c["out_row"]].reshape(ROWS, c["out_row"])
err = np.abs(got - ref); rel = err / (np.abs(ref) + 1e-3)
print("max abs err", err.max(), "mean abs err", err.mean(), "ref mean |x|", np.abs(ref).mean(), "frac(err>0.1)", (err > 0.1).mean(),
      # per row and per output slice (main projection, then each deepstack projection)
      "row-cos min", min(float(np.dot(g, r) / np.linalg.norm(g) / np.linalg.norm(r)) for i in range(ROWS)
                         for g, r in zip(np.split(got[i], c["out_row"] // c["out"]), np.split(ref[i], c["out_row"] // c["out"]))))
