"""The fused encoder kernels (choice vision.fuse) against numpy: norm_scale (LayerNorm into the row-scaled F16 operand),
row_scale_vec, and gemm_epi's epilogues (bias, GELU tanh / erf, residual add) on the 64 x 64 and 128 x 128 tiles, with
the zero-padded FFN edges (N < NP: exact zero columns; KW < K: clamped weight columns against zero activations)."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gen_vision as G, vk_common as V
import ref_vit as R

d = os.environ.get("VISION_TEST_DIR", os.path.join(tempfile.gettempdir(), "loom_vision_tests")); os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(7); src = []; cases = []; have = set()

def k(t):
    if t[0] not in have:
        have.add(t[0]); src.append(t[1])
    return t[0]

def scale_ref(y):   # row_scale.loom: power-of-two scale from the row's max |y| (exponent - 13, clamped to [0, 100])
    m = np.abs(y).max(1).astype(np.float32)
    e = np.clip(((m.view(np.uint32) >> 23) & 255).astype(np.int64) - 127 - 13, 0, 100)
    s = (2.0 ** -e).astype(np.float32); return s, (2.0 ** e).astype(np.float32)

def gelu_tanh(a): return a / (1 + np.exp(-1.5957691216057308 * (a + 0.044715 * a ** 3)))
def gelu_erf(a):
    import math
    return 0.5 * a * (1 + np.vectorize(math.erf)(a / math.sqrt(2)))

# norm_scale vs LayerNorm + row scale; row_scale_vec vs the scale
for W, M in ((1152, 128), (4608, 64)):
    x = (rng.standard_normal((M, W)) * 3 + 1).astype(np.float32); x[:, :7] *= 300
    w = (rng.standard_normal(W) * 0.5 + 1).astype(np.float32); b = (rng.standard_normal(W) * 0.1).astype(np.float32)
    mu = x.mean(1, keepdims=True); var = ((x - mu) ** 2).mean(1, keepdims=True)
    y = (x - mu) / np.sqrt(var + 1e-6) * w + b; s, inv = scale_ref(y)
    c = V.Case(f"t_norm_scale_{W}", d); m = c.lit(M)
    sc = c.out((M, 2)); x16 = c.out((M, W), "f16")
    c.launch(k(G.norm_scale(W, 1e-6)), [m], [m, c.arr(x), c.arr(w), c.arr(b), sc, x16])
    c.expect(sc, np.stack([s, inv], 1), 0, 0); c.expect(x16, (y * s[:, None]).astype(np.float16).astype(np.float32), 2e-2, 2e-3); cases.append(c)
for K, M in ((1152, 64), (4352, 64)):
    x = (rng.standard_normal((M, K)) * 50).astype(np.float32); s, inv = scale_ref(x)
    c = V.Case(f"t_row_scale_v8_{K}", d); m = c.lit(M); kk = c.lit(K)
    sc = c.out((M, 2)); x16 = c.out((M, K), "f16")
    c.launch(k(G.row_scale_vec(K)), [m], [m, kk, c.arr(x), sc, x16])
    c.expect(sc, np.stack([s, inv], 1), 0, 0); c.expect(x16, (x * s[:, None]).astype(np.float16).astype(np.float32), 0, 0); cases.append(c)

# gemm_epi: (fmt, rows_tile, M, K, KW, N, NP, epi, TN)
rs = k(G.row_scale())
for fmt, rt, M, K, KW, N, NP, epi, TN in [
        ("bf16", 64, 128, 1152, 1152, 1152, 1152, "bias", 128),
        ("bf16", 128, 256, 1152, 1152, 1152, 1152, "bias_acc", 128),
        ("bf16", 64, 64, 1152, 1152, 4304, 4352, "bias_gelu_tanh", 128),
        ("bf16", 128, 128, 1152, 1152, 4304, 4352, "bias_gelu_tanh", 128),
        ("bf16", 64, 64, 4352, 4304, 1152, 1152, "bias_acc", 128),
        ("bf16", 128, 128, 4352, 4304, 1152, 1152, "bias_acc", 128),
        ("bf16", 64, 64, 4608, 4608, 1024, 1024, "bias_gelu_erf", 128),
        ("bf16", 128, 128, 1152, 1152, 1344, 1344, "bias_gelu_tanh", 64),
        ("f16", 64, 64, 1152, 1152, 1152, 1152, "bias_gelu_tanh", 128)]:
    x = (rng.standard_normal((M, K)) * 2).astype(np.float32); x[:, KW:] = 0; x[M - 5:] = 0
    w = (rng.standard_normal((N, KW)) * 0.05).astype(np.float32); bias = (rng.standard_normal(N) * 0.5).astype(np.float32)
    if fmt == "bf16": wf = R.bf16(w); raw = (wf.view(np.uint32) >> 16).astype(np.uint16).view(np.int8)
    else: wb = w.astype(np.float16); wf = wb.astype(np.float32); raw = wb.view(np.int8)
    acc = x[:, :KW] @ wf.T + bias
    old = (rng.standard_normal((M, NP)) * 3).astype(np.float32)
    ref = {"bias": acc, "bias_acc": None, "bias_gelu_tanh": gelu_tanh(acc), "bias_gelu_erf": gelu_erf(acc)}[epi]
    if epi == "bias_acc":
        ref = old[:, :N] + acc
    full = np.zeros((M, NP), np.float32) if epi != "bias_acc" else old.copy()
    full[:, :N] = ref
    nm = k(G.gemm_epi(fmt, K, N, epi, rt, KW=KW if KW != K else None, NP=NP if NP != N else None, TN=TN))
    c = V.Case(f"t_{nm}", d); m = c.lit(M); kk = c.lit(K); n = c.lit(NP)
    sc = c.out((M, 2)); x16 = c.out((M, K), "f16")
    y = c.arr(old) if epi == "bias_acc" else c.out((M, NP))
    c.launch(rs, [m], [m, kk, c.arr(x), sc, x16]); c.launch(nm, [m, n], [m, kk, n, x16, sc, c.arr(raw.reshape(-1)), c.arr(bias), y])
    c.expect(y, full, 2e-2 * np.abs(ref).max() / 10, 2e-2); cases.append(c)
ok = V.run("\n".join(src), cases, d)
sys.exit(0 if ok else 1)
