"""The BF16-native encoder kernels (choice vision.bf16, gen_vbf16) against numpy: norm_bf16 into bgemm (bias, f32 out),
the fused q|k|v bgemm (three weights, f16 out, q scaled), the FFN pair (GELU into BF16 rows with zero-padded columns, then
the residual add with K past KW zero) on 64 / 128 / 256-row tiles, and the tile flash attention (overview + slices,
partial blocks) read back through an identity bgemm. BF16 inputs travel as raw bytes; references round where the kernels do."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gen_vbf16 as B, vk_common as V
import ref_vit as R

d = os.environ.get("VISION_TEST_DIR", os.path.join(tempfile.gettempdir(), "loom_vision_tests")); os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(11); src = []; cases = []; have = set()

def k(t):
    if t[0] not in have:
        have.add(t[0]); src.append(t[1])
    return t[0]

def raw(x):   # bf16 bytes of an f32 array (round to nearest even), flat int8
    return (R.bf16(x).view(np.uint32) >> 16).astype(np.uint16).view(np.int8).reshape(-1)

def gelu_tanh(a): return a / (1 + np.exp(-1.5957691216057308 * (a + 0.044715 * a ** 3)))

def tol(ref, rel=1e-2):
    return float(rel * np.abs(ref).max() / 4)

# 1. LayerNorm into BF16 rows, then bgemm bias (f32 out)
for BM, M in ((128, 256), (256, 256), (64, 128)):
    E = 1152
    x = (rng.standard_normal((M, E)) * 3 + 1).astype(np.float32); x[:, :5] *= 200
    w = (rng.standard_normal(E) * 0.5 + 1).astype(np.float32); b = (rng.standard_normal(E) * 0.1).astype(np.float32)
    mu = x.mean(1, keepdims=True); var = ((x - mu) ** 2).mean(1, keepdims=True)
    xn = R.bf16((x - mu) / np.sqrt(var + 1e-6) * w + b)
    W = (rng.standard_normal((E, E)) * 0.03).astype(np.float32); bias = (rng.standard_normal(E) * 0.5).astype(np.float32)
    ref = xn @ R.bf16(W).T + bias
    nk = k(B.norm_bf16(E, 1e-6)); gk = k(B.bgemm(E, E, "bias", BM))
    c = V.Case(f"t_{gk}_ln_{M}", d); m = c.lit(M); n = c.lit(E)
    xb = c.out((M, E), "f16"); y = c.out((M, E))
    c.launch(nk, [m], [m, c.arr(x), c.arr(w), c.arr(b), xb]); c.launch(gk, [m, n], [m, xb, c.arr(raw(W)), c.arr(bias), y])
    c.expect(y, ref, tol(ref, 4e-3), 4e-3); cases.append(c)

# 2. fused q|k|v: three weights, f16 out, q columns scaled
E, M, sc = 1152, 256, 72 ** -0.5
for BM in (256, 128):
    x = (rng.standard_normal((M, E))).astype(np.float32)
    Ws = [(rng.standard_normal((E, E)) * 0.03).astype(np.float32) for _ in range(3)]; bs = [(rng.standard_normal(E) * 0.3).astype(np.float32) for _ in range(3)]
    ref = np.concatenate([(R.bf16(x) @ R.bf16(Ws[i]).T + bs[i]) * (sc if i == 0 else 1.0) for i in range(3)], 1)
    gk = k(B.bgemm(E, E, "bias", BM, "f16", nw=3, qscale=sc))
    c = V.Case(f"t_{gk}", d); m = c.lit(M); n = c.lit(3 * E); y = c.out((M, 3 * E), "f16")
    c.launch(gk, [m, n], [m, c.arr(raw(x))] + [c.arr(raw(w)) for w in Ws] + [c.arr(b) for b in bs] + [y])
    c.expect(y, R.f16(ref), tol(ref, 4e-3), 4e-3); cases.append(c)

# 3. FFN: up (GELU, BF16 out, N 4304 padded to 4352 with exact zeros) then down (K 4352, KW 4304) added into h
E, FF, FP = 1152, 4304, 4352
for BMu, BMd, M in ((256, 128, 256), (128, 64, 128), (256, 256, 256)):
    x = (rng.standard_normal((M, E))).astype(np.float32)
    Wu = (rng.standard_normal((FF, E)) * 0.03).astype(np.float32); bu = (rng.standard_normal(FF) * 0.3).astype(np.float32)
    Wd = (rng.standard_normal((E, FF)) * 0.02).astype(np.float32); bd = (rng.standard_normal(E) * 0.3).astype(np.float32)
    h0 = (rng.standard_normal((M, E)) * 2).astype(np.float32)
    f = R.bf16(gelu_tanh(R.bf16(x) @ R.bf16(Wu).T + bu))
    ref = h0 + f @ R.bf16(Wd).T + bd
    uk = k(B.bgemm(E, FF, "bias_gelu_tanh", BMu, "bf16", NP=FP)); dk = k(B.bgemm(FP, E, "bias_acc", BMd, KW=FF))
    c = V.Case(f"t_ffn_{uk}_{dk}", d); m = c.lit(M); nu = c.lit(FP); ne = c.lit(E)
    fb = c.out((M, FP), "f16"); h = c.arr(h0)
    c.launch(uk, [m, nu], [m, c.arr(raw(x)), c.arr(raw(Wu)), c.arr(bu), fb]); c.launch(dk, [m, ne], [m, fb, c.arr(raw(Wd)), c.arr(bd), h])
    c.expect(h, ref, tol(ref - h0, 2e-2), 1e-2); cases.append(c)

# 3b. the ViT merger's downsample MLP: LayerNorm over 4E into BF16, up 4E -> 17216 (padded 17280), down into f32 (no add)
E4, DF, DP = 4608, 17216, 17280; M = 128
x = (rng.standard_normal((M, E4)) * 2).astype(np.float32)
w = (rng.standard_normal(E4) * 0.5 + 1).astype(np.float32); b = (rng.standard_normal(E4) * 0.1).astype(np.float32)
mu = x.mean(1, keepdims=True); var = ((x - mu) ** 2).mean(1, keepdims=True)
xn = R.bf16((x - mu) / np.sqrt(var + 1e-6) * w + b)
Wu = (rng.standard_normal((DF, E4)) * 0.015).astype(np.float32); bu = (rng.standard_normal(DF) * 0.3).astype(np.float32)
Wd = (rng.standard_normal((1152, DF)) * 0.01).astype(np.float32); bd = (rng.standard_normal(1152) * 0.3).astype(np.float32)
f = R.bf16(gelu_tanh(xn @ R.bf16(Wu).T + bu))
ref = f @ R.bf16(Wd).T + bd
nk = k(B.norm_bf16(E4, 1e-6)); uk = k(B.bgemm(E4, DF, "bias_gelu_tanh", 128, "bf16", NP=DP)); dk = k(B.bgemm(DP, 1152, "bias", 128, KW=DF))
c = V.Case(f"t_ds_{uk}_{dk}", d); m = c.lit(M); nu = c.lit(DP); ne = c.lit(1152)
xb = c.out((M, E4), "f16"); fb = c.out((M, DP), "f16"); y = c.out((M, 1152))
c.launch(nk, [m], [m, c.arr(x), c.arr(w), c.arr(b), xb])
c.launch(uk, [m, nu], [m, xb, c.arr(raw(Wu)), c.arr(bu), fb]); c.launch(dk, [m, ne], [m, fb, c.arr(raw(Wd)), c.arr(bd), y])
c.expect(y, ref, tol(ref, 2e-2), 1e-2); cases.append(c)

# 4. tile flash attention: overview tov tokens + ns slices of tsl, q pre-scaled; o read back through an identity bgemm
D, NH = 72, 16; E = D * NH; S = 3 * E
def fa_ref(qkv, tov, tsl, T):
    o = np.zeros((T, E), np.float32)
    segs = [(0, tov)] + [(tov + i * tsl, tsl) for i in range((T - tov) // tsl)]
    for s0, n in segs:
        for h in range(NH):
            q = qkv[s0:s0 + n, h * D:(h + 1) * D]; kk = qkv[s0:s0 + n, E + h * D:E + (h + 1) * D]; v = qkv[s0:s0 + n, 2 * E + h * D:2 * E + (h + 1) * D]
            s = q @ kk.T; s -= s.max(1, keepdims=True); p = np.exp(s); p /= p.sum(1, keepdims=True)
            o[s0:s0 + n, h * D:(h + 1) * D] = p @ v
    return o
I = np.eye(E, dtype=np.float32); zb = np.zeros(E, np.float32)
for QW, KB, tov, tsl, ns in ((128, 64, 200, 150, 2), (64, 32, 63, 70, 3), (128, 32, 1008, 1120, 1), (64, 64, 252, 280, 2)):
    T = tov + ns * tsl; Tp = -(-T // 128) * 128
    qkv = (rng.standard_normal((T, S)) * 1.5).astype(np.float32); qkv[:, :E] *= 72 ** -0.5 * 2
    qkv = R.f16(qkv)
    ref = R.bf16(fa_ref(qkv, tov, tsl, T)); full = np.zeros((Tp, E), np.float32); full[:T] = ref
    fk = k(B.fa(D, NH, S, QW=QW, KB=KB)); ik = k(B.bgemm(E, E, "bias", 128))
    c = V.Case(f"t_{fk}_{tov}_{tsl}_{ns}", d); t = c.lit(T); a = c.lit(tov); bsl = c.lit(tsl); mp = c.lit(Tp); n = c.lit(E)
    ob = c.out((Tp, E), "f16"); y = c.out((Tp, E))
    c.launch(fk, [t, a, bsl], [t, a, bsl, c.arr(qkv.astype(np.float16)), ob]); c.launch(ik, [mp, n], [mp, ob, c.arr(raw(I)), c.arr(zb), y])
    c.expect(y, full, 2e-2, 2e-2); cases.append(c)
ok = V.run("\n".join(src), cases, d)
sys.exit(0 if ok else 1)
