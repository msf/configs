"""minicpmv4_7 kernels vs NumPy: the stacked tiles, the block4 token order (patch embedding, bucketed positions), tile
attention (scalar and WMMA) with two runtime tile sizes, the ViT merger's mean residual and the row assembly with the
separator rows."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gen_vision as G, vk_common as V, ref_vit as R

d = os.environ.get("VISION_TEST_DIR", os.path.join(__import__("tempfile").gettempdir(), "loom_vision_tests")); os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(7); src = []; cases = []; seen = set()
def add(k):
    if k[0] not in seen:
        seen.add(k[0]); src.append(k[1])
    return k[0]

def order(oph, opw, sph, spw, ns):
    """(py, px, r, c, ph, pw) per token in the encoder's order (ref_vit.mcv_block4 per tile)."""
    out = []
    for k in range(1 + ns):
        ph, pw, r0 = (oph, opw, 0) if k == 0 else (sph, spw, oph + (k - 1) * sph)
        for r, c in R.mcv_block4(ph, pw):
            out.append((r0 + r, c, r, c, ph, pw))
    return np.array(out)

def geo(c, oph, opw, sph, spw, ns):
    return [c.lit(oph * opw), c.lit(opw), c.lit(oph), c.lit(sph * spw), c.lit(spw), c.lit(sph)]

for (oph, opw, sph, spw, ns) in [(8, 12, 12, 8, 3), (4, 8, 0, 0, 0)]:
    P, E = 14, 64
    tok = order(oph, opw, sph, spw, ns); T = len(tok)
    img_w = max(opw, spw) * P; img_h = (oph + ns * sph) * P
    pix = rng.standard_normal((img_h, img_w, 3)).astype(np.float32)
    for fmt in ("f32", "bf16"):
        w = rng.standard_normal((E, 3, P, P)).astype(np.float32) * 0.05; b = rng.standard_normal(E).astype(np.float32)
        wq = R.bf16(w) if fmt == "bf16" else w
        nm = add(G.mcv_patch_embed(P, E, fmt, bias=True))
        patches = np.stack([pix[py * P:(py + 1) * P, px * P:(px + 1) * P].transpose(2, 0, 1).reshape(-1) for py, px in tok[:, :2]])
        ref = patches @ wq.reshape(E, -1).T + b
        c = V.Case(f"t_{nm}_{ns}", d); tn = c.lit(T)
        wa = c.arr(w) if fmt == "f32" else c.arr(np.ascontiguousarray((R.bf16(w).view(np.uint32) >> 16).astype(np.uint16)).view(np.int8).reshape(-1))
        y = c.out((T, E))
        c.launch(nm, [tn], [tn] + geo(c, oph, opw, sph, spw, ns) + [c.lit(img_w), c.arr(pix.reshape(-1)), wa, c.arr(b), y])
        c.expect(y, ref, 1e-3, 1e-3); cases.append(c)
    # im2col (K 588 -> 640, zero padded; rows >= T zero with scales 0) and the padded f16 weight
    KP = 3 * P * P; KPP = -(-KP // 64) * 64; Tp = -(-T // 64) * 64 + 64
    nm = add(G.mcv_im2col(P, KPP)); c = V.Case(f"t_{nm}_{ns}", d)
    x16 = c.out((Tp, KPP), "f16"); scs = c.out((Tp, 2))
    c.launch(nm, [c.lit(Tp)], [c.lit(Tp), c.lit(T)] + geo(c, oph, opw, sph, spw, ns) + [c.lit(img_w), c.arr(pix.reshape(-1)), x16, scs])
    rx = np.zeros((Tp, KPP), np.float32); rx[:T, :KP] = patches; rs = np.zeros((Tp, 2), np.float32); rs[:T] = 1
    e16 = c.arr(rx.astype(np.float16)); c.lines.append(f"  check.expect.equal actual({x16[0]}) expected({e16[0]}) : {x16[1]}")
    c.expect(scs, rs, 0, 0); cases.append(c)
    nm = add(G.mcv_pad_weight(E, KP, KPP)); c = V.Case(f"t_{nm}_{ns}", d); wp = c.out((E, KPP), "f16")
    c.launch(nm, [c.lit(E)], [c.lit(E), c.arr(w), wp])
    rw = np.zeros((E, KPP), np.float32); rw[:, :KP] = w.reshape(E, KP)
    e16 = c.arr(rw.astype(np.float16)); c.lines.append(f"  check.expect.equal actual({wp[0]}) expected({e16[0]}) : {wp[1]}"); cases.append(c)
    # bucketed positions
    tab = rng.standard_normal((4900, E)).astype(np.float32); y0 = rng.standard_normal((T, E)).astype(np.float32)
    nm = add(G.mcv_pos(E))
    bidx = (70 * tok[:, 2]) // tok[:, 4] * 70 + (70 * tok[:, 3]) // tok[:, 5]
    c = V.Case(f"t_{nm}_{ns}", d); tn = c.lit(T); ya = c.arr(y0)
    c.launch(nm, [tn], [tn] + geo(c, oph, opw, sph, spw, ns) + [c.arr(tab), ya]); c.expect(ya, y0 + tab[bidx], 1e-5, 1e-5); cases.append(c)

def attn_ref(q, k, v, scale):
    s = q @ k.T * scale; s -= s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True); return p @ v
for tov, tsl, ns, D, NH in [(48, 80, 2, 72, 2), (144, 0, 0, 72, 2), (208, 112, 3, 64, 2)]:
    T = tov + ns * tsl; S = D * NH; scale = D ** -0.5
    q, k, v = (rng.standard_normal((T, S)).astype(np.float32) for _ in range(3))
    segs = [(0, tov)] + [(tov + i * tsl, tsl) for i in range(ns)]
    ref = np.zeros((T, S), np.float32)
    for b, n in segs:
        for h in range(NH):
            cs = slice(h * D, (h + 1) * D)
            ref[b:b + n, cs] = attn_ref(q[b:b + n, cs], k[b:b + n, cs], v[b:b + n, cs], scale)
    for wm in (False, True):
        nm = add(G.mcv_attention_wmma(D, NH, S, scale) if wm else G.mcv_attention(D, NH, S, scale))
        c = V.Case(f"t_{nm}_{T}", d); tn = c.lit(T); a1 = c.lit(tov); a2 = c.lit(tsl); o = c.out((T, S))
        c.launch(nm, [tn, a1, a2] if wm else [tn], [tn, a1, a2, c.arr(q), c.arr(k), c.arr(v), o])
        c.expect(o, ref, 2e-2 if wm else 1e-4, 2e-2 if wm else 1e-3); cases.append(c)

# the ViT merger's mean residual
E = 64; n = 24; x = rng.standard_normal((4 * n, E)).astype(np.float32); y0 = rng.standard_normal((n, E)).astype(np.float32)
nm = add(G.mcv_mean4_add(E)); c = V.Case(f"t_{nm}", d); tn = c.lit(n); ya = c.arr(y0)
c.launch(nm, [tn], [tn, c.arr(x), ya]); c.expect(ya, y0 + x.reshape(n, 4, E).sum(1) * 0.25, 1e-5, 1e-5); cases.append(c)

# the stacked tile image
ow, oh, sw, sh, gx, gy = 7, 5, 4, 6, 3, 2
ov = rng.integers(0, 255, (oh, ow, 3)).astype(np.uint8); rf = rng.integers(0, 255, (gy * sh, gx * sw, 3)).astype(np.uint8)
img_w = max(ow, sw); ref = np.zeros((oh + gx * gy * sh, img_w, 3), np.uint8); ref[:oh, :ow] = ov
for kk in range(gx * gy):
    ty, tx = divmod(kk, gx); ref[oh + kk * sh: oh + (kk + 1) * sh, :sw] = rf[ty * sh:(ty + 1) * sh, tx * sw:(tx + 1) * sw]
nm = add(G.mcv_stack()); c = V.Case(f"t_{nm}", d); nn = c.lit(ref.size); out = c.out((ref.size,), "i8")
c.launch(nm, [nn], [nn, c.lit(img_w), c.lit(ow), c.lit(oh), c.lit(sw), c.lit(sh), c.lit(gx), c.arr(ov.reshape(-1)), c.arr(rf.reshape(-1)), out])
e = c.arr(ref.reshape(-1)); c.lines.append(f"  check.expect.equal actual({out[0]}) expected({e[0]}) : {out[1]}"); cases.append(c)

# row assembly with the separator rows
C = 64; sep = rng.standard_normal((4, C)).astype(np.float32)
for mov, msl, gx, gy in [(6, 4, 2, 2), (5, 3, 3, 1), (9, 0, 0, 0), (4, 2, 1, 3)]:
    ns = gx * gy; tiles = [rng.standard_normal((mov, C)).astype(np.float32)] + [rng.standard_normal((msl, C)).astype(np.float32) for _ in range(ns)]
    suf = R.mcv_suffixes(gx, gy)
    ref = np.concatenate([np.concatenate([t] + [sep[j][None] for j in R.MCV_SEPS[s]], 0) for t, s in zip(tiles, suf)], 0)
    rows = ref.shape[0]; nm = add(G.mcv_assemble(C)); c = V.Case(f"t_{nm}_{mov}_{msl}_{gx}x{gy}", d)
    rn = c.lit(rows); y = c.out((rows, C))
    c.launch(nm, [rn], [rn, c.lit(mov), c.lit(msl), c.lit(gx), c.lit(ns), c.arr(np.concatenate(tiles, 0)), c.arr(sep), y])
    c.expect(y, ref, 0, 0); cases.append(c)
V.run("\n".join(src), cases, d)
