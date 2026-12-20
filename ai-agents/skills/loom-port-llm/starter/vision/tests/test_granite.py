"""granite4_vision kernels vs NumPy: block-diagonal (segment) attention, per-tile positions, the QFormer gathers (window
order, 2x2 mean, strided pick), the window -> raster placement, the anyres tile stack and the final row assembly."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gen_vision as G, vk_common as V, ref_vit as R, preprocess as PP
d = os.environ.get("VISION_TEST_DIR", os.path.join(__import__("tempfile").gettempdir(), "loom_vision_tests")); os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(11); src = {}; cases = []
def add(made):
    src[made[0]] = made[1]; return made[0]

def attn_seg(q, k, v, D, NH, qs, ks):
    out = np.empty((q.shape[0], D * NH), np.float32)
    for s in range(q.shape[0] // qs):
        for h in range(NH):
            Q = q[s * qs:(s + 1) * qs, h * D:(h + 1) * D]; K = k[s * ks:(s + 1) * ks, h * D:(h + 1) * D]; Vv = v[s * ks:(s + 1) * ks, h * D:(h + 1) * D]
            sc = Q @ K.T / math.sqrt(D); sc -= sc.max(-1, keepdims=True); p = np.exp(sc); p /= p.sum(-1, keepdims=True)
            out[s * qs:(s + 1) * qs, h * D:(h + 1) * D] = p @ Vv
    return out
# SigLIP per-tile attention (head 72: 8-wide chunks) and the QFormer's self (16 x 16) / cross (16 x 64) attention
for D, NH, qs, ks, nseg in [(72, 16, 100, 100, 3), (64, 18, 16, 16, 5), (64, 18, 16, 64, 5)]:
    nm = add(G.attention(D, NH, D * NH, 0, 0, 0, D ** -0.5, qseg=qs, kseg=ks)); E = D * NH
    q = rng.standard_normal((qs * nseg, E)).astype(np.float32); k = rng.standard_normal((ks * nseg, E)).astype(np.float32); v = rng.standard_normal((ks * nseg, E)).astype(np.float32)
    c = V.Case(f"t_{nm}", d); tn = c.lit(qs * nseg); g = c.lit(24); o = c.out((qs * nseg, E))
    c.launch(nm, [tn], [tn, g, c.arr(q), c.arr(k), c.arr(v), o]); c.expect(o, attn_seg(q, k, v, D, NH, qs, ks), 1e-4, 1e-3); cases.append(c)
# the workgroup-memory variant for long segments (the SigLIP tiles), and its WMMA twin (f16 operands: looser tolerance)
for wm, D, NH, qs, nseg in [(0, 72, 16, 128, 3), (0, 64, 4, 64, 2), (1, 72, 16, 128, 3), (1, 64, 4, 64, 2), (1, 72, 2, 576, 2)]:
    nm = add((G.attention_seg_wmma if wm else G.attention_seg_lds)(D, NH, D * NH, D ** -0.5, qs, qs)); E = D * NH
    q, k, v = (rng.standard_normal((qs * nseg, E)).astype(np.float32) for _ in range(3))
    c = V.Case(f"t_{nm}", d); tn = c.lit(qs * nseg); g = c.lit(24); o = c.out((qs * nseg, E))
    c.launch(nm, [tn], [tn, g, c.arr(q), c.arr(k), c.arr(v), o]); c.expect(o, attn_seg(q, k, v, D, NH, qs, qs), *((2e-2, 2e-2) if wm else (1e-4, 1e-3))); cases.append(c)
E = 96
# per-tile positions
nm = add(G.pos_tile(E, 36)); n = 36 * 3 + 0
h = rng.standard_normal((n, E)).astype(np.float32); tab = rng.standard_normal((36, E)).astype(np.float32)
c = V.Case(f"t_{nm}", d); tn = c.lit(n); ha = c.arr(h); c.launch(nm, [tn], [tn, c.arr(tab), ha]); c.expect(ha, h + tab[np.arange(n) % 36], 1e-6, 1e-6); cases.append(c)
# QFormer gathers on 3 tiles of a 12 x 12 grid: keys (4 x 4 windows of the grid), queries (2 x 2 windows after the downsample)
side, tiles = 12, 3; x = rng.standard_normal((tiles * side * side, E)).astype(np.float32); xt = x.reshape(tiles, side, side, E)
for win, mode in [(4, "copy"), (2, "avg"), (2, "pick0"), (2, "pick1"), (2, "pick2"), (2, "pick3")]:
    nm = add(G.qf_gather(E, side, win, mode))
    if mode == "copy": dd = xt
    elif mode == "avg": dd = xt.reshape(tiles, side // 2, 2, side // 2, 2, E).mean((2, 4))
    else: kk = int(mode[4:]); dd = xt[:, (kk >> 1) & 1::2, kk & 1::2]
    s2 = dd.shape[1]; tab = rng.standard_normal((win * win, E)).astype(np.float32)
    ref = (dd.reshape(tiles, s2 * s2, E)[:, R.win_index(s2, win)].reshape(tiles, -1, win * win, E) + tab).reshape(-1, E)
    c = V.Case(f"t_{nm}", d); rn = c.lit(ref.shape[0]); y = c.out(ref.shape)
    c.launch(nm, [rn], [rn, c.arr(x), c.arr(tab), y]); c.expect(y, ref, 1e-5, 1e-5); cases.append(c)
# window order -> raster, into a slice of wider rows
N, NT, off, side, win = 64, 256, 128, 12, 4
nm = add(G.place_perm(N, NT, off, side, win)); x = rng.standard_normal((tiles * side * side, N)).astype(np.float32)
ref = np.zeros((tiles * side * side, NT), np.float32); inv = R.win_index(side, win)
for t in range(tiles): ref[t * side * side + inv, off:off + N] = x[t * side * side:(t + 1) * side * side]
c = V.Case(f"t_{nm}", d); rn = c.lit(x.shape[0]); y = c.out(ref.shape); c.launch(nm, [rn], [rn, c.arr(x), y]); c.expect(y, ref, 0, 0); cases.append(c)
# anyres tile stack: overview + a 3 x 2 grid, content 70 x 41 centred at (offx, offy) in the 3*S x 2*S canvas
S, gx, gy, cw, ch = 32, 3, 2, 70, 41; offx, offy = (gx * S - cw) // 2, (gy * S - ch) // 2
nm = add(G.tile_stack(S)); ov = rng.integers(0, 256, (S, S, 3)).astype(np.uint8); rf = rng.integers(0, 256, (ch, cw, 3)).astype(np.uint8)
canvas = np.zeros((gy * S, gx * S, 3), np.uint8); canvas[offy:offy + ch, offx:offx + cw] = rf
ref = np.concatenate([ov] + [canvas[ty * S:(ty + 1) * S, tx * S:(tx + 1) * S] for ty in range(gy) for tx in range(gx)], 0).reshape(-1)
c = V.Case(f"t_{nm}", d); nn = c.lit(ref.size); y = c.out((ref.size,), "i8")
c.launch(nm, [nn], [nn, c.lit(gx), c.lit(cw), c.lit(ch), c.lit(offx), c.lit(offy), c.arr(ov.reshape(-1)), c.arr(rf.reshape(-1)), y])
c.lines.append(f"  check.expect.equal actual({y[0]}) expected({c.arr(ref.view(np.int8))[0]}) : {y[1]}"); cases.append(c)
# final rows: overview (OS^2), then uh unpadded grid rows of uw tokens + a newline row; 1 + 3 x 2 tiles of OS x OS rows
OS, C, NL, gx, gy, uw, uh, ox, oy = 4, 64, 16, 3, 2, 10, 6, 1, 1
nm = add(G.anyres_assemble(C, NL, OS)); src_rows = rng.standard_normal(((1 + gx * gy) * OS * OS, C)).astype(np.float32); nl = rng.standard_normal(NL).astype(np.float32)
g = src_rows[OS * OS:].reshape(gy, gx, OS, OS, C).transpose(0, 2, 1, 3, 4).reshape(gy * OS, gx * OS, C)[oy:oy + uh, ox:ox + uw]
ref = np.concatenate([src_rows[:OS * OS], np.concatenate([g, np.broadcast_to(np.tile(nl, C // NL), (uh, 1, C))], 1).reshape(-1, C)], 0)
c = V.Case(f"t_{nm}", d); rn = c.lit(ref.shape[0]); y = c.out(ref.shape)
c.launch(nm, [rn], [rn, c.lit(gx), c.lit(uw), c.lit(ox), c.lit(oy), c.arr(src_rows), c.arr(nl), y]); c.expect(y, ref, 0, 0); cases.append(c)
# QFormer LayerNorm (eps 1e-12) next to the encoder's (1e-6): distinct kernels
nm = add(G.norm(1152, "ln", 1e-12, "_qf")); x = (rng.standard_normal((9, 1152)) * 3 + 1).astype(np.float32); w = rng.standard_normal(1152).astype(np.float32); b = rng.standard_normal(1152).astype(np.float32)
c = V.Case(f"t_{nm}", d); rn = c.lit(9); y = c.out((9, 1152)); c.launch(nm, [rn], [rn, c.arr(x), c.arr(w), c.arr(b), y]); c.expect(y, R.ln(x, w, b, 1e-12), 1e-4, 1e-4); cases.append(c)
sys.exit(0 if V.run("\n".join(src.values()), cases, d) else 1)
