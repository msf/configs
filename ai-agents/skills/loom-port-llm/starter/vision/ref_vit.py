"""NumPy reference ViT encoders for GGUF mmproj files (development aid; checked against llama-mtmd-debug).
usage: ref_vit.py MMPROJ.gguf rainbow|gray N   -> prints projected sum/edges"""
import sys, math, numpy as np, gguf

def load(path):
    r = gguf.GGUFReader(path); W = {}; KV = {}
    for t in r.tensors:
        a = np.array(t.data)
        if t.tensor_type.name == "BF16":
            a = (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        W[t.name] = a.astype(np.float32).reshape([int(x) for x in reversed(t.shape)]) if a.ndim == 1 or True else a
    for k, f in r.fields.items():
        if not k.startswith("clip."): continue
        try:
            KV[k] = bytes(f.parts[f.data[0]]).decode() if f.types[0] == gguf.GGUFValueType.STRING else (
                f.parts[f.data[0]].tolist()[0] if len(f.data) == 1 else [f.parts[i].tolist()[0] for i in f.data])
        except Exception: pass
    return W, KV

TRACE = {}
ROUND_ACT = None   # e.g. bf16 rounding of matmul inputs, to mimic llama.cpp's GPU matmuls
def bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)
def f16(x): return x.astype(np.float16).astype(np.float32)
def tr(name, x):
    TRACE[name] = x
    return x

def rms(x, w=None, eps=1e-6):
    y = x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + eps).astype(np.float32)
    return y * w if w is not None else y

def ln(x, w, b, eps):
    m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b

def gelu_tanh(x): return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
def gelu_erf(x):
    from math import erf; return 0.5 * x * (1 + np.vectorize(erf)(x / math.sqrt(2)))

def rope_neox(x, pos, n_dims, theta):
    # x [..., n_pos, D]; rotate the first n_dims dims with neox pairs (i, i + n_dims/2)
    h = n_dims // 2
    inv = theta ** (-np.arange(h, dtype=np.float64) * 2 / n_dims)
    ang = pos[:, None].astype(np.float64) * inv[None]
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    a, b = x[..., :h], x[..., h:n_dims]
    out = x.copy(); out[..., :h] = a * c - b * s; out[..., h:n_dims] = a * s + b * c
    return out

class Lin:
    def __init__(s, W, name):
        s.w = W[name + ".weight"]; s.b = W.get(name + ".bias")
        s.clamp = (W.get(name + ".input_min"), W.get(name + ".input_max"), W.get(name + ".output_min"), W.get(name + ".output_max"))
    def __call__(s, x):
        if s.clamp[0] is not None: x = np.clip(x, s.clamp[0].item(), s.clamp[1].item())
        if ROUND_ACT and s.w.ndim == 2: x = ROUND_ACT(x)
        y = x @ s.w.T
        if s.b is not None: y = y + s.b
        if s.clamp[2] is not None: y = np.clip(y, s.clamp[2].item(), s.clamp[3].item())
        return y

def gemma4v(W, KV, img):
    """img: float32 [H, W, 3] in [0,1] (already at the processed size)."""
    P = KV["clip.vision.patch_size"]; E = KV["clip.vision.embedding_length"]; NH = KV["clip.vision.attention.head_count"]
    eps = KV.get("clip.vision.attention.layer_norm_epsilon", 1e-6); D = E // NH; merge = 3
    x = img * 2 - 1; Hh, Ww = x.shape[0] // P, x.shape[1] // P
    patches = x.reshape(Hh, P, Ww, P, 3).transpose(0, 2, 4, 1, 3).reshape(Hh * Ww, 3 * P * P)   # (c, ky, kx)
    pw = W["v.patch_embd.weight"].reshape(E, 3 * P * P)
    h = patches @ pw.T
    px = np.tile(np.arange(Ww), Hh); py = np.repeat(np.arange(Hh), Ww)
    pe = W["v.position_embd.weight"]                    # [2, 10240, E]
    h = h + pe[0][px] + pe[1][py]
    nb = len({k.split(".")[2] for k in W if k.startswith("v.blk.")})
    for i in range(nb):
        p = f"v.blk.{i}."
        cur = rms(h, W[p + "ln1.weight"], eps)
        q = Lin(W, p + "attn_q")(cur).reshape(-1, NH, D); k = Lin(W, p + "attn_k")(cur).reshape(-1, NH, D); v = Lin(W, p + "attn_v")(cur).reshape(-1, NH, D)
        q = rms(q, W[p + "attn_q_norm.weight"], eps); k = rms(k, W[p + "attn_k_norm.weight"], eps); v = rms(v, None, eps)
        q, k, v = (t.transpose(1, 0, 2) for t in (q, k, v))           # [NH, n, D]
        def pos2d(t):
            t = t.copy(); t[..., :D // 2] = rope_neox(t[..., :D // 2], px, D // 2, 100.0)
            t[..., D // 2:] = rope_neox(t[..., D // 2:], py, D // 2, 100.0); return t
        q, k = pos2d(q), pos2d(k)
        s = q @ k.transpose(0, 2, 1); s = s - s.max(-1, keepdims=True); a = np.exp(s); a /= a.sum(-1, keepdims=True)
        o = (a @ v).transpose(1, 0, 2).reshape(-1, E)
        o = Lin(W, p + "attn_out")(o)
        o = rms(o, W[p + "attn_post_norm.weight"], eps); h = h + o
        cur = rms(h, W[p + "ln2.weight"], eps)
        f = gelu_tanh(Lin(W, p + "ffn_gate")(cur)) * Lin(W, p + "ffn_up")(cur)
        f = Lin(W, p + "ffn_down")(f); f = rms(f, W[p + "ffn_post_norm.weight"], eps); h = h + f
    g = h.reshape(Hh, Ww, E)
    oy, ox = Hh // merge, Ww // merge
    g = g[:oy * merge, :ox * merge].reshape(oy, merge, ox, merge, E).mean((1, 3)).reshape(oy * ox, E) * math.sqrt(E)
    if "v.std_bias" in W: g = (g - W["v.std_bias"]) * W["v.std_scale"]
    g = rms(g, None, eps)
    return Lin(W, "mm.input_projection")(g)

def synth(kind, n):
    if kind == "gray": return np.full((n, n, 3), 0.5, np.float32)
    img = np.zeros((n, n, 3), np.float32); cx = cy = n / 2.0; md = math.sqrt(cx * cx + cy * cy)
    for y in range(n):
        for x in range(n):
            dx, dy = x - cx, y - cy; hue = math.atan2(dy, dx) / (2 * 3.14159265)
            hue += 1 if hue < 0 else 0; sat = min(math.sqrt(dx * dx + dy * dy) / md, 1.0)
            h6 = hue * 6; i6 = int(h6); f = h6 - i6; p = 1 - sat; q = 1 - sat * f; t = 1 - sat * (1 - f)
            img[y, x] = [(1, t, p), (q, 1, p), (p, 1, t), (p, q, 1), (t, p, 1), (1, p, q)][i6 % 6]
    return img

def bilinear_ac(grid, oh, ow):
    """ggml_interpolate bilinear + align_corners: grid [n, n, E] -> [oh, ow, E]."""
    n = grid.shape[0]
    def coords(o):
        if o == 1: return np.zeros(1)
        return np.arange(o) * (n - 1) / (o - 1)
    ys, xs = coords(oh), coords(ow)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, n - 1); x1 = np.minimum(x0 + 1, n - 1); fy = (ys - y0)[:, None, None]; fx = (xs - x0)[None, :, None]
    g = grid
    return ((g[y0][:, x0] * (1 - fx) + g[y0][:, x1] * fx) * (1 - fy) + (g[y1][:, x0] * (1 - fx) + g[y1][:, x1] * fx) * fy).astype(np.float32)

def qwen_vl(W, KV, img, normalized=False):
    """Qwen3-VL / Qwen3.5 / Qwen2.5-VL ViT. img: float32 [H, W, 3]; normalized=False applies (x - mean) / std as the
    preprocessor does. From the tensors and metadata: fused or separate qkv, LayerNorm or RMSNorm, learned position grid
    or none, gated (SiLU) or plain FFN, window attention (n_wa_pattern), DeepStack mergers."""
    P = KV["clip.vision.patch_size"]; E = KV["clip.vision.embedding_length"]; NH = KV["clip.vision.attention.head_count"]
    eps = KV.get("clip.vision.attention.layer_norm_epsilon", 1e-6); D = E // NH; m = KV.get("clip.vision.spatial_merge_size", 2)
    x = img if normalized else (img - np.array(KV["clip.vision.image_mean"], np.float32)) / np.array(KV["clip.vision.image_std"], np.float32)
    Hh, Ww = x.shape[0] // P, x.shape[1] // P
    patches = x.reshape(Hh, P, Ww, P, 3).transpose(0, 2, 4, 1, 3).reshape(Hh, Ww, 3 * P * P)
    pw = W["v.patch_embd.weight"].reshape(E, -1) + W["v.patch_embd.weight.1"].reshape(E, -1)
    h = patches @ pw.T + W.get("v.patch_embd.bias", 0)                # [Hh, Ww, E]
    if "v.position_embd.weight" in W:
        n = int(round(math.sqrt(W["v.position_embd.weight"].shape[0])))
        h = h + bilinear_ac(W["v.position_embd.weight"].reshape(n, n, E), Hh, Ww)
    # block order: (ty, tx, dy, dx)
    order = [(ty * m + dy, tx * m + dx) for ty in range(Hh // m) for tx in range(Ww // m) for dy in range(m) for dx in range(m)]
    ys = np.array([o[0] for o in order]); xs = np.array([o[1] for o in order])
    h = h[ys, xs]
    j = np.arange(D // 2); sec = D // 4
    inv = np.where(j < sec, 10000.0 ** (-(j * 2.0) / (D // 2)), 10000.0 ** (-((j - sec) * 2.0) / (D // 2)))
    ang = np.where(j[None] < sec, ys[:, None], xs[:, None]) * inv[None]
    c, s_ = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    def rope(t):  # t [NH, n, D]; pairs (j, j + D/2)
        a, b = t[..., :D // 2], t[..., D // 2:]
        return np.concatenate([a * c - b * s_, a * s_ + b * c], -1)
    def norm(t, name):
        return ln(t, W[name + ".weight"], W[name + ".bias"], eps) if name + ".bias" in W else rms(t, W[name + ".weight"], eps)
    wa = KV.get("clip.vision.n_wa_pattern", 0); win = 112 // P
    wid = (ys // win) * 100000 + xs // win; same = wid[:, None] == wid[None, :]
    act = (lambda t: t / (1 + np.exp(-t))) if KV.get("clip.use_silu") else gelu_tanh
    nb = len({k.split(".")[2] for k in W if k.startswith("v.blk.")}); deep = []
    for i in range(nb):
        p = f"v.blk.{i}."
        cur = norm(h, p + "ln1")
        if p + "attn_qkv.weight" in W:
            qkv = Lin(W, p + "attn_qkv")(cur)
            q, k, v = (qkv[:, j * E:(j + 1) * E].reshape(-1, NH, D).transpose(1, 0, 2) for j in range(3))
        else:
            q, k, v = (Lin(W, p + nm)(cur).reshape(-1, NH, D).transpose(1, 0, 2) for nm in ("attn_q", "attn_k", "attn_v"))
        q, k = rope(q), rope(k)
        sc = q @ k.transpose(0, 2, 1) / math.sqrt(D)
        if wa and (i + 1) % wa: sc = np.where(same[None], sc, -np.inf)
        sc -= sc.max(-1, keepdims=True); a = np.exp(sc); a /= a.sum(-1, keepdims=True)
        h = h + Lin(W, p + "attn_out")((a @ v).transpose(1, 0, 2).reshape(-1, E))
        cur = norm(h, p + "ln2")
        f = act(Lin(W, p + "ffn_gate")(cur)) * Lin(W, p + "ffn_up")(cur) if p + "ffn_gate.weight" in W else act(Lin(W, p + "ffn_up")(cur))
        h = tr(f"layer_out-{i}", h + Lin(W, p + "ffn_down")(f))
        d = f"v.deepstack.{i}."
        if d + "fc1.weight" in W:   # DeepStack: this layer's merged rows through their own merger
            g = ln(h.reshape(-1, E * m * m), W[d + "norm.weight"], W[d + "norm.bias"], eps)
            deep.append(Lin(W, d + "fc2")(gelu_tanh(Lin(W, d + "fc1")(g))))
    h = norm(h, "v.post_ln").reshape(-1, E * m * m)
    return np.concatenate([Lin(W, "mm.2")(gelu_tanh(Lin(W, "mm.0")(h)))] + deep, -1)   # [rows, out * (1 + deepstack)]

def muse_glimmer(W, KV, img, normalized=False):
    P = KV["clip.vision.patch_size"]; E = KV["clip.vision.embedding_length"]; NH = KV["clip.vision.attention.head_count"]
    eps = KV.get("clip.vision.attention.layer_norm_epsilon", 1e-5); D = E // NH; m = KV.get("clip.vision.spatial_merge_size", 2)
    x = img if normalized else (img - np.array(KV["clip.vision.image_mean"], np.float32)) / np.array(KV["clip.vision.image_std"], np.float32)
    Hh, Ww = x.shape[0] // P, x.shape[1] // P
    patches = x.reshape(Hh, P, Ww, P, 3).transpose(0, 2, 4, 1, 3).reshape(Hh, Ww, 3 * P * P)
    h = patches @ W["v.patch_embd.weight"].reshape(E, -1).T
    if "v.patch_embd.bias" in W: h = h + W["v.patch_embd.bias"]
    n = int(round(math.sqrt(W["v.position_embd.weight"].shape[0])))
    pe = W["v.position_embd.weight"].reshape(n, n, E)
    h = h + (pe if (Hh, Ww) == (n, n) else bilinear_hp(pe, Hh, Ww))
    h = tr('after_posemb', h.reshape(Hh * Ww, E))
    ys = np.repeat(np.arange(Hh), Ww); xs = np.tile(np.arange(Ww), Hh)
    win = (ys // n) * 100000 + (xs // n); same = win[:, None] == win[None, :]
    h = tr("pre_ln", ln(h, W["v.pre_ln.weight"], W["v.pre_ln.bias"], eps))
    half = D // 2; i = np.arange(half // 2); inv = 10000.0 ** (-2.0 * i / half)
    def rope_norm(t, pos):  # adjacent pairs within t[..., :half]
        ang = (pos[:, None] * inv[None]); c, s_ = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        a, b = t[..., 0::2], t[..., 1::2]; out = np.empty_like(t); out[..., 0::2] = a * c - b * s_; out[..., 1::2] = a * s_ + b * c; return out
    def rope(t):
        return np.concatenate([rope_norm(t[..., :half], xs + 1.0), rope_norm(t[..., half:], ys + 1.0)], -1)
    nb = len({k.split(".")[2] for k in W if k.startswith("v.blk.")}); sf = 4
    for li in range(nb):
        p = f"v.blk.{li}."
        cur = ln(h, W[p + "ln1.weight"], W[p + "ln1.bias"], eps)
        q, k, v = (Lin(W, p + nm)(cur).reshape(-1, NH, D).transpose(1, 0, 2) for nm in ("attn_q", "attn_k", "attn_v"))
        tr(f"Qcur-{li}", q); q, k = rope(q), rope(k); tr(f"Qcur_pos-{li}", q)
        sc = q @ k.transpose(0, 2, 1) / math.sqrt(D)
        if not (li == nb - 1 or (li + 1) % sf == 0): sc = np.where(same[None], sc, -np.inf)
        sc -= sc.max(-1, keepdims=True); a = np.exp(sc); a /= a.sum(-1, keepdims=True)
        h = tr(f"ffn_inp-{li}", h + tr(f"attn_out-{li}", Lin(W, p + "attn_out")((a @ v).transpose(1, 0, 2).reshape(-1, E))))
        cur = tr(f"ffn_inp_normed-{li}", ln(h, W[p + "ln2.weight"], W[p + "ln2.bias"], eps))
        u = tr(f"ffn_up_b-{li}", Lin(W, p + "ffn_up")(cur)); g_ = tr(f"ffn_gelu_erf-{li}", gelu_erf(u))
        h = tr(f"layer_out-{li}", h + tr(f"ffn_out-{li}", Lin(W, p + "ffn_down")(g_)))
    h = ln(h, W["v.post_ln.weight"], W["v.post_ln.bias"], eps).reshape(Hh, Ww, E)
    # pixel shuffle: out[c * m*m + s] (channel-outer)
    g = tr("encoder_out", h.reshape(Hh // m, m, Ww // m, m, E).transpose(0, 2, 4, 1, 3).reshape(-1, E * m * m))
    g = gelu_erf(Lin(W, "mm.0")(g)); g = gelu_erf(Lin(W, "mm.1")(g)); return Lin(W, "mm.2")(g)

def bilinear_hp(grid, oh, ow):
    """ggml_interpolate bilinear without align_corners (half-pixel centres, clamped)."""
    n = grid.shape[0]
    def coords(o): return np.clip((np.arange(o) + 0.5) * n / o - 0.5, 0, n - 1)
    ys, xs = coords(oh), coords(ow)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int); y1 = np.minimum(y0 + 1, n - 1); x1 = np.minimum(x0 + 1, n - 1)
    fy = (ys - y0)[:, None, None]; fx = (xs - x0)[None, :, None]; g = grid
    return ((g[y0][:, x0] * (1 - fx) + g[y0][:, x1] * fx) * (1 - fy) + (g[y1][:, x0] * (1 - fx) + g[y1][:, x1] * fx) * fy).astype(np.float32)

def win_index(side, win):
    """raster -> window order of a side x side grid split into win x win windows: out[w*win*win + p] = raster index."""
    n = side // win
    return np.array([(wy * win + iy) * side + wx * win + ix for wy in range(n) for wx in range(n) for iy in range(win) for ix in range(win)])

def granite4_vision(W, KV, img, normalized=False, grid=None, unpad=None):
    """Granite Vision (llama.cpp granite4-vision.cpp). img: float32 [n_tiles * S, S, 3], tiles stacked on Y (the overview
    first). SigLIP per tile (no rotary, no pre/post norm), then one WindowQFormer block per feature layer: LayerNorm, 8x8
    windows (+ img_pos) as keys, a 2x downsample (2x2 mean, or the strided pick at an offset) in 4x4 windows (+ query) as
    queries, self-attention, cross-attention, FFN (erf GELU), post-norms (eps 1e-12), back to raster, linear. The block
    outputs are concatenated along features. grid (gx, gy) + unpad (uw, uh, ox, oy): the anyres assembly (overview rows,
    then the unpadded tile grid row by row with a newline row after each)."""
    P = KV["clip.vision.patch_size"]; E = KV["clip.vision.embedding_length"]; NH = KV["clip.vision.attention.head_count"]
    eps = KV.get("clip.vision.attention.layer_norm_epsilon", 1e-6); D = E // NH; S = img.shape[1]; side = S // P
    x = img if normalized else (img - np.array(KV["clip.vision.image_mean"], np.float32)) / np.array(KV["clip.vision.image_std"], np.float32)
    nt = x.shape[0] // S; n = side * side
    patches = x.reshape(nt * side, P, side, P, 3).transpose(0, 2, 4, 1, 3).reshape(nt * n, 3 * P * P)
    h = patches @ W["v.patch_embd.weight"].reshape(E, -1).T + W["v.patch_embd.bias"]
    h = (h.reshape(nt, n, E) + W["v.position_embd.weight"].reshape(n, E)).reshape(nt * n, E)
    def attn(q, k, v, nh, qseg, kseg):   # block-diagonal attention: query segment i sees key segment i
        d = q.shape[1] // nh; out = np.empty_like(q)
        for s in range(q.shape[0] // qseg):
            qs = q[s * qseg:(s + 1) * qseg].reshape(qseg, nh, d).transpose(1, 0, 2)
            ks = k[s * kseg:(s + 1) * kseg].reshape(kseg, nh, d).transpose(1, 0, 2); vs = v[s * kseg:(s + 1) * kseg].reshape(kseg, nh, d).transpose(1, 0, 2)
            sc = qs @ ks.transpose(0, 2, 1) / math.sqrt(d); sc -= sc.max(-1, keepdims=True); a = np.exp(sc); a /= a.sum(-1, keepdims=True)
            out[s * qseg:(s + 1) * qseg] = (a @ vs).transpose(1, 0, 2).reshape(qseg, -1)
        return out
    nb = len({k.split(".")[2] for k in W if k.startswith("v.blk.")}); outs = {}
    feat = KV["clip.vision.feature_layer"]; feat = feat if isinstance(feat, list) else [feat]
    for i in range(nb):
        p = f"v.blk.{i}."
        cur = ln(h, W[p + "ln1.weight"], W[p + "ln1.bias"], eps)
        q, k, v = (Lin(W, p + nm)(cur) for nm in ("attn_q", "attn_k", "attn_v"))
        h = h + Lin(W, p + "attn_out")(attn(q, k, v, NH, n, n))
        cur = ln(h, W[p + "ln2.weight"], W[p + "ln2.bias"], eps)
        h = tr(f"layer_out-{i}", h + Lin(W, p + "ffn_down")(gelu_tanh(Lin(W, p + "ffn_up")(cur))))
        if i in feat: outs[i] = h
    offs = KV["clip.vision.projector.spatial_offsets"]; win = KV["clip.vision.projector.window_side"]; qs = KV["clip.vision.projector.query_side"]
    ns = side // win * qs; nwin = (side // win) ** 2; ew = win_index(side, win); qw = win_index(ns, qs); unw = np.argsort(qw)
    streams = []
    for b, (layer, off) in enumerate(zip(feat, offs)):
        p = f"v.proj_blk.{b}."
        xb = ln(outs[layer], W[p + "norm.weight"], W[p + "norm.bias"], eps).reshape(nt, side, side, E)
        enc = xb.reshape(nt, n, E)[:, ew].reshape(nt, nwin, win * win, E) + W[p + "img_pos"].reshape(win * win, E)
        if off < 0:
            d = xb.reshape(nt, ns, 2, ns, 2, E).mean((2, 4))
        else:
            d = xb[:, (off >> 1) & 1::2, off & 1::2]
        qin = d.reshape(nt, ns * ns, E)[:, qw].reshape(nt, nwin, qs * qs, E) + W[p + "query"].reshape(qs * qs, E)
        qn = ln(qin.reshape(-1, E), W[p + "post_norm.weight"], W[p + "post_norm.bias"], 1e-12)
        enc = enc.reshape(-1, E); L = qs * qs; K = win * win
        a = attn(Lin(W, p + "self_attn_q")(qn), Lin(W, p + "self_attn_k")(qn), Lin(W, p + "self_attn_v")(qn), E // 64, L, L)
        sa = ln(Lin(W, p + "self_attn_out")(a) + qn, W[p + "self_attn_norm.weight"], W[p + "self_attn_norm.bias"], 1e-12)
        a = attn(Lin(W, p + "cross_attn_q")(sa), Lin(W, p + "cross_attn_k")(enc), Lin(W, p + "cross_attn_v")(enc), E // 64, L, K)
        ca = ln(Lin(W, p + "cross_attn_out")(a) + sa, W[p + "cross_attn_norm.weight"], W[p + "cross_attn_norm.bias"], 1e-12)
        f = Lin(W, p + "ffn_down")(gelu_erf(Lin(W, p + "ffn_up")(ca))) + ca
        f = ln(f, W[p + "ffn_norm.weight"], W[p + "ffn_norm.bias"], 1e-12)
        streams.append(tr(f"proj_{b}", Lin(W, p + "linear")(f.reshape(nt, ns * ns, E)[:, unw].reshape(-1, E))))
    out = np.concatenate(streams, -1).reshape(nt, ns * ns, -1)
    if grid is None:
        return out.reshape(-1, out.shape[-1])
    gx, gy = grid; uw, uh, ox, oy = unpad; C = out.shape[-1]
    g = out[1:].reshape(gy, gx, ns, ns, C).transpose(0, 2, 1, 3, 4).reshape(gy * ns, gx * ns, C)[oy:oy + uh, ox:ox + uw]
    nl = np.tile(W["v.image_newline"].reshape(-1), C // W["v.image_newline"].size)
    g = np.concatenate([g, np.broadcast_to(nl, (uh, 1, C))], 1).reshape(-1, C)
    return np.concatenate([out[0], g], 0)

MCV_SEPS = {"none": [], "ov": [0], "ov_slice": [0, 1], "slice": [2, 1], "row_end": [2, 3, 1], "last": [2]}   # v.tok_embd_sep rows

def mcv_block4(ph, pw):
    """The encoder's token order inside a tile (gen_vision.mcv_order_code): 4x4 blocks in raster order, each as 2x2
    sub-blocks of 2x2 patches, both in Z order -> [(r, c)]."""
    return [(4 * br + 2 * (s1 // 2) + s0 // 2, 4 * bc + 2 * (s1 % 2) + s0 % 2)
            for br in range(ph // 4) for bc in range(pw // 4) for s1 in range(4) for s0 in range(4)]

def mcv_suffixes(gx, gy):
    """llama.cpp add_canvas_chunk: the separator rows after the overview and after each slice (row major)."""
    if gx * gy == 0:
        return ["ov"]
    return ["ov_slice"] + ["last" if (y == gy - 1 and x == gx - 1) else "row_end" if x == gx - 1 else "slice"
                           for y in range(gy) for x in range(gx)]

def minicpmv4_7(W, KV, tiles, suffixes=None, normalized=False):
    """MiniCPM-V 4.7 (llama.cpp models/minicpmv.cpp mtmd_graph_minicpmv4_6, PROJECTOR_TYPE_MINICPMV4_7), one tile at a time
    in llama.cpp's raster order. tiles: list of float32 [h, w, 3] (h, w multiples of 56; the overview first, then the slices
    row by row); suffixes: per tile a MCV_SEPS key (the separator rows appended after its rows, from v.tok_embd_sep).
    SigLIP with bucketed learned positions (70 x 70), layers 0..insert_layer_id; the ViT merger (2x2 window attention + a
    2x2 downsample MLP with a mean residual; 16x only); the remaining layers; post LayerNorm; the final 2x2 merger MLP."""
    if isinstance(tiles, np.ndarray):
        tiles = [tiles]
    P = KV["clip.vision.patch_size"]; E = KV["clip.vision.embedding_length"]; NH = KV["clip.vision.attention.head_count"]
    eps = KV.get("clip.vision.attention.layer_norm_epsilon", 1e-6); D = E // NH
    four = KV.get("clip.vision.projector.scale_factor", 4) == 4   # 16x: the ViT merger runs (4x files skip it)
    wa = KV.get("clip.vision.wa_layer_indexes", [6]); ins = wa[0] if isinstance(wa, list) else wa
    nb = len({k.split(".")[2] for k in W if k.startswith("v.blk.")})
    mean, std = np.array(KV["clip.vision.image_mean"], np.float32), np.array(KV["clip.vision.image_std"], np.float32)
    def attn(q, k, v):
        n = q.shape[0]; q, k, v = (t.reshape(n, NH, D).transpose(1, 0, 2) for t in (q, k, v))
        sc = q @ k.transpose(0, 2, 1) / math.sqrt(D); sc -= sc.max(-1, keepdims=True); a = np.exp(sc); a /= a.sum(-1, keepdims=True)
        return (a @ v).transpose(1, 0, 2).reshape(n, E)
    def layers(h, lo, hi, t):
        for i in range(lo, hi):
            p = f"v.blk.{i}."
            cur = ln(h, W[p + "ln1.weight"], W[p + "ln1.bias"], eps)
            q, k, v = (Lin(W, p + nm)(cur) for nm in ("attn_q", "attn_k", "attn_v"))
            h = tr(f"ffn_inp-{i}" + t, h + Lin(W, p + "attn_out")(attn(q, k, v)))
            cur = ln(h, W[p + "ln2.weight"], W[p + "ln2.bias"], eps)
            h = tr(f"layer_out-{i}" + t, h + Lin(W, p + "ffn_down")(gelu_tanh(Lin(W, p + "ffn_up")(cur))))
        return h
    def gather4(h, ph, pw):   # raster [ph, pw, C] -> [(ph/2)(pw/2), 4C]: concat of (0,0), (0,1), (1,0), (1,1)
        C = h.shape[-1]
        return h.reshape(ph // 2, 2, pw // 2, 2, C).transpose(0, 2, 1, 3, 4).reshape(-1, 4 * C)
    outs = []
    for ti, img in enumerate(tiles):
        t = "" if ti == 0 else f"@{ti}"
        x = img if normalized else (img - mean) / std
        ph, pw = x.shape[0] // P, x.shape[1] // P
        patches = x.reshape(ph, P, pw, P, 3).transpose(0, 2, 4, 1, 3).reshape(ph * pw, 3 * P * P)
        h = patches @ W["v.patch_embd.weight"].reshape(E, -1).T + W["v.patch_embd.bias"]
        bh = (70 * np.arange(ph)) // ph; bw = (70 * np.arange(pw)) // pw
        h = tr("pos_embed" + t, h + W["v.position_embd.weight"][(bh[:, None] * 70 + bw[None, :]).reshape(-1)])
        if four:
            h = layers(h, 0, ins + 1, t)
            cur = ln(h, W["v.vit_merger.ln1.weight"], W["v.vit_merger.ln1.bias"], eps)
            win = np.arange(ph * pw).reshape(ph // 2, 2, pw // 2, 2).transpose(0, 2, 1, 3).reshape(-1)   # window-major order
            cw = cur[win]
            q, k, v = (Lin(W, "v.vit_merger.attn_" + nm)(cw) for nm in ("q", "k", "v"))
            o = np.empty_like(q)
            for s in range(0, len(win), 4):
                o[s:s + 4] = attn(q[s:s + 4], k[s:s + 4], v[s:s + 4])
            o = Lin(W, "v.vit_merger.attn_out")(o)
            back = np.empty_like(o); back[win] = o
            h = tr("vit_merger_attn_residual" + t, h + back)
            cat = gather4(h.reshape(ph, pw, E), ph, pw)
            mres = cat.reshape(-1, 4, E).sum(1) * 0.25
            cur = ln(cat, W["v.vit_merger.ds_ln.weight"], W["v.vit_merger.ds_ln.bias"], eps)
            cur = Lin(W, "v.vit_merger.ds_ffn_down")(gelu_tanh(Lin(W, "v.vit_merger.ds_ffn_up")(cur)))
            h = tr("vit_merger_ds_out" + t, cur + mres)
            ph, pw = ph // 2, pw // 2
            h = layers(h, ins + 1, nb, t)
        else:
            h = layers(h, 0, nb, t)
        h = tr("post_ln" + t, ln(h, W["v.post_ln.weight"], W["v.post_ln.bias"], eps))
        cat = gather4(h.reshape(ph, pw, E), ph, pw)
        cur = ln(cat, W["mm.input_norm.weight"], W["mm.input_norm.bias"], eps)
        out = tr("merger_out" + t, Lin(W, "mm.down")(gelu_erf(Lin(W, "mm.up")(cur))))
        sep = MCV_SEPS[(suffixes or ["none"] * len(tiles))[ti]]
        outs.append(np.concatenate([out] + [W["v.tok_embd_sep"][j][None] for j in sep], 0) if sep else out)
    return np.concatenate(outs, 0).astype(np.float32)

ENCODERS = {"muse-glimmer":lambda W, KV, img: muse_glimmer(W, KV, img, normalized=True), "gemma4v": gemma4v, "qwen3vl_merger": lambda W, KV, img: qwen_vl(W, KV, img, normalized=True)}
ENCODERS["qwen2.5vl_merger"] = ENCODERS["qwen3vl_merger"]
ENCODERS["minicpmv4_7"] = lambda W, KV, img: minicpmv4_7(W, KV, [img], normalized=True)

if __name__ == "__main__":
    W, KV = load(sys.argv[1]); pt = KV.get("clip.vision.projector_type") or KV.get("clip.projector_type")
    out = ENCODERS[pt](W, KV, synth(sys.argv[2], int(sys.argv[3])))
    np.set_printoptions(precision=4, suppress=True, linewidth=150)
    print(pt, out.shape, "sum =", out.sum()); print(out[:4, :3], out[:4, -3:])
