"""llama.cpp (mtmd) image preprocessing, per projector family: target size + Pillow-compatible resample.
Reference for the Loom image programs. gemma4v: plain resize to the target size, no letterbox padding, as in
upstream llama.cpp 7bd18083 (lemonade b1368); older builds (b1355) letterbox, so compare against b1368 or newer."""
import math, numpy as np

# family -> (align = patch * merge, min_tokens, max_tokens, filter, round_half_even)
FAMILY = {
    "gemma4v":        dict(merge=3, tokens=(70, 1120), filt="bicubic", half_even=False),
    "qwen3vl_merger": dict(merge=2, tokens=(8, 4096),  filt="bicubic", half_even=True),
    "qwen2.5vl_merger": dict(merge=2, tokens=(8, 4096), filt="bicubic", half_even=True),
    "muse-glimmer":   dict(merge=2, tokens=(1, 4096),  filt="lanczos", half_even=False),
}

def target_size(w, h, patch, merge, tmin, tmax, half_even):
    f = patch * merge; area = f * f; mn, mx = tmin * area, tmax * area
    def rnd(x):
        q = np.float32(x) / np.float32(f)
        return int(np.rint(q) if half_even else math.floor(q + 0.5)) * f   # std::round = half away from zero (q > 0)
    wb, hb = max(f, rnd(w)), max(f, rnd(h))
    if hb * wb > mx:
        beta = np.float32(math.sqrt(np.float32(h) * w / mx))
        hb = max(f, int(math.floor(np.float32(h / beta) / f)) * f); wb = max(f, int(math.floor(np.float32(w / beta) / f)) * f)
    elif hb * wb < mn:
        beta = np.float32(math.sqrt(np.float32(mn) / (np.float32(h) * w)))
        hb = int(math.ceil(np.float32(h * beta) / f)) * f; wb = int(math.ceil(np.float32(w * beta) / f)) * f
    return wb, hb

def _filter(name):
    if name == "lanczos":
        sinc = lambda v: 1.0 if v == 0 else math.sin(math.pi * v) / (math.pi * v)
        return 3.0, lambda x: sinc(x) * sinc(x / 3.0) if -3.0 <= x < 3.0 else 0.0
    if name == "bilinear":
        return 1.0, lambda x: max(0.0, 1.0 - abs(x))
    a = -0.5
    def cubic(x):
        x = abs(x)
        if x < 1: return ((a + 2) * x - (a + 3)) * x * x + 1
        if x < 2: return (((x - 5) * x + 8) * x - 4) * a
        return 0.0
    return 2.0, cubic

def weights(n_in, n_out, filt):
    """Pillow precompute_weights: returns (xmin[n_out], xcnt[n_out], ksize, int32 weights[n_out, ksize])."""
    support0, fn = _filter(filt)
    scale = n_in / n_out; fs = max(scale, 1.0); support = support0 * fs; ksize = int(math.ceil(support)) * 2 + 1
    xmin = np.zeros(n_out, np.int32); xcnt = np.zeros(n_out, np.int32); W = np.zeros((n_out, ksize), np.int32)
    for xx in range(n_out):
        c = (xx + 0.5) * scale; lo = max(0, int(c - support + 0.5)); hi = min(n_in, int(c + support + 0.5)); cnt = hi - lo
        w = [fn((x + lo - c + 0.5) / fs) for x in range(cnt)]; s = sum(w)
        if s != 0: w = [v / s for v in w]
        for x, v in enumerate(w): W[xx, x] = int(v * (1 << 22) + (-0.5 if v < 0 else 0.5))
        xmin[xx], xcnt[xx] = lo, cnt
    return xmin, xcnt, ksize, W

def _pass(img, axis, n_out, filt):
    """img uint8 [H, W, 3]; resample along axis (1 = horizontal, 0 = vertical) with Pillow fixed point."""
    n_in = img.shape[axis]; xmin, xcnt, k, W = weights(n_in, n_out, filt)
    src = np.moveaxis(img, axis, 0).astype(np.int64); out = np.empty((n_out,) + src.shape[1:], np.uint8)
    for o in range(n_out):
        acc = np.full(src.shape[1:], 1 << 21, np.int64)
        for x in range(xcnt[o]): acc += src[xmin[o] + x] * int(W[o, x])
        out[o] = np.clip(acc >> 22, 0, 255)
    return np.moveaxis(out, 0, axis)

def resize(img, w, h, filt):
    if img.shape[1] != w: img = _pass(img, 1, w, filt)
    if img.shape[0] != h: img = _pass(img, 0, h, filt)
    return img

def preprocess(img_u8, family, patch):
    """uint8 [H, W, 3] -> float32 [h, w, 3] in [0, 1] at the processed size (normalization is the encoder's)."""
    F = FAMILY[family]; w, h = target_size(img_u8.shape[1], img_u8.shape[0], patch, F["merge"], *F["tokens"], F["half_even"])
    return resize(img_u8, w, h, F["filt"]).astype(np.float32) / 255.0

# ---- llava-next "anyres" (granite4_vision): an overview tile plus a grid of tiles (llama.cpp mtmd_image_preprocessor_granite) ----
def anyres_grid(w, h, pinpoints):
    """select_best_resolution (llava_uhd, F32 scale): the candidate (W, H) keeping the most source pixels, then the least padding."""
    f = np.float32; best, best_eff, best_waste = None, 0, 2 ** 31 - 1   # llama.cpp: 0 and INT_MAX
    for cw, ch in pinpoints:
        s = min(f(cw) / f(w), f(ch) / f(h))
        eff = min(int(f(w) * s) * int(f(h) * s), w * h); waste = cw * ch - eff
        if eff > best_eff or (eff == best_eff and waste < best_waste):
            best, best_eff, best_waste = (cw, ch), eff, waste
    return best

def pad_ceil_size(w, h, tw, th):
    """img_tool::resize PAD_CEIL: the content size inside a (tw, th) canvas (centred, black around it)."""
    if (w, h) == (tw, th):
        return w, h
    f = np.float32; s = min(f(tw) / f(w), f(th) / f(h))
    return min(int(math.ceil(f(w) * s)), tw), min(int(math.ceil(f(h) * s)), th)

def anyres_unpad(cur_w, cur_h, w, h):
    """mtmd_anyres_unpad: (off_x, off_y, out_w, out_h) of the grid tokens that cover the image, not the padding."""
    f = np.float32
    if f(w) / f(h) > f(cur_w) / f(cur_h):
        nh = int(math.floor(h * cur_w / w + 1e-7)); oy = (cur_h - nh) // 2
        return 0, oy, cur_w, cur_h - 2 * oy
    nw = int(math.floor(w * cur_h / h + 1e-7)); ox = (cur_w - nw) // 2
    return ox, 0, cur_w - 2 * ox, cur_h

def anyres_geometry(w, h, pinpoints, tile, out_side):
    """-> dict(grid (gx, gy), canvas (W, H), content (cw, ch), unpad (uw, uh, ox, oy), rows): the overview's out_side^2
    tokens, then uh rows of uw grid tokens, each followed by a newline row."""
    W, H = anyres_grid(w, h, pinpoints); gx, gy = W // tile, H // tile
    cw, ch = pad_ceil_size(w, h, W, H)
    ox, oy, uw, uh = anyres_unpad(gx * out_side, gy * out_side, w, h)
    return dict(grid=(gx, gy), canvas=(W, H), content=(cw, ch), unpad=(uw, uh, ox, oy), rows=out_side * out_side + uh * (uw + 1))

def anyres_preprocess(img_u8, pinpoints, tile, filt="bicubic"):
    """uint8 [H, W, 3] -> uint8 [(1 + gx*gy) * tile, tile, 3]: the overview (stretched to tile x tile), then the tiles of the
    padded grid image in raster order (llama.cpp stacks them on the Y axis and encodes them in one graph)."""
    h, w = img_u8.shape[:2]; W, H = anyres_grid(w, h, pinpoints); gx, gy = W // tile, H // tile
    cw, ch = pad_ceil_size(w, h, W, H)
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[(H - ch) // 2:(H - ch) // 2 + ch, (W - cw) // 2:(W - cw) // 2 + cw] = resize(img_u8, cw, ch, filt)
    tiles = [resize(img_u8, tile, tile, filt)] + [canvas[ty * tile:(ty + 1) * tile, tx * tile:(tx + 1) * tile] for ty in range(gy) for tx in range(gx)]
    return np.concatenate(tiles, 0)

# ---- MiniCPM-V 4.7 (minicpmv4_7): llava-uhd slicing (llama.cpp mtmd_image_preprocessor_minicpmv) ----
def _round_half_even_div(a, b):
    """Python round(a / b) for positive ints (ties to even), exactly as llama.cpp's align_round on the double quotient."""
    q, r = divmod(a, b)
    return q + 1 if 2 * r > b or (2 * r == b and q % 2) else q

def _mcv_divide(length, p):
    return max(_round_half_even_div(length, p) * p, p)

def _mcv_best_resize(w, h, S, p, upscale):
    if w * h > S * S or upscale:
        f = np.float32; r = f(f(w) / f(h))
        h = int(f(f(S) / np.sqrt(r))); w = int(f(f(h) * r))
    return _mcv_divide(w, p), _mcv_divide(h, p)

def mcv_plan(w, h, S=448, align=56, max_slices=9):
    """-> dict(ov=(w, h) overview size, grid=(gx, gy) ((0, 0) without slices), slice=(w, h) of one slice): llama.cpp's
    get_slice_instructions (minicpmv: overview only when w * h <= S^2, else the llava-uhd grid search on the log aspect)."""
    f = np.float32; ratio = f(f(f(w) * f(h)) / f(S * S))
    if ratio <= 1.0:
        return dict(ov=_mcv_best_resize(w, h, S, align, True), grid=(0, 0), slice=(0, 0))
    ov = _mcv_best_resize(w, h, S, align, False)
    log_ratio = f(math.log(f(f(w) / f(h))))
    multiple = int(min(math.ceil(ratio), max_slices))
    cands = [(m, i // m) for i in (multiple - 1, multiple, multiple + 1) if i != 1 and i <= max_slices
             for m in range(1, i + 1) if i % m == 0]
    best, err = (1, 1), float("inf")
    for gx, gy in cands:
        e = f(abs(float(log_ratio) - math.log(1.0 * gx / gy)))
        if e < err:
            best, err = (gx, gy), e
    gx, gy = best
    rw, rh = _mcv_divide(w, gx), _mcv_divide(h, gy)
    sw, sh = _mcv_best_resize(rw // gx, rh // gy, S, align, True)
    return dict(ov=ov, grid=(gx, gy), slice=(sw, sh))

def mcv_rows(plan, align=56):
    """Rows of one image: each tile's (w / align) * (h / align) tokens plus the separator rows (ref_vit.mcv_suffixes):
    1 after a lone overview, else 2 after the overview and 2 per slice, 3 at a row end, 1 after the last."""
    (ow, oh), (gx, gy), (sw, sh) = plan["ov"], plan["grid"], plan["slice"]
    n = gx * gy
    return (ow // align) * (oh // align) + n * (sw // align) * (sh // align) + (gy * (2 * gx + 1) if n else 1)

def mcv_preprocess(img_u8, plan, filt="bicubic"):
    """uint8 [H, W, 3] -> list of uint8 tiles: the overview (stretched to its size), then the slices of the refined image
    (stretched to (gx * sw, gy * sh), cut row by row)."""
    (ow, oh), (gx, gy), (sw, sh) = plan["ov"], plan["grid"], plan["slice"]
    tiles = [resize(img_u8, ow, oh, filt)]
    if gx * gy:
        rf = resize(img_u8, gx * sw, gy * sh, filt)
        tiles += [rf[y * sh:(y + 1) * sh, x * sw:(x + 1) * sw] for y in range(gy) for x in range(gx)]
    return tiles

def mcv_positions(plan, pos0, align=56):
    """llama.cpp mtmd_canvas_decoder_pos for one image whose first row is at position pos0 (the <image> token at pos0 - 1):
    per row (t, y, x, z, separator?) as mtmd sets them (the text model rotates z, y, x under rope.section_order zyxt), and the image's
    position count (mtmd_image_tokens_get_n_pos)."""
    (ow, oh), (gx, gy), (sw, sh) = plan["ov"], plan["grid"], plan["slice"]
    n = gx * gy
    grids = [(ow // align, oh // align)] + [(sw // align, sh // align)] * n
    nx, ny = grids[-1]
    cw, ch = (gx * nx, gy * ny) if n else (nx, ny)
    def scale(c, g, cv):
        if g <= 1 or cv <= 1:
            return 0
        return min(int(np.rint(c * (cv - 1) / (g - 1))), cv - 1)
    seps = {"ov": 1, "ov_slice": 2, "slice": 2, "row_end": 3, "last": 1}
    suf = ["ov"] if not n else ["ov_slice"] + ["last" if (y == gy - 1 and x == gx - 1) else "row_end" if x == gx - 1 else "slice"
                                                 for y in range(gy) for x in range(gx)]
    base = pos0 - 1; t = pos0; out = []
    for k, (gw, gh) in enumerate(grids):
        for i in range(gw * gh):
            r, c = divmod(i, gw)
            if k == 0:
                h, w = scale(r, gh, ch), scale(c, gw, cw)
            else:
                s = k - 1; h, w = (s // gx) * ny + r, (s % gx) * nx + c
            out.append((t, base + h, base + w, base, False))
        for i in range(seps[suf[k]]):
            p = t + 1 + i; out.append((p, p, p, p, True))
        t += 1 + seps[suf[k]]
    return out, t - pos0
