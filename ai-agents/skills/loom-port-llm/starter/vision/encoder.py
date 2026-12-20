"""Vision encoder plan for a GGUF mmproj: config from metadata + an ordered list of kernel launches.
Backends render the plan into a loom-test check.case (whole-encoder test) or a command program (serving)."""
import math, os
try:   # the GGUF projector reader; a safetensors checkpoint (config_st) needs neither gguf nor numpy
    import gguf
except ImportError:
    gguf = None
import gen_vision as G
import gen_vbf16 as BV

FAMILIES = ("gemma4v", "qwen3vl_merger", "qwen2.5vl_merger", "muse-glimmer", "granite4_vision", "minicpmv4_7")
MINICPM = "minicpmv4_7"   # llava-uhd slices (overview + grid), SigLIP per tile with a ViT merger after insert_layer_id, 2x2 merger MLP
GRANITE = "granite4_vision"   # llava-next anyres tiles (overview + grid), SigLIP per tile, one WindowQFormer block per feature layer
QWEN_VL = ("qwen3vl_merger", "qwen2.5vl_merger")   # 2x2-block token order, vision M-RoPE, 2x2 merge MLP

def _kv(r, k, default=None):
    f = r.fields.get(k)
    if f is None: return default
    if f.types[0] == gguf.GGUFValueType.STRING: return bytes(f.parts[f.data[0]]).decode()
    v = [f.parts[i].tolist()[0] for i in f.data]
    return v[0] if len(v) == 1 else v

GGML_FMT = {"F16": "f16", "BF16": "bf16", "F32": "f32"}

def config(path):
    r = gguf.GGUFReader(path)
    fam = _kv(r, "clip.vision.projector_type") or _kv(r, "clip.projector_type")
    if fam not in FAMILIES:
        raise SystemExit(f"STOP: vision projector '{fam}' has no encoder plan yet (see the loom-kb vision node (`kb.py route --facets vision`))")
    tens = {t.name: dict(type=t.tensor_type.name, shape=[int(x) for x in t.shape], bytes=int(t.n_bytes)) for t in r.tensors
            if not t.name.startswith(("a.", "mm.a."))}
    E = _kv(r, "clip.vision.embedding_length"); NH = _kv(r, "clip.vision.attention.head_count")
    c = dict(family=fam, patch=_kv(r, "clip.vision.patch_size"), E=E, NH=NH, D=E // NH,
             ffn=_kv(r, "clip.vision.feed_forward_length"), layers=_kv(r, "clip.vision.block_count"),
             eps=_kv(r, "clip.vision.attention.layer_norm_epsilon", 1e-6), out=_kv(r, "clip.vision.projection_dim"),
             mean=_kv(r, "clip.vision.image_mean"), std=_kv(r, "clip.vision.image_std"), tensors=tens)
    c["merge"] = 3 if fam == "gemma4v" else 2
    c["merge"] = _kv(r, "clip.vision.spatial_merge_size", c["merge"]) if fam != "gemma4v" else _kv(r, "clip.vision.projector.scale_factor", 3)
    c["fmt"] = GGML_FMT[tens["v.blk.0.ffn_up.weight"]["type"]]
    if "v.position_embd.weight" in tens:   # learned positions (Qwen2.5-VL has none: rotary only)
        c["pos_n"] = tens["v.position_embd.weight"]["shape"][1]
        if fam != "gemma4v": c["pos_n"] = int(round(math.sqrt(c["pos_n"])))
    if fam == GRANITE:
        return _granite_config(r, c, tens)
    if fam == MINICPM:
        return _minicpm_config(r, c, tens)
    c["out"] = tens["mm.input_projection.weight" if fam == "gemma4v" else "mm.2.weight"]["shape"][1]
    # Window attention: full attention in every wa_pattern-th layer, the others within window x window patches
    # (Muse-Glimmer: 4 and its position grid, plus the last layer; Qwen2.5-VL: n_wa_pattern and 112 pixels)
    if fam == "muse-glimmer":
        c["wa_pattern"], c["window"] = 4, c["pos_n"]
    elif _kv(r, "clip.vision.n_wa_pattern", 0):
        c["wa_pattern"] = _kv(r, "clip.vision.n_wa_pattern")
        c["window"] = 112 // c["patch"]   # llama.cpp: 112 pixels (attn_window_size unset for this family)
    c["act"] = "silu" if _kv(r, "clip.use_silu") else "gelu_tanh"   # ViT FFN (llama.cpp clip.use_silu / use_gelu)
    # DeepStack (Qwen3-VL): ViT layers whose merged output goes through its own merger (v.deepstack.N.*); each
    # output row is the main projection followed by one projection per such layer (llama.cpp concatenates them
    # along the feature dimension), and the text model adds slice k+1 to its hidden state after layer k.
    flags = _kv(r, "clip.vision.is_deepstack_layers")
    c["deepstack"] = [i for i, f in enumerate(flags if isinstance(flags, list) else [flags] if flags is not None else []) if f]
    missing = [i for i in c["deepstack"] if f"v.deepstack.{i}.fc2.weight" not in tens]
    if missing:
        raise SystemExit(f"STOP: deepstack layers {missing} have no v.deepstack.N.* tensors")
    c["out_row"] = c["out"] * (1 + len(c["deepstack"]))
    return c

def _granite_config(r, c, tens):
    """granite4_vision: tile size, anyres candidates, the WindowQFormer blocks (llama.cpp mtmd-model.cpp / granite4-vision.cpp)."""
    feat = _kv(r, "clip.vision.feature_layer"); offs = _kv(r, "clip.vision.projector.spatial_offsets")
    feat = feat if isinstance(feat, list) else [feat]; offs = offs if isinstance(offs, list) else [offs]
    pp = _kv(r, "clip.vision.image_grid_pinpoints")
    c.update(tile=_kv(r, "clip.vision.image_size"), pinpoints=[(pp[i], pp[i + 1]) for i in range(0, len(pp), 2)],
             feature_layers=feat, spatial_offsets=offs, qf_window=_kv(r, "clip.vision.projector.window_side"),
             qf_query=_kv(r, "clip.vision.projector.query_side"), qf_head=64, qf_eps=1e-12, deepstack=[], merge=2)
    side = c["tile"] // c["patch"]
    if len(feat) != len(offs) or c["qf_window"] != 2 * c["qf_query"] or side % c["qf_window"] or side * side != c["pos_n"] ** 2 \
            or any(f"v.proj_blk.{b}.linear.weight" not in tens for b in range(len(feat))) or max(feat) >= c["layers"]:
        raise SystemExit(f"STOP: granite4_vision projector layout not supported (feature layers {feat}, offsets {offs}, window "
                         f"{c['qf_window']} / query {c['qf_query']}, tile {c['tile']} / patch {c['patch']})")
    c["out"] = tens["v.proj_blk.0.linear.weight"]["shape"][1]
    c["out_row"] = c["out"] * len(feat)
    c["qf_ffn"] = tens["v.proj_blk.0.ffn_up.weight"]["shape"][1]
    c["act"] = "silu" if _kv(r, "clip.use_silu") else "gelu_tanh"   # the SigLIP FFN (llama.cpp clip.use_gelu: tanh GELU)
    c["out_side"] = side // c["qf_window"] * c["qf_query"]   # rows per tile: out_side^2
    return c

def _minicpm_config(r, c, tens):
    """minicpmv4_7 (llama.cpp models/minicpmv.cpp mtmd_graph_minicpmv4_6): slice size, the ViT merger layer, the separators."""
    sf = _kv(r, "clip.vision.projector.scale_factor", 4); wa = _kv(r, "clip.vision.wa_layer_indexes", 6)
    if sf != 4 or "v.vit_merger.ds_ffn_up.weight" not in tens or "v.tok_embd_sep" not in tens:
        raise SystemExit(f"STOP: minicpmv4_7 projector with scale_factor {sf} (only the 16x merger file, scale_factor 4, is supported)")
    c.update(tile=_kv(r, "clip.vision.image_size"), max_slices=_kv(r, "clip.vision.max_slice_nums", 9), merge=4,
             ins=wa[0] if isinstance(wa, list) else wa, act="gelu_tanh", deepstack=[])
    c["align"] = c["patch"] * 4   # tiles are multiples of 4 x 4 patches (the two 2x2 merges)
    c["out"] = c["out_row"] = tens["mm.down.weight"]["shape"][1]
    c["ds_ffn"] = tens["v.vit_merger.ds_ffn_up.weight"]["shape"][1]
    return c

def minicpm_limits(c, max_side=4096, step=28):
    """Largest (rows, tokens, resize width, stacked + overview + refined pixels) of one image over source sizes up to
    max_side (preprocess.mcv_plan on a step grid; the size rule rounds to align, so the grid hits every plan shape)."""
    import preprocess as PP
    rows = toks = wide = px = 0
    for w in range(step, max_side + 1, step):
        for h in range(step, max_side + 1, step):
            pl = PP.mcv_plan(w, h, c["tile"], c["align"], c["max_slices"])
            (ow, oh), (gx, gy), (sw, sh) = pl["ov"], pl["grid"], pl["slice"]
            rows = max(rows, PP.mcv_rows(pl, c["align"])); toks = max(toks, (ow * oh + gx * gy * sw * sh) // c["patch"] ** 2)
            wide = max(wide, ow, gx * sw)
            px = max(px, max(ow, sw) * (oh + gx * gy * sh) + ow * oh + max(gx * sw, 56) * max(gy * sh, 56))
    return rows, toks, wide, px

def granite_max_rows(c):
    """Largest row count of one image: the overview plus the biggest unpadded candidate grid with its newlines."""
    o = c["out_side"]
    return o * o + max((h // c["tile"]) * o * ((w // c["tile"]) * o + 1) for w, h in c["pinpoints"])

def config_st(vision):
    """The encoder config of a safetensors checkpoint's tower: cfg["vision"] as inspect_safetensors.py wrote it (st_source.py).
    The plan names tensors as the mmproj converter does; c["tensors"][name]["hf"] is the checkpoint key the program reads."""
    c = dict(vision["config"])
    c["family"] = vision["family"]
    c["tensors"] = {n: dict(t) for n, t in vision["tensors"].items()}
    c["hf"] = {n: t["hf"] for n, t in c["tensors"].items()}
    return c

def fmt_of(c, name):
    return GGML_FMT[c["tensors"][name]["type"]]

class Plan:
    """Ordered launches over named buffers. Buffers: dict name -> (rows_expr, width, dtype). Weights by tensor name."""
    def __init__(s, c):
        s.c = c; s.kernels = {}; s.ops = []
    def k(s, made):
        name, src = made; s.kernels[name] = src; return name
    def launch(s, kern, grid, args):
        s.ops.append((kern, grid, args))

MCV_GEO_S = [("S", n) for n in ("tov", "opw", "oph", "tsl", "spw", "sph")]   # gen_vision.MCV_GEO

def build(c):
    """Returns Plan. Runtime scalars: %T (tokens), %Tp (padded), %gw, %gh, %M (merged tokens), %Mp (padded),
    %n_pix (h*w*3). Buffers: pix u8 -> pixf, h, x, q, k, v, o, a, f, g, xs, x16, sc, m_in, m1, m2, out."""
    p = Plan(c); fam = c["family"]; E, NH, D, FF, P = c["E"], c["NH"], c["D"], c["ffn"], c["patch"]
    W = lambda n: ("W", n)          # weight reference
    B = lambda n: ("B", n)          # activation buffer
    S = lambda n: ("S", n)          # runtime scalar
    rs = p.k(G.row_scale()); scaled = {}
    def attn_full(D_, NH_, S_, oq, ok, ov, sc):   # full-image attention: the WMMA kernel (choice vision.attn.wmma)
        if os.environ.get("VISION_ATTN_WMMA", "0") == "1":
            return G.attention_seg_wmma(D_, NH_, S_, sc, 0, 0, OQ=oq, OK=ok, OV=ov)
        return G.attention(D_, NH_, S_, oq, ok, ov, sc)
    def lin(xbuf, K, N, wname, ybuf, rows, act="none", bias=None, clamp_pref=None):
        src = xbuf
        if clamp_pref and (clamp_pref + ".input_min") in c["tensors"]:
            cl = p.k(G.clamp()); p.launch(cl, [S(f"{rows}*{K}")], [S(f"{rows}*{K}"), B(xbuf), W(clamp_pref + ".input_min"), W(clamp_pref + ".input_max"), B("xs")]); src = "xs"
        # x16 / sc already hold this input when the last row scale was of (src, rows, K) and nothing since wrote src, x16 or sc
        # (the q / k / v projections of one normed input; choice vision.scale_reuse, VISION_SCALE_REUSE=1)
        key = (src, rows, K); last = scaled.get("key")
        reuse = last == key and os.environ.get("VISION_SCALE_REUSE", "0") == "1" and all(
            op[2][-1] not in (B(src), B("x16"), B("sc")) for op in p.ops[scaled["at"]:])
        if not reuse:
            p.launch(rs if K % 8 == 0 else p.k(G.row_scale(K)), [S(rows + "p")], [S(rows + "p"), S(str(K)), B(src), B("sc"), B("x16")])
            scaled.update(key=key, at=len(p.ops))
        gm = p.k(G.gemm(fmt_of(c, wname), K, N))
        p.launch(gm, [S(rows + "p"), S(str(N))], [S(rows + "p"), S(str(K)), S(str(N)), B("x16"), B("sc"), W(wname), B(ybuf)])
        if bias is not None and bias in c["tensors"]:
            ba = p.k(G.bias_act(N, act)); p.launch(ba, [S(rows)], [S(rows), B(ybuf), W(bias), B(ybuf)])
        elif act != "none":
            ew = p.k(G.ew(act)); p.launch(ew, [S(f"{rows}*{N}")], [S(f"{rows}*{N}"), B(ybuf), B(ybuf)])
        if clamp_pref and (clamp_pref + ".output_min") in c["tensors"]:
            cl = p.k(G.clamp()); p.launch(cl, [S(f"{rows}*{N}")], [S(f"{rows}*{N}"), B(ybuf), W(clamp_pref + ".output_min"), W(clamp_pref + ".output_max"), B(ybuf)])
    def norm(xbuf, ybuf, rows, width, mode, w=None, b=None, eps=None, tag=""):
        nk = p.k(G.norm(width, mode, c["eps"] if eps is None else eps, tag))
        p.launch(nk, [S(rows)], [S(rows), B(xbuf)] + ([W(w)] if w else []) + ([W(b)] if b else []) + [B(ybuf)])
    def nscale(xbuf, rows, width, w, b):   # LayerNorm into x16 / sc over the padded rows (choice vision.fuse)
        nk = p.k(G.norm_scale(width, c["eps"]))
        p.launch(nk, [S(rows + "p")], [S(rows + "p"), B(xbuf), W(w), W(b), B("sc"), B("x16")]); scaled.clear()
    def flin(xbuf, K, N, wname, ybuf, rows, epi, bias, NP=None, KW=None):
        """ybuf (+)= epilogue(x16 . W^T + bias) in one GEMM (gen_vision.gemm_epi); xbuf None: x16 / sc hold the input."""
        assert bias in c["tensors"], bias
        if xbuf is not None:
            p.launch(p.k(G.row_scale_vec(K)), [S(rows + "p")], [S(rows + "p"), S(str(K)), B(xbuf), B("sc"), B("x16")]); scaled.clear()
        fmt, n = fmt_of(c, wname), NP or N
        rt = 128 if rows == "T" and fmt != "f16" and n % 128 == 0 and os.environ.get("VISION_GEMM_M128", "0") == "1" else 64
        gm = p.k(G.gemm_epi(fmt, K, N, epi, rt, KW=KW, NP=NP))
        p.launch(gm, [S(rows + "p"), S(str(n))], [S(rows + "p"), S(str(K)), S(str(n)), B("x16"), B("sc"), W(wname), W(bias), B(ybuf)])
    def place(xbuf, rows, k):   # [rows, out] -> slice k of the [rows, out_row] output
        pk_ = p.k(G.place_cols(c["out"], c["out_row"], k * c["out"])); p.launch(pk_, [S(rows)], [S(rows), B(xbuf), B("out")])
    def add(xbuf, ybuf, rows, width):
        ak = p.k(G.ew("add")); p.launch(ak, [S(f"{rows}*{width}")], [S(f"{rows}*{width}"), B(xbuf), B(ybuf), B(xbuf)])
    # --- pixels + patch embedding + positions ---
    order = "block2" if fam in QWEN_VL else "raster"
    def nmode(w):   # LayerNorm when the norm has a bias, else RMSNorm with weight (Qwen2.5-VL)
        return ("ln", w + ".weight", w + ".bias") if w + ".bias" in c["tensors"] else ("rmsw", w + ".weight", None)
    pk = p.k(G.pixels(c["mean"], c["std"], scale2=(fam == "gemma4v")))
    p.launch(pk, [S("n_pix")], [S("n_pix"), B("pix"), B("pixf")])
    hf3d = c.get("patch_layout") == "hf3d"   # the checkpoint's conv3d weight [E, 3, 2, P, P]: both temporal taps in one tensor
    dual = hf3d or "v.patch_embd.weight.1" in c["tensors"]; bias = "v.patch_embd.bias" in c["tensors"]
    pfmt = fmt_of(c, "v.patch_embd.weight"); KP = 3 * P * P
    if fam == MINICPM and os.environ.get("VISION_PATCH_GEMM", "0") == "1" and pfmt == "f32" and E % 64 == 0:
        # K = 3 P^2 (588) is no multiple of 64: im2col and a padded f16 copy of the f32 weight at KP = 640, then the WMMA GEMM
        KPP = -(-KP // 64) * 64
        pw = p.k(G.mcv_pad_weight(E, KP, KPP)); p.launch(pw, [S(str(E))], [S(str(E)), W("v.patch_embd.weight"), B("wp")])
        ik = p.k(G.mcv_im2col(P, KPP)); p.launch(ik, [S("Tp")], [S("Tp"), S("T")] + MCV_GEO_S + [S("img_w"), B("pixf"), B("x16"), B("sc")])
        gm = p.k(G.gemm("f16", KPP, E)); p.launch(gm, [S("Tp"), S(str(E))], [S("Tp"), S(str(KPP)), S(str(E)), B("x16"), B("sc"), B("wp"), B("h")])
        ba = p.k(G.bias_act(E, "none")); p.launch(ba, [S("T")], [S("T"), B("h"), W("v.patch_embd.bias"), B("h")])
    elif fam == MINICPM:
        pe = p.k(G.mcv_patch_embed(P, E, pfmt, bias))
        p.launch(pe, [S("T")], [S("T")] + MCV_GEO_S + [S("img_w"), B("pixf"), W("v.patch_embd.weight"), W("v.patch_embd.bias"), B("h")])
    elif not dual and KP % 64 == 0 and E % 64 == 0 and pfmt in ("f16", "bf16", "f32") and os.environ.get("VISION_PATCH_GEMM", "0") == "1":
        # im2col into the f16 GEMM operand + the WMMA GEMM (the weight [E, 3, P, P] is the GEMM's [N, K] as stored)
        ik = p.k(G.patch_im2col(P, order)); p.launch(ik, [S("Tp")], [S("Tp"), S("T"), S("gw"), S("img_w"), B("pixf"), B("x16"), B("sc")])
        gm = p.k(G.gemm(pfmt, KP, E)); p.launch(gm, [S("Tp"), S(str(E))], [S("Tp"), S(str(KP)), S(str(E)), B("x16"), B("sc"), W("v.patch_embd.weight"), B("h")])
        if bias:
            ba = p.k(G.bias_act(E, "none")); p.launch(ba, [S("T")], [S("T"), B("h"), W("v.patch_embd.bias"), B("h")])
    else:
        pe = p.k(G.patch_embed(P, E, pfmt, order, dual, bias, layout="hf3d" if hf3d else "gguf"))
        p.launch(pe, [S("T")], [S("T"), S("gw"), S("img_w"), B("pixf"), W("v.patch_embd.weight")] + ([W("v.patch_embd.weight.1")] if dual and not hf3d else []) + ([W("v.patch_embd.bias")] if bias else []) + [B("h")])
    if fam == GRANITE:
        _granite(p, c, lin, norm, add)
        return p
    if fam == MINICPM:
        _minicpm(p, c, lin, norm, add, (nscale, flin) if fused(c) else None, bf16(c))
        return p
    if fam == "gemma4v":
        pk2 = p.k(G.pos_xy(E, c["pos_n"])); p.launch(pk2, [S("T")], [S("T"), S("gw"), W("v.position_embd.weight"), B("h")])
    elif "v.position_embd.weight" in c["tensors"]:
        pk2 = p.k(G.pos_interp(E, c["pos_n"], order, align_corners=(fam in QWEN_VL)))
        p.launch(pk2, [S("T")], [S("T"), S("gw"), S("gh"), W("v.position_embd.weight"), B("h")])
    if "v.pre_ln.weight" in c["tensors"]:
        norm("h", "h", "T", E, "ln", "v.pre_ln.weight", "v.pre_ln.bias")
    scale = 1.0 if fam == "gemma4v" else D ** -0.5
    for i in range(c["layers"]):
        b = f"v.blk.{i}."
        if fam == "gemma4v":
            norm("h", "x", "T", E, "rmsw", b + "ln1.weight")
            for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
                lin("x", E, E, b + nm + ".weight", buf, "T", clamp_pref=b + nm)
            norm("q", "q", "T*NH", D, "rmsw", b + "attn_q_norm.weight"); norm("k", "k", "T*NH", D, "rmsw", b + "attn_k_norm.weight")
            norm("v", "v", "T*NH", D, "rms")
            for buf in ("q", "k"):
                rk = p.k(G.rope("gemma_halves", D, NH, E, 0, order)); p.launch(rk, [S("T")], [S("T"), S("gw"), B(buf)])
            ak = p.k(attn_full(D, NH, E, 0, 0, 0, scale)); p.launch(ak, [S("T")], [S("T"), S("gw"), B("q"), B("k"), B("v"), B("o")])
            lin("o", E, E, b + "attn_out.weight", "a", "T", clamp_pref=b + "attn_out")
            norm("a", "a", "T", E, "rmsw", b + "attn_post_norm.weight"); add("h", "a", "T", E)
            norm("h", "x", "T", E, "rmsw", b + "ln2.weight")
            lin("x", E, FF, b + "ffn_gate.weight", "g", "T", clamp_pref=b + "ffn_gate")
            lin("x", E, FF, b + "ffn_up.weight", "f", "T", clamp_pref=b + "ffn_up")
            gk = p.k(G.ew("gate_gelu_tanh")); p.launch(gk, [S(f"T*{FF}")], [S(f"T*{FF}"), B("g"), B("f"), B("f")])
            lin("f", FF, E, b + "ffn_down.weight", "a", "T", clamp_pref=b + "ffn_down")
            norm("a", "a", "T", E, "rmsw", b + "ffn_post_norm.weight"); add("h", "a", "T", E)
        else:
            norm("h", "x", "T", E, *nmode(b + "ln1"))
            if b + "attn_qkv.weight" in c["tensors"]:
                lin("x", E, 3 * E, b + "attn_qkv.weight", "q", "T", bias=b + "attn_qkv.bias")
                for off in (0, E):
                    rk = p.k(G.rope("qwen_vision", D, NH, 3 * E, off, order)); p.launch(rk, [S("T")], [S("T"), S("gw"), B("q")])
                ak = p.k(attn_full(D, NH, 3 * E, 0, E, 2 * E, scale)); p.launch(ak, [S("T")], [S("T"), S("gw"), B("q"), B("q"), B("q"), B("o")])
            else:
                for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
                    lin("x", E, E, b + nm + ".weight", buf, "T", bias=b + nm + ".bias")
                for buf in ("q", "k"):
                    rk = p.k(G.rope("qwen_vision" if fam in QWEN_VL else "normal_halves", D, NH, E, 0, order)); p.launch(rk, [S("T")], [S("T"), S("gw"), B(buf)])
                glob = "window" not in c or (i + 1) % c["wa_pattern"] == 0 or (fam == "muse-glimmer" and i == c["layers"] - 1)
                ak = p.k(attn_full(D, NH, E, 0, 0, 0, scale) if glob else G.attention(D, NH, E, 0, 0, 0, scale, window=c["window"], order=order))
                p.launch(ak, [S("T")], [S("T"), S("gw"), B("q"), B("k"), B("v"), B("o")])
            lin("o", E, E, b + "attn_out.weight", "a", "T", bias=b + "attn_out.bias"); add("h", "a", "T", E)
            norm("h", "x", "T", E, *nmode(b + "ln2"))
            if b + "ffn_gate.weight" in c["tensors"]:   # gated FFN (Qwen2.5-VL: SiLU): act(gate) * up
                lin("x", E, FF, b + "ffn_gate.weight", "g", "T", bias=b + "ffn_gate.bias")
                lin("x", E, FF, b + "ffn_up.weight", "f", "T", bias=b + "ffn_up.bias")
                gk = p.k(G.ew("gate_" + c["act"])); p.launch(gk, [S(f"T*{FF}")], [S(f"T*{FF}"), B("g"), B("f"), B("f")])
            else:
                lin("x", E, FF, b + "ffn_up.weight", "f", "T", act="gelu_erf" if fam == "muse-glimmer" else c["act"], bias=b + "ffn_up.bias")
            lin("f", FF, E, b + "ffn_down.weight", "a", "T", bias=b + "ffn_down.bias"); add("h", "a", "T", E)
        if i in c["deepstack"]:   # this layer's merged output through its own merger, into output slice k + 1
            d = f"v.deepstack.{i}."; k = c["deepstack"].index(i) + 1; wm = E * c["merge"] ** 2
            norm("h", "x", "M", wm, "ln", d + "norm.weight", d + "norm.bias")
            lin("x", wm, c["tensors"][d + "fc1.weight"]["shape"][1], d + "fc1.weight", "m1", "M", act="gelu_tanh", bias=d + "fc1.bias")
            lin("m1", c["tensors"][d + "fc1.weight"]["shape"][1], c["out"], d + "fc2.weight", "dso", "M", bias=d + "fc2.bias")
            place("dso", "M", k)
    # --- merge + projector ---
    m = c["merge"]
    if fam == "gemma4v":
        pk3 = p.k(G.avgpool(E, m, math.sqrt(E))); p.launch(pk3, [S("M")], [S("M"), S("gw"), S("T"), B("h"), B("m_in")])
        if "v.std_bias" in c["tensors"]:
            raise SystemExit("STOP: gemma4v std_bias/std_scale not implemented yet")
        norm("m_in", "m_in", "M", E, "rms")
        lin("m_in", E, c["out"], "mm.input_projection.weight", "out", "M", clamp_pref="mm.input_projection")
    elif fam in QWEN_VL:
        norm("h", "x", "T", E, *nmode("v.post_ln"))
        hid = c["tensors"]["mm.0.weight"]["shape"][1]
        lin("x", 4 * E, hid, "mm.0.weight", "m1", "M", act="gelu_tanh", bias="mm.0.bias")
        if c["deepstack"]:
            lin("m1", hid, c["out"], "mm.2.weight", "dso", "M", bias="mm.2.bias"); place("dso", "M", 0)
        else:
            lin("m1", hid, c["out"], "mm.2.weight", "out", "M", bias="mm.2.bias")
    else:
        norm("h", "x", "T", E, "ln", "v.post_ln.weight", "v.post_ln.bias")
        sk = p.k(G.shuffle(E, m)); p.launch(sk, [S("M")], [S("M"), S("gw"), S("T"), B("x"), B("m_in")])
        h1 = c["tensors"]["mm.0.weight"]["shape"][1]; h2 = c["tensors"]["mm.1.weight"]["shape"][1]
        lin("m_in", E * m * m, h1, "mm.0.weight", "m1", "M", act="gelu_erf")
        lin("m1", h1, h2, "mm.1.weight", "m2", "M", act="gelu_erf")
        lin("m2", h2, c["out"], "mm.2.weight", "out", "M")
    return p

def buffers(c, T, M):
    """Element counts (f32 unless noted) per buffer for T tokens / M merged tokens (rows padded)."""
    Tp = -(-T // 256) * 256; Mp = -(-M // 64) * 64
    return {n: rows_of(r, Tp, Mp) * w for n, (r, w, _) in buffer_exprs(c).items()}

def fused(c):
    """minicpmv4_7 with VISION_FUSE=1 (choice vision.fuse): LayerNorm straight into the row-scaled GEMM operand
    (gen_vision.norm_scale), GEMMs with the bias / GELU / residual add in the epilogue (gen_vision.gemm_epi), the SigLIP FFN
    padded to a 128-multiple width (zero columns) and 8-wide row scales; VISION_GEMM_M128=1 (choice vision.gemm.m128) also
    runs the T-row GEMMs on 128 x 128 tiles."""
    return c["family"] == MINICPM and os.environ.get("VISION_FUSE", "0") == "1" and not any(k.endswith((".input_min", ".output_min")) for k in c["tensors"])

def bf16(c):
    """VISION_BF16=1 (choice vision.bf16, on top of vision.fuse): the SigLIP layers on BF16 activations into BF16 WMMA
    (gen_vbf16: LayerNorm into BF16 rows, one q|k|v GEMM into f16 rows with q scaled, the flash attention into BF16 rows,
    the FFN's GELU output in BF16), no row-scale pass. The ViT merger's downsample MLP too; its
    window attention projections and the projector stay on the fused path."""
    return fused(c) and c["act"] == "gelu_tanh" and os.environ.get("VISION_BF16", "0") == "1" and bf16_weights(c)

def bf16_weights(c):
    """The BF16 path reads its GEMM weights as BF16: every SigLIP layer matrix and the merger's downsample MLP must be stored
    BF16. An F16 or quantized mmproj keeps the fused path (the choice does not apply) instead of misreading its weights."""
    mats = [t for n, t in c["tensors"].items() if n.endswith(".weight") and len(t["shape"]) == 2
            and (n.startswith("v.blk.") or n.startswith("v.vit_merger.ds_ffn"))]
    return c.get("fmt") == "bf16" and bool(mats) and all(t["type"] == "BF16" for t in mats)

def bf16_tiles():
    """VISION_BF16_BM (choice vision.bf16.bm): GEMM rows per tile as 'T wide, T narrow, T1 wide, T1 narrow' (narrow: the
    1152-wide outputs, the out and down projections; T1: the layers after the merger, rows padded to 128)."""
    t = [int(x) for x in (os.environ.get("VISION_BF16_BM", "256,128,128,64") or "256,128,128,64").split(",")]
    assert len(t) == 4 and all(x in (64, 128, 256) for x in t) and max(t[2:]) <= 128, t
    return t

def bf16_attn():
    """VISION_BF16_FA (choice vision.bf16.fa): the flash attention's queries per workgroup and keys per block for the T rows
    and the T1 rows, 'QW,KB,QW1,KB1'."""
    t = [int(x) for x in (os.environ.get("VISION_BF16_FA", "128,64,64,32") or "128,64,64,32").split(",")]
    assert len(t) == 4 and t[0] in (64, 128) and t[2] in (64, 128) and t[1] in (32, 64) and t[3] in (32, 64), t
    return t

def ffn_padded(c):
    return -(-c["ffn"] // 128) * 128

def ds_padded(c):
    return -(-c["ds_ffn"] // 128) * 128

def rows_of(r, Tp, Mp):
    """A buffer's rows: 'Tp' / 'Mp' (padded tokens / merged rows) or 'c1' (one fixed-size row)."""
    return {"Tp": Tp, "Mp": Mp, "c1": 1}[r]

def buffer_exprs(c):
    """name -> (rows variable 'Tp' | 'Mp' | 'c1', width in elements, bytes per element) for the command program."""
    E, FF = c["E"], c["ffn"]
    mats = ["mm.0.weight", "mm.1.weight"] + [f"v.deepstack.{i}.fc1.weight" for i in c.get("deepstack", [])]
    hid = max([c["tensors"][n]["shape"][1] for n in mats if n in c["tensors"]] + [1])
    wide = max(FF, 3 * E, E * c["merge"] ** 2, hid, c["out"])
    xw = 4 * E if c["family"] in QWEN_VL else E
    b = dict(h=("Tp", E, 4), x=("Tp", xw, 4), q=("Tp", 3 * E, 4), k=("Tp", E, 4), v=("Tp", E, 4), o=("Tp", E, 4), a=("Tp", E, 4),
             f=("Tp", FF, 4), g=("Tp", FF, 4), xs=("Tp", wide, 4), x16=("Tp", wide, 2), sc=("Tp", 2, 4),
             m_in=("Mp", E * c["merge"] ** 2, 4), m1=("Mp", hid, 4), m2=("Mp", hid, 4), out=("Mp", c.get("out_row", c["out"]), 4))
    if c.get("deepstack"):   # one projection's rows before they are placed in the wide output row
        b["dso"] = ("Mp", c["out"], 4)
    if c["family"] == MINICPM:   # ds_ffn_up's [T/4, 4 FF] rows fill f, the merges read h / x as [T/4, 4E] / [T/16, 16E]
        b.update(m_in=("Mp", 4 * E, 4), m1=("Mp", 4 * E, 4), out=("Mp", c["out"], 4))
        b["wp"] = ("c1", E * -(-3 * c["patch"] ** 2 // 64) * 64, 2)   # the padded f16 patch weight (vision.patch_gemm)
        if fused(c):   # the FFN's zero-padded columns (gen_vision.gemm_epi's NP / KW)
            b["f"] = ("Tp", max(FF, ffn_padded(c)), 4); b["x16"] = ("Tp", max(wide, ffn_padded(c)), 2)
        if bf16(c):   # BF16 GEMM operands, the f16 q|k|v rows, the attention's BF16 output (vision.bf16)
            b.update(xb=("Tp", E, 2), qkvh=("Tp", 3 * E, 2), ob=("Tp", E, 2), fb=("Tp", ffn_padded(c), 2))
            # the merger's downsample MLP on [T1q, 4E] / [T1q, ds_ffn padded] BF16 rows (Tp >= 2 * T1q)
            b.update(xm=("Tp", 2 * E, 2), fm=("Tp", -(-ds_padded(c) // 2), 2))
    if c["family"] == GRANITE:   # the kept feature layers and the QFormer keys (T rows), the QFormer query side (M rows)
        for l in sorted({l for l in c["feature_layers"] if l != c["layers"] - 1}):
            b[f"l{l}"] = ("Tp", E, 4)
        b["ein"] = ("Tp", E, 4)
        for n in ("qi", "qn", "sq", "sk", "sv", "so", "sa", "ca", "fd"):
            b[n] = ("Mp", E, 4)
        b["fu"] = ("Mp", c["qf_ffn"], 4); b["dso"] = ("Mp", c["out"], 4)
        for n in ("m_in", "m1", "m2", "g"):
            del b[n]
    return b

def _granite(p, c, lin, norm, add):
    """granite4_vision after the patch embedding of the stacked tiles (T = tiles * side^2 tokens, M = tiles * out_side^2
    rows): per-tile positions, the SigLIP layers with per-tile attention (no rotary, no pre/post norm), the feature
    layers kept, one WindowQFormer block per (feature layer, spatial offset) into its slice of the tile rows, then the
    anyres assembly into the image's rows (R: overview, the unpadded grid rows, a newline row after each)."""
    E, NH, D, FF = c["E"], c["NH"], c["D"], c["ffn"]; side = c["tile"] // c["patch"]; n = side * side
    W = lambda x: ("W", x); B = lambda x: ("B", x); S = lambda x: ("S", x)
    pk = p.k(G.pos_tile(E, n)); p.launch(pk, [S("T")], [S("T"), W("v.position_embd.weight"), B("h")])
    last = c["layers"] - 1; keep = sorted({l for l in c["feature_layers"] if l != last})
    for i in range(c["layers"]):
        b = f"v.blk.{i}."
        norm("h", "x", "T", E, "ln", b + "ln1.weight", b + "ln1.bias")
        for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
            lin("x", E, E, b + nm + ".weight", buf, "T", bias=b + nm + ".bias")
        wm = n % 64 == 0 and os.environ.get("VISION_ATTN_WMMA", "0") == "1"   # the WMMA segment attention (choice vision.attn.wmma, VISION_ATTN_WMMA=1)
        ak = p.k(G.attention_seg_wmma(D, NH, E, D ** -0.5, n, n) if wm else G.attention_seg_lds(D, NH, E, D ** -0.5, n, n) if n % 64 == 0
                 else G.attention(D, NH, E, 0, 0, 0, D ** -0.5, qseg=n, kseg=n))
        p.launch(ak, [S("T")], [S("T"), S("gw"), B("q"), B("k"), B("v"), B("o")])
        lin("o", E, E, b + "attn_out.weight", "a", "T", bias=b + "attn_out.bias"); add("h", "a", "T", E)
        norm("h", "x", "T", E, "ln", b + "ln2.weight", b + "ln2.bias")
        lin("x", E, FF, b + "ffn_up.weight", "f", "T", act=c["act"], bias=b + "ffn_up.bias")
        lin("f", FF, E, b + "ffn_down.weight", "a", "T", bias=b + "ffn_down.bias"); add("h", "a", "T", E)
        if i in keep:
            ck = p.k(G.copy()); p.launch(ck, [S(f"T*{E}")], [S(f"T*{E}"), B("h"), B(f"l{i}")])
    hq, qe, win, qs, QF, out = c["qf_head"], c["qf_eps"], c["qf_window"], c["qf_query"], c["qf_ffn"], c["out"]
    for bi, (layer, off) in enumerate(zip(c["feature_layers"], c["spatial_offsets"])):
        b = f"v.proj_blk.{bi}."
        norm("h" if layer == last else f"l{layer}", "x", "T", E, "ln", b + "norm.weight", b + "norm.bias")
        gk = p.k(G.qf_gather(E, side, win, "copy")); p.launch(gk, [S("T")], [S("T"), B("x"), W(b + "img_pos"), B("ein")])
        gk = p.k(G.qf_gather(E, side, qs, "avg" if off < 0 else f"pick{off}")); p.launch(gk, [S("M")], [S("M"), B("x"), W(b + "query"), B("qi")])
        norm("qi", "qn", "M", E, "ln", b + "post_norm.weight", b + "post_norm.bias", eps=qe, tag="_qf")
        for nm, buf in (("self_attn_q", "sq"), ("self_attn_k", "sk"), ("self_attn_v", "sv")):
            lin("qn", E, E, b + nm + ".weight", buf, "M", bias=b + nm + ".bias")
        ak = p.k(G.attention(hq, E // hq, E, 0, 0, 0, hq ** -0.5, qseg=qs * qs, kseg=qs * qs))
        p.launch(ak, [S("M")], [S("M"), S("gw"), B("sq"), B("sk"), B("sv"), B("so")])
        lin("so", E, E, b + "self_attn_out.weight", "sa", "M", bias=b + "self_attn_out.bias"); add("sa", "qn", "M", E)
        norm("sa", "sa", "M", E, "ln", b + "self_attn_norm.weight", b + "self_attn_norm.bias", eps=qe, tag="_qf")
        lin("sa", E, E, b + "cross_attn_q.weight", "sq", "M", bias=b + "cross_attn_q.bias")
        lin("ein", E, E, b + "cross_attn_k.weight", "k", "T", bias=b + "cross_attn_k.bias")
        lin("ein", E, E, b + "cross_attn_v.weight", "v", "T", bias=b + "cross_attn_v.bias")
        ak = p.k(G.attention(hq, E // hq, E, 0, 0, 0, hq ** -0.5, qseg=qs * qs, kseg=win * win))
        p.launch(ak, [S("M")], [S("M"), S("gw"), B("sq"), B("k"), B("v"), B("so")])
        lin("so", E, E, b + "cross_attn_out.weight", "ca", "M", bias=b + "cross_attn_out.bias"); add("ca", "sa", "M", E)
        norm("ca", "ca", "M", E, "ln", b + "cross_attn_norm.weight", b + "cross_attn_norm.bias", eps=qe, tag="_qf")
        lin("ca", E, QF, b + "ffn_up.weight", "fu", "M", act="gelu_erf", bias=b + "ffn_up.bias")
        lin("fu", QF, E, b + "ffn_down.weight", "fd", "M", bias=b + "ffn_down.bias"); add("fd", "ca", "M", E)
        norm("fd", "fd", "M", E, "ln", b + "ffn_norm.weight", b + "ffn_norm.bias", eps=qe, tag="_qf")
        lin("fd", E, out, b + "linear.weight", "dso", "M", bias=b + "linear.bias")
        pp = p.k(G.place_perm(out, c["out_row"], bi * out, c["out_side"], qs)); p.launch(pp, [S("M")], [S("M"), B("dso"), B("out")])
    ak = p.k(G.anyres_assemble(c["out_row"], c["tensors"]["v.image_newline"]["shape"][0], c["out_side"]))
    p.launch(ak, [S("R")], [S("R"), S("gx"), S("uw"), S("uox"), S("uoy"), B("out"), W("v.image_newline"), B("final")])

def _minicpm(p, c, lin, norm, add, fz=None, bf=False):
    """minicpmv4_7 after the patch embedding of the stacked tiles (the overview's tov tokens, then ns slices of tsl, each
    tile in gen_vision.mcv_order_code's block4 order so both 2x2 merges are row reshapes): bucketed positions, layers
    0..ins with per-tile attention, the ViT merger (2x2 window attention + residual, the 2x2 downsample MLP plus the mean of
    the 4 rows), the remaining layers on T1 = T/4 tokens, post LayerNorm, the 2x2 merger MLP (M = T/16 rows) and the image's
    rows with the separators (R rows, gen_vision.mcv_assemble) straight into the output."""
    E, NH, D, FF = c["E"], c["NH"], c["D"], c["ffn"]; sc = D ** -0.5
    W = lambda x: ("W", x); B = lambda x: ("B", x); S = lambda x: ("S", x)
    pk = p.k(G.mcv_pos(E, c["pos_n"])); p.launch(pk, [S("T")], [S("T")] + MCV_GEO_S + [W("v.position_embd.weight"), B("h")])
    wm = os.environ.get("VISION_ATTN_WMMA", "0") == "1"   # the WMMA tile attention (choice vision.attn.wmma)
    EPI = {"gelu_tanh": "bias_gelu_tanh", "gelu_erf": "bias_gelu_erf", "none": "bias"}
    def attn_tiles(rows, tov, tsl):
        kb = int(os.environ.get("VISION_ATTN_KB", "32") or 32)   # keys per block (choice vision.attn.kb)
        ak = p.k(G.mcv_attention_wmma(D, NH, E, sc, KB=kb) if wm else G.mcv_attention(D, NH, E, sc))
        p.launch(ak, [S(rows), S(tov), S(tsl)] if wm else [S(rows)], [S(rows), S(tov), S(tsl), B("q"), B("k"), B("v"), B("o")])
    def layer_fused(b, rows, tov, tsl):   # choice vision.fuse: 7 launches + attention per layer
        nscale, flin = fz
        nscale("h", rows, E, b + "ln1.weight", b + "ln1.bias")
        for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
            flin(None, E, E, b + nm + ".weight", buf, rows, "bias", b + nm + ".bias")
        attn_tiles(rows, tov, tsl)
        flin("o", E, E, b + "attn_out.weight", "h", rows, "bias_acc", b + "attn_out.bias")
        nscale("h", rows, E, b + "ln2.weight", b + "ln2.bias")
        FP = ffn_padded(c)
        flin(None, E, FF, b + "ffn_up.weight", "f", rows, EPI[c["act"]], b + "ffn_up.bias", NP=FP if FP != FF else None)
        flin("f", FP, E, b + "ffn_down.weight", "h", rows, "bias_acc", b + "ffn_down.bias", KW=FF if FP != FF else None)
    def layer_bf16(b, rows, tov, tsl):   # choice vision.bf16: 7 launches per layer, BF16 operands, no row scale
        tw, tn, t1w, t1n = bf16_tiles(); qw, kb, qw1, kb1 = bf16_attn()
        rp, bw, bn = ("Tp", tw, tn) if rows == "T" else ("T1q", t1w, t1n)
        FP = ffn_padded(c)
        def nb(ln):
            p.launch(p.k(BV.norm_bf16(E, c["eps"])), [S(rp)], [S(rp), B("h"), W(b + ln + ".weight"), W(b + ln + ".bias"), B("xb")])
        def gm(kern, ncols, x, ws, bs, y):
            p.launch(p.k(kern), [S(rp), S(str(ncols))], [S(rp), B(x)] + [W(w) for w in ws] + [W(w) for w in bs] + [B(y)])
        nb("ln1")
        qkv = [b + f"attn_{n}" for n in "qkv"]
        gm(BV.bgemm(E, E, "bias", bw, "f16", nw=3, qscale=sc), 3 * E, "xb", [n + ".weight" for n in qkv], [n + ".bias" for n in qkv], "qkvh")
        q_, k_ = (qw, kb) if rows == "T" else (qw1, kb1)
        p.launch(p.k(BV.fa(D, NH, 3 * E, QW=q_, KB=k_)), [S(rows), S(tov), S(tsl)], [S(rows), S(tov), S(tsl), B("qkvh"), B("ob")])
        gm(BV.bgemm(E, E, "bias_acc", bn), E, "ob", [b + "attn_out.weight"], [b + "attn_out.bias"], "h")
        nb("ln2")
        gm(BV.bgemm(E, FF, "bias_gelu_tanh", bw, "bf16", NP=FP if FP != FF else None), FP, "xb", [b + "ffn_up.weight"], [b + "ffn_up.bias"], "fb")
        gm(BV.bgemm(FP, E, "bias_acc", bn, KW=FF if FP != FF else None), E, "fb", [b + "ffn_down.weight"], [b + "ffn_down.bias"], "h")
    def layer(i, rows, tov, tsl):
        b = f"v.blk.{i}."
        if bf:
            return layer_bf16(b, rows, tov, tsl)
        if fz:
            return layer_fused(b, rows, tov, tsl)
        norm("h", "x", rows, E, "ln", b + "ln1.weight", b + "ln1.bias")
        for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
            lin("x", E, E, b + nm + ".weight", buf, rows, bias=b + nm + ".bias")
        ak = p.k(G.mcv_attention_wmma(D, NH, E, sc) if wm else G.mcv_attention(D, NH, E, sc))
        p.launch(ak, [S(rows), S(tov), S(tsl)] if wm else [S(rows)], [S(rows), S(tov), S(tsl), B("q"), B("k"), B("v"), B("o")])
        lin("o", E, E, b + "attn_out.weight", "a", rows, bias=b + "attn_out.bias"); add("h", "a", rows, E)
        norm("h", "x", rows, E, "ln", b + "ln2.weight", b + "ln2.bias")
        lin("x", E, FF, b + "ffn_up.weight", "f", rows, act=c["act"], bias=b + "ffn_up.bias")
        lin("f", FF, E, b + "ffn_down.weight", "a", rows, bias=b + "ffn_down.bias"); add("h", "a", rows, E)
    for i in range(c["ins"] + 1):
        layer(i, "T", "tov", "tsl")
    m = "v.vit_merger."
    win = lambda: p.launch(p.k(G.attention(D, NH, E, 0, 0, 0, sc, qseg=4, kseg=4)), [S("T")], [S("T"), S("gw"), B("q"), B("k"), B("v"), B("o")])   # 2x2 windows = 4 consecutive tokens
    if fz:
        nscale, flin = fz
        nscale("h", "T", E, m + "ln1.weight", m + "ln1.bias")
        for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
            flin(None, E, E, m + nm + ".weight", buf, "T", "bias", m + nm + ".bias")
        win()
        flin("o", E, E, m + "attn_out.weight", "h", "T", "bias_acc", m + "attn_out.bias")
        if bf:   # vision.bf16: the downsample MLP on BF16 WMMA too (T1 rows on 128-row tiles; the norm writes rows < T1)
            DF, DP_ = c["ds_ffn"], ds_padded(c); bm = bf16_tiles()[2]
            p.launch(p.k(BV.norm_bf16(4 * E, c["eps"])), [S("T1")], [S("T1"), B("h"), W(m + "ds_ln.weight"), W(m + "ds_ln.bias"), B("xm")])
            p.launch(p.k(BV.bgemm(4 * E, DF, "bias_gelu_tanh", bm, "bf16", NP=DP_ if DP_ != DF else None)), [S("T1q"), S(str(DP_))],
                     [S("T1q"), B("xm"), W(m + "ds_ffn_up.weight"), W(m + "ds_ffn_up.bias"), B("fm")])
            p.launch(p.k(BV.bgemm(DP_, E, "bias", bm, KW=DF if DP_ != DF else None)), [S("T1q"), S(str(E))],
                     [S("T1q"), B("fm"), W(m + "ds_ffn_down.weight"), W(m + "ds_ffn_down.bias"), B("a")])
        else:
            nscale("h", "T1", 4 * E, m + "ds_ln.weight", m + "ds_ln.bias")
            flin(None, 4 * E, c["ds_ffn"], m + "ds_ffn_up.weight", "f", "T1", "bias_gelu_tanh", m + "ds_ffn_up.bias")
            flin("f", c["ds_ffn"], E, m + "ds_ffn_down.weight", "a", "T1", "bias", m + "ds_ffn_down.bias")
    else:
        norm("h", "x", "T", E, "ln", m + "ln1.weight", m + "ln1.bias")
        for nm, buf in (("attn_q", "q"), ("attn_k", "k"), ("attn_v", "v")):
            lin("x", E, E, m + nm + ".weight", buf, "T", bias=m + nm + ".bias")
        win()
        lin("o", E, E, m + "attn_out.weight", "a", "T", bias=m + "attn_out.bias"); add("h", "a", "T", E)
        norm("h", "x", "T1", 4 * E, "ln", m + "ds_ln.weight", m + "ds_ln.bias")
        lin("x", 4 * E, c["ds_ffn"], m + "ds_ffn_up.weight", "f", "T1", act="gelu_tanh", bias=m + "ds_ffn_up.bias")
        lin("f", c["ds_ffn"], E, m + "ds_ffn_down.weight", "a", "T1", bias=m + "ds_ffn_down.bias")
    mk = p.k(G.mcv_mean4_add(E)); p.launch(mk, [S("T1")], [S("T1"), B("h"), B("a")])
    ck = p.k(G.copy()); p.launch(ck, [S(f"T1*{E}")], [S(f"T1*{E}"), B("a"), B("h")])
    for i in range(c["ins"] + 1, c["layers"]):
        layer(i, "T1", "tov1", "tsl1")
    norm("h", "x", "T1", E, "ln", "v.post_ln.weight", "v.post_ln.bias")
    up = c["tensors"]["mm.up.weight"]["shape"][1]
    if fz:
        nscale, flin = fz
        nscale("x", "M", 4 * E, "mm.input_norm.weight", "mm.input_norm.bias")
        flin(None, 4 * E, up, "mm.up.weight", "m1", "M", "bias_gelu_erf", "mm.up.bias")
        flin("m1", up, c["out"], "mm.down.weight", "out", "M", "bias", "mm.down.bias")
    else:
        norm("x", "m_in", "M", 4 * E, "ln", "mm.input_norm.weight", "mm.input_norm.bias")
        lin("m_in", 4 * E, up, "mm.up.weight", "m1", "M", act="gelu_erf", bias="mm.up.bias")
        lin("m1", up, c["out"], "mm.down.weight", "out", "M", bias="mm.down.bias")
    ak = p.k(G.mcv_assemble(c["out"]))
    p.launch(ak, [S("R")], [S("R"), S("mov"), S("msl"), S("gx"), S("ns"), B("out"), W("v.tok_embd_sep"), B("final")])
