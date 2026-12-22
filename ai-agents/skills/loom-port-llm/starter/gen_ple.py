"""Per-layer n-gram embedding (PLE) kernels for qwen4exp-style models (Qwen4-35B-A3B; Flash-Next geometry shape-checks).

Reconstructs the hand-built qwen4exp fork's PLE kernels as generator code. For the Qwen4-35B-A3B geometry (`QWEN4_35B`)
emit() reproduces the fork's items byte for byte (after .strip()). Math reference: llama.cpp qwen4exp.cpp
(llm_graph_input_qwen4exp_ple::set_input, build_inp_ple, build_ple).

Pipeline for the PLE layer l (the fork's llm_advance / llm_verify, after layer l-1's FFN and g_hc_post_pin_x16):
  1. emb  = g_ple_embed      n-gram hash -> 16 table rows per token -> emb[t, ple_dim] (f32, written into the H-wide %h)
  2. key  = ple_key  @ emb   (HC*H wide, main's GEMM/matvec path),  value = ple_value @ emb  (H wide)
  3. g_ple_gate_norm(_x16)   per (token, stream): gate = sigmoid(ssqrt(<rms(key)*nk, rms(x)*nq> / sqrt(H)));
                             gv = value * gate (broadcast over the HC streams); gvn = rms(gv)*nc
  4. g_ple_conv_add(_x16)    x += gv + silu(causal depthwise conv of gvn, kernel K, dilation ngram)   (history from the
                             GDN arena slot of the span's row)
  5. g_ple_commit            per span: write the last (K-1)*ngram gvn rows and the last ngram-1 token ids (+1) back.
Strix Halo binds the whole Q5_0 table (resident). The R9700 fork streams it: before the target stage the controller runs
the `llm_ple_requests` stage (g_token_info, g_ple_zero_cnt, g_ple_req, g_ple_finish_cnt), which probes a device-side
direct-mapped row cache in the residual allocation and writes one read_indirect record per miss; the controller reads
the misses from the GGUF (parameters.file + experimental.hal.file read_indirect) and joins, then g_ple_embed (R9700
variant) dequantises from the cache / staging rows. See stream_layout(), stream_commands().

Public API
  emit(name, geo, target="strix"|"r9700") -> str    kernel text of a launched kernel (flags parsed from the name)
  names(geo, target) -> list                           kernels this module supports for that target
  stream_layout(geo) -> dict                           R9700 residual-buffer layout (offsets in bytes)
  stream_commands(geo) -> dict                         R9700 program text pieces (llm.loom command, prepare, control, storage)
  geometry(cfg, arena_base=None) -> geo                geo from an llm_config.json dict: the generic config (cfg["ple_ngram"], cfg["hc"],
                                                       cfg["gdn"], cfg["recurrent_layers"], cfg["vision"]) or the fork's cfg["ple"]
  slot_bytes(geo) -> int                               bytes the PLE history needs in one recurrent-arena slot (256-aligned)
  ref_<kernel>(...)                                    numpy references (see docstrings)

geo keys
  hidden H, hc HC, eps (f32 rms eps, as a Python float)
  ple_ngram (3), ple_heads_per_ngram (8), ple_head_dim (128), ple_conv_kernel (4), ple_eos (eos token id)
  ple_multipliers [ngram] , ple_head_offsets [n_heads], ple_head_vocab [n_heads]   (GGUF qwen4exp.ple.*)
  ple_table_rows       the table tensor's row count (GGUF shape[1]; R9700 file window)
  ple_arena_base       byte offset of the PLE history inside a recurrent-arena slot; default = gdn_arena_bytes(geo)
                       (needs layers, full_attention_interval, ssm_conv_kernel, ssm_k_heads, ssm_v_heads, ssm_head_k, ssm_head_v)
  vision (False), ple_image_token (248056)
                       vision=True: the program has a vision projector, so an epoch with media has a %tokens buffer of
                       8-word records per token (metadata word 2 != 0 marks it; word 0 = token id, word 1 = feature byte
                       offset, nonzero = image feature row). Every token-id read (g_ple_embed Strix / g_ple_req hash,
                       g_ple_commit's stored ids) then reads word 0 at stride 8 (stride 1 when not mixed) and uses
                       ple_image_token for image positions, as llama.cpp's tok_of does. No launch argument changes:
                       all three kernels already take %metadata (g_ple_embed/g_ple_req: ..., %metadata, %info, %origins,
                       %arena, %tok_ids, ...; g_ple_commit: ..., %metadata, %origins, %arena, %tok_ids, %gvn).
  g_ple_commit skips spans that do not publish (flag bit 4, @g_gdn_publish), so speculative verify spans leave the slot alone;
  all its span info comes from the %metadata argument (a draft replay passes its %replay packet there).
  Context semantics (llama.cpp set_input): ctx0 = the token itself (its own EOS does NOT cut); t1 = its predecessor
  (EOS when missing); t2 = EOS when t1 is EOS/missing, else the one before it (EOS when missing). Stored context ids
  are raw ids (+1); the cut is applied on read.
  R9700 only: stage_tokens (largest epoch token count the residual is sized for, 2048), ple_smap_tokens (4096),
              ple_cache_slots_log2 (19), ple_file_head_offsets ([0]*n_heads)
"""
import math

import numpy as np

# ---- design constants (not geometry) ----
WG = 256            # workgroup size of the channel-parallel kernels (gate_norm max, conv_add, commit, R9700 embed target)
VEC = 4             # f32 vector width
QK = 32             # Q5_0 block size: elements per block = lanes of the Strix embed workgroup
Q5_BLOCK = 22       # Q5_0 block bytes: f16 d, u32 qh, 16 x u8 qs
Q5_QH_AT, Q5_QS_AT = 2, 6
TOKENS_MAX = 8192   # main's epoch token / span ceiling (index.assume ranges)
HIST_SKIP = 64      # bytes before the conv history in the PLE arena slot: the last ngram-1 token ids (+1, 0 = none)
QUADS = 4           # R9700 embed: threads per Q5_0 block (each does 4 low + 4 high elements)
RECORD = 64         # read_indirect record stride (8 x i64; words 0..2 = file offset, buffer offset, length)
REQ_HDR = 64        # request root: u64 count at 0 (i32 atomic counter at 8), records from byte 64
RES_SLACK_ROWS = 64 # residual rows past the stage maximum (tp = t rounded up to 64)

QWEN4_35B = {
    "hidden": 2048, "hc": 4, "rank": 256, "eps": 9.999999974752427e-07,
    "layers": 40, "full_attention_interval": 4, "ssm_conv_kernel": 4, "ssm_k_heads": 16, "ssm_v_heads": 32,
    "ssm_head_k": 128, "ssm_head_v": 128,
    "ple_ngram": 3, "ple_heads_per_ngram": 8, "ple_head_dim": 128, "ple_conv_kernel": 4, "ple_eos": 248044,
    "ple_multipliers": [23703573157769, 20109073645365, 8052911324071],
    "ple_head_offsets": [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183,
                         100001412, 110001659, 120001912, 130002173, 140002444, 150002747],
    "ple_head_vocab": [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229,
                       10000247, 10000253, 10000261, 10000271, 10000303, 10000339],
    "ple_table_rows": 160003584, "ple_image_token": 248056, "vision": False,
    "stage_tokens": 2048, "ple_smap_tokens": 4096, "ple_cache_slots_log2": 19,
}

# Qwen3.8-Flash-Next (unsloth GGUF): H 2560, rank 320, 48 layers, GDN 16 k heads / 48 v heads, PLE head_dim 160. Its real
# table is IQ4_NL (the template package decodes it); here it stands in as Q5_0 to shape-check these kernels.
FLASH_NEXT = dict(QWEN4_35B, **{
    "hidden": 2560, "rank": 320, "layers": 48, "ssm_v_heads": 48, "ple_head_dim": 160,
    "ple_head_offsets": [0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455,
                         200000548, 220000655, 240000802, 260000955, 280001114, 300001275],
    "ple_head_vocab": [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093,
                       20000107, 20000147, 20000153, 20000159, 20000161, 20000171],
    "ple_table_rows": 320001536,
})

LAUNCHED = {"strix": ["g_ple_embed", "g_ple_gate_norm_x16", "g_ple_conv_add_x16", "g_ple_commit"],
            "r9700": ["g_ple_embed", "g_ple_gate_norm_x16", "g_ple_conv_add_x16", "g_ple_commit",
                      "g_ple_req", "g_ple_zero_cnt", "g_ple_finish_cnt"]}
# the f32-residual twins (unlaunched library kernels in the fork) fall out of the same functions
LIBRARY = ["g_ple_gate_norm", "g_ple_conv_add"]


# ---------------------------------------------------------------- geometry
def gdn_arena_bytes(geo):
    """Bytes of every gated-delta-net layer's state in one recurrent-arena slot (conv history f32 + recurrent state f32):
    the PLE history follows them (the fork's %ple_base)."""
    n_gdn = geo.get("n_gdn")
    if n_gdn is None:
        n_gdn = sum(1 for l in range(geo["layers"]) if (l + 1) % geo["full_attention_interval"] != 0)
    conv_dim = 2 * geo["ssm_k_heads"] * geo["ssm_head_k"] + geo["ssm_v_heads"] * geo["ssm_head_v"]
    per = (geo["ssm_conv_kernel"] - 1) * conv_dim * 4 + geo["ssm_v_heads"] * geo["ssm_head_k"] * geo["ssm_head_v"] * 4
    return n_gdn * per


def geometry(cfg, arena_base=None):
    """geo from an llm_config.json dict. Reads the generic config (cfg["ple_ngram"], cfg["hc"], cfg["gdn"],
    cfg["recurrent_layers"], cfg["vision"], cfg["layers"], cfg["hidden"], cfg["rms_eps"]) when "ple_ngram" is present,
    else the fork's cfg["ple"] block (+ arch_meta). `arena_base` (byte offset of the PLE history inside a recurrent slot,
    computed by the caller from the real GDN slot layout) sets geo["ple_arena_base"]; without it _d defaults to
    gdn_arena_bytes(geo)."""
    geo = dict(QWEN4_35B)
    if "ple_ngram" in cfg:
        p = cfg["ple_ngram"]
        geo.update(hidden=cfg["hidden"], eps=cfg["rms_eps"], layers=cfg["layers"],
                   ple_ngram=p["ngram_size"], ple_heads_per_ngram=p["heads_per_ngram"], ple_head_dim=p["head_dim"],
                   ple_conv_kernel=p["conv_kernel"], ple_eos=p["eos_token_id"], ple_multipliers=list(p["multipliers"]),
                   ple_head_vocab=list(p["head_vocab_sizes"]), ple_table_rows=p["rows"],
                   ple_image_token=p.get("image_token_id", geo["ple_image_token"]), vision=bool(cfg.get("vision")))
        geo["ple_head_offsets"] = (list(p["head_offsets"]) if "head_offsets" in p else
                                   [int(x) for x in np.concatenate([[0], np.cumsum(p["head_vocab_sizes"][:-1])])])
        if "hc" in cfg:
            geo.update(hc=cfg["hc"]["count"], rank=cfg["hc"]["rank"])
        if "gdn" in cfg:
            q = cfg["gdn"]
            geo.update(ssm_conv_kernel=q["conv_kernel"], ssm_k_heads=q["k_heads"], ssm_v_heads=q["v_heads"],
                       ssm_head_k=q["head_k"], ssm_head_v=q["head_v"])
        if "recurrent_layers" in cfg:
            geo["n_gdn"] = len(cfg["recurrent_layers"])
        if arena_base is not None:
            geo["ple_arena_base"] = arena_base
        return geo
    p = cfg["ple"]
    m = cfg.get("arch_meta", {})
    geo.update(hidden=cfg["hidden"], eps=cfg["rms_eps"], layers=cfg["layers"],
               ple_ngram=p["ngram_size"], ple_heads_per_ngram=p["heads_per_ngram"], ple_head_dim=p["head_dim"],
               ple_conv_kernel=p["conv_kernel"], ple_eos=p["eos_token_id"], ple_multipliers=list(p["multipliers"]),
               ple_head_vocab=list(p["head_vocab_sizes"]))
    if "head_offsets" in p:
        geo["ple_head_offsets"] = list(p["head_offsets"])
    else:
        geo["ple_head_offsets"] = [int(x) for x in np.concatenate([[0], np.cumsum(p["head_vocab_sizes"][:-1])])]
    for k, mk in (("hc", "hyper_connection.count"), ("rank", "hyper_connection.low_rank"),
                  ("full_attention_interval", "full_attention_interval"), ("ssm_conv_kernel", "ssm.conv_kernel")):
        if mk in m:
            geo[k] = m[mk]
    if arena_base is not None:
        geo["ple_arena_base"] = arena_base
    return geo


def slot_bytes(geo):
    """Bytes one recurrent-arena slot needs for the PLE state past ple_arena_base: the HIST_SKIP-byte header (the last
    ngram-1 token ids, +1) then (conv_kernel-1)*ngram history rows of HC*H f32 (what g_ple_conv_add reads and
    g_ple_commit writes), rounded up to 256."""
    hist = (geo["ple_conv_kernel"] - 1) * geo["ple_ngram"]
    n = HIST_SKIP + hist * geo["hc"] * geo["hidden"] * 4
    return (n + 255) // 256 * 256


def _d(geo):
    """Derived quantities + the geometry assumptions the kernels make."""
    g = dict(geo)
    H, HC = g["hidden"], g["hc"]
    g["n_heads"] = (g["ple_ngram"] - 1) * g["ple_heads_per_ngram"]
    g["ple_dim"] = g["n_heads"] * g["ple_head_dim"]
    g["hch"] = HC * H
    g["blocks"] = g["ple_head_dim"] // QK
    g["row_bytes"] = g["blocks"] * Q5_BLOCK
    g["hist"] = (g["ple_conv_kernel"] - 1) * g["ple_ngram"]
    g["used_rows"] = max(o + v for o, v in zip(g["ple_head_offsets"], g["ple_head_vocab"]))
    g.setdefault("vision", False)
    g.setdefault("ple_image_token", 248056)
    g.setdefault("ple_arena_base", gdn_arena_bytes(g))
    g.setdefault("ple_file_head_offsets", [0] * g["n_heads"])
    assert g["ple_ngram"] == 3, "PLE kernels hard-code the fork's 3-gram context (two predecessor ids t1, t2)"
    assert len(g["ple_multipliers"]) == g["ple_ngram"], "one hash multiplier per n-gram position"
    assert len(g["ple_head_offsets"]) == len(g["ple_head_vocab"]) == g["n_heads"], "per-head offsets/vocab sizes"
    assert g["ple_head_dim"] % QK == 0, "PLE head_dim must be whole Q5_0 blocks (32)"
    assert g["ple_dim"] == H, "the fork writes emb into the H-wide %h buffer and runs ple_key/ple_value with K = H"
    assert g["hch"] % WG == 0, "HC*H must be a multiple of the 256-thread conv/commit workgroup"
    assert H % VEC == 0, "H must be a multiple of the vector width 4"
    assert (g["ple_ngram"] - 1) * 4 <= HIST_SKIP, "the token-id context must fit the 64-byte slot header"
    # signed i64 remainder == llama.cpp's unsigned modulo only while the xor of products stays below 2**63
    assert max(g["ple_multipliers"]) * (1 << 18) < (1 << 63), "hash products must stay below 2**63 (ids < 2**18)"
    assert g["used_rows"] <= g["ple_table_rows"], "head ranges exceed the table"
    return g


def _ic(name, v):
    return f"  %{name} = index.constant {v} : index\n"


# ---------------------------------------------------------------- shared text (Strix embed / R9700 g_ple_req)
def _hash_prologue(g):
    """Header lines of the Strix g_ple_embed and g_ple_req (token, head, lane ids and the Q5_0 / hash constants)."""
    nh = g["n_heads"]
    s = (f"  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {TOKENS_MAX})] : index\n"
         f"  %spans = index.assume %spans_arg [range(%spans_arg, 1, {TOKENS_MAX})] : index\n"
         "  %token_id = kernel.workgroup.id<x> : index\n"
         "  %token = index.assume %token_id [lt(%token_id, %tokens)] : index\n"
         "  %head_id = kernel.workgroup.id<y> : index\n"
         f"  %head = index.assume %head_id [range(%head_id, 0, {nh - 1})] : index\n"
         "  %lane_id = kernel.workitem.id<x> : index\n"
         f"  %lane = index.assume %lane_id [range(%lane_id, 0, {QK - 1})] : index\n"
         "  %zero = index.constant 0 : offset\n"
         f"  %two_off = index.constant {Q5_QH_AT} : offset\n"
         f"  %six_off = index.constant {Q5_QS_AT} : offset\n"
         f"  %row_stride = index.constant {g['row_bytes']} : offset\n"
         f"  %ple_base = index.constant {g['ple_arena_base']} : offset\n")
    for v in sorted({0, 1, g["ple_ngram"] - 1, 8, QK // 2, g["ple_head_dim"], g["ple_heads_per_ngram"]}):
        s += _ic(f"c{v}", v)
    for v in (0, 1, 4, 8, 15, 16, 255):   # Q5_0 decode: nibble shift 4, bits/byte 8, mask 15, bias 16, byte mask 255
        s += f"  %c{v}_i32 = scalar.constant {v} : i32\n"
    s += (f"  %eos_i32 = scalar.constant {g['ple_eos']} : i32\n"
          "  %zero_f = scalar.constant 0.0 : f32\n"
          "  %c_true = scalar.constant true : i1\n")
    return s


def _ids_prelude(g, ind):
    """Defines what _ids_load reads from. Plain program: %tok_view over [%tokens] i32. With vision: %ids_flat over the
    epoch's input, 8-word records per token when metadata word 2 marks a mixed epoch (gen_llm.ids_prelude), plus the
    image token id. Needs %metadata, %tok_ids, %tokens, %zero in scope."""
    if not g["vision"]:
        return f"{ind}%tok_view = buffer.view %tok_ids[%zero] : buffer -> view<[%tokens]xi32>\n"
    return (f"{ind}%meta_view = buffer.view %metadata[%zero] : buffer -> view<4xi32>\n"
            f"{ind}%mixed_word = view.load %meta_view[2] : view<4xi32> -> i32\n"
            f"{ind}%id_zero = scalar.constant 0 : i32\n"
            f"{ind}%id_img = scalar.constant {g['ple_image_token']} : i32\n"
            f"{ind}%ep_mixed = scalar.cmpi ne, %mixed_word, %id_zero : i32\n"
            f"{ind}%id_one = index.constant 1 : index\n"
            f"{ind}%id_eight = index.constant 8 : index\n"
            f"{ind}%id_stride = scf.select %ep_mixed, %id_eight, %id_one : index\n"
            f"{ind}%n_ids = index.mul %tokens, %id_stride : index\n"
            f"{ind}%ids_flat = buffer.view %tok_ids[%zero] : buffer -> view<[%n_ids]xi32>\n")


def _ids_load(g, dst, tok, ind):
    """`dst` = the token id at input position `tok` (image positions read as the image token id under vision)."""
    if not g["vision"]:
        return f"{ind}{dst} = view.load %tok_view[{tok}] : view<[%tokens]xi32> -> i32\n"
    return (f"{ind}{dst}_e0 = index.mul {tok}, %id_stride : index\n"
            f"{ind}{dst}_e = index.assume {dst}_e0 [lt({dst}_e0, %n_ids)] : index\n"
            f"{ind}{dst}_id = view.load %ids_flat[{dst}_e] : view<[%n_ids]xi32> -> i32\n"
            f"{ind}{dst}_fw = scf.if %ep_mixed -> (i32) {{\n"
            f"{ind}  {dst}_f0 = index.add {dst}_e0, %id_one : index\n"
            f"{ind}  {dst}_f = index.assume {dst}_f0 [lt({dst}_f0, %n_ids)] : index\n"
            f"{ind}  {dst}_w = view.load %ids_flat[{dst}_f] : view<[%n_ids]xi32> -> i32\n"
            f"{ind}  scf.yield {dst}_w : i32\n"
            f"{ind}}} else {{\n"
            f"{ind}  scf.yield %id_zero : i32\n"
            f"{ind}}}\n"
            f"{ind}{dst}_img = scalar.cmpi ne, {dst}_fw, %id_zero : i32\n"
            f"{ind}{dst} = scf.select {dst}_img, %id_img, {dst}_id : i32\n")


def _hash_body(g):
    """Inside `scf.if %live`: the span's (t0, t1, t2) context with EOS cuts, the head's n-gram mix and the
    per-head prime / offset selects. Leaves %mixed, %p_<last>, %ho_<last>."""
    nh, hpg = g["n_heads"], g["ple_heads_per_ngram"]
    m = g["ple_multipliers"]
    s = (f"    %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32\n"
         "    %span_raw = index.cast %span32 : i32 to index\n"
         f"    %span = index.assume %span_raw [range(%span_raw, 0, {TOKENS_MAX - 1}), lt(%span_raw, %spans)] : index\n"
         "    %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)\n"
         "    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %ple_base) : (buffer, index, i32, offset) -> (offset, offset, i1)\n"
         "    %ctx_view = buffer.view %arena[%reader] : buffer -> view<2xi32>\n"
         "    %ctx0, %ctx1 = scf.if %fresh -> (i32, i32) {\n"
         "      scf.yield %eos_i32, %eos_i32 : i32, i32\n"
         "    } else {\n"
         "      %r0 = view.load %ctx_view[0] : view<2xi32> -> i32\n"
         "      %r1 = view.load %ctx_view[1] : view<2xi32> -> i32\n"
         "      %z0 = scalar.cmpi eq, %r0, %c0_i32 : i32\n"
         "      %z1 = scalar.cmpi eq, %r1, %c0_i32 : i32\n"
         "      %d0 = scalar.subi %r0, %c1_i32 : i32\n"
         "      %d1 = scalar.subi %r1, %c1_i32 : i32\n"
         "      %v0 = scf.select %z0, %eos_i32, %d0 : i32\n"
         "      %v1 = scf.select %z1, %eos_i32, %d1 : i32\n"
         "      scf.yield %v0, %v1 : i32, i32\n"
         "    }\n"
         + _ids_prelude(g, "    ") + _ids_load(g, "%t0_32", "%token", "    ") +
         "    %pos = index.sub %token, %first : index\n"
         "    %ge1 = index.cmp uge, %pos, %c1 : index\n"
         "    %ge2 = index.cmp uge, %pos, %c2 : index\n")
    for k, other in ((1, "      scf.yield %ctx1 : i32\n"),
                     (2, "      %t2_c = scf.select %ge1, %ctx1, %ctx0 : i32\n      scf.yield %t2_c : i32\n")):
        s += (f"    %t{k}_raw = scf.if %ge{k} -> (i32) {{\n"
              f"      %tm{k}_r0 = index.sub %token, %c{k} : index\n"
              f"      %tm{k}_r = index.max %tm{k}_r0, %c0 : index\n"
              f"      %tm{k} = index.assume %tm{k}_r [range(%tm{k}_r, 0, {TOKENS_MAX - 1}), lt(%tm{k}_r, %tokens)] : index\n"
              + _ids_load(g, "%v", f"%tm{k}", "      ") +
              "      scf.yield %v : i32\n"
              "    } else {\n" + other + "    }\n")
    # llama.cpp: the token's own EOS does not cut its context; an EOS (or missing, already EOS) t1 cuts t2
    s += ("    %e1 = scalar.cmpi eq, %t1_raw, %eos_i32 : i32\n"
          "    %t2_32 = scf.select %e1, %eos_i32, %t2_raw : i32\n")
    for k, src in ((0, "%t0_32"), (1, "%t1_raw"), (2, "%t2_32")):
        s += f"    %t{k} = scalar.extui {src} : i32 to i64\n"
    for k in range(3):
        s += f"    %m{k}_c = scalar.constant {m[k]} : i64\n"
    for k in range(3):
        s += f"    %p{k} = scalar.muli %t{k}, %m{k}_c : i64\n"
    s += ("    %x2 = scalar.xori %p0, %p1 : i64\n"
          "    %x3 = scalar.xori %x2, %p2 : i64\n"
          f"    %is3 = index.cmp uge, %head, %c{hpg} : index\n"
          "    %mixed = scf.select %is3, %x3, %x2 : i64\n")
    pv, ho = g["ple_head_vocab"], g["ple_head_offsets"]
    s += f"    %p_0 = scalar.constant {pv[0]} : i64\n"
    for h in range(1, nh):
        s += (f"    %ci_{h} = index.constant {h} : index\n"
              f"    %eq_{h} = index.cmp eq, %head, %ci_{h} : index\n"
              f"    %pv_{h} = scalar.constant {pv[h]} : i64\n"
              f"    %p_{h} = scf.select %eq_{h}, %pv_{h}, %p_{h - 1} : i64\n")
    s += f"    %ho_0 = scalar.constant {ho[0]} : i64\n"
    for h in range(1, nh):
        s += (f"    %hov_{h} = scalar.constant {ho[h]} : i64\n"
              f"    %ho_{h} = scf.select %eq_{h}, %hov_{h}, %ho_{h - 1} : i64\n")
    s += "\n"
    return s


def _rem(g, indent="    "):
    L = g["n_heads"] - 1
    return (f"{indent}%rem = scalar.remsi %mixed, %p_{L} : i64\n"
            f"{indent}%c0_64 = scalar.constant 0 : i64\n"
            f"{indent}%rneg = scalar.cmpi slt, %rem, %c0_64 : i64\n"
            f"{indent}%rpos = scalar.addi %rem, %p_{L} : i64\n"
            f"{indent}%ridx_loc = scf.select %rneg, %rpos, %rem : i64\n"
            f"{indent}%ridx64 = scalar.addi %ridx_loc, %ho_{L} : i64\n")


_LIVE = ("  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"
         "  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32\n"
         "  %live = scalar.cmpi ne, %live32, %c0_i32 : i32\n"
         "  scf.if %live {\n")


# ---------------------------------------------------------------- Strix: g_ple_embed (resident table)
def _embed_strix(g):
    nh, D, P = g["n_heads"], g["ple_dim"], g["ple_head_dim"]
    tbytes = g["used_rows"] * g["row_bytes"]
    s = ('kernel.def export("g_ple_embed") @g_ple_embed(%tokens: index) {\n')
    for v in sorted({1, nh, QK}):
        s += _ic(f"c{v}", v)
    s += (f"  kernel.launch.config workgroups(%tokens, %c{nh}, %c1) workgroup_size(%c{QK}, %c1, %c1) : index\n"
          "} launch(%tokens_arg: index, %spans_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %tok_ids: buffer, %ple_tbl: buffer, %emb: buffer) {\n")
    s += _hash_prologue(g)
    s += (f"  %emb_view = buffer.view %emb[%zero] : buffer -> view<[%tokens]x{D}xf32>\n"
          f"  %hcol0 = index.mul %head, %c{P} : index\n"
          "  %emb_col0 = index.add %hcol0, %lane : index\n")
    s += _LIVE + _hash_body(g)
    s += "    %hbuf = scf.select %c_true, %ple_tbl, %ple_tbl : buffer\n" + _rem(g)
    s += ("    %ridx = index.cast %ridx64 : i64 to index\n"
          "    %row_off = index.scale %ridx, %row_stride : index, offset -> offset\n"
          f"    %bidx_v = index.rem %lane, %c{QK // 2} : index\n"
          f"    %bidx = index.assume %bidx_v [range(%bidx_v, 0, {QK // 2 - 1})] : index\n"
          f"    %is_hi = index.cmp uge, %lane, %c{QK // 2} : index\n"
          "    %hb_idx_v = index.div %lane, %c8 : index\n"
          f"    %hb_idx = index.assume %hb_idx_v [range(%hb_idx_v, 0, {QK // 8 - 1})] : index\n"
          "    %hb_rem = index.rem %lane, %c8 : index\n"
          "    %hb_sh = index.cast %hb_rem : index to i32\n")
    for j in range(g["blocks"]):
        s += (f"    %bo_{j} = index.constant {j * Q5_BLOCK} : offset\n"
              f"    %ba_{j} = index.add %row_off, %bo_{j} : offset\n"
              f"    %dv_{j} = buffer.view %hbuf[%ba_{j}] : buffer -> view<1xf16>\n"
              f"    %dh_{j} = view.load %dv_{j}[0] : view<1xf16> -> f16\n"
              f"    %df_{j} = scalar.extf %dh_{j} : f16 to f32\n"
              f"    %qha_{j} = index.add %ba_{j}, %two_off : offset\n"
              f"    %qhv_{j} = buffer.view %hbuf[%qha_{j}] : buffer -> view<4xi8>\n"
              f"    %qhb_{j} = view.load %qhv_{j}[%hb_idx] : view<4xi8> -> i8\n"
              f"    %qhi_{j} = scalar.extui %qhb_{j} : i8 to i32\n"
              f"    %qhs_{j} = scalar.shrui %qhi_{j}, %hb_sh : i32\n"
              f"    %qhbit_{j} = scalar.andi %qhs_{j}, %c1_i32 : i32\n"
              f"    %qh16_{j} = scalar.shli %qhbit_{j}, %c4_i32 : i32\n"
              f"    %qa_{j} = index.add %ba_{j}, %six_off : offset\n"
              f"    %qv_{j} = buffer.view %hbuf[%qa_{j}] : buffer -> view<16xi8>\n"
              f"    %qb_{j} = view.load %qv_{j}[%bidx] : view<16xi8> -> i8\n"
              f"    %qi_{j} = scalar.extui %qb_{j} : i8 to i32\n"
              f"    %qu_{j} = scalar.andi %qi_{j}, %c255_i32 : i32\n"
              f"    %ql_{j} = scalar.andi %qu_{j}, %c15_i32 : i32\n"
              f"    %qh_{j} = scalar.shrui %qu_{j}, %c4_i32 : i32\n"
              f"    %qn_{j} = scf.select %is_hi, %qh_{j}, %ql_{j} : i32\n"
              f"    %q5_{j} = scalar.ori %qn_{j}, %qh16_{j} : i32\n"
              f"    %qs_{j} = scalar.subi %q5_{j}, %c16_i32 : i32\n"
              f"    %qf_{j} = scalar.sitofp %qs_{j} : i32 to f32\n"
              f"    %val_{j} = scalar.mulf %qf_{j}, %df_{j} : f32\n"
              f"    %eo_{j} = index.constant {j * QK} : index\n"
              f"    %ec_{j} = index.add %emb_col0, %eo_{j} : index\n"
              f"    %ec_b{j} = index.assume %ec_{j} [range(%ec_{j}, 0, {D - 1})] : index\n"
              f"    view.store %val_{j}, %emb_view[%token, %ec_b{j}] : f32, view<[%tokens]x{D}xf32>\n")
    s += "  } else {\n"
    nb = range(g["blocks"])
    s += "".join(f"    %eo{j} = index.constant {j * QK} : index\n" for j in nb)
    s += "".join(f"    %zc{j} = index.add %emb_col0, %eo{j} : index\n" for j in nb)
    s += "".join(f"    %zb{j} = index.assume %zc{j} [range(%zc{j}, 0, {D - 1})] : index\n" for j in nb)
    s += "".join(f"    view.store %zero_f, %emb_view[%token, %zb{j}] : f32, view<[%tokens]x{D}xf32>\n" for j in nb)
    s += "  }\n  kernel.return\n}\n"
    assert tbytes > 0
    return s


# ---------------------------------------------------------------- gate + norms
def _gate_groups(g):
    """(groups, lanes): each workgroup covers one stream's H channels as `groups` strided vec4 loads per lane."""
    n4 = g["hidden"] // VEC
    for groups in range(1, n4 + 1):
        if n4 % groups == 0 and n4 // groups <= WG:
            lanes = n4 // groups
            assert lanes % 32 == 0, f"gate_norm lanes {lanes} are not whole waves (H/4/groups % 32)"
            return groups, lanes
    raise AssertionError("no gate_norm workgroup shape")


def _gate_norm(g, x16):
    H, HC, HCH = g["hidden"], g["hc"], g["hch"]
    G, L = _gate_groups(g)
    name = "g_ple_gate_norm" + ("_x16" if x16 else "")
    xt = "f16" if x16 else "f32"
    s = (f'kernel.def export("{name}") @{name}(%tokens: index) {{\n'
         "  %c1 = index.constant 1 : index\n"
         f"  %cs = index.constant {HC} : index\n"
         f"  %c{L} = index.constant {L} : index\n"
         "  %rows = index.mul %tokens, %cs : index\n"
         f"  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c{L}, %c1, %c1) : index\n"
         "} launch(%tokens_arg: index, %kbuf: buffer, %vbuf: buffer, %xbuf: buffer, %nk: buffer, %nq: buffer, %nc: buffer, %gv_out: buffer, %gvn_out: buffer) {\n"
         f"  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {TOKENS_MAX})] : index\n"
         "  %wg = kernel.workgroup.id<x> : index\n"
         f"  %ns_c = index.constant {HC} : index\n"
         "  %token_id = index.div %wg, %ns_c : index\n"
         "  %token = index.assume %token_id [lt(%token_id, %tokens)] : index\n"
         "  %s_id = index.rem %wg, %ns_c : index\n"
         f"  %s = index.assume %s_id [range(%s_id, 0, {HC - 1})] : index\n"
         "  %lane_id = kernel.workitem.id<x> : index\n"
         f"  %lane = index.assume %lane_id [range(%lane_id, 0, {L - 1})] : index\n"
         "  %zero = index.constant 0 : offset\n"
         "  %zero_f = scalar.constant 0.0 : f32\n"
         f"  %c4 = index.constant {VEC} : index\n"
         f"  %nh = index.constant {H} : index\n"
         "  %first = index.mul %lane, %c4 : index\n"
         "  %sbase = index.mul %s, %nh : index\n"
         "  %base = index.add %sbase, %first : index\n"
         f"  %k_view = buffer.view %kbuf[%zero] : buffer -> view<[%tokens]x{HCH}xf32>\n"
         f"  %v_view = buffer.view %vbuf[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
         f"  %x_view = buffer.view %xbuf[%zero] : buffer -> view<[%tokens]x{HCH}x{xt}>\n")
    for n in ("nk", "nq", "nc"):
        s += f"  %{n}_view = buffer.view %{n}[%zero] : buffer -> view<{HCH}xf32>\n"
    for n in ("gv", "gvn"):
        s += f"  %{n}_view = buffer.view %{n}_out[%zero] : buffer -> view<[%tokens]x{HCH}xf32>\n"
    s += (f"  %count = scalar.constant {float(H)!r} : f32\n"
          f"  %eps = scalar.constant {g['eps']!r} : f32\n")
    kv = f"view<[%tokens]x{HCH}xf32>"
    for i in range(G):
        acc = lambda n: "%zero_f" if i == 0 else f"%{n}{i - 1}"
        s += (f"  %o{i} = index.constant {i * L * VEC} : index\n"
              f"  %ci{i}_r = index.add %base, %o{i} : index\n"
              f"  %ci{i} = index.assume %ci{i}_r [range(%ci{i}_r, 0, {HCH - VEC}), multiple_of(%ci{i}_r, 4)] : index\n"
              f"  %vc{i}_r = index.add %first, %o{i} : index\n"
              f"  %vc{i} = index.assume %vc{i}_r [range(%vc{i}_r, 0, {H - VEC}), multiple_of(%vc{i}_r, 4)] : index\n"
              f"  %kv{i} = vector.load %k_view[%token, %ci{i}] : {kv} -> vector<4xf32>\n")
        if x16:
            s += (f"  %xv{i}_h = vector.load %x_view[%token, %ci{i}] : view<[%tokens]x{HCH}xf16> -> vector<4xf16>\n"
                  f"  %xv{i} = vector.extf %xv{i}_h : vector<4xf16> to vector<4xf32>\n")
        else:
            s += f"  %xv{i} = vector.load %x_view[%token, %ci{i}] : {kv} -> vector<4xf32>\n"
        s += (f"  %ksq{i} = vector.mulf %kv{i}, %kv{i} : vector<4xf32>\n"
              f"  %xsq{i} = vector.mulf %xv{i}, %xv{i} : vector<4xf32>\n"
              f"  %sk{i} = vector.reduce<addf> %ksq{i}, {acc('sk')} : vector<4xf32>, f32\n"
              f"  %sq{i} = vector.reduce<addf> %xsq{i}, {acc('sq')} : vector<4xf32>, f32\n")
    last = G - 1
    s += (f"  %sumk = kernel.workgroup.reduce<addf> %sk{last} : f32\n"
          f"  %sumq = kernel.workgroup.reduce<addf> %sq{last} : f32\n"
          "  %mk = scalar.divf %sumk, %count : f32\n"
          "  %mq = scalar.divf %sumq, %count : f32\n"
          "  %vk = scalar.addf %mk, %eps : f32\n"
          "  %vq = scalar.addf %mq, %eps : f32\n"
          "  %ik = scalar.rsqrtf %vk : f32\n"
          "  %iq = scalar.rsqrtf %vq : f32\n"
          "  %ikv = vector.splat %ik : vector<4xf32>\n"
          "  %iqv = vector.splat %iq : vector<4xf32>\n")
    for i in range(G):
        s += (f"  %nk{i} = vector.load %nk_view[%ci{i}] : view<{HCH}xf32> -> vector<4xf32>\n"
              f"  %nq{i} = vector.load %nq_view[%ci{i}] : view<{HCH}xf32> -> vector<4xf32>\n"
              f"  %kn0_{i} = vector.mulf %kv{i}, %ikv : vector<4xf32>\n"
              f"  %kn{i} = vector.mulf %kn0_{i}, %nk{i} : vector<4xf32>\n"
              f"  %qn0_{i} = vector.mulf %xv{i}, %iqv : vector<4xf32>\n"
              f"  %qn{i} = vector.mulf %qn0_{i}, %nq{i} : vector<4xf32>\n"
              f"  %pr{i} = vector.mulf %kn{i}, %qn{i} : vector<4xf32>\n"
              f"  %sd{i} = vector.reduce<addf> %pr{i}, {'%zero_f' if i == 0 else f'%sd{i - 1}'} : vector<4xf32>, f32\n")
    s += (f"  %dot_sum = kernel.workgroup.reduce<addf> %sd{last} : f32\n"
          f"  %inv_sh = scalar.constant {1 / H ** 0.5!r} : f32\n"
          "  %g0 = scalar.mulf %dot_sum, %inv_sh : f32\n"
          "  %g_abs = scalar.absf %g0 : f32\n"
          "  %g_min = scalar.constant 1.0e-6 : f32\n"
          "  %g_cl = scalar.maxnumf %g_abs, %g_min : f32\n"
          "  %g_sq = scalar.sqrtf %g_cl : f32\n"
          "  %g_pos = scalar.cmpf ogt, %g0, %zero_f : f32\n"
          "  %g_neg = scalar.cmpf olt, %g0, %zero_f : f32\n"
          "  %g_nsq = scalar.negf %g_sq : f32\n"
          "  %g_s1 = scf.select %g_neg, %g_nsq, %zero_f : f32\n"
          "  %g_val = scf.select %g_pos, %g_sq, %g_s1 : f32\n"
          "  %sig = scalar.logisticf<afn> %g_val : f32\n"
          "  %sigv = vector.splat %sig : vector<4xf32>\n")
    for i in range(G):
        s += (f"  %vv{i} = vector.load %v_view[%token, %vc{i}] : view<[%tokens]x{H}xf32> -> vector<4xf32>\n"
              f"  %gv{i} = vector.mulf %vv{i}, %sigv : vector<4xf32>\n"
              f"  vector.store %gv{i}, %gv_view[%token, %ci{i}] : vector<4xf32>, {kv}\n"
              f"  %gvsq{i} = vector.mulf %gv{i}, %gv{i} : vector<4xf32>\n"
              f"  %sgv{i} = vector.reduce<addf> %gvsq{i}, {'%zero_f' if i == 0 else f'%sgv{i - 1}'} : vector<4xf32>, f32\n")
    s += (f"  %sumgv = kernel.workgroup.reduce<addf> %sgv{last} : f32\n"
          "  %mgv = scalar.divf %sumgv, %count : f32\n"
          "  %vgv = scalar.addf %mgv, %eps : f32\n"
          "  %ig = scalar.rsqrtf %vgv : f32\n"
          "  %igv = vector.splat %ig : vector<4xf32>\n")
    for i in range(G):
        s += (f"  %nc{i} = vector.load %nc_view[%ci{i}] : view<{HCH}xf32> -> vector<4xf32>\n"
              f"  %gvn0_{i} = vector.mulf %gv{i}, %igv : vector<4xf32>\n"
              f"  %gvn{i} = vector.mulf %gvn0_{i}, %nc{i} : vector<4xf32>\n"
              f"  vector.store %gvn{i}, %gvn_view[%token, %ci{i}] : vector<4xf32>, {kv}\n")
    return s + "  kernel.return\n}\n"


# ---------------------------------------------------------------- causal conv + residual add
def _conv_add(g, x16):
    HCH, K, dil, hist = g["hch"], g["ple_conv_kernel"], g["ple_ngram"], g["hist"]
    name = "g_ple_conv_add" + ("_x16" if x16 else "")
    fv = f"view<[%tokens]x{HCH}xf32>"
    xv = f"view<[%tokens]x{HCH}x{'f16' if x16 else 'f32'}>"
    s = (f'kernel.def export("{name}") @{name}(%tokens: index) {{\n'
         "  %c1 = index.constant 1 : index\n"
         f"  %c{WG} = index.constant {WG} : index\n"
         f"  %cb = index.constant {HCH // WG} : index\n"
         f"  kernel.launch.config workgroups(%tokens, %cb, %c1) workgroup_size(%c{WG}, %c1, %c1) : index\n"
         "} launch(%tokens_arg: index, %spans_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %gv: buffer, %gvn: buffer, %cw: buffer, %x: buffer) {\n"
         f"  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {TOKENS_MAX})] : index\n"
         f"  %spans = index.assume %spans_arg [range(%spans_arg, 1, {TOKENS_MAX})] : index\n"
         "  %token_id = kernel.workgroup.id<x> : index\n"
         "  %token = index.assume %token_id [lt(%token_id, %tokens)] : index\n"
         "  %blk_id = kernel.workgroup.id<y> : index\n"
         "  %thr_id = kernel.workitem.id<x> : index\n"
         f"  %thr = index.assume %thr_id [range(%thr_id, 0, {WG - 1})] : index\n"
         f"  %c{WG} = index.constant {WG} : index\n"
         "  %c0_idx = index.constant 0 : index\n"
         f"  %ch_r = index.madd %blk_id, %c{WG}, %thr : index\n"
         f"  %ch = index.assume %ch_r [range(%ch_r, 0, {HCH - 1})] : index\n"
         "  %zero = index.constant 0 : offset\n"
         f"  %ple_base = index.constant {g['ple_arena_base']} : offset\n"
         f"  %hist_skip = index.constant {HIST_SKIP} : offset\n"
         "  %c0_i32 = scalar.constant 0 : i32\n"
         "  %zero_f = scalar.constant 0.0 : f32\n"
         "  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"
         "  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32\n"
         "  %live = scalar.cmpi ne, %live32, %c0_i32 : i32\n"
         "  scf.if %live {\n"
         "    %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32\n"
         "    %span_raw = index.cast %span32 : i32 to index\n"
         f"    %span = index.assume %span_raw [range(%span_raw, 0, {TOKENS_MAX - 1}), lt(%span_raw, %spans)] : index\n"
         "    %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)\n"
         "    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %ple_base) : (buffer, index, i32, offset) -> (offset, offset, i1)\n"
         "    %st_at = index.add %reader, %hist_skip : offset\n"
         f"    %st_view = buffer.view %arena[%st_at] : buffer -> view<{hist}x{HCH}xf32>\n"
         f"    %gv_view = buffer.view %gv[%zero] : buffer -> {fv}\n"
         f"    %gvn_view = buffer.view %gvn[%zero] : buffer -> {fv}\n"
         f"    %cw_view = buffer.view %cw[%zero] : buffer -> view<{HCH}x{K}xf32>\n"
         f"    %x_view = buffer.view %x[%zero] : buffer -> {xv}\n"
         "    %pos = index.sub %token, %first : index\n")
    for k in range(K - 1):
        lag = (K - 1 - k) * dil
        s += (f"    %clag_{k} = index.constant {lag} : index\n"
              f"    %in_span_{k} = index.cmp uge, %pos, %clag_{k} : index\n"
              f"    %in_{k} = scf.if %in_span_{k} -> (f32) {{\n"
              f"      %st_{k}_r0 = index.sub %token, %clag_{k} : index\n"
              f"      %st_{k}_r = index.max %st_{k}_r0, %c0_idx : index\n"
              f"      %st_{k} = index.assume %st_{k}_r [range(%st_{k}_r, 0, {TOKENS_MAX - 1}), lt(%st_{k}_r, %tokens)] : index\n"
              f"      %v = view.load %gvn_view[%st_{k}, %ch] : {fv} -> f32\n"
              "      scf.yield %v : f32\n"
              "    } else {\n"
              "      %v = scf.if %fresh -> (f32) {\n"
              "        scf.yield %zero_f : f32\n"
              "      } else {\n"
              f"        %sh_{k} = index.constant {hist - lag} : index\n"
              f"        %hi_{k}_r = index.add %pos, %sh_{k} : index\n"
              f"        %hi_{k} = index.assume %hi_{k}_r [range(%hi_{k}_r, 0, {hist - 1})] : index\n"
              f"        %hv = view.load %st_view[%hi_{k}, %ch] : view<{hist}x{HCH}xf32> -> f32\n"
              "        scf.yield %hv : f32\n"
              "      }\n"
              "      scf.yield %v : f32\n"
              "    }\n")
        s += _tap(k, HCH, K)
    k = K - 1
    s += f"    %in_{k} = view.load %gvn_view[%token, %ch] : {fv} -> f32\n" + _tap(k, HCH, K)
    s += (f"    %silu_s = scalar.logisticf<afn> %cs_{k} : f32\n"
          f"    %conv_o = scalar.mulf %cs_{k}, %silu_s : f32\n"
          f"    %gv_v = view.load %gv_view[%token, %ch] : {fv} -> f32\n")
    if x16:
        s += ("    %x_old_h = view.load %x_view[%token, %ch] : " + xv + " -> f16\n"
              "    %x_old = scalar.extf %x_old_h : f16 to f32\n")
    else:
        s += f"    %x_old = view.load %x_view[%token, %ch] : {xv} -> f32\n"
    s += ("    %ple_o = scalar.addf %gv_v, %conv_o : f32\n"
          "    %x_new = scalar.addf %x_old, %ple_o : f32\n")
    if x16:
        s += ("    %x_new_h = scalar.fptrunc %x_new : f32 to f16\n"
              f"    view.store %x_new_h, %x_view[%token, %ch] : f16, {xv}\n")
    else:
        s += f"    view.store %x_new, %x_view[%token, %ch] : f32, {xv}\n"
    return s + "  }\n  kernel.return\n}\n"


def _tap(k, HCH, K):
    prev = "%zero_f" if k == 0 else f"%cs_{k - 1}"
    return (f"    %cw_{k} = view.load %cw_view[%ch, {k}] : view<{HCH}x{K}xf32> -> f32\n"
            f"    %mp_{k} = scalar.mulf %in_{k}, %cw_{k} : f32\n"
            f"    %cs_{k} = scalar.addf {prev}, %mp_{k} : f32\n")


# ---------------------------------------------------------------- history commit
def _commit(g):
    HCH, hist = g["hch"], g["hist"]
    hv = f"view<{hist}x{HCH}xf32>"
    fv = f"view<[%tokens]x{HCH}xf32>"
    s = ('kernel.def export("g_ple_commit") @g_ple_commit(%spans: index) {\n'
         "  %c1 = index.constant 1 : index\n"
         f"  %c{WG} = index.constant {WG} : index\n"
         f"  %cb = index.constant {HCH // WG} : index\n"
         f"  kernel.launch.config workgroups(%spans, %cb, %c1) workgroup_size(%c{WG}, %c1, %c1) : index\n"
         "} launch(%tokens_arg: index, %spans_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %tok_ids: buffer, %gvn: buffer) {\n"
         f"  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {TOKENS_MAX})] : index\n"
         f"  %spans = index.assume %spans_arg [range(%spans_arg, 1, {TOKENS_MAX})] : index\n"
         "  %span_id = kernel.workgroup.id<x> : index\n"
         "  %span = index.assume %span_id [lt(%span_id, %spans)] : index\n"
         "  %blk_id = kernel.workgroup.id<y> : index\n"
         "  %thr_id = kernel.workitem.id<x> : index\n"
         f"  %thr = index.assume %thr_id [range(%thr_id, 0, {WG - 1})] : index\n"
         "  %c0 = index.constant 0 : index\n"
         "  %c1 = index.constant 1 : index\n"
         "  %c2 = index.constant 2 : index\n"
         f"  %c{WG} = index.constant {WG} : index\n"
         f"  %ch_r = index.madd %blk_id, %c{WG}, %thr : index\n"
         f"  %ch = index.assume %ch_r [range(%ch_r, 0, {HCH - 1})] : index\n"
         "  %zero = index.constant 0 : offset\n"
         f"  %ple_base = index.constant {g['ple_arena_base']} : offset\n"
         f"  %hist_skip = index.constant {HIST_SKIP} : offset\n"
         "  %zero_f = scalar.constant 0.0 : f32\n"
         "  %c1_i32 = scalar.constant 1 : i32\n"
         f"  %eos_p1 = scalar.constant {g['ple_eos'] + 1} : i32\n"
         "  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)\n"
         "  %publish = func.call @g_gdn_publish(%metadata, %spans, %span) : (buffer, index, index) -> (i1)\n"
         "  %commit = scalar.andi %active, %publish : i1\n"
         "  scf.if %commit {\n"
         "    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %ple_base) : (buffer, index, i32, offset) -> (offset, offset, i1)\n"
         "    %old_at = index.add %reader, %hist_skip : offset\n"
         "    %new_at = index.add %writer, %hist_skip : offset\n"
         f"    %old_view = buffer.view %arena[%old_at] : buffer -> {hv}\n"
         f"    %new_view = buffer.view %arena[%new_at] : buffer -> {hv}\n"
         f"    %gvn_view = buffer.view %gvn[%zero] : buffer -> {fv}\n")
    for j in range(hist):
        s += f"    %c{j}_i = index.constant {j} : index\n"
    for j in range(hist):
        s += (f"    %cneed_{j} = index.constant {hist - j} : index\n"
              f"    %from_new_{j} = index.cmp uge, %length, %cneed_{j} : index\n"
              f"    %nv_{j} = scf.if %from_new_{j} -> (f32) {{\n"
              f"      %off_{j} = index.sub %length, %cneed_{j} : index\n"
              f"      %ti_{j}_r = index.add %first, %off_{j} : index\n"
              f"      %ti_{j} = index.assume %ti_{j}_r [lt(%ti_{j}_r, %tokens)] : index\n"
              f"      %v = view.load %gvn_view[%ti_{j}, %ch] : {fv} -> f32\n"
              "      scf.yield %v : f32\n"
              "    } else {\n"
              "      %v = scf.if %fresh -> (f32) {\n"
              "        scf.yield %zero_f : f32\n"
              "      } else {\n"
              f"        %oi_{j}_r = index.add %length, %c{j}_i : index\n"
              f"        %oi_{j} = index.assume %oi_{j}_r [range(%oi_{j}_r, 0, {hist - 1})] : index\n"
              f"        %ov = view.load %old_view[%oi_{j}, %ch] : {hv} -> f32\n"
              "        scf.yield %ov : f32\n"
              "      }\n"
              "      scf.yield %v : f32\n"
              "    }\n")
    for j in range(hist):
        s += f"    view.store %nv_{j}, %new_view[{j}, %ch] : f32, {hv}\n"
    s += ("    %is_ch0 = index.cmp eq, %ch, %c0 : index\n"
          "    scf.if %is_ch0 {\n"
          "      %old_ctx = buffer.view %arena[%reader] : buffer -> view<2xi32>\n"
          "      %new_ctx = buffer.view %arena[%writer] : buffer -> view<2xi32>\n"
          + _ids_prelude(g, "      ") +
          "      %last_r = index.add %first, %length : index\n"
          "      %t1_i = index.sub %last_r, %c1 : index\n"
          "      %t1_b = index.assume %t1_i [lt(%t1_i, %tokens)] : index\n"
          + _ids_load(g, "%nt1_0", "%t1_b", "      ") +
          "      %nt1 = scalar.addi %nt1_0, %c1_i32 : i32\n"
          "      %ge2 = index.cmp uge, %length, %c2 : index\n"
          "      %nt0 = scf.if %ge2 -> (i32) {\n"
          "        %t0_i = index.sub %last_r, %c2 : index\n"
          "        %t0_b = index.assume %t0_i [lt(%t0_i, %tokens)] : index\n"
          + _ids_load(g, "%v0", "%t0_b", "        ") +
          "        %vp = scalar.addi %v0, %c1_i32 : i32\n"
          "        scf.yield %vp : i32\n"
          "      } else {\n"
          "        %v0 = scf.if %fresh -> (i32) {\n"
          "          scf.yield %eos_p1 : i32\n"
          "        } else {\n"
          "          %o1 = view.load %old_ctx[1] : view<2xi32> -> i32\n"
          "          scf.yield %o1 : i32\n"
          "        }\n"
          "        scf.yield %v0 : i32\n"
          "      }\n"
          "      view.store %nt0, %new_ctx[0] : i32, view<2xi32>\n"
          "      view.store %nt1, %new_ctx[1] : i32, view<2xi32>\n"
          "    }\n"
          "  }\n  kernel.return\n}\n")
    return s


# ---------------------------------------------------------------- R9700 streamed table
def stream_layout(geo):
    """Byte layout of the R9700 residual allocation (the stage's %x / the requests stage's %residual):
    [0, staging)          residual rows: (stage_tokens + 64 slack) x HC*H f32
    staging               per (token, head) slot: one row for rows another key owns in the cache (stage_tokens x n_heads)
    claims                i32 per cache slot (atomic first-writer count; never reset)
    tags                  i64 per cache slot (file offset + 1 of the row it holds; 0 = empty)
    rows                  cache rows (2**log2 x row_bytes)
    smap                  i32 per (token, head) slot: cache slot, or -1 = read the staging slot
    end                   storage.loom's residual_bytes"""
    g = _d(geo)
    out = {"row_bytes": g["row_bytes"], "slots": 1 << g["ple_cache_slots_log2"],
           "smap_slots": g["ple_smap_tokens"] * g["n_heads"]}
    at = (g["stage_tokens"] + RES_SLACK_ROWS) * g["hch"] * 4
    for k, n in (("staging", g["stage_tokens"] * g["n_heads"] * g["row_bytes"]), ("claims", out["slots"] * 4),
                 ("tags", out["slots"] * 8), ("rows", out["slots"] * g["row_bytes"]), ("smap", out["smap_slots"] * 4)):
        out[k] = at
        at += n
    out["end"] = at
    out["table_used_bytes"] = g["used_rows"] * g["row_bytes"]
    out["file_window_bytes"] = g["ple_table_rows"] * g["row_bytes"]
    out["records_per_token"] = g["n_heads"] * RECORD
    return out


def _req(g):
    lay = stream_layout(g)
    nh, rb = g["n_heads"], g["row_bytes"]
    slots, smap = lay["slots"], lay["smap_slots"]
    s = ('kernel.def export("g_ple_req") @g_ple_req(%tokens: index) {\n')
    for v in sorted({1, nh, QK}):
        s += _ic(f"c{v}", v)
    s += (f"  kernel.launch.config workgroups(%tokens, %c{nh}, %c1) workgroup_size(%c{QK}, %c1, %c1) : index\n"
          "} launch(%tokens_arg: index, %spans_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %tok_ids: buffer, %res: buffer, %req: buffer) {\n")
    s += _hash_prologue(g) + _LIVE + _hash_body(g) + _rem(g)
    s += ("    %lead = index.cmp eq, %lane, %c0 : index\n"
          "    scf.if %lead {\n"
          # the fork's name: the 72-byte row of the IQ4_NL table this mechanism was first written for
          f"      %c72_64 = scalar.constant {rb} : i64\n"
          "      %c1_64 = scalar.constant 1 : i64\n")
    fo = g["ple_file_head_offsets"]
    s += f"    %ro_0 = scalar.constant {fo[0]} : i64\n"
    for h in range(1, nh):
        s += (f"    %oh_idx{h} = index.constant {h} : index\n"
              f"    %oh_eq{h} = index.cmp eq, %head, %oh_idx{h} : index\n"
              f"    %o_c{h} = scalar.constant {fo[h]} : i64\n"
              f"    %ro_{h} = scf.select %oh_eq{h}, %o_c{h}, %ro_{h - 1} : i64\n")
    log2 = g["ple_cache_slots_log2"]
    s += ("      %roff_64 = scalar.muli %ridx64, %c72_64 : i64\n"
          f"      %file_off = scalar.addi %ro_{nh - 1}, %roff_64 : i64\n"
          "      %key64 = scalar.addi %file_off, %c1_64 : i64\n"
          f"      // Hash file_off / 72 -> cache slot in [0, {slots - 1}]\n"
          "      %f_row = scalar.divui %file_off, %c72_64 : i64\n"
          f"      %sh{log2} = scalar.constant {log2} : i64\n"
          f"      %f_hi = scalar.shrui %f_row, %sh{log2} : i64\n"
          "      %f_mix = scalar.xori %f_row, %f_hi : i64\n"
          f"      %cmask = scalar.constant {slots - 1} : i64\n"
          "      %cslot64 = scalar.andi %f_mix, %cmask : i64\n"
          f"      %cslot_b = scalar.assume %cslot64 [range(%cslot64, 0, {slots - 1})] : i64\n"
          "      %cslot = index.cast %cslot_b : i64 to index\n"
          "\n"
          f"      %clm_off = index.constant {lay['claims']} : offset\n"
          f"      %tag_off = index.constant {lay['tags']} : offset\n"
          f"      %row_off_base = index.constant {lay['rows']} : offset\n"
          f"      %smp_off = index.constant {lay['smap']} : offset\n"
          f"      %claims_v = buffer.view %res[%clm_off] : buffer -> view<{slots}xi32>\n"
          f"      %tags_v = buffer.view %res[%tag_off] : buffer -> view<{slots}xi64>\n"
          f"      %smap_v = buffer.view %res[%smp_off] : buffer -> view<{smap}xi32>\n"
          f"      %slot_tok = index.madd %token, %c{nh}, %head : index\n"
          f"      %slot_tok_b = index.assume %slot_tok [range(%slot_tok, 0, {smap - 1})] : index\n"
          f"      %cur_tag = view.load %tags_v[%cslot] : view<{slots}xi64> -> i64\n"
          "      %is_hit = scalar.cmpi eq, %cur_tag, %key64 : i64\n"
          "      scf.if %is_hit {\n"
          "        %cslot32 = index.cast %cslot : index to i32\n"
          f"        view.store %cslot32, %smap_v[%slot_tok_b] : i32, view<{smap}xi32>\n"
          "      } else {\n"
          "        // Cache miss: claim read_indirect record index atomically\n"
          "        %z8 = index.constant 8 : offset\n"
          "        %cnt_v = buffer.view %req[%z8] : buffer -> view<1xi32>\n"
          "        %rec32 = view.atomic.rmw<addi> %c1_i32, %cnt_v[0] {ordering = relaxed, scope = device} : i32, view<1xi32> -> i32\n"
          f"        %rec_b = scalar.assume %rec32 [range(%rec32, 0, {TOKENS_MAX * nh - 1})] : i32\n"
          "        %rec_idx = index.cast %rec_b : i32 to index\n"
          f"        %prev_clm = view.atomic.rmw<addi> %c1_i32, %claims_v[%cslot] {{ordering = relaxed, scope = device}} : i32, view<{slots}xi32> -> i32\n"
          "        %won_slot = scalar.cmpi eq, %prev_clm, %c0_i32 : i32\n"
          "        %buf_off = scf.if %won_slot -> (i64) {\n"
          "          // Stream directly into persistent cache_rows[cslot] and publish tag!\n"
          "          %c_off = index.scale %cslot, %row_stride : index, offset -> offset\n"
          "          %c_abs = index.add %row_off_base, %c_off : offset\n"
          "          %c_i64 = index.cast %c_abs : offset to i64\n"
          f"          view.store %key64, %tags_v[%cslot] : i64, view<{slots}xi64>\n"
          "          %cslot32_w = index.cast %cslot : index to i32\n"
          f"          view.store %cslot32_w, %smap_v[%slot_tok_b] : i32, view<{smap}xi32>\n"
          "          scf.yield %c_i64 : i64\n"
          "        } else {\n"
          "          // Slot owned by another key: stream into per-token staging tail\n"
          f"          %stage_base = index.constant {lay['staging']} : offset\n"
          "          %s_off = index.scale %slot_tok, %row_stride : index, offset -> offset\n"
          "          %s_abs = index.add %stage_base, %s_off : offset\n"
          "          %s_i64 = index.cast %s_abs : offset to i64\n"
          "          %neg1 = scalar.constant -1 : i32\n"
          f"          view.store %neg1, %smap_v[%slot_tok_b] : i32, view<{smap}xi32>\n"
          "          scf.yield %s_i64 : i64\n"
          "        }\n"
          f"        %rec_at = index.constant {REQ_HDR} : offset\n"
          f"        %total_recs = index.mul %tokens, %c{nh} : index\n"
          "        %rec_idx_b = index.assume %rec_idx [lt(%rec_idx, %total_recs)] : index\n"
          "        %recs = buffer.view %req[%rec_at] : buffer -> view<[%total_recs]x8xi64>\n")
    words = ["%file_off", "%buf_off", "%c72_64"] + ["%c0_64"] * (RECORD // 8 - 3)
    for w, v in enumerate(words):
        s += f"        view.store {v}, %recs[%rec_idx_b, {w}] : i64, view<[%total_recs]x8xi64>\n"
    s += ("      }\n"
          "    }\n"
          "  } else {\n"
          "    // Dead/padding token: emit ZERO read_indirect records!\n"
          "  }\n"
          "  kernel.return\n}\n")
    return s


def _embed_r9700(g):
    lay = stream_layout(g)
    nh, P, D, nb = g["n_heads"], g["ple_head_dim"], g["ple_dim"], g["blocks"]
    tph = nb * QUADS                      # threads per head
    wg = nh * tph
    assert wg <= 1024, "R9700 g_ple_embed: n_heads * head_dim/32 * 4 threads must fit one workgroup"
    slots, smap = lay["slots"], lay["smap_slots"]
    s = ('kernel.def export("g_ple_embed") @g_ple_embed(%tokens: index) {\n'
         "  %c1 = index.constant 1 : index\n"
         f"  %c{wg} = index.constant {wg} : index\n"
         f"  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c{wg}, %c1, %c1) : index\n"
         "} launch(%tokens_arg: index, %info: buffer, %staged: buffer, %out: buffer) {\n"
         f"  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {TOKENS_MAX})] : index\n"
         "  %token_id = kernel.workgroup.id<x> : index\n"
         "  %token = index.assume %token_id [lt(%token_id, %tokens)] : index\n"
         "  %tid_raw = kernel.workitem.id<x> : index\n"
         f"  %tid = index.assume %tid_raw [range(%tid_raw, 0, {wg - 1})] : index\n")
    for v in sorted({0, 1, QUADS, tph, nh, QK // 2, QK, P}):
        s += _ic(f"c{v}", v)
    s += ("  %zero = index.constant 0 : offset\n"
          "  %c0_i32 = scalar.constant 0 : i32\n"
          "  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>\n"
          "  %row_tag = view.load %info_view[%token, 0] : view<[%tokens]x4xi32> -> i32\n"
          "  %is_live = scalar.cmpi sge, %row_tag, %c0_i32 : i32\n"
          f"  %head_r = index.div %tid, %c{tph} : index\n"
          f"  %head = index.assume %head_r [range(%head_r, 0, {nh - 1})] : index\n"
          f"  %sub_r = index.rem %tid, %c{tph} : index\n"
          f"  %sub = index.assume %sub_r [range(%sub_r, 0, {tph - 1})] : index\n"
          f"  %blk_r = index.div %sub, %c{QUADS} : index\n"
          f"  %blk = index.assume %blk_r [range(%blk_r, 0, {nb - 1})] : index\n"
          f"  %q_r = index.rem %sub, %c{QUADS} : index\n"
          f"  %q = index.assume %q_r [range(%q_r, 0, {QUADS - 1})] : index\n"
          f"  %q4 = index.mul %q, %c{VEC} : index\n"
          f"  %q4b = index.assume %q4 [range(%q4, 0, {(QUADS - 1) * VEC}), multiple_of(%q4, 4)] : index\n"
          f"  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{D}xf32>\n"
          f"  %h_col = index.mul %head, %c{P} : index\n"
          f"  %b_col = index.mul %blk, %c{QK} : index\n"
          "  %base_col = index.add %h_col, %b_col : index\n"
          "  %lo_col_r = index.add %base_col, %q4b : index\n"
          f"  %lo_col = index.assume %lo_col_r [range(%lo_col_r, 0, {D - VEC}), multiple_of(%lo_col_r, 4)] : index\n"
          f"  %hi_col_r = index.add %lo_col, %c{QK // 2} : index\n"
          f"  %hi_col = index.assume %hi_col_r [range(%hi_col_r, {QK // 2}, {D - VEC}), multiple_of(%hi_col_r, 4)] : index\n"
          "  scf.if %is_live {\n"
          f"    %smp_off = index.constant {lay['smap']} : offset\n"
          f"    %smap_v = buffer.view %staged[%smp_off] : buffer -> view<{smap}xi32>\n"
          f"    %slot_tok = index.madd %token, %c{nh}, %head : index\n"
          f"    %slot_tok_b = index.assume %slot_tok [range(%slot_tok, 0, {smap - 1})] : index\n"
          f"    %sm = view.load %smap_v[%slot_tok_b] : view<{smap}xi32> -> i32\n"
          "    %in_cache = scalar.cmpi sge, %sm, %c0_i32 : i32\n"
          f"    %h_bytes = index.constant {g['row_bytes']} : offset\n"
          f"    %blk_bytes = index.constant {Q5_BLOCK} : offset\n"
          f"    %two_off = index.constant {Q5_QH_AT} : offset\n"
          f"    %six_off = index.constant {Q5_QS_AT} : offset\n"
          "    %row_base = scf.if %in_cache -> (offset) {\n"
          "      %sm_c = scalar.maxsi %sm, %c0_i32 : i32\n"
          f"      %sm_b = scalar.assume %sm_c [range(%sm_c, 0, {slots - 1})] : i32\n"
          "      %sm_i = index.cast %sm_b : i32 to index\n"
          f"      %r_orig = index.constant {lay['rows']} : offset\n"
          "      %r_add = index.scale %sm_i, %h_bytes : index, offset -> offset\n"
          "      %r_abs = index.add %r_orig, %r_add : offset\n"
          "      scf.yield %r_abs : offset\n"
          "    } else {\n"
          f"      %s_orig = index.constant {lay['staging']} : offset\n"
          "      %s_add = index.scale %slot_tok, %h_bytes : index, offset -> offset\n"
          "      %s_abs = index.add %s_orig, %s_add : offset\n"
          "      scf.yield %s_abs : offset\n"
          "    }\n")
    s += _R_DEQUANT + ("    vector.store %lo_v, %out_view[%token, %lo_col] : vector<4xf32>, view<[%tokens]xDxf32>\n"
                       "    vector.store %hi_v, %out_view[%token, %hi_col] : vector<4xf32>, view<[%tokens]xDxf32>\n"
                       "  } else {\n"
                       "    %z4 = vector.splatf 0.0 : vector<4xf32>\n"
                       "    vector.store %z4, %out_view[%token, %lo_col] : vector<4xf32>, view<[%tokens]xDxf32>\n"
                       "    vector.store %z4, %out_view[%token, %hi_col] : vector<4xf32>, view<[%tokens]xDxf32>\n"
                       "  }\n  kernel.return\n}\n").replace("xDx", f"x{D}x")
    return s


# One thread: 4 consecutive low-nibble elements (q*4 .. q*4+3) and their +16 high-nibble twins of one Q5_0 block.
# Geometry-free (Q5_0 format constants only).
_R_DEQUANT = """    %b_off = index.scale %blk, %blk_bytes : index, offset -> offset
    %b_orig = index.add %row_base, %b_off : offset
    %d_view = buffer.view %staged[%b_orig] : buffer -> view<1xf16>
    %dh = view.load %d_view[0] : view<1xf16> -> f16
    %d = scalar.extf %dh : f16 to f32
    %dv = vector.splat %d : vector<4xf32>
    // Q5_0 high bits: 4 bytes at b_orig + 2 (bits 0..15 = lo, bits 16..31 = hi)
    %qh_orig = index.add %b_orig, %two_off : offset
    %qh_view = buffer.view %staged[%qh_orig] : buffer -> view<4xi8>
    %c2_idx = index.constant 2 : index
    %qh_lo_idx_r = index.div %q, %c2_idx : index
    %qh_lo_idx = index.assume %qh_lo_idx_r [range(%qh_lo_idx_r, 0, 1)] : index
    %qh_hi_idx_r = index.add %qh_lo_idx, %c2_idx : index
    %qh_hi_idx = index.assume %qh_hi_idx_r [range(%qh_hi_idx_r, 2, 3)] : index
    %qh_half = index.rem %q, %c2_idx : index
    %qh_sh_base_i = index.mul %qh_half, %c4 : index
    %qh_sh_base = index.cast %qh_sh_base_i : index to i32
    %qhb_lo = view.load %qh_view[%qh_lo_idx] : view<4xi8> -> i8
    %qhb_hi = view.load %qh_view[%qh_hi_idx] : view<4xi8> -> i8
    %qhi_lo = scalar.extui %qhb_lo : i8 to i32
    %qhi_hi = scalar.extui %qhb_hi : i8 to i32
    %qhs_lo = scalar.shrui %qhi_lo, %qh_sh_base : i32
    %qhs_hi = scalar.shrui %qhi_hi, %qh_sh_base : i32
    %qhv_lo = vector.splat %qhs_lo : vector<4xi32>
    %qhv_hi = vector.splat %qhs_hi : vector<4xi32>
    %z_v4 = vector.splati 0 : vector<4xi32>
    %i1 = scalar.constant 1 : i32
    %i2 = scalar.constant 2 : i32
    %i3 = scalar.constant 3 : i32
    %sh01 = vector.insert %i1 into %z_v4[1] : i32, vector<4xi32>
    %sh012 = vector.insert %i2 into %sh01[2] : i32, vector<4xi32>
    %sh0123 = vector.insert %i3 into %sh012[3] : i32, vector<4xi32>
    %m1 = vector.splati 1 : vector<4xi32>
    %sh4 = vector.splati 4 : vector<4xi32>
    %qlo_s = vector.shrui %qhv_lo, %sh0123 : vector<4xi32>
    %qlo_b = vector.andi %qlo_s, %m1 : vector<4xi32>
    %b_lo = vector.shli %qlo_b, %sh4 : vector<4xi32>
    %qhi_s = vector.shrui %qhv_hi, %sh0123 : vector<4xi32>
    %qhi_b = vector.andi %qhi_s, %m1 : vector<4xi32>
    %b_hi = vector.shli %qhi_b, %sh4 : vector<4xi32>
    %q_orig = index.add %b_orig, %six_off : offset
    %q_view = buffer.view %staged[%q_orig] : buffer -> view<16xi8>
    %bytes4 = vector.load %q_view[%q4b] : view<16xi8> -> vector<4xi8>
    %u4 = vector.extui %bytes4 : vector<4xi8> to vector<4xi32>
    %m15 = vector.splati 15 : vector<4xi32>
    %c16i = vector.splati 16 : vector<4xi32>
    %lo_nib = vector.andi %u4, %m15 : vector<4xi32>
    %hi_nib = vector.shrui %u4, %sh4 : vector<4xi32>
    %lo_u = vector.ori %lo_nib, %b_lo : vector<4xi32>
    %hi_u = vector.ori %hi_nib, %b_hi : vector<4xi32>
    %lo_s = vector.subi %lo_u, %c16i : vector<4xi32>
    %hi_s = vector.subi %hi_u, %c16i : vector<4xi32>
    %lo_f = vector.sitofp %lo_s : vector<4xi32> to vector<4xf32>
    %hi_f = vector.sitofp %hi_s : vector<4xi32> to vector<4xf32>
    %lo_v = vector.mulf %lo_f, %dv : vector<4xf32>
    %hi_v = vector.mulf %hi_f, %dv : vector<4xf32>
"""


def _count_kernel(name, finish):
    s = (f'kernel.def export("{name}") @{name}() {{\n'
         "  %c1 = index.constant 1 : index\n"
         "  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index\n"
         "} launch(%req: buffer) {\n"
         "  %z0 = index.constant 0 : offset\n"
         "  %z8 = index.constant 8 : offset\n")
    if not finish:
        s += ("  %c0_64 = scalar.constant 0 : i64\n"
              "  %c0_32 = scalar.constant 0 : i32\n")
    s += ("  %v64 = buffer.view %req[%z0] : buffer -> view<1xi64>\n"
          "  %v32 = buffer.view %req[%z8] : buffer -> view<1xi32>\n")
    if finish:
        s += ("  %cnt32 = view.load %v32[0] : view<1xi32> -> i32\n"
              "  %cnt64 = scalar.extui %cnt32 : i32 to i64\n"
              "  view.store %cnt64, %v64[0] : i64, view<1xi64>\n")
    else:
        s += ("  view.store %c0_64, %v64[0] : i64, view<1xi64>\n"
              "  view.store %c0_32, %v32[0] : i32, view<1xi32>\n")
    return s + "  kernel.return\n}\n"


# ---------------------------------------------------------------- public API
def names(geo=None, target="strix"):
    return LAUNCHED[target] + LIBRARY


def emit(name, geo, target="strix"):
    """Full kernel text. `target` only selects the g_ple_embed variant (strix: resident table; r9700: streamed rows);
    every other kernel is identical on both GPUs. Flag: suffix `_x16` = the residual x is the fork's f16 4-stream
    residual (f32 otherwise)."""
    g = _d(geo)
    base, x16 = (name[:-4], True) if name.endswith("_x16") else (name, False)
    if base == "g_ple_embed" and not x16:
        return _embed_r9700(g) if target == "r9700" else _embed_strix(g)
    if base in ("g_ple_gate_norm", "g_ple_conv_add"):
        text = (_gate_norm if base == "g_ple_gate_norm" else _conv_add)(g, x16)
        if x16 and g.get("x16_pad"):   # the f16 residual's padded row stride (gen_hc.x16_stride)
            import gen_hc
            text = gen_hc.x16_stride(text, int(g["hc"]) * int(g["hidden"]), int(g["x16_pad"]))
        return text
    if name == "g_ple_commit":
        return _commit(g)
    if name == "g_ple_req":
        return _req(g)
    if name in ("g_ple_zero_cnt", "g_ple_finish_cnt"):
        return _count_kernel(name, name == "g_ple_finish_cnt")
    raise KeyError(name)


def stream_commands(geo):
    """R9700 program pieces of the streamed-table mechanism (everything outside the kernels):
      llm_ple_requests  llm.loom command: the request stage (token info, zero count, g_ple_req, finish count). Launched
                        once per epoch by the controller (execute_6(stage, metadata, origins, state, tokens, residual,
                        requests)) before the target stage.
      prepare_decls     prepare.loom imports: host_storage request root + the stage root name
      prepare_stages    prepare.loom (before `%smaller = ...`): one request stage per packing shape (config tokens + spans),
                        its stage id in control state [2112, 2624); the host_storage request root (u64 count at 0, i32 atomic
                        counter at 8, 64-byte records from 64; maximum * n_heads * 64 + 64 bytes); (checkpoint, ordinal) at 2048
      control_epoch     control.loom @epoch, before `%target = scf.if %verify`: run the request stage, fence, read_indirect
                        the misses from per_layer_token_embd (file window = the whole tensor) into the residual buffer,
                        join. The count read_indirect consumes is the u64 at byte 0 that g_ple_finish_cnt publishes.
      storage_residual  storage.loom %residual_bytes (the fork's constant: the whole stream_layout, not maximum * row)
    The control header grows 2048 -> 2688 and the HAL arguments become ptr<@HalBuffer> exactly as in ple_stream.py
    (OLD_HEADER/HEADER/CONTROL_AT/TABLE_AT and explicit_hal() are reused from there)."""
    import ple_stream as ps
    g = _d(geo)
    lay = stream_layout(g)
    rpt = lay["records_per_token"]
    llm = ("command.def public target(@device) @llm_ple_requests() launch(%metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer, %residual: buffer, %requests: buffer) {\n"
           "  %t = config.get @llm.tokens : index\n"
           "  %spans = config.get @llm.spans : index\n"
           "  %info_b = index.constant 16 : offset\n"
           "  %info_sz = index.scale %t, %info_b : index, offset -> offset\n"
           "  %info = buffer.alloca<global> align(256) %info_sz : buffer\n"
           "  kernel.launch @g_token_info[%t](%t, %spans, %metadata, %info) : [index](index, index, buffer, buffer)\n"
           "  kernel.launch @g_ple_zero_cnt[](%requests) : [](buffer)\n"
           "  kernel.launch @g_ple_req[%t](%t, %spans, %metadata, %info, %origins, %arena, %tokens, %residual, %requests) : [index](index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)\n"
           "  kernel.launch @g_ple_finish_cnt[](%requests) : [](buffer)\n"
           "  command.return\n}\n")
    decls = ('func.decl import("prepare", "host_storage") @ple_declare_requests(%bytes: i64, %alignment: i64) -> (i32)\n\n'
             '// "llm_ple_requests"\nglobal.rodata.def @ple_root = bytes("' + b"llm_ple_requests".hex() + '")\n')
    prep = ("  %ple_root = global.load @ple_root : buffer\n"
            f"  %ple_table_at = index.constant {ps.TABLE_AT} : offset\n"
            "  %ple_stages = buffer.view %state[%ple_table_at] : buffer -> view<128xi32>\n"
            "  scf.for %i = [%c0 to %count step %c1] {\n"
            "    %tokens = view.load %shape_view[%i, 0] : view<[%count]x2xi64> -> i64\n"
            "    %spans_s = view.load %shape_view[%i, 1] : view<[%count]x2xi64> -> i64\n"
            "    %tag = index.cast %i : index to i64\n"
            "    %rstage = func.call @stage(%ple_root, %tag) : (buffer, i64) -> (i32)\n"
            "    func.call @config_i64(%rstage, %tokens_key, %tokens) : (i32, buffer, i64)\n"
            "    func.call @config_i64(%rstage, %spans_key, %spans_s) : (i32, buffer, i64)\n"
            "    view.store %rstage, %ple_stages[%i] : i32, view<128xi32>\n"
            "  }\n"
            f"  %ple_rec_per_tok = scalar.constant {rpt} : i64\n"
            f"  %ple_hdr = scalar.constant {REQ_HDR} : i64\n"
            "  %ple_records = scalar.muli %maximum, %ple_rec_per_tok : i64\n"
            "  %ple_bytes = scalar.addi %ple_records, %ple_hdr : i64\n"
            "  %ple_ordinal = func.call @ple_declare_requests(%ple_bytes, %ple_hdr) : (i64, i64) -> (i32)\n"
            f"  %ple_at = index.constant {ps.CONTROL_AT} : offset\n"
            "  %ple_view = buffer.view %state[%ple_at] : buffer -> view<2xi32>\n"
            "  view.store %checkpoint, %ple_view[0] : i32, view<2xi32>\n"
            "  view.store %ple_ordinal, %ple_view[1] : i32, view<2xi32>\n")
    P = "ptr<@HalBuffer>"
    ctl = (f"  // PLE_STREAM_TURBO + GPU CACHE: probe {lay['slots'] // 1000}K-slot cache, stream only misses via read_indirect\n"
           f"  %ple_at = index.constant {ps.CONTROL_AT} : offset\n"
           "  %ple_view = buffer.view %control_state[%ple_at] : buffer -> view<2xi32>\n"
           "  %ple_source = view.load %ple_view[0] : view<2xi32> -> i32\n"
           "  %ple_ordinal = view.load %ple_view[1] : view<2xi32> -> i32\n"
           f"  %ple_table_at = index.constant {ps.TABLE_AT} : offset\n"
           "  %ple_stages = buffer.view %control_state[%ple_table_at] : buffer -> view<128xi32>\n"
           "  %ple_stage = view.load %ple_stages[%eff_index] : view<128xi32> -> i32\n"
           "  %ple_requests = func.call @ple_request_storage(%ple_ordinal) : (i32) -> (ref<@HalBuffer>)\n"
           "  %ple_req = ref.borrow %ple_requests : ref<@HalBuffer> -> ptr<@HalBuffer>\n"
           f"  %ple_work = func.call @execute_6(%ple_stage, %metadata, %origins, %state, %tokens, %residual, %ple_req) : (i32, {P}, {P}, {P}, {P}, {P}, {P}) -> (i64)\n"
           "  %ple_produced = func.call @ple_fence(%ple_work) : (i64) -> (ref<@HalFence>)\n"
           "  %ple_wait = ref.borrow %ple_produced : ref<@HalFence> -> ptr<@HalFence>\n"
           '  %ple_key = buffer.constant utf8("per_layer_token_embd.weight") : buffer\n'
           "  %ple_file, %ple_file_offset, %ple_h0_len = func.call @ple_parameter_file(%ple_source, %ple_key) : (i32, buffer) -> (ref<@HalFile>, i64, i64)\n"
           "  %ple_file_ptr = ref.borrow %ple_file : ref<@HalFile> -> ptr<@HalFile>\n"
           f"  %ple_span = scalar.constant {lay['file_window_bytes']} : i64\n"
           "  %ple_files = view.alloca<private> : view<1xptr<@HalFile>>\n"
           "  %ple_file_windows = view.alloca<private> : view<2xi64>\n"
           "  %ple_buffers = view.alloca<private> : view<1xptr<@HalBuffer>>\n"
           "  %ple_buffer_windows = view.alloca<private> : view<2xi64>\n"
           "  view.store %ple_file_ptr, %ple_files[0] : ptr<@HalFile>, view<1xptr<@HalFile>>\n"
           "  view.store %ple_file_offset, %ple_file_windows[0] : i64, view<2xi64>\n"
           "  view.store %ple_span, %ple_file_windows[1] : i64, view<2xi64>\n"
           "  view.store %residual, %ple_buffers[0] : ptr<@HalBuffer>, view<1xptr<@HalBuffer>>\n"
           "  %ple_c0 = scalar.constant 0 : i64\n"
           "  %ple_rest = scalar.constant -1 : i64\n"
           "  view.store %ple_c0, %ple_buffer_windows[0] : i64, view<2xi64>\n"
           "  view.store %ple_rest, %ple_buffer_windows[1] : i64, view<2xi64>\n"
           "  %ple_layout_at = index.constant 88 : offset\n"
           "  %ple_layout = buffer.view %control_state[%ple_layout_at] : buffer -> view<5xi64>\n"
           "  %ple_maximum = view.load %ple_layout[0] : view<5xi64> -> i64\n"
           f"  %ple_rec_per_tok = scalar.constant {rpt} : i64\n"
           f"  %ple_hdr = scalar.constant {REQ_HDR} : i64\n"
           "  %ple_records_length = scalar.muli %ple_maximum, %ple_rec_per_tok : i64\n"
           "  %ple_ready = func.call @ple_read_indirect(%ple_files, %ple_file_windows, %ple_buffers, %ple_buffer_windows, %ple_wait, %ple_req, %ple_hdr, %ple_records_length, %ple_req, %ple_c0) : (view<1xptr<@HalFile>>, view<2xi64>, view<1xptr<@HalBuffer>>, view<2xi64>, ptr<@HalFence>, ptr<@HalBuffer>, i64, i64, ptr<@HalBuffer>, i64) -> (ref<@HalFence>)\n"
           "  ref.release %ple_produced : ref<@HalFence>\n"
           "  ref.release %ple_file : ref<@HalFile>\n"
           "  ref.release %ple_requests : ref<@HalBuffer>\n"
           "  %ple_ready_ptr = ref.borrow %ple_ready : ref<@HalFence> -> ptr<@HalFence>\n"
           "  func.call @ple_join(%ple_ready_ptr) : (ptr<@HalFence>)\n"
           "  ref.release %ple_ready : ref<@HalFence>\n")
    storage = f"  %residual_bytes = scalar.constant {lay['end']} : i64\n"
    return {"llm_ple_requests": llm, "prepare_decls": decls, "prepare_stages": prep, "control_epoch": ctl,
            "storage_residual": storage}



def stream_package(prog_dir, geo, prefill):
    """Applies stream_commands(geo) to a drafted package's program directory (build.py, cfg ple_ngram.stream): prepare.loom
    (request stages, request root, control header 2688), control.loom (explicit HAL contract, the request stage + read before the
    target stage of @epoch and of @plain_epoch, the undrafted epoch), storage.loom (the residual allocation = stream_layout) and
    service.loom. llm.loom already holds @llm_ple_requests and the streamed g_ple_embed (gen_llm.py). Every file is patched in
    memory first: a failed match leaves the directory untouched. prefill: the largest epoch (the residual rows the layout holds)."""
    import os
    import re
    import ple_stream as ps
    g = _d(geo)
    if prefill > g["stage_tokens"]:
        raise SystemExit(f"gen_ple.stream_package: prefill {prefill} > the stream layout's {g['stage_tokens']} staged tokens")
    pc = stream_commands(g)
    rd = lambda n: open(os.path.join(prog_dir, n), encoding="utf-8").read()
    files = {n: rd(n) for n in ("prepare.loom", "control.loom", "storage.loom", "service.loom")}
    prep = files["prepare.loom"]
    prep = ps.sub1(prep, 'func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)\n',
                   'func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)\n\n' + pc["prepare_decls"], "prepare imports")
    prep = ps.sub1(prep, f"  %control_bytes = index.constant {ps.OLD_HEADER} : offset\n", f"  %control_bytes = index.constant {ps.HEADER} : offset\n",
                   "control header size")
    old = "  %smaller = scalar.cmpi ult, %maximum, %prefill : i64\n"
    files["prepare.loom"] = ps.sub1(prep, old, pc["prepare_stages"] + old, "prepare request stages")
    ctl = ps.explicit_hal(files["control.loom"])
    for name in ("header", "sampling_header"):   # every function that addresses the control state (as ple_stream.patch_control)
        old = f"  %{name} = index.constant {ps.OLD_HEADER} : offset\n"
        if old not in ctl:
            raise SystemExit(f"gen_ple.stream_package: no %{name} = {ps.OLD_HEADER} in control.loom")
        ctl = ctl.replace(old, f"  %{name} = index.constant {ps.HEADER} : offset\n")
    ctl = ps.sub1(ctl, 'func.decl import("runner") @execute_5(',
                  'func.decl import("runner", "fence") @ple_fence(%work: i64) -> (ref<@HalFence>)\n\n'
                  'func.decl import("runner", "join") @ple_join(%ready: ptr<@HalFence>)\n\n'
                  'func.decl import("storage", "buffer") @ple_request_storage(%ordinal: i32) -> (ref<@HalBuffer>)\n\n'
                  'func.decl import("parameters", "file") @ple_parameter_file(%source: i32, %key: buffer) -> (ref<@HalFile>, i64, i64)\n\n'
                  'func.decl import("experimental.hal.file", "read_indirect") @ple_read_indirect(%files: view<1xptr<@HalFile>> {access = read}, %file_windows: view<2xi64> {access = read}, %buffers: view<1xptr<@HalBuffer>> {access = read}, %buffer_windows: view<2xi64> {access = read}, %wait: ptr<@HalFence>, %records: ptr<@HalBuffer>, %records_offset: i64, %records_length: i64, %count: ptr<@HalBuffer>, %count_offset: i64) -> (ref<@HalFence>)\n\n'
                  'func.decl import("runner") @execute_5(', "control imports")
    if 'func.decl import("runner") @execute_6(' not in ctl:
        raise SystemExit("gen_ple.stream_package: control.loom declares no execute_6 (the request stage's launch)")
    # @epoch: before the target dispatch (the proposals have written the draft ids), with the gated epoch's shape
    m = re.search(r"func\.def public @epoch\(.*?\n  %target = scf\.if %verify -> \(i64\) \{\n", ctl, re.S)
    if not m:
        raise SystemExit("gen_ple.stream_package: no @epoch target dispatch")
    at = m.end() - len("  %target = scf.if %verify -> (i64) {\n")
    # an ungated controller (SPEC_OCC_MIN=0, no context gate) runs the epoch's own shape
    epoch_read = pc["control_epoch"] if "  %eff_index = " in m.group(0) else pc["control_epoch"].replace("%ple_stages[%eff_index]", "%ple_stages[%shape_index]")
    ctl = ctl[:at] + epoch_read + ctl[at:]
    # @plain_epoch (draft depth 0): before its one stage
    m = re.search(r"func\.def @plain_epoch\(.*?\n(  %completion = func\.call @execute_6\(%stage, )", ctl, re.S)
    if not m:
        raise SystemExit("gen_ple.stream_package: no @plain_epoch stage launch")
    ctl = ctl[:m.start(1)] + pc["control_epoch"].replace("%ple_stages[%eff_index]", "%ple_stages[%shape_index]") + ctl[m.start(1):]
    files["control.loom"] = ctl
    files["storage.loom"] = ps.sub1(files["storage.loom"], "  %residual_bytes = scalar.muli %maximum, %hidden_row : i64\n",
                                    pc["storage_residual"], "residual size")
    files["service.loom"] = ps.explicit_hal(files["service.loom"])
    for n, text in files.items():
        open(os.path.join(prog_dir, n), "w", encoding="utf-8").write(text)


# ================================================================ numpy references
def _f32(x):
    return np.asarray(x, np.float32)


def ple_context(tokens, first, prev, fresh, eos, image=None, image_token=None):
    """llama.cpp's per-token (t0, t1, t2) (llm_graph_input_qwen4exp_ple::set_input): t0 = the token (its own EOS does
    not cut); t1/t2 = the span's predecessors, from the span's previous tokens inside this epoch or the stored context
    `prev` = (ctx0, ctx1) (older, newer; raw ids, eos when fresh or empty); t1 == eos cuts t2 to eos.
    image[t] (optional bool per token, vision epochs) replaces that position's id with image_token everywhere it is read."""
    if image is not None:
        tokens = np.where(np.asarray(image, bool), image_token, np.asarray(tokens))
    T = len(tokens)
    out = np.zeros((T, 3), np.int64)
    for t in range(T):
        pos = t - first[t]
        c0, c1 = (eos, eos) if fresh[t] else prev[t]
        t1 = tokens[t - 1] if pos >= 1 else c1
        t2 = tokens[t - 2] if pos >= 2 else (c1 if pos >= 1 else c0)
        t0 = tokens[t]
        if t1 == eos:
            t2 = eos
        out[t] = (t0, t1, t2)
    return out


def ple_rows(ctx, geo):
    """Table row per (token, head) from (t0, t1, t2): heads [0, hpg) hash the bigram t0*m0 ^ t1*m1, heads [hpg, 2hpg)
    the trigram (^ t2*m2); row = mixed mod vocab[h] + offset[h] (the fork's signed rem + fix-up; equal to llama.cpp's
    unsigned modulo while mixed < 2**63, asserted in _d)."""
    g = _d(geo)
    m = [np.int64(v) for v in g["ple_multipliers"]]
    x2 = (ctx[:, 0] * m[0]) ^ (ctx[:, 1] * m[1])
    x3 = x2 ^ (ctx[:, 2] * m[2])
    rows = np.zeros((len(ctx), g["n_heads"]), np.int64)
    for h in range(g["n_heads"]):
        mixed = x3 if h >= g["ple_heads_per_ngram"] else x2
        r = np.fmod(mixed, g["ple_head_vocab"][h])
        r = np.where(r < 0, r + g["ple_head_vocab"][h], r)
        rows[:, h] = r + g["ple_head_offsets"][h]
    return rows


def dequant_q5_0_row(raw):
    """raw: uint8 [n_blocks * 22] -> f32 [n_blocks * 32] (d * (q - 16), q = nibble | qh bit << 4)."""
    b = np.asarray(raw, np.uint8).reshape(-1, Q5_BLOCK)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)[:, 0]
    qh = b[:, 2:6].copy().view(np.uint32)[:, 0]
    qs = b[:, 6:22].astype(np.int32)
    j = np.arange(16)
    lo = (qs & 15) | (((qh[:, None] >> j) & 1) << 4).astype(np.int32)
    hi = (qs >> 4) | (((qh[:, None] >> (j + 16)) & 1) << 4).astype(np.int32)
    q = np.concatenate([lo, hi], 1) - 16
    return (q.astype(np.float32) * d[:, None]).reshape(-1)


def ref_g_ple_embed(tokens, first, prev, fresh, live, table, geo, image=None):
    """g_ple_embed (Strix, resident table). Inputs per token t of the epoch: tokens[t] (tok_ids), first[t] (the span's
    first token index: metadata packet word 4), prev[t] = (ctx0, ctx1) the span's stored predecessor ids (arena slot
    header at %ple_base, stored +1, 0 = none -> eos), fresh[t] (span start position 0), live[t] (info[t, 2]).
    table: uint8 [rows, row_bytes] Q5_0 rows of per_layer_token_embd. Output emb f32 [T, n_heads * head_dim]
    (head-major, as llama.cpp build_inp_ple's get_rows + reshape); dead tokens are zero."""
    g = _d(geo)
    ctx = ple_context(tokens, first, prev, fresh, g["ple_eos"], image, g["ple_image_token"])
    rows = ple_rows(ctx, g)
    out = np.zeros((len(tokens), g["ple_dim"]), np.float32)
    for t in range(len(tokens)):
        if live[t]:
            out[t] = np.concatenate([dequant_q5_0_row(table[r]) for r in rows[t]])
    return out


def ref_g_ple_embed_r9700(live_rows, smap, cache_rows, staging, geo):
    """g_ple_embed (R9700, streamed). live_rows: info[t, 0] (>= 0 = live); smap int32 [T, n_heads] (cache slot or -1);
    cache_rows uint8 [slots, row_bytes]; staging uint8 [T * n_heads, row_bytes] (slot token*n_heads + head).
    Output f32 [T, ple_dim] (dead tokens zero)."""
    g = _d(geo)
    T = len(live_rows)
    out = np.zeros((T, g["ple_dim"]), np.float32)
    for t in range(T):
        if live_rows[t] >= 0:
            out[t] = np.concatenate([dequant_q5_0_row(cache_rows[smap[t, h]] if smap[t, h] >= 0
                                                      else staging[t * g["n_heads"] + h]) for h in range(g["n_heads"])])
    return out


def ref_g_ple_req(rows, live, tags, claims, geo):
    """g_ple_req (+ zero_cnt / finish_cnt). rows int64 [T, n_heads] from ple_rows (the kernel recomputes them exactly
    like g_ple_embed); live [T]; tags int64 [slots], claims int32 [slots]: the cache state in the residual buffer
    (updated in place). Returns (count, records int64 [count, 8], smap int32 [T, n_heads]). The kernel's record order
    and the winner among same-slot misses are scheduling-dependent: compare records as a set; this ref processes
    (token, head) in order. Each record: (file_off = row * row_bytes (+ per-head file offset, all 0), buffer offset of
    the cache row (winner) or staging slot, row_bytes, 0...). Hit: smap = slot, no record."""
    g = _d(geo)
    lay = stream_layout(g)
    rb, nh, log2 = g["row_bytes"], g["n_heads"], g["ple_cache_slots_log2"]
    smap = np.zeros(rows.shape, np.int32)
    recs = []
    for t in range(rows.shape[0]):
        if not live[t]:
            continue
        for h in range(nh):
            f_off = int(rows[t, h]) * rb + g["ple_file_head_offsets"][h]
            key = f_off + 1
            f_row = f_off // rb
            slot = (f_row ^ (f_row >> log2)) & ((1 << log2) - 1)
            if tags[slot] == key:
                smap[t, h] = slot
                continue
            prev = claims[slot]
            claims[slot] += 1
            if prev == 0:
                tags[slot] = key
                smap[t, h] = slot
                buf = lay["rows"] + slot * rb
            else:
                smap[t, h] = -1
                buf = lay["staging"] + (t * nh + h) * rb
            recs.append([f_off, buf, rb, 0, 0, 0, 0, 0])
    return len(recs), np.array(recs, np.int64).reshape(-1, 8), smap


def ref_g_ple_zero_cnt(req):
    """req: uint8 request root; zeroes the u64 count at 0 and the i32 atomic counter at 8."""
    req[0:12] = 0
    return req


def ref_g_ple_finish_cnt(req):
    """Publishes the i32 counter at 8 as the u64 count at 0 (what read_indirect consumes)."""
    req[0:8] = np.frombuffer(np.uint64(np.frombuffer(req[8:12].tobytes(), np.uint32)[0]).tobytes(), np.uint8)
    return req


def ref_g_ple_gate_norm(key, value, x, nk, nq, nc, geo, x16=True):
    """g_ple_gate_norm(_x16). key f32 [T, HC*H] (ple_key @ emb), value f32 [T, H] (ple_value @ emb), x residual
    [T, HC*H] (f16 with _x16), norms f32 [HC*H]. Per (token, stream s): s = <rms(k_s)*nk_s, rms(x_s)*nq_s> / sqrt(H);
    gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6))); gv_s = value * gate; gvn_s = rms(gv_s) * nc_s.
    Returns (gv, gvn) f32 [T, HC*H]. f32 math; the kernel's reduction order and logisticf<afn> differ in the last bits."""
    g = _d(geo)
    T, H, HC, eps = key.shape[0], g["hidden"], g["hc"], np.float32(g["eps"])
    k = _f32(key).reshape(T, HC, H)
    xx = np.asarray(x).astype(np.float32).reshape(T, HC, H)
    rk = 1 / np.sqrt((k * k).sum(-1, keepdims=True, dtype=np.float32) / np.float32(H) + eps)
    rq = 1 / np.sqrt((xx * xx).sum(-1, keepdims=True, dtype=np.float32) / np.float32(H) + eps)
    kn = k * rk * _f32(nk).reshape(HC, H)
    qn = xx * rq * _f32(nq).reshape(HC, H)
    s = (kn * qn).sum(-1, dtype=np.float32) * np.float32(1 / H ** 0.5)
    gate = 1 / (1 + np.exp(-(np.sign(s) * np.sqrt(np.maximum(np.abs(s), np.float32(1e-6))))))
    gv = _f32(value)[:, None, :] * gate[..., None].astype(np.float32)
    rg = 1 / np.sqrt((gv * gv).sum(-1, keepdims=True, dtype=np.float32) / np.float32(H) + eps)
    gvn = gv * rg * _f32(nc).reshape(HC, H)
    return gv.reshape(T, -1).astype(np.float32), gvn.reshape(T, -1).astype(np.float32)


def ref_g_ple_conv_add(gv, gvn, cw, x, first, hist, fresh, live, geo, x16=True):
    """g_ple_conv_add(_x16). gv, gvn f32 [T, HC*H]; cw f32 [HC*H, K] (ple_conv1d, GGUF [K, HC*H]); x [T, HC*H]
    (f16 with _x16; updated and returned); first[t] the span's first token index; hist[t] f32 [(K-1)*ngram, HC*H] the
    span's stored gvn history (oldest first) or ignored when fresh[t] (zeros). Live tokens:
    x += gv + silu(sum_k cw[:, k] * gvn[t - (K-1-k)*ngram]) (inputs before the span from the history)."""
    g = _d(geo)
    K, dil, nh_ = g["ple_conv_kernel"], g["ple_ngram"], g["hist"]
    out = np.array(x, copy=True)
    for t in range(gv.shape[0]):
        if not live[t]:
            continue
        pos = t - first[t]
        acc = np.zeros(gv.shape[1], np.float32)
        for k in range(K):
            lag = (K - 1 - k) * dil
            if pos >= lag:
                v = gvn[t - lag]
            elif fresh[t]:
                v = np.zeros(gv.shape[1], np.float32)
            else:
                v = hist[t][pos + nh_ - lag]
            acc = acc + _f32(v) * _f32(cw[:, k])
        conv = acc / (1 + np.exp(-acc))
        new = np.float32(out[t].astype(np.float32)) + (_f32(gv[t]) + conv.astype(np.float32))
        out[t] = new.astype(out.dtype)
    return out


def ref_g_ple_commit(gvn, tokens, first, length, hist_old, ctx_old, fresh, geo, image=None):
    """g_ple_commit, one span: new history [(K-1)*ngram, HC*H] = the last (K-1)*ngram gvn rows of the stream formed by
    the old history (zeros when fresh) followed by this span's `length` rows; new context = (id + 1) of the span's last
    two tokens (raw ids; the EOS cut is applied when they are read) (older from the old context / eos + 1 when the span has one token)."""
    g = _d(geo)
    hist = g["hist"]
    if image is not None:       # vision epoch: image positions are stored as the image token id
        tokens = np.where(np.asarray(image, bool), g["ple_image_token"], np.asarray(tokens))
    old = np.zeros((hist, gvn.shape[1]), np.float32) if fresh else _f32(hist_old)
    seq = np.concatenate([old, _f32(gvn[first:first + length])])
    new_hist = seq[-hist:]
    nt1 = int(tokens[first + length - 1]) + 1
    if length >= 2:
        nt0 = int(tokens[first + length - 2]) + 1
    else:
        nt0 = g["ple_eos"] + 1 if fresh else int(ctx_old[1])
    return new_hist, (nt0, nt1)
