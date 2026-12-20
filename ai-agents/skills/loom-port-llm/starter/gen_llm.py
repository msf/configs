# Generates llm.loom: kernel library + forward-pass command program for a dense
# decoder-only LLM stored as GGUF, driven by a config JSON from inspect_gguf.py.
#
# Generalized from the Muse Glimmer 30B port; end-to-end validated (llama.cpp
# golden, 1k-32k prompts) on Qwen3-0.6B. Supported:
#   * head_dim 64, 128 or 256, any query/KV head counts with heads % kv_heads == 0
#   * q/k/v projection biases (qwen2: cfg attn_bias, added by g_qk_rope_store)
#   * GGUF weight formats in formats.py (q4_k, q5_k, q6_k, q8_0, q5_0, ...; mixed per tensor is fine)
#   * RMSNorm, SwiGLU FFN, NeoX or interleaved ("norm") RoPE, optional per-head
#     Q/K RMSNorm, optional per-layer sliding window, optional sigmoid attention
#     output gate and post-attention/post-FFN norms (Glimmer), optional
#     embedding RMSNorm, tied or separate output head.
# The head keeps the top-64 candidates for sampling; an optional final logit softcap/scale
# (cfg logit_softcap / logit_scale) is applied to the sampling logits (argmax unaffected).
import json, math, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_gdn import gdn_geometry, gdn_kernels, recurrence_pf, split_qgate, chunk_mode, chunk11_mode, chunk11_fuse, chunk11_gate, fused_mode, fused11_mode, skip_long_whole  # noqa: E402
from formats import SPLIT, SCALE_DIV  # noqa: E402
from attention_masks import full_blocks  # noqa: E402

CFG = json.load(open(os.environ.get("LLM_CONFIG") or sys.argv[1]))
H = CFG["hidden"]; HG = H // 32          # hidden size, 32-value groups per hidden row
QH, KVH, D = CFG["heads"], CFG["kv_heads"], CFG["head_dim"]
V, L = CFG["vocab"], CFG["layers"]
# Per-layer FFN width (Gemma-4 E2B: 6144 then 12288); buffers are sized for the widest.
FFL = CFG["ffn"] if isinstance(CFG["ffn"], list) else [CFG["ffn"]] * L
FF = max(FFL)
FF_UNIFORM = len(set(FFL)) == 1
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft"))
import gen_draft  # noqa: E402  speculative decoding (LLM_DRAFT, set by build.py): verify + drafter programs
MTP_LAYER = None
from gen_gdn import single_form  # noqa: E402
single_form(gen_draft.DRAFT["kind"] if gen_draft.enabled() else None)
if gen_draft.enabled() and gen_draft.DRAFT["kind"] == "mtp":
    MTP_LAYER = CFG["mtp"]["layers"][0]
    _w = CFG["tensors"].get(f"blk.{MTP_LAYER}.ffn_gate.weight", {"shape": [0, FF]})["shape"][1]   # MoE block: no dense FFN
    assert _w in FFL, f"MTP block FFN width {_w} differs from the trunk's {sorted(set(FFL))}"
    FFL = FFL + [_w] * (MTP_LAYER + 1 - len(FFL))   # layer_text(MTP_LAYER) reads FFL[MTP_LAYER]
# MTP_BLOCK_PREP=q8_0|q4_0 (safetensors checkpoint with a BF16 NextN block, e.g. the Quark MXFP4 card): the block's matrices are read from
# a load-time copy (weights.loom, draft/prep_weights.py bf16 -> q8_0 / q4_0). Only the MTP programs read them (the verified path never does),
# so the proposals get int8 matvecs over 1/4 or 1/2 of the BF16 bytes and only acceptance moves. Tensors are retyped here; entries are
# {tensor: (src, dst, 32-value blocks)} for the weight policy.
MBLK_PREP = {}
if MTP_LAYER is not None and os.environ.get("MTP_BLOCK_PREP"):
    _mdst = os.environ["MTP_BLOCK_PREP"]
    assert _mdst in ("q8_0", "q4_0"), f"MTP_BLOCK_PREP={_mdst}: q8_0 or q4_0"
    assert (CFG.get("source") or {}).get("kind") == "safetensors", "MTP_BLOCK_PREP prepares tensors through the safetensors weight policy"
    for _n, _t in CFG["tensors"].items():
        if _n.startswith(f"blk.{MTP_LAYER}.") and _t["type"] == "bf16" and len(_t["shape"]) == 2 and _t["shape"][0] % 32 == 0:
            MBLK_PREP[_n] = ("bf16", _mdst, _t["shape"][0] * _t["shape"][1] // 32)
            _t["type"] = _mdst
# VERIFY_HEAD_PREP=q8_0 (choice decode.head.verify; safetensors checkpoint with an untied BF16 head): the verified head (every program's
# argmax / sampling head) reads a load-time Q8_0 copy instead of the BF16 tensor, in HEAD_PIECE_ROWS-row pieces (prep_weights.piece_entries:
# separately prepared tensors, so the load-time staging stays one piece wide). It CHANGES the verified output (lossy weights, int8
# activations as the trunk's matvecs): opt-in, gated. HEAD_SRC_FMT keeps the checkpoint's format for the proposal-head copy.
HEAD_SRC_FMT = {}
VHEAD_PREP = os.environ.get("VERIFY_HEAD_PREP") or None
HEAD_PIECE_ROWS = int(os.environ.get("HEAD_PIECE_ROWS", "16384") or 16384)
if VHEAD_PREP:
    _hn = "output.weight"
    assert VHEAD_PREP == "q8_0", f"VERIFY_HEAD_PREP={VHEAD_PREP}: q8_0"
    assert (CFG.get("source") or {}).get("kind") == "safetensors" and CFG["tensors"].get(_hn, {}).get("type") == "bf16", \
        "VERIFY_HEAD_PREP prepares an untied BF16 head of a safetensors checkpoint"
    HEAD_SRC_FMT[_hn] = "bf16"
    CFG["tensors"][_hn]["type"] = VHEAD_PREP


def src_fmt(name):
    """The checkpoint's own format of a tensor (VERIFY_HEAD_PREP retypes the head to its prepared copy)."""
    return HEAD_SRC_FMT.get(name) or CFG["tensors"][name]["type"]


def nff(i):
    """index SSA of layer i's FFN width."""
    return "%nFF" if FF_UNIFORM else f"%nFF{FFL[i]}"
# Layers whose ffn_gate and ffn_up use different formats (unsloth UD quants) run two projections + g_silu_mul.
MIXED_FFN = any(t["type"] in SPLIT for t in CFG["tensors"].values()) or any(n.endswith("ffn_gate.weight") and CFG["tensors"].get(n.replace("ffn_gate", "ffn_up"), {}).get("type") not in (None, t["type"])
                for n, t in CFG["tensors"].items())
G = QH // KVH                             # query heads per KV head (waves per attention workgroup)
# Prefill flash attention (gen_flash2.py) tiles head_dim over 32*G lanes: it needs a power-of-two group.
# Otherwise (Qwen3.8: 6) every prefill token takes the listed split-K path (correct, slower prefill).
NO_FLASH = os.environ.get("NO_FLASH2") == "1"
assert D in (64, 128, 256), "attention kernels support head_dim 64, 128 or 256 (lane l owns dims l, l+32, ...)"
DL = D // 32                              # head dims per lane in the attention kernels
RD = CFG.get("rope_dims") or D            # rotary dims (partial RoPE rotates the first RD dims)
assert RD % 64 == 0 and RD <= D, "rope_dims must be a multiple of 64"
assert QH % KVH == 0 and G <= 16, "need heads % kv_heads == 0 and at most 16 query heads per KV head"
assert HG <= 256 and H % 32 == 0, "hidden must be a multiple of 32 and at most 8192"
import attn_rules  # noqa: E402  decode attention variants (ATTN_* env), shared with make_kernel_tests.py
from attn_rules import UNROLL, ATTN_MT, ATTN_MT_FROM  # noqa: E402
POS_BYTES = KVH * D * 2                   # F16 K (or V) bytes per position
WINDOW = CFG.get("sliding_window") or 0   # keys kept by sliding layers (0: none)
GATE = CFG.get("attn_gate", False)       # True: separate attn_gate tensor; "fused_q": attn_q packs [q | gate] per head
FUSED_Q = GATE == "fused_q"
# "per_head": attn_gate has one row per query head (spark2_5): sigmoid(x Wg^T)[head] scales that head's whole output.
# g_gate_heads broadcasts the logit over the head's D dims, so every attention path applies it as an elementwise gate.
HEAD_GATE = GATE == "per_head"
# Attention layers project q | k | v with one fused attn_qkv tensor (spark2_5); g_split_qkv splits the rows.
QKV_FUSED = bool(CFG.get("attn_qkv", False))
GELU = CFG.get("ffn_act") == "gelu"      # GEGLU FFN (gelu-tanh, llama.cpp LLM_FFN_GELU) instead of SwiGLU
RECUR = set(CFG.get("recurrent_layers", []))  # gated delta-net layers (hybrid models)
GDN = gdn_geometry(CFG) if RECUR else None
FFN_NORM = CFG.get("ffn_norm_tensor", "ffn_norm")
# The R9700 (gfx12) prefill stack of #656 is opt-in per model (llm_config rdna4_f16_ffn, or GEMM_F16O=swiglu): the f16-output
# swiglu group, the gen_flash2s.py flash-twin trims and the split-dims sliding twin; other packages keep the default twins.
from gen_gemm_rdna4 import f16o_swiglu as _f16o_stack  # noqa: E402
from flash2_rdna4 import twin_names  # noqa: E402  K -> K_rdna4 (target(@rdna4)) for the per-target decode attention twin
if _f16o_stack(CFG):
    os.environ.setdefault("FLASH2_TRIM", "1")
    os.environ.setdefault("FLASH2_B", "2")    # gemma4 E2B head_dim 512 / 8 heads per KV head: the key-split two-heads-per-wave global-layer flash twin (flash2_b2.py)
MOE = CFG.get("moe")                      # MoE FFN (gen_moe.py: router + top-k experts, optional shared experts)
MOE_LAYERS = set(range(MOE["leading_dense"], CFG["layers"])) | ({MTP_LAYER} if MTP_LAYER is not None else set()) if MOE else set()
FS = (MOE or {}).get("shared_ffn", 0)     # shared-expert FFN width (0: none)
SHGATE = (MOE or {}).get("shared_gate", False)   # Qwen-style sigmoid gate on the shared experts (ffn_gate_inp_shexp)
# QSA sparse attention (llama.cpp qwen4exp; gen_qsa.py), opt-in: cfg qsa.mode "sparse". "dense" (the default) and every
# other model leave the generated text unchanged. QSA_SLOT: QSA layer -> indexer slot (two per extra arena plane, after the
# 2 x kv_layers KV planes); the MTP NextN block's indexer is slot 0 of one extra plane of the draft K/V region.
QSA = CFG.get("qsa") if (CFG.get("qsa") or {}).get("mode") == "sparse" else None
QGEO, QSA_SLOT, QSA_MTP = None, {}, False
if QSA:
    import gen_qsa  # noqa: E402
    QGEO = gen_qsa.Geo(CFG)
    QSA_SLOT = {i: n for n, i in enumerate(QSA.get("layers") or [j for j in range(L) if j not in set(CFG.get("recurrent_layers", []))])}
    QSA_MTP = MTP_LAYER is not None and f"blk.{MTP_LAYER}.indexer.k_proj.weight" in CFG["tensors"]
SINKS = CFG.get("attn_sinks", False)      # learned per-head softmax sink logits (attn_sinks)
assert not (SINKS and GATE), "attention sinks ride in the output gate's argument of the attention kernels: not both"
POST_NORM = CFG.get("post_norms", False)
POST_EPS = CFG.get("post_norm_eps", 1e-8)
EMBED_NORM = CFG.get("embed_norm", False)
_LS = CFG.get("logit_scale") or 1.0; _SC = CFG.get("logit_softcap") or 0.0
PEN_FAR = 1000.0   # softcap models: |scale * z / cap| beyond this encodes a penalized logit at or past the cap (pen_back)
if not _SC and os.environ.get("FINAL_SOFTCAP", "0") not in ("", "0"):   # choice sampling.final_softcap: gemma4 configs name the cap final_softcap
    _SC = CFG.get("final_softcap") or 0.0
if _SC:  # sampling sees llama.cpp's logits: softcap * tanh(scale * z / softcap) (argmax unaffected)
    SOFTCAP_STORE = (f"            %sc_y = scalar.mulf %best, %sc_k : f32\n            %sc_y2 = scalar.addf %sc_y, %sc_y : f32\n"
                     f"            %sc_e = scalar.expf<afn> %sc_y2 : f32\n            %sc_one = scalar.constant 1.0 : f32\n            %sc_two = scalar.constant 2.0 : f32\n"
                     f"            %sc_d = scalar.addf %sc_e, %sc_one : f32\n            %sc_q = scalar.divf %sc_two, %sc_d : f32\n            %sc_t = scalar.subf %sc_one, %sc_q : f32\n"
                     f"            %sc_cap = scalar.constant {float(_SC)} : f32\n            %sc_v = scalar.mulf %sc_t, %sc_cap : f32\n"
                     # a penalized logit at or beyond the cap (g_penalize, pen_back) is stored as scale*z/cap = +-(PEN_FAR + |y|)
                     f"            %sc_abs = scalar.absf %sc_y : f32\n            %sc_far_at = scalar.constant {PEN_FAR} : f32\n"
                     f"            %sc_far = scalar.cmpf ogt, %sc_abs, %sc_far_at : f32\n            %sc_mag = scalar.subf %sc_abs, %sc_far_at : f32\n"
                     f"            %sc_zero = scalar.constant 0.0 : f32\n            %sc_nmag = scalar.subf %sc_zero, %sc_mag : f32\n"
                     f"            %sc_neg = scalar.cmpf olt, %sc_y, %sc_zero : f32\n            %sc_lin = scf.select %sc_neg, %sc_nmag, %sc_mag : f32\n"
                     f"            %sc_out = scf.select %sc_far, %sc_lin, %sc_v : f32\n"
                     f"            view.store %sc_out, %cand_v[%rr] : f32, view<64xf32>")
    SOFTCAP_STORE = f"            %sc_k = scalar.constant {float(_LS) / float(_SC)} : f32\n" + SOFTCAP_STORE
elif CFG.get("logit_divisor"):   # granite: llama.cpp divides the logits by granite.logit_scale (argmax unaffected)
    SOFTCAP_STORE = (f"            %ld_k = scalar.constant {1.0 / float(CFG['logit_divisor'])!r} : f32\n            %ld_v = scalar.mulf %best, %ld_k : f32\n"
                     "            view.store %ld_v, %cand_v[%rr] : f32, view<64xf32>")
else:
    SOFTCAP_STORE = "            view.store %best, %cand_v[%rr] : f32, view<64xf32>"
EPS = CFG["rms_eps"]
QK_NORM = CFG.get("qk_norm", False)
Q_SCALE = CFG.get("q_scale")              # granite: attention.scale instead of 1/sqrt(head_dim), as a factor on the stored queries (None: 1/sqrt(head_dim))
# Attention projection biases (qwen2: q, k, v; inspect_gguf.py lists them): g_qk_rope_store adds each as it reads the
# projection, before the QK norm and RoPE, so every producer (decode matvecs, prefill GEMMs, verify) gets them.
QKV_BIAS = [p for p in ("q", "k", "v") if p in (CFG.get("attn_bias") or [])]
assert not (QKV_BIAS and FUSED_Q), "attn_q bias with a fused [q | gate] projection: split the bias too"
ROPE = CFG.get("rope_type", "neox")       # "neox": pairs (d, d+64); "norm": pairs (2d, 2d+1)
THETA = CFG["rope_theta"]
# Sliding layers with their own RoPE base / rotary dims at the same head_dim (spark2_5: rope.freq_base_swa,
# rope.dimension_count_swa; llama.cpp hparams.n_rot(il), rope_freq_base_train_swa): g_qk_rope_store_swa.
# (A different head_dim on sliding layers, Gemma-4, is reference/gemma4-example's.)
RD_SWA, THETA_SWA = CFG.get("rope_dims_swa") or RD, CFG.get("rope_theta_swa") or THETA
# cfg rope_scaling_swa "none": the global layers' YaRN does not apply to the sliding ones (mellum), which then take
# g_qk_rope_store_swa even at the same base and dims.
SWA_ROPE = bool(CFG.get("sliding_layers")) and (CFG.get("head_dim_swa") or D) == D and (
    (RD_SWA, THETA_SWA) != (RD, THETA) or bool(CFG.get("rope_scaling")) and CFG.get("rope_scaling_swa") == "none")
assert not SWA_ROPE or (RD_SWA % 64 == 0 and RD_SWA <= D), "rope_dims_swa must be a multiple of 64"
FREQ_FACTORS = CFG.get("rope_freq_factors")  # per rotary pair: frequency / factor (llama3 rope_freqs; global layers only)
TENS = CFG["tensors"]                     # tensor name -> {"type": fmt, "shape": [...]}
# Hyper-connections (cfg "hc", GGUF arch qwen4exp generic path; hc_llm.py): HC residual streams mixed into each block's input. The
# mixers read prepared copies of BF16 GGUF tensors (draft/prep_weights.hc_prep_entries, weights.loom); they join TENS here.
HCW = None
HC_PREP = {}
X_HC_ALLOCA = "  %x = buffer.alloca<global> align(256) %xw_size : buffer\n"   # gen_draft.advance_program binds %x to the residual allocation instead
PLE_NG = CFG.get("ple_ngram")             # n-gram per-layer embedding (gen_ple.py) at the layers PLE_NG["layers"]
if CFG.get("hc"):
    import hc_llm  # noqa: E402
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft"))
    import prep_weights as _pw  # noqa: E402
    HCW = hc_llm.HC(CFG)
    _mtpl = list(CFG["mtp"]["layers"]) if MTP_LAYER is not None else []
    _hc_src = {_n: _t["type"] for _n, _t in TENS.items()}   # the checkpoint's formats (the prepared copies reuse some names: hc_*_up)
    TENS.update(HCW.tensors(L, _mtpl, set(CFG.get("recurrent_layers", [])), CFG["gdn"]["v_heads"]))
    HC_PREP = _pw.hc_prep_entries(dict(hidden=H, hc=HCW.HC, rank=HCW.R, layers=L, recurrent_layers=CFG.get("recurrent_layers", []),
                                       v_heads=CFG["gdn"]["v_heads"], mtp_layers=len(_mtpl)), fmt=HCW.fmt,
                                  src_fmt=lambda n: _hc_src.get(n, "bf16"))
    for _n, _t in list(TENS.items()):   # small BF16 tensors read as F32 (the PLE conv1d)
        if _t["type"] == "bf16" and _n.endswith("ple_conv1d.weight"):
            HC_PREP.update(_pw.element_entries({_n: ("bf16e", "f32_copy", _t["shape"])}))
            TENS[_n] = dict(_t, type="f32")
# choice moe.route.bf16_copy (MOE_ROUTE_BF16, opt-in): an F32 router (ffn_gate_inp.weight) is read as a BF16 copy converted at load
# (prep f32e -> bf16_copy, round to nearest even): every router kernel (g_moe_route*, g_moe_route_gemm_live) reads half the bytes.
if os.environ.get("MOE_ROUTE_BF16", "0").strip().lower() not in ("", "0", "false", "no", "off") and CFG.get("moe"):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft"))
    import prep_weights as _pw  # noqa: E402
    for _n, _t in list(TENS.items()):
        if _n.endswith("ffn_gate_inp.weight") and _t["type"] == "f32" and len(_t["shape"]) == 2:
            HC_PREP.update(_pw.element_entries({_n: ("f32e", "bf16_copy", _t["shape"])}))
            TENS[_n] = dict(_t, type="bf16")
# Gate activation (cfg attn_gate_act): sigmoid (default), or softplus (laguna) on a per-head gate, which g_gate_heads
# applies to the head's logit so the attention kernels multiply by the stored value.
GATE_ACT = CFG.get("attn_gate_act", "sigmoid")
assert GATE_ACT == "sigmoid" or (HEAD_GATE and GATE_ACT == "softplus"), f"attn_gate_act {GATE_ACT}: per-head softplus or sigmoid"
# Query heads per layer (cfg layer_heads; laguna: 48 on full-attention layers, 64 on sliding ones). QH is the widest
# (buffers); the attention kernels of a narrower layer are generated again for its head count (suffix _h<heads>).
LH = list(CFG.get("layer_heads") or [QH] * L)
# MTP NextN blocks sit after the trunk (indices L..) at full width.
LH += [QH] * (max((CFG.get("mtp") or {}).get("layers", []), default=L - 1) + 1 - len(LH))
NARROW = sorted(set(LH) - {QH})
assert all(h % KVH == 0 and h // KVH <= 16 for h in NARROW), "layer_heads: multiples of kv_heads, at most 16 per KV head"
OUT_BIAS = CFG.get("attn_out_bias", False)   # attn_output.bias on every attention layer (gpt-oss): g_bias_add
# YaRN RoPE scaling (cfg rope_scaling, inspect_gguf.py; llama.cpp ggml rope_yarn with ext_factor 1): pair i's
# frequency theta^(-2i/RD) times 1 - (1 - 1/factor) * ramp(i), ramp = clamp((i - low) / (high - low), 0, 1), and the
# rotated values times mscale.
YARN = CFG.get("rope_scaling") if (CFG.get("rope_scaling") or {}).get("type") == "yarn" else None


def yarn_constants(y, rd, theta):
    """(low, 1 / max(0.001, high - low), 1 - 1/factor, mscale) of llama.cpp's YaRN (ggml_rope_yarn_corr_dims) for a
    RoPE of rd rotated dims and base theta; y: a cfg rope_scaling block (factor, orig_ctx, beta_fast/slow, attn_factor)."""
    f, n0 = float(y["factor"]), float(y["orig_ctx"])
    dim = lambda rot: rd * math.log(n0 / (rot * 2 * math.pi)) / (2 * math.log(theta))
    low, high = max(0.0, float(math.floor(dim(y.get("beta_fast", 32.0))))), min(rd - 1.0, float(math.ceil(dim(y.get("beta_slow", 1.0)))))
    mscale = y.get("attn_factor", 1.0) * (1.0 + 0.1 * math.log(f))
    return low, 1.0 / max(0.001, high - low), 1.0 - 1.0 / f, mscale

from formats import FMT, SB, LOWBIT, ICODES as IQ_FMTS, SPLIT, SCALE_DIV, ONE_SCALE  # noqa: E402  bytes / values per block of each decoded format
if HCW:   # the mixers' prepared Q4_0 down / up copies decode on int8 activations (the pre / act kernels write them)
    IQ_FMTS = IQ_FMTS | {"q4_0"}


def row_bytes(fmt, k):
    return k // SB[fmt] * FMT[fmt]


def fmt_of(name):
    return TENS[name]["type"]


def tensor_bytes(name):
    t = TENS[name]
    n = 1
    for d in t["shape"]:
        n *= d
    if t["type"] == "f32":
        return n * 4
    if t["type"] in ("f16", "bf16"):
        return n * 2
    return n // SB[t["type"]] * FMT[t["type"]]


COMMON = r"""
// Paged KV: 2 planes per layer (layer-major, K then V); one position holds the
// KV heads x 128 F16 values in 16-position pages mapped per session row.
func.def inline @g_kv_offset(%origins: buffer, %row: index, %position: index, %blocks: index, %plane: index, %pool: index) -> (offset) {
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %record_stride = index.constant 40 : offset
  %position_bytes = index.constant 512 : offset
  %bounded_row = index.assume %row [range(%row, 0, 2147483646)] : index
  %bounded_position = index.assume %position [range(%position, 0, 262143)] : index
  %record_offset = index.scale %bounded_row, %record_stride : index, offset -> offset
  %records = buffer.view %origins[%record_offset] : buffer -> view<5xi64>
  %map64 = view.load %records[4] : view<5xi64> -> i64
  %map_bound = scalar.assume %map64 [range(%map64, 0, 9223372036854775807)] : i64
  %map_origin = index.cast %map_bound : i64 to offset
  %page_value = index.div %bounded_position, %c16 : index
  %last = index.sub %blocks, %c1 : index
  %page = index.assume %page_value [range(%page_value, 0, %last), lt(%page_value, %blocks)] : index
  %map = buffer.view %origins[%map_origin] : buffer -> view<[%blocks]xi32>
  %physical32 = view.load %map[%page] : view<[%blocks]xi32> -> i32
  %bounded_physical = scalar.assume %physical32 [range(%physical32, 0, 134217727)] : i32
  %physical = index.cast %bounded_physical : i32 to index
  %page_base = index.mul %physical, %c16 : index
  %within = index.rem %bounded_position, %c16 : index
  %slot = index.add %page_base, %within : index
  %plane_slot = index.madd %plane, %pool, %slot : index
  %bytes = index.scale %plane_slot, %position_bytes : index, offset -> offset
  func.return %bytes : offset
}

// Q4_K / Q5_K 6-bit scale and minimum of group `group` (0-7) of a superblock,
// from hrx-loom-library motif/format/ggml/q4_k.loom.
func.def inline @g_k_scale_minimum(%packed_scales: vector<3xi32>, %group: index) -> (i32, i32) {
  %bounded_group = index.assume %group [range(%group, 0, 7)] : index
  %scale0 = vector.extract %packed_scales[0] : vector<3xi32> -> i32
  %scale1 = vector.extract %packed_scales[1] : vector<3xi32> -> i32
  %scale2 = vector.extract %packed_scales[2] : vector<3xi32> -> i32
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c2_i32 = scalar.constant 2 : i32
  %c4_i32 = scalar.constant 4 : i32
  %c15_i32 = scalar.constant 15 : i32
  %c48_i32 = scalar.constant 48 : i32
  %is_low_group = index.cmp ult, %bounded_group, %c4 : index
  %lane = index.rem %bounded_group, %c4 : index
  %shift_index = index.mul %lane, %c8 : index
  %shift = index.cast %shift_index : index to i32
  %high_shift = scalar.addi %shift, %c2_i32 : i32
  %minimum_shift = scalar.addi %shift, %c4_i32 : i32
  %scale_low_source = scf.select %is_low_group, %scale0, %scale2 : i32
  %minimum_low_source = scf.select %is_low_group, %scale1, %scale2 : i32
  %scale_high_shift = scf.select %is_low_group, %shift, %high_shift : i32
  %minimum_low_shift = scf.select %is_low_group, %shift, %minimum_shift : i32
  %scale_low_shifted = scalar.shrui %scale_low_source, %shift : i32
  %scale_low = scalar.andi %scale_low_shifted, %c15_i32 : i32
  %scale_high_shifted = scalar.shrui %scale0, %scale_high_shift : i32
  %scale_high = scalar.andi %scale_high_shifted, %c48_i32 : i32
  %scale = scalar.ori %scale_low, %scale_high : i32
  %minimum_low_shifted = scalar.shrui %minimum_low_source, %minimum_low_shift : i32
  %minimum_low = scalar.andi %minimum_low_shifted, %c15_i32 : i32
  %minimum_high_shifted = scalar.shrui %scale1, %scale_high_shift : i32
  %minimum_high = scalar.andi %minimum_high_shifted, %c48_i32 : i32
  %minimum = scalar.ori %minimum_low, %minimum_high : i32
  func.return %scale, %minimum : i32, i32
}

// (d * scale, dmin * minimum) of group `group` from a 16-byte K-quant header.
func.def inline @g_k_metadata(%header: vector<4xi32>, %group: index) -> (f32, f32) {
  %halves = vector.bitcast %header : vector<4xi32> to vector<8xf16>
  %d_half = vector.extract %halves[0] : vector<8xf16> -> f16
  %minimum_half = vector.extract %halves[1] : vector<8xf16> -> f16
  %d = scalar.extf %d_half : f16 to f32
  %dmin = scalar.extf %minimum_half : f16 to f32
  %first = vector.extract %header[1] : vector<4xi32> -> i32
  %second = vector.extract %header[2] : vector<4xi32> -> i32
  %third = vector.extract %header[3] : vector<4xi32> -> i32
  %packed = vector.from_elements %first, %second, %third : vector<3xi32>
  %scale, %minimum = func.call @g_k_scale_minimum(%packed, %group) : (vector<3xi32>, index) -> (i32, i32)
  %scale_float = scalar.uitofp %scale : i32 to f32
  %minimum_float = scalar.uitofp %minimum : i32 to f32
  %scaled = scalar.mulf %d, %scale_float : f32
  %minimum_scaled = scalar.mulf %dmin, %minimum_float : f32
  func.return %scaled, %minimum_scaled : f32, f32
}

// The 32 values of group `group` (0-7) of a Q4_K superblock at `origin`.
func.def inline @g_q4_k_values(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>) {
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %header_bytes = index.constant 16 : offset
  %page_bytes = index.constant 32 : offset
  %nibble_mask = vector.splati 252645135 : vector<8xi32>
  %header_view = buffer.view %w[%origin] : buffer -> view<4xi32>
  %header = vector.load %header_view[0] : view<4xi32> -> vector<4xi32>
  %scale, %minimum = func.call @g_k_metadata(%header, %group) : (vector<4xi32>, index) -> (f32, f32)
  %page = index.div %group, %c2 : index
  %nibble = index.rem %group, %c2 : index
  %page_add = index.scale %page, %page_bytes : index, offset -> offset
  %payload = index.add %origin, %header_bytes : offset
  %codes_origin = index.add %payload, %page_add : offset
  %code_view = buffer.view %w[%codes_origin] : buffer -> view<8xi32>
  %packed = vector.load %code_view[0] : view<8xi32> -> vector<8xi32>
  %shift_bits = index.mul %nibble, %c4 : index
  %shift_i32 = index.cast %shift_bits : index to i32
  %shift = vector.splat %shift_i32 : vector<8xi32>
  %shifted = vector.shrui %packed, %shift : vector<8xi32>
  %masked = vector.andi %shifted, %nibble_mask : vector<8xi32>
  %bytes = vector.bitcast %masked : vector<8xi32> to vector<32xi8>
  %codes = vector.uitofp %bytes : vector<32xi8> to vector<32xf32>
  %scales = vector.splat %scale : vector<32xf32>
  %minima = vector.splat %minimum : vector<32xf32>
  %scaled = vector.mulf %codes, %scales : vector<32xf32>
  %values = vector.subf %scaled, %minima : vector<32xf32>
  func.return %values : vector<32xf32>
}




// Q6_K (210-byte superblock): ql[128] low nibbles, qh[64] high 2 bits,
// 16 int8 scales, F16 d. Group g = 4*half + j covers values half*128 + j*32
// + l: q = ((ql[half*64 + (j%2)*32 + l] >> 4*(j/2)) & 15)
//        | (((qh[half*32 + l] >> 2*j) & 3) << 4), value = d * sc[half*8 + 2j
// + l/16] * (q - 32). Superblocks are only 2-byte aligned, so codes load as bytes.
// Group `group` of a Q6_K superblock as 32 F32 values.
func.def inline @g_q6_k_values(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>) {
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c32 = index.constant 32 : index
  %c64 = index.constant 64 : index
  %qh_base = index.constant 128 : index
  %sc_base = index.constant 192 : index
  %d_bytes = index.constant 208 : offset
  %thirty_two = vector.splatf 32.0 : vector<32xf32>
  %low_mask = vector.splati 15 : vector<32xi8>
  %two_bits = vector.splati 3 : vector<32xi8>
  %four8 = vector.splati 4 : vector<32xi8>
  %bounded = index.assume %group [range(%group, 0, 7)] : index
  %half = index.div %bounded, %c4 : index
  %j = index.rem %bounded, %c4 : index
  %j_low = index.rem %j, %c2 : index
  %j_high = index.div %j, %c2 : index
  %ql_half = index.mul %half, %c64 : index
  %ql_part = index.mul %j_low, %c32 : index
  %ql_index = index.add %ql_half, %ql_part : index
  %qh_half = index.mul %half, %c32 : index
  %qh_index = index.add %qh_base, %qh_half : index
  %sc_half = index.mul %half, %c8 : index
  %sc_j = index.mul %j, %c2 : index
  %sc_part = index.add %sc_half, %sc_j : index
  %sc_index = index.add %sc_base, %sc_part : index
  %ql_add = index.cast %ql_index : index to offset
  %qh_add = index.cast %qh_index : index to offset
  %sc_add = index.cast %sc_index : index to offset
  %ql_origin = index.add %origin, %ql_add : offset
  %qh_origin = index.add %origin, %qh_add : offset
  %sc_origin = index.add %origin, %sc_add : offset
  %d_origin = index.add %origin, %d_bytes : offset
  %ql_view = buffer.view %w[%ql_origin] : buffer -> view<32xi8>
  %qh_view = buffer.view %w[%qh_origin] : buffer -> view<32xi8>
  %sc_view = buffer.view %w[%sc_origin] : buffer -> view<2xi8>
  %d_view = buffer.view %w[%d_origin] : buffer -> view<1xf16>
  %ql = vector.load %ql_view[0] : view<32xi8> -> vector<32xi8>
  %qh = vector.load %qh_view[0] : view<32xi8> -> vector<32xi8>
  %sc = vector.load %sc_view[0] : view<2xi8> -> vector<2xi8>
  %d_half = view.load %d_view[0] : view<1xf16> -> f16
  %d = scalar.extf %d_half : f16 to f32
  %shift_low = index.mul %j_high, %c4 : index
  %shift_high = index.mul %j, %c2 : index
  %shift_low32 = index.cast %shift_low : index to i32
  %shift_high32 = index.cast %shift_high : index to i32
  %shift_low8 = scalar.trunci %shift_low32 : i32 to i8
  %shift_high8 = scalar.trunci %shift_high32 : i32 to i8
  %shift_low_v = vector.splat %shift_low8 : vector<32xi8>
  %shift_high_v = vector.splat %shift_high8 : vector<32xi8>
  %ql_shifted = vector.shrui %ql, %shift_low_v : vector<32xi8>
  %low = vector.andi %ql_shifted, %low_mask : vector<32xi8>
  %qh_shifted = vector.shrui %qh, %shift_high_v : vector<32xi8>
  %qh_bits = vector.andi %qh_shifted, %two_bits : vector<32xi8>
  %high = vector.shli %qh_bits, %four8 : vector<32xi8>
  %combined = vector.ori %low, %high : vector<32xi8>
  %codes = vector.uitofp %combined : vector<32xi8> to vector<32xf32>
  %centered = vector.subf %codes, %thirty_two : vector<32xf32>
  %s0_i8 = vector.extract %sc[0] : vector<2xi8> -> i8
  %s1_i8 = vector.extract %sc[1] : vector<2xi8> -> i8
  %s0f = scalar.sitofp %s0_i8 : i8 to f32
  %s1f = scalar.sitofp %s1_i8 : i8 to f32
  %s0 = scalar.mulf %s0f, %d : f32
  %s1 = scalar.mulf %s1f, %d : f32
  %s0_v = vector.splat %s0 : vector<16xf32>
  %s1_v = vector.splat %s1 : vector<16xf32>
  %scale_v = vector.concat<0> %s0_v, %s1_v : vector<16xf32>, vector<16xf32> -> vector<32xf32>
  %values = vector.mulf %centered, %scale_v : vector<32xf32>
  func.return %values : vector<32xf32>
}

// Q5_K: header (d, dmin, 12 scale bytes), 32 high-bit bytes, 128 nibble bytes.
// Value of group g: d*scale_g * (nibble | (qh_bit_g << 4)) - dmin*min_g.
// Group `group` of a Q5_K superblock as 32 F32 values.
func.def inline @g_q5_k_values(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>) {
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %high_bytes = index.constant 16 : offset
  %low_bytes = index.constant 48 : offset
  %page_bytes = index.constant 32 : offset
  %nibble_mask = vector.splati 252645135 : vector<8xi32>
  %bit_mask = vector.splati 16843009 : vector<8xi32>
  %four = vector.splati 4 : vector<8xi32>
  %header_view = buffer.view %w[%origin] : buffer -> view<4xi32>
  %header = vector.load %header_view[0] : view<4xi32> -> vector<4xi32>
  %scale, %minimum = func.call @g_k_metadata(%header, %group) : (vector<4xi32>, index) -> (f32, f32)
  %page = index.div %group, %c2 : index
  %nibble = index.rem %group, %c2 : index
  %page_add = index.scale %page, %page_bytes : index, offset -> offset
  %payload = index.add %origin, %low_bytes : offset
  %codes_origin = index.add %payload, %page_add : offset
  %code_view = buffer.view %w[%codes_origin] : buffer -> view<8xi32>
  %packed = vector.load %code_view[0] : view<8xi32> -> vector<8xi32>
  %high_origin = index.add %origin, %high_bytes : offset
  %high_view = buffer.view %w[%high_origin] : buffer -> view<8xi32>
  %high_packed = vector.load %high_view[0] : view<8xi32> -> vector<8xi32>
  %shift_bits = index.mul %nibble, %c4 : index
  %shift_i32 = index.cast %shift_bits : index to i32
  %shift = vector.splat %shift_i32 : vector<8xi32>
  %shifted = vector.shrui %packed, %shift : vector<8xi32>
  %low = vector.andi %shifted, %nibble_mask : vector<8xi32>
  %group_i32 = index.cast %group : index to i32
  %group_shift = vector.splat %group_i32 : vector<8xi32>
  %high_shifted = vector.shrui %high_packed, %group_shift : vector<8xi32>
  %high_bit = vector.andi %high_shifted, %bit_mask : vector<8xi32>
  %high = vector.shli %high_bit, %four : vector<8xi32>
  %combined = vector.ori %low, %high : vector<8xi32>
  %bytes = vector.bitcast %combined : vector<8xi32> to vector<32xi8>
  %codes = vector.uitofp %bytes : vector<32xi8> to vector<32xf32>
  %scales = vector.splat %scale : vector<32xf32>
  %minima = vector.splat %minimum : vector<32xf32>
  %scaled = vector.mulf %codes, %scales : vector<32xf32>
  %values = vector.subf %scaled, %minima : vector<32xf32>
  func.return %values : vector<32xf32>
}

// Group `group` of a Q4_K superblock as raw codes plus (d*scale, dmin*min):
// value = codes * scale - minimum.
func.def inline @g_q4_k_codes(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>, f32, f32) {
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %header_bytes = index.constant 16 : offset
  %page_bytes = index.constant 32 : offset
  %nibble_mask = vector.splati 252645135 : vector<8xi32>
  %header_view = buffer.view %w[%origin] : buffer -> view<4xi32>
  %header = vector.load %header_view[0] : view<4xi32> -> vector<4xi32>
  %scale, %minimum = func.call @g_k_metadata(%header, %group) : (vector<4xi32>, index) -> (f32, f32)
  %page = index.div %group, %c2 : index
  %nibble = index.rem %group, %c2 : index
  %page_add = index.scale %page, %page_bytes : index, offset -> offset
  %payload = index.add %origin, %header_bytes : offset
  %codes_origin = index.add %payload, %page_add : offset
  %code_view = buffer.view %w[%codes_origin] : buffer -> view<8xi32>
  %packed = vector.load %code_view[0] : view<8xi32> -> vector<8xi32>
  %shift_bits = index.mul %nibble, %c4 : index
  %shift_i32 = index.cast %shift_bits : index to i32
  %shift = vector.splat %shift_i32 : vector<8xi32>
  %shifted = vector.shrui %packed, %shift : vector<8xi32>
  %masked = vector.andi %shifted, %nibble_mask : vector<8xi32>
  %bytes = vector.bitcast %masked : vector<8xi32> to vector<32xi8>
  %codes = vector.uitofp %bytes : vector<32xi8> to vector<32xf32>
  func.return %codes, %scale, %minimum : vector<32xf32>, f32, f32
}

func.def inline @g_store_row(%y: buffer, %tokens: index, %n: index, %token: index, %row: index, %value: f32, %accumulate: i32) {
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %bounded_token = index.assume %token [lt(%token, %tokens)] : index
  %bounded_row = index.assume %row [lt(%row, %n)] : index
  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x[%n]xf32>
  %add = scalar.cmpi ne, %accumulate, %c0_i32 : i32
  %result = scf.if %add -> (f32) {
    %old = view.load %y_view[%bounded_token, %bounded_row] : view<[%tokens]x[%n]xf32> -> f32
    %sum = scalar.addf %old, %value : f32
    scf.yield %sum : f32
  } else {
    scf.yield %value : f32
  }
  view.store %result, %y_view[%bounded_token, %bounded_row] : f32, view<[%tokens]x[%n]xf32>
  func.return
}
"""


COMMON = (COMMON.replace("%position_bytes = index.constant 512 : offset", f"%position_bytes = index.constant {POS_BYTES} : offset")
          .replace("// Paged KV: 104 planes (layer-major, K then V); one position holds 2 KV heads\n// x 128 F16 values (512 bytes)",
                   f"// Paged KV: {2 * L} planes (layer-major, K then V); one position holds {KVH} KV heads\n// x 128 F16 values ({POS_BYTES} bytes)"))

COMMON += r"""
// Q8_0 block (34 bytes): F16 scale d, 32 int8 codes; value = d * q.
func.def inline @g_q8_0_values(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>) {
  %two = index.constant 2 : offset
  %scale_view = buffer.view %w[%origin] : buffer -> view<1xf16>
  %code_origin = index.add %origin, %two : offset
  %code_view = buffer.view %w[%code_origin] : buffer -> view<32xi8>
  %scale_half = view.load %scale_view[0] : view<1xf16> -> f16
  %scale = scalar.extf %scale_half : f16 to f32
  %codes = vector.load %code_view[0] : view<32xi8> -> vector<32xi8>
  %values = vector.sitofp %codes : vector<32xi8> to vector<32xf32>
  %scales = vector.splat %scale : vector<32xf32>
  %scaled = vector.mulf %values, %scales : vector<32xf32>
  func.return %scaled : vector<32xf32>
}

// Q5_K group as values (for heads/embeddings) is g_q5_k_values; Q4_K is g_q4_k_values.
"""

# ACT_Q8=1 (default): decode-shaped projections (t < 64) and the head read int8 activations (g_quant_q8, once per
# activation: llama.cpp's Q8_1 rule, d = amax/127 rounded to F16, q = round(x/d)) and contract the weight codes with
# integer dot4 products, as llama.cpp's mul_mat_vec_q does. The 1/4/8/16-token variants share the per-token
# arithmetic and the wave-sum tree (bfly_store), so decode and verify round identically. ACT_Q8=0: f32 activations.
ACT_Q8 = os.environ.get("ACT_Q8", "1") == "1"
# IQ_FMTS (formats.ICODES): the formats with an @g_<fmt>_icodes helper (Q5_0: Q5_0 below, emitted when used)
ICODES = r"""
// Integer weight codes of one 32-value group for the Q8 activation matvec (ACT_Q8).
func.def inline @g_q8_0_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32) {
  %two = index.constant 2 : offset
  %scale_view = buffer.view %w[%origin] : buffer -> view<1xf16>
  %code_origin = index.add %origin, %two : offset
  %code_view = buffer.view %w[%code_origin] : buffer -> view<32xi8>
  %scale_half = view.load %scale_view[0] : view<1xf16> -> f16
  %scale = scalar.extf %scale_half : f16 to f32
  %codes = vector.load %code_view[0] : view<32xi8> -> vector<32xi8>
  func.return %codes, %scale : vector<32xi8>, f32
}

// Q4_0 (the load-time proposal head copy, draft/prep_weights.py): codes 0..15 with minimum 8 d, so the int8 dot
// subtracts 8 x (activation code sum) like a K-quant minimum.
func.def inline @g_q4_0_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32, f32) {
  %two = index.constant 2 : offset
  %scale_view = buffer.view %w[%origin] : buffer -> view<1xf16>
  %code_origin = index.add %origin, %two : offset
  %code_view = buffer.view %w[%code_origin] : buffer -> view<16xi8>
  %scale_half = view.load %scale_view[0] : view<1xf16> -> f16
  %scale = scalar.extf %scale_half : f16 to f32
  %packed = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
  %nibble_mask = vector.splati 15 : vector<16xi8>
  %four = vector.splati 4 : vector<16xi8>
  %low = vector.andi %packed, %nibble_mask : vector<16xi8>
  %high = vector.shrui %packed, %four : vector<16xi8>
  %codes = vector.concat<0> %low, %high : vector<16xi8>, vector<16xi8> -> vector<32xi8>
  %eight = scalar.constant 8.0 : f32
  %minimum = scalar.mulf %scale, %eight : f32
  func.return %codes, %scale, %minimum : vector<32xi8>, f32, f32
}

func.def inline @g_q4_k_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32, f32) {
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %header_bytes = index.constant 16 : offset
  %page_bytes = index.constant 32 : offset
  %nibble_mask = vector.splati 252645135 : vector<8xi32>
  %header_view = buffer.view %w[%origin] : buffer -> view<4xi32>
  %header = vector.load %header_view[0] : view<4xi32> -> vector<4xi32>
  %scale, %minimum = func.call @g_k_metadata(%header, %group) : (vector<4xi32>, index) -> (f32, f32)
  %page = index.div %group, %c2 : index
  %nibble = index.rem %group, %c2 : index
  %page_add = index.scale %page, %page_bytes : index, offset -> offset
  %payload = index.add %origin, %header_bytes : offset
  %codes_origin = index.add %payload, %page_add : offset
  %code_view = buffer.view %w[%codes_origin] : buffer -> view<8xi32>
  %packed = vector.load %code_view[0] : view<8xi32> -> vector<8xi32>
  %shift_bits = index.mul %nibble, %c4 : index
  %shift_i32 = index.cast %shift_bits : index to i32
  %shift = vector.splat %shift_i32 : vector<8xi32>
  %shifted = vector.shrui %packed, %shift : vector<8xi32>
  %masked = vector.andi %shifted, %nibble_mask : vector<8xi32>
  %bytes = vector.bitcast %masked : vector<8xi32> to vector<32xi8>
  func.return %bytes, %scale, %minimum : vector<32xi8>, f32, f32
}

func.def inline @g_q5_k_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32, f32) {
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %high_bytes = index.constant 16 : offset
  %low_bytes = index.constant 48 : offset
  %page_bytes = index.constant 32 : offset
  %nibble_mask = vector.splati 252645135 : vector<8xi32>
  %bit_mask = vector.splati 16843009 : vector<8xi32>
  %four = vector.splati 4 : vector<8xi32>
  %header_view = buffer.view %w[%origin] : buffer -> view<4xi32>
  %header = vector.load %header_view[0] : view<4xi32> -> vector<4xi32>
  %scale, %minimum = func.call @g_k_metadata(%header, %group) : (vector<4xi32>, index) -> (f32, f32)
  %page = index.div %group, %c2 : index
  %nibble = index.rem %group, %c2 : index
  %page_add = index.scale %page, %page_bytes : index, offset -> offset
  %payload = index.add %origin, %low_bytes : offset
  %codes_origin = index.add %payload, %page_add : offset
  %code_view = buffer.view %w[%codes_origin] : buffer -> view<8xi32>
  %packed = vector.load %code_view[0] : view<8xi32> -> vector<8xi32>
  %high_origin = index.add %origin, %high_bytes : offset
  %high_view = buffer.view %w[%high_origin] : buffer -> view<8xi32>
  %high_packed = vector.load %high_view[0] : view<8xi32> -> vector<8xi32>
  %shift_bits = index.mul %nibble, %c4 : index
  %shift_i32 = index.cast %shift_bits : index to i32
  %shift = vector.splat %shift_i32 : vector<8xi32>
  %shifted = vector.shrui %packed, %shift : vector<8xi32>
  %low = vector.andi %shifted, %nibble_mask : vector<8xi32>
  %group_i32 = index.cast %group : index to i32
  %group_shift = vector.splat %group_i32 : vector<8xi32>
  %high_shifted = vector.shrui %high_packed, %group_shift : vector<8xi32>
  %high_bit = vector.andi %high_shifted, %bit_mask : vector<8xi32>
  %high = vector.shli %high_bit, %four : vector<8xi32>
  %combined = vector.ori %low, %high : vector<8xi32>
  %bytes = vector.bitcast %combined : vector<8xi32> to vector<32xi8>
  func.return %bytes, %scale, %minimum : vector<32xi8>, f32, f32
}

// Q6_K: signed codes (q - 32) and d * scale of the two 16-value halves.
func.def inline @g_q6_k_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32, f32) {
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c32 = index.constant 32 : index
  %c64 = index.constant 64 : index
  %qh_base = index.constant 128 : index
  %sc_base = index.constant 192 : index
  %d_bytes = index.constant 208 : offset
  %thirty_two = vector.splati 32 : vector<32xi8>
  %low_mask = vector.splati 15 : vector<32xi8>
  %two_bits = vector.splati 3 : vector<32xi8>
  %four8 = vector.splati 4 : vector<32xi8>
  %bounded = index.assume %group [range(%group, 0, 7)] : index
  %half = index.div %bounded, %c4 : index
  %j = index.rem %bounded, %c4 : index
  %j_low = index.rem %j, %c2 : index
  %j_high = index.div %j, %c2 : index
  %ql_half = index.mul %half, %c64 : index
  %ql_part = index.mul %j_low, %c32 : index
  %ql_index = index.add %ql_half, %ql_part : index
  %qh_half = index.mul %half, %c32 : index
  %qh_index = index.add %qh_base, %qh_half : index
  %sc_half = index.mul %half, %c8 : index
  %sc_j = index.mul %j, %c2 : index
  %sc_part = index.add %sc_half, %sc_j : index
  %sc_index = index.add %sc_base, %sc_part : index
  %ql_add = index.cast %ql_index : index to offset
  %qh_add = index.cast %qh_index : index to offset
  %sc_add = index.cast %sc_index : index to offset
  %ql_origin = index.add %origin, %ql_add : offset
  %qh_origin = index.add %origin, %qh_add : offset
  %sc_origin = index.add %origin, %sc_add : offset
  %d_origin = index.add %origin, %d_bytes : offset
  %ql_view = buffer.view %w[%ql_origin] : buffer -> view<32xi8>
  %qh_view = buffer.view %w[%qh_origin] : buffer -> view<32xi8>
  %sc_view = buffer.view %w[%sc_origin] : buffer -> view<2xi8>
  %d_view = buffer.view %w[%d_origin] : buffer -> view<1xf16>
  %ql = vector.load %ql_view[0] : view<32xi8> -> vector<32xi8>
  %qh = vector.load %qh_view[0] : view<32xi8> -> vector<32xi8>
  %sc = vector.load %sc_view[0] : view<2xi8> -> vector<2xi8>
  %d_half = view.load %d_view[0] : view<1xf16> -> f16
  %d = scalar.extf %d_half : f16 to f32
  %shift_low = index.mul %j_high, %c4 : index
  %shift_high = index.mul %j, %c2 : index
  %shift_low32 = index.cast %shift_low : index to i32
  %shift_high32 = index.cast %shift_high : index to i32
  %shift_low8 = scalar.trunci %shift_low32 : i32 to i8
  %shift_high8 = scalar.trunci %shift_high32 : i32 to i8
  %shift_low_v = vector.splat %shift_low8 : vector<32xi8>
  %shift_high_v = vector.splat %shift_high8 : vector<32xi8>
  %ql_shifted = vector.shrui %ql, %shift_low_v : vector<32xi8>
  %low = vector.andi %ql_shifted, %low_mask : vector<32xi8>
  %qh_shifted = vector.shrui %qh, %shift_high_v : vector<32xi8>
  %qh_bits = vector.andi %qh_shifted, %two_bits : vector<32xi8>
  %high = vector.shli %qh_bits, %four8 : vector<32xi8>
  %combined = vector.ori %low, %high : vector<32xi8>
  %signed = vector.subi %combined, %thirty_two : vector<32xi8>
  %s0_i8 = vector.extract %sc[0] : vector<2xi8> -> i8
  %s1_i8 = vector.extract %sc[1] : vector<2xi8> -> i8
  %s0f = scalar.sitofp %s0_i8 : i8 to f32
  %s1f = scalar.sitofp %s1_i8 : i8 to f32
  %s0 = scalar.mulf %s0f, %d : f32
  %s1 = scalar.mulf %s1f, %d : f32
  func.return %signed, %s0, %s1 : vector<32xi8>, f32, f32
}

// [rows, width] F32 -> int8 activations for the _q8 matvecs (llama.cpp quantize_q8_1): per 32-value group
// d = amax / 127 (stored F16-rounded), q = round(x / d). Layout: rows x groups x 32 int8 codes, then at byte
// rows * width: rows x groups x (d, sum of q) F32. One lane per group, launched beside g_row_scale_f16.
kernel.def export("g_quant_q8") @g_quant_q8(%rows: index, %width: index) {
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %groups = index.div %width, %c32 : index
  %gp = index.add %groups, %c63 : index
  %wgs = index.div %gp, %c64 : index
  kernel.launch.config workgroups(%wgs, %rows, %c1) workgroup_size(%c64, %c1, %c1) : index
} launch(%rows_arg: index, %width_arg: index, %x: buffer, %xq: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 32, 262144), multiple_of(%width_arg, 32)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c32 = index.constant 32 : index
  %c64 = index.constant 64 : index
  %zero_f = scalar.constant 0.0 : f32
  %c127 = scalar.constant 127.0 : f32
  %zero_i = scalar.constant 0 : i32
  %zero8i = vector.splati 0 : vector<8xi32>
  %ones8 = vector.splati 1 : vector<32xi8>
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %groups = index.div %width, %c32 : index
  %wg = kernel.workgroup.id<x> : index
  %row_id = kernel.workgroup.id<y> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 63)] : index
  %gbase = index.mul %wg, %c64 : index
  %gi = index.add %gbase, %lane : index
  %ok = index.cmp ult, %gi, %groups : index
  scf.if %ok {
    %g = index.assume %gi [lt(%gi, %groups)] : index
    %x_view = buffer.view %x[%zero] : buffer -> view<[%rows]x[%groups]x32xf32>
    %q_view = buffer.view %xq[%zero] : buffer -> view<[%rows]x[%groups]x8xi32>
    %m_bytes = index.cast %width : index to offset
    %m_off = index.scale %rows, %m_bytes : index, offset -> offset
    %m_view = buffer.view %xq[%m_off] : buffer -> view<[%rows]x[%groups]x2xf32>
    %v = vector.load %x_view[%row, %g, %c0] : view<[%rows]x[%groups]x32xf32> -> vector<32xf32>
    %a = vector.absf %v : vector<32xf32>
    %amax = vector.reduce<maxnumf> %a, %zero_f : vector<32xf32>, f32
    %d = scalar.divf %amax, %c127 : f32
    %nz = scalar.cmpf one, %amax, %zero_f : f32
    %dv = vector.splat %d : vector<32xf32>
    %sc = vector.divf %v, %dv : vector<32xf32>
    %rd = vector.roundf %sc : vector<32xf32>
    %nzv = vector.splat %nz : vector<32xi1>
    %rs = vector.select %nzv, %rd, %zero32 : vector<32xf32>
    %q = vector.fptosi %rs : vector<32xf32> to vector<32xi8>
    %qw = vector.bitcast %q : vector<32xi8> to vector<8xi32>
    vector.store %qw, %q_view[%row, %g, %c0] : vector<8xi32>, view<[%rows]x[%groups]x8xi32>
    %qs = vector.dot4i<s8s8> %q, %ones8, %zero8i : vector<32xi8>, vector<32xi8>, vector<8xi32>
    %qsi = vector.reduce<addi> %qs, %zero_i : vector<8xi32>, i32
    %qsf = scalar.sitofp %qsi : i32 to f32
    %dh = scalar.fptrunc %d : f32 to f16
    %da = scalar.extf %dh : f16 to f32
    %meta = vector.from_elements %da, %qsf : vector<2xf32>
    vector.store %meta, %m_view[%row, %g, %c0] : vector<2xf32>, view<[%rows]x[%groups]x2xf32>
  }
  kernel.return
}
"""


# choice decode.q6k.swar (env Q6K_SWAR=1): @g_q6_k_icodes assembles the signed codes on 32-bit words (four codes per
# operation) instead of vector<32xi8> shifts / masks / subtracts, which lower to one VALU operation per byte or byte pair
# (v_bfe / v_perm / v_pk_lshrrev_b16: about 3x the VALU work of Q4_K, the bound of the Q6_K expert down matvec on gfx1151
# and gfx1201). Same codes bit for bit: x = low | high << 4 in 0..63 per byte, and x - 32 (mod 256) per byte without a
# borrow across bytes = (x ^ 0x20) | ((~x & 0x20) * 6) (x < 32: x | 0xE0; x >= 32: x & ~0x20).
Q6K_SWAR = os.environ.get("Q6K_SWAR", "0") not in ("", "0")
_Q6K_BYTES = """  %shift_low8 = scalar.trunci %shift_low32 : i32 to i8
  %shift_high8 = scalar.trunci %shift_high32 : i32 to i8
  %shift_low_v = vector.splat %shift_low8 : vector<32xi8>
  %shift_high_v = vector.splat %shift_high8 : vector<32xi8>
  %ql_shifted = vector.shrui %ql, %shift_low_v : vector<32xi8>
  %low = vector.andi %ql_shifted, %low_mask : vector<32xi8>
  %qh_shifted = vector.shrui %qh, %shift_high_v : vector<32xi8>
  %qh_bits = vector.andi %qh_shifted, %two_bits : vector<32xi8>
  %high = vector.shli %qh_bits, %four8 : vector<32xi8>
  %combined = vector.ori %low, %high : vector<32xi8>
  %signed = vector.subi %combined, %thirty_two : vector<32xi8>
"""
_Q6K_WORDS = """  %ql_w = vector.bitcast %ql : vector<32xi8> to vector<8xi32>
  %qh_w = vector.bitcast %qh : vector<32xi8> to vector<8xi32>
  %shift_low_w = vector.splat %shift_low32 : vector<8xi32>
  %shift_high_w = vector.splat %shift_high32 : vector<8xi32>
  %nibble_w = vector.splati 252645135 : vector<8xi32>
  %two_bits_w = vector.splati 50529027 : vector<8xi32>
  %bit5_w = vector.splati 538976288 : vector<8xi32>
  %one_w = vector.splati 1 : vector<8xi32>
  %two_w = vector.splati 2 : vector<8xi32>
  %four_w = vector.splati 4 : vector<8xi32>
  %ql_sw = vector.shrui %ql_w, %shift_low_w : vector<8xi32>
  %low_w = vector.andi %ql_sw, %nibble_w : vector<8xi32>
  %qh_sw = vector.shrui %qh_w, %shift_high_w : vector<8xi32>
  %qh_bw = vector.andi %qh_sw, %two_bits_w : vector<8xi32>
  %high_w = vector.shli %qh_bw, %four_w : vector<8xi32>
  %comb_w = vector.ori %low_w, %high_w : vector<8xi32>
  %flip_w = vector.xori %comb_w, %bit5_w : vector<8xi32>
  %neg_w = vector.andi %flip_w, %bit5_w : vector<8xi32>
  %neg1_w = vector.shli %neg_w, %one_w : vector<8xi32>
  %neg2_w = vector.shli %neg_w, %two_w : vector<8xi32>
  %neg12_w = vector.ori %neg1_w, %neg2_w : vector<8xi32>
  %signed_w = vector.ori %flip_w, %neg12_w : vector<8xi32>
  %signed = vector.bitcast %signed_w : vector<8xi32> to vector<32xi8>
"""
assert ICODES.count(_Q6K_BYTES) == 1
if Q6K_SWAR:
    ICODES = ICODES.replace(_Q6K_BYTES, _Q6K_WORDS)

# emitted only when an F16 matrix is used (see main)
F16_VALUES = r"""
// F16: 32 values (64 bytes) of a row.
func.def inline @g_f16_values(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>) {
  %view = buffer.view %w[%origin] : buffer -> view<32xf16>
  %raw = vector.load %view[0] : view<32xf16> -> vector<32xf16>
  %values = vector.extf %raw : vector<32xf16> to vector<32xf32>
  func.return %values : vector<32xf32>
}
"""

# emitted only when a BF16 matrix is used (see main): the f32-activation matvec and (through gen_gemm.py) the GEMM
BF16_VALUES = r"""
// BF16: 32 values (64 bytes) of a row.
func.def inline @g_bf16_values(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>) {
  %view = buffer.view %w[%origin] : buffer -> view<32xbf16>
  %raw = vector.load %view[0] : view<32xbf16> -> vector<32xbf16>
  %values = vector.extf %raw : vector<32xbf16> to vector<32xf32>
  func.return %values : vector<32xf32>
}
"""

# emitted only when an F32 matrix is used (see main)
F32_VALUES = r"""
// F32: 32 values (128 bytes) of a row (small projections some GGUFs keep unquantized).
func.def inline @g_f32_values(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>) {
  %view = buffer.view %w[%origin] : buffer -> view<32xf32>
  %values = vector.load %view[0] : view<32xf32> -> vector<32xf32>
  func.return %values : vector<32xf32>
}
"""


# emitted only when an MXFP4 tensor is used (see main; gpt-oss keeps its experts in MXFP4 inside its "Q4_K_M" files).
# Values for the MoE expert matvecs (f32 activations) and the grouped GEMMs' dequant16 (gen_gemm.HELPER).
MXFP4 = r"""
// MXFP4 block (17 bytes, ggml block_mxfp4): E8M0 exponent e, 16 bytes of E2M1 nibbles (value j < 16: qs[j] & 15,
// j >= 16: qs[j - 16] >> 4); value j = kvalues_mxfp4[nibble] * 2^(e - 128) (ggml GGML_E8M0_TO_FP32_HALF; the
// table holds twice the E2M1 values: 0 1 2 3 4 6 8 12, then the same negated).
func.def inline @g_mxfp4_values(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>) {
  %one = index.constant 1 : offset
  %e_view = buffer.view %w[%origin] : buffer -> view<1xi8>
  %code_origin = index.add %origin, %one : offset
  %code_view = buffer.view %w[%code_origin] : buffer -> view<16xi8>
  %e8 = view.load %e_view[0] : view<1xi8> -> i8
  %e = scalar.extui %e8 : i8 to i32
  %c1_i = scalar.constant 1 : i32
  %c2_i = scalar.constant 2 : i32
  %c23_i = scalar.constant 23 : i32
  %tiny_base = scalar.constant 2097152 : i32
  %e_low = scalar.cmpi ult, %e, %c2_i : i32
  %tiny = scalar.shli %tiny_base, %e : i32
  %em1 = scalar.subi %e, %c1_i : i32
  %normal = scalar.shli %em1, %c23_i : i32
  %bits = scf.select %e_low, %tiny, %normal : i32
  %d = scalar.bitcast %bits : i32 to f32
  %payload = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
  %mask = vector.splati 15 : vector<16xi8>
  %four = vector.splati 4 : vector<16xi8>
  %lower = vector.andi %payload, %mask : vector<16xi8>
  %shifted = vector.shrui %payload, %four : vector<16xi8>
  %upper = vector.andi %shifted, %mask : vector<16xi8>
  %k0 = scalar.constant 0 : i8
  %k1 = scalar.constant 1 : i8
  %k2 = scalar.constant 2 : i8
  %k3 = scalar.constant 3 : i8
  %k4 = scalar.constant 4 : i8
  %k5 = scalar.constant 6 : i8
  %k6 = scalar.constant 8 : i8
  %k7 = scalar.constant 12 : i8
  %k9 = scalar.constant -1 : i8
  %k10 = scalar.constant -2 : i8
  %k11 = scalar.constant -3 : i8
  %k12 = scalar.constant -4 : i8
  %k13 = scalar.constant -6 : i8
  %k14 = scalar.constant -8 : i8
  %k15 = scalar.constant -12 : i8
  %codebook = vector.from_elements %k0, %k1, %k2, %k3, %k4, %k5, %k6, %k7, %k0, %k9, %k10, %k11, %k12, %k13, %k14, %k15 : vector<16xi8>
  %lo_codes = vector.table.lookup %codebook[%lower] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %hi_codes = vector.table.lookup %codebook[%upper] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %lo = vector.sitofp %lo_codes : vector<16xi8> to vector<16xf32>
  %hi = vector.sitofp %hi_codes : vector<16xi8> to vector<16xf32>
  %codes = vector.concat<0> %lo, %hi : vector<16xf32>, vector<16xf32> -> vector<32xf32>
  %ds = vector.splat %d : vector<32xf32>
  %values = vector.mulf %codes, %ds : vector<32xf32>
  func.return %values : vector<32xf32>
}
"""


# emitted only when a split-plane MXFP4 tensor (safetensors, Quark; format mxfp4s) is used. The nibble plane holds 16 bytes per
# 32 values (byte j: value 2j in the low nibble, 2j+1 in the high one: vLLM's mxfp4_w4a8_gemv_rdna3 and Quark's dq_mxfp4 read
# the checkpoint the same way), the scale plane one E8M0 byte per 32 values: value = E2M1 * 2^(e - 127).
MXFP4S = r"""
// MXFP4, split planes: 32 values at nibble-plane offset `origin`, whose E8M0 scale byte is at scale-plane offset `scale_origin`.
func.def inline @g_mxfp4s_values(%w: buffer, %ws: buffer, %origin: offset, %scale_origin: offset, %group: index) -> (vector<32xf32>) {
  %e_view = buffer.view %ws[%scale_origin] : buffer -> view<1xi8>
  %code_view = buffer.view %w[%origin] : buffer -> view<16xi8>
  %e8 = view.load %e_view[0] : view<1xi8> -> i8
  %e = scalar.extui %e8 : i8 to i32
  %c1_i = scalar.constant 1 : i32
  %c2_i = scalar.constant 2 : i32
  %c23_i = scalar.constant 23 : i32
  %tiny_base = scalar.constant 2097152 : i32
  %e_low = scalar.cmpi ult, %e, %c2_i : i32
  %tiny = scalar.shli %tiny_base, %e : i32
  %em1 = scalar.subi %e, %c1_i : i32
  %normal = scalar.shli %em1, %c23_i : i32
  %bits = scf.select %e_low, %tiny, %normal : i32
  %d = scalar.bitcast %bits : i32 to f32
  %payload = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
  %mask = vector.splati 15 : vector<16xi8>
  %four = vector.splati 4 : vector<16xi8>
  %lower = vector.andi %payload, %mask : vector<16xi8>
  %shifted = vector.shrui %payload, %four : vector<16xi8>
  %upper = vector.andi %shifted, %mask : vector<16xi8>
  %k0 = scalar.constant 0 : i8
  %k1 = scalar.constant 1 : i8
  %k2 = scalar.constant 2 : i8
  %k3 = scalar.constant 3 : i8
  %k4 = scalar.constant 4 : i8
  %k5 = scalar.constant 6 : i8
  %k6 = scalar.constant 8 : i8
  %k7 = scalar.constant 12 : i8
  %k9 = scalar.constant -1 : i8
  %k10 = scalar.constant -2 : i8
  %k11 = scalar.constant -3 : i8
  %k12 = scalar.constant -4 : i8
  %k13 = scalar.constant -6 : i8
  %k14 = scalar.constant -8 : i8
  %k15 = scalar.constant -12 : i8
  %codebook = vector.from_elements %k0, %k1, %k2, %k3, %k4, %k5, %k6, %k7, %k0, %k9, %k10, %k11, %k12, %k13, %k14, %k15 : vector<16xi8>
  %lo_codes = vector.table.lookup %codebook[%lower] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %hi_codes = vector.table.lookup %codebook[%upper] : vector<16xi8>, vector<16xi8> -> vector<16xi8>
  %lo = vector.sitofp %lo_codes : vector<16xi8> to vector<16xf32>
  %hi = vector.sitofp %hi_codes : vector<16xi8> to vector<16xf32>
  %codes = vector.interleave<0> %lo, %hi : vector<16xf32>, vector<16xf32> -> vector<32xf32>
  %ds = vector.splat %d : vector<32xf32>
  %values = vector.mulf %codes, %ds : vector<32xf32>
  func.return %values : vector<32xf32>
}
"""


# choice decode.iq4.act_q8 (IQ4_Q8): integer codes of IQ4_XS / IQ4_NL groups for the int8 matvecs, as llama.cpp's
# vec_dot_iq4_xs_q8_1: the kvalues codes (int8, -127..113) and the group's scale (IQ4_NL: d; IQ4_XS: d (ls - 32)).
# Uses quant_values.loom's @g_iq4_codes16 / @g_iq4_xs_scale (appended for every low-bit file); emitted only when used.
IQ4_ICODES = r"""
func.def inline @g_iq4_icodes32(%payload: vector<16xi8>) -> (vector<32xi8>) {
  %mask = vector.splati 15 : vector<16xi8>
  %four = vector.splati 4 : vector<16xi8>
  %lower = vector.andi %payload, %mask : vector<16xi8>
  %shifted = vector.shrui %payload, %four : vector<16xi8>
  %upper = vector.andi %shifted, %mask : vector<16xi8>
  %lo = func.call @g_iq4_codes16(%lower) : (vector<16xi8>) -> (vector<16xi8>)
  %hi = func.call @g_iq4_codes16(%upper) : (vector<16xi8>) -> (vector<16xi8>)
  %codes = vector.concat<0> %lo, %hi : vector<16xi8>, vector<16xi8> -> vector<32xi8>
  func.return %codes : vector<32xi8>
}

func.def inline @g_iq4_nl_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32) {
  %two = index.constant 2 : offset
  %scale_view = buffer.view %w[%origin] : buffer -> view<1xf16>
  %code_origin = index.add %origin, %two : offset
  %code_view = buffer.view %w[%code_origin] : buffer -> view<16xi8>
  %d_half = view.load %scale_view[0] : view<1xf16> -> f16
  %d = scalar.extf %d_half : f16 to f32
  %payload = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
  %codes = func.call @g_iq4_icodes32(%payload) : (vector<16xi8>) -> (vector<32xi8>)
  func.return %codes, %d : vector<32xi8>, f32
}

func.def inline @g_iq4_xs_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32) {
  %g = index.assume %group [range(%group, 0, 7)] : index
  %dl = func.call @g_iq4_xs_scale(%w, %origin, %g) : (buffer, offset, index) -> (f32)
  %qs_base = index.constant 8 : offset
  %sixteen = index.constant 16 : offset
  %qs_add = index.scale %g, %sixteen : index, offset -> offset
  %qs0 = index.add %origin, %qs_base : offset
  %qs_origin = index.add %qs0, %qs_add : offset
  %code_view = buffer.view %w[%qs_origin] : buffer -> view<16xi8>
  %payload = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
  %codes = func.call @g_iq4_icodes32(%payload) : (vector<16xi8>) -> (vector<32xi8>)
  func.return %codes, %dl : vector<32xi8>, f32
}
"""


# emitted only when a Q5_0 tensor is used (see main): llama.cpp's Q4_K_M keeps projections whose rows are not a multiple
# of 256 in Q5_0 (Qwen2.5-0.5B: hidden 896). Integer codes for the int8 matvecs and head (ACT_Q8), values for the rest
# (embedding, f32 matvecs, the GEMM's dequant16 through gen_gemm.HELPER).
Q5_0 = r"""
// Q5_0 block (22 bytes): F16 d, 32 high bits qh (bit j: value j), 16 bytes of nibbles (value j < 16: qs[j] & 15,
// j >= 16: qs[j - 16] >> 4); value j = d * (code_j - 16), code_j = nibble | bit_j << 4. Codes 0..31 with minimum
// 16 d, so the int8 dot subtracts 16 x (activation code sum) like a K-quant minimum.
func.def inline @g_q5_0_icodes(%w: buffer, %origin: offset, %group: index) -> (vector<32xi8>, f32, f32) {
  %two = index.constant 2 : offset
  %six = index.constant 6 : offset
  %scale_view = buffer.view %w[%origin] : buffer -> view<1xf16>
  %high_origin = index.add %origin, %two : offset
  %high_view = buffer.view %w[%high_origin] : buffer -> view<4xi8>
  %code_origin = index.add %origin, %six : offset
  %code_view = buffer.view %w[%code_origin] : buffer -> view<16xi8>
  %scale_half = view.load %scale_view[0] : view<1xf16> -> f16
  %scale = scalar.extf %scale_half : f16 to f32
  %packed = vector.load %code_view[0] : view<16xi8> -> vector<16xi8>
  %nibble_mask = vector.splati 15 : vector<16xi8>
  %four = vector.splati 4 : vector<16xi8>
  %low = vector.andi %packed, %nibble_mask : vector<16xi8>
  %high = vector.shrui %packed, %four : vector<16xi8>
  %nibbles = vector.concat<0> %low, %high : vector<16xi8>, vector<16xi8> -> vector<32xi8>
  %nibble_words = vector.bitcast %nibbles : vector<32xi8> to vector<8xi32>
  %high_bytes = vector.load %high_view[0] : view<4xi8> -> vector<4xi8>
  %high_word_v = vector.bitcast %high_bytes : vector<4xi8> to vector<1xi32>
  %high_word = vector.extract %high_word_v[0] : vector<1xi32> -> i32
  %high_splat = vector.splat %high_word : vector<8xi32>
  // word k holds values 4k..4k+3 (one per byte): bits 4k..4k+3 of qh, one into bit 4 of each byte
  %zero_i = scalar.constant 0 : i32
  %step_i = scalar.constant 4 : i32
  %word_shift = vector.iota %zero_i step %step_i : vector<8xi32>
  %bits = vector.shrui %high_splat, %word_shift : vector<8xi32>
  %m1 = vector.splati 1 : vector<8xi32>
  %m2 = vector.splati 2 : vector<8xi32>
  %m4 = vector.splati 4 : vector<8xi32>
  %m8 = vector.splati 8 : vector<8xi32>
  %s4 = vector.splati 4 : vector<8xi32>
  %s11 = vector.splati 11 : vector<8xi32>
  %s18 = vector.splati 18 : vector<8xi32>
  %s25 = vector.splati 25 : vector<8xi32>
  %b0m = vector.andi %bits, %m1 : vector<8xi32>
  %b1m = vector.andi %bits, %m2 : vector<8xi32>
  %b2m = vector.andi %bits, %m4 : vector<8xi32>
  %b3m = vector.andi %bits, %m8 : vector<8xi32>
  %b0 = vector.shli %b0m, %s4 : vector<8xi32>
  %b1 = vector.shli %b1m, %s11 : vector<8xi32>
  %b2 = vector.shli %b2m, %s18 : vector<8xi32>
  %b3 = vector.shli %b3m, %s25 : vector<8xi32>
  %h01 = vector.ori %b0, %b1 : vector<8xi32>
  %h23 = vector.ori %b2, %b3 : vector<8xi32>
  %high_bits = vector.ori %h01, %h23 : vector<8xi32>
  %code_words = vector.ori %nibble_words, %high_bits : vector<8xi32>
  %codes = vector.bitcast %code_words : vector<8xi32> to vector<32xi8>
  %sixteen = scalar.constant 16.0 : f32
  %minimum = scalar.mulf %scale, %sixteen : f32
  func.return %codes, %scale, %minimum : vector<32xi8>, f32, f32
}

func.def inline @g_q5_0_values(%w: buffer, %origin: offset, %group: index) -> (vector<32xf32>) {
  %codes, %scale, %minimum = func.call @g_q5_0_icodes(%w, %origin, %group) : (buffer, offset, index) -> (vector<32xi8>, f32, f32)
  %codes_f = vector.uitofp %codes : vector<32xi8> to vector<32xf32>
  %sixteen = vector.splatf 16.0 : vector<32xf32>
  %centered = vector.subf %codes_f, %sixteen : vector<32xf32>
  %ds = vector.splat %scale : vector<32xf32>
  %values = vector.mulf %centered, %ds : vector<32xf32>
  func.return %values : vector<32xf32>
}
"""


def iq_decode(fmt, wi, w, ok, o, within):
    """ACT_Q8 weight side: integer codes %wq{wi} (+ scale %sc{wi}, and %mn{wi}: Q4_K/Q5_K minimum, Q6_K second
    half scale) of the lane's 32-value group, once per row."""
    two = fmt not in ONE_SCALE
    rt = "vector<32xi8>, f32, f32" if two else "vector<32xi8>, f32"
    split = fmt in SPLIT   # split planes: the scale plane's view and the block's scale offset %so (_mv)
    return (f"""    %wq{wi}, %sc{wi}""" + (f", %mn{wi}" if two else "") + f""" = scf.if {ok} -> ({rt}) {{
      %v, %a""" + (", %b" if two else "") + f""" = func.call @g_{fmt}_icodes(%{w}, {"%ws, " if split else ""}{o}, {"%so, " if split else ""}{within}) : (buffer, {"buffer, " if split else ""}offset, {"offset, " if split else ""}index) -> ({rt})
      scf.yield %v, %a""" + (", %b" if two else "") + f""" : {rt}
    }} else {{
      scf.yield %zero32i8, %zero_f""" + (", %zero_f" if two else "") + f""" : {rt}
    }}""" + "".join(f"\n    %wk{wi}_{k} = vector.slice %wq{wi}[{4 * k}] : vector<32xi8> -> vector<4xi8>" for k in range(8)))


def iq_dot(fmt, wi, j, out):
    """ACT_Q8: this lane's contribution of weight group %wq{wi} to token j (int8 codes %q{j}, scale %da{j},
    code sum %xs{j}), as llama.cpp's vec_dot_*_q8_1: an exact integer dot (eight accumulating dot4 steps), then
    F32 scaling."""
    def chain(k0, k1, name):
        t, acc = [], "%zero1i"
        for k in range(k0, k1):
            t.append(f"""    %qk{j}_{k}_{wi}{name} = vector.slice %q{j}[{4 * k}] : vector<32xi8> -> vector<4xi8>
    %ac{j}_{k}_{wi}{name} = vector.dot4i<s8s8> %wk{wi}_{k}, %qk{j}_{k}_{wi}{name}, {acc} : vector<4xi8>, vector<4xi8>, vector<1xi32>""")
            acc = f"%ac{j}_{k}_{wi}{name}"
        t.append(f"    %ie{wi}_{j}{name} = vector.extract {acc}[0] : vector<1xi32> -> i32")
        return t, f"%ie{wi}_{j}{name}"
    if fmt == "q6_k":
        t0, ilo = chain(0, 4, "l"); t1, ihi = chain(4, 8, "h")
        t = t0 + t1
        t.append(f"""    %flo{wi}_{j} = scalar.sitofp {ilo} : i32 to f32
    %fhi{wi}_{j} = scalar.sitofp {ihi} : i32 to f32
    %plo{wi}_{j} = scalar.mulf %flo{wi}_{j}, %sc{wi} : f32
    %pq{wi}_{j} = scalar.fmaf %fhi{wi}_{j}, %mn{wi}, %plo{wi}_{j} : f32
    {out} = scalar.mulf %pq{wi}_{j}, %da{j} : f32""")
        return "\n".join(t)
    t, di = chain(0, 8, "")
    t.append(f"    %df{wi}_{j} = scalar.sitofp {di} : i32 to f32")
    if fmt in ONE_SCALE:
        t.append(f"""    %wd{wi}_{j} = scalar.mulf %sc{wi}, %da{j} : f32
    {out} = scalar.mulf %wd{wi}_{j}, %df{wi}_{j} : f32""")
    else:
        t.append(f"""    %pd{wi}_{j} = scalar.mulf %df{wi}_{j}, %sc{wi} : f32
    %pm{wi}_{j} = scalar.mulf %xs{j}, %mn{wi} : f32
    %pq{wi}_{j} = scalar.subf %pd{wi}_{j}, %pm{wi}_{j} : f32
    {out} = scalar.mulf %pq{wi}_{j}, %da{j} : f32""")
    return "\n".join(t)


def iq_load(j, ok, tok, groups, tokens="%tokens"):
    """ACT_Q8 activation side: token `tok`'s int8 codes, F16-rounded scale and code sum for this lane's group."""
    return f"""  %q{j}, %da{j}, %xs{j} = scf.if {ok} -> (vector<32xi8>, f32, f32) {{
    %tk{j} = index.assume {tok} [lt({tok}, {tokens})] : index
    %cw = vector.load %xq_view[%tk{j}, %g, %c0] : view<[{tokens}]x{groups}x8xi32> -> vector<8xi32>
    %cb = vector.bitcast %cw : vector<8xi32> to vector<32xi8>
    %mt = vector.load %xm_view[%tk{j}, %g, %c0] : view<[{tokens}]x{groups}x2xf32> -> vector<2xf32>
    %m0 = vector.extract %mt[0] : vector<2xf32> -> f32
    %m1 = vector.extract %mt[1] : vector<2xf32> -> f32
    scf.yield %cb, %m0, %m1 : vector<32xi8>, f32, f32
  }} else {{
    scf.yield %zero32i8, %zero_f, %zero_f : vector<32xi8>, f32, f32
  }}"""


BFLY = (16, 8, 4, 2, 1)


def bfly_setup(TG):
    """Lane constants of bfly_store: bit d of the lane, the token whose wave sum this lane ends up holding (%bt_idx)
    and whether it stores it (%bt_st)."""
    t = ["", "  %bw32 = scalar.constant 32 : i32", "  %bc2 = index.constant 2 : index"]
    T, idx, st = TG, [], []
    for d in BFLY:
        t.append(f"""  %bd{d} = scalar.constant {d} : i32
  %bdi{d} = index.constant {d} : index
  %bq{d} = index.div %lane, %bdi{d} : index
  %br{d} = index.rem %bq{d}, %bc2 : index
  %bb{d} = index.cmp ne, %br{d}, %c0 : index""")
        if T > 1:
            T //= 2
            t.append(f"  %bh{d} = index.constant {T} : index\n  %bo{d} = scf.select %bb{d}, %bh{d}, %c0 : index")
            idx.append(f"%bo{d}")
        else:
            st.append(f"%bb{d}")
    acc = "%c0"
    for k, v in enumerate(idx):
        t.append(f"  %bi{k} = index.add {acc}, {v} : index"); acc = f"%bi{k}"
    t.append(f"  %bt_idx_v = index.add {acc}, %c0 : index\n  %bt_idx = index.assume %bt_idx_v [range(%bt_idx_v, 0, {TG - 1})] : index")
    t.append("  %bt_true = scalar.constant true : i1")
    acc = "%bt_true"
    for k, b in enumerate(st):
        t.append(f"  %bn{k} = scalar.xori {b}, %bt_true : i1\n  %bs{k} = scalar.andi {acc}, %bn{k} : i1"); acc = f"%bs{k}"
    t.append(f"  %bt_st = scalar.andi {acc}, %bt_true : i1")
    return "\n".join(t)


# BFLY_PERM: an int8 gate/up (swiglu) matvec of 8+ tokens has each lane hold token j ^ %bt_idx in slot j (bfly_slot),
# so every butterfly step keeps slots [0, h) and sends slots [h, 2h) without the two selects per pair (two weights
# per row: 60 of ~880 instructions per row at 16 tokens). The per-token pairing tree is unchanged, so results are
# bit-identical. Muse-Glimmer gate/up 6656x19968 t16: -3.5 % at 16 rows, -5.5 % with 32 (iq_r). Single-weight
# projections keep plain slots: the permuted activation loads are uncoalesced, and that cost more than the selects
# (down 19968x6656 t16 +9 %). MV_BFLY_PERM=0 turns it off.
BFLY_PERM = os.environ.get("MV_BFLY_PERM", "1") == "1"


def bfly_slot(j, TG, base, name, perm):
    """IR for %{name}: token index base + j, or base + (j ^ %bt_idx) with perm (BFLY_PERM)."""
    if not perm or TG == 1:
        return f"  %tj{j}_off = index.constant {j} : index\n  %{name} = index.add {base}, %tj{j}_off : index"
    return (("  %bt_i32 = index.cast %bt_idx : index to i32\n" if j == 0 else "")
            + f"  %{name}_c = scalar.constant {j} : i32\n  %{name}_x = scalar.xori %{name}_c, %bt_i32 : i32\n"
            f"  %{name}_o = index.cast %{name}_x : i32 to index\n  %{name} = index.add {base}, %{name}_o : index")


def bfly_store(vals, p, store, presorted=False):
    """Wave sums of the lanes' per-token partials `vals` (TG of them), stored by store(value): a recursive-halving
    butterfly (each step a lane keeps half of its tokens and adds its xor-partner's half) while several tokens remain,
    then plain xor steps. Every token's sum is the same xor-16/8/4/2/1 pairing tree for any TG (and for TG = 1), so
    multi-token variants round exactly like the 1-token kernel, with ~TG + 5 shuffles instead of 5 TG."""
    t, T = [], len(vals)
    for d in BFLY:
        if T > 1 and presorted:
            h = T // 2
            nv = []
            for i in range(h):
                q = f"%{p}_{d}_{i}"
                t.append(f"""    {q}r, {q}u = kernel.subgroup.shuffle<xor> {vals[i + h]}, %bd{d}, %bw32 : f32, i32, i32
    {q} = scalar.addf {vals[i]}, {q}r : f32""")
                nv.append(q)
            vals, T = nv, h
        elif T > 1:
            h = T // 2
            nv = []
            for i in range(h):
                lo, hi, q = vals[i], vals[i + h], f"%{p}_{d}_{i}"
                t.append(f"""    {q}s = scf.select %bb{d}, {lo}, {hi} : f32
    {q}k = scf.select %bb{d}, {hi}, {lo} : f32
    {q}r, {q}u = kernel.subgroup.shuffle<xor> {q}s, %bd{d}, %bw32 : f32, i32, i32
    {q} = scalar.addf {q}k, {q}r : f32""")
                nv.append(q)
            vals, T = nv, h
        else:
            q = f"%{p}_{d}"
            t.append(f"""    {q}r, {q}u = kernel.subgroup.shuffle<xor> {vals[0]}, %bd{d}, %bw32 : f32, i32, i32
    {q} = scalar.addf {vals[0]}, {q}r : f32""")
            vals = [q]
    t.append(f"    scf.if %bt_st {{\n      {store(vals[0])}\n    }}")
    return "\n".join(t)


def _mv(fmt, K, R=16, TG=1, swiglu=False, suffix="", iq=False, pair=False, chunk=None):
    """Decode matrix-vector: a workgroup covers one K row with one lane per
    32-value group (lanes = groups rounded up to a wave), R output rows and TG
    tokens. Each lane keeps its x group for the TG tokens in registers and
    decodes each weight group once for all of them, so weights stream once per
    token group and activations once per workgroup. Waves reduce with shuffles;
    one barrier folds the wave partials.
    pair (int8 only): two same-shape weights of one input (attention q + gate, k + v) in one launch, y = x W^T and
    y2 = x W2^T, each row rounded exactly as the single-weight kernel rounds it (see PAIR_PROJ)."""
    groups = K // 32
    assert not pair or (iq and not swiglu and groups <= 1024)
    if groups > 1024:
        return mv_wide(fmt, K, R, TG, swiglu, suffix)
    lanes = (groups + 31) // 32 * 32
    waves = lanes // 32
    rb = row_bytes(fmt, K)
    nw = 2 if swiglu or pair else 1
    name = f"g_mv_{fmt}_k{K}" + ("_swiglu" if swiglu else "_pair" if pair else "") + (f"_t{TG}" if TG > 1 else "") + ("_q8" if iq else "") + suffix
    # int8 variants above MV_CHUNK tokens run the token chunks one after another in the workgroup: registers stay at
    # the chunk's level and later chunks re-read this workgroup's weight rows from cache, not DRAM.
    CHK = min(TG, chunk or int(os.environ.get("MV_CHUNK", "16"))) if iq else TG   # chunks of 8 measured no faster
    NCH = TG // CHK
    assert NCH * CHK == TG
    PERM = iq and nw == 2 and BFLY_PERM and CHK >= 8
    wargs = "%w: buffer, %w2: buffer" if nw == 2 else "%w: buffer" + (", %ws: buffer" if fmt in SPLIT else "")
    assert not (fmt in SPLIT and nw == 2), f"{fmt}: split-plane weights have no swiglu matvec"
    yargs = "%y: buffer, %y2: buffer" if pair else "%y: buffer"
    L = [f"""
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  %rows_per = index.constant {R} : index
  %tg = index.constant {TG} : index
  %tg_less = index.constant {TG - 1} : index
  %row_groups = index.div %n, %rows_per : index
  %tg_pad = index.add %tokens, %tg_less : index
  %token_groups = index.div %tg_pad, %tg : index
  kernel.launch.config workgroups(%token_groups, %row_groups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, {wargs}, {yargs}) {{
  %n = index.assume %n_arg [range(%n_arg, {R}, 262144), multiple_of(%n_arg, {R})] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %group_id = kernel.workgroup.id<y> : index
  %tgroup_id = kernel.workgroup.id<x> : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {lanes - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {waves - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %rows_per = index.constant {R} : index
  %tg = index.constant {TG} : index
  %cW = index.constant {waves} : index
  %groups = index.constant {groups} : index
  %row_bytes = index.constant {rb} : offset
  %block_bytes = index.constant {FMT[fmt]} : offset
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
""" + (f"""
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{groups}x32xf32>""" if not iq else f"""
  %xq_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{groups}x8xi32>
  %xm_k = index.constant {K} : offset
  %xm_off = index.scale %tokens, %xm_k : index, offset -> offset
  %xm_view = buffer.view %x[%xm_off] : buffer -> view<[%tokens]x{groups}x2xf32>""") + f"""
  %row_base = index.mul %group_id, %rows_per : index
  %token0 = index.mul %tgroup_id, %tg : index
  %ok = index.cmp ult, %workitem, %groups : index
  %g_last = index.constant {groups - 1} : index
  %g_c = index.min %workitem, %g_last : index
  %g = index.assume %g_c [range(%g_c, 0, {groups - 1})] : index
  %cgpb = index.constant {SB[fmt] // 32} : index
  %blk = index.div %g, %cgpb : index
  %within = index.rem %g, %cgpb : index
  %ba = index.scale %blk, %block_bytes : index, offset -> offset""" + ("""
  %zero_i = scalar.constant 0 : i32
  %zero8i = vector.splati 0 : vector<8xi32>
  %zero32i8 = vector.splati 0 : vector<32xi8>
  %zero1i = vector.splati 0 : vector<1xi32>""" + bfly_setup(CHK) if iq else "")]
    PV = f"""  %part_bytes = index.constant {waves * R * TG * nw * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{nw}x{waves}x{R}x{TG}xf32>
  %first = index.cmp eq, %lane, %c0 : index"""
    if NCH > 1:
        L.append(PV + f"""
  %nch = index.constant {NCH} : index
  %chk = index.constant {CHK} : index
  scf.for %ch = [%c0 to %nch step %c1] {{
  %chb = index.mul %ch, %chk : index
  %chbase = index.add %token0, %chb : index""")
    else:
        L.append("  %chb = index.constant 0 : index\n  %chbase = index.add %token0, %chb : index")
    for j in range(CHK):
        L.append((f"""  %tj{j}_off = index.constant {j} : index
  %tok{j}_raw = index.add %chbase, %tj{j}_off : index
  %live{j} = index.cmp ult, %tok{j}_raw, %tokens : index
  %use{j} = scalar.andi %live{j}, %ok : i1
  %x{j} = scf.if %use{j} -> (vector<32xf32>) {{
    %tk{j} = index.assume %tok{j}_raw [lt(%tok{j}_raw, %tokens)] : index
    %v = vector.load %x_view[%tk{j}, %g, %c0] : view<[%tokens]x{groups}x32xf32> -> vector<32xf32>
    scf.yield %v : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
  %xs{j} = vector.reduce<addf> %x{j}, %zero_f : vector<32xf32>, f32""" if not iq else bfly_slot(j, CHK, "%token0", f"tok{j}_raw", PERM) + f"""
  %live{j} = index.cmp ult, %tok{j}_raw, %tokens : index
  %use{j} = scalar.andi %live{j}, %ok : i1
  %q{j}, %da{j}, %xs{j} = scf.if %use{j} -> (vector<32xi8>, f32, f32) {{
    %tk{j} = index.assume %tok{j}_raw [lt(%tok{j}_raw, %tokens)] : index
    %cw = vector.load %xq_view[%tk{j}, %g, %c0] : view<[%tokens]x{groups}x8xi32> -> vector<8xi32>
    %cb = vector.bitcast %cw : vector<8xi32> to vector<32xi8>
    %mt = vector.load %xm_view[%tk{j}, %g, %c0] : view<[%tokens]x{groups}x2xf32> -> vector<2xf32>
    %m0 = vector.extract %mt[0] : vector<2xf32> -> f32
    %m1 = vector.extract %mt[1] : vector<2xf32> -> f32
    scf.yield %cb, %m0, %m1 : vector<32xi8>, f32, f32
  }} else {{
    scf.yield %zero32i8, %zero_f, %zero_f : vector<32xi8>, f32, f32
  }}"""))
    L.append(("" if NCH > 1 else PV + "\n") + (f"""  %bt_sv = index.add %bt_idx, %chb : index
  %bt_store = index.assume %bt_sv [range(%bt_sv, 0, {TG - 1})] : index
""" if iq else "") + f"""  scf.for %r = [%c0 to %rows_per step %c1] {{
    %row_value = index.add %row_base, %r : index
    %row = index.assume %row_value [lt(%row_value, %n)] : index
    %ro = index.scale %row, %row_bytes : index, offset -> offset
    %rb = index.assume %r [range(%r, 0, {R - 1})] : index
    %o = index.add %ro, %ba : offset""")
    for wi, w in enumerate(["w", "w2"] if nw == 2 else ["w"]):
        if iq:
            if fmt in SPLIT:   # the scale plane: one byte per 32 values, K // 32 bytes per row
                L.append(f"""    %srow_bytes = index.constant {groups} : offset
    %sro = index.scale %row, %srow_bytes : index, offset -> offset
    %one_byte = index.constant 1 : offset
    %sga = index.scale %g, %one_byte : index, offset -> offset
    %so = index.add %sro, %sga : offset""")
            # integer codes once per row; per token one dot4 contraction against the int8 activations
            L.append(iq_decode(fmt, wi, w, "%ok", "%o", "%within"))
            for j in range(CHK):
                L.append(iq_dot(fmt, wi, j, f"%pa{wi}_{j}"))
            L.append(bfly_store([f"%pa{wi}_{j}" for j in range(CHK)], f"b{wi}",
                                lambda v: f"view.store {v}, %pv[{wi}, %wave, %rb, %bt_store] : f32, view<{nw}x{waves}x{R}x{TG}xf32>", presorted=PERM))
            continue
        if fmt == "q4_k":
            # codes once per row; per token scale * dot(codes, x) - minimum * sum(x)
            L.append(f"""    %wv{wi}, %sc{wi}, %mn{wi} = scf.if %ok -> (vector<32xf32>, f32, f32) {{
      %v, %a, %b = func.call @g_q4_k_codes(%{w}, %o, %within) : (buffer, offset, index) -> (vector<32xf32>, f32, f32)
      scf.yield %v, %a, %b : vector<32xf32>, f32, f32
    }} else {{
      scf.yield %zero32, %zero_f, %zero_f : vector<32xf32>, f32, f32
    }}""")
        else:
            sc_call = (f"%{w}, %ws, %o, %so" if fmt in SPLIT else f"%{w}, %o"), ("buffer, buffer, offset, offset" if fmt in SPLIT else "buffer, offset")
            if fmt in SPLIT:   # the scale plane: one byte per 32 values, K // 32 bytes per row
                L.append(f"""    %srow_bytes = index.constant {groups} : offset
    %sro = index.scale %row, %srow_bytes : index, offset -> offset
    %one_byte = index.constant 1 : offset
    %sga = index.scale %g, %one_byte : index, offset -> offset
    %so = index.add %sro, %sga : offset""")
            L.append(f"""    %wv{wi} = scf.if %ok -> (vector<32xf32>) {{
      %v = func.call @g_{fmt}_values({sc_call[0]}, %within) : ({sc_call[1]}, index) -> (vector<32xf32>)
      scf.yield %v : vector<32xf32>
    }} else {{
      scf.yield %zero32 : vector<32xf32>
    }}""")
        for j in range(TG):
            if fmt == "q4_k":
                L.append(f"""    %qd{wi}_{j} = vector.dotf<reassoc|contract> %wv{wi}, %x{j}, %zero_f : vector<32xf32>, vector<32xf32>, f32
    %qm{wi}_{j} = scalar.mulf %mn{wi}, %xs{j} : f32
    %pa{wi}_{j} = scalar.fmaf %qd{wi}_{j}, %sc{wi}, %qm{wi}_{j} : f32""".replace("scalar.fmaf %qd", "scalar.fmaf %qd") .replace(f"%pa{wi}_{j} = scalar.fmaf %qd{wi}_{j}, %sc{wi}, %qm{wi}_{j} : f32", f"%qs{wi}_{j} = scalar.mulf %qd{wi}_{j}, %sc{wi} : f32\n    %pa{wi}_{j} = scalar.subf %qs{wi}_{j}, %qm{wi}_{j} : f32") + f"""
    %s{wi}_{j} = kernel.subgroup.reduce<addf> %pa{wi}_{j} : f32
    scf.if %first {{
      view.store %s{wi}_{j}, %pv[{wi}, %wave, %rb, {j}] : f32, view<{nw}x{waves}x{R}x{TG}xf32>
    }}""")
                continue
            L.append(f"""    %pa{wi}_{j} = vector.dotf<reassoc|contract> %wv{wi}, %x{j}, %zero_f : vector<32xf32>, vector<32xf32>, f32
    %s{wi}_{j} = kernel.subgroup.reduce<addf> %pa{wi}_{j} : f32
    scf.if %first {{
      view.store %s{wi}_{j}, %pv[{wi}, %wave, %rb, {j}] : f32, view<{nw}x{waves}x{R}x{TG}xf32>
    }}""")
    L.append("  }" + ("\n  }" if NCH > 1 else ""))
    L.append(f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %outputs = index.constant {R * TG} : index
  %lanes_step = index.constant {lanes} : index
  // R*TG outputs may exceed the lane count (one-wave rows): lanes stride over them.
  scf.for %wr0 = [%workitem to %outputs step %lanes_step] {{
    %wr = index.assume %wr0 [range(%wr0, 0, {R * TG - 1})] : index
    %rr_v = index.div %wr, %tg : index
    %rr = index.assume %rr_v [range(%rr_v, 0, {R - 1})] : index
    %jj_v = index.rem %wr, %tg : index
    %jj = index.assume %jj_v [range(%jj_v, 0, {TG - 1})] : index
    %tok_raw = index.add %token0, %jj : index
    %tok_live = index.cmp ult, %tok_raw, %tokens : index
    scf.if %tok_live {{""")
    for wi in range(nw):
        L.append(f"""      %t{wi} = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
        %bw = index.assume %ww [range(%ww, 0, {waves - 1})] : index
        %p = view.load %pv[{wi}, %bw, %rr, %jj] : view<{nw}x{waves}x{R}x{TG}xf32> -> f32
        %nx = scalar.addf %acc, %p : f32
        scf.yield %nx : f32
      }}""")
    if swiglu:
        if GELU:
            L.append(gelu_scalar("silu", "t0") + "\n      %value = scalar.mulf %silu, %t1 : f32")
        else:
            L.append("""      %silu = scalar.siluf<afn> %t0 : f32
      %value = scalar.mulf %silu, %t1 : f32""")
    else:
        L.append("      %value = scalar.addf %t0, %zero_f : f32")
    L.append("""      %out_row = index.add %row_base, %rr : index
      func.call @g_store_row(%y, %tokens, %n, %tok_raw, %out_row, %value, %accumulate) : (buffer, index, index, index, index, f32, i32)""")
    if pair:
        L.append("""      %value2 = scalar.addf %t1, %zero_f : f32
      func.call @g_store_row(%y2, %tokens, %n, %tok_raw, %out_row, %value2, %accumulate) : (buffer, index, index, index, index, f32, i32)""")
    L.append("""    }
  }
  kernel.return
}
""")
    return "\n".join(L)


def mv(fmt, K, R=16, TG=1, swiglu=False, suffix="", iq=False, pair=False):
    """_mv(), plus a gfx12 twin `<name>_rdna4` where gfx12 must differ. A full 1024-lane workgroup (K of 31745..32768)
    must fit 8 waves per SIMD (<=192 VGPRs); the 16-token int8 kernel needs 207-208, which gfx1201 rejects
    (AMDGPU/052). The twin takes the tokens in chunks of 8 (each token is computed independently, so the values are
    identical); the gfx11 kernel keeps its text. dual_target.py selects between them."""
    text = _mv(fmt, K, R, TG, swiglu, suffix, iq, pair)
    groups = K // 32
    if iq and TG == 16 and groups <= 1024 and (groups + 31) // 32 * 32 >= 1024 and \
            os.environ.get("LOOM_RDNA4", "1").strip().lower() not in ("0", "off", "no", "false"):
        name = re.search(r'kernel\.def export\("([^"]+)"\) @', text).group(1)
        twin = _mv(fmt, K, R, TG, swiglu, suffix, iq, pair, chunk=8).replace(f'export("{name}") @{name}(', f'export("{name}_rdna4") @{name}_rdna4(')
        text += "\n" + twin
    return text


def mv_wide(fmt, K, R=16, TG=1, swiglu=False, suffix=""):
    """mv() for K > 32768 (more 32-value groups than a 1024-lane workgroup has lanes; e.g. a DFlash drafter's
    feature projection over 5 taps of a 6656-wide model). Same name, launch shape and arguments as mv(); each
    lane accumulates GPL groups strided by 1024 per row and token, the waves reduce as in mv()."""
    groups = K // 32
    lanes, waves = 1024, 32
    GPL = (groups + lanes - 1) // lanes
    rb = row_bytes(fmt, K)
    nw = 2 if swiglu else 1
    name = f"g_mv_{fmt}_k{K}" + ("_swiglu" if swiglu else "") + (f"_t{TG}" if TG > 1 else "") + suffix
    wargs = "%w: buffer, %w2: buffer" if swiglu else "%w: buffer"
    L = [f"""
kernel.def export("{name}") @{name}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  %rows_per = index.constant {R} : index
  %tg = index.constant {TG} : index
  %tg_less = index.constant {TG - 1} : index
  %row_groups = index.div %n, %rows_per : index
  %tg_pad = index.add %tokens, %tg_less : index
  %token_groups = index.div %tg_pad, %tg : index
  kernel.launch.config workgroups(%token_groups, %row_groups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, {wargs}, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, {R}, 262144), multiple_of(%n_arg, {R})] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %group_id = kernel.workgroup.id<y> : index
  %tgroup_id = kernel.workgroup.id<x> : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {lanes - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {waves - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %rows_per = index.constant {R} : index
  %tg = index.constant {TG} : index
  %cW = index.constant {waves} : index
  %groups = index.constant {groups} : index
  %row_bytes = index.constant {rb} : offset
  %block_bytes = index.constant {FMT[fmt]} : offset
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{groups}x32xf32>
  %row_base = index.mul %group_id, %rows_per : index
  %token0 = index.mul %tgroup_id, %tg : index
  %g_last = index.constant {groups - 1} : index
  %cgpb = index.constant {SB[fmt] // 32} : index
  %part_bytes = index.constant {waves * R * TG * nw * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{nw}x{waves}x{R}x{TG}xf32>
  %first = index.cmp eq, %lane, %c0 : index"""]
    for p in range(GPL):
        L.append(f"""  %gs{p} = index.constant {p * lanes} : index
  %gi{p} = index.add %workitem, %gs{p} : index
  %ok{p} = index.cmp ult, %gi{p}, %groups : index
  %gc{p} = index.min %gi{p}, %g_last : index
  %g{p} = index.assume %gc{p} [range(%gc{p}, 0, {groups - 1})] : index
  %blk{p} = index.div %g{p}, %cgpb : index
  %within{p} = index.rem %g{p}, %cgpb : index
  %ba{p} = index.scale %blk{p}, %block_bytes : index, offset -> offset""")
    L.append(f"""  scf.for %r = [%c0 to %rows_per step %c1] {{
    %row_value = index.add %row_base, %r : index
    %row = index.assume %row_value [lt(%row_value, %n)] : index
    %ro = index.scale %row, %row_bytes : index, offset -> offset
    %rb = index.assume %r [range(%r, 0, {R - 1})] : index""")
    for wi, w in enumerate(["w", "w2"] if swiglu else ["w"]):
        for p in range(GPL):
            L.append(f"""    %o{wi}_{p} = index.add %ro, %ba{p} : offset
    %wv{wi}_{p} = scf.if %ok{p} -> (vector<32xf32>) {{
      %v = func.call @g_{fmt}_values(%{w}, %o{wi}_{p}, %within{p}) : (buffer, offset, index) -> (vector<32xf32>)
      scf.yield %v : vector<32xf32>
    }} else {{
      scf.yield %zero32 : vector<32xf32>
    }}""")
        for j in range(TG):
            prev = "%zero_f"
            for p in range(GPL):
                # activations are re-read per row (L1/L2): caching GPL x TG groups in registers does not fit 1024 lanes
                L.append(f"""    %tj{wi}_{j}_{p} = index.constant {j} : index
    %tok{wi}_{j}_{p} = index.add %token0, %tj{wi}_{j}_{p} : index
    %live{wi}_{j}_{p} = index.cmp ult, %tok{wi}_{j}_{p}, %tokens : index
    %use{wi}_{j}_{p} = scalar.andi %live{wi}_{j}_{p}, %ok{p} : i1
    %pa{wi}_{j}_{p} = scf.if %use{wi}_{j}_{p} -> (f32) {{
      %tk = index.assume %tok{wi}_{j}_{p} [lt(%tok{wi}_{j}_{p}, %tokens)] : index
      %xv = vector.load %x_view[%tk, %g{p}, %c0] : view<[%tokens]x{groups}x32xf32> -> vector<32xf32>
      %d = vector.dotf<reassoc|contract> %wv{wi}_{p}, %xv, {prev} : vector<32xf32>, vector<32xf32>, f32
      scf.yield %d : f32
    }} else {{
      scf.yield {prev} : f32
    }}""")
                prev = f"%pa{wi}_{j}_{p}"
            L.append(f"""    %s{wi}_{j} = kernel.subgroup.reduce<addf> {prev} : f32
    scf.if %first {{
      view.store %s{wi}_{j}, %pv[{wi}, %wave, %rb, {j}] : f32, view<{nw}x{waves}x{R}x{TG}xf32>
    }}""")
    L.append("  }")
    L.append(f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %outputs = index.constant {R * TG} : index
  %lanes_step = index.constant {lanes} : index
  scf.for %wr0 = [%workitem to %outputs step %lanes_step] {{
    %wr = index.assume %wr0 [range(%wr0, 0, {R * TG - 1})] : index
    %rr_v = index.div %wr, %tg : index
    %rr = index.assume %rr_v [range(%rr_v, 0, {R - 1})] : index
    %jj_v = index.rem %wr, %tg : index
    %jj = index.assume %jj_v [range(%jj_v, 0, {TG - 1})] : index
    %tok_raw = index.add %token0, %jj : index
    %tok_live = index.cmp ult, %tok_raw, %tokens : index
    scf.if %tok_live {{""")
    for wi in range(nw):
        L.append(f"""      %t{wi} = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
        %bw = index.assume %ww [range(%ww, 0, {waves - 1})] : index
        %p = view.load %pv[{wi}, %bw, %rr, %jj] : view<{nw}x{waves}x{R}x{TG}xf32> -> f32
        %nx = scalar.addf %acc, %p : f32
        scf.yield %nx : f32
      }}""")
    if swiglu:
        if GELU:
            L.append(gelu_scalar("silu", "t0") + "\n      %value = scalar.mulf %silu, %t1 : f32")
        else:
            L.append("""      %silu = scalar.siluf<afn> %t0 : f32
      %value = scalar.mulf %silu, %t1 : f32""")
    else:
        L.append("      %value = scalar.addf %t0, %zero_f : f32")
    L.append("""      %out_row = index.add %row_base, %rr : index
      func.call @g_store_row(%y, %tokens, %n, %tok_raw, %out_row, %value, %accumulate) : (buffer, index, index, index, index, f32, i32)
    }
  }
  kernel.return
}
""")
    return "\n".join(L)


EFMT = fmt_of("token_embd.weight")
_EN = """  %squares = vector.mulf %values, %values : vector<32xf32>
  %local = vector.reduce<addf> %squares, %zero_f : vector<32xf32>, f32
  %sum = kernel.workgroup.reduce<addf> %local : f32
  %eps0 = scalar.constant 1.0e-5 : f32
  %count0 = scalar.constant {H}.0 : f32
  %mean = scalar.divf %sum, %count0 : f32
  %stable = scalar.addf %mean, %eps0 : f32
  %inverse = scalar.rsqrtf %stable : f32
  %inverses = vector.splat %inverse : vector<32xf32>
  %normalized = vector.mulf %values, %inverses : vector<32xf32>
""".replace("{H}", str(H))
# granite residual_scale: each branch (attention output, FFN output) is scaled before it joins the residual stream; every residual add
# goes through g_post_add_norm (and the variants derived from its text), so that kernel carries the scale. The fused variants that move
# the add elsewhere (resid_epi, gen_pstep) are off for such a model.
RES_SCALE = CFG.get("residual_scale")
RES_SCALE_ADD = ((f"    %res_scale = scalar.constant {float(RES_SCALE)!r} : f32\n    %res_scale_v = vector.splat %res_scale : vector<32xf32>\n"
                  "    %r_scaled = vector.mulf %r, %res_scale_v : vector<32xf32>\n    %sum = vector.addf %xv, %r_scaled : vector<32xf32>")
                 if RES_SCALE else "    %sum = vector.addf %xv, %r : vector<32xf32>")
_ES = CFG.get("embed_scale")  # e.g. sqrt(hidden) for Gemma
EMBED_PRE = (_EN if EMBED_NORM else
             (f"  %escale = vector.splat {'%'}escale_s : vector<32xf32>\n  %normalized = vector.mulf %values, %escale : vector<32xf32>\n" if _ES else
              "  %normalized = vector.addf %values, %zero32 : vector<32xf32>\n"))
if _ES:
    EMBED_PRE = f"  %escale_s = scalar.constant {float(_ES)} : f32\n" + EMBED_PRE


def stop_restore():
    """Ids for restoring a retained row's stop token. The head reports any end-of-turn id as the
    service terminal (eos_id), and on the next turn loom-serve feeds that *prediction* in place of the
    first delimiter of the new suffix, i.e. where the canonical history (complete_text) has
    chat.stop_after_calls / stop_after_answer. Without a fix the reused row holds <eos> where a fresh
    prompt holds the model's real stop token (GLM style: <|observation|> after calls, <|user|> after an
    answer), so reused turns diverge from the same prompt sent fresh. A fed terminal is therefore mapped
    back: to the calls stop when the next input token opens a tool result (the token after
    stop_after_calls in tool_item_prefix), else to the answer stop -- the same choice complete_text makes.
    Returns (eos, calls_id, follower_id, answer_id) or None."""
    chat = CFG.get("chat") or {}
    sc, sa = chat.get("stop_after_calls", ""), chat.get("stop_after_answer", "")
    path = os.environ.get("LLM_TOKENIZER")
    if not (sc and sa and path and CFG.get("extra_eos_ids")):
        return None
    added = {t["content"]: t["id"] for t in json.load(open(path, encoding="utf-8")).get("added_tokens", [])}
    rest = chat.get("tool_item_prefix", "")
    rest = rest[len(sc):] if rest.startswith(sc) else ""
    follow = max((t for t in added if rest.startswith(t)), key=len, default=None)
    if sc not in added or sa not in added or follow is None:
        print(f"gen_llm: stop-token restore disabled (stop markers / tool-result opener are not single added tokens)", file=sys.stderr)
        return None
    return CFG["eos_id"], added[sc], added[follow], added[sa]


STOP_RESTORE = stop_restore()
VISION = CFG.get("vision")    # image input: epochs with media carry 8-word input records (token, feature byte offset, ...)
def ids_prelude(ind="  "):
    """Defines %ids_flat / %id_stride: token i is %ids_flat[i * stride]; with media (metadata word 2 set by
    control.loom's encode_epoch) the input is the host's packet of 8-word records followed by feature rows."""
    if not VISION:
        return ""
    return (f"{ind}%meta_view = buffer.view %meta[%zero] : buffer -> view<4xi32>\n"
            f"{ind}%mixed_word = view.load %meta_view[2] : view<4xi32> -> i32\n"
            f"{ind}%mixed_zero = scalar.constant 0 : i32\n"
            f"{ind}%mixed = scalar.cmpi ne, %mixed_word, %mixed_zero : i32\n"
            f"{ind}%stride_one = index.constant 1 : index\n"
            f"{ind}%stride_eight = index.constant 8 : index\n"
            f"{ind}%id_stride = scf.select %mixed, %stride_eight, %stride_one : index\n"
            f"{ind}%n_ids = index.mul %tokens, %id_stride : index\n"
            f"{ind}%ids_flat = buffer.view %ids[%zero] : buffer -> view<[%n_ids]xi32>\n")
def ids_load(dst, tok, ind="  "):
    """%dst = token id of input %tok."""
    if not VISION:
        return f"{ind}{dst} = view.load %ids_view[{tok}] : view<[%tokens]xi32> -> i32\n"
    return (f"{ind}{dst}_e0 = index.mul {tok}, %id_stride : index\n"
            f"{ind}{dst}_e = index.assume {dst}_e0 [lt({dst}_e0, %n_ids)] : index\n"
            f"{ind}{dst} = view.load %ids_flat[{dst}_e] : view<[%n_ids]xi32> -> i32\n")

EMBED_RAW = ids_load("%raw", "%token")
if STOP_RESTORE:
    _e, _sc, _fo, _sa = STOP_RESTORE
    EMBED_RAW = ids_load("%raw_in", "%token") + f"""
  // A fed service terminal is the previous turn's stop token: restore the real one (see stop_restore).
  %term_id = scalar.constant {_e} : i32
  %stop_calls_id = scalar.constant {_sc} : i32
  %stop_follow_id = scalar.constant {_fo} : i32
  %stop_answer_id = scalar.constant {_sa} : i32
  %one_idx = index.constant 1 : index
  %next_value = index.add %token, %one_idx : index
  %has_next = index.cmp ult, %next_value, %tokens : index
  %next_sel = scf.select %has_next, %next_value, %token : index
  %next_token = index.assume %next_sel [lt(%next_sel, %tokens)] : index
{ids_load("%next_raw", "%next_token")}
  %opens_result = scalar.cmpi eq, %next_raw, %stop_follow_id : i32
  %after_calls = scalar.andi %opens_result, %has_next : i1
  %stop_id = scf.select %after_calls, %stop_calls_id, %stop_answer_id : i32
  %is_term = scalar.cmpi eq, %raw_in, %term_id : i32
  %raw = scf.select %is_term, %stop_id, %raw_in : i32
"""
# Image features: a record whose word 1 (feature byte offset in the packet) is nonzero carries a projected
# row (F32, H wide) that replaces the token embedding as is: no embedding scale or norm (llama.cpp feeds
# raw embeddings unscaled).
FEATURE_FLAG = ("""  %feat_word = scf.if %mixed -> (i32) {{
    %fw_e0 = index.mul %token, %id_stride : index
    %fw_e1 = index.add %fw_e0, %stride_one : index
    %fw_e = index.assume %fw_e1 [lt(%fw_e1, %n_ids)] : index
    %fw = view.load %ids_flat[%fw_e] : view<[%n_ids]xi32> -> i32
    scf.yield %fw : i32
  }} else {{
    scf.yield %mixed_zero : i32
  }}
  // padding tokens of the epoch shape read stale records: only live inputs carry features
  %tinfo_view = buffer.view %tinfo[%zero] : buffer -> view<[%tokens]x4xi32>
  %live_word = view.load %tinfo_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %is_live = scalar.cmpi ne, %live_word, %mixed_zero : i32
  %has_feat = scalar.cmpi ne, %feat_word, %mixed_zero : i32
  %is_feat = scalar.andi %has_feat, %is_live : i1
  %feat_one_byte = index.constant 1 : offset
""".replace("{{", "{").replace("}}", "}") if VISION else "")
FEATURE_PICK = ("""    %vv = scf.if %is_feat -> (vector<32xf32>) {
      %fb_lane = index.assume %lane [range(%lane, 0, %HGM1%)] : index
      %fo_u = scalar.maxsi %feat_word, %mixed_zero : i32
      %fo_i = index.cast %fo_u : i32 to index
      %fo = index.scale %fo_i, %one_byte : index, offset -> offset
      %fview = buffer.view %ids[%fo] : buffer -> view<%HG%x32xf32>
      %fv = vector.load %fview[%fb_lane, %c0] : view<%HG%x32xf32> -> vector<32xf32>
      scf.yield %fv : vector<32xf32>
    } else {
      scf.yield %v : vector<32xf32>
    }
""".replace("%HGM1%", str(HG - 1)).replace("%HG%", str(HG)).replace("%one_byte", "%feat_one_byte") if VISION else "")
if VISION:
    # An embedding norm (Muse-Glimmer) applies to every input row, projected features included (llama.cpp
    # norms the selected embeddings); only the token embedding scale (Gemma) skips features (scale_rows).
    EMBED_PRE = EMBED_PRE.replace("vector.splat %escale_s :", "vector.splat %escale_eff :")
    if _ES:
        EMBED_PRE = EMBED_PRE.replace("  %escale = vector.splat", "  %escale_one = scalar.constant 1.0 : f32\n  %escale_eff = scf.select %is_feat, %escale_one, %escale_s : f32\n  %escale = vector.splat", 1)
EMBED_PRE += "  %count = scalar.constant " + str(float(H)) + " : f32\n  %eps = scalar.constant " + str(EPS) + " : f32\n"

NORMS = f"""
kernel.def export("g_token_info") @g_token_info(%tokens: index) {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %metadata: buffer, %info: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count_value = index.cast %count_bound : i32 to index
  %fewer = index.cmp ult, %count_value, %spans : index
  %count = scf.select %fewer, %count_value, %spans : index
  %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
  %token32 = index.cast %token : index to i32
  %minus_one = scalar.constant -1 : i32
  %row, %position, %live, %span = scf.for %s = [%c0 to %count step %c1](%r = %minus_one : i32, %p = %c0_i32 : i32, %l = %c0_i32 : i32, %found = %minus_one : i32) -> (i32, i32, i32, i32) {{
    %bounded_s = index.assume %s [lt(%s, %spans)] : index
    %length32 = view.load %packets[%bounded_s, 0] : view<[%spans]x9xi32> -> i32
    %position32 = view.load %packets[%bounded_s, 1] : view<[%spans]x9xi32> -> i32
    %row32 = view.load %packets[%bounded_s, 3] : view<[%spans]x9xi32> -> i32
    %input32 = view.load %packets[%bounded_s, 4] : view<[%spans]x9xi32> -> i32
    %end32 = scalar.addi %input32, %length32 : i32
    %after_begin = scalar.cmpi sge, %token32, %input32 : i32
    %before_end = scalar.cmpi slt, %token32, %end32 : i32
    %inside = scalar.andi %after_begin, %before_end : i1
    %relative = scalar.subi %token32, %input32 : i32
    %absolute = scalar.addi %position32, %relative : i32
    %s32 = index.cast %bounded_s : index to i32
    %next_r = scf.select %inside, %row32, %r : i32
    %next_p = scf.select %inside, %absolute, %p : i32
    %next_l = scf.select %inside, %c1_i32, %l : i32
    %next_s = scf.select %inside, %s32, %found : i32
    scf.yield %next_r, %next_p, %next_l, %next_s : i32, i32, i32, i32
  }}
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  view.store %row, %info_view[%token, 0] : i32, view<[%tokens]x4xi32>
  view.store %position, %info_view[%token, 1] : i32, view<[%tokens]x4xi32>
  view.store %live, %info_view[%token, 2] : i32, view<[%tokens]x4xi32>
  view.store %span, %info_view[%token, 3] : i32, view<[%tokens]x4xi32>
  kernel.return
}}

// x[t] = embedding[id] (optionally rmsnorm'd / scaled), h[t] = rmsnorm(x[t]) * w.
// 256 lanes; lane g < {HG} dequantizes {EFMT} group g of the row.
kernel.def export("g_embed") @g_embed(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %ids: buffer{", %meta: buffer, %tinfo: buffer" if VISION else ""}, %table: buffer, %w: buffer, %x: buffer, %h: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c8 = index.constant {SB[EFMT] // 32} : index
  %groups = index.constant {HG} : index
  %zero_f = scalar.constant 0.0 : f32
  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]xi32>
{ids_prelude()}{EMBED_RAW}{FEATURE_FLAG}  %c0_i32 = scalar.constant 0 : i32
  %vocab_last = scalar.constant {V - 1} : i32
  %low = scalar.maxsi %raw, %c0_i32 : i32
  %clamped = scalar.minsi %low, %vocab_last : i32
  %bounded = scalar.assume %clamped [range(%clamped, 0, {V - 1})] : i32
  %id = index.cast %bounded : i32 to index
  %row_bytes = index.constant {row_bytes(EFMT, H)} : offset
  %block_bytes = index.constant {FMT[EFMT]} : offset
  %row_origin = index.scale %id, %row_bytes : index, offset -> offset
  %active = index.cmp ult, %lane, %groups : index
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %values = scf.if %active -> (vector<32xf32>) {{
    %block = index.div %lane, %c8 : index
    %within = index.rem %lane, %c8 : index
    %block_add = index.scale %block, %block_bytes : index, offset -> offset
    %origin = index.add %row_origin, %block_add : offset
    %v = func.call @g_{EFMT}_values(%table, %origin, %within) : (buffer, offset, index) -> (vector<32xf32>)
{FEATURE_PICK}    scf.yield {"%vv" if VISION else "%v"} : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
{EMBED_PRE}  %squares2 = vector.mulf %normalized, %normalized : vector<32xf32>
  %local2 = vector.reduce<addf> %squares2, %zero_f : vector<32xf32>, f32
  %sum2 = kernel.workgroup.reduce<addf> %local2 : f32
  %mean2 = scalar.divf %sum2, %count : f32
  %stable2 = scalar.addf %mean2, %eps : f32
  %inverse2 = scalar.rsqrtf %stable2 : f32
  %inverses2 = vector.splat %inverse2 : vector<32xf32>
  scf.if %active {{
    %bl = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
    %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
    %w_view = buffer.view %w[%zero] : buffer -> view<{HG}x32xf32>
    vector.store %normalized, %x_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{HG}x32xf32>
    %weights = vector.load %w_view[%bl, %c0] : view<{HG}x32xf32> -> vector<32xf32>
    %n2 = vector.mulf %normalized, %inverses2 : vector<32xf32>
    %hv = vector.mulf %n2, %weights : vector<32xf32>
    vector.store %hv, %h_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{HG}x32xf32>
  }}
  kernel.return
}}

// x[t] += {'rmsnorm(y[t]) * w_post' if POST_NORM else 'y[t]'}; h[t] = rmsnorm(x[t]) * w_next.
kernel.def export("g_post_add_norm") @g_post_add_norm(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %y: buffer, %w_post: buffer, %x: buffer, %w_next: buffer, %h: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %groups = index.constant {HG} : index
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %count = scalar.constant {float(H)} : f32
  %active = index.cmp ult, %lane, %groups : index
  %bl_raw = index.min %lane, %groups : index
  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
  %yv, %xv = scf.if %active -> (vector<32xf32>, vector<32xf32>) {{
    %bl = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %a = vector.load %y_view[%token, %bl, %c0] : view<[%tokens]x{HG}x32xf32> -> vector<32xf32>
    %b = vector.load %x_view[%token, %bl, %c0] : view<[%tokens]x{HG}x32xf32> -> vector<32xf32>
    scf.yield %a, %b : vector<32xf32>, vector<32xf32>
  }} else {{
    scf.yield %zero32, %zero32 : vector<32xf32>, vector<32xf32>
  }}
  %ysq = vector.mulf %yv, %yv : vector<32xf32>
  %ylocal = vector.reduce<addf> %ysq, %zero_f : vector<32xf32>, f32
  %ysum = kernel.workgroup.reduce<addf> %ylocal : f32
  %ymean = scalar.divf %ysum, %count : f32
  %post_eps = scalar.constant {POST_EPS} : f32
  %ystable = scalar.addf %ymean, %post_eps : f32
  %yinv = scalar.rsqrtf %ystable : f32
  %yinvs = vector.splat %yinv : vector<32xf32>
  %w_post_view = buffer.view %w_post[%zero] : buffer -> view<{HG}x32xf32>
  %w_next_view = buffer.view %w_next[%zero] : buffer -> view<{HG}x32xf32>
  %xn = scf.if %active -> (vector<32xf32>) {{
    %bl = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %wp = vector.load %w_post_view[%bl, %c0] : view<{HG}x32xf32> -> vector<32xf32>
{"    %yn = vector.mulf %yv, %yinvs : vector<32xf32>" if POST_NORM else "    %yn = vector.addf %yv, %zero32 : vector<32xf32>"}
{"    %r = vector.mulf %yn, %wp : vector<32xf32>" if POST_NORM else "    %r = vector.addf %yn, %zero32 : vector<32xf32>"}
{RES_SCALE_ADD}
    vector.store %sum, %x_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{HG}x32xf32>
    scf.yield %sum : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
  %xsq = vector.mulf %xn, %xn : vector<32xf32>
  %xlocal = vector.reduce<addf> %xsq, %zero_f : vector<32xf32>, f32
  %xsum = kernel.workgroup.reduce<addf> %xlocal : f32
  %xmean = scalar.divf %xsum, %count : f32
  %eps = scalar.constant {EPS} : f32
  %xstable = scalar.addf %xmean, %eps : f32
  %xinv = scalar.rsqrtf %xstable : f32
  %xinvs = vector.splat %xinv : vector<32xf32>
  scf.if %active {{
    %bl = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %wn = vector.load %w_next_view[%bl, %c0] : view<{HG}x32xf32> -> vector<32xf32>
    %xnn = vector.mulf %xn, %xinvs : vector<32xf32>
    %hv = vector.mulf %xnn, %wn : vector<32xf32>
    %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
    vector.store %hv, %h_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{HG}x32xf32>
  }}
  kernel.return
}}
"""


ROW_SCALE = r"""

// Per-row power-of-two scale (as g_row_scale) plus the scaled row as F16, the
// GEMM A operand: x16[r] = f16(x[r] * scale[r]).
kernel.def export("g_row_scale_f16") @g_row_scale_f16(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %k_arg: index, %x: buffer, %scales: buffer, %x16: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 2097152)] : index
  %k = index.assume %k_arg [range(%k_arg, 256, 65536), multiple_of(%k_arg, 256)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lane = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %zero_f = scalar.constant 0.0 : f32
  // vector<4> steps (k is a multiple of 256): each step of a scalar loop waits for its load (and in pass 2
  // for the previous step's store), so 4x fewer steps is ~4x less exposed latency.
  %c4 = index.constant 4 : index
  %k4 = index.div %k, %c4 : index
  %x4_view = buffer.view %x[%zero] : buffer -> view<[%rows]x[%k4]x4xf32>
  %h4_view = buffer.view %x16[%zero] : buffer -> view<[%rows]x[%k4]x4xf16>
  %local = scf.for %c = [%lane to %k4 step %c256](%m = %zero_f : f32) -> (f32) {
    %bc = index.assume %c [lt(%c, %k4)] : index
    %v = vector.load %x4_view[%row, %bc, %c0] : view<[%rows]x[%k4]x4xf32> -> vector<4xf32>
    %a = vector.absf %v : vector<4xf32>
    %n = vector.reduce<maxnumf> %a, %m : vector<4xf32>, f32
    scf.yield %n : f32
  }
  %maximum = kernel.workgroup.reduce<maxnumf> %local : f32
  %bits = scalar.bitcast %maximum : f32 to i32
  %c23 = scalar.constant 23 : i32
  %c255 = scalar.constant 255 : i32
  %shifted = scalar.shrui %bits, %c23 : i32
  %biased = scalar.andi %shifted, %c255 : i32
  %c127 = scalar.constant 127 : i32
  %c13 = scalar.constant 13 : i32
  %c0_i32 = scalar.constant 0 : i32
  %c100 = scalar.constant 100 : i32
  %unbiased = scalar.subi %biased, %c127 : i32
  %raw_e = scalar.subi %unbiased, %c13 : i32
  %positive = scalar.maxsi %raw_e, %c0_i32 : i32
  %e = scalar.minsi %positive, %c100 : i32
  %scale_exp = scalar.subi %c127, %e : i32
  %inverse_exp = scalar.addi %c127, %e : i32
  %scale_bits = scalar.shli %scale_exp, %c23 : i32
  %inverse_bits = scalar.shli %inverse_exp, %c23 : i32
  %scale = scalar.bitcast %scale_bits : i32 to f32
  %inverse = scalar.bitcast %inverse_bits : i32 to f32
  %scale4 = vector.splat %scale : vector<4xf32>
  scf.for %c = [%lane to %k4 step %c256] {
    %bc = index.assume %c [lt(%c, %k4)] : index
    %v = vector.load %x4_view[%row, %bc, %c0] : view<[%rows]x[%k4]x4xf32> -> vector<4xf32>
    %sv = vector.mulf %v, %scale4 : vector<4xf32>
    %hv = vector.fptrunc %sv : vector<4xf32> to vector<4xf16>
    vector.store %hv, %h4_view[%row, %bc, %c0] : vector<4xf16>, view<[%rows]x[%k4]x4xf16>
  }
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {
    %s_view = buffer.view %scales[%zero] : buffer -> view<[%rows]x2xf32>
    view.store %scale, %s_view[%row, %c0] : f32, view<[%rows]x2xf32>
    view.store %inverse, %s_view[%row, %c1] : f32, view<[%rows]x2xf32>
  }
  kernel.return
}
"""



# g_row_scale_f16_live: g_row_scale_f16 for the epoch's token rows, given %info. A padding row (info live = 0)
# gets scale 0 and zero f16 values without reading its x row, and the prefill GEMMs skip a row tile whose
# scales are all 0 (gen_gemm GEMM_SKIP_PADDING). An epoch is padded up to its power-of-two shape (a 1026-token
# prompt at prefill chunk 4096 runs as a 2048-token epoch), so this sizes the GEMM work by the live tokens.
ROW_SCALE_LIVE = (ROW_SCALE
    .replace('export("g_row_scale_f16") @g_row_scale_f16(', 'export("g_row_scale_f16_live") @g_row_scale_f16_live(')
    .replace("launch(%rows_arg: index, %k_arg: index, %x: buffer,", "launch(%rows_arg: index, %info: buffer, %k_arg: index, %x: buffer,")
    .replace("  %x4_view = buffer.view %x[%zero] : buffer -> view<[%rows]x[%k4]x4xf32>\n", """  %x4_view = buffer.view %x[%zero] : buffer -> view<[%rows]x[%k4]x4xf32>
  %live_view = buffer.view %info[%zero] : buffer -> view<[%rows]x4xi32>
  %live_word = view.load %live_view[%row, 2] : view<[%rows]x4xi32> -> i32
  %dead_zero = scalar.constant 0 : i32
  %row_live = scalar.cmpi ne, %live_word, %dead_zero : i32
  %zero4 = vector.splat %zero_f : vector<4xf32>
""")
    .replace("    %v = vector.load %x4_view[%row, %bc, %c0] : view<[%rows]x[%k4]x4xf32> -> vector<4xf32>\n    %a = vector.absf %v : vector<4xf32>",
             "    %v_raw = vector.load %x4_view[%row, %bc, %c0] : view<[%rows]x[%k4]x4xf32> -> vector<4xf32>\n    %v = scf.select %row_live, %v_raw, %zero4 : vector<4xf32>\n    %a = vector.absf %v : vector<4xf32>")
    .replace("  %scale = scalar.bitcast %scale_bits : i32 to f32\n  %inverse = scalar.bitcast %inverse_bits : i32 to f32\n",
             "  %scale_l = scalar.bitcast %scale_bits : i32 to f32\n  %inverse_l = scalar.bitcast %inverse_bits : i32 to f32\n"
             "  %scale = scf.select %row_live, %scale_l, %zero_f : f32\n  %inverse = scf.select %row_live, %inverse_l, %zero_f : f32\n")
    .replace("    %v = vector.load %x4_view[%row, %bc, %c0] : view<[%rows]x[%k4]x4xf32> -> vector<4xf32>\n    %sv = vector.mulf %v, %scale4 : vector<4xf32>",
             "    %v_raw2 = vector.load %x4_view[%row, %bc, %c0] : view<[%rows]x[%k4]x4xf32> -> vector<4xf32>\n    %v = scf.select %row_live, %v_raw2, %zero4 : vector<4xf32>\n    %sv = vector.mulf %v, %scale4 : vector<4xf32>"))
assert ROW_SCALE_LIVE.count("%row_live") == 5, ROW_SCALE_LIVE.count("%row_live")


def live_row_scale(program):
    """In @llm_advance (prefill; the drafting programs keep g_row_scale_f16: their draft-block rows are not live but
    are computed), the epoch's token-row scales (g_row_scale_f16[%t]) take %info, so padding rows get scale 0."""
    import re as _re
    parts = _re.split(r"(?m)^(?=command\.def )", program)
    for n, p in enumerate(parts):
        if p.startswith("command.def public @llm_advance("):
            parts[n] = _re.sub(r"kernel\.launch @g_row_scale_f16\[%t\]\(%t, (.*?)\) : \[index\]\(index, index, buffer, buffer, buffer\)",
                               r"kernel.launch @g_row_scale_f16_live[%t](%t, %info, \1) : [index](index, buffer, index, buffer, buffer, buffer)", p)
    return "".join(parts)

# Live-row skip (prefill padding). An epoch runs at its power-of-two shape, so a 1026-token prompt at prefill chunk
# 4096 is a 2048-row epoch, half padding. live_row_scale already gives padding rows scale 0 (the prefill GEMMs skip
# their tiles); live_row_skip makes the per-row kernels free on them too. Every kernel launched over the epoch's rows
# ([%t], one workgroup per token row: `%r = kernel.workgroup.id<x>` then `index.assume %r [lt(%r, %tokens)]`) in a
# prefill branch of @llm_advance gets a `_lv` copy wrapped in `scf.if` row live (%info word 2 != 0); a padding row
# does nothing, except that a kernel with a `%scales` row-scale output still writes scale 0 for it. Rows are
# independent in these kernels, and nothing reads a padding row's results (attention keys are stored per live
# row, the MoE buckets and the head take live rows only). Launches shared with decode-shaped epochs become
# `scf.if %gemm { _lv } else { original }`. Not changed: attention (its own padding handling), g_token_info,
# g_embed, decode-shaped branches, and launches writing the epoch's interface buffers (%features, %outputs, ...).
import re  # noqa: E402
_TOKEN_ROW = re.compile(r"  %(\w+) = kernel\.workgroup\.id<x> : index\n  %(\w+) = index\.assume %\1 \[(?:range\(%\1, [^)]*\), )?lt\(%\1, %(\w+)\)\] : index\n")


def live_skip_kernel(text, name):
    m = _TOKEN_ROW.search(text)
    head, rest = text.split(" launch(", 1)
    params, body = rest.split(") {\n", 1)
    has_info = re.search(r"(^|, )%info: buffer", params) is not None
    info = "%info" if has_info else "%lv_info"
    if not has_info:
        params += ", %lv_info: buffer"
    assert body.count("kernel.return") == 1, name
    tok, rows = m.group(2), m.group(3)
    cut = body.index(m.group(0)) + len(m.group(0))
    guard = f"""  %lv_zero = index.constant 0 : offset
  %lv_view = buffer.view {info}[%lv_zero] : buffer -> view<[%{rows}]x4xi32>
  %lv_word = view.load %lv_view[%{tok}, 2] : view<[%{rows}]x4xi32> -> i32
  %lv_dead = scalar.constant 0 : i32
  %lv_live = scalar.cmpi ne, %lv_word, %lv_dead : i32
  scf.if %lv_live {{
"""
    els = ""
    if re.search(r"(^|, )%scales: buffer", params):
        els = f"""  }} else {{
    %lv_lane = kernel.workitem.id<x> : index
    %lv_c0 = index.constant 0 : index
    %lv_c1 = index.constant 1 : index
    %lv_first = index.cmp eq, %lv_lane, %lv_c0 : index
    scf.if %lv_first {{
      %lv_zf = scalar.constant 0.0 : f32
      %lv_s = buffer.view %scales[%lv_zero] : buffer -> view<[%{rows}]x2xf32>
      view.store %lv_zf, %lv_s[%{tok}, %lv_c0] : f32, view<[%{rows}]x2xf32>
      view.store %lv_zf, %lv_s[%{tok}, %lv_c1] : f32, view<[%{rows}]x2xf32>
    }}
"""
    end = body.rindex("  kernel.return\n}")
    body = body[:cut] + guard + body[cut:end] + els + "  }\n" + body[end:]
    head = head.replace(f'export("{name}") @{name}(', f'export("{name}_lv") @{name}_lv(')
    assert f"@{name}_lv(" in head, name
    return head + " launch(" + params + ") {\n" + body, has_info


def qsa_epoch(iplane0):
    """Once per pass of a program with QSA layers (after %info and the dense flash work lists exist): the first indexer plane,
    qsa_plan (qsa_info, the sparse lists, the WMMA tile list) and the QSA layers' dense flash work lists over qsa_info."""
    return (f"  %qsa_iplane0 = index.constant {iplane0} : index\n" + gen_qsa.epoch_launch(t="%t", info="%info") + "\n"
            "  %qsa_flash_tiles = buffer.alloca<global> align(256) %list_size : buffer\n"
            "  %qsa_fallback_list = buffer.alloca<global> align(256) %list_size : buffer\n"
            "  %qsa_fallback_count = buffer.alloca<global> align(256) %count_size : buffer\n"
            "  scf.if %gemm {\n"
            "    kernel.launch @g_attention_fallback_list[%t](%t, %qsa_info, %qsa_flash_tiles, %qsa_fallback_list, %qsa_fallback_count) : "
            "[index](index, buffer, buffer, buffer, buffer)\n  }\n")


def moe_hc_combine(text, cmd="@llm_advance"):
    """choice moe.prefill.hc_combine (MOE_HC_CMB=1): in `cmd`, a layer whose prefill (%gemm) MoE output feeds the next layer's
    live HC post kernel (g_hc_pp_post_inv_live_x16 / g_hc_pp_post_h16_live_x16) drops g_moe_combine_sorted16 and launches the
    _cmb post kernel (gen_hc.hc_pp cmb), which combines the f16 expert rows itself with the same arithmetic: the y row is
    written once by the shared expert and never re-read as a combined row. Returns (text, layers)."""
    a = text.index("command.def public " + cmd + "(")
    b = text.find("\ncommand.def ", a + 1)
    b = len(text) if b < 0 else b
    L = text[a:b].split("\n")
    cmb = re.compile(r"^ *kernel\.launch @g_moe_combine_sorted16\[%t\]\(%t, %max_rows, %ys_sorted, %pos, %wts, %sg, %y\) : ")
    post = re.compile(r"^( *)kernel\.launch @g_hc_pp_post_(inv|h16)_live_x16\[%t\]\(%t, %y, (.*)\) : \[index\]\((.*)\)$")
    extra_a, extra_t = ", %max_rows, %ys_sorted, %pos, %wts, %sg", ", index, buffer, buffer, buffer, buffer"
    n, i = 0, 0
    while i < len(L):
        if not cmb.match(L[i]):
            i += 1
            continue
        ci = len(L[i]) - len(L[i].lstrip())
        g = next(q for q in range(i - 1, -1, -1) if len(L[q]) - len(L[q].lstrip()) < ci)   # the enclosing block opener
        if L[g].strip() != "scf.if %gemm {":
            i += 1
            continue
        d, j = 0, g   # the end of this scf.if %gemm { ... } else { ... }
        while True:
            d += L[j].count("{") - L[j].count("}")
            if d == 0 and L[j].strip() == "}":
                break
            j += 1
        k = next(q for q in range(j + 1, len(L)) if re.search(r"%y\b", L[q]))
        m = post.match(L[k])
        if not (m and m.group(2) == "inv" and L[k + 1].strip() == "} else {" and post.match(L[k + 2])):
            i += 1
            continue
        m2 = post.match(L[k + 2])
        assert m2.group(2) == "h16"
        L[k] = f"{m.group(1)}kernel.launch @g_hc_pp_post_cmb_inv_live_x16[%t](%t, %y, {m.group(3)}{extra_a}) : [index]({m.group(4)}{extra_t})"
        ind = m2.group(1)
        L[k + 2] = (f"{ind}scf.if %gemm {{\n{ind}  kernel.launch @g_hc_pp_post_cmb_h16_live_x16[%t](%t, %y, {m2.group(3)}{extra_a}) : "
                    f"[index]({m2.group(4)}{extra_t})\n{ind}}} else {{\n{ind}  {L[k + 2].strip()}\n{ind}}}")
        del L[i]
        n += 1
    return text[:a] + "\n".join(L) + text[b:], n


def moe_route_a32():
    """choice moe.route.prefill_a32 (MOE_ROUTE_A32, opt-in, with moe.route.prefill_gemm, gfx11 program sets only): the prefill router
    GEMM as g_moe_route_gemm_a32 (gen_moe.route_gemm_a32: 32 tokens x 256 experts per workgroup) instead of g_moe_route_gemm_live;
    bit-identical logits, the same g_moe_topk_live."""
    import gen_gemm_rdna4 as _r4
    on = os.environ.get("MOE_ROUTE_A32", "0").lower() not in ("", "0", "false", "no", "off")
    return on and moe_route_gemm() and not _r4.enabled() and MOE["experts"] % 256 == 0 and H % 64 == 0 and not moe_route_fused()


def moe_route_fused():
    """choice moe.route.prefill_fused (MOE_ROUTE_FUSED, opt-in, with moe.route.prefill_gemm, gfx11 program sets only): the router GEMM
    and the per-token top-k as one launch, g_moe_route_topk_live (gen_moe.route_topk_live): 32 tokens x all experts per workgroup,
    the WMMA fragments built straight from the global rows, the logits tile in LDS, no %rt_lg. Bit-identical ids and weights."""
    import gen_gemm_rdna4 as _r4
    on = os.environ.get("MOE_ROUTE_FUSED", "0").lower() not in ("", "0", "false", "no", "off")
    return on and moe_route_gemm() and not _r4.enabled() and MOE["experts"] % 32 == 0


def moe_route_overlap(text, cmd="@llm_advance", routed=False):
    """choice moe.route.prefill_overlap (MOE_ROUTE_OVERLAP=1): in `cmd`, each MoE layer's prefill (%gemm) router + top-k launches run
    in command.concurrent with the shared expert (gate/up GEMM, down GEMM, shared gate), which reads the same h16 / h and writes
    disjoint buffers (routed=True, MOE_ROUTE_OVERLAP=2: the ws128 records and routed expert GEMMs join the router's serial
    chain). The decode (else) branch keeps the original sequence; kernels and numerics are unchanged. Returns (text, layers)."""
    a = text.index("command.def public " + cmd + "(")
    b = text.find("\ncommand.def ", a + 1)
    b = len(text) if b < 0 else b
    body = text[a:b].split("\n")
    route = re.compile(r"^ *kernel\.launch @g_moe_(route_topk_live|route_gemm_live\w*|route_gemm_a32|topk_live" + (r"|ws_records|wsgu_\w+|wsdn_\w+" if routed else "") + r")\[")
    out, i, n = [], 0, 0
    while i < len(body):
        m = re.match(r"^( *)%w_gsh_(\d+) = command\.parameter ", body[i])
        if not m:
            out.append(body[i]); i += 1; continue
        ind, L = m.group(1), m.group(2)
        j = next(k for k in range(i, len(body)) if body[k].startswith(f"{ind}%router_{L} = command.parameter "))
        g = next(k for k in range(j, len(body)) if body[k] == f"{ind}scf.if %gemm {{")
        r = g + 1
        while route.match(body[r]):
            r += 1
        rl = body[g + 1:r]
        if not rl:
            out.append(body[i]); i += 1; continue
        params = [x for x in body[i:j] if re.match(r"^ *%\w+ = command\.parameter ", x)] + body[j:g]
        shared = [x for x in body[i:j] if not re.match(r"^ *%\w+ = command\.parameter ", x)]
        deep = lambda xs, d: ["  " * d + x if x.strip() else x for x in xs]
        out += params + [f"{ind}scf.if %gemm {{", f"{ind}  command.concurrent {{", f"{ind}    command.serial {{"]
        out += deep(shared, 3) + [f"{ind}    }}", f"{ind}    command.serial {{"] + deep(rl, 2)
        out += [f"{ind}    }}", f"{ind}  }}", f"{ind}}} else {{"] + shared + [f"{ind}}}", body[g]]
        i, n = r, n + 1
    return text[:a] + "\n".join(out) + text[b:], n


def live_row_skip(text, prefill_conds=("%mm", "%gemm", "%big", "%huge"), skip_names=r"attention|qsa_attend|token_info|embed|g_hc_pp|g_hc_pt"):
    """`text`: the whole model.loom. Returns it with the per-row prefill launches of @llm_advance on `_lv` kernels."""
    defs = {}
    for d in re.split(r"(?m)^(?=kernel\.def )", text):
        m = re.match(r'kernel\.def export\("(\w+)"\)', d)
        if m and "  kernel.return\n}\n" in d:
            defs[m.group(1)] = d[:d.index("  kernel.return\n}\n") + len("  kernel.return\n}\n")]
    a = text.index("command.def public @llm_advance(")
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    new, out, stack = {}, [], []
    for line in text[a:b].split("\n"):
        s = line.strip()
        mi = re.match(r"scf\.if (%\w+) \{$", s)
        if mi:
            stack.append([mi.group(1), "then"])
        elif s == "} else {" and stack:
            stack[-1][1] = "else"
        elif s == "}" and stack:
            stack.pop()
        ml = re.match(r"(\s*)kernel\.launch @(\w+)\[%t\]\(%t(, .*)?\) : \[index\]\(index(, .*)?\)$", line)
        if (ml and ml.group(2) in defs and not re.search(skip_names, ml.group(2)) and _TOKEN_ROW.search(defs[ml.group(2)])
                and not any(c in prefill_conds and br == "else" for c, br in stack)
                and not re.search(r"%(features|outputs|tokens|metadata)\b", ml.group(3) or "")):
            ind, k, args, tys = ml.group(1), ml.group(2), ml.group(3) or "", ml.group(4) or ""
            if k not in new:
                new[k] = live_skip_kernel(defs[k], k)
            has_info = new[k][1]
            lv = f"{ind}kernel.launch @{k}_lv[%t](%t{args}{'' if has_info else ', %info'}) : [index](index{tys}{'' if has_info else ', buffer'})"
            if any(c in prefill_conds and br == "then" for c, br in stack):
                out.append(lv)
            else:
                out += [f"{ind}scf.if %gemm {{", "  " + lv, f"{ind}}} else {{", "  " + line, f"{ind}}}"]
            continue
        out.append(line)
    return text[:a] + "\n".join(out) + text[b:] + "".join("\n" + t for t, _ in new.values())

# g_post_add_norm_rs[_live]: g_post_add_norm followed by g_row_scale_f16[_live] of its output row in one kernel
# (prefill: the post-attention / post-FFN residual add, the next norm and the next GEMM's f16 operand). Each lane
# already holds its 32 normalized values, so the row's max |h| is one more workgroup reduce: no second launch and
# no re-read of h (twice) from memory. Same values as the two kernels (h f32 is still written: the 4-token matvecs
# and the decode-shaped paths read it). Derived from NORMS' g_post_add_norm and ROW_SCALE's exponent code, so a
# kit's POST_NORM / eps settings carry over.
def post_add_norm_rs(live, noh=False):
    a = NORMS.index('kernel.def export("g_post_add_norm")')
    t = NORMS[a:]
    t = t[:t.index("\n}\n") + 3]
    name = ("g_post_add_norm_rs_live" if live else "g_post_add_norm_rs") + ("_noh" if noh else "")
    t = t.replace('export("g_post_add_norm") @g_post_add_norm(', f'export("{name}") @{name}(')
    t = t.replace("launch(%tokens_arg: index, %y: buffer,", "launch(%tokens_arg: index, " + ("%info: buffer, " if live else "") + "%y: buffer,")
    t = t.replace("%w_next: buffer, %h: buffer)", "%w_next: buffer, %h: buffer, %scales: buffer, %h16: buffer)")
    old_tail = t[t.rindex("  scf.if %active {"):]
    assert "vector.store %hv, %h_view" in old_tail and old_tail.rstrip().endswith("kernel.return\n}"), old_tail
    body = old_tail[:old_tail.index("  }\n  kernel.return")]
    if noh:   # POST_NORM_NOH: no reader of this norm's f32 row in the GEMM branch (the FFN GEMMs read h16): do not store it
        body = body.replace("    vector.store %hv, %h_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{HG}x32xf32>\n".replace("{HG}", str(HG)), "")
        assert "vector.store %hv, %h_view" not in body
    body = body.replace("  scf.if %active {", "  %hfin = scf.if %active -> (vector<32xf32>) {", 1) + "    scf.yield %hv : vector<32xf32>\n  } else {\n    scf.yield %zero32 : vector<32xf32>\n  }\n"
    rs = ROW_SCALE
    expo = rs[rs.index("  %bits = scalar.bitcast %maximum"):rs.index("  %scale4 = vector.splat")]
    live_code = ""
    if live:
        live_code = """  %live_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live_word = view.load %live_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %dead_zero = scalar.constant 0 : i32
  %row_live = scalar.cmpi ne, %live_word, %dead_zero : i32
"""
        expo = expo.replace("  %scale = scalar.bitcast %scale_bits : i32 to f32\n  %inverse = scalar.bitcast %inverse_bits : i32 to f32\n",
                            "  %scale_l = scalar.bitcast %scale_bits : i32 to f32\n  %inverse_l = scalar.bitcast %inverse_bits : i32 to f32\n"
                            "  %scale = scf.select %row_live, %scale_l, %zero_f : f32\n  %inverse = scf.select %row_live, %inverse_l, %zero_f : f32\n")
        assert "%scale_l" in expo
    hval = "%hfin"
    if live:
        live_code += "  %hsel = scf.select %row_live, %hfin, %zero32 : vector<32xf32>\n"
        hval = "%hsel"
    new_tail = body + live_code + f"""  %habs = vector.absf {hval} : vector<32xf32>
  %hlocal = vector.reduce<maxnumf> %habs, %zero_f : vector<32xf32>, f32
  %maximum = kernel.workgroup.reduce<maxnumf> %hlocal : f32
""" + expo + f"""  %scale32 = vector.splat %scale : vector<32xf32>
  scf.if %active {{
    %bl16 = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %hsv = vector.mulf {hval}, %scale32 : vector<32xf32>
    %h16v = vector.fptrunc %hsv : vector<32xf32> to vector<32xf16>
    %h16_view = buffer.view %h16[%zero] : buffer -> view<[%tokens]x{HG}x32xf16>
    vector.store %h16v, %h16_view[%token, %bl16, %c0] : vector<32xf16>, view<[%tokens]x{HG}x32xf16>
  }}
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    %c1s = index.constant 1 : index
    %s_view = buffer.view %scales[%zero] : buffer -> view<[%tokens]x2xf32>
    view.store %scale, %s_view[%token, %c0] : f32, view<[%tokens]x2xf32>
    view.store %inverse, %s_view[%token, %c1s] : f32, view<[%tokens]x2xf32>
  }}
  kernel.return
}}
"""
    return "\n" + t[:t.rindex("  scf.if %active {")] + new_tail


def fuse_post_add_row_scale(program):
    """g_post_add_norm immediately followed (an optional `// ---- layer` comment between) by a row-scale launch of
    its output (`scf.if C { g_row_scale_f16[_live](same rows, H wide, %h ...) } [else { ... }]`) becomes
    `scf.if C { g_post_add_norm_rs[_live] } else { g_post_add_norm; ... }`. Returns (program, used kernel texts)."""
    import re as _re
    pat = _re.compile(
        r"(?P<ind>[ ]*)kernel\.launch @g_post_add_norm\[(?P<n>%\w+)\]\((?P=n), (?P<args>%\w+, %\w+, %\w+, %\w+), (?P<h>%\w+)\) : \[index\]\(index, (?P<ty>buffer, view<\d+xf32>, buffer, view<\d+xf32>), buffer\)\n"
        r"(?P<cmt>(?:[ ]*//[^\n]*\n)?)"
        r"(?P<ind2>[ ]*)scf\.if (?P<c>%\w+) \{\n"
        r"[ ]*kernel\.launch @g_row_scale_f16(?P<live>_live)?\[(?P=n)\]\((?P=n), (?P<info>%info, )?%nH, (?P=h), (?P<s>%\w+), (?P<h16>%\w+)\) : \[index\]\([^\n]*\)\n"
        r"(?P=ind2)\}(?P<els> else \{\n(?P<eb>(?:[^\n]*\n)*?)(?P=ind2)\})?\n")
    used = set()
    from gen_mxfp4s import f8_enabled as _f8_on   # the gfx12 fp8 prefill path matches the unfused producers (gen_mxfp4s._PRODUCER): keep them
    NOH = os.environ.get("POST_NORM_NOH", "1") == "1" and not MOE and not _f8_on()
    def rep(m):
        live = bool(m.group("live"))
        noh = bool(NOH and live and m.group("args").split(", ")[3].startswith("%ffn_norm_"))   # the post-attention norm: only the FFN GEMMs follow
        used.add((live, noh))
        i2 = m.group("ind2")
        name = ("g_post_add_norm_rs_live" if live else "g_post_add_norm_rs") + ("_noh" if noh else "")
        orig = f"{i2}  kernel.launch @g_post_add_norm[{m.group('n')}]({m.group('n')}, {m.group('args')}, {m.group('h')}) : [index](index, {m.group('ty')}, buffer)\n"
        fused = (f"{i2}  kernel.launch @{name}[{m.group('n')}]({m.group('n')}, {'%info, ' if live else ''}{m.group('args')}, {m.group('h')}, {m.group('s')}, {m.group('h16')})"
                 f" : [index](index, {'buffer, ' if live else ''}{m.group('ty')}, buffer, buffer, buffer)\n")
        return (m.group("cmt") + f"{i2}scf.if {m.group('c')} {{\n" + fused + f"{i2}}} else {{\n" + orig
                + (m.group("eb") or "") + f"{i2}}}\n")
    program = pat.sub(rep, program)
    return program, "".join(post_add_norm_rs(lv, noh) for lv, noh in sorted(used))


def noh_dead_h(text):
    """POST_NORM_NOH_ALL (choice prefill.fuse.post_norm_noh_all): in @llm_advance, a g_post_add_norm_rs_live_lv launch whose f32 h row no
    GEMM-epoch (t >= 64) launch reads before the next norm rewrites %h runs, in GEMM epochs, as the _noh_lv kernel (no f32 h store; same
    h16 + scales). A reader is any launch with %h as an operand that is not inside `scf.if %single {`, `scf.if %ab_ngemm {` or the else
    branch of `scf.if %mm` / `scf.if %gemm` (gen_gdn_ab moves the alpha / beta matvecs of GEMM epochs onto %h16, which frees the
    input norm of every GDN layer; attention layers read only %h16 there). Returns (text, launches rewritten)."""
    if 'export("g_post_add_norm_rs_live_noh_lv")' not in text:
        return text, 0
    a = text.index("command.def public @llm_advance(")
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    lines = text[a:b].split("\n")
    norm = re.compile(r"(\s*)kernel\.launch @g_post_add_norm\w*\[")
    target = re.compile(r"(?P<ind>\s*)kernel\.launch @g_post_add_norm_rs_live_lv\[%t\]\((?P<args>[^)]*)\) : \[index\]\((?P<ty>[^)]*)\)$")
    hread = re.compile(r"kernel\.launch @\w+\[[^\]]*\]\([^)]*(?:\(|, )%h(?:,|\))")
    ctx, stack = [], []
    for line in lines:
        s_ = line.strip()
        mi = re.match(r"scf\.if (%\w+) \{$", s_)
        if mi:
            stack.append([mi.group(1), "then"])
        elif s_ == "} else {" and stack:
            stack[-1][1] = "else"
        elif s_ == "}" and stack:
            stack.pop()
        safe = any((c in ("%single", "%ab_ngemm") and br == "then") or (c in ("%mm", "%gemm") and br == "else") for c, br in stack)
        ctx.append(safe)
    n, out = 0, []
    for i, line in enumerate(lines):
        m = target.match(line)
        if m:
            dead = True
            for j in range(i + 1, len(lines)):
                if norm.match(lines[j]) and not ctx[j] and "%h" in lines[j]:
                    break   # the next GEMM-epoch norm rewrites %h
                if hread.search(lines[j]) and not ctx[j] and not norm.match(lines[j]):
                    dead = False
                    break
            if dead:
                ind = m.group("ind")
                out += [f"{ind}scf.if %gemm {{",
                        f"{ind}  kernel.launch @g_post_add_norm_rs_live_noh_lv[%t]({m.group('args')}) : [index]({m.group('ty')})",
                        f"{ind}}} else {{", "  " + line, f"{ind}}}"]
                n += 1
                continue
        out.append(line)
    return text[:a] + "\n".join(out) + text[b:], n


def prune_gemm(text):
    """GEMM_PRUNE (choice prefill.gemm.prune): drop g_gemm_* kernel definitions nothing launches or calls (and the gfx12 twin of each,
    `<name>_rdna4`): a program rewrite (f16o swiglu, qg split, residual epilogue) leaves the kernel it replaced in the library.
    Keeps the library under hrx-loom's 16-bit encoding value ids (dual_target.encodings_first) when a format mix adds kernels.
    Returns (text, pruned names)."""
    parts = re.split(r"(?m)^(?=kernel\.def |func\.def |template\.|command\.def )", text)
    defs = {}
    for i, p in enumerate(parts):
        m = re.match(r"kernel\.def (?:target\(@\w+\) )?(?:export\(\"[^\"]+\"\) )?@(g_gemm_\w+)\(", p)
        if m:
            defs[m.group(1)] = i
    fam = {}   # base name -> its definitions (the kernel and its gfx12 twin)
    for name, i in defs.items():
        fam.setdefault(name[:-len("_rdna4")] if name.endswith("_rdna4") else name, []).append(i)
    ref = re.compile(r"@(g_gemm_\w+?)(?:_rdna4)?[\[(]")
    used = set()
    for i, p in enumerate(parts):   # references outside a kernel's own definitions
        for m in ref.finditer(p):
            if i not in fam.get(m.group(1), ()):
                used.add(m.group(1))
    drop = {i for base, ix in fam.items() if base not in used for i in ix}
    pruned = sorted(n for n, i in defs.items() if i in drop)
    return "".join(p for i, p in enumerate(parts) if i not in drop), pruned


def gemm_shape_prof(text):
    """GEMM_SHAPE_PROF (choice prefill.gemm.shape_prof, experiment): every 256-row GEMM launch gets a renamed copy of its kernel
    (and of the gfx12 twin) per output-width / K symbol pair, `<K>_s<n>_<k>`, so a HAL profile reports the GEMM time per shape.
    The code of every copy is the kernel's. Returns (text, copies)."""
    parts = re.split(r"(?m)^(?=kernel\.def |func\.def |template\.|command\.def )", text)
    defs = {}
    for i, p in enumerate(parts):
        m = re.match(r"kernel\.def (?:target\(@\w+\) )?(?:export\(\"[^\"]+\"\) )?@(g_gemm_\w+_m256\w*)\(", p)
        if m:
            defs[m.group(1)] = i
    copies = {}
    def sub(m):
        name, args = m.group(1), [a.strip() for a in m.group(3).split(",")]
        if name not in defs or len(args) < 3:
            return m.group(0)
        new = f"{name}_s{args[2].lstrip('%').lower()}_{args[1].lstrip('%').lower()}"
        copies[new] = name
        return f"kernel.launch @{new}[{m.group(2)}]({m.group(3)})"
    text = re.sub(r"kernel\.launch @(g_gemm_\w+_m256\w*)\[([^\]]*)\]\(([^)]*)\)", sub, "".join(parts))
    extra = []
    for new, old in sorted(copies.items()):
        for src, dst in ((old, new), (old + "_rdna4", new + "_rdna4")):
            if src in defs:
                extra.append(re.sub(re.escape(src) + r"(?![A-Za-z0-9_])", dst, parts[defs[src]]))
    first = text.index("command.def ")
    first = text.rfind("\n", 0, first) + 1
    return text[:first] + "".join(extra) + "\n" + text[first:], sorted(copies)


def _order_text(t, mode):
    """A 256-row GEMM kernel text with its workgroup order replaced: 'rf' = row tiles fastest (grid x = row tiles), 'sG' = groups of
    G output tiles each walking every row tile (gen_gemm._swizzle_text), on either grid form (prefill.gemm.n_fastest on or off)."""
    from gen_gemm import _swizzle_text
    nf = "workgroups(%out_tiles, %row_tiles, %c1)" in t
    ids_nf = "  %row_group_id = kernel.workgroup.id<y> : index\n  %out_group_id = kernel.workgroup.id<x> : index"
    ids_rf = "  %row_group_id = kernel.workgroup.id<x> : index\n  %out_group_id = kernel.workgroup.id<y> : index"
    ids = ids_nf if nf else ids_rf
    assert t.count(ids) == 1, "plain workgroup ids expected (no prefill.gemm.m256_swz)"
    if mode == "rf":
        if nf:
            t = t.replace("workgroups(%out_tiles, %row_tiles, %c1)", "workgroups(%row_tiles, %out_tiles, %c1)").replace(ids_nf, ids_rf)
        return t
    g = int(mode[1:])
    a = t.index(ids)
    b = t.index("\n", t.index("  %out_group = index.assume ", a)) + 1
    sw = _swizzle_text(g)
    if nf:
        sw = sw.replace("  %swz_lin = index.madd %wg_y, %row_tile_count, %wg_x : index", "  %swz_lin = index.madd %wg_y, %out_tile_count, %wg_x : index")
    return t[:a] + sw + "\n" + t[b:]


def gemm_order(text, spec):
    """GEMM_M256_ORDER (choice prefill.gemm.m256_order): 'N:mode,...' = the 256-row GEMM launches of output width N take a copy of
    their kernel, `<K>_o<mode>`, with another workgroup order (_order_text). Same arithmetic per tile. Returns (text, copies)."""
    want = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        n, mode = item.split(":")
        assert re.fullmatch(r"rf|s\d+", mode), item
        want[int(n)] = mode
    parts = re.split(r"(?m)^(?=kernel\.def |func\.def |template\.|command\.def )", text)
    defs = {}
    for i, p in enumerate(parts):
        m = re.match(r"kernel\.def (?:target\(@\w+\) )?(?:export\(\"[^\"]+\"\) )?@(g_gemm_\w+_m256\w*)\(", p)
        if m:
            defs[m.group(1)] = i
    copies = {}
    fmts = [f for f in os.environ.get("GEMM_M256_ORDER_FMTS", "").split(",") if f]   # choice prefill.gemm.m256_order_fmts ('' = every format)
    def sub(m):
        name, args = m.group(1), [a.strip() for a in m.group(3).split(",")]
        nv = NVAL.get(args[2]) if len(args) > 2 else None
        if name not in defs or nv not in want or (fmts and not any(name.startswith(f"g_gemm_{f}_") for f in fmts)):
            return m.group(0)
        new = f"{name}_o{want[nv]}"
        copies[new] = (name, want[nv])
        return f"kernel.launch @{new}[{m.group(2)}]({m.group(3)})"
    text = re.sub(r"kernel\.launch @(g_gemm_\w+_m256\w*)\[([^\]]*)\]\(([^)]*)\)", sub, "".join(parts))
    extra = []
    for new, (old, mode) in sorted(copies.items()):
        for src, dst in ((old, new), (old + "_rdna4", new + "_rdna4")):
            if src in defs:
                extra.append(_order_text(re.sub(re.escape(src) + r"(?![A-Za-z0-9_])", dst, parts[defs[src]]), mode))
    first = text.index("command.def ")
    first = text.rfind("\n", 0, first) + 1
    return text[:first] + "".join(extra) + "\n" + text[first:], sorted(copies)


_CAT2_LAUNCH = re.compile(r"(?m)^(?P<ind> *)kernel\.launch @g_gemm_(?P<f>\w+?)_store_m256\[%tp, (?P<n>%\w+)\]\(%tp, (?P<k>%\w+), (?P=n), (?P<x>%\w+), "
                          r"(?P<s>%\w+), (?P<w>%\w+), (?P<y>%\w+)\) : \[index, index\]\(index, index, index, buffer, buffer, (?P<wt>view<\d+xi8>), buffer\)\n")
_CAT2_GUARD = ["scf.if %mm {", "scf.if %big {", "scf.if %huge {"]
_CAT2_BETWEEN = re.compile(r"^\s*(?:\}|\} else \{|scf\.if %\w+ \{|%\w+ = index\.constant \d+ : index|kernel\.launch @g_(?:gemm|mv)_\w+\[.*)$")


def gemm_cat2_on():
    """GEMM_CAT2 (choice prefill.gemm.cat2): see gemm_cat2."""
    return os.environ.get("GEMM_CAT2", "0").strip().lower() not in ("", "0", "false", "no", "off")


def gemm_cat2(text):
    """GEMM_CAT2 (choice prefill.gemm.cat2) program rewrite of @llm_advance: two consecutive 256-row store GEMMs of the same activations
    (the GDN qkv | z, attention k | v), each the `scf.if %huge` leaf of its own `%mm / %big / %huge` block and only GEMM / matvec leaves of
    the other epoch shapes between them, run as one `<K>_cat2` launch (gen_gemm.cat2) at the first; the second leaf is left empty. The
    128/64-row leaves and the matvecs are unchanged. Returns (text, pairs)."""
    import gen_gemm
    a = text.index("command.def public @llm_advance(")
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    body = text[a:b]

    def guarded(m):
        before = body[:m.start()].split("\n")[-4:-1]
        return [l.strip() for l in before] == _CAT2_GUARD
    ms = [m for m in _CAT2_LAUNCH.finditer(body) if guarded(m)]
    out, pos, n, used, i = [], 0, 0, set(), 0
    while i + 1 < len(ms):
        p, q = ms[i], ms[i + 1]
        mid = body[p.end():q.start()].split("\n")[:-1]
        if (p.group("f") != q.group("f") or p.group("k") != q.group("k") or (p.group("x"), p.group("s")) != (q.group("x"), q.group("s"))
                or "_m256" in body[p.end():q.start()] or not all(_CAT2_BETWEEN.match(l) for l in mid)):
            i += 1
            continue
        n1, n2 = NVAL[p.group("n")], NVAL[q.group("n")]
        assert n1 % 128 == 0 and n2 % 128 == 0, (n1, n2)
        sym = f"%ncat2_{n}"
        NVAL[sym] = n1 + n2   # gemm_order sees the combined width
        ind = p.group("ind")
        out.append(body[pos:p.start()]
                   + f"{ind}{sym} = index.constant {n1 + n2} : index\n"
                   + f"{ind}kernel.launch @g_gemm_{p.group('f')}_store_m256_cat2[%tp, {sym}](%tp, {p.group('k')}, {sym}, {p.group('x')}, {p.group('s')}, "
                     f"{p.group('w')}, {p.group('y')}, {q.group('w')}, {q.group('y')}, {p.group('n')}) : [index, index](index, index, index, buffer, buffer, "
                     f"{p.group('wt')}, buffer, {q.group('wt')}, buffer, index)\n"
                   + body[p.end():q.start()])
        pos = q.end()
        used.add(p.group("f"))
        n += 1
        i += 2
    if not n:
        return text, 0
    body = "".join(out) + body[pos:]
    text = text[:a] + body + text[b:]
    parts = re.split(r"(?m)^(?=kernel\.def |func\.def |template\.|command\.def )", text)
    kern = []
    for f in sorted(used):
        for nm in (f"g_gemm_{f}_store_m256", f"g_gemm_{f}_store_m256_rdna4"):
            src = [p for p in parts if re.match(r"kernel\.def (?:target\(@\w+\) )?export\(\"" + nm + r"\"\)", p)]
            assert len(src) <= 1, nm
            assert src or nm.endswith("_rdna4"), f"gemm_cat2: no {nm} kernel"
            if src:
                kern.append(gen_gemm.cat2(src[0].rstrip("\n") + "\n") + "\n")
    first = text.index("command.def ")
    first = text.rfind("\n", 0, first) + 1
    return text[:first] + "".join(kern) + text[first:], n


def qg_split_on():
    """QG_SPLIT (choice prefill.fuse.qg_split): fused query+gate projections (attn_gate fused_q) store q and gate straight from the 256-row GEMM's
    epilogue (gen_gemm.qg_split) in whole 256-row epochs; g_split_qgate runs only in the other GEMM epochs."""
    # the 128-column output tiles of the q GEMM must not straddle a head's query/gate halves: head_dim a multiple of 128
    return FUSED_Q and D % 128 == 0 and os.environ.get("QG_SPLIT", "0").strip().lower() not in ("", "0", "false", "no", "off")


def qg_split(text):
    """QG_SPLIT program rewrite of @llm_advance. Returns (text, layers)."""
    a = text.index("command.def public @llm_advance(")
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    body = text[a:b]
    body, n1 = re.subn(r"(?m)^(?P<ind>\s*)kernel\.launch @g_gemm_(?P<f>\w+?)_store_m256\[(?P<g>[^\]]*)\]\((?P<args>.*), %qg\) : (?P<ty>.*), buffer\)$",
                       lambda m: f"{m.group('ind')}kernel.launch @g_gemm_{m.group('f')}_store_m256_qgs[{m.group('g')}]({m.group('args')}, %q, %gate) : {m.group('ty')}, buffer, buffer)", body)
    # wrap the split of each layer whose q GEMM got the epilogue split; a layer whose q weight has no m256 kernel (a format
    # without one, e.g. unsloth UD's iq4_xs q projections) keeps its unconditional split
    split = re.compile(r"(?m)^  scf\.if %gemm \{\n\s*kernel\.launch @g_split_qgate(?:_lv)?\[[^\n]*\n  \} else \{\n[^\n]*\n  \}\n")
    parts, pos, n2 = [], 0, 0
    for m in split.finditer(body):
        layer = body[pos:m.start()]   # since the previous layer's split: this layer's q GEMM launches
        parts.append(layer)
        if "_m256_qgs[" in layer:
            parts.append("  scf.if %qgs_nhuge {\n" + "\n".join("  " + l for l in m.group(0).rstrip("\n").split("\n")) + "\n  }\n")
            n2 += 1
        else:
            parts.append(m.group(0))
        pos = m.end()
    body = "".join(parts) + body[pos:]
    assert n1 == n2, (n1, n2)
    assert all("g_split_qgate" in l for l in body.split("\n") if "%qg, " in l and "kernel.launch" in l), "qg_split: another %qg reader"
    if not n1:
        return text, 0
    anchor = re.search(r"(?m)^  %huge = scalar\.andi [^\n]*\n", body)
    body = (body[:anchor.end()] + "  %qgs_t = index.cmp eq, %c0, %c0 : index\n  %qgs_f = index.cmp ne, %c0, %c0 : index\n"
            "  %qgs_nhuge = scf.select %huge, %qgs_f, %qgs_t : i1\n" + body[anchor.end():])
    return text[:a] + body + text[b:], n1


def resid_epi_on():
    """RESID_EPI (choice prefill.fuse.resid_epi): the residual add of whole 256-row epochs in the output GEMM's epilogue (see resid_epi)."""
    return (os.environ.get("RESID_EPI", "0").strip().lower() not in ("", "0", "false", "no", "off")) and not POST_NORM and not MOE and not RES_SCALE


def add_norm_rs(noh):
    """g_add_norm_rs_live[_noh]_lv: g_post_add_norm_rs_live[_noh]_lv for a residual row the output GEMM already added (RESID_EPI): x is read
    (not y + x) and not stored; h16 + scales (+ the f32 h unless noh) as before. Same launch signature (the y operand is unused)."""
    t = post_add_norm_rs(True, noh)
    old = f"g_post_add_norm_rs_live{'_noh' if noh else ''}"
    name = f"g_add_norm_rs_live{'_noh' if noh else ''}"
    t = t.replace(f'export("{old}") @{old}(', f'export("{name}") @{name}(')
    t, n1 = re.subn(r"    %a = vector\.load %y_view\[%token, %bl, %c0\] : [^\n]*\n", "    %a = vector.addf %zero32, %zero32 : vector<32xf32>\n", t)
    t, n2 = re.subn(r"    vector\.store %sum, %x_view\[%token, %bl, %c0\] : [^\n]*\n", "", t)
    assert n1 == 1 and n2 == 1, (n1, n2)
    body, _ = live_skip_kernel(t.lstrip("\n"), name)
    return "\n" + body


def resid_epi(text):
    """RESID_EPI, @llm_advance after live_row_skip / noh_dead_h: each output GEMM whose result %y only feeds the next
    g_post_add_norm_rs_live[_noh]_lv (attention o, ssm_out, ffn down) accumulates into the residual stream %x in its 256-row kernel
    (`g_gemm_<fmt>_acc_m256`, x += acc * inverse: the same f32 sum the norm did), and the norm block becomes
    `scf.if %huge { g_add_norm_rs_live[_noh]_lv (reads x only) } else { <old block> }`. Other epoch shapes are unchanged.
    Returns (text, pairs rewritten, formats needing acc_m256)."""
    a = text.index("command.def public @llm_advance(")
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    lines = text[a:b].split("\n")
    gemm = re.compile(r"^(?P<ind>\s*)kernel\.launch @g_gemm_(?P<fmt>\w+?)_store_m256\[(?P<g>[^\]]*)\]\((?P<args>.*), %y\) : (?P<ty>.*)$")
    normre = re.compile(r"^\s*kernel\.launch @g_post_add_norm_rs_live(?P<noh>_noh)?_lv\[%t\]\((?P<args>%t, %info, %y, [^)]*)\) : (?P<ty>.*)$")
    n, fmts, i = 0, set(), 0

    def block_end(k):   # the line closing the block opened at line K (by braces: a misindented "} else {" is still an else)
        depth = 0
        for e in range(k, len(lines)):
            t = lines[e].strip()
            if t.startswith("}") and not t.endswith("{"):
                depth -= 1
            elif t.endswith("{") and not t.startswith("}"):
                depth += 1
            if depth == 0:
                return e
        raise AssertionError(f"resid_epi: unclosed block at {lines[k]!r}")

    while i < len(lines):
        g = gemm.match(lines[i])
        if not g:
            i += 1
            continue
        # the norm must be the next block after the GEMM's top-level block (only %y-free plain lines and comments between): a GEMM whose %y
        # feeds anything else first (a drafter-tapped layer's g_post_add_norm_lv under %gemm) keeps its store
        s0 = max(k for k in range(i + 1) if re.match(r"^  \S", lines[k]))
        j = block_end(s0) + 1 if lines[s0].endswith("{") else s0 + 1
        while j < len(lines) and re.match(r"^  \S", lines[j]) and not lines[j].endswith("{") and "%y" not in lines[j]:
            j += 1
        if j >= len(lines) or lines[j] != "  scf.if %mm {":
            i = j
            continue
        e = block_end(j)
        blk = lines[j:e + 1]
        ms = [m for m in (normre.match(l) for l in blk) if m]
        if not ms:
            i = j
            continue
        gemm_ms = [m for m in ms if m.group("noh")] if len(ms) > 1 else ms   # the noh_dead_h form: GEMM epochs take the noh launch
        m = gemm_ms[0]
        noh = bool(m.group("noh"))
        fmts.add(g.group("fmt"))
        lines[i] = f"{g.group('ind')}kernel.launch @g_gemm_{g.group('fmt')}_acc_m256[{g.group('g')}]({g.group('args')}, %x) : {g.group('ty')}"
        name = f"g_add_norm_rs_live{'_noh' if noh else ''}_lv"
        new = ["  scf.if %huge {", f"    kernel.launch @{name}[%t]({m.group('args')}) : {m.group('ty')}", "  } else {"] + ["  " + l for l in blk] + ["  }"]
        lines[j:e + 1] = new
        i = j + len(new)
        n += 1
    return text[:a] + "\n".join(lines) + text[b:], n, fmts


def gdn_o16(text):
    """GDN_O16 (choice prefill.gdn.o16; with the gated chunk kernel, GDN_CHUNK11_GATE + GDN_SKIP_LONG): in GEMM epochs the GDN output o (the
    ssm_out GEMM's operand) is written as F16 with unit row scales by its producers, g_gdn_chunk_o16 (the long spans' gated epilogue) and
    g_gdn_norm_gate_s_o16 (the other live rows; zeros for padding rows; scales (1, 1) live / (0, 0) padding for every row), instead of f32
    o + g_row_scale_f16_live (a 36 KB/row bandwidth pass). o is a gated RMSNorm output (|o| << 65504): a power-of-two row scale changes
    no F16 mantissa, only underflow below 6e-5. Returns (text, layers)."""
    def kern(name):
        m = re.search(r'(?m)^kernel\.def (?:target\(@\w+\) )?export\("' + name + r'"\)', text)
        if not m:
            return None
        e = text.index("\n  kernel.return\n}\n", m.start()) + len("\n  kernel.return\n}\n")
        return text[m.start():e]
    ck, ck4, ng = kern("g_gdn_chunk"), kern("g_gdn_chunk_rdna4"), kern("g_gdn_norm_gate_s")
    if not (ck and ng and "%o_view = buffer.view %o[%zero]" in ck and "%sp_short" in ng):
        return text, 0
    def chunk16(t, name):
        t = t.replace(f'export("{name}") @{name}(', f'export("{name.replace("g_gdn_chunk", "g_gdn_chunk_o16")}") @{name.replace("g_gdn_chunk", "g_gdn_chunk_o16")}(', 1)
        t, n1 = re.subn(r"(%o_view = buffer\.view %o\[%zero\] : buffer -> view<\[%tokens\]x\d+x)f32>", r"\1f16>", t)
        t, n2 = re.subn(r"(?m)^(\s*)vector\.store (%gon\w+), %o_view\[([^\]]*)\] : vector<4xf32>, view<\[%tokens\]x(\d+)xf32>$",
                        r"\1\2_h = vector.fptrunc \2 : vector<4xf32> to vector<4xf16>\n\1vector.store \2_h, %o_view[\3] : vector<4xf16>, view<[%tokens]x\4xf16>", t)
        assert n1 == 1 and n2 >= 1, (name, n1, n2)
        return t
    kernels = chunk16(ck, "g_gdn_chunk") + "\n" + (chunk16(ck4, "g_gdn_chunk_rdna4") + "\n" if ck4 else "")
    t = ng.replace('export("g_gdn_norm_gate_s") @g_gdn_norm_gate_s(', 'export("g_gdn_norm_gate_s_o16") @g_gdn_norm_gate_s_o16(', 1)
    t = t.replace(", %z: buffer, %o: buffer) {", ", %z: buffer, %o: buffer, %so: buffer) {", 1)
    t, n1 = re.subn(r"(%o_view = buffer\.view %o\[%zero\] : buffer -> view<\[%tokens\]x(\d+)x)f32>", r"\1f16>", t)
    VD = int(re.search(r"%o_view = buffer\.view %o\[%zero\] : buffer -> view<\[%tokens\]x(\d+)xf16>", t).group(1))
    t, n2 = re.subn(r"(?m)^(\s*)view\.store (%res\d+), %o_view\[([^\]]*)\] : f32, view<\[%tokens\]x(\d+)xf32>$",
                    r"\1\2_h = scalar.fptrunc \2 : f32 to f16\n\1view.store \2_h, %o_view[\3] : f16, view<[%tokens]x\4xf16>", t)
    assert n1 == 1 and n2 >= 1, (n1, n2)
    G_ = int(re.search(r"%groups = index\.constant (\d+) : index", t).group(1))
    LN = int(re.search(r"%lanes = index\.constant (\d+) : index", t).group(1))
    assert VD % (G_ * 4) == 0, (VD, G_)
    tail = f"""  %q16_dead = scf.select %sl_live, %sl_false, %sl_true : i1
  scf.if %q16_dead {{
    %q16_g = kernel.workgroup.id<y> : index
    %q16_tid = kernel.workitem.id<x> : index
    %q16_chunk = index.constant {VD // G_} : index
    %q16_c4 = index.constant 4 : index
    %q16_base = index.mul %q16_g, %q16_chunk : index
    %q16_t4 = index.mul %q16_tid, %q16_c4 : index
    %q16_lo = index.add %q16_base, %q16_t4 : index
    %q16_hi = index.add %q16_base, %q16_chunk : index
    %q16_st = index.constant {4 * LN} : index
    %q16_z = vector.splatf 0.0 : vector<4xf16>
    %q16_vz = index.constant 0 : offset
    %q16_view = buffer.view %o[%q16_vz] : buffer -> view<[%tokens]x{VD}xf16>
    scf.for %q16_col = [%q16_lo to %q16_hi step %q16_st] {{
      vector.store %q16_z, %q16_view[%token, %q16_col] : vector<4xf16>, view<[%tokens]x{VD}xf16>
    }}
  }}
  %q16_gy = kernel.workgroup.id<y> : index
  %q16_tid = kernel.workitem.id<x> : index
  %q16_c0 = index.constant 0 : index
  %q16_g0 = index.cmp eq, %q16_gy, %q16_c0 : index
  %q16_t0 = index.cmp eq, %q16_tid, %q16_c0 : index
  %q16_first = scalar.andi %q16_g0, %q16_t0 : i1
  scf.if %q16_first {{
    %q16_one = scalar.constant 1.0 : f32
    %q16_zf = scalar.constant 0.0 : f32
    %q16_sv = scf.select %sl_live, %q16_one, %q16_zf : f32
    %q16_c1 = index.constant 1 : index
    %q16_so0 = index.constant 0 : offset
    %q16_sview = buffer.view %so[%q16_so0] : buffer -> view<[%tokens]x2xf32>
    view.store %q16_sv, %q16_sview[%token, %q16_c0] : f32, view<[%tokens]x2xf32>
    view.store %q16_sv, %q16_sview[%token, %q16_c1] : f32, view<[%tokens]x2xf32>
  }}
  kernel.return
}}
"""
    assert t.endswith("  }\n  kernel.return\n}\n"), t[-80:]
    t = t[:-len("  kernel.return\n}\n")] + tail
    kernels += t
    a = text.index("command.def public @llm_advance(")
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    body = text[a:b]
    n = 0
    def chunk_rep(m):
        return m.group(0).replace("kernel.launch @g_gdn_chunk[", "kernel.launch @g_gdn_chunk_o16[", 1).replace(", %o) : ", ", %o16) : ", 1)
    body, nc = re.subn(r"(?m)^\s*kernel\.launch @g_gdn_chunk\[[^\n]*, %gz, %o\) : [^\n]*$", chunk_rep, body)
    def ng_rep(m):
        ind, args, ty = m.group("ind"), m.group("args"), m.group("ty")
        return (f"{ind}scf.if %gemm {{\n{ind}  kernel.launch @g_gdn_norm_gate_s_o16[%t]({args[:-len(', %o')]}, %o16, %s_o) : [index]({ty}, buffer)\n"
                f"{ind}}} else {{\n{ind}  {m.group(0).strip()}\n{ind}}}")
    body, nn = re.subn(r"(?m)^(?P<ind>\s*)kernel\.launch @g_gdn_norm_gate_s\[%t\]\((?P<args>[^)]*, %gz, %o)\) : \[index\]\((?P<ty>[^)]*)\)$", ng_rep, body)
    def rs_rep(m):
        blk = m.group(0)
        return "  scf.if %o16_ngemm {\n" + "\n".join("  " + l for l in blk.rstrip("\n").split("\n")) + "\n  }\n"
    # the else branch is the decode path's g_quant_q8 of o (ACT_Q8); absent when no int8 matvec of this program reads it
    # (choice decode.act_q8.per_program on an F16 trunk)
    body, nr = re.subn(r"(?m)^  scf\.if %mm \{\n\s*kernel\.launch @g_row_scale_f16_live(?:_lv)?\[%t\]\(%t, %info, %nVD, %o, %s_o, %o16\) : [^\n]*\n  \}(?: else \{\n[^\n]*\n  \})?\n", rs_rep, body)
    if not nr:   # GEMM-only row scale (F16-weight models: the short epochs' matvec reads f32 o): the GEMM epochs' producers write o16 themselves
        body, nr = re.subn(r"(?m)^  scf\.if %gemm \{\n\s*kernel\.launch @g_row_scale_f16_live(?:_lv)?\[%t\]\(%t, %info, %nVD, %o, %s_o, %o16\) : [^\n]*\n  \}\n", "", body)
    assert nc == nn == nr, (nc, nn, nr)
    if not nc:
        return text, 0
    anchor = re.search(r"(?m)^  %gemm = index\.cmp uge, %t, %c64 : index\n", body)
    body = body[:anchor.end()] + "  %o16_ngemm = index.cmp ult, %t, %c64 : index\n" + body[anchor.end():]
    text = text[:a] + body + text[b:]
    first = text.index("command.def ")
    first = text.rfind("\n", 0, first) + 1
    return text[:first] + kernels + "\n" + text[first:], nc


# SILU_MUL_RS (env, default on; =0 selects the old path): g_silu_mul + g_row_scale_f16_live of its result in one kernel, GEMM-shape epochs only (layers whose
# gate/up formats differ: Qwen3.8-27B Q4_K_M has 17). The row is read once (gate, up), activated, kept in registers (N / 1024 vec4 per lane),
# its max |x| reduced, and written once as f16 + the row scale: the f32 activation row is never stored, and nothing re-reads it
# (its only reader is the row scale). Same values as the two kernels. The decode-shaped branch keeps g_silu_mul + g_quant_q8.
def silu_mul_rs_kernel(n):
    assert n % 1024 == 0, n
    ns, n4 = n // 1024, n // 4
    name = f"g_silu_mul_rs_n{n}"
    rs = ROW_SCALE
    expo = rs[rs.index("  %bits = scalar.bitcast %maximum"):rs.index("  %scale4 = vector.splat")]
    ld = "".join(f"""  %i{j}c = index.constant {256 * j} : index
  %i{j}v = index.add %lane, %i{j}c : index
  %i{j} = index.assume %i{j}v [range(%i{j}v, 0, {n4 - 1})] : index
  %g{j} = vector.load %f_view[%token, %i{j}, %c0] : view<[%tokens]x{n4}x4xf32> -> vector<4xf32>
  %u{j} = vector.load %u_view[%token, %i{j}, %c0] : view<[%tokens]x{n4}x4xf32> -> vector<4xf32>
""" for j in range(ns))
    act = "".join(f"""  %sg{j} = vector.logisticf<afn> %g{j} : vector<4xf32>
  %s{j} = vector.mulf %g{j}, %sg{j} : vector<4xf32>
  %o{j} = vector.mulf %s{j}, %u{j} : vector<4xf32>
  %a{j} = vector.absf %o{j} : vector<4xf32>
  %m{j} = vector.reduce<maxnumf> %a{j}, {"%zero_f" if j == 0 else f"%m{j - 1}"} : vector<4xf32>, f32
""" for j in range(ns))
    st = "".join(f"""  %sv{j} = vector.mulf %o{j}, %scale4 : vector<4xf32>
  %hv{j} = vector.fptrunc %sv{j} : vector<4xf32> to vector<4xf16>
  vector.store %hv{j}, %h_view[%token, %i{j}, %c0] : vector<4xf16>, view<[%tokens]x{n4}x4xf16>
""" for j in range(ns))
    return f"""
// f16 row + scale of silu(gate) * up (g_silu_mul followed by g_row_scale_f16): the activation row stays in registers, no f32 store.
kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %f: buffer, %u: buffer, %scales: buffer, %f16: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %zero_f = scalar.constant 0.0 : f32
  %f_view = buffer.view %f[%zero] : buffer -> view<[%tokens]x{n4}x4xf32>
  %u_view = buffer.view %u[%zero] : buffer -> view<[%tokens]x{n4}x4xf32>
  %h_view = buffer.view %f16[%zero] : buffer -> view<[%tokens]x{n4}x4xf16>
{ld}{act}  %maximum = kernel.workgroup.reduce<maxnumf> %m{ns - 1} : f32
{expo}  %scale4 = vector.splat %scale : vector<4xf32>
{st}  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    %s_view = buffer.view %scales[%zero] : buffer -> view<[%tokens]x2xf32>
    view.store %scale, %s_view[%token, %c0] : f32, view<[%tokens]x2xf32>
    view.store %inverse, %s_view[%token, %c1] : f32, view<[%tokens]x2xf32>
  }}
  kernel.return
}}
"""


def fuse_silu_mul_row_scale(program):
    """`g_silu_mul[%t](%t, N, %f, %fu)` followed by `scf.if C { g_row_scale_f16_live[%t](%t, %info, N, %f, S, F16) } [else { E }]`
    becomes `scf.if C { g_silu_mul_rs_nN(%f, %fu, S, F16) } else { g_silu_mul; E }`. Returns (program, kernel texts)."""
    import re as _re
    pat = _re.compile(
        r"(?P<ind>[ ]*)kernel\.launch @g_silu_mul\[%t\]\(%t, (?P<n>%\w+), %f, %fu\) : \[index\]\(index, index, buffer, buffer\)\n"
        r"(?P<ind2>[ ]*)scf\.if (?P<c>%\w+) \{\n"
        r"[ ]*kernel\.launch @g_row_scale_f16_live\[%t\]\(%t, %info, (?P=n), %f, (?P<s>%\w+), (?P<h16>%\w+)\) : \[index\]\([^\n]*\)\n"
        r"(?P=ind2)\}(?P<els> else \{\n(?P<eb>(?:[^\n]*\n)*?)(?P=ind2)\})?\n")
    widths = set()
    def rep(m):
        n = NVAL.get(m.group("n"))
        if not n or n % 1024:
            return m.group(0)
        widths.add(n)
        i2 = m.group("ind2")
        return (f"{i2}scf.if {m.group('c')} {{\n{i2}  kernel.launch @g_silu_mul_rs_n{n}[%t](%t, %f, %fu, {m.group('s')}, {m.group('h16')})"
                f" : [index](index, buffer, buffer, buffer, buffer)\n{i2}}} else {{\n{m.group('ind')}  kernel.launch @g_silu_mul[%t](%t, {m.group('n')}, %f, %fu) : [index](index, index, buffer, buffer)\n"
                + (m.group("eb") or "") + f"{i2}}}\n")
    program = pat.sub(rep, program)
    return program, "".join(silu_mul_rs_kernel(n) for n in sorted(widths))


# GDN_NORM_RS (env, default on; =0 selects the old path): g_gdn_norm_gate + g_row_scale_f16_live of its output (the ssm_out GEMM's operand) in one kernel,
# GEMM-shape epochs. One workgroup per token covers every value head (W waves, HV / W heads each), the gated-norm outputs stay in
# registers, the row max is a workgroup reduce, and only the f16 row + scale are stored: the 6144-wide f32 `o` row is neither
# written nor re-read. Same values as the two kernels (same per-head arithmetic as g_gdn_norm_gate).
def gdn_norm_gate_rs_kernel():
    G = GDN
    HV, DV, VD = G["HV"], G["DV"], G["VD"]
    RV = DV // 32
    W = max(w for w in range(1, 33) if HV % w == 0)
    HP = HV // W
    rs = ROW_SCALE
    expo = rs[rs.index("  %bits = scalar.bitcast %maximum"):rs.index("  %scale4 = vector.splat")]
    expo = expo.replace("  %scale = scalar.bitcast %scale_bits : i32 to f32\n  %inverse = scalar.bitcast %inverse_bits : i32 to f32\n",
                        "  %scale_l = scalar.bitcast %scale_bits : i32 to f32\n  %inverse_l = scalar.bitcast %inverse_bits : i32 to f32\n"
                        "  %scale = scf.select %live, %scale_l, %zero_f : f32\n  %inverse = scf.select %live, %inverse_l, %zero_f : f32\n")
    assert "%scale_l" in expo
    heads, stores = [], []
    for hh in range(HP):
        L = [f"""  %vh{hh}c = index.constant {W * hh} : index
  %vh{hh}v = index.add %wave, %vh{hh}c : index
  %vh{hh} = index.assume %vh{hh}v [range(%vh{hh}v, 0, {HV - 1})] : index
  %hb{hh} = index.mul %vh{hh}, %cdv : index"""]
        for m in range(RV):
            L.append(f"""  %mc{hh}_{m} = index.constant {32 * m} : index
  %nd{hh}_{m} = index.add %lane, %mc{hh}_{m} : index
  %ncv{hh}_{m} = index.add %hb{hh}, %nd{hh}_{m} : index
  %nc{hh}_{m} = index.assume %ncv{hh}_{m} [range(%ncv{hh}_{m}, 0, {VD - 1})] : index
  %r{hh}_{m} = view.load %raw_view[%token, %nc{hh}_{m}] : view<[%tokens]x{VD}xf32> -> f32
  %ss{hh}_{m} = scalar.fmaf %r{hh}_{m}, %r{hh}_{m}, {"%zero_f" if m == 0 else f"%ss{hh}_{m - 1}"} : f32""")
        for m in range(RV):
            L.append(f"""  %wd{hh}_{m} = view.load %w_view[%nd{hh}_{m}] : view<{DV}xf32> -> f32
  %z{hh}_{m} = view.load %z_view[%token, %nc{hh}_{m}] : view<[%tokens]x{VD}xf32> -> f32""")
        L.append(f"""  %sum{hh} = kernel.subgroup.reduce<addf> %ss{hh}_{RV - 1} : f32
  %mean{hh} = scalar.divf %sum{hh}, %count : f32
  %stable{hh} = scalar.addf %mean{hh}, %eps : f32
  %inv{hh} = scalar.rsqrtf %stable{hh} : f32""")
        for m in range(RV):
            L.append(f"""  %zs{hh}_{m} = scalar.logisticf<afn> %z{hh}_{m} : f32
  %zg{hh}_{m} = scalar.mulf %z{hh}_{m}, %zs{hh}_{m} : f32
  %n{hh}_{m}a = scalar.mulf %r{hh}_{m}, %inv{hh} : f32
  %n{hh}_{m}b = scalar.mulf %n{hh}_{m}a, %wd{hh}_{m} : f32
  %n{hh}_{m} = scalar.mulf %n{hh}_{m}b, %zg{hh}_{m} : f32
  %res{hh}_{m} = scf.select %live, %n{hh}_{m}, %zero_f : f32
  %ab{hh}_{m} = scalar.absf %res{hh}_{m} : f32""")
        heads.append("\n".join(L))
        for m in range(RV):
            stores.append(f"""  %sv{hh}_{m} = scalar.mulf %res{hh}_{m}, %scale : f32
  %hv{hh}_{m} = scalar.fptrunc %sv{hh}_{m} : f32 to f16
  view.store %hv{hh}_{m}, %o_view[%token, %nc{hh}_{m}] : f16, view<[%tokens]x{VD}xf16>""")
    mx = "%zero_f"
    mxl = []
    for hh in range(HP):
        for m in range(RV):
            mxl.append(f"  %mx{hh}_{m} = scalar.maxnumf {mx}, %ab{hh}_{m} : f32")
            mx = f"%mx{hh}_{m}"
    nl, hs, sl = "\n", "\n".join(heads), "\n".join(stores)
    return f"""
// f16 row + scale of the gated RMSNorm output (g_gdn_norm_gate followed by g_row_scale_f16_live): one workgroup per token, {W} waves of
// {HP} value heads, the row in registers, no f32 store.
kernel.def export("g_gdn_norm_gate_rs") @g_gdn_norm_gate_rs(%tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {32 * W} : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %raw: buffer, %weight: buffer, %z: buffer, %scales: buffer, %o16: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {W - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %flat_id = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1i = index.constant 1 : index
  %live_zero = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %eps = scalar.constant {EPS!r} : f32
  %count = scalar.constant {float(DV)!r} : f32
  %cdv = index.constant {DV} : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %live_zero : i32
  %raw_view = buffer.view %raw[%zero] : buffer -> view<[%tokens]x{VD}xf32>
  %z_view = buffer.view %z[%zero] : buffer -> view<[%tokens]x{VD}xf32>
  %o_view = buffer.view %o16[%zero] : buffer -> view<[%tokens]x{VD}xf16>
  %w_view = buffer.view %weight[%zero] : buffer -> view<{DV}xf32>
{hs}
{nl.join(mxl)}
  %maximum = kernel.workgroup.reduce<maxnumf> {mx} : f32
{expo}{sl}
  %first = index.cmp eq, %flat_id, %c0 : index
  scf.if %first {{
    %s_view = buffer.view %scales[%zero] : buffer -> view<[%tokens]x2xf32>
    view.store %scale, %s_view[%token, %c0] : f32, view<[%tokens]x2xf32>
    view.store %inverse, %s_view[%token, %c1i] : f32, view<[%tokens]x2xf32>
  }}
  kernel.return
}}
"""


def fuse_gdn_norm_row_scale(program):
    """`g_gdn_norm_gate[%t](%t, %info, %graw, W, %gz, %o)` followed by `scf.if C { g_row_scale_f16_live[%t](%t, %info, %nVD, %o, S, O16) } [else { E }]`
    becomes `scf.if C { g_gdn_norm_gate_rs(..., S, O16) } else { g_gdn_norm_gate; E }`. Returns (program, kernel text)."""
    import re as _re
    pat = _re.compile(
        r"(?P<ind>[ ]*)kernel\.launch @g_gdn_norm_gate\[%t\]\(%t, %info, %graw, (?P<w>%\w+), %gz, %o\) : \[index\]\(index, buffer, buffer, (?P<wt>view<\d+xf32>), buffer, buffer\)\n"
        r"(?P<ind2>[ ]*)scf\.if (?P<c>%\w+) \{\n"
        r"[ ]*kernel\.launch @g_row_scale_f16_live\[%t\]\(%t, %info, %nVD, %o, (?P<s>%\w+), (?P<o16>%\w+)\) : \[index\]\([^\n]*\)\n"
        r"(?P=ind2)\}(?P<els> else \{\n(?P<eb>(?:[^\n]*\n)*?)(?P=ind2)\})?\n")
    used = [0]
    def rep(m):
        used[0] += 1
        i2, wt = m.group("ind2"), m.group("wt")
        return (f"{i2}scf.if {m.group('c')} {{\n{i2}  kernel.launch @g_gdn_norm_gate_rs[%t](%t, %info, %graw, {m.group('w')}, %gz, {m.group('s')}, {m.group('o16')})"
                f" : [index](index, buffer, buffer, {wt}, buffer, buffer, buffer)\n"
                f"{i2}}} else {{\n{m.group('ind')}  kernel.launch @g_gdn_norm_gate[%t](%t, %info, %graw, {m.group('w')}, %gz, %o) : [index](index, buffer, buffer, {wt}, buffer, buffer)\n"
                + (m.group("eb") or "") + f"{i2}}}\n")
    program = pat.sub(rep, program)
    from gen_gdn import sigmoid_gate_enabled, sigmoid_gate
    rs = gdn_norm_gate_rs_kernel() if used[0] else ""
    return program, (sigmoid_gate(rs) if rs and sigmoid_gate_enabled(CFG) else rs)   # qwen4exp: the sigmoid output gate


# DeepStack (Qwen3-VL, cfg["vision"]["deepstack"] = n): an image row is n + 1 slices of H floats; g_embed takes slice 0,
# and after trunk layer k < n, g_deepstack adds slice k + 1 to the residual of image inputs and renormalizes their h
# (llama.cpp qwen3vl.cpp: deepstack_out = l_out + inp_embd[(k + 1) * n_embd ...]). Text inputs are untouched.
DEEPSTACK = int((VISION or {}).get("deepstack") or 0)
# (trunk layer, slice) pairs: Qwen3-VL adds slice k + 1 after layer k; granite4_vision's deepstack_mapping names its own
# layers (cfg["vision"]["deepstack_map"]: slice k before layer il, i.e. after layer il - 1; add_vision.py)
DEEPSTACK_MAP = [tuple(x) for x in (VISION or {}).get("deepstack_map") or [(i, i + 1) for i in range(DEEPSTACK)]]
if DEEPSTACK:
    NORMS += f"""
// x[t] += feature slice %level of image input t; h[t] = rmsnorm(x[t]) * w_next (image inputs only).
kernel.def export("g_deepstack") @g_deepstack(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %level_arg: index, %ids: buffer, %meta: buffer, %tinfo: buffer, %w: buffer, %x: buffer, %h: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %level = index.assume %level_arg [range(%level_arg, 1, {DEEPSTACK})] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %groups = index.constant {HG} : index
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
{ids_prelude()}{FEATURE_FLAG}  %active = index.cmp ult, %lane, %groups : index
  %work = scalar.andi %active, %is_feat : i1
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
  %sum_x = scf.if %work -> (vector<32xf32>) {{
    %bl = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %xv = vector.load %x_view[%token, %bl, %c0] : view<[%tokens]x{HG}x32xf32> -> vector<32xf32>
    %fo_u = scalar.maxsi %feat_word, %mixed_zero : i32
    %fo_i = index.cast %fo_u : i32 to index
    %fo = index.scale %fo_i, %feat_one_byte : index, offset -> offset
    %slice_bytes = index.constant {H * 4} : offset
    %slice_at = index.scale %level, %slice_bytes : index, offset -> offset
    %so = index.add %fo, %slice_at : offset
    %fview = buffer.view %ids[%so] : buffer -> view<{HG}x32xf32>
    %fv = vector.load %fview[%bl, %c0] : view<{HG}x32xf32> -> vector<32xf32>
    %s = vector.addf %xv, %fv : vector<32xf32>
    scf.yield %s : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
  %squares = vector.mulf %sum_x, %sum_x : vector<32xf32>
  %local = vector.reduce<addf> %squares, %zero_f : vector<32xf32>, f32
  %sum = kernel.workgroup.reduce<addf> %local : f32
  %count = scalar.constant {float(H)} : f32
  %eps = scalar.constant {EPS} : f32
  %mean = scalar.divf %sum, %count : f32
  %stable = scalar.addf %mean, %eps : f32
  %inverse = scalar.rsqrtf %stable : f32
  %inverses = vector.splat %inverse : vector<32xf32>
  scf.if %work {{
    %bl = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %h_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
    %w_view = buffer.view %w[%zero] : buffer -> view<{HG}x32xf32>
    vector.store %sum_x, %x_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{HG}x32xf32>
    %weights = vector.load %w_view[%bl, %c0] : view<{HG}x32xf32> -> vector<32xf32>
    %n2 = vector.mulf %sum_x, %inverses : vector<32xf32>
    %hv = vector.mulf %n2, %weights : vector<32xf32>
    vector.store %hv, %h_view[%token, %bl, %c0] : vector<32xf32>, view<[%tokens]x{HG}x32xf32>
  }}
  kernel.return
}}
"""


def deepstack_wiring(program):
    """After the closing g_post_add_norm of each DEEPSTACK_MAP trunk layer (it wrote x and h), launch g_deepstack with its slice."""
    for i, level in DEEPSTACK_MAP:
        a = re.search(rf"  // ---- layer {i}[ \n]", program).start(); b = re.search(rf"  // ---- layer {i + 1}[ \n]", program).start()
        m = list(re.finditer(r"  kernel\.launch @g_post_add_norm\[%t\]\(%t, %y, %\w+, %x, (%\w+), %h\) : [^\n]*\n", program[a:b]))[-1]
        at = a + m.end()
        program = (program[:at] + f"  %ds_level_{i} = index.constant {level} : index\n"
                   f"  kernel.launch @g_deepstack[%t](%t, %ds_level_{i}, %tokens, %metadata, %info, {m.group(1)}, %x, %h) : [index](index, index, buffer, buffer, buffer, view<{H}xf32>, buffer, buffer)\n"
                   + program[at:])
    return program


MROPE = CFG.get("mrope")   # {"sections": [t, h, w, e], "interleaved": bool}: Qwen-VL multi-axis RoPE (image input)


def mrope_positions():
    """Per-token (t, h, w) rotary positions. Media epochs (metadata word 2) carry them in input-record
    words 4..6 (control.loom's vision encode); ordinary epochs use the KV position plus the span's
    source-position offset (a table after the plan in the metadata, written by encode_epoch)."""
    return """  %mr_meta = buffer.view %meta[%zero] : buffer -> view<4xi32>
  %mr_count32 = view.load %mr_meta[0] : view<4xi32> -> i32
  %mr_flag = view.load %mr_meta[2] : view<4xi32> -> i32
  %mr_mixed = scalar.cmpi ne, %mr_flag, %c0_i32 : i32
  %mr_span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32
  %mr_cb = scalar.assume %mr_count32 [range(%mr_count32, 1, 8192)] : i32
  %mr_count = index.cast %mr_cb : i32 to index
  %mr_sl = scalar.maxsi %mr_span32, %c0_i32 : i32
  %mr_one = scalar.constant 1 : i32
  %mr_last = scalar.subi %mr_cb, %mr_one : i32
  %mr_sc = scalar.minsi %mr_sl, %mr_last : i32
  %mr_sb = scalar.assume %mr_sc [range(%mr_sc, 0, 8191)] : i32
  %mr_span0 = index.cast %mr_sb : i32 to index
  %mr_span = index.assume %mr_span0 [lt(%mr_span0, %mr_count)] : index
  %mr_c36 = index.constant 36 : offset
  %mr_c16 = index.constant 16 : offset
  %mr_plan = index.scale %mr_count, %mr_c36 : index, offset -> offset
  %mr_table = index.add %mr_c16, %mr_plan : offset
  %mr_tv = buffer.view %meta[%mr_table] : buffer -> view<[%mr_count]xi32>
  %mr_delta = view.load %mr_tv[%mr_span] : view<[%mr_count]xi32> -> i32
  %mr_linear = scalar.addi %position_low, %mr_delta : i32
  %mr_t32, %mr_h32, %mr_w32 = scf.if %mr_mixed -> (i32, i32, i32) {
    %mr_c8 = index.constant 8 : index
    %mr_n = index.mul %tokens, %mr_c8 : index
    %mr_rec = buffer.view %ids[%zero] : buffer -> view<[%mr_n]xi32>
    %mr_base = index.mul %token, %mr_c8 : index
    %mr_e4 = index.add %mr_base, %c4 : index
    %mr_c5 = index.constant 5 : index
    %mr_c6 = index.constant 6 : index
    %mr_e5 = index.add %mr_base, %mr_c5 : index
    %mr_e6 = index.add %mr_base, %mr_c6 : index
    %mr_b4 = index.assume %mr_e4 [lt(%mr_e4, %mr_n)] : index
    %mr_b5 = index.assume %mr_e5 [lt(%mr_e5, %mr_n)] : index
    %mr_b6 = index.assume %mr_e6 [lt(%mr_e6, %mr_n)] : index
    %mr_pt = view.load %mr_rec[%mr_b4] : view<[%mr_n]xi32> -> i32
    %mr_ph = view.load %mr_rec[%mr_b5] : view<[%mr_n]xi32> -> i32
    %mr_pw = view.load %mr_rec[%mr_b6] : view<[%mr_n]xi32> -> i32
    scf.yield %mr_pt, %mr_ph, %mr_pw : i32, i32, i32
  } else {
    scf.yield %mr_linear, %mr_linear, %mr_linear : i32, i32, i32
  }
  %mr_tf = scalar.sitofp %mr_t32 : i32 to f32
  %mr_hf = scalar.sitofp %mr_h32 : i32 to f32
  %mr_wf = scalar.sitofp %mr_w32 : i32 to f32
"""


def mrope_pick(j, idx):
    """SSA of the rotary position of frequency pair idx (an index SSA): llama.cpp's (i)mrope sections."""
    s0, s1, s2 = MROPE["sections"][:3]
    sect = sum(MROPE["sections"])
    MRP.append(f"""  %mr_ns{j} = index.constant {sect} : index
  %mr_sec{j} = index.rem {idx}, %mr_ns{j} : index""")
    if MROPE.get("interleaved", True):   # qwen3vl: h if i%3==1, w if i%3==2, t if i%3==0 (within 3x the section)
        MRP.append(f"""  %mr_m3c{j} = index.constant 3 : index
  %mr_m3{j} = index.rem %mr_sec{j}, %mr_m3c{j} : index
  %mr_one{j} = index.constant 1 : index
  %mr_two{j} = index.constant 2 : index
  %mr_lh{j} = index.constant {3 * s1} : index
  %mr_lw{j} = index.constant {3 * s2} : index
  %mr_ish0{j} = index.cmp eq, %mr_m3{j}, %mr_one{j} : index
  %mr_ish1{j} = index.cmp ult, %mr_sec{j}, %mr_lh{j} : index
  %mr_ish{j} = scalar.andi %mr_ish0{j}, %mr_ish1{j} : i1
  %mr_isw0{j} = index.cmp eq, %mr_m3{j}, %mr_two{j} : index
  %mr_isw1{j} = index.cmp ult, %mr_sec{j}, %mr_lw{j} : index
  %mr_isw{j} = scalar.andi %mr_isw0{j}, %mr_isw1{j} : i1""")
    else:                                  # qwen2vl: contiguous sections t | h | w
        MRP.append(f"""  %mr_lt{j} = index.constant {s0} : index
  %mr_lh{j} = index.constant {s0 + s1} : index
  %mr_lw{j} = index.constant {s0 + s1 + s2} : index
  %mr_ish0{j} = index.cmp uge, %mr_sec{j}, %mr_lt{j} : index
  %mr_ish1{j} = index.cmp ult, %mr_sec{j}, %mr_lh{j} : index
  %mr_ish{j} = scalar.andi %mr_ish0{j}, %mr_ish1{j} : i1
  %mr_isw0{j} = index.cmp uge, %mr_sec{j}, %mr_lh{j} : index
  %mr_isw1{j} = index.cmp ult, %mr_sec{j}, %mr_lw{j} : index
  %mr_isw{j} = scalar.andi %mr_isw0{j}, %mr_isw1{j} : i1""")
    MRP.append(f"""  %mr_pw{j} = scf.select %mr_isw{j}, %mr_wf, %mr_tf : f32
  %mr_p{j} = scf.select %mr_ish{j}, %mr_hf, %mr_pw{j} : f32""")
    return f"%mr_p{j}"
MRP = []   # selection lines emitted before each pair's angle


def freq_factor(j, factors):
    """llama3 rope_freqs (FREQ_FACTORS): divide pair j's frequency by its factor, picked from the runs of equal
    factors by the pair index %li{j} (Llama 3.x: eight runs). Empty without factors."""
    if not factors:
        return ""
    runs = [(i, f) for i, f in enumerate(factors) if i == 0 or f != factors[i - 1]]
    t = [f"\n  %ff{j}_0 = scalar.constant {float(runs[0][1])!r} : f32"]
    for r, (start, f) in enumerate(runs[1:], 1):
        t.append(f"""  %ffs{j}_{r} = scalar.constant {start} : i32
  %ffc{j}_{r} = scalar.cmpi sge, %li{j}, %ffs{j}_{r} : i32
  %ffv{j}_{r} = scalar.constant {float(f)!r} : f32
  %ff{j}_{r} = scf.select %ffc{j}_{r}, %ffv{j}_{r}, %ff{j}_{r - 1} : f32""")
    t.append(f"  %if{j}f = scalar.divf %if{j}, %ff{j}_{len(runs) - 1} : f32")
    return "\n".join(t)


def yarn_freq(j, y, rd, theta, factors=None):
    """YaRN y (a rope_scaling block, None = off) of a RoPE with rd rotated dims and base theta: lines turning pair j's
    frequency %if{j} (%if{j}f after freq_factor with factors; pair index %lf{j}) into that name + "y"."""
    if not y:
        return ""
    src = f"%if{j}f" if factors else f"%if{j}"
    low, inv, mix, _ = yarn_constants(y, rd, theta)
    return f"""
  %yl{j} = scalar.constant {low!r} : f32
  %yi{j} = scalar.constant {inv!r} : f32
  %ym{j} = scalar.constant {mix!r} : f32
  %yd{j} = scalar.subf %lf{j}, %yl{j} : f32
  %yr{j} = scalar.mulf %yd{j}, %yi{j} : f32
  %yc{j}a = scalar.maxnumf %yr{j}, %zero_f : f32
  %yc{j} = scalar.minnumf %yc{j}a, %one_f : f32
  %ys{j} = scalar.mulf %yc{j}, %ym{j} : f32
  %yf{j} = scalar.subf %one_f, %ys{j} : f32
  {src}y = scalar.mulf {src}, %yf{j} : f32"""


def yarn_scale(j, y, rd, theta):
    """YaRN y (as yarn_freq): %cr{j}m / %sr{j}m = cos / sin times mscale."""
    if not y:
        return ""
    return f"""
  %ymsc{j} = scalar.constant {yarn_constants(y, rd, theta)[3]!r} : f32
  %cr{j}m = scalar.mulf %cr{j}, %ymsc{j} : f32
  %sr{j}m = scalar.mulf %sr{j}, %ymsc{j} : f32"""


def qk_rope(rd=None, theta=None, name="g_qk_rope_store", factors=FREQ_FACTORS, yarn=YARN):
    """Per-head (optional) RMSNorm + RoPE for QH query and KVH key heads, with
    keys/values stored to the paged F16 KV planes: one 256-lane workgroup per
    token. Lane l of a wave owns D/32 of a head's dims: NeoX: l, l+32, ...
    with rotary pairs (d, d + RD/2) over the first RD (rope_dims) dims and the
    rest passed through; interleaved ("norm", D = 128: 4l..4l+3 with
    pairs (0,1),(2,3); D = 64: 2l, 2l+1). Each pair's angle is computed once for every head. rd / theta / name / factors / yarn:
    another rotary width, base, kernel name, frequency factors and YaRN block (cfg rope_scaling; None: none) for
    layers with their own RoPE (sliding layers, qk_rope_swa)."""
    rd, theta = rd or RD, theta or THETA
    n = DL
    if ROPE == "neox":
        dims = ["%lane"] + [f"%d{j}" for j in range(1, n)]
        dim_defs = "".join(f"  %d{j}c = index.constant {32 * j} : index\n  %d{j} = index.add %lane, %d{j}c : index\n" for j in range(1, n))
        half = rd // 64  # pair offset in lanes-of-32 units
        freq_idx = [dims[j] for j in range(half)]
        pairs = [(j, j + half, j) for j in range(half)]
        ln_scale = 2.0 * math.log(theta) / rd   # angle = position * exp(-d * 2 ln(theta) / RD)
    else:
        assert D in (64, 128) and rd == D, "interleaved RoPE is implemented for head_dim 64 and 128"
        if D == 128:
            dims = ["%e0", "%e1", "%e2", "%e3"]
            dim_defs = "  %c1 = index.constant 1 : index\n  %e0 = index.mul %lane, %c4 : index\n  %e1 = index.add %e0, %c1 : index\n  %e2 = index.add %e0, %c2 : index\n  %e3 = index.add %e0, %c3 : index\n  %f0 = index.mul %lane, %c2 : index\n  %f1 = index.add %f0, %c1 : index\n"
            freq_idx = ["%f0", "%f1"]; pairs = [(0, 1, 0), (2, 3, 1)]
        else:   # head_dim 64: a lane owns the pair (2l, 2l + 1), frequency index l
            dims = ["%e0", "%e1"]
            dim_defs = "  %c1 = index.constant 1 : index\n  %e0 = index.mul %lane, %c2 : index\n  %e1 = index.add %e0, %c1 : index\n"
            freq_idx = ["%lane"]; pairs = [(0, 1, 0)]
        ln_scale = 2.0 * math.log(theta) / D
    yt = ", ".join(["f32"] * n)
    xs = ", ".join(f"%x{i}" for i in range(n))
    t = [f"""
kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %layer_arg: index, %rope: i32, %context_arg: index, %pool_arg: index, %q: buffer, %k: buffer, %v: buffer, %q_norm: buffer, %k_norm: buffer, %info: buffer, %origins: buffer, %arena: buffer{", %meta: buffer, %ids: buffer" if MROPE else ""}{"".join(f", %{p}_bias: buffer" for p in QKV_BIAS)}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {L - 1})] : index
  %context = index.assume %context_arg [range(%context_arg, 16, 262144)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %cqh = index.constant {QH} : index
  %call = index.constant {QH + KVH} : index
  %c0_i32 = scalar.constant 0 : i32
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %row32 = view.load %info_view[%token, 0] : view<[%tokens]x4xi32> -> i32
  %position32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %position_low = scalar.maxsi %position32, %c0_i32 : i32
{dim_defs}  %apply_rope = scalar.cmpi ne, %rope, %c0_i32 : i32
  %position_f = scalar.sitofp %position_low : i32 to f32
{mrope_positions() if MROPE else ""}  %ln_scale = scalar.constant {ln_scale!r} : f32
  %neg = scalar.constant -1.0 : f32
  %inv_two_pi = scalar.constant 0.15915494309189535 : f32
  %two_pi = scalar.constant 6.283185307179586 : f32
  %half = scalar.constant 0.5 : f32
  %one_f = scalar.constant 1.0 : f32
  %zero_f = scalar.constant 0.0 : f32
"""]
    for j, idx in enumerate(freq_idx):
        if MROPE:
            mrope_pick(j, idx); t.append("\n".join(MRP)); MRP.clear()
        t.append(f"""  // angle = position * theta^(-2i/RD) = position * exp(-i * 2 ln(theta) / RD)
  %li{j} = index.cast {idx} : index to i32
  %lf{j} = scalar.sitofp %li{j} : i32 to f32
  %ex{j}a = scalar.mulf %lf{j}, %ln_scale : f32
  %ex{j}b = scalar.mulf %ex{j}a, %neg : f32
  %if{j} = scalar.expf<afn> %ex{j}b : f32{freq_factor(j, factors)}{yarn_freq(j, yarn, rd, theta, factors)}
  %ra{j} = scalar.mulf {"%mr_p" + str(j) if MROPE else "%position_f"}, %if{j}{"f" if factors else ""}{"y" if yarn else ""} : f32
  %tr{j} = scalar.mulf %ra{j}, %inv_two_pi : f32
  %ts{j} = scalar.addf %tr{j}, %half : f32
  %ti{j} = scalar.fptosi %ts{j} : f32 to i32
  %tf{j} = scalar.sitofp %ti{j} : i32 to f32
  %wr{j} = scalar.mulf %tf{j}, %two_pi : f32
  %an{j} = scalar.subf %ra{j}, %wr{j} : f32
  %cr{j} = scalar.cosf<afn> %an{j} : f32
  %sr{j} = scalar.sinf<afn> %an{j} : f32{yarn_scale(j, yarn, rd, theta)}
  %cos{j} = scf.select %apply_rope, %cr{j}{"m" if yarn else ""}, %one_f : f32
  %sin{j} = scf.select %apply_rope, %sr{j}{"m" if yarn else ""}, %zero_f : f32""")
    t.append(f"""  %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
  %k_view = buffer.view %k[%zero] : buffer -> view<[%tokens]x{KVH}x{D}xf32>
  %v_view = buffer.view %v[%zero] : buffer -> view<[%tokens]x{KVH}x{D}xf32>
  %qn_view = buffer.view %q_norm[%zero] : buffer -> view<{D}xf32>
  %kn_view = buffer.view %k_norm[%zero] : buffer -> view<{D}xf32>""")
    heads = {"q": QH, "k": KVH, "v": KVH}
    for p in QKV_BIAS:
        t.append(f"  %{p}b_view = buffer.view %{p}_bias[%zero] : buffer -> view<{heads[p]}x{D}xf32>")

    def load(dst, p, head, dim, ind):
        """%dst = this token's projection p at (head, dim), plus its bias when the model has one."""
        ld = f"view.load %{p}_view[%token, {head}, {dim}] : view<[%tokens]x{heads[p]}x{D}xf32> -> f32"
        if p not in QKV_BIAS:
            return f"{ind}%{dst} = {ld}"
        return (f"{ind}%{dst}p = {ld}\n{ind}%{dst}b = view.load %{p}b_view[{head}, {dim}] : view<{heads[p]}x{D}xf32> -> f32\n"
                f"{ind}%{dst} = scalar.addf %{dst}p, %{dst}b : f32")
    if QK_NORM:
        for i in range(n):
            t.append(f"  %w{i}q = view.load %qn_view[{dims[i]}] : view<{D}xf32> -> f32\n  %w{i}k = view.load %kn_view[{dims[i]}] : view<{D}xf32> -> f32")
    t.append(f"""  %dims = scalar.constant {float(D)!r} : f32
  %eps = scalar.constant {EPS!r} : f32
  scf.for %head = [%wave to %call step %c8] {{
    %bh = index.assume %head [range(%head, 0, {QH + KVH - 1})] : index
    %is_query = index.cmp ult, %bh, %cqh : index
    %kvh_value = index.sub %bh, %cqh : index
    {", ".join(f"%a{i}" for i in range(n))} = scf.if %is_query -> ({yt}) {{
      %qh = index.assume %bh [range(%bh, 0, {QH - 1})] : index""")
    for i in range(n):
        t.append(load(f"x{i}", "q", "%qh", dims[i], "      "))
    t.append(f"""      scf.yield {xs} : {yt}
    }} else {{
      %kh = index.assume %kvh_value [range(%kvh_value, 0, {KVH - 1})] : index""")
    for i in range(n):
        t.append(load(f"x{i}", "k", "%kh", dims[i], "      "))
    t.append(f"""      scf.yield {xs} : {yt}
    }}""")
    if QK_NORM:
        t.append("    %s0 = scalar.mulf %a0, %a0 : f32")
        for i in range(1, n):
            t.append(f"    %s{i} = scalar.fmaf %a{i}, %a{i}, %s{i - 1} : f32")
        t.append(f"""    %sum = kernel.subgroup.reduce<addf> %s{n - 1} : f32
    %mean = scalar.divf %sum, %dims : f32
    %stable = scalar.addf %mean, %eps : f32
    %inverse = scalar.rsqrtf %stable : f32""")
        for i in range(n):
            t.append(f"""    %w{i} = scf.select %is_query, %w{i}q, %w{i}k : f32
    %n{i}a = scalar.mulf %a{i}, %inverse : f32
    %n{i} = scalar.mulf %n{i}a, %w{i} : f32""")
    else:
        for i in range(n):
            t.append(f"    %n{i} = scalar.addf %a{i}, %zero_f : f32")
    rotated = set()
    for (x, y, j) in pairs:
        rotated |= {x, y}
        t.append(f"""    %rc{x} = scalar.mulf %n{x}, %cos{j} : f32
    %rs{y} = scalar.mulf %n{y}, %sin{j} : f32
    %r{x} = scalar.subf %rc{x}, %rs{y} : f32
    %rc{y} = scalar.mulf %n{y}, %cos{j} : f32
    %rs{x} = scalar.mulf %n{x}, %sin{j} : f32
    %r{y} = scalar.addf %rc{y}, %rs{x} : f32""")
    for i in range(n):
        if i not in rotated:
            t.append(f"    %r{i} = scalar.addf %n{i}, %zero_f : f32")
    t.append(f"""    scf.if %is_query {{
      %qh = index.assume %bh [range(%bh, 0, {QH - 1})] : index""")
    if Q_SCALE:   # the score scale folded into Q (cfg q_scale = attention.scale * sqrt(head_dim)): K is stored as is
        t.append(f"      %q_scale = scalar.constant {float(Q_SCALE)!r} : f32")
    for i in range(n):
        if Q_SCALE:
            t.append(f"      %rq{i} = scalar.mulf %r{i}, %q_scale : f32")
        t.append(f"      view.store %{'rq' if Q_SCALE else 'r'}{i}, %q_view[%token, %qh, {dims[i]}] : f32, view<[%tokens]x{QH}x{D}xf32>")
    t.append(f"""    }} else {{
      scf.if %live {{
        %kh = index.assume %kvh_value [range(%kvh_value, 0, {KVH - 1})] : index
        %row_bound = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
        %row = index.cast %row_bound : i32 to index
        %position_bound = scalar.assume %position_low [range(%position_low, 0, 262143)] : i32
        %position = index.cast %position_bound : i32 to index
        %padded = index.add %context, %c15 : index
        %blocks = index.div %padded, %c16 : index
        %k_plane = index.mul %layer, %c2 : index
        %k_offset = func.call @g_kv_offset(%origins, %row, %position, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
        %position_bytes_v = index.constant {POS_BYTES} : offset
        %plane_stride = index.scale %pool, %position_bytes_v : index, offset -> offset
        %v_offset = index.add %k_offset, %plane_stride : offset
        %k_cache = buffer.view %arena[%k_offset] : buffer -> view<{KVH}x{D}xf16>
        %v_cache = buffer.view %arena[%v_offset] : buffer -> view<{KVH}x{D}xf16>""")
    for i in range(n):
        t.append(f"""        %h{i} = scalar.fptrunc %r{i} : f32 to f16
        view.store %h{i}, %k_cache[%kh, {dims[i]}] : f16, view<{KVH}x{D}xf16>
{load(f"vv{i}", "v", "%kh", dims[i], "        ")}
        %vh{i} = scalar.fptrunc %vv{i} : f32 to f16
        view.store %vh{i}, %v_cache[%kh, {dims[i]}] : f16, view<{KVH}x{D}xf16>""")
    t.append("""      }
    }
  }
  kernel.return
}
""")
    return precise_rope("\n".join(t), rd, theta, factors or yarn)


def precise_rope(text, rd, theta, scaled=False):
    """A lifted position cap (choice context.kernel_max): qk_rope's angle by llama.cpp's f32 formula, correctly rounded constants (ggml-cuda rope: the f32 position
    times the f32 frequency powf(powf(base, -2/n_dims), i), a constant per pair; formats.rope_inv_freq_f32) and an FMA-pair reduction by
    2 pi, in place of exp(-i 2 ln(theta) / RD) and a single-product reduction (~0.03 rad off llama.cpp's angle at position 1048575,
    ~0.008 at 262143: kernel test qk_rope_highpos). The default cap returns TEXT unchanged; a lifted cap with SCALED
    (frequency factors or YaRN) is refused."""
    from formats import kernel_context, KERNEL_CONTEXT_DEFAULT
    if kernel_context() <= KERNEL_CONTEXT_DEFAULT:
        return text
    if scaled:   # frequency factors / YaRN keep the exp-based angle: no lifted cap for them until they have the exact one
        sys.exit("choice context.kernel_max above 262144: RoPE with frequency factors or YaRN has no llama.cpp f32-formula angle yet")
    import struct
    from formats import rope_inv_freq_f32
    f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]
    inv = rope_inv_freq_f32(theta, rd)
    two_pi = f32(2 * math.pi)
    consts = (f"  %two_pi_hi = scalar.constant {two_pi!r} : f32\n"
              f"  %two_pi_lo = scalar.constant {f32(2 * math.pi - two_pi)!r} : f32\n")
    anchor = "  %two_pi = scalar.constant 6.283185307179586 : f32\n"
    assert text.count(anchor) == 1, "qk_rope: one 2 pi constant"
    text = text.replace(anchor, anchor + consts)
    js = re.findall(r"%if(\d+) = scalar.expf<afn> %ex\1b : f32\n", text)
    assert js, "qk_rope: no exp-based frequency"
    for j in js:
        sel = [f"  %iv{j}_0 = scalar.constant {inv[0]!r} : f32"]
        for i in range(1, len(inv)):
            sel.append(f"  %ik{j}_{i} = scalar.constant {i} : i32\n  %ie{j}_{i} = scalar.cmpi eq, %li{j}, %ik{j}_{i} : i32\n"
                       f"  %ic{j}_{i} = scalar.constant {inv[i]!r} : f32\n  %iv{j}_{i} = scf.select %ie{j}_{i}, %ic{j}_{i}, %iv{j}_{i - 1} : f32")
        old_f = f"  %if{j} = scalar.expf<afn> %ex{j}b : f32\n"
        text = text.replace(old_f, "\n".join(sel) + f"\n  %if{j} = scalar.addf %iv{j}_{len(inv) - 1}, %zero_f : f32\n", 1)
        old_r = f"  %wr{j} = scalar.mulf %tf{j}, %two_pi : f32\n  %an{j} = scalar.subf %ra{j}, %wr{j} : f32\n"
        assert text.count(old_r) == 1, f"qk_rope: pair {j}'s reduction"
        text = text.replace(old_r, f"  %ntf{j} = scalar.negf %tf{j} : f32\n  %wr{j} = scalar.fmaf %ntf{j}, %two_pi_hi, %ra{j} : f32\n"
                                   f"  %an{j} = scalar.fmaf %ntf{j}, %two_pi_lo, %wr{j} : f32\n")
    return text


def listed(text, name, grid_rest):
    """Variant of a per-token kernel dispatched over the tokens in `list`
    (count read from a device buffer for indirect dispatch)."""
    a = text.index(f'kernel.def export("{name}")')
    b = text.index("launch(", a)
    header = f"""kernel.def export("{name}_listed") @{name}_listed(%count_buffer: buffer) {{
  %origin_c = index.constant 0 : offset
  %counts = buffer.view %count_buffer[%origin_c] : buffer -> view<1xi32>
  %word = view.load %counts[0] : view<1xi32> -> i32
  %bounded = scalar.assume %word [range(%word, 0, 8192)] : i32
  %count = index.cast %bounded : i32 to index
{grid_rest}
}} """
    body = text[b:]
    body = body.replace("launch(%tokens_arg: index, ", "launch(%tokens_arg: index, %list: buffer, ", 1)
    old_token = """  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index"""
    assert old_token in body
    body = body.replace(old_token, """  %slot = kernel.workgroup.id<x> : index
  %zero_l = index.constant 0 : offset
  %list_view = buffer.view %list[%zero_l] : buffer -> view<[%tokens]xi32>
  %bounded_slot = index.assume %slot [lt(%slot, %tokens)] : index
  %token32 = view.load %list_view[%bounded_slot] : view<[%tokens]xi32> -> i32
  %token_bound = scalar.assume %token32 [range(%token32, 0, 8191)] : i32
  %token_value = index.cast %token_bound : i32 to index
  %token = index.assume %token_value [lt(%token_value, %tokens)] : index""", 1)
    end = body.index("kernel.return\n}\n") + len("kernel.return\n}\n")
    return header + body[:end]


ALLRED_SETUP = "".join(f"""  %ad{d} = scalar.constant {d} : i32
  %adi{d} = index.constant {d} : index
  %aq{d} = index.div %lane, %adi{d} : index
  %ar{d}_2 = index.constant 2 : index
  %arm{d} = index.rem %aq{d}, %ar{d}_2 : index
  %ab{d} = index.cmp ne, %arm{d}, %c0 : index
""" for d in (16, 8, 4, 2, 1)) + "  %aw32 = scalar.constant 32 : i32\n"


def allreduce(vals, p, outs):
    """Wave sums of the U lane-partials `vals`, all of them in every lane (named `outs`): recursive halving (each
    step a lane keeps half and adds its xor-partner's half), plain xor steps once one value is left, then the
    all-gather that reverses the halving."""
    t, T, steps = [], len(vals), []
    for d in (16, 8, 4, 2, 1):
        if T > 1:
            h = T // 2
            nv = []
            for i in range(h):
                q = f"%{p}{d}_{i}"
                t.append(f"""      {q}s = scf.select %ab{d}, {vals[i]}, {vals[i + h]} : f32
      {q}k = scf.select %ab{d}, {vals[i + h]}, {vals[i]} : f32
      {q}r, {q}u = kernel.subgroup.shuffle<xor> {q}s, %ad{d}, %aw32 : f32, i32, i32
      {q} = scalar.addf {q}k, {q}r : f32""")
                nv.append(q)
            vals, T = nv, h
            steps.append(d)
        else:
            q = f"%{p}{d}p"
            t.append(f"""      {q}r, {q}u = kernel.subgroup.shuffle<xor> {vals[0]}, %ad{d}, %aw32 : f32, i32, i32
      {q} = scalar.addf {vals[0]}, {q}r : f32""")
            vals = [q]
    for d in reversed(steps):   # gather: the partner holds the other half of the next-larger block
        lo, hi = [], []
        for i, v in enumerate(vals):
            q = f"%{p}g{d}_{i}"
            t.append(f"""      {q}r, {q}u = kernel.subgroup.shuffle<xor> {v}, %ad{d}, %aw32 : f32, i32, i32
      {q}l = scf.select %ab{d}, {q}r, {v} : f32
      {q}h = scf.select %ab{d}, {v}, {q}r : f32""")
            lo.append(f"{q}l"); hi.append(f"{q}h")
        vals = lo + hi
    for o, v in zip(outs, vals):
        t.append(f"      {o} = scalar.addf {v}, %zero_f : f32")
    return "\n".join(t)


# Decode/verify attention: up to ATTN_MT tokens of one span per wave (1 = one token per workgroup). A verify epoch's
# tokens are consecutive positions of one row; with one token per workgroup each streamed the whole KV again and
# the per-wave loop is latency-bound, so a depth-7 verify at 32k cost 8 decode attentions (Qwen3-8B: drafting at
# 7.7 tok/s against 19.6 undrafted). Exact: every token keeps its own split range, key masks, block partition and
# operation order (blocks with none of its keys leave its state untouched), so its result is bit-identical.
# From ATTN_MT_FROM on (shorter contexts keep one token per workgroup: few keys per split, and the group's serial
# work in one wave measured ~3 % slower drafted decode at short context on Qwen3-8B). attn_rules.multi_token decides.


def multi_token_split(text, P, U, T, until=None):
    """`P`_attention_split with a multi-token path: when the T epoch tokens of this token's aligned group are live,
    of one row and at consecutive positions (a verify span), the group's first workgroup computes all T (one K/V
    load per key for the T queries of its head) and the others exit; any other token takes the per-token path. `until`: from this
    position on the per-token path (the K/V-once body) is faster than the span path: the whole group must lie below it (a token
    then takes the same arithmetic alone and in a span: the span path equals the per-head body, not the K/V-once body)."""
    a = text.index(f'kernel.def export("{P}_attention_split")')
    b = text.index("  kernel.return\n}\n", a)
    k = text[a:b]
    S = int(re.search(r"%cS = index.constant (\d+) : index", k).group(1))
    anchor = "  %live = scalar.andi %live_token, %needed : i1\n  scf.if %live {\n"
    assert k.count(anchor) == 1, "multi_token_split: anchor"
    vt, ht = "vector<4xf32>", "vector<4xf16>"
    scale = re.search(r"%scale = scalar.constant (\S+) : f32", k).group(1)   # the per-token path's (a kit may change it)
    assert "%position32 = view.load %info_view[%token, 1]" in k, "multi_token_split: position"

    def group(p, ind):
        """Row, position and liveness of the group's T tokens (clamped to the last token)."""
        return "\n".join(f"""{ind}%{p}_tr{j} = index.add %sg_base, %c{j}u : index
{ind}%{p}_in{j} = index.cmp ult, %{p}_tr{j}, %tokens : index
{ind}%{p}_tc{j} = index.min %{p}_tr{j}, %sg_last : index
{ind}%{p}_t{j} = index.assume %{p}_tc{j} [range(%{p}_tc{j}, 0, 8191), lt(%{p}_tc{j}, %tokens)] : index
{ind}%{p}_row{j} = view.load %info_view[%{p}_t{j}, 0] : view<[%tokens]x4xi32> -> i32
{ind}%{p}_pos{j} = view.load %info_view[%{p}_t{j}, 1] : view<[%tokens]x4xi32> -> i32
{ind}%{p}_live{j} = view.load %info_view[%{p}_t{j}, 2] : view<[%tokens]x4xi32> -> i32""" for j in range(T))
    # Below ATTN_MT_FROM (this token's own position) the group is not read: short contexts pay one compare.
    sg_own, sg_first = ("%sg_own_far", "%sg_far") if until is None else ("%sg_own_ge", "%sg_far_ge")   # unchanged text without `until`
    if until is None:
        sg_until_own = sg_until_first = ""
    else:
        sg_until_own = (f"  %sg_to = scalar.constant {until} : i32\n  %sg_own_lt = scalar.cmpi slt, %position32, %sg_to : i32\n"
                        "  %sg_sl = scalar.cmpi ne, %sliding, %c0_i32 : i32\n  %sg_own_ok = scalar.ori %sg_own_lt, %sg_sl : i1\n"
                        "  %sg_own_far = scalar.andi %sg_own_ge, %sg_own_ok : i1\n")   # sliding layers never reach the K/V-once body's visible-key count
        sg_until_first = (f"    %sg_to_first = scalar.constant {until - (T - 1)} : i32\n    %sg_first_lt = scalar.cmpi slt, %sg_pos0, %sg_to_first : i32\n"
                          "    %sg_first_ok = scalar.ori %sg_first_lt, %sg_sl : i1\n    %sg_far = scalar.andi %sg_far_ge, %sg_first_ok : i1\n")   # the whole group below `until`: a token's arithmetic never depends on its span
    det = [f"""  %live = scalar.andi %live_token, %needed : i1
  // multi-token path: this token's aligned group of {T}
  %sg_true = scalar.constant true : i1
  %sg_false = scalar.constant false : i1
  %sg_cT = index.constant {T} : index
  %sg_rem = index.rem %token, %sg_cT : index
  %sg_base = index.sub %token, %sg_rem : index
  %sg_leader = index.cmp eq, %sg_rem, %c0 : index
  %sg_last = index.sub %tokens, %c1 : index
  %sg_from = scalar.constant {ATTN_MT_FROM} : i32
  {sg_own} = scalar.cmpi sge, %position32, %sg_from : i32
{sg_until_own}  %sg_uniform = scf.if %sg_own_far -> (i1) {{
{group("sg", "    ")}"""]
    for j in range(T):
        det.append(f"""    %sg_lv{j} = scalar.cmpi ne, %sg_live{j}, %c0_i32 : i32
    %sg_rq{j} = scalar.cmpi eq, %sg_row{j}, %sg_row0 : i32
    %sg_jc{j} = scalar.constant {j} : i32
    %sg_pe{j} = scalar.addi %sg_pos0, %sg_jc{j} : i32
    %sg_pq{j} = scalar.cmpi eq, %sg_pos{j}, %sg_pe{j} : i32
    %sg_a{j} = scalar.andi %sg_in{j}, %sg_lv{j} : i1
    %sg_b{j} = scalar.andi %sg_a{j}, %sg_rq{j} : i1
    %sg_ok{j} = scalar.andi %sg_b{j}, %sg_pq{j} : i1
    %sg_u{j} = scalar.andi {'%sg_true' if j == 0 else f'%sg_u{j - 1}'}, %sg_ok{j} : i1""")
    det.append(f"""    {sg_first} = scalar.cmpi sge, %sg_pos0, %sg_from : i32
{sg_until_first}    %sg_all = scalar.andi %sg_u{T - 1}, %sg_far : i1
    scf.yield %sg_all : i1
  }} else {{
    scf.yield %sg_false : i1
  }}
  %sg_split = scalar.xori %sg_uniform, %sg_true : i1
  %single_live = scalar.andi %live, %sg_split : i1
  %mt_go = scalar.andi %sg_uniform, %sg_leader : i1
  scf.if %single_live {{
""")
    k = k.replace(anchor, "\n".join(det), 1)
    m = [f"""  scf.if %mt_go {{
{group("mg", "    ")}
    %mt_row_b = scalar.assume %mg_row0 [range(%mg_row0, 0, 2147483646)] : i32
    %mt_row = index.cast %mt_row_b : i32 to index
    %mt_padded = index.add %context, %c15 : index
    %mt_blocks = index.div %mt_padded, %c16 : index
    %mt_k_plane = index.mul %layer, %c2 : index
    %mt_pbytes = index.constant {POS_BYTES} : offset
    %mt_plane_stride = index.scale %pool, %mt_pbytes : index, offset -> offset
    %mt_is_sl = scalar.cmpi ne, %sliding, %c0_i32 : i32
    %mt_huge = index.constant 1073741824 : index
    %mt_q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x32x4xf32>
    %mt_scale = scalar.constant {scale} : f32
    %mt_scale_v = vector.splat %mt_scale : {vt}
    %mt_zero4 = vector.splat %zero_f : {vt}"""]
    for j in range(T):
        m.append(f"""    %mt_pb{j} = scalar.assume %mg_pos{j} [range(%mg_pos{j}, 0, 262143)] : i32
    %mt_p{j} = index.cast %mt_pb{j} : i32 to index
    %mt_far{j} = index.cmp uge, %mt_p{j}, %window : index
    %mt_uw{j} = scalar.andi %mt_is_sl, %mt_far{j} : i1
    %mt_ws{j} = index.sub %mt_p{j}, %window_less : index
    %mt_wls{j} = scf.select %mt_uw{j}, %mt_ws{j}, %c0 : index
    %mt_wl{j} = index.assume %mt_wls{j} [range(%mt_wls{j}, 0, 262143)] : index
    %mt_end{j} = index.add %mt_p{j}, %c1 : index
    %mt_visv{j} = index.sub %mt_end{j}, %mt_wl{j} : index
    %mt_vis{j} = index.assume %mt_visv{j} [range(%mt_visv{j}, 1, 262144)] : index
    %mt_se{j} = func.call @{P}_split_count(%mt_vis{j}) : (index) -> (index)
    %mt_act{j} = index.cmp ult, %split, %mt_se{j} : index
    %mt_sl{j} = index.sub %mt_se{j}, %c1 : index
    %mt_pp{j} = index.add %mt_vis{j}, %mt_sl{j} : index
    %mt_per{j} = index.div %mt_pp{j}, %mt_se{j} : index
    %mt_sr{j} = index.mul %split, %mt_per{j} : index
    %mt_st{j} = index.min %mt_sr{j}, %mt_vis{j} : index
    %mt_spr{j} = index.add %mt_sr{j}, %mt_per{j} : index
    %mt_sp{j} = index.min %mt_spr{j}, %mt_vis{j} : index
    %mt_lo0{j} = index.add %mt_wl{j}, %mt_st{j} : index
    %mt_hi0{j} = index.add %mt_wl{j}, %mt_sp{j} : index
    %mt_lo{j} = scf.select %mt_act{j}, %mt_lo0{j}, %mt_huge : index
    %mt_hi{j} = scf.select %mt_act{j}, %mt_hi0{j}, %c0 : index
    %mt_qr{j} = vector.load %mt_q_view[%mg_t{j}, %bounded_head, %lane, %c0] : view<[%tokens]x{QH}x32x4xf32> -> {vt}
    %mt_q{j} = vector.mulf %mt_qr{j}, %mt_scale_v : {vt}""")
    lo, hi = "%mt_lo0", "%mt_hi0"
    m.append("    %mt_lou0 = index.add %mt_lo0, %c0 : index\n    %mt_hiu0 = index.add %mt_hi0, %c0 : index")
    for j in range(1, T):
        m.append(f"    %mt_lou{j} = index.min %mt_lou{j - 1}, %mt_lo{j} : index\n    %mt_hiu{j} = index.max %mt_hiu{j - 1}, %mt_hi{j} : index")
    iters = ", ".join(f"%mm{j} = %neg_big : f32, %ml{j} = %zero_f : f32, %ma{j} = %mt_zero4 : {vt}" for j in range(T))
    rtypes = ", ".join(f"f32, f32, {vt}" for _ in range(T))
    outs = ", ".join(f"%mfm{j}, %mfl{j}, %mfa{j}" for j in range(T))
    m.append(f"""    %mt_lo_q = index.div %mt_lou{T - 1}, %cU : index
    %mt_lo_al = index.mul %mt_lo_q, %cU : index
    {outs} = scf.for %mj = [%mt_lo_al to %mt_hiu{T - 1} step %cU]({iters}) -> ({rtypes}) {{
      %mkb = func.call @g_kv_offset(%origins, %mt_row, %mj, %mt_blocks, %mt_k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
      %mjend = index.add %mj, %cU : index""")
    for i in range(U):
        m.append(f"""      %mkey{i} = index.add %mj, %c{i}u : index
      %mkd{i} = index.constant {i * POS_BYTES} : offset
      %mko{i} = index.add %mkb, %mkd{i} : offset
      %mkc{i} = buffer.view %arena[%mko{i}] : buffer -> view<{KVH}x32x4xf16>
      %mkh{i} = vector.load %mkc{i}[%kv_head, %lane, %c0] : view<{KVH}x32x4xf16> -> {ht}
      %mk{i} = vector.extf %mkh{i} : {ht} to {vt}
      %mvo{i} = index.add %mko{i}, %mt_plane_stride : offset
      %mvc{i} = buffer.view %arena[%mvo{i}] : buffer -> view<{KVH}x32x4xf16>
      %mvh{i} = vector.load %mvc{i}[%kv_head, %lane, %c0] : view<{KVH}x32x4xf16> -> {ht}
      %mv{i} = vector.extf %mvh{i} : {ht} to {vt}""")
    yields = []
    for j in range(T):
        for i in range(U):
            m.append(f"""      %mokl{j}_{i} = index.cmp uge, %mkey{i}, %mt_lo{j} : index
      %mokh{j}_{i} = index.cmp ult, %mkey{i}, %mt_hi{j} : index
      %mok{j}_{i} = scalar.andi %mokl{j}_{i}, %mokh{j}_{i} : i1
      %mprod{j}_{i} = vector.mulf %mt_q{j}, %mk{i} : {vt}
      %mpart{j}_{i} = vector.reduce<addf> %mprod{j}_{i}, %zero_f : {vt}, f32""")
        m.append(allreduce([f"%mpart{j}_{i}" for i in range(U)], f"mar{j}x", [f"%msr{j}_{i}" for i in range(U)]))
        prev = f"%mm{j}"
        for i in range(U):
            m.append(f"""      %ms{j}_{i} = scf.select %mok{j}_{i}, %msr{j}_{i}, %neg_big : f32
      %mmx{j}_{i} = scalar.maxnumf {prev}, %ms{j}_{i} : f32""")
            prev = f"%mmx{j}_{i}"
        m.append(f"""      %mshift{j} = scalar.subf %mm{j}, {prev} : f32
      %malpha{j} = scalar.expf<afn> %mshift{j} : f32
      %mls{j} = scalar.mulf %ml{j}, %malpha{j} : f32
      %mav{j} = vector.splat %malpha{j} : {vt}
      %macs{j} = vector.mulf %ma{j}, %mav{j} : {vt}""")
        pl, pa = f"%mls{j}", f"%macs{j}"
        for i in range(U):
            m.append(f"""      %md{j}_{i} = scalar.subf %ms{j}_{i}, {prev} : f32
      %mp{j}_{i} = scalar.expf<afn> %md{j}_{i} : f32
      %mla{j}_{i} = scalar.addf {pl}, %mp{j}_{i} : f32
      %mpv{j}_{i} = vector.splat %mp{j}_{i} : {vt}
      %maa{j}_{i} = vector.fmaf %mpv{j}_{i}, %mv{i}, {pa} : {vt}""")
            pl, pa = f"%mla{j}_{i}", f"%maa{j}_{i}"
        m.append(f"""      %mbr1{j} = index.cmp ult, %mj, %mt_hi{j} : index
      %mbr2{j} = index.cmp ugt, %mjend, %mt_lo{j} : index
      %mbr{j} = scalar.andi %mbr1{j}, %mbr2{j} : i1
      %mnm{j} = scf.select %mbr{j}, {prev}, %mm{j} : f32
      %mnl{j} = scf.select %mbr{j}, {pl}, %ml{j} : f32
      %mna{j} = scf.select %mbr{j}, {pa}, %ma{j} : {vt}""")
        yields += [f"%mnm{j}", f"%mnl{j}", f"%mna{j}"]
    m.append(f"      scf.yield {', '.join(yields)} : {rtypes}\n    }}")
    m.append(f"""    %mt_acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x32x4xf32>
    %mt_ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
    %mt_first = index.cmp eq, %lane, %c0 : index""")
    for j in range(T):
        m.append(f"""    scf.if %mt_act{j} {{
      vector.store %mfa{j}, %mt_acc_view[%mg_t{j}, %bounded_head, %split, %lane, %c0] : {vt}, view<[%tokens]x{QH}x{S}x32x4xf32>
      scf.if %mt_first {{
        view.store %mfm{j}, %mt_ml_view[%mg_t{j}, %bounded_head, %split, 0] : f32, view<[%tokens]x{QH}x{S}x2xf32>
        view.store %mfl{j}, %mt_ml_view[%mg_t{j}, %bounded_head, %split, 1] : f32, view<[%tokens]x{QH}x{S}x2xf32>
      }}
    }}""")
    m.append("  }\n")
    return text[:a] + k + "\n".join(m) + text[b:]


def gqa_split(text, P, S, twin=False):
    """Decode split kernel that loads each key's K and V once for all G query heads of its KV head. The per-head kernel gave
    every query head its own wave (G waves read the same K/V rows through the cache: kv8 reached ~180 GB/s, kv4 ~80). Here
    wave w of workgroup z is split slot k = z * G + w of the same layout (same key range, same 16-key blocks, same
    butterfly and online-softmax order per head, so every partial is bit-identical) and runs all G heads of the group
    over it. The partial buffers and the combine kernel are unchanged. It has G times fewer waves and G times more work
    per wave, which loses at short context (kv8, nodraft: decode -3 %, 2k -1.5 %, 4 streams -2 %) and wins at long (32k
    +14 %): contexts with fewer than ATTN_GQA_FROM visible keys run the per-head body that stays in the else branch."""
    U = min(attn_rules.gqa_u(twin), UNROLL)   # keys per block of this body (8: the K/V rows in flight for G heads fit the registers)
    a = text.index(f'kernel.def export("{P}_attention_split")')
    b = text.index(f'kernel.def export("{P}_attention_combine")', a)
    k = text[a:b]
    o0 = k.index("    %active_split = index.cmp ult, %split, %s_eff : index\n")
    o1 = k.index("    }\n    }\n  }\n  kernel.return") + len("    }\n    }\n")
    old = k[o0:o1]
    assert "%q_view = buffer.view %q[%zero]" in old
    scale = re.search(r"%scale = scalar.constant (\S+) : f32", old).group(1)   # the per-head body's (a kit may change it; D != 128 is fixed by the caller)
    t = [f"""    %cgqa = index.constant {attn_rules.ATTN_GQA_FROM} : index
    %use_gqa = index.cmp uge, %visible, %cgqa : index
    %gq = index.constant {G} : index
    scf.if %use_gqa {{
    %gslot = index.madd %split_id, %gq, %wave : index
    %active_g = index.cmp ult, %gslot, %s_eff : index
    scf.if %active_g {{
    %gs = index.assume %gslot [range(%gslot, 0, {S - 1})] : index
    %s_less = index.sub %s_eff, %c1 : index
    %per_padded = index.add %visible, %s_less : index
    %per = index.div %per_padded, %s_eff : index
    %start_raw = index.mul %gs, %per : index
    %start = index.min %start_raw, %visible : index
    %stop_raw = index.add %start_raw, %per : index
    %stop = index.min %stop_raw, %visible : index"""]
    t.append(f"""    %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x32x4xf32>
    %scale = scalar.constant {scale} : f32
    %scale_v = vector.splat %scale : vector<4xf32>
    %zero4 = vector.splat %zero_f : vector<4xf32>""")
    for h in range(G):
        t.append(f"""    %hc{h} = index.constant {h} : index
    %head{h}_raw = index.madd %kv_head, %cg, %hc{h} : index
    %head{h} = index.assume %head{h}_raw [range(%head{h}_raw, 0, {QH - 1})] : index
    %q_raw{h} = vector.load %q_view[%token, %head{h}, %lane, %c0] : view<[%tokens]x{QH}x32x4xf32> -> vector<4xf32>
    %q4_{h} = vector.mulf %q_raw{h}, %scale_v : vector<4xf32>""")
    t.append(f"""    %lo_abs = index.add %window_low, %start : index
    %hi_abs = index.add %window_low, %stop : index
    %cUg = index.constant {U} : index
    %lo_q = index.div %lo_abs, %cUg : index
    %lo_al = index.mul %lo_q, %cUg : index""")
    fin = "".join(f"%mf_{h}, %lf_{h}, %af_{h}, " for h in range(G)).rstrip(", ")
    args = ", ".join(f"%m_{h} = %neg_big : f32, %l_{h} = %zero_f : f32, %acc_{h} = %zero4 : vector<4xf32>" for h in range(G))
    types = ", ".join(["f32, f32, vector<4xf32>"] * G)
    t.append(f"    {fin} = scf.for %j = [%lo_al to %hi_abs step %cUg]({args}) -> ({types}) {{")
    t.append("""      %kb_off = func.call @g_kv_offset(%origins, %row, %j, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)""")
    for i in range(U):
        t.append(f"""      %key{i}_raw = index.add %j, %c{i}u : index
      %okl{i} = index.cmp uge, %key{i}_raw, %lo_abs : index
      %okh{i} = index.cmp ult, %key{i}_raw, %hi_abs : index
      %ok{i} = scalar.andi %okl{i}, %okh{i} : i1
      %kd{i} = index.constant {i * POS_BYTES} : offset
      %ko{i} = index.add %kb_off, %kd{i} : offset
      %kc{i} = buffer.view %arena[%ko{i}] : buffer -> view<{KVH}x32x4xf16>
      %kh{i} = vector.load %kc{i}[%kv_head, %lane, %c0] : view<{KVH}x32x4xf16> -> vector<4xf16>
      %vo{i} = index.add %ko{i}, %plane_stride : offset
      %vc{i} = buffer.view %arena[%vo{i}] : buffer -> view<{KVH}x32x4xf16>
      %vh{i} = vector.load %vc{i}[%kv_head, %lane, %c0] : view<{KVH}x32x4xf16> -> vector<4xf16>
      %k{i} = vector.extf %kh{i} : vector<4xf16> to vector<4xf32>
      %v{i} = vector.extf %vh{i} : vector<4xf16> to vector<4xf32>""")
    yields = []
    for h in range(G):
        for i in range(U):
            t.append(f"""      %prod{i}_{h} = vector.mulf %q4_{h}, %k{i} : vector<4xf32>
      %part{i}_{h} = vector.reduce<addf> %prod{i}_{h}, %zero_f : vector<4xf32>, f32""")
        t.append(allreduce([f"%part{i}_{h}" for i in range(U)], f"ar{h}_", [f"%sr{i}_{h}" for i in range(U)]))
        for i in range(U):
            t.append(f"      %s{i}_{h} = scf.select %ok{i}, %sr{i}_{h}, %neg_big : f32")
        prev = f"%m_{h}"
        for i in range(U):
            t.append(f"      %mx{i}_{h} = scalar.maxnumf {prev}, %s{i}_{h} : f32"); prev = f"%mx{i}_{h}"
        t.append(f"""      %m_shift_{h} = scalar.subf %m_{h}, {prev} : f32
      %alpha_{h} = scalar.expf<afn> %m_shift_{h} : f32
      %l_scaled_{h} = scalar.mulf %l_{h}, %alpha_{h} : f32
      %alpha_v_{h} = vector.splat %alpha_{h} : vector<4xf32>
      %acc_s_{h} = vector.mulf %acc_{h}, %alpha_v_{h} : vector<4xf32>""")
        pl, pa = f"%l_scaled_{h}", f"%acc_s_{h}"
        for i in range(U):
            t.append(f"""      %d{i}_{h} = scalar.subf %s{i}_{h}, {prev} : f32
      %p{i}_{h} = scalar.expf<afn> %d{i}_{h} : f32
      %la{i}_{h} = scalar.addf {pl}, %p{i}_{h} : f32
      %pv{i}_{h} = vector.splat %p{i}_{h} : vector<4xf32>
      %aa{i}_{h} = vector.fmaf %pv{i}_{h}, %v{i}, {pa} : vector<4xf32>"""); pl, pa = f"%la{i}_{h}", f"%aa{i}_{h}"
        yields += [prev, pl, pa]
    t.append(f"      scf.yield {', '.join(yields)} : {types}")
    t.append("    }")
    t.append(f"""    %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x32x4xf32>
    %first = index.cmp eq, %lane, %c0 : index
    %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>""")
    for h in range(G):
        t.append(f"""    vector.store %af_{h}, %acc_view[%token, %head{h}, %gs, %lane, %c0] : vector<4xf32>, view<[%tokens]x{QH}x{S}x32x4xf32>
    scf.if %first {{
      view.store %mf_{h}, %ml_view[%token, %head{h}, %gs, 0] : f32, view<[%tokens]x{QH}x{S}x2xf32>
      view.store %lf_{h}, %ml_view[%token, %head{h}, %gs, 1] : f32, view<[%tokens]x{QH}x{S}x2xf32>
    }}""")
    t.append("    }\n    } else {\n" + old + "    }\n")
    k = k[:o0] + "\n".join(t) + k[o1:]
    return text[:a] + k + text[b:]


KV_PF = int(os.environ.get("ATTN_KV_PF", "0") or 0)   # choice decode.attn.kv_prefetch: 1 next block's KV offset, 2 also its K / V rows (per-head body)


def gqa_d256_nodraft(d):
    """Choice decode.attn.kv_once.d256_nodraft: head_dim 256 non-drafting packages carry the K/V-once body too (attn_rules.gqa gives
    head_dim 256 to drafting packages only)."""
    return d == 256 and not gen_draft.enabled() and attn_rules.ATTN_GQA and os.environ.get("ATTN_GQA_D256_ND", "0") == "1"


COMBINE_U = int(os.environ.get("ATTN_COMBINE_U", "1") or 1)   # choice decode.attn.combine_unroll


def combine_unroll(text, P, U):
    """COMBINE_U (choice decode.attn.combine_unroll): the decode combine kernel's two loops over the splits (max, then the weighted
    sum) take U splits per iteration (a step-1 loop does the rest): every copy's loads and exponentials are issued first, then the
    copies' chained updates in split order, so the arithmetic and its order are unchanged while U splits' loads are in flight."""
    a = text.index(f'kernel.def export("{P}_attention_combine")')
    b = text.index("  kernel.return\n}\n", a)
    k = text[a:b]
    head = re.compile(r"^(?P<ind> *)(?P<res>%\w+(?:, %\w+)*) = scf\.for %s = \[%c0 to %s_eff step %c1\]\((?P<args>[^)]*)\) -> \((?P<tys>[^)]*)\) \{\n", re.M)
    n = 0
    for m in list(head.finditer(k))[::-1]:
        ind = m.group("ind")
        end = k.index(f"\n{ind}}}\n", m.end())
        body = k[m.end():end + 1].rstrip("\n").split("\n")
        assert body[-1].strip().startswith("scf.yield "), body[-1]
        yv = [x.strip() for x in body[-1].strip()[len("scf.yield "):].split(":")[0].split(",")]
        body = body[:-1]
        iters = [x.split("=")[0].strip() for x in m.group("args").split(",")]
        inits = [x.split("=")[1].strip() for x in m.group("args").split(",")]
        defs = [re.match(r"^\s*(%\w+(?:, %\w+)*) = ", ln) for ln in body]
        dep = set(iters)
        chained = []
        for ln, d in zip(body, defs):
            uses = set(re.findall(r"%\w+", ln.split(" = ", 1)[1] if d else ln))
            c = bool(uses & dep)
            chained.append(c)
            if c and d:
                dep |= {x.strip() for x in d.group(1).split(",")}
        names = {x.strip() for d in defs if d for x in d.group(1).split(",")}
        pre, post, cur = [], [], list(iters)
        for j in range(U):
            ren = {x: f"{x}_u{j}" for x in names}
            ren.update({"%s": f"%cu_s{j}"})
            ren.update(dict(zip(iters, cur)))
            sub = lambda ln: re.sub(r"%\w+", lambda t: ren.get(t.group(0), t.group(0)), ln)
            pre.append(f"{ind}  %cu_s{j} = index.add %cu_base, %cu_c{j} : index")
            for ln, c in zip(body, chained):
                (post if c else pre).append(sub(ln))
            cur = [ren.get(y, y) for y in yv]
        tys = m.group("tys")
        main = [f"{ind}%cu_n{n} = index.div %s_eff, %cu_cU : index", f"{ind}%cu_main{n} = index.mul %cu_n{n}, %cu_cU : index",
                f"{ind}%cu_r{n} = scf.for %cu_base = [%c0 to %cu_main{n} step %cu_cU]({', '.join(f'{i}_m = {v}' for i, v in zip(iters, inits))}) -> ({tys}) {{"]
        main = [main[0], main[1], main[2].replace(f"%cu_r{n} =", ", ".join(f"%cu_r{n}_{i}" for i in range(len(iters))) + " =")]
        # inside the main loop the chain starts from the loop's own iteration values
        mren = {i: f"{i}_m" for i in iters}
        fix = lambda ln: re.sub(r"%\w+", lambda t: mren.get(t.group(0), t.group(0)), ln)
        main += [fix(x) for x in pre + post] + [f"{ind}  scf.yield {', '.join(fix(c) for c in cur)} : {tys}", f"{ind}}}"]
        rest = m.group(0).replace("[%c0 to %s_eff", f"[%cu_main{n} to %s_eff", 1)
        args2 = ", ".join(f"{i} = %cu_r{n}_{q} : {v.split(':', 1)[1].strip()}" for q, (i, v) in enumerate(zip(iters, inits)))
        rest = rest.replace(f"({m.group('args')})", f"({args2})", 1)
        k = k[:m.start()] + "\n".join(main) + "\n" + rest + k[m.end():]
        n += 1
    assert n == 2, n
    consts = f"  %cu_cU = index.constant {U} : index\n" + "".join(f"  %cu_c{j} = index.constant {j} : index\n" for j in range(U))
    first = k.index("  %c0 = index.constant 0 : index\n") + len("  %c0 = index.constant 0 : index\n")
    k = k[:first] + consts + k[first:]
    return text[:a] + k + text[b:]


def kv_prefetch(text, P):
    """KV_PF (choice decode.attn.kv_prefetch): every key-block loop of the decode split kernel (per-head body and the
    K/V-once body) carries the next block's KV offset as a loop value, so a block's page-table lookup (two dependent loads) is
    issued one block ahead instead of in front of that block's K/V loads. The offsets, keys and arithmetic are unchanged."""
    a = text.index(f'kernel.def export("{P}_attention_split")')
    b = text.index(f'kernel.def export("{P}_attention_combine")', a)
    k = text[a:b]
    call = ("%kb_off = func.call @g_kv_offset(%origins, %row, %j, %blocks, %k_plane, %pool) : "
            "(buffer, index, index, index, index, index) -> (offset)")
    loop = re.compile(r"^( *)(.+?) = scf\.for %j = \[%lo_al to %hi_abs step (%cU\w*)\]\((.*)\) -> \((.*)\) \{\n( *)"
                      + re.escape(call) + r"\n", re.M)
    ofs = lambda j: (f"func.call @g_kv_offset(%origins, %row, {j}, %blocks, %k_plane, %pool) : "
                     "(buffer, index, index, index, index, index) -> (offset)")
    out, pos, n = [], 0, 0
    for m in loop.finditer(k):
        ind, fin, step, args, types, bind = m.groups()
        n += 1
        pre = f"{ind}%kbf_lo{n} = index.min %lo_al, %position : index\n{ind}%kbf_first{n} = {ofs(f'%kbf_lo{n}')}\n"
        head = (f"{ind}{fin}, %kbf_unused{n} = scf.for %j = [%lo_al to %hi_abs step {step}]({args}, %kb_off = %kbf_first{n} : offset)"
                f" -> ({types}, offset) {{\n")
        nxt = (f"{bind}%kbf_jr = index.add %j, {step} : index\n{bind}%kbf_ok = index.cmp ult, %kbf_jr, %hi_abs : index\n"
               f"{bind}%kbf_j = scf.select %kbf_ok, %kbf_jr, %j : index\n{bind}%kbf_nx = {ofs('%kbf_j')}\n")
        y = k.index(f"\n{bind}scf.yield ", m.end()) + 1
        ye = k.index("\n", y)
        vals, tys = k[y:ye].split(" : ", 1)
        body = k[m.end():y]
        if KV_PF >= 2 and step == "%cU":   # the per-head body: the next block's K / V rows too (loop values)
            kl = list(re.finditer(r"^ *%([kv])h(\d+) = vector\.load %\1c\2\[(.*)\] : (view<[^>]*>) -> (vector<\d+xf16>)\n", body, re.M))
            kd = dict(re.findall(r"^ *%kd(\d+) = index\.constant (\d+) : offset$", body, re.M))
            assert kl and len(kl) == 2 * len(kd), "kv_prefetch: K / V loads"
            body = re.sub(r"^ *%[kv]h\d+ = vector\.load %[kv]c\d+\[.*\n", "", body, flags=re.M)
            vt = kl[0].group(5)
            keys = sorted(kd, key=int)
            loads = lambda p, base, ind: "".join(
                f"{ind}%{p}ko{i} = index.add {base}, %kbq_d{i}_{n} : offset\n"
                f"{ind}%{p}kc{i} = buffer.view %arena[%{p}ko{i}] : buffer -> {kl[0].group(4)}\n"
                f"{ind}%{p}k{i} = vector.load %{p}kc{i}[{kl[0].group(3)}] : {kl[0].group(4)} -> {vt}\n"
                f"{ind}%{p}vo{i} = index.add %{p}ko{i}, %plane_stride : offset\n"
                f"{ind}%{p}vc{i} = buffer.view %arena[%{p}vo{i}] : buffer -> {kl[0].group(4)}\n"
                f"{ind}%{p}v{i} = vector.load %{p}vc{i}[{kl[0].group(3)}] : {kl[0].group(4)} -> {vt}\n" for i in keys)
            pre += "".join(f"{ind}%kbq_d{i}_{n} = index.constant {kd[i]} : offset\n" for i in keys) + loads(f"kbq{n}_", f"%kbf_first{n}", ind)
            fin_kv = ", ".join(f"%kbq_uk{i}_{n}, %kbq_uv{i}_{n}" for i in keys)
            head = head.replace(" = scf.for %j", f", {fin_kv} = scf.for %j", 1).replace(
                " : offset) -> (", " : offset, " + ", ".join(f"%kh{i} = %kbq{n}_k{i} : {vt}, %vh{i} = %kbq{n}_v{i} : {vt}" for i in keys) + ") -> (", 1)
            head = head[:head.rindex(") {")] + ", " + ", ".join([vt] * 2 * len(keys)) + ") {\n"
            nxt += loads("kbn_", "%kbf_nx", bind)
            vals += ", %kbf_nx, " + ", ".join(f"%kbn_k{i}, %kbn_v{i}" for i in keys)
            tys += ", offset, " + ", ".join([vt] * 2 * len(keys))
        else:
            vals, tys = vals + ", %kbf_nx", tys + ", offset"
        out.append(k[pos:m.start()] + pre + head + nxt + body + f"{vals} : {tys}")
        pos = ye
    assert n >= 1, "kv_prefetch: no paged key-block loop"
    k = "".join(out) + k[pos:]
    return text[:a] + k + text[b:]


def attention_twin(dec, S):
    """g_attention_split_rdna4: the gfx12 twin of the decode split kernel, emitted only where a per-target choice (loom-kb
    per_target: ATTN_GQA_D256__RDNA4 or ATTN_FULL_BLOCKS__RDNA4) makes its body differ from the gfx11 kernel `dec`; dual_target.py selects it on gfx12."""
    if os.environ.get("LOOM_RDNA4", "1").strip().lower() in ("0", "off", "no", "false"):
        return ""
    a = 'kernel.def export("g_attention_split")'
    t, _, _ = attention_text(S, "g", twin=True)
    k = lambda x: x[x.index(a):x.index('kernel.def export("g_attention_combine")', x.index(a))]
    return "\n" + twin_names(k(t)) if k(t) != k(dec) else ""


# The split kernel's layer assumption (historically [0, 51]). A Gemma-4 assistant launches it from its propose program with
# the target's LAST layers (L-2, L-1); on gfx12 the checker proves layer 59 of a 60-layer target (31B) outside [0, 51] and
# refuses the package. Widened only for assistant builds of targets deeper than 52 layers: every other program is unchanged.
SPLIT_LAYER_MAX = max(51, L - 1) if gen_draft.enabled() and gen_draft.DRAFT.get("kind") == "assist" else 51


def attention_text(S, P, twin=False):
    """Split-K causal GQA attention: workgroup (token, KV head, split) of 16
    waves, wave w = query head 16*kv + w, lane l = dims 4l..4l+3. Sliding
    layers see the last 2048 positions (including the current one). The
    combine kernel folds the splits and applies the sigmoid output gate."""
    U = UNROLL
    body = []
    pa = attn_rules.paged(U)
    if pa:   # absolute U-aligned key blocks lie in one 16-position KV page: one page lookup per block
        body.append(f"""      %kb_off = func.call @g_kv_offset(%origins, %row, %j, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)""")
    for i in range(U):
        body.append((f"""      %key{i}_raw = index.add %j, %c{i}u : index
      %okl{i} = index.cmp uge, %key{i}_raw, %lo_abs : index
      %okh{i} = index.cmp ult, %key{i}_raw, %hi_abs : index
      %ok{i} = scalar.andi %okl{i}, %okh{i} : i1
      %kd{i} = index.constant {i * POS_BYTES} : offset
      %ko{i} = index.add %kb_off, %kd{i} : offset""" if pa else f"""      %key{i}_raw = index.add %j, %c{i}u : index
      %ok{i} = index.cmp ult, %key{i}_raw, %stop : index
      %key{i}_c = scf.select %ok{i}, %key{i}_raw, %j : index
      %kp{i} = index.add %window_low, %key{i}_c : index
      %ko{i} = func.call @g_kv_offset(%origins, %row, %kp{i}, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)""") + f"""
      %kc{i} = buffer.view %arena[%ko{i}] : buffer -> view<{KVH}x32x4xf16>
      %kh{i} = vector.load %kc{i}[%kv_head, %lane, %c0] : view<{KVH}x32x4xf16> -> vector<4xf16>
      %k{i} = vector.extf %kh{i} : vector<4xf16> to vector<4xf32>
      %vo{i} = index.add %ko{i}, %plane_stride : offset
      %vc{i} = buffer.view %arena[%vo{i}] : buffer -> view<{KVH}x32x4xf16>
      %vh{i} = vector.load %vc{i}[%kv_head, %lane, %c0] : view<{KVH}x32x4xf16> -> vector<4xf16>
      %v{i} = vector.extf %vh{i} : vector<4xf16> to vector<4xf32>""")
    ab = attn_rules.butterfly(U)
    for i in range(U):
        body.append(f"""      %prod{i} = vector.mulf %q4, %k{i} : vector<4xf32>
      %part{i} = vector.reduce<addf> %prod{i}, %zero_f : vector<4xf32>, f32""" + ("" if ab else f"""
      %sr{i} = kernel.subgroup.reduce<addf> %part{i} : f32"""))
    if ab:   # all U key scores of the block in one butterfly all-reduce (~2U shuffles instead of 5U)
        body.append(allreduce([f"%part{i}" for i in range(U)], "ar", [f"%sr{i}" for i in range(U)]))
    for i in range(U):
        body.append(f"""      %s{i} = scf.select %ok{i}, %sr{i}, %neg_big : f32""")
    # ATTN_ILP independent online-softmax chains per block (keys interleaved by halves), merged after the loop:
    # shorter dependent chains, more overlap in a latency-bound loop.
    ILP = attn_rules.ilp(U)
    yields = []
    for c in range(ILP):
        sx = "" if c == 0 else str(c + 1)
        keys = list(range(c * U // ILP, (c + 1) * U // ILP))
        prev = f"%m{sx}"
        for i in keys:
            body.append(f"      %mx{i} = scalar.maxnumf {prev}, %s{i} : f32"); prev = f"%mx{i}"
        body.append(f"""      %m_shift{sx} = scalar.subf %m{sx}, {prev} : f32
      %alpha{sx} = scalar.expf<afn> %m_shift{sx} : f32
      %l_scaled{sx} = scalar.mulf %l{sx}, %alpha{sx} : f32
      %alpha_v{sx} = vector.splat %alpha{sx} : vector<4xf32>
      %acc_s{sx} = vector.mulf %acc{sx}, %alpha_v{sx} : vector<4xf32>""")
        pl, pa = f"%l_scaled{sx}", f"%acc_s{sx}"
        for i in keys:
            body.append(f"""      %d{i} = scalar.subf %s{i}, {prev} : f32
      %p{i} = scalar.expf<afn> %d{i} : f32
      %la{i} = scalar.addf {pl}, %p{i} : f32
      %pv{i} = vector.splat %p{i} : vector<4xf32>
      %aa{i} = vector.fmaf %pv{i}, %v{i}, {pa} : vector<4xf32>"""); pl, pa = f"%la{i}", f"%aa{i}"
        yields += [prev, pl, pa]
    body.append(f"      scf.yield {', '.join(yields)} : " + ", ".join(["f32, f32, vector<4xf32>"] * ILP))
    ILP_ARGS = "".join(f", %m{c + 1} = %neg_big : f32, %l{c + 1} = %zero_f : f32, %acc{c + 1} = %zero4 : vector<4xf32>" for c in range(1, ILP))
    ILP_TYPES = ", f32, f32, vector<4xf32>" * (ILP - 1)
    ILP_OUTS = "".join(f", %mf{c + 1}, %lf{c + 1}, %af{c + 1}" for c in range(1, ILP))
    ILP_MERGE = ""
    FIN = ("%m_final0, %l_final0, %acc_final0" + ILP_OUTS) if ILP > 1 else "%m_final, %l_final, %acc_final"
    if ILP > 1:
        mm = "%m_r"
        ILP_MERGE = "    %m_r = scalar.addf %m_final0, %zero_f : f32\n" + "".join(f"    %mm{c} = scalar.maxnumf {'%m_r' if c == 1 else f'%mm{c - 1}'}, %mf{c + 1} : f32\n" for c in range(1, ILP))
        top = f"%mm{ILP - 1}"
        ILP_MERGE += f"""    %w0s = scalar.subf %m_final0, {top} : f32
    %w0 = scalar.expf<afn> %w0s : f32
    %wl0 = scalar.mulf %l_final0, %w0 : f32
    %w0v = vector.splat %w0 : vector<4xf32>
    %wa0 = vector.mulf %acc_final0, %w0v : vector<4xf32>
"""
        pl, pa = "%wl0", "%wa0"
        for c in range(1, ILP):
            ILP_MERGE += f"""    %w{c}s = scalar.subf %mf{c + 1}, {top} : f32
    %w{c} = scalar.expf<afn> %w{c}s : f32
    %wl{c} = scalar.fmaf %lf{c + 1}, %w{c}, {pl} : f32
    %w{c}v = vector.splat %w{c} : vector<4xf32>
    %wa{c} = vector.fmaf %af{c + 1}, %w{c}v, {pa} : vector<4xf32>
"""
            pl, pa = f"%wl{c}", f"%wa{c}"
        ILP_MERGE += f"""    %m_final = scalar.addf {top}, %zero_f : f32
    %l_final = scalar.addf {pl}, %zero_f : f32
    %acc_final = vector.addf {pa}, %zero4 : vector<4xf32>
"""
    consts = "".join(f"  %c{i}u = index.constant {i} : index\n" for i in range(U))
    GATE_TEXT = """    %gate_view = buffer.view %gate[%zero] : buffer -> view<[%tokens]x{QH}x32x4xf32>
    %g = vector.load %gate_view[%token, %head, %lane, %c0] : view<[%tokens]x{QH}x32x4xf32> -> vector<4xf32>
    %sig = vector.logisticf<afn> %g : vector<4xf32>
    %result = vector.mulf %attended, %sig : vector<4xf32>""".replace("{QH}", str(QH)).replace(
        "vector.logisticf<afn> %g", "vector.addf %g, %zero4" if GATE_ACT != "sigmoid" else "vector.logisticf<afn> %g") if GATE else "    %result = vector.addf %attended, %zero4 : vector<4xf32>"
    if SINKS:
        SINK_LOAD = f"""    %sinks_view = buffer.view %gate[%zero] : buffer -> view<{QH}xf32>
    %sink = view.load %sinks_view[%head] : view<{QH}xf32> -> f32
"""
        SINK_W = """    %sink_shift = scalar.subf %sink, %maximum : f32
    %sink_w = scalar.expf<afn> %sink_shift : f32
"""
        M_INIT, D_INIT = "%sink", "%sink_w"
    else:
        SINK_LOAD = SINK_W = ""
        M_INIT, D_INIT = "%neg_big", "%zero_f"
    text = f"""
// Splits for `visible` keys: about 32 keys each, at most {S}.
func.def inline @{P}_split_count(%visible: index) -> (index) {{
  %c1 = index.constant 1 : index
  %c127 = index.constant 31 : index
  %c128 = index.constant 32 : index
  %cmax = index.constant {S} : index
  %padded = index.add %visible, %c127 : index
  %target = index.div %padded, %c128 : index
  %capped = index.min %target, %cmax : index
  %count_value = index.max %capped, %c1 : index
  %count = index.assume %count_value [range(%count_value, 1, {S})] : index
  func.return %count : index
}}

kernel.def export("{P}_attention_split") @{P}_attention_split(%tokens: index) {{
  %c1 = index.constant 1 : index
  %ckvh = index.constant {KVH} : index
  %cS = index.constant {S} : index
  %clanes = index.constant {G * 32} : index
  kernel.launch.config workgroups(%tokens, %ckvh, %cS) workgroup_size(%clanes, %c1, %c1) : index
}} launch(%tokens_arg: index, %layer_arg: index, %sliding: i32, %context_arg: index, %pool_arg: index, %q: buffer, %info: buffer, %origins: buffer, %arena: buffer, %part_acc: buffer, %part_ml: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {SPLIT_LAYER_MAX})] : index
  %context = index.assume %context_arg [range(%context_arg, 16, 262144)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %kv_id = kernel.workgroup.id<y> : index
  %kv_head = index.assume %kv_id [range(%kv_id, 0, {KVH - 1})] : index
  %split_id = kernel.workgroup.id<z> : index
  %split = index.assume %split_id [range(%split_id, 0, {S - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {G - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %window = index.constant {WINDOW or 262144} : index
  %window_less = index.constant {(WINDOW or 262144) - 1} : index
  %c0_i32 = scalar.constant 0 : i32
  %cU = index.constant {U} : index
{consts}{ALLRED_SETUP}  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %cg = index.constant {G} : index
  %head = index.madd %kv_head, %cg, %wave : index
  %bounded_head = index.assume %head [range(%head, 0, {QH - 1})] : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %row32 = view.load %info_view[%token, 0] : view<[%tokens]x4xi32> -> i32
  %position32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %needed = scalar.constant true : i1
  %live_token = scalar.cmpi ne, %live32, %c0_i32 : i32
  %live = scalar.andi %live_token, %needed : i1
  scf.if %live {{
    %row_bound = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_bound : i32 to index
    %position_bound = scalar.assume %position32 [range(%position32, 0, 262143)] : i32
    %position = index.cast %position_bound : i32 to index
    %padded = index.add %context, %c15 : index
    %blocks = index.div %padded, %c16 : index
    %k_plane = index.mul %layer, %c2 : index
    %v_plane = index.add %k_plane, %c1 : index
    // V of a position sits one plane (pool positions x 512 bytes) after its K.
    %position_bytes_v = index.constant {POS_BYTES} : offset
    %plane_stride = index.scale %pool, %position_bytes_v : index, offset -> offset
    %is_sliding = scalar.cmpi ne, %sliding, %c0_i32 : i32
    %far = index.cmp uge, %position, %window : index
    %use_window = scalar.andi %is_sliding, %far : i1
    %window_start = index.sub %position, %window_less : index
    %window_low = scf.select %use_window, %window_start, %c0 : index
    %end = index.add %position, %c1 : index
    %visible_value = index.sub %end, %window_low : index
    %visible = index.assume %visible_value [range(%visible_value, 1, 262144)] : index
    %s_eff = func.call @{P}_split_count(%visible) : (index) -> (index)
    %active_split = index.cmp ult, %split, %s_eff : index
    scf.if %active_split {{
    %s_less = index.sub %s_eff, %c1 : index
    %per_padded = index.add %visible, %s_less : index
    %per = index.div %per_padded, %s_eff : index
    %start_raw = index.mul %split, %per : index
    %start = index.min %start_raw, %visible : index
    %stop_raw = index.add %start_raw, %per : index
    %stop = index.min %stop_raw, %visible : index
    %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x32x4xf32>
    %q_raw = vector.load %q_view[%token, %bounded_head, %lane, %c0] : view<[%tokens]x{QH}x32x4xf32> -> vector<4xf32>
    %scale = scalar.constant 0.08838834764831845 : f32
    %scale_v = vector.splat %scale : vector<4xf32>
    %q4 = vector.mulf %q_raw, %scale_v : vector<4xf32>
    %zero4 = vector.splat %zero_f : vector<4xf32>
""" + ("""    %lo_abs = index.add %window_low, %start : index
    %hi_abs = index.add %window_low, %stop : index
    %lo_q = index.div %lo_abs, %cU : index
    %lo_al = index.mul %lo_q, %cU : index
    """ + FIN + """ = scf.for %j = [%lo_al to %hi_abs step %cU](%m = %neg_big : f32, %l = %zero_f : f32, %acc = %zero4 : vector<4xf32>""" + ILP_ARGS + """) -> (f32, f32, vector<4xf32>""" + ILP_TYPES + """) {""" if pa else """    """ + FIN + """ = scf.for %j = [%start to %stop step %cU](%m = %neg_big : f32, %l = %zero_f : f32, %acc = %zero4 : vector<4xf32>""" + ILP_ARGS + """) -> (f32, f32, vector<4xf32>""" + ILP_TYPES + """) {""") + f"""
{chr(10).join(body)}
    }}
{ILP_MERGE}
    %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x32x4xf32>
    vector.store %acc_final, %acc_view[%token, %bounded_head, %split, %lane, %c0] : vector<4xf32>, view<[%tokens]x{QH}x{S}x32x4xf32>
    %first = index.cmp eq, %lane, %c0 : index
    scf.if %first {{
      %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
      view.store %m_final, %ml_view[%token, %bounded_head, %split, 0] : f32, view<[%tokens]x{QH}x{S}x2xf32>
      view.store %l_final, %ml_view[%token, %bounded_head, %split, 1] : f32, view<[%tokens]x{QH}x{S}x2xf32>
    }}
    }}
  }}
  kernel.return
}}

// o[t, head] = (sum_s e^(m_s - M) acc_s / sum_s e^(m_s - M) l_s) * sigmoid(gate[t, head]).
kernel.def export("{P}_attention_combine") @{P}_attention_combine(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %cqh = index.constant {QH} : index
  kernel.launch.config workgroups(%tokens, %cqh, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%tokens_arg: index, %sliding: i32, %info: buffer, %part_acc: buffer, %part_ml: buffer, %gate: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %head_id = kernel.workgroup.id<y> : index
  %head = index.assume %head_id [range(%head_id, 0, {QH - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cSc = index.constant {S} : index
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %zero4 = vector.splat %zero_f : vector<4xf32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %needed = scalar.constant true : i1
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{QH}x32x4xf32>
  scf.if %needed {{
  scf.if %live {{
    %position32 = view.load %info_view[%token, 1] : view<[%tokens]x4xi32> -> i32
    %position_bound = scalar.assume %position32 [range(%position32, 0, 262143)] : i32
    %position = index.cast %position_bound : i32 to index
    %window = index.constant {WINDOW or 262144} : index
    %window_less = index.constant {(WINDOW or 262144) - 1} : index
    %is_sliding = scalar.cmpi ne, %sliding, %c0_i32 : i32
    %far = index.cmp uge, %position, %window : index
    %use_window = scalar.andi %is_sliding, %far : i1
    %window_start = index.sub %position, %window_less : index
    %window_low = scf.select %use_window, %window_start, %c0 : index
    %end = index.add %position, %c1 : index
    %visible_value = index.sub %end, %window_low : index
    %visible = index.assume %visible_value [range(%visible_value, 1, 262144)] : index
    %s_eff = func.call @{P}_split_count(%visible) : (index) -> (index)
    %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
    %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x32x4xf32>
{SINK_LOAD}    %maximum = scf.for %s = [%c0 to %s_eff step %c1](%mx = {M_INIT} : f32) -> (f32) {{
      %bs = index.assume %s [range(%s, 0, {S - 1})] : index
      %ms = view.load %ml_view[%token, %head, %bs, 0] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %next = scalar.maxnumf %mx, %ms : f32
      scf.yield %next : f32
    }}
{SINK_W}    %den, %total = scf.for %s = [%c0 to %s_eff step %c1](%d = {D_INIT} : f32, %acc = %zero4 : vector<4xf32>) -> (f32, vector<4xf32>) {{
      %bs = index.assume %s [range(%s, 0, {S - 1})] : index
      %ms = view.load %ml_view[%token, %head, %bs, 0] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %ls = view.load %ml_view[%token, %head, %bs, 1] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %shift = scalar.subf %ms, %maximum : f32
      %w = scalar.expf<afn> %shift : f32
      %wl = scalar.mulf %w, %ls : f32
      %d_next = scalar.addf %d, %wl : f32
      %part = vector.load %acc_view[%token, %head, %bs, %lane, %c0] : view<[%tokens]x{QH}x{S}x32x4xf32> -> vector<4xf32>
      %w_v = vector.splat %w : vector<4xf32>
      %acc_next = vector.fmaf %w_v, %part, %acc : vector<4xf32>
      scf.yield %d_next, %acc_next : f32, vector<4xf32>
    }}
    %one = scalar.constant 1.0 : f32
    %inv = scalar.divf %one, %den : f32
    %inv_v = vector.splat %inv : vector<4xf32>
    %attended = vector.mulf %total, %inv_v : vector<4xf32>
{GATE_TEXT}
    vector.store %result, %out_view[%token, %head, %lane, %c0] : vector<4xf32>, view<[%tokens]x{QH}x32x4xf32>
  }} else {{
    vector.store %zero4, %out_view[%token, %head, %lane, %c0] : vector<4xf32>, view<[%tokens]x{QH}x32x4xf32>
  }}
  }}
  kernel.return
}}
"""
    gqa_on = P == "g" and (attn_rules.gqa(gen_draft.enabled(), seg_tokens(), D, twin) or gqa_d256_nodraft(D)) and attn_rules.paged(U) and attn_rules.butterfly(U)
    if gqa_on:
        text = gqa_split(text, P, S, twin)
    if P == "g" and attn_rules.multi_token(U, KVH) and (not gqa_on or gen_draft.enabled() or attn_rules.GQA_MT):   # nodraft + K/V-once body: no spans (ATTN_GQA_MT=1: keep it)
        text = multi_token_split(text, P, U, ATTN_MT, attn_rules.ATTN_GQA_FROM - 1 if gqa_on else None)   # gqa body from visible = ATTN_GQA_FROM, i.e. position FROM - 1
    if P == "g" and D == 64 and pa and ILP == 1 and not gqa_on and not attn_rules.multi_token(U, KVH):
        text = full_blocks(text, f"{P}_attention_split", U, twin=twin)
    if P == "g" and KV_PF and pa:
        text = kv_prefetch(text, P)
    if P == "g" and COMBINE_U > 1:
        text = combine_unroll(text, P, COMBINE_U)
    if D != 128:
        text = (text.replace("x32x4xf16", f"x32x{DL}xf16").replace("vector<4xf16>", f"vector<{DL}xf16>")
                .replace("x32x4xf32", f"x32x{DL}xf32").replace("vector<4xf32>", f"vector<{DL}xf32>")
                .replace("0.08838834764831845", repr(D ** -0.5)))
    split_l = listed(text, f"{P}_attention_split", f"""  %c1 = index.constant 1 : index
  %ckvh = index.constant {KVH} : index
  %cS = index.constant {S} : index
  %clanes = index.constant {G * 32} : index
  kernel.launch.config workgroups(%count, %ckvh, %cS) workgroup_size(%clanes, %c1, %c1) : index""")
    combine_l = listed(text, f"{P}_attention_combine", f"""  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %cqh = index.constant {QH} : index
  kernel.launch.config workgroups(%count, %cqh, %c1) workgroup_size(%c32, %c1, %c1) : index""")
    if P == "g" and not twin:   # the gfx12 twin of the split kernel where a per-target choice makes it differ (else nothing)
        text += attention_twin(text, S)
    return text, split_l, combine_l


# Long-context decode attention over verification spans (drafting packages). The split kernel streams the whole KV
# once per token, so a verify pass of n tokens cost n single-token passes at long context (Qwen2.5-0.5B at 32k, depth-2
# drafting: 249 tok/s, 2.65 tokens and 10.6 ms per pass, 7 ms of it attention). On full-attention layers, tokens at
# position >= SEG_MIN take the span body inside g_attention_split instead: a segment (a run of up to depth + 1
# consecutive same-row tokens) is run by its leader's workgroup per (KV head, split), which reads each 32-key block's
# K and V once for all its tokens; the other tokens of the segment exit. Lane l takes key j + l for the scores (each token's q row from workgroup memory, a
# wave max and sum per token and block); the values accumulate lanes-over-dims, each key's p read back from workgroup
# memory. The partials keep the split kernel's layout, so g_attention_combine is unchanged. A token's blocks are
# absolute 32-aligned and a block outside its own range is skipped, so it computes the same bits alone or in any
# segment: drafted output equals undrafted output. Below SEG_MIN the split kernel stays as fast or faster.
# On for head_dim 64 and 128 with at most 2 KV heads (few workgroups per token for the split kernel); the span length
# is capped so the workgroup tiles fit 64 KB. Measured losses outside that: 8 KV heads (Qwen3-4B DFlash, -17 %
# locally), head_dim 256 with one KV head (Gemma-3-1B, 8k/16k -40 %). SEG_ATTN=0 keeps the split kernel everywhere.
SEG_MIN = int(os.environ.get("SEG_MIN", "8192"))
# Longest segment (tokens of one run read together). At head_dim 128 a 4-token segment (depth 3 and up) ran 2.7x
# slower at long context than a 3-token one (Qwen2.5-1.5B, 16k-token document: depth-3 build 45 tok/s drafted, 124 with
# a depth-2 build; capping the 3-token build's segments at 3 gave 109), so draft/tune.py, which measures depth 3
# candidates, dropped n-gram drafting. Longer verification runs are cut into segments of at most this many tokens
# (same bits). SEG_TS_MAX=N overrides (A/B switch).
SEG_TS_MAX = int(os.environ.get("SEG_TS_MAX", "3" if D == 128 else "64"))


def seg_tokens():
    """Tokens per segment: the verification span (draft depth + 1), capped so the q and p tiles fit 64 KB of
    workgroup memory (longer runs go one token at a time); 0 when the decode path keeps the split kernel."""
    if not (os.environ.get("SEG_ATTN", "1") == "1" and gen_draft.enabled() and D in (64, 128) and KVH <= 2):
        return 0
    # at least 3 tokens even for depth 1: a depth-1 build with 2-token segments ran slower at long context than the same
    # spans in 3-token segments (Qwen2.5-1.5B 16k-32k: 76 vs 95-98 tok/s), and tune measures depths on one build
    ts = min(max(gen_draft.DRAFT["depth"] + 1, 3), 65536 // (G * 4 * (D + 32)), SEG_TS_MAX)
    return ts if ts >= 2 else 0


def attention_seg(split_text):
    """The span body, from the decode split kernel's text (attention_text(64, "g")): same partials."""
    TS, S, NC, PB = seg_tokens(), 64, D // 32, POS_BYTES
    V = f"vector<{DL}xf32>"
    # values: VW dims per lane, so each key's V row spans LPK lanes and one load step covers KS keys
    VW = 4 if D == 64 else DL   # head_dim 64: two keys per load step (2 dims per lane lost on DevLab: -21 %)
    LPK, VA = D // VW, f"vector<{VW}xf32>"
    KS = 32 // LPK
    a = split_text.index('kernel.def export("g_attention_split")')
    head = split_text[a:split_text.index("  %info_view = buffer.view", a)].replace("g_attention_split", "g_attention_seg")
    L = [head, f"""  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %row32 = view.load %info_view[%token, 0] : view<[%tokens]x4xi32> -> i32
  %seg_min = scalar.constant {SEG_MIN} : i32
  %true = scalar.constant true : i1
  %tokens_less = index.sub %tokens, %c1 : index
  %c32k = index.constant 32 : index
  %pb = index.constant {PB} : offset
  %far_lo = index.constant {1 << 30} : index
  %scale = scalar.constant {D ** -0.5!r} : f32
  %scale_v = vector.splat %scale : {V}
  %zero_acc = vector.splat %zero_f : {VA}
  %one_f = scalar.constant 1.0 : f32
  %q_bytes = index.constant {TS * G * D * 4} : offset
  %p_bytes = index.constant {G * TS * 32 * 4} : offset
  %q_tile = buffer.alloca<workgroup> align(16) %q_bytes : buffer
  %p_tile = buffer.alloca<workgroup> align(16) %p_bytes : buffer
  %q_lds = buffer.view %q_tile[%zero] : buffer -> view<{TS}x{G}x32x{DL}xf32>
  %q_row = buffer.view %q_tile[%zero] : buffer -> view<{TS}x{G}x{D}xf32>
  %p_lds = buffer.view %p_tile[%zero] : buffer -> view<{G}x{TS}x32xf32>
  %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
  %cont0 = func.call @g_seg_next(%info, %tokens, %token, %seg_min) : (buffer, index, index, i32) -> (i1)
  %first = scalar.xori %cont0, %true : i1"""]
    # the token is a segment leader (g_seg_leader); members: the next tokens of its run when it starts it
    for k in range(1, TS):
        prev_m = "%first" if k == 1 else f"%member{k - 1}"
        L.append(f"""  %cb{k} = index.constant {k} : index
  %ta{k} = index.add %token, %cb{k} : index
  %next{k} = func.call @g_seg_next(%info, %tokens, %ta{k}, %seg_min) : (buffer, index, index, i32) -> (i1)
  %member{k} = scalar.andi {prev_m}, %next{k} : i1""")
    L.append("""  %row_bound = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
  %row = index.cast %row_bound : i32 to index
  %padded = index.add %context, %c15 : index
  %blocks = index.div %padded, %c16 : index
  %k_plane = index.mul %layer, %c2 : index
  %plane_stride = index.scale %pool, %pb : index, offset -> offset""")
    lo, hi = "%far_lo", "%c0"
    for k in range(TS):
        L.append(f"""    %ck{k} = index.constant {k} : index
    %tr{k} = index.add %token, %ck{k} : index
    %tm{k} = index.min %tr{k}, %tokens_less : index
    %tok{k} = index.assume %tm{k} [lt(%tm{k}, %tokens)] : index
    %position32_{k} = view.load %info_view[%tok{k}, 1] : view<[%tokens]x4xi32> -> i32
    %position_bound_{k} = scalar.assume %position32_{k} [range(%position32_{k}, 0, 262143)] : i32
    %position_{k} = index.cast %position_bound_{k} : i32 to index
    %visible_value_{k} = index.add %position_{k}, %c1 : index
    %visible_{k} = index.assume %visible_value_{k} [range(%visible_value_{k}, 1, 262144)] : index
    %s_eff_{k} = func.call @g_split_count(%visible_{k}) : (index) -> (index)
    %in_split_{k} = index.cmp ult, %split, %s_eff_{k} : index
    %active_{k} = scalar.andi %member{k}, %in_split_{k} : i1
    %s_less_{k} = index.sub %s_eff_{k}, %c1 : index
    %per_padded_{k} = index.add %visible_{k}, %s_less_{k} : index
    %per_{k} = index.div %per_padded_{k}, %s_eff_{k} : index
    %start_raw_{k} = index.mul %split, %per_{k} : index
    %start_{k} = index.min %start_raw_{k}, %visible_{k} : index
    %stop_raw_{k} = index.add %start_raw_{k}, %per_{k} : index
    %stop_{k} = index.min %stop_raw_{k}, %visible_{k} : index
    %lo_sel_{k} = scf.select %active_{k}, %lo_{k}, %far_lo : index
    %hi_sel_{k} = scf.select %active_{k}, %hi_{k}, %c0 : index
    %lo_min_{k} = index.min {lo}, %lo_sel_{k} : index
    %hi_max_{k} = index.max {hi}, %hi_sel_{k} : index
    scf.if %active_{k} {{
      %qr{k} = vector.load %q_view[%tok{k}, %bounded_head, %lane, %c0] : view<[%tokens]x{QH}x32x{DL}xf32> -> {V}
      %qs{k} = vector.mulf %qr{k}, %scale_v : {V}
      vector.store %qs{k}, %q_lds[%ck{k}, %wave, %lane, %c0] : {V}, view<{TS}x{G}x32x{DL}xf32>
    }}""")
        lo, hi = f"%lo_min_{k}", f"%hi_max_{k}"
    L.append(f"""    %hi_u_less = index.sub %hi_u, %c1 : index
    %lo_b = index.div %lo_u, %c32k : index
    %lo_al = index.mul %lo_b, %c32k : index
    %upper = index.cmp uge, %lane, %c16 : index
    %clpk = index.constant {LPK} : index
    %vsub = index.div %lane, %clpk : index
    %vlane = index.rem %lane, %clpk : index
    %vsub_odd = index.cmp ne, %vsub, %c0 : index
""" + "".join(f"    %pg{g} = index.constant {4 * g} : index\n" for g in range(8)) + """    kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)""")
    st = ", ".join(f"%sm{k} = %neg_big : f32, %sl{k} = %zero_f : f32, %sacc{k} = %zero_acc : {VA}" for k in range(TS))
    ty = ", ".join([f"f32, f32, {VA}"] * TS)
    fin = ", ".join(f"%fm{k}, %fl{k}, %fa{k}" for k in range(TS))
    L.append(f"""    {fin} = scf.for %j = [%lo_al to %hi_u step %c32k]({st}) -> ({ty}) {{
      %j16 = index.add %j, %c16 : index
      %j32 = index.add %j, %c32k : index
      %alo_a = index.max %j, %lo_u : index
      %anc_lo = index.min %alo_a, %hi_u_less : index
      %ahi_a = index.max %j16, %lo_u : index
      %anc_hi = index.min %ahi_a, %hi_u_less : index
      %base_lo = func.call @g_kv_offset(%origins, %row, %anc_lo, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
      %base_hi = func.call @g_kv_offset(%origins, %row, %anc_hi, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
      %key = index.add %j, %lane : index
      %oku_l = index.cmp uge, %key, %lo_u : index
      %oku_h = index.cmp ult, %key, %hi_u : index
      %ok_u = scalar.andi %oku_l, %oku_h : i1
      %anc = scf.select %upper, %anc_hi, %anc_lo : index
      %kbase = scf.select %upper, %base_hi, %base_lo : offset
      %key_c = scf.select %ok_u, %key, %anc : index
      %kdelta = index.sub %key_c, %anc : index
      %kdb = index.scale %kdelta, %pb : index, offset -> offset
      %kofs = index.add %kbase, %kdb : offset
      %krow = buffer.view %arena[%kofs] : buffer -> view<{KVH}x{D}xf16>""")
    for c in range(NC):
        L.append(f"""      %kd{c} = index.constant {32 * c} : index
      %kh{c} = vector.load %krow[%kv_head, %kd{c}] : view<{KVH}x{D}xf16> -> vector<32xf16>
      %kf{c} = vector.extf %kh{c} : vector<32xf16> to vector<32xf32>""")
    for k in range(TS):
        dots, prev = [], "%zero_f"
        for c in range(NC):
            dots.append(f"""        %qc{k}_{c} = vector.load %q_row[%ck{k}, %wave, %kd{c}] : view<{TS}x{G}x{D}xf32> -> vector<32xf32>
        %sd{k}_{c} = vector.dotf<reassoc|contract> %kf{c}, %qc{k}_{c}, {prev} : vector<32xf32>, vector<32xf32>, f32""")
            prev = f"%sd{k}_{c}"
        L.append(f"""      %bl{k} = index.cmp ult, %j, %hi_{k} : index
      %bh{k} = index.cmp ugt, %j32, %lo_{k} : index
      %bb{k} = scalar.andi %bl{k}, %bh{k} : i1
      %use{k} = scalar.andi %bb{k}, %active_{k} : i1
      %nm{k}, %nl{k}, %al{k} = scf.if %use{k} -> (f32, f32, f32) {{
        %okl{k} = index.cmp uge, %key, %lo_{k} : index
        %okh{k} = index.cmp ult, %key, %hi_{k} : index
        %ok{k} = scalar.andi %okl{k}, %okh{k} : i1
{chr(10).join(dots)}
        %score{k} = scf.select %ok{k}, {prev}, %neg_big : f32
        %bmax{k} = kernel.subgroup.reduce<maxnumf> %score{k} : f32
        %m_new{k} = scalar.maxnumf %sm{k}, %bmax{k} : f32
        %m_shift{k} = scalar.subf %sm{k}, %m_new{k} : f32
        %alpha{k} = scalar.expf<afn> %m_shift{k} : f32
        %dp{k} = scalar.subf %score{k}, %m_new{k} : f32
        %p{k} = scalar.expf<afn> %dp{k} : f32
        %psum{k} = kernel.subgroup.reduce<addf> %p{k} : f32
        %l_new{k} = scalar.fmaf %sl{k}, %alpha{k}, %psum{k} : f32
        view.store %p{k}, %p_lds[%wave, %ck{k}, %lane] : f32, view<{G}x{TS}x32xf32>
        scf.yield %m_new{k}, %l_new{k}, %alpha{k} : f32, f32, f32
      }} else {{
        scf.yield %sm{k}, %sl{k}, %one_f : f32, f32, f32
      }}
      %alv{k} = vector.splat %al{k} : {VA}
      %as{k} = vector.mulf %sacc{k}, %alv{k} : {VA}""")
    # values: lanes over dims, each of the block's 32 keys read once for every token; a key outside the union (or
    # another token's) is read at a valid clamped position and weighted by p = +0, an exact no-op (acc is never -0)
    L.append(f"""      kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)
      %vlo = index.add %base_lo, %plane_stride : offset
      %vhi = index.add %base_hi, %plane_stride : offset
      %vrow_lo = buffer.view %arena[%vlo] : buffer -> view<16x{KVH}x{LPK}x{VW}xf16>
      %vrow_hi = buffer.view %arena[%vhi] : buffer -> view<16x{KVH}x{LPK}x{VW}xf16>
      %pe_lo_a = index.add %j, %c15 : index
      %pe_lo = index.min %pe_lo_a, %hi_u_less : index
      %c31k = index.constant 31 : index
      %pe_hi_a = index.add %j, %c31k : index
      %pe_hi = index.min %pe_hi_a, %hi_u_less : index""")
    for k in range(TS):   # each token's 32 p values of the block, 4 per load
        for g in range(8):
            L.append(f"""      %pq{k}_{g} = vector.load %p_lds[%wave, %ck{k}, %pg{g}] : view<{G}x{TS}x32xf32> -> vector<4xf32>""")
    prev = {k: f"%as{k}" for k in range(TS)}
    for jj in range(0, 32, KS):   # keys jj .. jj + KS - 1, lane sub-group i takes key jj + i (KS <= 2)
        h = "hi" if jj >= 16 else "lo"
        L.append(f"""      %vc{jj} = index.constant {jj} : index
      %vk0_{jj} = index.add %j, %vc{jj} : index
      %vk{jj} = index.add %vk0_{jj}, %vsub : index
      %vka{jj} = index.min %vk{jj}, %pe_{h} : index
      %vkc{jj} = index.max %vka{jj}, %anc_{h} : index
      %vi{jj} = index.sub %vkc{jj}, %anc_{h} : index
      %vix{jj} = index.assume %vi{jj} [range(%vi{jj}, 0, 15)] : index
      %vh{jj} = vector.load %vrow_{h}[%vix{jj}, %kv_head, %vlane, %c0] : view<16x{KVH}x{LPK}x{VW}xf16> -> vector<{VW}xf16>
      %vf{jj} = vector.extf %vh{jj} : vector<{VW}xf16> to {VA}""")
        for k in range(TS):
            pick = (f"""      %px{jj}_{k} = vector.extract %pq{k}_{jj // 4}[{jj % 4}] : vector<4xf32> -> f32""" if KS == 1 else
                    f"""      %pxa{jj}_{k} = vector.extract %pq{k}_{jj // 4}[{jj % 4}] : vector<4xf32> -> f32
      %pxb{jj}_{k} = vector.extract %pq{k}_{jj // 4}[{jj % 4 + 1}] : vector<4xf32> -> f32
      %px{jj}_{k} = scf.select %vsub_odd, %pxb{jj}_{k}, %pxa{jj}_{k} : f32""")
            L.append(pick + f"""
      %pe{jj}_{k} = scf.select %use{k}, %px{jj}_{k}, %zero_f : f32
      %pv{jj}_{k} = vector.splat %pe{jj}_{k} : {VA}
      %va{jj}_{k} = vector.fmaf %pv{jj}_{k}, %vf{jj}, {prev[k]} : {VA}""")
            prev[k] = f"%va{jj}_{k}"
    L.append("      kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")
    L.append("      scf.yield " + ", ".join(f"%nm{k}, %nl{k}, {prev[k]}" for k in range(TS)) + f" : {ty}\n    }}")
    if KS > 1:   # each lane group summed half the keys: add the partner group's sums, then DL dims per lane
        L.append(f"""    %fold_w = scalar.constant 32 : i32
    %fold_d = scalar.constant {LPK} : i32
    %acc_rows = buffer.view %q_tile[%zero] : buffer -> view<{G}x{D}xf32>
    %acc_out = buffer.view %q_tile[%zero] : buffer -> view<{G}x32x{DL}xf32>
    %lead_group = index.cmp eq, %vsub, %c0 : index
    %vw_c = index.constant {VW} : index
    %vdim = index.mul %vlane, %vw_c : index""")
        for k in range(TS):
            el = []
            for e in range(VW):
                L.append(f"""    %fe{k}_{e} = vector.extract %fa{k}[{e}] : {VA} -> f32
    %fr{k}_{e}, %fu{k}_{e} = kernel.subgroup.shuffle<xor> %fe{k}_{e}, %fold_d, %fold_w : f32, i32, i32
    %fs{k}_{e} = scalar.addf %fe{k}_{e}, %fr{k}_{e} : f32""")
                el.append(f"%fs{k}_{e}")
            L.append(f"""    %fv{k} = vector.from_elements {", ".join(el)} : {VA}
    kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)
    scf.if %lead_group {{
      vector.store %fv{k}, %acc_rows[%wave, %vdim] : {VA}, view<{G}x{D}xf32>
    }}
    kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)
    %fd{k} = vector.load %acc_out[%wave, %lane, %c0] : view<{G}x32x{DL}xf32> -> {V}""")
    fa = {k: (f"%fd{k}" if KS > 1 else f"%fa{k}") for k in range(TS)}
    L.append(f"""    %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x32x{DL}xf32>
    %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
    %first_lane = index.cmp eq, %lane, %c0 : index""")
    for k in range(TS):
        L.append(f"""    scf.if %active_{k} {{
      vector.store {fa[k]}, %acc_view[%tok{k}, %bounded_head, %split, %lane, %c0] : {V}, view<[%tokens]x{QH}x{S}x32x{DL}xf32>
      scf.if %first_lane {{
        view.store %fm{k}, %ml_view[%tok{k}, %bounded_head, %split, 0] : f32, view<[%tokens]x{QH}x{S}x2xf32>
        view.store %fl{k}, %ml_view[%tok{k}, %bounded_head, %split, 1] : f32, view<[%tokens]x{QH}x{S}x2xf32>
      }}
    }}""")
    text = "\n".join(L[1:])   # the split kernel's own preamble (ids, constants) precedes it
    # names without an op of their own: token 0 is always a member; a token's range is [start, stop)
    text = re.sub(r"    %active_0 = scalar\.andi %member0, %in_split_0 : i1\n", "", text).replace("%active_0", "%in_split_0")
    text = re.sub(r"%lo_(\d+)\b", r"%start_\1", text)
    text = re.sub(r"%hi_(\d+)\b", r"%stop_\1", text)
    return text.replace("%lo_u", lo).replace("%hi_u", hi)


SEG_LEAD = """
// Does token %t (live, at position >= %min) lead a segment? It starts a run of consecutive same-row tokens, or sits
// {TS} or more tokens into one (such tokens go alone).
func.def inline @g_seg_leader(%info: buffer, %tokens: index, %t: index, %min: i32) -> (i1) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c_ts = index.constant {TS} : index
  %run = scf.for %k = [%c0 to %c_ts step %c1](%r = %c0 : index) -> (index) {
    %back = index.sub %t, %k : index
    %ok = index.cmp ugt, %t, %k : index
    %r_eq = index.cmp eq, %r, %k : index
    %go = scalar.andi %ok, %r_eq : i1
    %cont = scf.if %go -> (i1) {
      %c = func.call @g_seg_next(%info, %tokens, %back, %min) : (buffer, index, index, i32) -> (i1)
      scf.yield %c : i1
    } else {
      %no = scalar.constant false : i1
      scf.yield %no : i1
    }
    %r1 = index.add %r, %c1 : index
    %r_next = scf.select %cont, %r1, %r : index
    scf.yield %r_next : index
  }
  %starts = index.cmp eq, %run, %c0 : index
  %deep = index.cmp uge, %run, %c_ts : index
  %lead = scalar.ori %starts, %deep : i1
  func.return %lead : i1
}
"""
SEG_NEXT = """
// Token u continues token u - 1: same row, the next position, both live, u - 1 at position >= %min (u in [1, tokens)).
func.def inline @g_seg_next(%info: buffer, %tokens: index, %u: index, %min: i32) -> (i1) {
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %inside = index.cmp ult, %u, %tokens : index
  %after = index.cmp ugt, %u, %c0 : index
  %in_range = scalar.andi %inside, %after : i1
  %result = scf.if %in_range -> (i1) {
    %iv = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
    %ub = index.assume %u [lt(%u, %tokens)] : index
    %pu = index.sub %ub, %c1 : index
    %pb = index.assume %pu [lt(%pu, %tokens)] : index
    %row_u = view.load %iv[%ub, 0] : view<[%tokens]x4xi32> -> i32
    %row_p = view.load %iv[%pb, 0] : view<[%tokens]x4xi32> -> i32
    %pos_u = view.load %iv[%ub, 1] : view<[%tokens]x4xi32> -> i32
    %pos_p = view.load %iv[%pb, 1] : view<[%tokens]x4xi32> -> i32
    %live_u = view.load %iv[%ub, 2] : view<[%tokens]x4xi32> -> i32
    %live_p = view.load %iv[%pb, 2] : view<[%tokens]x4xi32> -> i32
    %pos_next = scalar.addi %pos_p, %c1_i32 : i32
    %same_row = scalar.cmpi eq, %row_u, %row_p : i32
    %next_pos = scalar.cmpi eq, %pos_u, %pos_next : i32
    %lu = scalar.cmpi ne, %live_u, %c0_i32 : i32
    %lp = scalar.cmpi ne, %live_p, %c0_i32 : i32
    %c_a = scalar.andi %same_row, %next_pos : i1
    %c_b = scalar.andi %lu, %lp : i1
    %far_p = scalar.cmpi uge, %pos_p, %min : i32
    %c_c = scalar.andi %c_b, %far_p : i1
    %cont = scalar.andi %c_a, %c_c : i1
    scf.yield %cont : i1
  } else {
    %no = scalar.constant false : i1
    scf.yield %no : i1
  }
  func.return %result : i1
}
"""
def seg_attention(text):
    """The generated module with the long-context decode share moved into g_attention_split: on a full-attention
    layer a token at position >= SEG_MIN that leads a segment (g_seg_leader) runs the span body for all the
    segment's tokens (writing their partials), the other tokens of a segment exit, and every other token takes the
    per-token path. One launch as before: no leader list, no extra launch per layer."""
    a = text.index('kernel.def export("g_attention_split")')
    old = "    scf.if %active_split {\n"
    b = text.index(old, a)
    body = attention_seg(text)
    names = set()   # the span body's own SSA names, renamed so they never shadow the split kernel's
    for line in body.split("\n"):
        m = re.match(r"\s*((?:%\w+, )*%\w+) = ", line)
        if m:
            names.update(m.group(1).split(", "))
        if "scf.for" in line:
            names.update(re.findall(r"(?:scf\.for |[(,] ?)(%\w+) = ", line))
    for n in sorted(names, key=len, reverse=True):
        body = re.sub(rf"(?<![\w%]){re.escape(n)}\b", "%sq_" + n[1:], body)
    wg = [l for l in body.split("\n") if re.match(r"\s*%sq_(q_bytes|p_bytes|q_tile|p_tile) = ", l)]   # workgroup tiles: kernel scope
    body = "\n".join(l for l in body.split("\n") if l not in wg)
    top = text.index("  scf.if %live {\n", a)
    text = text[:top] + "\n".join(wg) + "\n" + text[top:b] + f"""    %seg_min = index.constant {SEG_MIN} : index
    %seg_far = index.cmp uge, %position, %seg_min : index
    %seg_full = scalar.cmpi eq, %sliding, %c0_i32 : i32
    %seg_dom = scalar.andi %seg_far, %seg_full : i1
    %seg_true = scalar.constant true : i1
    %seg_not = scalar.xori %seg_dom, %seg_true : i1
    %split_here = scalar.andi %active_split, %seg_not : i1
    %seg_min32 = scalar.constant {SEG_MIN} : i32
    %seg_lead = scf.if %seg_dom -> (i1) {{
      %sl = func.call @g_seg_leader(%info, %tokens, %token, %seg_min32) : (buffer, index, index, i32) -> (i1)
      scf.yield %sl : i1
    }} else {{
      %sf = scalar.constant false : i1
      scf.yield %sf : i1
    }}
    scf.if %seg_lead {{
{body}
    }}
    scf.if %split_here {{
""" + text[b + len(old):]
    return text + SEG_NEXT + SEG_LEAD.replace("{TS}", str(seg_tokens()))


def attention():
    """Decode attention with up to 64 splits; the prefill fallback (listed,
    indexed by token over up to 1024 rows) keeps 16 splits."""
    dec, _, _ = attention_text(64, "g")
    pre, split_l, combine_l = attention_text(16, "g16")
    count16 = pre[pre.index("// Splits for"):pre.index('kernel.def export("g16_attention_split")')]
    return dec + "\n" + count16 + split_l + "\n" + combine_l + FALLBACK


FALLBACK = r"""
// Prefill attention work lists, built once per epoch from the token info. A token's path depends only on its own
// run (a run of one row's consecutive positions), never on where the epoch packs it or where the scheduler cut the
// prefill: tiles[1 + i] is the first token of the i-th 16-token tile that lies inside one run and starts at a position
// multiple of 16, in token order (neighbouring workgroups then read neighbouring keys; token 0 past the count):
// g_attention_flash2 computes those, and tiles[0] is their count. The blocks a run of 9 or more tokens covers only in
// part (its head and tail, whatever the cut) are listed from tiles[tokens / 2]: the count, then the first live token of
// each block, for g_attention_flash2_partial (the same arithmetic with the dead columns masked). list holds every
// other token (those of shorter runs: decode and verify; g16_attention_split_listed computes them; count[0] is the
// list length for indirect dispatch).
kernel.def export("g_attention_fallback_list") @g_attention_fallback_list(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %info: buffer, %tiles: buffer, %list: buffer, %count: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 16, 8192), multiple_of(%tokens_arg, 16)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c15_i32 = scalar.constant 15 : i32
  %true = scalar.constant true : i1
  %scratch_bytes = index.constant 1040 : offset
  %scratch = buffer.alloca<workgroup> align(16) %scratch_bytes : buffer
  %scratch_view = buffer.view %scratch[%zero] : buffer -> view<260xi32>
  %first = index.cmp eq, %lane, %c0 : index
  %c256_slot = index.constant 256 : index
  %c257_slot = index.constant 257 : index
  %c258_slot = index.constant 258 : index
  scf.if %first {
    view.store %c0_i32, %scratch_view[%c256_slot] : i32, view<260xi32>
    view.store %c0_i32, %scratch_view[%c258_slot] : i32, view<260xi32>
  }
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %tiles_view = buffer.view %tiles[%zero] : buffer -> view<[%tokens]xi32>
  %list_view = buffer.view %list[%zero] : buffer -> view<[%tokens]xi32>
  // Tile starts, in token order: lane L takes the L-th run of `chunk` tokens, counts its tile starts, the first lane
  // turns the counts into offsets, and every lane writes its starts after those of the lanes before it.
  %chunk_round = index.add %tokens, %c255 : index
  %chunk = index.div %chunk_round, %c256 : index
  %run = index.mul %lane, %chunk : index
  %mine = scf.for %i = [%c0 to %chunk step %c1](%n = %c0_i32 : i32) -> (i32) {
    %token_value = index.add %run, %i : index
    %inside = index.cmp ult, %token_value, %tokens : index
    %token = scf.select %inside, %token_value, %c0 : index
    %starts = func.call @g_tile_starts(%info, %tokens, %token) : (buffer, index, index) -> (i1)
    %counted = scalar.andi %starts, %inside : i1
    %step = scf.select %counted, %c1_i32, %c0_i32 : i32
    %next = scalar.addi %n, %step : i32
    scf.yield %next : i32
  }
  view.store %mine, %scratch_view[%lane] : i32, view<260xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %first {
    %total = scf.for %l = [%c0 to %c256 step %c1](%sum = %c0_i32 : i32) -> (i32) {
      %bounded_l = index.assume %l [range(%l, 0, 255)] : index
      %count_l = view.load %scratch_view[%bounded_l] : view<260xi32> -> i32
      view.store %sum, %scratch_view[%bounded_l] : i32, view<260xi32>
      %sum_next = scalar.addi %sum, %count_l : i32
      scf.yield %sum_next : i32
    }
    view.store %total, %tiles_view[%c0] : i32, view<[%tokens]xi32>
    view.store %total, %scratch_view[%c257_slot] : i32, view<260xi32>
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %offset = view.load %scratch_view[%lane] : view<260xi32> -> i32
  %written = scf.for %i = [%c0 to %chunk step %c1](%n = %offset : i32) -> (i32) {
    %token_value = index.add %run, %i : index
    %inside = index.cmp ult, %token_value, %tokens : index
    %token = scf.select %inside, %token_value, %c0 : index
    %starts = func.call @g_tile_starts(%info, %tokens, %token) : (buffer, index, index) -> (i1)
    %counted = scalar.andi %starts, %inside : i1
    %next = scf.if %counted -> (i32) {
      %n_bound = scalar.assume %n [range(%n, 0, 511)] : i32
      %slot_value = index.cast %n_bound : i32 to index
      %entry_value = index.add %slot_value, %c1 : index
      %entry = index.assume %entry_value [lt(%entry_value, %tokens)] : index
      %token32 = index.cast %token : index to i32
      view.store %token32, %tiles_view[%entry] : i32, view<[%tokens]xi32>
      %n_next = scalar.addi %n, %c1_i32 : i32
      scf.yield %n_next : i32
    } else {
      scf.yield %n : i32
    }
    scf.yield %next : i32
  }
  // The entries past the count are token 0, so a workgroup without a tile can read its entry.
  %listed_total32 = view.load %scratch_view[%c257_slot] : view<260xi32> -> i32
  %listed_total = index.cast %listed_total32 : i32 to index
  %c16 = index.constant 16 : index
  %slots = index.div %tokens, %c16 : index
  %fill_from = index.add %listed_total, %lane : index
  scf.for %e = [%fill_from to %slots step %c256] {
    %e_bound = index.assume %e [range(%e, 0, 8191)] : index
    %fill_value = index.add %e_bound, %c1 : index
    %fill_slot = index.assume %fill_value [range(%fill_value, 1, 8192), lt(%fill_value, %tokens)] : index
    view.store %c0_i32, %tiles_view[%fill_slot] : i32, view<[%tokens]xi32>
  }
  // Every token of a run shorter than 9 is the listed fallback's; the blocks of a longer run that flash2 does not take
  // whole are the partial list's (order does not matter, each is computed on its own).
  %c2 = index.constant 2 : index
  %half = index.div %tokens, %c2 : index
  %half_entry = index.add %half, %c1 : index
  scf.for %t = [%lane to %tokens step %c256] {
    %token = index.assume %t [lt(%t, %tokens)] : index
    %long = func.call @g_run_qualifies(%info, %tokens, %token) : (buffer, index, index) -> (i1)
    %short = scalar.xori %long, %true : i1
    scf.if %short {
      %slot32 = view.atomic.rmw<addi> %c1_i32, %scratch_view[%c256_slot] {ordering = relaxed, scope = workgroup} : i32, view<260xi32> -> i32
      %slot_bound = scalar.assume %slot32 [range(%slot32, 0, 8191)] : i32
      %slot_value = index.cast %slot_bound : i32 to index
      %slot = index.assume %slot_value [lt(%slot_value, %tokens)] : index
      %token32 = index.cast %token : index to i32
      view.store %token32, %list_view[%slot] : i32, view<[%tokens]xi32>
    } else {
      %block_start = func.call @g_block_starts(%info, %tokens, %token) : (buffer, index, index) -> (i1)
      %whole = func.call @g_tile_starts(%info, %tokens, %token) : (buffer, index, index) -> (i1)
      %part = scalar.xori %whole, %true : i1
      %listed_part = scalar.andi %block_start, %part : i1
      scf.if %listed_part {
        %pslot32 = view.atomic.rmw<addi> %c1_i32, %scratch_view[%c258_slot] {ordering = relaxed, scope = workgroup} : i32, view<260xi32> -> i32
        %pslot_bound = scalar.assume %pslot32 [range(%pslot32, 0, 8191)] : i32
        %pslot_value = index.cast %pslot_bound : i32 to index
        %pentry_value = index.add %half_entry, %pslot_value : index
        %pentry = index.assume %pentry_value [lt(%pentry_value, %tokens)] : index
        %ptoken32 = index.cast %token : index to i32
        view.store %ptoken32, %tiles_view[%pentry] : i32, view<[%tokens]xi32>
      }
    }
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %first {
    %fallbacks = view.load %scratch_view[%c256_slot] : view<260xi32> -> i32
    %count_view = buffer.view %count[%zero] : buffer -> view<1xi32>
    view.store %fallbacks, %count_view[0] : i32, view<1xi32>
    %partials = view.load %scratch_view[%c258_slot] : view<260xi32> -> i32
    %half_bound = index.assume %half [lt(%half, %tokens)] : index
    view.store %partials, %tiles_view[%half_bound] : i32, view<[%tokens]xi32>
  }
  kernel.return
}
"""


CHUNKS = (V + 127) // 128
LOGITS_DEF = ("// Load-time capability (card config llm.logits, default off): export the logits rows of flagged spans (g_logits_export).\n"
              "config.def @llm.logits = false : i1\n\n"
              "// Rows of the logits region this stage may write (prepare.loom: min(spans, rows) under llm.logits).\n"
              "config.def @llm.logit_slots = 0 : index\n\n") if os.environ.get("LLM_LOGITS", "1") != "0" else ""
LOGITS_TAIL = ("  // Opt-in logits readback: folded away unless the card config sets llm.logits (default stages are identical without it).\n"
               "  %logits_on = config.get @llm.logits : i1\n  scf.if %logits_on {\n"
               "    %logit_slots = config.get @llm.logit_slots : index\n"
               "    kernel.launch @g_logits_export[%spans](%spans, %logit_slots, %metadata, %logits, %outputs) : [index](index, index, buffer, buffer, buffer)\n  }\n"
               ) if os.environ.get("LLM_LOGITS", "1") != "0" else ""


def eos_text():
    ids = CFG.get("extra_eos_ids", [])
    t = ["        %terminal_0 = scalar.constant false : i1"]
    for i, e in enumerate(ids):
        t.append(f"        %eid{i} = scalar.constant {e} : i32\n        %eis{i} = scalar.cmpi eq, %winner, %eid{i} : i32\n        %terminal_{i + 1} = scalar.ori %terminal_{i}, %eis{i} : i1")
    t.append(f"        %token = scf.select %terminal_{len(ids)}, %eos, %winner : i32")
    return "\n".join(t)


# Parallel top-k for sampled spans (loom-skills#1794). g_head_topk: workgroup (span, slice) takes the k (<= 64) largest logits of
# its slice of the vocabulary, in (value desc, index asc) order, into `partials` (entry slice x 64 + r of the span's row: value
# bits, token id; the greedy branch's per-chunk partials of that span are not read). g_head_select merges the slices' lists. The
# set and order equal the old k whole-row scans (the top k of a union is the merge of each part's top k), so seeded draws are
# unchanged. A slice is about 8192 logits: S x 64 entries fit the CHUNKS-entry partials row, and each lane holds its N logits
# in registers across the k rounds (only the round's winning lane rescans). An allowed-token mask (#1796) belongs in
# topk_logit(): each slice then selects from the masked values and the merge is unchanged (penalties are already in the
# logits: g_penalize).
# ---- Penalties (loom-skills#1797): presence / frequency / repeat over llama.cpp's penalty_last_n = 64 window, min_p.
# Every row keeps the token at position x in slot x % RING of a ring after the recurrent state of its recurrent slot
# (storage.loom; build.py passes the offset as LLM_RING_OFFSET). The runtime forks, snapshots and restores the slot with the
# rest of the row's state, so the window is right after a resumed history, a prefix-cache hit or a checkpoint. g_hist
# writes each span's inputs (the last RING positions of it; a span at the fork first copies the reader's ring) for every
# span, penalized or not. A speculative verification span writes its drafts too: a rejected draft sits at a position the
# next span writes again before any window reads it, and a span of at most RING - 64 tokens never overwrites the committed
# window, so accepted drafts count and rejected ones do not. g_penalize changes at most 64 logits of a row whose span
# carries flags bit 5 (encode_epoch: the row set a penalty or min_p), in the space llama.cpp samples in (after the softcap
# or the logit divisor; pen_space / pen_back); g_head_topk / g_head_select then select from the changed row. An
# allowed-token mask (#1796) belongs in topk_logit(), after these.
RING = 128
PEN_WINDOW = 64


def ring_offset():
    """Byte offset of the token ring in a recurrent slot: after the recurrent state (gated delta-net, short-conv), 256-aligned."""
    v = os.environ.get("LLM_RING_OFFSET")
    if v:
        return int(v)
    b = GDN["slot_bytes"] if GDN else 0
    if CFG.get("shortconv_layers"):   # the same sum as build.py: the short-conv history is in the slot too
        try:
            from gen_sconv import sconv_geometry
        except ImportError:
            raise SystemExit("gen_llm.py: a short-conv model needs LLM_RING_OFFSET (build.py sets it) or gen_sconv.py on the path")
        b += sconv_geometry(CFG)["slot_bytes"]
    return (b + 255) // 256 * 256


PENALTY_RECORD = """
// The 16-byte penalty record {presence, frequency, repeat, min_p} of span `span` of a `count`-span packet: after the
// 36-byte plan records and their 4-byte table (control.loom encode_epoch, draft g_spec_rows).
func.def inline @g_penalty_record(%count: index, %span: index) -> (offset) {
  %c16 = index.constant 16 : offset
  %c40 = index.constant 40 : offset
  %plans = index.scale %count, %c40 : index, offset -> offset
  %base = index.add %c16, %plans : offset
  %record = index.scale %span, %c16 : index, offset -> offset
  %at = index.add %base, %record : offset
  func.return %at : offset
}
"""


def pen_space(ind):
    """%py = the logit llama.cpp sees for raw %px (SOFTCAP_STORE's transform)."""
    if _SC:
        return (f"{ind}%pk = scalar.constant {float(_LS) / float(_SC)} : f32\n{ind}%pa = scalar.mulf %px, %pk : f32\n"
                f"{ind}%pa2 = scalar.addf %pa, %pa : f32\n{ind}%pe = scalar.expf<afn> %pa2 : f32\n"
                f"{ind}%pd = scalar.addf %pe, %one_f : f32\n{ind}%pq = scalar.divf %two_f, %pd : f32\n"
                f"{ind}%pt = scalar.subf %one_f, %pq : f32\n{ind}%pcap = scalar.constant {float(_SC)} : f32\n"
                f"{ind}%py = scalar.mulf %pt, %pcap : f32\n")
    if CFG.get("logit_divisor"):
        return (f"{ind}%pk = scalar.constant {1.0 / float(CFG['logit_divisor'])!r} : f32\n"
                f"{ind}%py = scalar.mulf %px, %pk : f32\n")
    return f"{ind}%py = scalar.addf %px, %zero_f : f32\n"


def pen_back(ind):
    """%pz = the raw logit whose pen_space is the penalized %py2. A softcap: atanh inside (-1, 1); a value at or past the cap
    has no raw preimage, so it is stored as scale * z / cap = +-(PEN_FAR + |y|), which ranks above (below) every real logit
    and SOFTCAP_STORE decodes back to y exactly (llama.cpp applies penalties after the softcap, unclamped)."""
    if _SC:
        return (f"{ind}%pcap_inv = scalar.constant {1.0 / float(_SC)!r} : f32\n{ind}%pu_raw = scalar.mulf %py2, %pcap_inv : f32\n"
                f"{ind}%plim = scalar.constant 0.99999988 : f32\n{ind}%pnlim = scalar.constant -0.99999988 : f32\n"
                f"{ind}%pu_hi = scalar.minnumf %pu_raw, %plim : f32\n{ind}%pu = scalar.maxnumf %pu_hi, %pnlim : f32\n"
                f"{ind}%pn = scalar.addf %one_f, %pu : f32\n{ind}%pm = scalar.subf %one_f, %pu : f32\n"
                f"{ind}%pr = scalar.divf %pn, %pm : f32\n{ind}%pl = scalar.logf<afn> %pr : f32\n"
                f"{ind}%pscale = scalar.constant {0.5 * float(_SC) / float(_LS)!r} : f32\n{ind}%pz_t = scalar.mulf %pl, %pscale : f32\n"
                f"{ind}%pover = scalar.cmpf oge, %pu_raw, %plim : f32\n{ind}%punder = scalar.cmpf ole, %pu_raw, %pnlim : f32\n"
                f"{ind}%pfar = scalar.ori %pover, %punder : i1\n{ind}%pyabs = scalar.absf %py2 : f32\n"
                f"{ind}%pfar_at = scalar.constant {PEN_FAR} : f32\n{ind}%pfar_s = scalar.addf %pyabs, %pfar_at : f32\n"
                f"{ind}%pfar_n = scalar.subf %zero_f, %pfar_s : f32\n{ind}%pfar_signed = scf.select %punder, %pfar_n, %pfar_s : f32\n"
                f"{ind}%pfar_k = scalar.constant {float(_SC) / float(_LS)!r} : f32\n{ind}%pfar_z = scalar.mulf %pfar_signed, %pfar_k : f32\n"
                f"{ind}%pz = scf.select %pfar, %pfar_z, %pz_t : f32\n")
    if CFG.get("logit_divisor"):
        return (f"{ind}%pkd = scalar.constant {float(CFG['logit_divisor'])!r} : f32\n"
                f"{ind}%pz = scalar.mulf %py2, %pkd : f32\n")
    return f"{ind}%pz = scalar.addf %py2, %zero_f : f32\n"


def pen_ids(ind):
    """%pid = the token id of input %pin (-1: an image feature row, which llama.cpp does not count)."""
    if not VISION:
        return f"{ind}%pid = view.load %pids[%pin] : view<[%tokens]xi32> -> i32\n"
    return (f"{ind}%pe0 = index.mul %pin, %pstride : index\n{ind}%pe = index.assume %pe0 [lt(%pe0, %pn_ids)] : index\n"
            f"{ind}%pid_raw = view.load %pids[%pe] : view<[%pn_ids]xi32> -> i32\n"
            # the feature word exists only in 8-word (mixed) records: a text epoch's last input has nothing after it
            f"{ind}%pfeat = scf.if %pmixed -> (i32) {{\n"
            f"{ind}  %pf0 = index.add %pe0, %c1 : index\n{ind}  %pf = index.assume %pf0 [lt(%pf0, %pn_ids)] : index\n"
            f"{ind}  %pfeat_raw = view.load %pids[%pf] : view<[%pn_ids]xi32> -> i32\n"
            f"{ind}  scf.yield %pfeat_raw : i32\n"
            f"{ind}}} else {{\n{ind}  scf.yield %c0_i32 : i32\n{ind}}}\n"
            f"{ind}%pis_feat = scalar.cmpi ne, %pfeat, %c0_i32 : i32\n"
            f"{ind}%pid = scf.select %pis_feat, %minus_one, %pid_raw : i32\n")


def penalty_kernel(name, update, penalize):
    """g_hist (update): the ring of each span's row; g_penalize (penalize): the changed logits of each row of a head packet
    (the epoch metadata, or the verifier's per-prediction records); g_hist_penalize: both, for an advance (one row per span)."""
    args = ["%spans_arg: index"] + (["%tokens_arg: index"] if update else []) + ["%metadata: buffer"] + \
        (["%ids: buffer"] if update else []) + ["%origins: buffer", "%arena: buffer"] + (["%logits: buffer"] if penalize else [])
    ids_view = ""
    if update:
        ids_view = ("      %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 65536)] : index\n" if not VISION else
                    "      %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 65536)] : index\n"
                    "      %pmixed_word = view.load %header[2] : view<4xi32> -> i32\n"
                    "      %pmixed = scalar.cmpi ne, %pmixed_word, %c0_i32 : i32\n"
                    "      %pone = index.constant 1 : index\n      %peight = index.constant 8 : index\n"
                    "      %pstride = scf.select %pmixed, %peight, %pone : index\n"
                    "      %pn_ids = index.mul %tokens, %pstride : index\n")
        ids_view += (f"      %pids = buffer.view %ids[%zero] : buffer -> view<[%tokens]xi32>\n" if not VISION else
                     f"      %pids = buffer.view %ids[%zero] : buffer -> view<[%pn_ids]xi32>\n")
    mirror = ""
    if update and penalize:   # the window below reads this kernel's ring through workgroup memory, never another lane's global store
        mirror = f"""    %mirror_bytes = index.constant {RING * 4} : offset
    %mirror_buffer = buffer.alloca<workgroup> align(16) %mirror_bytes : buffer
    %mirror = buffer.view %mirror_buffer[%zero] : buffer -> view<{RING}xi32>
    view.store %now, %mirror[%slot] : i32, view<{RING}xi32>
"""
    upd = f"""    // The ring: lane L owns position x = end - {RING} + L (slot x mod {RING}): the span's input when x >= start, else at
    // the fork of a span that continues another slot's state the reader's entry, else the entry as it is. One lane per slot,
    // so no lane depends on another lane's global store.
    %nonempty = scalar.cmpi sgt, %length32, %c0_i32 : i32
    %lane32 = index.cast %lane : index to i32
    %ring_back = scalar.constant {RING} : i32
    %end_back = scalar.subi %end32, %ring_back : i32
    %x = scalar.addi %end_back, %lane32 : i32
    %slot32 = scalar.andi %x, %ring_mask : i32
    %slot_bound = scalar.assume %slot32 [range(%slot32, 0, {RING - 1})] : i32
    %slot = index.cast %slot_bound : i32 to index
    %old = view.load %ring[%slot] : view<{RING}xi32> -> i32
    %now = scf.if %nonempty -> (i32) {{
{ids_view}      %start64 = scalar.extui %start32 : i32 to i64
      %at_fork = scalar.cmpi eq, %start64, %fork64 : i64
      %continues = scalar.cmpi ne, %start32, %c0_i32 : i32
      %forked = scalar.cmpi ne, %read64, %write64 : i64
      %fork_continues = scalar.andi %at_fork, %continues : i1
      %copy = scalar.andi %fork_continues, %forked : i1
      %in_span = scalar.cmpi sge, %x, %start32 : i32
      %value = scf.if %in_span -> (i32) {{
        %offset32 = scalar.subi %x, %start32 : i32
        %input32 = scalar.addi %first32, %offset32 : i32
        %input_bound = scalar.assume %input32 [range(%input32, 0, 65535)] : i32
        %pin_raw = index.cast %input_bound : i32 to index
        %pin = index.assume %pin_raw [lt(%pin_raw, %tokens)] : index
{pen_ids("        ")}        scf.yield %pid : i32
      }} else {{
        %kept = scf.if %copy -> (i32) {{
          %reader_bound = scalar.assume %read64 [range(%read64, 0, 9223372036854775807)] : i64
          %reader_base = index.cast %reader_bound : i64 to offset
          %source_at = index.add %reader_base, %ring_offset : offset
          %source = buffer.view %arena[%source_at] : buffer -> view<{RING}xi32>
          %copied = view.load %source[%slot] : view<{RING}xi32> -> i32
          scf.yield %copied : i32
        }} else {{
          scf.yield %old : i32
        }}
        scf.yield %kept : i32
      }}
      %changes = scalar.ori %in_span, %copy : i1
      scf.if %changes {{
        view.store %value, %ring[%slot] : i32, view<{RING}xi32>
      }}
      scf.yield %value : i32
    }} else {{
      scf.yield %old : i32
    }}
{mirror}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
""" if update else ""
    pnl = f"""    // Penalties of the token drawn at position end: counts over positions [end - {PEN_WINDOW}, end), each distinct token
    // changed once (by its first lane): llama.cpp's repeat (divide a positive logit, multiply a negative one), then
    // minus count * frequency + presence.
    %c32_i32 = scalar.constant 32 : i32
    %selected_bits = scalar.andi %flags, %c1_i32 : i32
    %penalty_bits = scalar.andi %flags, %c32_i32 : i32
    %selected = scalar.cmpi ne, %selected_bits, %c0_i32 : i32
    %penalized = scalar.cmpi ne, %penalty_bits, %c0_i32 : i32
    %marked = scalar.andi %selected, %penalized : i1
    scf.if %marked {{
      %penalty_at = func.call @g_penalty_record(%count, %span) : (index, index) -> (offset)
      %penalty_view = buffer.view %metadata[%penalty_at] : buffer -> view<4xf32>
      %presence = view.load %penalty_view[0] : view<4xf32> -> f32
      %frequency = view.load %penalty_view[1] : view<4xf32> -> f32
      %repeat = view.load %penalty_view[2] : view<4xf32> -> f32
      %has_presence = scalar.cmpf one, %presence, %zero_f : f32
      %has_frequency = scalar.cmpf one, %frequency, %zero_f : f32
      %has_repeat = scalar.cmpf one, %repeat, %one_f : f32
      %has_additive = scalar.ori %has_presence, %has_frequency : i1
      %active = scalar.ori %has_additive, %has_repeat : i1
      scf.if %active {{
        %window_bytes = index.constant {PEN_WINDOW * 4} : offset
        %window_buffer = buffer.alloca<workgroup> align(16) %window_bytes : buffer
        %window = buffer.view %window_buffer[%zero] : buffer -> view<{PEN_WINDOW}xi32>
        %wlane32 = index.cast %lane : index to i32
        %in_window = index.cmp ult, %lane, %c_window : index
        %window_back = scalar.constant {PEN_WINDOW} : i32
        %window_begin = scalar.subi %end32, %window_back : i32
        %wx = scalar.addi %window_begin, %wlane32 : i32
        %positive_position = scalar.cmpi sge, %wx, %c0_i32 : i32
        %wslot32 = scalar.andi %wx, %ring_mask : i32
        %wslot_bound = scalar.assume %wslot32 [range(%wslot32, 0, {RING - 1})] : i32
        %wslot = index.cast %wslot_bound : i32 to index
        %ring_token = view.load {"%mirror" if update else "%ring"}[%wslot] : view<{RING}xi32> -> i32
        %window_token = scf.select %positive_position, %ring_token, %minus_one : i32
        scf.if %in_window {{
          %wl = index.assume %lane [range(%lane, 0, {PEN_WINDOW - 1})] : index
          view.store %window_token, %window[%wl] : i32, view<{PEN_WINDOW}xi32>
        }}
        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
        %vocab32 = scalar.constant {V} : i32
        %known = scalar.cmpi sge, %window_token, %c0_i32 : i32
        %in_vocab = scalar.cmpi slt, %window_token, %vocab32 : i32
        %token_ok = scalar.andi %known, %in_vocab : i1
        %lane_ok = scalar.andi %in_window, %token_ok : i1
        scf.if %lane_ok {{
          %times, %earlier = scf.for %q = [%c0 to %c_window step %c1](%n = %c0_i32 : i32, %e = %c0_i32 : i32) -> (i32, i32) {{
            %qb = index.assume %q [range(%q, 0, {PEN_WINDOW - 1})] : index
            %other = view.load %window[%qb] : view<{PEN_WINDOW}xi32> -> i32
            %same = scalar.cmpi eq, %other, %window_token : i32
            %same32 = scalar.extui %same : i1 to i32
            %before = index.cmp ult, %q, %lane : index
            %same_before = scalar.andi %same, %before : i1
            %before32 = scalar.extui %same_before : i1 to i32
            %n_next = scalar.addi %n, %same32 : i32
            %e_next = scalar.addi %e, %before32 : i32
            scf.yield %n_next, %e_next : i32, i32
          }}
          %first_of_token = scalar.cmpi eq, %earlier, %c0_i32 : i32
          scf.if %first_of_token {{
            %token_bound = scalar.assume %window_token [range(%window_token, 0, {V - 1})] : i32
            %token_index = index.cast %token_bound : i32 to index
            %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CHUNKS * 128}xf32>
            %px = view.load %logit_view[%span, %token_index] : view<[%spans]x{CHUNKS * 128}xf32> -> f32
{pen_space("            ")}            %nonpositive = scalar.cmpf ole, %py, %zero_f : f32
            %py_scaled = scalar.mulf %py, %repeat : f32
            %py_divided = scalar.divf %py, %repeat : f32
            %py1 = scf.select %nonpositive, %py_scaled, %py_divided : f32
            %times_f = scalar.sitofp %times : i32 to f32
            %by_frequency = scalar.mulf %times_f, %frequency : f32
            %additive = scalar.addf %by_frequency, %presence : f32
            %py2 = scalar.subf %py1, %additive : f32
{pen_back("            ")}            view.store %pz, %logit_view[%span, %token_index] : f32, view<[%spans]x{CHUNKS * 128}xf32>
          }}
        }}
      }}
    }}
""" if penalize else ""
    return f"""
kernel.def export("{name}") @{name}(%spans: index) {{
  %c1 = index.constant 1 : index
  %c_lanes = index.constant {RING} : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c_lanes, %c1, %c1) : index
}} launch({", ".join(args)}) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 65536)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {RING - 1})] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c_window = index.constant {PEN_WINDOW} : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %minus_one = scalar.constant -1 : i32
  %ring_mask = scalar.constant {RING - 1} : i32
  %zero_f = scalar.constant 0.0 : f32
  %one_f = scalar.constant 1.0 : f32
  %two_f = scalar.constant 2.0 : f32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 65536)] : i32
  %count = index.cast %count_bound : i32 to index
  %live_span = index.cmp ult, %span, %count : index
  scf.if %live_span {{
    %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
    %length32 = view.load %packets[%span, 0] : view<[%spans]x9xi32> -> i32
    %start32 = view.load %packets[%span, 1] : view<[%spans]x9xi32> -> i32
    %row32 = view.load %packets[%span, 3] : view<[%spans]x9xi32> -> i32
    %first32 = view.load %packets[%span, 4] : view<[%spans]x9xi32> -> i32
    %flags = view.load %packets[%span, 6] : view<[%spans]x9xi32> -> i32
    %end32 = scalar.addi %start32, %length32 : i32
    %row_bound = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_bound : i32 to index
    %origin_stride = index.constant 40 : offset
    %origin_at = index.scale %row, %origin_stride : index, offset -> offset
    %origin_record = buffer.view %origins[%origin_at] : buffer -> view<5xi64>
    %read64 = view.load %origin_record[0] : view<5xi64> -> i64
    %write64 = view.load %origin_record[1] : view<5xi64> -> i64
    %fork64 = view.load %origin_record[3] : view<5xi64> -> i64
    %writer_bound = scalar.assume %write64 [range(%write64, 0, 9223372036854775807)] : i64
    %writer_base = index.cast %writer_bound : i64 to offset
    %ring_offset = index.constant {ring_offset()} : offset
    %ring_at = index.add %writer_base, %ring_offset : offset
    %ring = buffer.view %arena[%ring_at] : buffer -> view<{RING}xi32>
{upd}{pnl}  }}
  kernel.return
}}
"""


def penalty_kernels():
    return PENALTY_RECORD.replace("@g_penalty_record", "@g_penalty_record_p") + "".join(
        penalty_kernel(n, u, q) for n, u, q in (("g_hist", True, False), ("g_penalize", False, True), ("g_hist_penalize", True, True))
    ).replace("@g_penalty_record(", "@g_penalty_record_p(")


PROGRAM_HEAD = re.compile(r"^(command\.def|template\.def)\b[^\n]*?@(\w+)\(", re.M)
TOPK_FIRST = re.compile(r"^( *)kernel\.launch @g_head_(?:topk|select)\[(%\w+)\]\((%\w+), (%\w+), (%\w+), (%\w+)", re.M)


def penalty_wiring(program):
    """Before the first head selection of each target program: the advance's g_hist_penalize over its spans (one row each),
    the verifier's g_hist over its spans then g_penalize over its per-prediction records. Drafter programs are untouched
    (their records never carry flags bit 5)."""
    heads = list(PROGRAM_HEAD.finditer(program))
    out, last = [], 0
    for n, h in enumerate(heads):
        end = heads[n + 1].start() if n + 1 < len(heads) else len(program)
        body = program[h.start():end]
        name = h.group(2)
        m = TOPK_FIRST.search(body)
        if m and (name == "llm_advance" or name.startswith("llm_advance_body") or name == "llm_verify"):
            ind, rows, meta = m.group(1), m.group(3), m.group(4)
            logits = m.group(5) if "g_head_topk" in m.group(0) else m.group(6)
            if meta == "%metadata":
                launch = (f"{ind}kernel.launch @g_hist_penalize[{rows}]({rows}, %t, %metadata, %tokens, %origins, %arena, {logits}) : "
                          "[index](index, index, buffer, buffer, buffer, buffer, buffer)\n")
            else:
                launch = (f"{ind}kernel.launch @g_hist[%spans](%spans, %t, %metadata, %tokens, %origins, %arena) : "
                          "[index](index, index, buffer, buffer, buffer, buffer)\n"
                          f"{ind}kernel.launch @g_penalize[{rows}]({rows}, {meta}, %origins, %arena, {logits}) : "
                          "[index](index, buffer, buffer, buffer, buffer)\n")
            body = body[:m.start()] + launch + body[m.start():]
            assert body.count("@g_hist") == 1, name
        out.append(program[last:h.start()] + body)
        last = end
    out.append(program[last:])
    return "".join(out)


def topk_shape():
    """(slices S, slice length L, logits per lane N) of the current V / CHUNKS; S = 0: the vocabulary is under 64 chunks and
    the old scan path is used."""
    S = min(CHUNKS // 64, 64)
    if S == 0:
        return 0, 0, 0
    Ls = -(-V // S)
    return S, Ls, -(-Ls // 256)


def topk_parallel():
    return topk_shape()[0] > 0


TOPK_K = """        %c64_i32 = scalar.constant 64 : i32
        %k_set = scalar.cmpi sgt, %top_k_raw, %c0_i32 : i32
        %k_small = scalar.minsi %top_k_raw, %c64_i32 : i32
        %k_sampled = scf.select %k_set, %k_small, %c64_i32 : i32
        %k32 = scf.select %greedy, %c1_i32, %k_sampled : i32
        %k_bound = scalar.assume %k32 [range(%k32, 1, 64)] : i32
        %k = index.cast %k_bound : i32 to index
"""


def topk_logit(ind, j):
    """The value lane-slot j's candidate is ranked by (%x{j}, from %raw{j}); the place for a mask or penalties."""
    return f"{ind}%x{j} = scf.select %in{j}, %raw{j}, %neg_inf : f32\n"


def topk_lane_best(ind, pv, pi, out):
    """%{out}_v / %{out}_i: this lane's largest logit strictly after (pv, pi) in (value desc, index asc) order (the old scan's
    test per element; the lane's slots are in ascending index order, so a strictly greater value keeps the earliest)."""
    _, _, N = topk_shape()
    t, bv, bi = [], "%neg_inf", "%big"
    for j in range(N):
        t.append(f"{ind}%{out}_b{j} = scalar.cmpf olt, %x{j}, {pv} : f32\n"
                 f"{ind}%{out}_t{j} = scalar.cmpf oeq, %x{j}, {pv} : f32\n"
                 f"{ind}%{out}_a{j} = scalar.cmpi sgt, %id{j}, {pi} : i32\n"
                 f"{ind}%{out}_ta{j} = scalar.andi %{out}_t{j}, %{out}_a{j} : i1\n"
                 f"{ind}%{out}_e{j} = scalar.ori %{out}_b{j}, %{out}_ta{j} : i1\n"
                 f"{ind}%{out}_g{j} = scalar.cmpf ogt, %x{j}, {bv} : f32\n"
                 f"{ind}%{out}_k{j} = scalar.andi %{out}_e{j}, %{out}_g{j} : i1\n"
                 f"{ind}%{out}_v{j} = scf.select %{out}_k{j}, %x{j}, {bv} : f32\n"
                 f"{ind}%{out}_i{j} = scf.select %{out}_k{j}, %id{j}, {bi} : i32\n")
        bv, bi = f"%{out}_v{j}", f"%{out}_i{j}"
    t.append(f"{ind}%{out}_v = scalar.addf {bv}, %zero_f : f32\n{ind}%{out}_i = scalar.addi {bi}, %c0_i32 : i32\n")
    return "".join(t)


def head_topk():
    """g_head_topk[spans, S]: each workgroup's slice top-k into `partials` for the selected sampled spans; greedy and
    unselected spans exit at once."""
    S, Ls, N = topk_shape()
    ind = "        "
    loads = []
    for j in range(N):
        loads.append(f"{ind}%off{j} = index.constant {j * 256} : index\n{ind}%p{j} = index.add %lo_lane, %off{j} : index\n"
                     f"{ind}%in{j} = index.cmp ult, %p{j}, %hi : index\n{ind}%q{j} = scf.select %in{j}, %p{j}, %c0 : index\n"
                     f"{ind}%v{j} = index.assume %q{j} [range(%q{j}, 0, {V - 1})] : index\n"
                     f"{ind}%raw{j} = view.load %logit_view[%span, %v{j}] : view<[%spans]x{CHUNKS * 128}xf32> -> f32\n"
                     f"{ind}%id{j} = index.cast %v{j} : index to i32\n" + topk_logit(ind, j))
    return f"""
kernel.def export("g_head_topk") @g_head_topk(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %slices = index.constant {S} : index
  kernel.launch.config workgroups(%spans, %slices, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%spans_arg: index, %metadata: buffer, %logits: buffer, %partials: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %slice_id = kernel.workgroup.id<y> : index
  %slice = index.assume %slice_id [range(%slice_id, 0, {S - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %minus_one = scalar.constant -1 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_inf = scalar.constant -3.0e38 : f32
  %pos_inf = scalar.constant 3.0e38 : f32
  %big = scalar.constant 2147483647 : i32
  %true = scalar.constant true : i1
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %live_span = index.cmp ult, %span, %count : index
  scf.if %live_span {{
    %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
    %flags = view.load %packets[%span, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    scf.if %selected {{
      %temperature_bits = view.load %packets[%span, 2] : view<[%spans]x9xi32> -> i32
      %temperature = scalar.bitcast %temperature_bits : i32 to f32
      %greedy = scalar.cmpf ole, %temperature, %zero_f : f32
      %sampled = scalar.xori %greedy, %true : i1
      // A penalized greedy span (flags bit 5, g_penalize changed its logits) takes its argmax from here too (k = 1).
      %c32_i32 = scalar.constant 32 : i32
      %penalty_bits = scalar.andi %flags, %c32_i32 : i32
      %penalized = scalar.cmpi ne, %penalty_bits, %c0_i32 : i32
      %selects = scalar.ori %sampled, %penalized : i1
      scf.if %selects {{
        %top_k_raw = view.load %packets[%span, 7] : view<[%spans]x9xi32> -> i32
{TOPK_K}        %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CHUNKS * 128}xf32>
        %list_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CHUNKS}x2xi32>
        %slice_len = index.constant {Ls} : index
        %vocab = index.constant {V} : index
        %lo = index.mul %slice, %slice_len : index
        %hi_raw = index.add %lo, %slice_len : index
        %hi = index.min %hi_raw, %vocab : index
        %lo_lane = index.add %lo, %lane : index
        %list0 = index.mul %slice, %c64 : index
        %first = index.cmp eq, %lane, %c0 : index
{"".join(loads)}{topk_lane_best(ind, "%pos_inf", "%minus_one", "s0")}        // k rounds: the slice's largest logit after the previous pick; only the winning lane looks for its next one.
        %last_v, %last_i = scf.for %r = [%c0 to %k step %c1](%cv = %s0_v : f32, %ci = %s0_i : i32) -> (f32, i32) {{
          %best = kernel.workgroup.reduce<maxnumf> %cv : f32
          %is_best = scalar.cmpf oeq, %cv, %best : f32
          %cand_id = scf.select %is_best, %ci, %big : i32
          %winner = kernel.workgroup.reduce<minsi> %cand_id : i32
          scf.if %first {{
            %entry_raw = index.add %list0, %r : index
            %entry = index.assume %entry_raw [range(%entry_raw, 0, {S * 64 - 1})] : index
            %best_bits = scalar.bitcast %best : f32 to i32
            view.store %best_bits, %list_view[%span, %entry, %c0] : i32, view<[%spans]x{CHUNKS}x2xi32>
            view.store %winner, %list_view[%span, %entry, %c1] : i32, view<[%spans]x{CHUNKS}x2xi32>
          }}
          %won = scalar.cmpi eq, %ci, %winner : i32
          %nv, %ni = scf.if %won -> (f32, i32) {{
{topk_lane_best("            ", "%best", "%winner", "s1")}            scf.yield %s1_v, %s1_i : f32, i32
          }} else {{
            scf.yield %cv, %ci : f32, i32
          }}
          scf.yield %nv, %ni : f32, i32
        }}
      }}
    }}
  }}
  kernel.return
}}
"""


TOPK_LAUNCH = re.compile(r"^( *)kernel\.launch @g_head_select\[(%\w+)\]\((%\w+), (%\w+), (%\w+), (%\w+), (%\w+)\) :", re.M)


def topk_wiring(program):
    """Every g_head_select launch (target, verify, drafter programs) is preceded by g_head_topk on the same spans,
    metadata, logits and partials."""
    out = TOPK_LAUNCH.sub(lambda m: f"{m.group(1)}kernel.launch @g_head_topk[{m.group(2)}]({m.group(3)}, {m.group(4)}, {m.group(6)}, "
                                    f"{m.group(5)}) : [index](index, buffer, buffer, buffer)\n" + m.group(0), program)
    # a launch the pattern missed (another layout, a patch) would merge stale partials into wrong sampled tokens: refuse it
    for part in re.split(r"^(?=command\.def|template\.def)", out, flags=re.M):
        name = re.match(r"\S+[^\n]*?@(\w+)\(", part)
        assert part.count("@g_head_select[") == part.count("@g_head_topk["), \
            f"topk_wiring: {name.group(1) if name else 'program'} has a g_head_select launch without its g_head_topk"
    return out


def topk_merge():
    """g_head_select's sampled candidates from g_head_topk's S sorted lists: copied to workgroup memory, lane s < S holds the
    head of list s, and each of the k rounds takes the largest head (lowest token id on a tie), the lists' own order."""
    S, _, _ = topk_shape()
    return f"""        %list_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CHUNKS}x2xi32>
        %list_bytes = index.constant {S * 64 * 8} : offset
        %lists = buffer.alloca<workgroup> align(16) %list_bytes : buffer
        %list_v = buffer.view %lists[%zero] : buffer -> view<{S * 64}xf32>
        %list_i_at = index.constant {S * 64 * 4} : offset
        %list_i = buffer.view %lists[%list_i_at] : buffer -> view<{S * 64}xi32>
        %entries = index.constant {S * 64} : index
        scf.for %e = [%lane to %entries step %c256] {{
          %be = index.assume %e [range(%e, 0, {S * 64 - 1})] : index
          %vb = view.load %list_view[%span, %be, %c0] : view<[%spans]x{CHUNKS}x2xi32> -> i32
          %ib = view.load %list_view[%span, %be, %c1] : view<[%spans]x{CHUNKS}x2xi32> -> i32
          %vf = scalar.bitcast %vb : i32 to f32
          view.store %vf, %list_v[%be] : f32, view<{S * 64}xf32>
          view.store %ib, %list_i[%be] : i32, view<{S * 64}xi32>
        }}
        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
        %slices = index.constant {S} : index
        %c64 = index.constant 64 : index
        %own = index.cmp ult, %lane, %slices : index
        %own_lane = scf.select %own, %lane, %c0 : index
        %list0_raw = index.mul %own_lane, %c64 : index
        %list0 = index.assume %list0_raw [range(%list0_raw, 0, {S * 64 - 64})] : index
        %h0v_raw = view.load %list_v[%list0] : view<{S * 64}xf32> -> f32
        %h0i_raw = view.load %list_i[%list0] : view<{S * 64}xi32> -> i32
        %h0v = scf.select %own, %h0v_raw, %neg_inf : f32
        %h0i = scf.select %own, %h0i_raw, %big : i32
        // k rounds: the largest list head; the winning list advances.
        %last_v, %last_i, %last_h = scf.for %r = [%c0 to %k step %c1](%hv = %h0v : f32, %hi = %h0i : i32, %h = %c0 : index) -> (f32, i32, index) {{
          %best = kernel.workgroup.reduce<maxnumf> %hv : f32
          %is_best = scalar.cmpf oeq, %hv, %best : f32
          %cand_id = scf.select %is_best, %hi, %big : i32
          %winner = kernel.workgroup.reduce<minsi> %cand_id : i32
          scf.if %first {{
            %rr = index.assume %r [range(%r, 0, 63)] : index
{SOFTCAP_STORE}
            view.store %winner, %cand_i[%rr] : i32, view<64xi32>
          }}
          %won = scalar.cmpi eq, %hi, %winner : i32
          %nh = index.add %h, %c1 : index
          %more = index.cmp ult, %nh, %k : index
          %won_more = scalar.andi %won, %more : i1
          %go = scalar.andi %won_more, %own : i1
          %nv, %ni = scf.if %go -> (f32, i32) {{
            // h < nh < k <= 64 here: bounding the loop-carried term lets hrx-loom 0.2.0 prove the workgroup load offset (AMDGPU/034)
            %h_in = index.assume %h [range(%h, 0, 62)] : index
            %list1 = index.add %list0, %c1 : index
            %at_raw = index.add %list1, %h_in : index
            %at = index.assume %at_raw [range(%at_raw, 0, {S * 64 - 1})] : index
            %lv = view.load %list_v[%at] : view<{S * 64}xf32> -> f32
            %li = view.load %list_i[%at] : view<{S * 64}xi32> -> i32
            scf.yield %lv, %li : f32, i32
          }} else {{
            %sv = scf.select %won, %neg_inf, %hv : f32
            %si = scf.select %won, %big, %hi : i32
            scf.yield %sv, %si : f32, i32
          }}
          %next_h = scf.select %won, %nh, %h : index
          scf.yield %nv, %ni, %next_h : f32, i32, index
        }}
"""

def topk_candidates():
    """The sampled branch of g_head_select: the k (<= 64) candidates in (value desc, index asc) order into the workgroup's
    cand_v (value, softcapped / divided as llama.cpp's logits) and cand_i (token id), lane 0 storing. With topk_parallel()
    they are the merge of g_head_topk's per-slice lists; otherwise (a vocabulary under 64 chunks) k scans of the whole row
    by this one workgroup, the old path."""
    if topk_parallel():
        return topk_merge()
    return f"""        %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CHUNKS * 128}xf32>
        // k rounds: the largest logit strictly after the previous pick in (value desc, index asc) order.
        %last_v, %last_i = scf.for %r = [%c0 to %k step %c1](%pv = %pos_inf : f32, %pi = %c0_i32 : i32) -> (f32, i32) {{
          %minus_one = scalar.constant -1 : i32
          %prev_i = scalar.addi %pi, %c0_i32 : i32
          %first_round = index.cmp eq, %r, %c0 : index
          %floor_i = scf.select %first_round, %minus_one, %prev_i : i32
          %lv, %li = scf.for %v = [%lane to %vocab step %c256](%bv = %neg_inf : f32, %bi = %big : i32) -> (f32, i32) {{
            %bounded_v = index.assume %v [range(%v, 0, {V - 1})] : index
            %x = view.load %logit_view[%span, %bounded_v] : view<[%spans]x{CHUNKS * 128}xf32> -> f32
            %v32 = index.cast %bounded_v : index to i32
            %below = scalar.cmpf olt, %x, %pv : f32
            %tie = scalar.cmpf oeq, %x, %pv : f32
            %after = scalar.cmpi sgt, %v32, %floor_i : i32
            %tie_after = scalar.andi %tie, %after : i1
            %eligible = scalar.ori %below, %tie_after : i1
            %greater = scalar.cmpf ogt, %x, %bv : f32
            %take = scalar.andi %eligible, %greater : i1
            %nv = scf.select %take, %x, %bv : f32
            %ni = scf.select %take, %v32, %bi : i32
            scf.yield %nv, %ni : f32, i32
          }}
          %best = kernel.workgroup.reduce<maxnumf> %lv : f32
          %is_best = scalar.cmpf oeq, %lv, %best : f32
          %cand_id = scf.select %is_best, %li, %big : i32
          %winner = kernel.workgroup.reduce<minsi> %cand_id : i32
          scf.if %first {{
            %rr = index.assume %r [range(%r, 0, 63)] : index
{SOFTCAP_STORE}
            view.store %winner, %cand_i[%rr] : i32, view<64xi32>
          }}
          scf.yield %best, %winner : f32, i32
        }}
"""


def head():
    """Token selection per selected span: greedy argmax over the per-chunk
    (max logit, argmax) partials when the span's temperature is 0; otherwise
    top-k (k <= 64) candidates from the logits (topk_candidates: the merge of
    g_head_topk's slice lists, launched just before), temperature softmax, top-p,
    and a counter-based draw keyed by (seed, position). Extra end-of-turn ids
    map to the service terminal. Sampling parameters ride in span fields
    2 (temperature f32), 5 (top_p f32), 7 (top_k), 8 (seed) of the metadata; flags
    bit 5 adds the penalty record (g_penalize already changed the logits; min_p
    here), and a penalized greedy span takes the top candidate (k = 1)."""
    return f"""{PENALTY_RECORD}
kernel.def export("g_head_select") @g_head_select(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%spans_arg: index, %metadata: buffer, %partials: buffer, %logits: buffer, %outputs: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %chunks = index.constant {CHUNKS} : index
  %vocab = index.constant {V} : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %zero_f = scalar.constant 0.0 : f32
  %neg_inf = scalar.constant -3.0e38 : f32
  %pos_inf = scalar.constant 3.0e38 : f32
  %big = scalar.constant 2147483647 : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %live_span = index.cmp ult, %span, %count : index
  %cand_bytes = index.constant 512 : offset
  %cand = buffer.alloca<workgroup> align(16) %cand_bytes : buffer
  %cand_v = buffer.view %cand[%zero] : buffer -> view<64xf32>
  %c256o = index.constant 256 : offset
  %cand_i = buffer.view %cand[%c256o] : buffer -> view<64xi32>
  scf.if %live_span {{
    %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
    %flags = view.load %packets[%span, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    scf.if %selected {{
      %temperature_bits = view.load %packets[%span, 2] : view<[%spans]x9xi32> -> i32
      %temperature = scalar.bitcast %temperature_bits : i32 to f32
      %greedy = scalar.cmpf ole, %temperature, %zero_f : f32
      %first = index.cmp eq, %lane, %c0 : index
      // flags bit 5: the row set penalties or min_p (their record follows the plan, see penalty_kernels); a penalized
      // greedy span takes the top candidate of its changed logits (k = 1) instead of the head's argmax partials.
      %c32_i32 = scalar.constant 32 : i32
      %penalty_bits = scalar.andi %flags, %c32_i32 : i32
      %penalized = scalar.cmpi ne, %penalty_bits, %c0_i32 : i32
      %true_head = scalar.constant true : i1
      %unpenalized = scalar.xori %penalized, %true_head : i1
      %plain_greedy = scalar.andi %greedy, %unpenalized : i1
      %chosen_token = scf.if %plain_greedy -> (i32) {{
        %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CHUNKS}x2xi32>
        %bv, %bi = scf.for %c = [%lane to %chunks step %c256](%v = %neg_inf : f32, %i = %big : i32) -> (f32, i32) {{
          %bounded_c = index.assume %c [range(%c, 0, {CHUNKS - 1})] : index
          %bits_value = view.load %partial_view[%span, %bounded_c, %c0] : view<[%spans]x{CHUNKS}x2xi32> -> i32
          %id = view.load %partial_view[%span, %bounded_c, %c1] : view<[%spans]x{CHUNKS}x2xi32> -> i32
          %value = scalar.bitcast %bits_value : i32 to f32
          %better = scalar.cmpf ogt, %value, %v : f32
          %nv = scf.select %better, %value, %v : f32
          %ni = scf.select %better, %id, %i : i32
          scf.yield %nv, %ni : f32, i32
        }}
        %best = kernel.workgroup.reduce<maxnumf> %bv : f32
        %is_best = scalar.cmpf oeq, %bv, %best : f32
        %candidate = scf.select %is_best, %bi, %big : i32
        %winner = kernel.workgroup.reduce<minsi> %candidate : i32
        scf.yield %winner : i32
      }} else {{
        %top_p_bits = view.load %packets[%span, 5] : view<[%spans]x9xi32> -> i32
        %top_p_raw = scalar.bitcast %top_p_bits : i32 to f32
        %top_k_raw = view.load %packets[%span, 7] : view<[%spans]x9xi32> -> i32
        %seed = view.load %packets[%span, 8] : view<[%spans]x9xi32> -> i32
        %c64_i32 = scalar.constant 64 : i32
        %k_set = scalar.cmpi sgt, %top_k_raw, %c0_i32 : i32
        %k_small = scalar.minsi %top_k_raw, %c64_i32 : i32
        %k_sampled = scf.select %k_set, %k_small, %c64_i32 : i32
        %k32 = scf.select %greedy, %c1_i32, %k_sampled : i32
        %k_bound = scalar.assume %k32 [range(%k32, 1, 64)] : i32
        %k = index.cast %k_bound : i32 to index
{topk_candidates()}        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
        %drawn = scf.if %greedy -> (i32) {{
          %top_candidate = view.load %cand_i[0] : view<64xi32> -> i32
          scf.yield %top_candidate : i32
        }} else {{
        // min_p (llama.cpp: after top-k / top-p, on the logits before the temperature): keep l >= max + log(min_p).
        %min_p = scf.if %penalized -> (f32) {{
          %penalty_at = func.call @g_penalty_record(%count, %span) : (index, index) -> (offset)
          %penalty_view = buffer.view %metadata[%penalty_at] : buffer -> view<4xf32>
          %min_p_value = view.load %penalty_view[3] : view<4xf32> -> f32
          scf.yield %min_p_value : f32
        }} else {{
          scf.yield %zero_f : f32
        }}
        %min_p_on = scalar.cmpf ogt, %min_p, %zero_f : f32
        %log_min_p_value = scalar.logf<afn> %min_p : f32
        %log_min_p = scf.select %min_p_on, %log_min_p_value, %neg_inf : f32
        // One lane: softmax(l / T) over the k candidates, keep the top-p prefix, draw.
        %one_f = scalar.constant 1.0 : f32
        %p_ok = scalar.cmpf ogt, %top_p_raw, %zero_f : f32
        %p_low = scalar.minnumf %top_p_raw, %one_f : f32
        %top_p = scf.select %p_ok, %p_low, %one_f : f32
        %inv_t = scalar.divf %one_f, %temperature : f32
        %m = view.load %cand_v[0] : view<64xf32> -> f32
        %total = scf.for %r = [%c0 to %k step %c1](%acc = %zero_f : f32) -> (f32) {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          %l = view.load %cand_v[%rr] : view<64xf32> -> f32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %next = scalar.addf %acc, %w : f32
          scf.yield %next : f32
        }}
        %mass = scalar.mulf %top_p, %total : f32
        // Candidates kept: the shortest prefix whose weight reaches top_p of the total.
        %kept_total, %kept_done = scf.for %r = [%c0 to %k step %c1](%acc = %zero_f : f32, %done = %greedy : i1) -> (f32, i1) {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          %l = view.load %cand_v[%rr] : view<64xf32> -> f32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %added = scalar.addf %acc, %w : f32
          %below_min_p = scalar.cmpf olt, %d, %log_min_p : f32
          %skip = scalar.ori %done, %below_min_p : i1
          %next = scf.select %skip, %acc, %added : f32
          %reached = scalar.cmpf oge, %next, %mass : f32
          %now_done = scalar.ori %skip, %reached : i1
          scf.yield %next, %now_done : f32, i1
        }}
        // Counter-based uniform in [0, 1) from (seed, position of the drawn token).
        %start32 = view.load %packets[%span, 1] : view<[%spans]x9xi32> -> i32
        %length32 = view.load %packets[%span, 0] : view<[%spans]x9xi32> -> i32
        %position = scalar.addi %start32, %length32 : i32
        %golden = scalar.constant -1640531527 : i32
        %mix_a = scalar.constant -2048144789 : i32
        %mix_b = scalar.constant 2146121005 : i32
        %mix_c = scalar.constant -2073254261 : i32
        %c15_i32 = scalar.constant 15 : i32
        %c16_i32 = scalar.constant 16 : i32
        %c8_i32 = scalar.constant 8 : i32
        %h0 = scalar.muli %seed, %golden : i32
        %p0 = scalar.muli %position, %mix_a : i32
        %h1 = scalar.xori %h0, %p0 : i32
        %s1 = scalar.shrui %h1, %c16_i32 : i32
        %h2 = scalar.xori %h1, %s1 : i32
        %h3 = scalar.muli %h2, %mix_b : i32
        %s2 = scalar.shrui %h3, %c15_i32 : i32
        %h4 = scalar.xori %h3, %s2 : i32
        %h5 = scalar.muli %h4, %mix_c : i32
        %s3 = scalar.shrui %h5, %c16_i32 : i32
        %h6 = scalar.xori %h5, %s3 : i32
        %u24 = scalar.shrui %h6, %c8_i32 : i32
        %uf = scalar.uitofp %u24 : i32 to f32
        %scale24 = scalar.constant 5.9604644775390625e-08 : f32
        %u = scalar.mulf %uf, %scale24 : f32
        %target = scalar.mulf %u, %kept_total : f32
        %chosen, %picked = scf.for %r = [%c0 to %k step %c1](%acc = %zero_f : f32, %pick = %big : i32) -> (f32, i32) {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          %l = view.load %cand_v[%rr] : view<64xf32> -> f32
          %id = view.load %cand_i[%rr] : view<64xi32> -> i32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %next = scalar.addf %acc, %w : f32
          %unset = scalar.cmpi eq, %pick, %big : i32
          %hit = scalar.cmpf ogt, %next, %target : f32
          %take = scalar.andi %unset, %hit : i1
          %np = scf.select %take, %id, %pick : i32
          scf.yield %next, %np : f32, i32
        }}
        %fallback = view.load %cand_i[0] : view<64xi32> -> i32
        %unset_final = scalar.cmpi eq, %picked, %big : i32
        %sampled = scf.select %unset_final, %fallback, %picked : i32
        scf.yield %sampled : i32
        }}
        scf.yield %drawn : i32
      }}
      scf.if %first {{
        // Other end-of-turn ids also end the turn: report the service terminal.
        %winner = scalar.addi %chosen_token, %c0_i32 : i32
        %eos = view.load %header[1] : view<4xi32> -> i32
{eos_text()}
        %result = buffer.view %outputs[%zero] : buffer -> view<[%spans]xi32>
        view.store %token, %result[%span] : i32, view<[%spans]xi32>
      }}
    }}
  }}
  kernel.return
}}
"""


def base_vocab():
    """The tokenizer's base vocabulary size: the first id of the trailing run of added (special) tokens, read from
    LLM_TOKENIZER's added_tokens (fleet stubs carry the same list). None without a tokenizer or added tokens."""
    path = os.environ.get("LLM_TOKENIZER")
    if not path or not os.path.exists(path):
        return None
    ids = sorted({t["id"] for t in json.load(open(path, encoding="utf-8")).get("added_tokens", []) if t["id"] < V})
    if not ids:
        return None
    b = ids[-1]
    while b - 1 in ids:
        b -= 1
    return b


def head_select_propose(rows, split, base):
    """g_head_select_p: the greedy argmax of the proposal head's per-chunk partials, mapped back to a token id (row
    index below `split` is the token id; from there the tail segment starts at token id `base`). Proposals are always
    greedy (g_mtp_prepare zeroes the temperature), so the sampling path of g_head_select is not needed."""
    chunks = (rows + 127) // 128
    return f"""
// MTP proposals over the reduced-vocabulary head (PROPOSE_HEAD_ROWS): greedy argmax of {rows} rows, row -> token id.
kernel.def export("g_head_select_p") @g_head_select_p(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%spans_arg: index, %metadata: buffer, %partials: buffer, %logits: buffer, %outputs: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %chunks = index.constant {chunks} : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %neg_inf = scalar.constant -3.0e38 : f32
  %big = scalar.constant 2147483647 : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %live_span = index.cmp ult, %span, %count : index
  scf.if %live_span {{
    %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
    %flags = view.load %packets[%span, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    scf.if %selected {{
      %first = index.cmp eq, %lane, %c0 : index
      %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{chunks}x2xi32>
      %bv, %bi = scf.for %c = [%lane to %chunks step %c256](%v = %neg_inf : f32, %i = %big : i32) -> (f32, i32) {{
        %bounded_c = index.assume %c [range(%c, 0, {chunks - 1})] : index
        %bits_value = view.load %partial_view[%span, %bounded_c, %c0] : view<[%spans]x{chunks}x2xi32> -> i32
        %id = view.load %partial_view[%span, %bounded_c, %c1] : view<[%spans]x{chunks}x2xi32> -> i32
        %value = scalar.bitcast %bits_value : i32 to f32
        %better = scalar.cmpf ogt, %value, %v : f32
        %nv = scf.select %better, %value, %v : f32
        %ni = scf.select %better, %id, %i : i32
        scf.yield %nv, %ni : f32, i32
      }}
      %best = kernel.workgroup.reduce<maxnumf> %bv : f32
      %is_best = scalar.cmpf oeq, %bv, %best : f32
      %candidate = scf.select %is_best, %bi, %big : i32
      %row = kernel.workgroup.reduce<minsi> %candidate : i32
      scf.if %first {{
        %split = scalar.constant {split} : i32
        %shift = scalar.constant {base - split} : i32
        %in_tail = scalar.cmpi sge, %row, %split : i32
        %moved = scalar.addi %row, %shift : i32
        %winner = scf.select %in_tail, %moved, %row : i32
        %eos = view.load %header[1] : view<4xi32> -> i32
{eos_text()}
        %result = buffer.view %outputs[%zero] : buffer -> view<[%spans]xi32>
        view.store %token, %result[%span] : i32, view<[%spans]xi32>
      }}
    }}
  }}
  kernel.return
}}
"""


from gen_gemm import HELPER as GEMM_HELPER   # noqa: E402  formats without a 128/256-row kernel of their own
GEMM_M256 = os.environ.get("GEMM_M256", "1") not in ("", "0", "false", "no")


def linear(fmt, x, s, w, wsize, y, k, n, kval, mode="store", gemm_only=False, width=None):
    """Projection y = x W^T: WMMA GEMM for 64+ tokens (128-row tiles from 128),
    else the decode matrix-vector kernel (1-token or 4-token variant). n: the output width, a literal or an NVAL
    symbol; a symbol another generator defines (the drafters' %nDQ, %nE, ...) comes with its value as width."""
    base = f"g_mv_{fmt}_k{kval}" + ("_swiglu" if mode == "swiglu" else "")
    assert not (fmt in SPLIT and mode == "swiglu"), f"{fmt}: no swiglu kernels (gate and up are two projections)"
    if mode == "swiglu":
        wa, wb = w
        args = f"%t, {k}, {n}, {x}, {s}, {wa}, {wb}, {y}"
        types = f"index, index, index, buffer, buffer, view<{wsize}xi8>, view<{wsize}xi8>, buffer"
        mv_args = f"({n}, %t, %zero_i32, {x}, {wa}, {wb}, {y}) : [index, index](index, index, i32, buffer, view<{wsize}xi8>, view<{wsize}xi8>, buffer)"
    elif fmt in SPLIT:   # weight plane + scale plane (<w>_sc, declared beside it by par())
        ws, wst = f"{w}, {w}_sc", f"view<{wsize}xi8>, view<{wsize // SCALE_DIV[fmt]}xi8>"
        args = f"%t, {k}, {n}, {x}, {s}, {ws}, {y}"
        types = f"index, index, index, buffer, buffer, {wst}, buffer"
        mv_args = f"({n}, %t, %zero_i32, {x}, {ws}, {y}) : [index, index](index, index, i32, buffer, {wst}, buffer)"
    else:
        args = f"%t, {k}, {n}, {x}, {s}, {w}, {y}"
        types = f"index, index, index, buffer, buffer, view<{wsize}xi8>, buffer"
        mv_args = f"({n}, %t, %zero_i32, {x}, {w}, {y}) : [index, index](index, index, i32, buffer, view<{wsize}xi8>, buffer)"
    x16 = {"%h": "%h16", "%o": "%o16", "%f": "%f16"}.get(x, x + "16")   # f16 copy of the activation (GEMM input)
    args = args.replace(f", {x}, {s},", f", {x16}, {s},")
    iq = ACT_Q8 and fmt in IQ_FMTS and kval // 32 <= 1024   # wider K (mv_wide: DFlash feature projections) stays f32
    if iq:   # int8 copy (g_quant_q8, launched beside the g_row_scale_f16 that makes x16): see quant_wiring()
        mv_args = mv_args.replace(f", %zero_i32, {x},", f", %zero_i32, {x16}q,")
    m128 = f"kernel.launch @g_gemm_{fmt}_{mode}_m128[%t, {n}]({args}) : [index, index]({types})"
    if GEMM_M256 and fmt not in GEMM_HELPER:   # 256-row tiles: half the weight dequant per MMA (gen_gemm.gemm_big256)
        m128 = f"""scf.if %huge {{
          kernel.launch @g_gemm_{fmt}_{mode}_m256[%t, {n}]({args}) : [index, index]({types})
        }} else {{
          {m128}
        }}"""
    gemm = f"""scf.if %big {{
        {m128}
      }} else {{
        kernel.launch @g_gemm_{fmt}_{mode}[%t, {n}]({args}) : [index, index]({types})
      }}"""
    # The 128/256-row kernels tile the outputs by 128 (swiglu: 64 of each weight) and compute only whole tiles: an
    # output width they do not divide (gpt-oss: 2880) keeps the 64-row kernel, or the last columns are never written.
    nv = width if width is not None else int(n) if str(n).isdigit() else NVAL.get(n)
    assert nv, f"linear(): output width {n} is neither a literal nor an NVAL symbol: pass width="
    if nv % (64 if mode == "swiglu" else 128):
        gemm = f"kernel.launch @g_gemm_{fmt}_{mode}[%t, {n}]({args}) : [index, index]({types})"
    if gemm_only:
        return gemm
    return f"""scf.if %gemm {{
      {gemm}
    }} else {{
      scf.if %single {{
        kernel.launch @{mv_name(fmt, kval, mode == "swiglu", n, 1, iq)}[{n}, %t]{mv_args}
      }} else {{
        {mv_wide_tokens(fmt, kval, mode == "swiglu", n, mv_args) if iq else
         f"kernel.launch @{mv_name(fmt, kval, mode == 'swiglu', n, 4)}[{n}, %t]{mv_args}"}
      }}
    }}"""


_LIN = [0]


def mv_wide_tokens(fmt, kval, sw, n, mv_args):
    """int8-activation matvec for 2+ tokens: the 4-token kernel up to 4 tokens, the 8-token one up to 8, else the
    16-token one (one weight pass per 16 tokens: 4 drafting streams at depth 3). Every variant rounds each token
    exactly as the 1-token kernel does."""
    _LIN[0] += 1
    k = _LIN[0]
    return (f"""%c4_l{k} = index.constant 4 : index
        %le4_l{k} = index.cmp ule, %t, %c4_l{k} : index
        %c8_l{k} = index.constant 8 : index
        %le8_l{k} = index.cmp ule, %t, %c8_l{k} : index
        scf.if %le4_l{k} {{
          kernel.launch @{mv_name(fmt, kval, sw, n, 4, True)}[{n}, %t]{mv_args}
        }} else {{
          scf.if %le8_l{k} {{
            kernel.launch @{mv_name(fmt, kval, sw, n, 8, True)}[{n}, %t]{mv_args}
          }} else {{
            kernel.launch @{mv_name(fmt, kval, sw, n, 16, True)}[{n}, %t]{mv_args}
          }}
        }}""")

LOGITS = os.environ.get("LLM_LOGITS", "1") != "0"   # choice feature.logits_export: the package carries the opt-in logits readback
LOGITS_OFFSET = 32768        # byte offset of the logits region in the `outputs` allocation: after the 8192 span tokens (4 B each, the llm.spans bound)
LOGITS_FLAG = 1 << 30        # bit 30 of a span's top_k: "export this span's logits row" (old packages read it as k = 64)


def logits_export():
    """Opt-in logits readback (loom-skills#736). Per selected span whose top_k carries bit 30, copy the full-vocabulary row
    (CHUNKS * 128 f32; columns >= vocab are -3e38) from the transient %logits into the `outputs` allocation at
    LOGITS_OFFSET + span * CHUNKS * 512 bytes (spans below the %slots argument: min(spans, rows)), where the host (the embed layer) downloads it after the epoch. Pure copy, no WMMA: no
    rdna4 twin. With a logit softcap the row is the same capped value the sampler's candidates see. Launched only under the load-time
    capability llm.logits, so the default stage compiles without it."""
    sc = ""
    if _SC:
        sc = (f"      %sc_k = scalar.constant {float(_LS) / float(_SC)} : f32\n      %sc_y = scalar.mulf %x, %sc_k : f32\n      %sc_y2 = scalar.addf %sc_y, %sc_y : f32\n"
              f"      %sc_e = scalar.expf<afn> %sc_y2 : f32\n      %sc_one = scalar.constant 1.0 : f32\n      %sc_two = scalar.constant 2.0 : f32\n"
              f"      %sc_d = scalar.addf %sc_e, %sc_one : f32\n      %sc_q = scalar.divf %sc_two, %sc_d : f32\n      %sc_t = scalar.subf %sc_one, %sc_q : f32\n"
              f"      %sc_cap = scalar.constant {float(_SC)} : f32\n      %sc_v0 = scalar.mulf %sc_t, %sc_cap : f32\n"
              # a penalized logit at or past the cap (pen_back's encoding), as SOFTCAP_STORE decodes it
              f"      %sc_abs = scalar.absf %sc_y : f32\n      %sc_far_at = scalar.constant {PEN_FAR} : f32\n"
              f"      %sc_far = scalar.cmpf ogt, %sc_abs, %sc_far_at : f32\n      %sc_mag = scalar.subf %sc_abs, %sc_far_at : f32\n"
              f"      %sc_zero = scalar.constant 0.0 : f32\n      %sc_nmag = scalar.subf %sc_zero, %sc_mag : f32\n"
              f"      %sc_neg = scalar.cmpf olt, %sc_y, %sc_zero : f32\n      %sc_lin = scf.select %sc_neg, %sc_nmag, %sc_mag : f32\n"
              f"      %sc_v = scf.select %sc_far, %sc_lin, %sc_v0 : f32\n"
              f"      %in_vocab = index.cmp ult, %column, %vocab : index\n      %value = scf.select %in_vocab, %sc_v, %x : f32\n")
    if not _SC and CFG.get("logit_divisor"):   # granite: the exported row is the divided logits the sampler's candidates see
        sc = (f"      %ld_k = scalar.constant {1.0 / float(CFG['logit_divisor'])!r} : f32\n      %ld_v = scalar.mulf %x, %ld_k : f32\n"
              f"      %in_vocab = index.cmp ult, %column, %vocab : index\n      %value = scf.select %in_vocab, %ld_v, %x : f32\n")
    value = "%value" if sc else "%x"
    return f"""
kernel.def export("g_logits_export") @g_logits_export(%spans: index) {{
  %c1 = index.constant 1 : index
  %chunks = index.constant {CHUNKS} : index
  %c128 = index.constant 128 : index
  kernel.launch.config workgroups(%spans, %chunks, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%spans_arg: index, %slots: index, %metadata: buffer, %logits: buffer, %outputs: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %chunk_id = kernel.workgroup.id<y> : index
  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {CHUNKS - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 127)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c128 = index.constant 128 : index
  %vocab = index.constant {V} : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %flag = scalar.constant {LOGITS_FLAG} : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %live_span = index.cmp ult, %span, %count : index
  scf.if %live_span {{
    %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
    %flags = view.load %packets[%span, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    %top_k = view.load %packets[%span, 7] : view<[%spans]x9xi32> -> i32
    %wanted_bits = scalar.andi %top_k, %flag : i32
    %wanted = scalar.cmpi ne, %wanted_bits, %c0_i32 : i32
    %wanted_row = scalar.andi %selected, %wanted : i1
    %has_slot = index.cmp ult, %span, %slots : index
    %export = scalar.andi %wanted_row, %has_slot : i1
    scf.if %export {{
      %base = index.mul %chunk, %c128 : index
      %column = index.add %base, %lane : index
      %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CHUNKS * 128}xf32>
      %x = view.load %logit_view[%span, %column] : view<[%spans]x{CHUNKS * 128}xf32> -> f32
{sc}      %region = index.constant {LOGITS_OFFSET} : offset
      %out_view = buffer.view %outputs[%region] : buffer -> view<[%spans]x{CHUNKS * 128}xf32>
      view.store {value}, %out_view[%span, %column] : f32, view<[%spans]x{CHUNKS * 128}xf32>
    }}
  }}
  kernel.return
}}
"""


def head_mv(TG, fmt, iq=False, suffix="", piece=None):
    """head_mv_whole(); piece=LC: the variant over one piece of the head (HEAD_PIECES: a separately prepared tensor of LC x 128 rows,
    the last piece fewer): name + _pc<LC>, LC chunk workgroups, a trailing launch operand %chunk0 (the piece's first 128-row chunk).
    Rows address the piece's own buffer (row - 128 x chunk0); partials, logits and token ids keep the whole head's indexing, so one
    g_head_select reads every piece's chunks. Each row's arithmetic is the whole-head kernel's (bit-identical results)."""
    text = head_mv_whole(TG, fmt, iq, suffix)
    if not piece:
        return text
    name = "g_head_mv" + (f"_t{TG}" if TG > 1 else "") + ("_q8" if iq else "") + suffix
    LC = piece
    reps = [(f'export("{name}") @{name}(', f'export("{name}_pc{LC}") @{name}_pc{LC}('),
            (f"  %chunks = index.constant {CHUNKS} : index\n", f"  %chunks = index.constant {LC} : index\n"),
            ("%partials: buffer, %logits: buffer) {", "%partials: buffer, %logits: buffer, %chunk0_arg: index) {"),
            (f"  %chunk_id = kernel.workgroup.id<y> : index\n  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {CHUNKS - 1})] : index\n",
             f"  %lchunk_id = kernel.workgroup.id<y> : index\n  %lchunk = index.assume %lchunk_id [range(%lchunk_id, 0, {LC - 1})] : index\n"
             f"  %chunk0 = index.assume %chunk0_arg [range(%chunk0_arg, 0, {CHUNKS - 1})] : index\n  %chunk_sum = index.add %lchunk, %chunk0 : index\n"
             f"  %chunk = index.assume %chunk_sum [range(%chunk_sum, 0, {CHUNKS - 1})] : index\n"),
            ("  %first_row = index.mul %chunk, %rows : index", "  %first_row = index.mul %chunk, %rows : index\n  %row0 = index.mul %chunk0, %rows : index"),
            ("    %ro = index.scale %row_c, %row_bytes : index, offset -> offset", "    %row_loc = index.sub %row_c, %row0 : index\n    %ro = index.scale %row_loc, %row_bytes : index, offset -> offset")]
    for a, b in reps:
        assert text.count(a) == 1, f"head_mv piece: {a!r} x {text.count(a)}"
        text = text.replace(a, b)
    return text


def head_pieces(text, root, key, prefix, sizes, rows):
    """In every command program, `%v = command.parameter ROOT, "KEY" : view<S>` (a head) becomes one parameter per piece (keys
    prefix0, prefix1, ..., `sizes` rows each, S scaled by rows) and every head launch reading %v one launch of its _pc<LC> variant per
    piece, with the piece's first chunk as the trailing operand. Returns (text, {(kernel, LC)}) for the variants to emit."""
    import re as _re
    used = set()
    pat = _re.compile(r'^([ \t]*)(%\w+) = command\.parameter ' + _re.escape(root) + r', "' + _re.escape(key) + r'" : view<(\d+)xi8>\n', _re.M)
    lpat = _re.compile(r'^([ \t]*)kernel\.launch @(g_head_mv\w*)\[([^\]]*)\]\(([^)]*)\) : \[index\]\(([^)]*)\)$', _re.M)
    c0 = [sum(sizes[:k]) // 128 for k in range(len(sizes))]
    parts = text.split("\ncommand.def")
    hits = 0
    for b, blk in enumerate(parts[1:], 1):
        m0 = pat.search(blk)
        if not m0:
            continue
        hits += 1
        ind, var, size = m0.group(1), m0.group(2), int(m0.group(3))
        assert size % rows == 0
        rb = size // rows
        lines = "".join(f'{ind}{var}_p{k} = command.parameter {root}, "{prefix}{k}" : view<{n * rb}xi8>\n{ind}{var}_c{k} = index.constant {c0[k]} : index\n'
                        for k, n in enumerate(sizes))
        blk = blk[:m0.start()] + lines + blk[m0.end():]

        def sub(m):
            args = [a.strip() for a in m.group(4).split(",")]
            if var not in args:
                return m.group(0)
            tys = [t.strip() for t in m.group(5).split(",")]
            i = args.index(var)
            assert tys[i] == f"view<{size}xi8>", (tys[i], size)
            out = []
            for k, n in enumerate(sizes):
                lc = (n + 127) // 128
                used.add((m.group(2), lc))
                a2 = args[:i] + [f"{var}_p{k}"] + args[i + 1:] + [f"{var}_c{k}"]
                t2 = tys[:i] + [f"view<{n * rb}xi8>"] + tys[i + 1:] + ["index"]
                out.append(f"{m.group(1)}kernel.launch @{m.group(2)}_pc{lc}[{m.group(3)}]({', '.join(a2)}) : [index]({', '.join(t2)})")
            return "\n".join(out)
        blk = lpat.sub(sub, blk)
        assert not _re.search(_re.escape(var) + r'(?!\w)', blk.split("\n}\n", 1)[0]), f"head_pieces: {var} has a use that is not a head launch"
        parts[b] = blk
    assert hits, f"head_pieces: no parameter {key!r} on {root}"
    return "\ncommand.def".join(parts), used


PHEAD_MAIN = {}      # proposal-head piece entries prepared by the main weight policy (draft.propose.head_pieces)
HEAD_PIECES = []     # (root, key, piece key prefix, rows per piece, format, kernel suffix, head rows): heads read as several prepared tensors


def head_mv_whole(TG, fmt, iq=False, suffix=""):
    """Output head argmax: workgroup = 128 vocabulary rows x TG spans,
    one lane per 32-value group of the 6656-wide row with each span's
    activations in registers; weights stream once per group of TG spans.
    suffix names a variant over another format (the Q4_0 proposal head, PROPOSE_HEAD)."""
    R = 128
    groups = HG
    lanes = (groups + 31) // 32 * 32
    waves = lanes // 32
    rb = row_bytes(fmt, H)
    name = "g_head_mv" + (f"_t{TG}" if TG > 1 else "") + ("_q8" if iq else "") + suffix
    NW = head_wave_rows(TG, fmt, iq, waves)
    if NW > 1:   # decode.head.wave_rows: NW one-wave row streams per workgroup (head_wave_body); the per-lane prologue is the same
        lanes, waves = 32 * NW, NW
    gl = "%lane" if NW > 1 else "%workitem"
    L = [f"""
kernel.def export("{name}") @{name}(%spans: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  %chunks = index.constant {CHUNKS} : index
  %tg = index.constant {TG} : index
  %tg_less = index.constant {TG - 1} : index
  %padded = index.add %spans, %tg_less : index
  %span_groups = index.div %padded, %tg : index
  kernel.launch.config workgroups(%span_groups, %chunks, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%spans_arg: index, %tokens_arg: index, %metadata: buffer, %h: buffer, %w: buffer, %partials: buffer, %logits: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %chunk_id = kernel.workgroup.id<y> : index
  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {CHUNKS - 1})] : index
  %sgroup = kernel.workgroup.id<x> : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {lanes - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {waves - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %tgc = index.constant {TG} : index
  %cW = index.constant {waves} : index
  %rows = index.constant {R} : index
  %groups = index.constant {groups} : index
  %vocab = index.constant {V} : index
  %row_bytes = index.constant {rb} : offset
  %block_bytes = index.constant {FMT[fmt]} : offset
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %false = scalar.constant false : i1
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
""" + (f"""
  %x_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{groups}x32xf32>""" if not iq else f"""
  %xq_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{groups}x8xi32>
  %xm_k = index.constant {H} : offset
  %xm_off = index.scale %tokens, %xm_k : index, offset -> offset
  %xm_view = buffer.view %h[%xm_off] : buffer -> view<[%tokens]x{groups}x2xf32>
  %zero_i = scalar.constant 0 : i32
  %zero8i = vector.splati 0 : vector<8xi32>
  %zero32i8 = vector.splati 0 : vector<32xi8>
  %zero1i = vector.splati 0 : vector<1xi32>""") + f"""
  %span0 = index.mul %sgroup, %tgc : index
  %ok = index.cmp ult, {gl}, %groups : index
  %g_last = index.constant {groups - 1} : index
  %g_c = index.min {gl}, %g_last : index
  %g = index.assume %g_c [range(%g_c, 0, {groups - 1})] : index
  %cgpb = index.constant {SB[fmt] // 32} : index
  %blk = index.div %g, %cgpb : index
  %within = index.rem %g, %cgpb : index
  %ba = index.scale %blk, %block_bytes : index, offset -> offset
  %first_row = index.mul %chunk, %rows : index"""]
    # BFLY_PERM for the 16-span int8 head: slot j holds span j ^ %bt_idx (its token and liveness looked up per lane,
    # once per workgroup), so the butterfly needs no selects (see bfly_slot); the tree is unchanged. Muse-Glimmer
    # 202048 x 6656 Q6_K, 12 and 16 spans: 9.0 -> 8.5 ms; 8 spans flat. HEAD_BFLY_PERM=0 turns it off.
    HP = iq and BFLY_PERM and TG >= 16 and os.environ.get("HEAD_BFLY_PERM", "1") == "1"
    if HP:
        L.append(bfly_setup(TG))

    def head_perm_span(j):
        return "\n" + bfly_slot(j, TG, "%span0", f"spanp{j}", True) + f"""
  %in_sp{j} = index.cmp ult, %spanp{j}, %spans : index
  %in_cp{j} = index.cmp ult, %spanp{j}, %count : index
  %inp{j} = scalar.andi %in_sp{j}, %in_cp{j} : i1
  %livep{j}, %tokenp{j} = scf.if %inp{j} -> (i1, index) {{
    %sp = index.assume %spanp{j} [lt(%spanp{j}, %spans)] : index
    %flags = view.load %packets[%sp, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    %length32 = view.load %packets[%sp, 0] : view<[%spans]x9xi32> -> i32
    %input32 = view.load %packets[%sp, 4] : view<[%spans]x9xi32> -> i32
    %last32 = scalar.addi %input32, %length32 : i32
    %tok32 = scalar.subi %last32, %c1_i32 : i32
    %tok_low = scalar.maxsi %tok32, %c0_i32 : i32
    %tok_bound = scalar.assume %tok_low [range(%tok_low, 0, 8191)] : i32
    %tok_value = index.cast %tok_bound : i32 to index
    %one_l = index.constant 1 : index
    %tokens_last = index.sub %tokens, %one_l : index
    %tok_safe = index.min %tok_value, %tokens_last : index
    scf.yield %selected, %tok_safe : i1, index
  }} else {{
    scf.yield %false, %c0 : i1, index
  }}
  %usep{j} = scalar.andi %livep{j}, %ok : i1"""
    for j in range(TG):
        L.append(f"""  %sj{j} = index.constant {j} : index
  %span{j}_raw = index.add %span0, %sj{j} : index
  %in_s{j} = index.cmp ult, %span{j}_raw, %spans : index
  %in_c{j} = index.cmp ult, %span{j}_raw, %count : index
  %in{j} = scalar.andi %in_s{j}, %in_c{j} : i1
  %live{j}, %token{j} = scf.if %in{j} -> (i1, index) {{
    %sp = index.assume %span{j}_raw [lt(%span{j}_raw, %spans)] : index
    %flags = view.load %packets[%sp, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    %length32 = view.load %packets[%sp, 0] : view<[%spans]x9xi32> -> i32
    %input32 = view.load %packets[%sp, 4] : view<[%spans]x9xi32> -> i32
    %last32 = scalar.addi %input32, %length32 : i32
    %tok32 = scalar.subi %last32, %c1_i32 : i32
    %tok_low = scalar.maxsi %tok32, %c0_i32 : i32
    %tok_bound = scalar.assume %tok_low [range(%tok_low, 0, 8191)] : i32
    %tok_value = index.cast %tok_bound : i32 to index
    %one_l = index.constant 1 : index
    %tokens_last = index.sub %tokens, %one_l : index
    %tok_safe = index.min %tok_value, %tokens_last : index
    scf.yield %selected, %tok_safe : i1, index
  }} else {{
    scf.yield %false, %c0 : i1, index
  }}
  %use{j} = scalar.andi %live{j}, %ok : i1""" + (head_perm_span(j) if HP else "") + (f"""
  %x{j} = scf.if %use{j} -> (vector<32xf32>) {{
    %tk = index.assume %token{j} [lt(%token{j}, %tokens)] : index
    %v = vector.load %x_view[%tk, %g, %c0] : view<[%tokens]x{groups}x32xf32> -> vector<32xf32>
    scf.yield %v : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}""" if not iq else "\n" + (iq_load(j, f"%usep{j}", f"%tokenp{j}", groups) if HP else iq_load(j, f"%use{j}", f"%token{j}", groups))))
    if iq:
        L.append(head_iq_body(TG, fmt, R, waves, rb, HP))
        return "\n".join(L)
    if NW > 1:
        L.append(head_wave_body(TG, fmt, R, NW))
        return "\n".join(L)
    L.append(f"""  %part_bytes = index.constant {waves * R * TG * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{waves}x{R}x{TG}xf32>
  %lane_first = index.cmp eq, %lane, %c0 : index
  scf.for %r = [%c0 to %rows step %c1] {{
    %row_value = index.add %first_row, %r : index
    %in_vocab = index.cmp ult, %row_value, %vocab : index
    %load = scalar.andi %in_vocab, %ok : i1
    %last_row = index.constant {V - 1} : index
    %row_c = index.min %row_value, %last_row : index
    %ro = index.scale %row_c, %row_bytes : index, offset -> offset
    %o = index.add %ro, %ba : offset
    %rb = index.assume %r [range(%r, 0, {R - 1})] : index""" + ("\n" + iq_decode(fmt, 0, "w", "%load", "%o", "%within") if iq else f"""
    %wv = scf.if %load -> (vector<32xf32>) {{
      %v = func.call @g_{fmt}_values(%w, %o, %within) : (buffer, offset, index) -> (vector<32xf32>)
      scf.yield %v : vector<32xf32>
    }} else {{
      scf.yield %zero32 : vector<32xf32>
    }}"""))
    for j in range(TG):
        L.append(f"""    %pa{j} = vector.dotf<reassoc|contract> %wv, %x{j}, %zero_f : vector<32xf32>, vector<32xf32>, f32""" + f"""
    %ps{j} = kernel.subgroup.reduce<addf> %pa{j} : f32
    scf.if %lane_first {{
      view.store %ps{j}, %pv[%wave, %rb, {j}] : f32, view<{waves}x{R}x{TG}xf32>
    }}""")
    L.append("  }")
    L.append("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    L.append(f"  %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CHUNKS}x2xi32>")
    L.append(f"  %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CHUNKS * 128}xf32>")
    for j in range(TG):
        L.append(f"""  %writer{j} = index.cmp eq, %workitem, %sj{j} : index
  %store{j} = scalar.andi %writer{j}, %live{j} : i1
  scf.if %store{j} {{
    %neg_inf = scalar.constant -3.0e38 : f32
    %best, %best_id = scf.for %r = [%c0 to %rows step %c1](%bv = %neg_inf : f32, %bi = %c0_i32 : i32) -> (f32, i32) {{
      %rb = index.assume %r [range(%r, 0, {R - 1})] : index
      %total = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
        %bw = index.assume %ww [range(%ww, 0, {waves - 1})] : index
        %p = view.load %pv[%bw, %rb, {j}] : view<{waves}x{R}x{TG}xf32> -> f32
        %nx = scalar.addf %acc, %p : f32
        scf.yield %nx : f32
      }}
      %row_value = index.add %first_row, %r : index
      %in_vocab = index.cmp ult, %row_value, %vocab : index
      %ls = index.assume %span{j}_raw [lt(%span{j}_raw, %spans)] : index
      %lrow = index.assume %row_value [range(%row_value, 0, {CHUNKS * 128 - 1})] : index
      %stored = scf.select %in_vocab, %total, %neg_inf : f32
      view.store %stored, %logit_view[%ls, %lrow] : f32, view<[%spans]x{CHUNKS * 128}xf32>
      %greater = scalar.cmpf ogt, %total, %bv : f32
      %better = scalar.andi %greater, %in_vocab : i1
      %row32 = index.cast %row_value : index to i32
      %v = scf.select %better, %total, %bv : f32
      %i = scf.select %better, %row32, %bi : i32
      scf.yield %v, %i : f32, i32
    }}
    %ss = index.assume %span{j}_raw [lt(%span{j}_raw, %spans)] : index
    %bits_value = scalar.bitcast %best : f32 to i32
    view.store %bits_value, %partial_view[%ss, %chunk, %c0] : i32, view<[%spans]x{CHUNKS}x2xi32>
    view.store %best_id, %partial_view[%ss, %chunk, %c1] : i32, view<[%spans]x{CHUNKS}x2xi32>
  }}""")
    L.append("  kernel.return\n}\n")
    return "\n".join(L)



def head_wave_rows(TG, fmt, iq, waves):
    """decode.head.wave_rows (HEAD_WAVE_ROWS, default 0 = off): for a one-wave head row (hidden <= 1024) with f32 activations, a workgroup
    of NW waves covers the 128-row chunk, wave w the rows w, w + NW, ... (head_wave_body) instead of one wave looping over all 128 rows:
    the waves of a workgroup stream neighbouring rows and each keeps HEAD_WAVE_U row loads in flight."""
    nw = int(os.environ.get("HEAD_WAVE_ROWS", "0") or 0)
    return nw if nw > 1 and waves == 1 and not iq and 128 % nw == 0 else 1


def head_wave_body(TG, fmt, R, NW):
    """Row loop and argmax of the head with NW waves per 128-row chunk (head_wave_rows). Each row is computed exactly as the
    one-wave kernel computes it (the lane dot, the subgroup sum, + 0 for the one-wave fold); a wave walks its rows ascending with a
    strict max, and the waves' (max, row) pairs merge by value, ties to the lower row: the same argmax and logits as the one-wave
    kernel."""
    RPW = R // NW
    U = max(1, min(int(os.environ.get("HEAD_WAVE_U", "4")), RPW))
    while RPW % U:
        U -= 1
    NB = RPW // U
    t = [f"""  %nwc = index.constant {NW} : index
  %ub = index.constant {U} : index
  %nb = index.constant {NB} : index
  %neg_inf = scalar.constant -3.0e38 : f32
  %last_row = index.constant {V - 1} : index
  %lane_first = index.cmp eq, %lane, %c0 : index
  %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CHUNKS}x2xi32>
  %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CHUNKS * 128}xf32>
  %pw_bytes = index.constant {NW * TG * 8} : offset
  %pwb = buffer.alloca<workgroup> align(16) %pw_bytes : buffer
  %pwv = buffer.view %pwb[%zero] : buffer -> view<{NW}x{TG}xf32>
  %pw_ioff = index.constant {NW * TG * 4} : offset
  %pwi = buffer.view %pwb[%pw_ioff] : buffer -> view<{NW}x{TG}xi32>"""]
    carried = ", ".join(f"%bv{j} = %neg_inf : f32, %bi{j} = %c0_i32 : i32" for j in range(TG))
    ctypes = ", ".join("f32, i32" for _ in range(TG))
    outs = ", ".join(f"%wb{j}, %wi{j}" for j in range(TG))
    t.append(f"""  {outs} = scf.for %b = [%c0 to %nb step %c1]({carried}) -> ({ctypes}) {{
    %bu = index.mul %b, %ub : index""")
    for u in range(U):
        t.append(f"""    %iu{u}_c = index.constant {u} : index
    %iu{u} = index.add %bu, %iu{u}_c : index
    %rw{u}_m = index.mul %iu{u}, %nwc : index
    %rw{u} = index.add %rw{u}_m, %wave : index
    %row{u} = index.add %first_row, %rw{u} : index
    %inv{u} = index.cmp ult, %row{u}, %vocab : index
    %ld{u} = scalar.andi %inv{u}, %ok : i1
    %rc{u} = index.min %row{u}, %last_row : index
    %ro{u} = index.scale %rc{u}, %row_bytes : index, offset -> offset
    %o{u} = index.add %ro{u}, %ba : offset
    %wv{u} = scf.if %ld{u} -> (vector<32xf32>) {{
      %v = func.call @g_{fmt}_values(%w, %o{u}, %within) : (buffer, offset, index) -> (vector<32xf32>)
      scf.yield %v : vector<32xf32>
    }} else {{
      scf.yield %zero32 : vector<32xf32>
    }}""")
    cur = {j: (f"%bv{j}", f"%bi{j}") for j in range(TG)}
    for u in range(U):
        t.append(f"""    %r32_{u} = index.cast %row{u} : index to i32
    %lr{u} = index.assume %row{u} [range(%row{u}, 0, {CHUNKS * 128 - 1})] : index""")
        for j in range(TG):
            bv, bi = cur[j]
            t.append(f"""    %pa{u}_{j} = vector.dotf<reassoc|contract> %wv{u}, %x{j}, %zero_f : vector<32xf32>, vector<32xf32>, f32
    %ps{u}_{j} = kernel.subgroup.reduce<addf> %pa{u}_{j} : f32
    %tt{u}_{j} = scalar.addf %zero_f, %ps{u}_{j} : f32
    %lst{u}_{j} = scalar.andi %lane_first, %live{j} : i1
    scf.if %lst{u}_{j} {{
      %ls = index.assume %span{j}_raw [lt(%span{j}_raw, %spans)] : index
      %stored = scf.select %inv{u}, %tt{u}_{j}, %neg_inf : f32
      view.store %stored, %logit_view[%ls, %lr{u}] : f32, view<[%spans]x{CHUNKS * 128}xf32>
    }}
    %gt{u}_{j} = scalar.cmpf ogt, %tt{u}_{j}, {bv} : f32
    %bt{u}_{j} = scalar.andi %gt{u}_{j}, %inv{u} : i1
    %nv{u}_{j} = scf.select %bt{u}_{j}, %tt{u}_{j}, {bv} : f32
    %ni{u}_{j} = scf.select %bt{u}_{j}, %r32_{u}, {bi} : i32""")
            cur[j] = (f"%nv{u}_{j}", f"%ni{u}_{j}")
    t.append("    scf.yield " + ", ".join(f"{cur[j][0]}, {cur[j][1]}" for j in range(TG)) + " : " + ctypes + "\n  }")
    for j in range(TG):
        t.append(f"""  scf.if %lane_first {{
    view.store %wb{j}, %pwv[%wave, {j}] : f32, view<{NW}x{TG}xf32>
    view.store %wi{j}, %pwi[%wave, {j}] : i32, view<{NW}x{TG}xi32>
  }}""")
    t.append("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    for j in range(TG):
        t.append(f"""  %writer{j} = index.cmp eq, %workitem, %sj{j} : index
  %store{j} = scalar.andi %writer{j}, %live{j} : i1
  scf.if %store{j} {{
    %best, %best_id = scf.for %ww = [%c0 to %nwc step %c1](%cv = %neg_inf : f32, %ci = %c0_i32 : i32) -> (f32, i32) {{
      %bw = index.assume %ww [range(%ww, 0, {NW - 1})] : index
      %v = view.load %pwv[%bw, {j}] : view<{NW}x{TG}xf32> -> f32
      %i = view.load %pwi[%bw, {j}] : view<{NW}x{TG}xi32> -> i32
      %gt = scalar.cmpf ogt, %v, %cv : f32
      %eq = scalar.cmpf oeq, %v, %cv : f32
      %lo = scalar.cmpi slt, %i, %ci : i32
      %tie = scalar.andi %eq, %lo : i1
      %take = scalar.ori %gt, %tie : i1
      %nv = scf.select %take, %v, %cv : f32
      %ni = scf.select %take, %i, %ci : i32
      scf.yield %nv, %ni : f32, i32
    }}
    %ss = index.assume %span{j}_raw [lt(%span{j}_raw, %spans)] : index
    %bits_value = scalar.bitcast %best : f32 to i32
    view.store %bits_value, %partial_view[%ss, %chunk, %c0] : i32, view<[%spans]x{CHUNKS}x2xi32>
    view.store %best_id, %partial_view[%ss, %chunk, %c1] : i32, view<[%spans]x{CHUNKS}x2xi32>
  }}""")
    t.append("  kernel.return\n}\n")
    return "\n".join(t)


def head_iq_body(TG, fmt, R, waves, rb, perm=False):
    """Row loop and argmax of the int8 head (ACT_Q8): the 128-row chunk runs in sub-blocks of RB rows so the
    workgroup's partials (waves x RB x TG F32) stay ~14 KB at any TG (a 128 x 8-span buffer, 28 KB, held one or two
    workgroups per CU: Muse-Glimmer 202048 x 6656 Q6_K, 8 spans 10.9 ms vs 5.1 for 1 span). Lane j < TG carries span
    j's running (max, argmax) across sub-blocks. Per-span lane partials sum with the int8 matvecs' shared-tree butterfly
    (the same xor-16/8/4/2/1 tree for every TG), then over waves in order, rows ascending: every variant rounds and
    breaks ties exactly as the 1-span kernel does, so verification matches decode."""
    RB = min(R, max(16, 512 // TG))
    NSB = R // RB
    assert NSB * RB == R
    sel_live, sel_span = "%false", "%c0"
    t = ["" if perm else bfly_setup(TG), f"""  %part_bytes = index.constant {waves * RB * TG * 4} : offset
  %parts = buffer.alloca<workgroup> align(16) %part_bytes : buffer
  %pv = buffer.view %parts[%zero] : buffer -> view<{waves}x{RB}x{TG}xf32>
  %rbk = index.constant {RB} : index
  %nsb = index.constant {NSB} : index
  %neg_inf = scalar.constant -3.0e38 : f32"""]
    for j in range(TG):
        t.append(f"""  %wsel{j} = index.cmp eq, %workitem, %sj{j} : index
  %wl{j} = scf.select %wsel{j}, %live{j}, {sel_live} : i1
  %ws{j} = scf.select %wsel{j}, %span{j}_raw, {sel_span} : index""")
        sel_live, sel_span = f"%wl{j}", f"%ws{j}"
    t.append(f"""  %my_live = scalar.andi {sel_live}, %bt_true : i1
  %my_span = index.add {sel_span}, %c0 : index
  %tg_last = index.constant {TG - 1} : index
  %my_tok_c = index.min %workitem, %tg_last : index
  %my_tok = index.assume %my_tok_c [range(%my_tok_c, 0, {TG - 1})] : index
  %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CHUNKS}x2xi32>
  %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CHUNKS * 128}xf32>
  %best, %best_id = scf.for %sb = [%c0 to %nsb step %c1](%cbv = %neg_inf : f32, %cbi = %c0_i32 : i32) -> (f32, i32) {{
  %sb_row = index.mul %sb, %rbk : index
  %blk_row = index.add %first_row, %sb_row : index
  scf.for %r = [%c0 to %rbk step %c1] {{
    %row_value = index.add %blk_row, %r : index
    %in_vocab = index.cmp ult, %row_value, %vocab : index
    %load = scalar.andi %in_vocab, %ok : i1
    %last_row = index.constant {V - 1} : index
    %row_c = index.min %row_value, %last_row : index
    %ro = index.scale %row_c, %row_bytes : index, offset -> offset
    %o = index.add %ro, %ba : offset
    %rb = index.assume %r [range(%r, 0, {RB - 1})] : index
""" + iq_decode(fmt, 0, "w", "%load", "%o", "%within"))
    t.append("\n".join(iq_dot(fmt, 0, j, f"%pa{j}") for j in range(TG)))
    t.append(bfly_store([f"%pa{j}" for j in range(TG)], "hb",
                        lambda v: f"view.store {v}, %pv[%wave, %rb, %bt_idx] : f32, view<{waves}x{RB}x{TG}xf32>", presorted=perm))
    t.append(f"""  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %nbv, %nbi = scf.if %my_live -> (f32, i32) {{
    %ls = index.assume %my_span [lt(%my_span, %spans)] : index
    %bv2, %bi2 = scf.for %r = [%c0 to %rbk step %c1](%bv = %cbv : f32, %bi = %cbi : i32) -> (f32, i32) {{
      %rb = index.assume %r [range(%r, 0, {RB - 1})] : index
      %total = scf.for %ww = [%c0 to %cW step %c1](%acc = %zero_f : f32) -> (f32) {{
        %bw = index.assume %ww [range(%ww, 0, {waves - 1})] : index
        %p = view.load %pv[%bw, %rb, %my_tok] : view<{waves}x{RB}x{TG}xf32> -> f32
        %nx = scalar.addf %acc, %p : f32
        scf.yield %nx : f32
      }}
      %row_value = index.add %blk_row, %r : index
      %in_vocab = index.cmp ult, %row_value, %vocab : index
      %lrow = index.assume %row_value [range(%row_value, 0, {CHUNKS * 128 - 1})] : index
      %stored = scf.select %in_vocab, %total, %neg_inf : f32
      view.store %stored, %logit_view[%ls, %lrow] : f32, view<[%spans]x{CHUNKS * 128}xf32>
      %greater = scalar.cmpf ogt, %total, %bv : f32
      %better = scalar.andi %greater, %in_vocab : i1
      %row32 = index.cast %row_value : index to i32
      %v = scf.select %better, %total, %bv : f32
      %i = scf.select %better, %row32, %bi : i32
      scf.yield %v, %i : f32, i32
    }}
    scf.yield %bv2, %bi2 : f32, i32
  }} else {{
    scf.yield %cbv, %cbi : f32, i32
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.yield %nbv, %nbi : f32, i32
  }}
  scf.if %my_live {{
    %ss = index.assume %my_span [lt(%my_span, %spans)] : index
    %bits_value = scalar.bitcast %best : f32 to i32
    view.store %bits_value, %partial_view[%ss, %chunk, %c0] : i32, view<[%spans]x{CHUNKS}x2xi32>
    view.store %best_id, %partial_view[%ss, %chunk, %c1] : i32, view<[%spans]x{CHUNKS}x2xi32>
  }}
  kernel.return
}}
""")
    return "\n".join(t)


USED_MV = set()      # (fmt, K, swiglu, TG) default-row (R=16) decode matrix-vector kernels the model launches
USED_MV_R = set()    # (fmt, K, swiglu, R, TG) adaptive-row variants
NVAL = {"%nQH": QH, "%nQKV": (QH + 2 * KVH) * D, "%nH": H, "%nFF": FF, **({} if FF_UNIFORM else {f"%nFF{w}": w for w in set(FFL)}), "%nKV": KVH * D, "%nQ": QH * D, "%nQ2": 2 * QH * D, "%nFS": FS}
NVAL.update({f"%nQ{h}": h * D for h in NARROW} | {f"%nQH{h}": h for h in NARROW})   # narrower layer_heads layers
if GDN:
    NVAL.update({"%nC": GDN["C"], "%nVD": GDN["VD"], "%nHV": GDN["HV"]})
    if CFG["gdn"].get("qkv_gate"):
        NVAL["%nCZ"] = GDN["C"] + GDN["VD"]
if HCW:
    NVAL.update({"%nW": HCW.W, "%nRP": HCW.R, "%nRD": HCW.R})
from mv_rows import pick_r, iq_r  # noqa: E402  (shared with make_kernel_tests.py)


def mv_name(fmt, kval, sw, n, TG, iq=False):
    nv = NVAL.get(n, None) if isinstance(n, str) else n
    R = pick_r(nv, kval, TG)
    base = f"g_mv_{fmt}_k{kval}" + {1: "_swiglu", 2: "_pair"}.get(int(sw), "") + (f"_t{TG}" if TG > 1 else "")
    if iq:
        # int8 variants: a row's arithmetic does not depend on R (explicit ops, explicit butterfly), so the 8/16-token
        # kernels take more rows per workgroup (fewer activation reloads; mv_rows.iq_r)
        R = iq_r(nv, kval, TG, sw)
        USED_MVQ.add((fmt, kval, sw, R, TG))
        return base + "_q8" + (f"_r{R}" if R != 16 else "")
    if R == 16:
        USED_MV.add((fmt, kval, sw, TG))
        return base
    USED_MV_R.add((fmt, kval, sw, R, TG))
    return base + f"_r{R}"
USED_GEMM = {}       # fmt -> set of GEMM modes
# choice prefill.gemm.m256_mixed: a layer whose ffn_gate and ffn_up differ in format (Q4_K_M: q4_k gate, q6_k up) takes,
# on whole 256-row epochs, one f16-output swiglu m256 kernel over both weights (gen_gemm.gemm_big256 fmt2 + f16out_m256)
# instead of two f32 GEMMs + g_silu_mul + the row scale of f
M256_MIXED = os.environ.get("GEMM_M256_MIXED_F16O", "0").lower() not in ("", "0", "false", "no", "off")
# the formats the mixed kernel stages (256-value blocks with an inline dequant): the K-quants, and IQ4_XS under prefill.gemm.iq4_native
M256_MIXED_FMTS = {"q4_k", "q5_k", "q6_k"} | ({"iq4_xs"} if __import__("gen_gemm").IQ4_NATIVE else set()) \
    | ({"iq4_nl"} if __import__("gen_gemm").IQ4_NATIVE and os.environ.get("GEMM_M256_MIXED_NL", "0").strip().lower() not in ("", "0", "false", "no", "off") else set()) \
    | ({"q3_k"} if __import__("gen_gemm").Q3_K_NATIVE else set())
MIXED_PAIRS = set()  # (gate fmt, up fmt) the mixed kernels are generated for
USED_MVQ = set()     # (fmt, K, swiglu, R, TG) of the int8-activation matvecs (ACT_Q8); swiglu 2 = pair (PAIR_PROJ)


def head_wiring(program):
    """ACT_Q8 with an integer-format head: every `%c = cmp eq spans, 1; scf.if %c { g_head_mv } else { g_head_mv_t4 }`
    dispatch quantizes its hidden rows once (g_quant_q8) and launches the int8 head for 1, 2-4, 5-8 or 9+ spans (one
    head pass per 16 spans: 4 drafting streams verify 16 rows and propose 12 at depth 3; every variant rounds each span
    as the 1-span kernel does, so verify matches decode)."""
    import re as _re
    pat = _re.compile(r"(?P<i>[ ]*)(?P<c>%\w+) = index\.cmp eq, (?P<sp>%\w+), %c1 : index\n"
                      r"\s*scf\.if (?P=c) \{\n\s*kernel\.launch @g_head_mv\[(?P=sp)\]\((?P=sp), (?P<t>%\w+), (?P<m>%\w+), (?P<h>%\w+), (?P<r>[^)]*)\) : (?P<ty>[^\n]*)\n"
                      r"\s*\} else \{\n\s*kernel\.launch @g_head_mv_t4\[(?P=sp)\][^\n]*\n\s*\}")
    n = [0]
    def sub(m):
        n[0] += 1; k = n[0]; i = m.group("i"); sp, t, h = m.group("sp"), m.group("t"), m.group("h")
        def launch(name, ind):
            return f"{ind}kernel.launch @{name}[{sp}]({sp}, {t}, {m.group('m')}, %hq{k}, {m.group('r')}) : {m.group('ty')}"
        return (f"{i}%hq{k}_b = index.constant {2 * H} : offset\n{i}%hq{k}_s = index.scale {t}, %hq{k}_b : index, offset -> offset\n"
                f"{i}%hq{k} = buffer.alloca<global> align(256) %hq{k}_s : buffer\n{i}%hq{k}_w = index.constant {H} : index\n"
                f"{i}kernel.launch @g_quant_q8[{t}, %hq{k}_w]({t}, %hq{k}_w, {h}, %hq{k}) : [index, index](index, index, buffer, buffer)\n"
                f"{i}{m.group('c')} = index.cmp eq, {sp}, %c1 : index\n{i}%hq{k}_c4 = index.constant 4 : index\n"
                f"{i}%hq{k}_le4 = index.cmp ule, {sp}, %hq{k}_c4 : index\n"
                f"{i}scf.if {m.group('c')} {{\n{launch('g_head_mv_q8', i + '  ')}\n{i}}} else {{\n"
                f"{i}  scf.if %hq{k}_le4 {{\n{launch('g_head_mv_t4_q8', i + '    ')}\n{i}  }} else {{\n"
                f"{i}    %hq{k}_c8 = index.constant 8 : index\n{i}    %hq{k}_le8 = index.cmp ule, {sp}, %hq{k}_c8 : index\n"
                f"{i}    scf.if %hq{k}_le8 {{\n{launch('g_head_mv_t8_q8', i + '      ')}\n{i}    }} else {{\n"
                f"{launch('g_head_mv_t16_q8', i + '      ')}\n{i}    }}\n{i}  }}\n{i}}}")
    out = pat.sub(sub, program)
    assert "@g_head_mv[" not in out and "@g_head_mv_t4[" not in out, "ACT_Q8: a head dispatch was not rewritten (set ACT_Q8=0)"
    return out


def quant_wiring(program):
    """ACT_Q8: beside every `scf.if %gemm|%mm { g_row_scale_f16(rows, width, X, S, X16) }` launch g_quant_q8(X -> X16q)
    in the else branch (the decode path), and allocate each X16q next to X16 (same size: 2 bytes per value >= the
    1.25 an int8 copy needs). The _q8 matvecs read X16q exactly where the GEMM reads X16, so the GEMM's own
    freshness invariant covers them."""
    import re as _re
    pat = _re.compile(r"(scf\.if (%\w+) \{\s*kernel\.launch @g_row_scale_f16\[[^\]]*\]\((%\w+), (%\w+), (%\w+), (%\w+), (%\w+)\) : \[index\]\(index, index, buffer, buffer, buffer\)\s*\})(?!\s*else\b)")
    read = set(_re.findall(r"kernel\.launch @(?:g_mv_\w*_q8\w*|g_moe_gu_\w*_q8_k\w*)\[[^\]]*\]\([^,]+, [^,]+, [^,]+, (%\w+),", program))
    def sub(m):
        rows, width, x, x16 = m.group(3), m.group(4), m.group(5), m.group(7)
        if x16 + "q" not in read:   # only f32 consumers (e.g. a DFlash feature projection wider than 32768)
            return m.group(1)
        return (m.group(1) + f" else {{\n    kernel.launch @g_quant_q8[{rows}, {width}]({rows}, {width}, {x}, {x16}q) : [index, index](index, index, buffer, buffer)\n  }}")
    program = pat.sub(sub, program)
    program = _re.sub(r"(?m)^(\s*)(%\w+16) = buffer\.alloca<global> align\(256\) (%\w+) : buffer$",
                      lambda m: f"{m.group(0)}\n{m.group(1)}{m.group(2)}q = buffer.alloca<global> align(256) {m.group(3)} : buffer"
                      if m.group(2) + "q" in read else m.group(0), program)
    read = set(_re.findall(r"kernel\.launch @(?:g_mv_\w*_q8\w*|g_moe_gu_\w*_q8_k\w*)\[[^\]]*\]\([^,]+, [^,]+, [^,]+, (%\w+),", program))
    made = set(_re.findall(r"kernel\.launch @g_quant_q8\[[^\]]*\]\([^,]+, [^,]+, [^,]+, (%\w+)\)", program))
    made |= set(_re.findall(r"kernel\.launch @g_hc_\w*q8\w*\[[^\]]*\]\([^)]*?(%\w+16q)\b", program))   # hc_llm: pre / act / mix kernels
    assert read <= made, f"ACT_Q8: int8 activations read but never quantized: {sorted(read - made)} (set ACT_Q8=0)"
    return program



def quant_wiring_per_program(program):
    """ACT_Q8_PER_PROGRAM (choice decode.act_q8.per_program): quant_wiring() over each command program on its own text. On the
    whole file the read set is shared, so an F16/BF16 trunk drafted by a Q8_0-prepared drafter quantized every decode
    activation of @llm_advance / @llm_verify for the drafter's sake (the names %h16q, %o16q, %f16q are read by the
    proposals, not by the trunk's f32 matvecs): ~96 dead launches per token on a 24-layer 1B model."""
    import re as _re
    out, last = [], 0
    for m in _re.finditer(r"(?ms)^command\.def public [^\n]*\n.*?^\}\n", program):
        out += [program[last:m.start()], quant_wiring(m.group(0))]
        last = m.end()
    return "".join(out) + program[last:]


def quant_wiring_mtp_only(program):
    """quant_wiring() over the MTP warm and propose programs alone (each one on its own text: the read / made sets are per program)."""
    import re as _re
    for name in ("llm_mtp_warm", "llm_mtp_propose"):
        m = _re.search(r"command\.def public @" + name + r"\(\).*?\n\}\n", program, _re.S)
        if m:
            program = program[:m.start()] + quant_wiring(m.group(0)) + program[m.end():]
    return program


def lin(fmt, x, s, w, wsize, y, k, n, kval, mode="store", width=None):
    if mode == "swiglu" and fmt in SPLIT:   # no fused kernel for split planes: gate into y, up into %fu (MIXED_FFN allocates it), then silu(gate) * up
        wa, wb = w
        return (lin(fmt, x, s, wa, wsize, y, k, n, kval, width=width) + "\n  " + lin(fmt, x, s, wb, wsize, "%fu", k, n, kval, width=width)
                + f"\n  kernel.launch @g_silu_mul[%t](%t, {n}, {y}, %fu) : [index](index, index, buffer, buffer)")
    USED_GEMM.setdefault(fmt, set()).add(mode)
    return linear(fmt, x, s, w, wsize, y, k, n, kval, mode, width=width)


# PAIR_PROJ: two projections of the same input with the same format and shape (attention q + gate, k + v) take one
# dual-weight int8 launch at 8 and 16 tokens (verify steps of 2-4 drafting streams), as gate/up already do: one
# activation load and butterfly setup for both weights, and the select-free butterfly (BFLY_PERM). Each weight's rows
# round exactly as in the single-weight kernel (kernel tests mvpair_*). Prefill (GEMM), 1-token decode and the 4-token
# variant keep separate launches. Muse-Glimmer 4 streams (c4ep, same server): q + gate -1 to -2 ms per 153 ms epoch.
# k + v (6656 x 256) measured -16 us per layer in isolation but no faster end to end (+1.5 ms per epoch with both pairs;
# the small separate k and v launches presumably overlap neighbouring launches), so it is opt-in (PAIR_PROJ=1 or kv,
# which also pairs the DFlash drafter's k + v).
PAIR_PROJ = os.environ.get("PAIR_PROJ", "qg")   # qg (default): q + gate only; kv: k + v only; 1: both; 0: off


def lin2(fmt, x, s, wa, wb, wsize, ya, yb, k, n, kval, width=None):
    """Projections ya = x Wa^T and yb = x Wb^T (same format and size): two lin() calls, except that with PAIR_PROJ the
    int8 8/16-token matvecs take one dual-weight (pair) launch."""
    iq = ACT_Q8 and fmt in IQ_FMTS and kval // 32 <= 1024
    if not (PAIR_PROJ != "0" and iq):
        return lin(fmt, x, s, wa, wsize, ya, k, n, kval, width=width) + "\n  " + lin(fmt, x, s, wb, wsize, yb, k, n, kval, width=width)
    x16 = {"%h": "%h16", "%o": "%o16", "%f": "%f16"}.get(x, x + "16")
    a1 = lambda w, y: f"({n}, %t, %zero_i32, {x16}q, {w}, {y}) : [index, index](index, index, i32, buffer, view<{wsize}xi8>, buffer)"
    a2 = f"({n}, %t, %zero_i32, {x16}q, {wa}, {wb}, {ya}, {yb}) : [index, index](index, index, i32, buffer, view<{wsize}xi8>, view<{wsize}xi8>, buffer, buffer)"
    gemm = lambda w, y: linear(fmt, x, s, w, wsize, y, k, n, kval, gemm_only=True, width=width)
    USED_GEMM.setdefault(fmt, set()).add("store")
    _LIN[0] += 1
    c = _LIN[0]
    return f"""scf.if %gemm {{
      {gemm(wa, ya)}
      {gemm(wb, yb)}
    }} else {{
      %c4_p{c} = index.constant 4 : index
      %le4_p{c} = index.cmp ule, %t, %c4_p{c} : index
      scf.if %le4_p{c} {{
        scf.if %single {{
          kernel.launch @{mv_name(fmt, kval, False, n, 1, True)}[{n}, %t]{a1(wa, ya)}
          kernel.launch @{mv_name(fmt, kval, False, n, 1, True)}[{n}, %t]{a1(wb, yb)}
        }} else {{
          kernel.launch @{mv_name(fmt, kval, False, n, 4, True)}[{n}, %t]{a1(wa, ya)}
          kernel.launch @{mv_name(fmt, kval, False, n, 4, True)}[{n}, %t]{a1(wb, yb)}
        }}
      }} else {{
        %c8_p{c} = index.constant 8 : index
        %le8_p{c} = index.cmp ule, %t, %c8_p{c} : index
        scf.if %le8_p{c} {{
          kernel.launch @{mv_name(fmt, kval, 2, n, 8, True)}[{n}, %t]{a2}
        }} else {{
          kernel.launch @{mv_name(fmt, kval, 2, n, 16, True)}[{n}, %t]{a2}
        }}
      }}
    }}"""


def lin_mv(fmt, x, w, wsize, y, n, kval):
    """Always the matrix-vector kernels (any token count): for tiny projections (n = 16)."""
    if fmt in SPLIT:
        a = (f"({n}, %t, %zero_i32, {x}, {w}, {w}_sc, {y}) : [index, index](index, index, i32, buffer, view<{wsize}xi8>, "
             f"view<{wsize // SCALE_DIV[fmt]}xi8>, buffer)")
    else:
        a = f"({n}, %t, %zero_i32, {x}, {w}, {y}) : [index, index](index, index, i32, buffer, view<{wsize}xi8>, buffer)"
    few = f"kernel.launch @{mv_name(fmt, kval, False, n, 4)}[{n}, %t]{a}"
    nv = NVAL.get(n, None) if isinstance(n, str) else n
    if nv and nv % 16 == 0 and mv_name(fmt, kval, False, n, 4).endswith(("_r1", "_r2", "_r4", "_r8")):
        # Prefill: 16 rows per workgroup. The decode-tuned R (as few as 1 row) re-reads each 4-token activation
        # block once per row: Qwen3.8-27B's 48-row ssm_alpha/beta were ~5 % of 2k prefill at R=1.
        USED_MV.add((fmt, kval, False, 4))
        few = f"""scf.if %gemm {{
      kernel.launch @g_mv_{fmt}_k{kval}_t4[{n}, %t]{a}
    }} else {{
      {few}
    }}"""
    return f"""scf.if %single {{
    kernel.launch @{mv_name(fmt, kval, False, n, 1)}[{n}, %t]{a}
  }} else {{
    {few}
  }}"""


USED_MOE = set()     # (fmt, K, N, mode) expert matvec / grouped GEMM kernels
def _moe_rows_per_workgroup():
    """Rows of one expert matvec per workgroup (MOE_R overrides). A decode token runs KU experts, so a gate/up launch has
    KU * FFN / R workgroups: Qwen3-30B-A3B (8 x 768) decodes 10 % faster at R=2 (3072 workgroups) than at R=8 (768; R=4 +6 %,
    R=1 slower), the same count of tiny workgroups the GPU needs to hide each lane's serial row loop. Aim for ~3000
    workgroups, in powers of two within 2..8."""
    if os.environ.get("MOE_R"):
        return int(os.environ["MOE_R"])
    if not MOE:
        return 8
    r = 8
    while r > 2 and MOE["used"] * MOE["ffn"] // r < 3000 and MOE["ffn"] % (r // 2) == 0 and H % (r // 2) == 0:
        r //= 2
    return r


MOE_R = _moe_rows_per_workgroup()
# MOE_Q8=1 (default, with ACT_Q8): the decode expert matvecs read int8 activations (the router's input h16q, made beside
# g_row_scale_f16, and the gate/up output quantized by a g_quant_q8 launch) and contract with integer dot4 products,
# like the dense decode matvecs and llama.cpp's mul_mat_vec_q for experts. MOE_Q8=0: f32 activations.
MOE_Q8 = os.environ.get("MOE_Q8", "1") == "1"
USED_MOEQ = set()   # (fmt, K, N, mode) of the int8 expert matvecs; USED_MOEF: the f32 ones (USED_MOE: the grouped GEMMs)
USED_MOEF = set()


def moe_iq(gu, fd, x):
    """Whether this layer's decode expert matvecs take int8 activations (needs the router input as %h: its h16q)."""
    return (ACT_Q8 and MOE_Q8 and x == "%h" and "+" not in gu and gu in IQ_FMTS and fd in IQ_FMTS
            and not {gu, fd} & {"iq4_xs", "iq4_nl"}   # decode.iq4.act_q8 covers dense matvecs and the head only (gen_moe has no IQ4 codes path)
            and H // 32 <= 1024 and MOE["ffn"] // 32 <= 1024 and not MOE.get("expert_bias"))



def moe_layer(i, b, nm, sz, par):
    """Shared experts (dense swiglu FFN of width FS, stored into y; with SHGATE scaled per token by
    sigmoid(h . ffn_gate_inp_shexp) inside the combine), then the routed experts (moe_routed) added into y."""
    T = []
    if FS:
        T += [par("w_gsh", "ffn_gate_shexp"), par("w_ush", "ffn_up_shexp"), par("w_dsh", "ffn_down_shexp")]
        fsg = fmt_of(nm("ffn_gate_shexp"))
        T.append("  " + lin(fsg, "%h", "%s_h", (f"%w_gsh_{i}", f"%w_ush_{i}"), sz("ffn_gate_shexp"), "%f", "%nH", "%nFS", H, mode="swiglu") + "\n")
        T.append(f"  scf.if %gemm {{\n    kernel.launch @g_row_scale_f16[%t](%t, %nFS, %f, %s_f, %f16) : [index](index, index, buffer, buffer, buffer)\n  }}\n")
        T.append("  " + lin(fmt_of(nm("ffn_down_shexp")), "%f", "%s_f", f"%w_dsh_{i}", sz("ffn_down_shexp"), "%y", "%nFS", "%nH", FS) + "\n")
    if SHGATE:
        sty = TENS[b + "ffn_gate_inp_shexp.weight"]["type"]
        T.append(f"""  %wsg_{i} = command.parameter %weights, "{b}ffn_gate_inp_shexp.weight" : view<{H}x{sty}>
  kernel.launch @g_moe_shared_gate_{sty}[%t](%t, %h, %wsg_{i}, %sg) : [index](index, buffer, view<{H}x{sty}>, buffer)
""")
    return "".join(T) + moe_routed(i, b)


def moe_route_gemm():
    """choice moe.route.prefill_gemm (MOE_ROUTE_GEMM, opt-in): in GEMM epochs the router runs as a WMMA GEMM over the f16 row-scaled
    hidden rows (gen_moe.route_gemm_live, the fork's qwen4exp routing path) into f32 logits, then g_moe_topk_live picks and normalizes
    the top-k per token, instead of g_moe_route_tr_live's f32 dot products. Numerics: the router operands are rounded to f16.
    Softmax gating with normalized weights and no router / probability bias only."""
    on = os.environ.get("MOE_ROUTE_GEMM", "0").lower() not in ("", "0", "false", "no", "off")
    return on and bool(MOE) and MOE["gating"] == 1 and MOE["norm_weights"] and not MOE["probs_bias"] and not MOE.get("router_bias") \
        and not MOE.get("down_scale") and MOE.get("scale", 1.0) == 1.0 and MOE["experts"] % 64 == 0 and H % 64 == 0


def moe_routed(i, b, x="%h", rx="%h", out="%y"):
    """Layer i's routed experts on input buffer X (prefill: its f16 copy %h16/%s_h, made here when X is not %h), the
    router reading RX: router -> per-assignment gate/up (swiglu) and down -> weighted combine into OUT (added to it
    when the layer has shared experts, scaled by the shared gate with SHGATE). cfg.moe gate_up_fused: one
    ffn_gate_up_exps tensor (each expert's gate rows, then its up rows); down_scale: ffn_down_exps.scale, a
    per-expert output scale folded into the combine weights (g_moe_wscale)."""
    E, KU, FE = MOE["experts"], MOE["used"], MOE["ffn"]
    fused = MOE.get("gate_up_fused")
    gn, un = (b + "ffn_gate_up_exps.weight",) * 2 if fused else (b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight")
    fg, fu, fd = fmt_of(gn), fmt_of(un), fmt_of(b + "ffn_down_exps.weight")
    sg, su, sd = tensor_bytes(gn), tensor_bytes(un), tensor_bytes(b + "ffn_down_exps.weight")
    # Gate and up in different formats (MiniCPM-V-4.7's Q4_K_M: Q4_K gate, Q6_K up): kernels "GATE+UP" (gen_moe.py)
    gu = fg if fg == fu else f"{fg}+{fu}"
    gun = gu.replace("+", "_") + ("_fused" if fused else "")
    USED_MOE.add((gu, H, FE, "gu")); USED_MOE.add((fd, FE, H, "dn"))
    R = MOE_R
    iq = moe_iq(gu, fd, x)
    for key, ok in (((gu, H, FE, "gu"), iq), ((fd, FE, H, "dn"), iq)):
        (USED_MOEQ if ok else USED_MOEF).add(key)
    q8 = "_q8" if iq else ""
    xa = f"{x}16q" if iq else x
    quant_act = (f"    kernel.launch @g_quant_q8[%ta, %nFE](%ta, %nFE, %act, %actq) : [index, index](index, index, buffer, buffer)\n" if iq else "")
    hq = "    // moe-hq: %h16q beside the gemm-gap (see gen_draft.small_gemm)\n" if iq else ""
    actd = "%actq" if iq else "%act"
    rty = TENS[b + "ffn_gate_inp.weight"]["type"]
    sgarg, sgty = ("%sg, ", "buffer, ") if SHGATE else ("", "")
    bias = f"%ebias_{i}" if MOE["probs_bias"] else "%wts"
    bias_ty = f"view<{E}xf32>" if MOE["probs_bias"] else "buffer"
    rbias = ""
    if MOE.get("router_bias"):   # gating 3: the router's own bias, added to the logits (gen_moe.route's bias)
        assert MOE["gating"] == 3 and not MOE["probs_bias"], "a router bias is wired for gating 3 (softmax of the picked) only"
        bias, bias_ty = f"%rbias_{i}", f"view<{E}xf32>"
        rbias = f'  %rbias_{i} = command.parameter %weights, "{b}ffn_gate_inp.bias" : view<{E}xf32>\n'
    # per-expert output biases (gpt-oss): after the gate/up and down weights of each expert kernel
    eb = {p: f'  %{p}be_{i} = command.parameter %weights, "{b}ffn_{n}_exps.bias" : view<{E * (FE if p != "d" else H)}xf32>\n'
          for p, n in (("g", "gate"), ("u", "up"), ("d", "down"))} if MOE.get("expert_bias") else {}
    gu_b, gu_bt = (f", %gbe_{i}, %ube_{i}", f", view<{E * FE}xf32>, view<{E * FE}xf32>") if eb else ("", "")
    dn_b, dn_bt = (f", %dbe_{i}", f", view<{E * H}xf32>") if eb else ("", "")
    wu = f"%wge_{i}" if fused else f"%wue_{i}"
    wsc = (f"    kernel.launch @g_moe_wscale[%t](%t, %ids, %wts, %dsc_{i}) : [index](index, buffer, buffer, view<{E}xf32>)\n"
           if MOE.get("down_scale") else "")
    x16 = "" if x == "%h" else f"    kernel.launch @g_row_scale_f16[%t](%t, %nH, {x}, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)\n"
    import gen_moe as _GMc
    chain = _GMc.f16_chain() and not eb and not MOE.get("act")   # choice moe.prefill.f16_chain (gen_moe.f16_chain)
    f16o, c16 = ("_f16o", "16") if chain else ("", "")
    gu_out = "%act16" if chain else "%act_sorted"
    rs_tiles = "" if chain else "    kernel.launch @g_row_scale_f16_tiles[%max_rows](%max_rows, %nFE, %act_sorted, %s_rows, %act16, %tile_info) : [index](index, index, buffer, buffer, buffer, buffer)\n"
    route_pf = f"    kernel.launch @g_moe_route_tr_live[%t](%t, {rx}, %router_{i}, {bias}, %ids, %wts, %info) : [index](index, buffer, view<{E * H}x{rty}>, {bias_ty}, buffer, buffer, buffer)\n"
    ws = moe_ws128() and chain and not fused and not wsc and _GMc.TILE == 64 and __import__("gen_moe_ws128").supports(gu, [fd], H, FE, E)
    if ws:   # choice moe.prefill.ws128: 128-route records, weight-stationary gate/up + down (gen_moe_ws128), pos[a] = a for the combine
        USED_MOEWS.add((gu, fd))
    if moe_route_gemm() and rx == "%h" and x == "%h":   # choice moe.route.prefill_gemm: router GEMM on the f16 rows + per-token top-k
        import gen_moe as _GM
        import gen_gemm_rdna4 as _r4
        grp = _GM.route_gemm_group(f"%router_{i}", f"view<{E * H}x{rty}>")
        if not _r4.enabled():   # no gfx12 twin in this program set: the gfx11 launch alone
            grp = "".join(ln + "\n" for ln in grp.splitlines() if "dual-group" not in ln)
        route_pf = (grp
                    + "    kernel.launch @g_moe_topk_live[%t](%t, %rt_lg, %s_h, %ids, %wts, %info) : [index](index, buffer, buffer, buffer, buffer, buffer)\n")
        if moe_route_a32():
            route_pf = route_pf.replace("kernel.launch @g_moe_route_gemm_live[", "kernel.launch @g_moe_route_gemm_a32[")
        if moe_route_fused():
            route_pf = (f"    kernel.launch @g_moe_route_topk_live[%t](%t, %h16, %router_{i}, %s_h, %ids, %wts, %info) : "
                        f"[index](index, buffer, view<{E * H}x{rty}>, buffer, buffer, buffer, buffer)\n")
    if ws:
        experts_pf = f"""    kernel.launch @g_moe_ws_records[%t](%t, %ws_rcap, %info, %ids, %ws_recs, %pos) : [index](index, index, buffer, buffer, buffer, buffer)
{x16}    kernel.launch @g_moe_wsgu_{gun}_k{H}[%ws_rcap](%t, %ws_rcap, %h16, %s_h, %ws_recs, %wge_{i}, {wu}, %act16) : [index](index, index, buffer, buffer, buffer, view<{sg}xi8>, view<{su}xi8>, buffer)
    kernel.launch @g_moe_wsdn_{fd}_k{FE}[%ws_rcap](%t, %ws_rcap, %act16, %ws_recs, %wde_{i}, %ys_sorted) : [index](index, index, buffer, buffer, view<{sd}xi8>, buffer)
"""
    else:
        experts_pf = f"""    kernel.launch @g_moe_bucket[%t](%t, %max_tiles, %info, %ids, %tile_info, %rowmap, %pos) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
{x16}    kernel.launch @g_moe_ggu_{gun}_k{H}{f16o}[%max_rows, %nFE](%max_rows, %nH, %nFE, %t, %tile_info, %rowmap, %h16, %s_h, %wge_{i}, {wu}{gu_b}, {gu_out}) : [index, index](index, index, index, index, buffer, buffer, buffer, buffer, view<{sg}xi8>, view<{su}xi8>{gu_bt}, buffer)
{rs_tiles}    kernel.launch @g_moe_gdn_{fd}_k{FE}{f16o}[%max_rows, %nH](%max_rows, %nFE, %nH, %max_rows, %tile_info, %rowmap, %act16, %s_rows, %wde_{i}{dn_b}, %ys_sorted) : [index, index](index, index, index, index, buffer, buffer, buffer, buffer, view<{sd}xi8>{dn_bt}, buffer)
"""
    return f"""  %router_{i} = command.parameter %weights, "{b}ffn_gate_inp.weight" : view<{E * H}x{rty}>
""" + (f"""  %ebias_{i} = command.parameter %weights, "{b}exp_probs_b.bias" : view<{E}xf32>
""" if MOE["probs_bias"] else "") + rbias + "".join(eb.values()) + (f"""  %dsc_{i} = command.parameter %weights, "{b}ffn_down_exps.scale" : view<{E}xf32>
""" if MOE.get("down_scale") else "") + f"""  %wge_{i} = command.parameter %weights, "{gn}" : view<{sg}xi8>
""" + ("" if fused else f"""  %wue_{i} = command.parameter %weights, "{un}" : view<{su}xi8>
""") + f"""  %wde_{i} = command.parameter %weights, "{b}ffn_down_exps.weight" : view<{sd}xi8>
  scf.if %gemm {{
{route_pf}{wsc}{experts_pf}    kernel.launch @g_moe_combine_sorted{c16}[%t](%t, %max_rows, %ys_sorted, %pos, %wts, {sgarg}{out}) : [index](index, index, buffer, buffer, buffer, {sgty}buffer)
  }} else {{
    kernel.launch @g_moe_route[%t](%t, {rx}, %router_{i}, {bias}, %ids, %wts) : [index](index, buffer, view<{E * H}x{rty}>, {bias_ty}, buffer, buffer)
{wsc}{hq}    kernel.launch @g_moe_gu_{gun}{q8}_k{H}_r{R}[%nFE, %ta](%nFE, %ta, %ids, {xa}, %wge_{i}, {wu}{gu_b}, %act) : [index, index](index, index, buffer, buffer, view<{sg}xi8>, view<{su}xi8>{gu_bt}, buffer)
{quant_act}    kernel.launch @g_moe_dn_{fd}{q8}_k{FE}_r{R}[%nH, %ta](%nH, %ta, %ids, {actd}, %wde_{i}{dn_b}, %ys) : [index, index](index, index, buffer, buffer, view<{sd}xi8>{dn_bt}, buffer)
    kernel.launch @g_moe_combine[%t](%t, %ys, %wts, {sgarg}{out}) : [index](index, buffer, buffer, {sgty}buffer)
  }}
"""


def moe_ws128():
    """choice moe.prefill.ws128 (MOE_WS128, opt-in): gen_moe_ws128's weight-stationary expert prefill (with moe.prefill.f16_chain)."""
    import gen_moe_ws128
    return gen_moe_ws128.enabled()


USED_MOEWS = set()   # (gate/up fmt, down fmt) of the gen_moe_ws128 expert prefill kernels


def moe_alloc():
    """Scratch buffers of the MoE layers (decode: per assignment; prefill: bucketed 64-row tiles, worst case)."""
    KU, FE = MOE["used"], MOE["ffn"]
    import gen_moe_ws128
    return f"""  %nFS = index.constant {max(FS, 32)} : index
  %cKU = index.constant {KU} : index
  %ta = index.mul %t, %cKU : index
  %nFE = index.constant {FE} : index
  %ids_bytes = index.constant {KU * 4} : offset
  %ids_size = index.scale %t, %ids_bytes : index, offset -> offset
  %ids = buffer.alloca<global> align(256) %ids_size : buffer
""" + (f"""  %rt_c127 = index.constant 127 : index
  %rt_c128 = index.constant 128 : index
  %rt_t127 = index.add %t, %rt_c127 : index
  %rt_tiles = index.div %rt_t127, %rt_c128 : index
  %rt_rows = index.mul %rt_tiles, %rt_c128 : index
  %rt_row_bytes = index.constant {MOE["experts"] * 4} : offset
  %rt_size = index.scale %rt_rows, %rt_row_bytes : index, offset -> offset
  %rt_lg = buffer.alloca<global> align(256) %rt_size : buffer
""" if moe_route_gemm() else "") + f"""  %wts = buffer.alloca<global> align(256) %ids_size : buffer
  %act_bytes = index.constant {KU * FE * 4} : offset
  %act_size = index.scale %t, %act_bytes : index, offset -> offset
  %act = buffer.alloca<global> align(256) %act_size : buffer
  %actq = buffer.alloca<global> align(256) %act_size : buffer
  %ys_bytes = index.constant {KU * H * 4} : offset
  %ys_size = index.scale %t, %ys_bytes : index, offset -> offset
  %ys = buffer.alloca<global> align(256) %ys_size : buffer
  %c64m = index.constant 64 : index
  %cEm = index.constant {MOE["experts"]} : index
  %ta_tiles = index.div %ta, %c64m : index
  %max_tiles = index.add %ta_tiles, %cEm : index
  %max_rows = index.mul %max_tiles, %c64m : index
  %b8 = index.constant 8 : offset
  %b4 = index.constant 4 : offset
  %ti_size = index.scale %max_tiles, %b8 : index, offset -> offset
  %tile_info = buffer.alloca<global> align(256) %ti_size : buffer
  %rm_size = index.scale %max_rows, %b4 : index, offset -> offset
  %rowmap = buffer.alloca<global> align(256) %rm_size : buffer
  %pos_size = index.scale %ta, %b4 : index, offset -> offset
  %pos = buffer.alloca<global> align(256) %pos_size : buffer
  %fe4 = index.constant {FE * 4} : offset
  %fe2 = index.constant {FE * 2} : offset
  %h4 = index.constant {H * 4} : offset
  %as_size = index.scale %max_rows, %fe4 : index, offset -> offset
  %act_sorted = buffer.alloca<global> align(256) %as_size : buffer
  %a16_size = index.scale %max_rows, %fe2 : index, offset -> offset
  %act16 = buffer.alloca<global> align(256) %a16_size : buffer
  %sr_size = index.scale %max_rows, %b8 : index, offset -> offset
  %s_rows = buffer.alloca<global> align(256) %sr_size : buffer
  %yss_size = index.scale %max_rows, %h4 : index, offset -> offset
  %ys_sorted = buffer.alloca<global> align(256) %yss_size : buffer
""" + ("""  %sg_size = index.scale %t, %b4 : index, offset -> offset
  %sg = buffer.alloca<global> align(256) %sg_size : buffer
""" if SHGATE else "") + (gen_moe_ws128.rcap_expr(MOE["experts"]) if moe_ws128() else "")


def moe_kernels(row_scale, gemm_fn):
    """The MoE layers' kernels (gen_moe.py) for the formats and shapes model() used (USED_MOE)."""
    import gen_moe as GM
    rty = TENS[f"blk.{MOE['leading_dense']}.ffn_gate_inp.weight"]["type"]
    a = (H, MOE["experts"], MOE["used"], MOE["gating"], MOE["norm_weights"], MOE["probs_bias"] or MOE.get("router_bias", False), rty)
    parts = [GM.route(*a, scale=MOE.get("scale", 1.0)), GM.route_prefill_live(*a, scale=MOE.get("scale", 1.0)), GM.row_scale_tiles(row_scale)]
    if moe_route_gemm():
        import gen_gemm_rdna4 as _r4
        if _r4.enabled():
            parts.append(GM.moe_route_gemm_kernels(H, MOE["experts"], MOE["used"], rty, info_fix=True))
        elif moe_route_fused():   # gfx11-only program set, choice moe.route.prefill_fused: the one-launch router + top-k
            parts.append(GM.route_topk_live(H, MOE["experts"], MOE["used"], rty))
        elif moe_route_a32():   # gfx11-only program set, choice moe.route.prefill_a32: the 32 x 256 router GEMM + the same top-k
            parts.append(GM.route_gemm_a32(H, MOE["experts"]) + "\n" + GM.topk_live(MOE["experts"], MOE["used"], True))
        else:   # gfx11-only program set: the gfx11 router GEMM without its target attribute, no twin
            parts.append(GM.route_gemm_live(H, MOE["experts"], rty, "rdna3", True).replace(" target(@rdna3)", "", 1) + "\n"
                         + GM.topk_live(MOE["experts"], MOE["used"], True))
    # gate/up activation: silu (default) or gpt-oss's clamped swiglu (cfg moe.act, alpha and limit from llama.cpp)
    act = ("swiglu_oai", MOE.get("swiglu_alpha", 1.702), MOE.get("swiglu_limit", 7.0)) if MOE.get("act") == "swiglu_oai" else None
    xb = dict(bias=True, act=act) if MOE.get("expert_bias") else dict(act=act) if act else {}
    for fmt, K, N, mode in sorted(USED_MOE):
      key = (fmt, K, N, mode)
      for iqf in ([None] if key in USED_MOEF or key not in USED_MOEQ else []) + ([(iq_decode, iq_dot, iq_load)] if key in USED_MOEQ else []):
        mv = GM.expert_mv(fmt, K, N, MOE["experts"], MOE["used"], MOE_R, mode, fused=bool(MOE.get("gate_up_fused")) and mode == "gu", iq=iqf, **xb)
        # GEGLU experts: the expert matvec's scalar silu, the grouped GEMM's vector silu, as gelu-tanh
        parts.append(mv.replace("    %silu = scalar.siluf<afn> %t0 : f32\n", gelu_scalar("silu", "t0", "    ") + "\n") if GELU else mv)
    comb, comb_s = GM.combine(H, MOE["used"], acc=bool(FS)), GM.combine_sorted(H, MOE["used"], acc=bool(FS))
    if SHGATE:
        comb, comb_s = GM.shared_gated(comb), GM.shared_gated(comb_s)
        for sty in sorted({t["type"] for n, t in TENS.items() if n.endswith("ffn_gate_inp_shexp.weight")}):
            parts.append(GM.shared_gate(H, sty).replace("@g_moe_shared_gate(", f"@g_moe_shared_gate_{sty}(")
                         .replace('export("g_moe_shared_gate")', f'export("g_moe_shared_gate_{sty}")'))
    if GM.f16_chain() and not MOE.get("expert_bias") and not MOE.get("act"):
        parts.append(GM.combine_sorted16_chain(H, MOE["used"], acc=bool(FS), gated=SHGATE))
    parts += [comb, GM.bucket(MOE["experts"], MOE["used"]), comb_s] + ([GM.wscale(MOE["experts"], MOE["used"])] if MOE.get("down_scale") else [])
    if USED_MOEWS:
        import gen_moe_ws128 as WS
        parts.append(WS.kernels(sorted({g for g, _ in USED_MOEWS})[0], sorted({d for _, d in USED_MOEWS}), H, MOE["ffn"], MOE["experts"], MOE["used"]))
        assert len({g for g, _ in USED_MOEWS}) == 1, USED_MOEWS
    for fmt, K, N, mode in sorted(USED_MOE):
        gg = GM.grouped_gemm(fmt, "swiglu" if mode == "gu" else "store", N, K, MOE["experts"], MOE["used"], gemm_fn,
                             fused=bool(MOE.get("gate_up_fused")) and mode == "gu", **xb)
        parts.append(gelu_vectors(gg) if GELU else gg)
    return "".join(parts)


def gdn_layer(i, b, nm, sz, par):
    """Gated delta-net token mixer of layer i: h -> o (VD wide), then o16 for the output GEMM."""
    g = GDN
    C, VD, HV, HK, DV, K = g["C"], g["VD"], g["HV"], g["HK"], g["DV"], g["K"]
    QZ = bool(CFG["gdn"].get("qkv_gate"))   # qwen4exp: one attn_qkv_gate projection, split into %gq / %gz (g_split_qkv_gate)
    P = ([par("wqkvz", "attn_qkv_gate")] if QZ else [par("wqkv", "attn_qkv"), par("wz", "attn_gate")]) + [par("walpha", "ssm_alpha"), par("wbeta", "ssm_beta"), par("wout", "ssm_out"),
         f'    %conv_{i} = command.parameter %weights, "{b}ssm_conv1d.weight" : view<{C * K}xf32>\n',
         f'    %ssm_a_{i} = command.parameter %weights, "{b}ssm_a" : view<{HV}xf32>\n',
         f'    %dt_bias_{i} = command.parameter %weights, "{b}ssm_dt.bias" : view<{HV}xf32>\n',
         f'    %ssm_norm_{i} = command.parameter %weights, "{b}ssm_norm.weight" : view<{DV}xf32>\n']
    REC = f"""  kernel.launch @g_gdn_recurrence[%spans](%t, %spans, %layer_{i}, %metadata, %origins, %arena, %gs, %ginv, %galpha, %gbeta, %ssm_a_{i}, %dt_bias_{i}, %graw) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<{HV}xf32>, view<{HV}xf32>, buffer)"""
    if recurrence_pf(g) and chunk11_mode(g) != "group":   # spans of 64+ tokens keep the 8-lane split, shorter ones the faster one (gen_gdn)
        # every span runs in exactly one of the two kernels (by its own length), so the pf kernel is only needed when
        # the epoch can hold a long span
        REC = REC + "\n  scf.if %gemm {\n  " + REC.replace("@g_gdn_recurrence[", "@g_gdn_recurrence_pf[") + "\n  }"
    elif chunk11_mode(g) == "group":   # gfx11 chunked kernel g_gdn_chunk (and its gfx12 twin g_gdn_chunk_rdna4) takes the spans of 64+ tokens
        CH = REC.strip().replace("@g_gdn_recurrence[", "@g_gdn_chunk[")
        if chunk11_fuse(g):   # the fused chunk kernel convolves the raw qkv itself (+ the conv weights)
            CH = CH.replace(f"%arena, %gs, %ginv,", f"%arena, %gq, %ginv,", 1).replace(", %graw) : [index](", f", %graw, %conv_{i}) : [index](", 1)
            CH = CH[:-1] + f", view<{C * K}xf32>)"
            assert "%gq" in CH and f"%conv_{i})" in CH, CH
        if chunk11_gate(g):   # the gated norm of the chunk's rows in its epilogue
            CH = CH.replace(") : [index](", f", %ssm_norm_{i}, %gz, %o) : [index](", 1)[:-1] + f", view<{DV}xf32>, buffer, buffer)"
        REC = REC + "\n  scf.if %gemm {\n  " + CH + "\n  }"
    elif chunk_mode(g) == "group":   # gfx12: spans of 64+ tokens run the chunked kernel (a gfx11 build launches nothing here: its kernel takes every span)
        REC = REC + "\n  scf.if %gemm {\n  // dual-group: rdna4 " + REC.strip().replace("@g_gdn_recurrence[", "@g_gdn_chunk_rdna4[") + "\n  // dual-group: end\n  }"
    FRONT = f"""  kernel.launch @g_gdn_conv[%t](%t, %spans, %layer_{i}, %metadata, %info, %origins, %arena, %gq, %conv_{i}, %gs) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<{C * K}xf32>, buffer)
  kernel.launch @g_gdn_conv_commit[%spans](%t, %spans, %layer_{i}, %metadata, %origins, %arena, %gq) : [index](index, index, index, buffer, buffer, buffer, buffer)
  kernel.launch @g_gdn_qk_norm[%t](%t, %gs, %ginv) : [index](index, buffer, buffer)"""
    GATE = f"""  kernel.launch @g_gdn_norm_gate[%t](%t, %info, %graw, %ssm_norm_{i}, %gz, %o) : [index](index, buffer, buffer, view<{DV}xf32>, buffer, buffer)"""
    if chunk11_gate(g) or fused11_mode(g):   # g_gdn_chunk / g_gdn_fb wrote the gated rows of the 64+-token spans
        GATE = f"""  kernel.launch @g_gdn_norm_gate_s[%t](%t, %spans, %metadata, %info, %graw, %ssm_norm_{i}, %gz, %o) : [index](index, index, buffer, buffer, buffer, view<{DV}xf32>, buffer, buffer)"""
    if (chunk11_fuse(g) or fused11_mode(g)) and skip_long_whole(g):   # the fused long-span kernels normalize their own q / k
        FRONT = FRONT.replace("  kernel.launch @g_gdn_qk_norm[%t](%t, %gs, %ginv) : [index](index, buffer, buffer)",
                              "  kernel.launch @g_gdn_qk_norm_s[%t](%t, %spans, %metadata, %info, %gs, %ginv) : [index](index, index, buffer, buffer, buffer, buffer)")
        assert "@g_gdn_qk_norm_s[" in FRONT
    if fused11_mode(g):   # gfx11 fused pair on the 64+-token spans after the chain of the shorter ones, before the history commit
        F = FRONT.split("\n")
        FA = (f"kernel.launch @g_gdn_fa[%t, %spans](%t, %spans, %layer_{i}, %metadata, %origins, %arena, %gq, %conv_{i}, %galpha, %gbeta, %ssm_a_{i}, %dt_bias_{i}, %gs)"
              f" : [index, index](index, index, index, buffer, buffer, buffer, buffer, view<{C * K}xf32>, buffer, buffer, view<{HV}xf32>, view<{HV}xf32>, buffer)")
        FB = (f"kernel.launch @g_gdn_fb[%spans](%t, %spans, %layer_{i}, %metadata, %origins, %arena, %gq, %gs, %ssm_norm_{i}, %gz, %o)"
              f" : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<{DV}xf32>, buffer, buffer)")
        MIX = "\n".join([F[0], F[2], REC.split("\n")[0], f"  scf.if %gemm {{\n    {FA}\n    {FB}\n  }}", F[1], GATE])
    elif fused_mode(g):   # gfx12, GEMM-shape epochs: two launches (gen_gdn_fused.py) in place of conv .. norm_gate; gfx11 and short epochs keep the chain
        REC0 = REC.split("\n")[0]
        FA = (f"kernel.launch @g_gdn_fa_rdna4[%t, %spans](%t, %spans, %layer_{i}, %metadata, %origins, %arena, %gq, %conv_{i}, %galpha, %gbeta, %ssm_a_{i}, %dt_bias_{i}, %gs)"
              f" : [index, index](index, index, index, buffer, buffer, buffer, buffer, view<{C * K}xf32>, buffer, buffer, view<{HV}xf32>, view<{HV}xf32>, buffer)")
        FB = (f"kernel.launch @g_gdn_fb_rdna4[%spans](%t, %spans, %layer_{i}, %metadata, %origins, %arena, %gq, %gs, %ssm_norm_{i}, %gz, %o)"
              f" : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, view<{DV}xf32>, buffer, buffer)")
        # The GEMM branch is indented, so draft/gen_draft.py's verify capture (before each 2-space g_gdn_conv launch) lands in the else branch
        # only; the `// gdn-capture:` marker places the same capture at the head of the GEMM branch: a verify epoch can pack another
        # request's prompt with the speculative spans (t >= 64), and its replay restores these inputs.
        ind = lambda t: "\n".join("  " + l for l in t.split("\n"))
        # GDN_FUSED2_MIN (choice prefill.gdn.fused2_min): the fused pair runs in epochs of at least this many rows (64 = every GEMM epoch, 128 =
        # %big: a 64-row epoch, i.e. a prompt or tail under 64 tokens, keeps the chain, whose spans under 64 run the exact sequential kernel)
        fmin = int(os.environ.get("GDN_FUSED2_MIN", "64"))
        assert fmin in (64, 128), "GDN_FUSED2_MIN: 64 or 128"
        # decode.spec.gdn_fold: draft/gen_draft.verify_program drops the fused branch from @llm_verify (`// gdn-fused:` .. `// gdn-chain:` and
        # the closing brace before `// gdn-fused-end:`), so the chain must also cover the GEMM epochs' long spans there (the full REC).
        from gen_gdn import fold_enabled
        cond, rest = ("%gemm", f"{FRONT}\n{REC if fold_enabled(g) else REC0}\n{GATE}") if fmin == 64 else ("%big", f"{FRONT}\n{REC}\n{GATE}")
        MIX = (f"  // gdn-fused: %layer_{i}\n  scf.if {cond} {{\n    // gdn-capture: %layer_{i}\n    // dual-group: rdna4 {FA}\n{ind(FRONT)}\n    // dual-group: end\n    // dual-group: rdna4 {FB}\n{ind(REC0)}\n{ind(GATE)}\n    // dual-group: end\n"
               f"  }} else {{\n  // gdn-chain: %layer_{i}\n{rest}\n  }}\n  // gdn-fused-end: %layer_{i}")
    elif chunk11_fuse(g):   # the history commit after the chunk kernel read the old history
        F = FRONT.split("\n")
        from gen_gdn import dec_fuse   # decode.gdn.fuse: the recurrence computes the q / k norms; g_gdn_conv commits one-token spans
        df = dec_fuse(g)
        assert "@g_gdn_qk_norm_s[" in F[2] and "@g_gdn_conv_commit[" in F[1]
        commit = f"  scf.if %single {{\n  }} else {{\n  {F[1]}\n  }}" if "commit" in df else F[1]
        MIX = "\n".join([F[0]] + ([] if "qk" in df else [F[2]]) + [REC, commit, GATE])
    else:
        from gen_gdn import rec_qk   # decode.gdn.rec_qk: the short-span recurrences normalize q / k themselves; the chunked long spans need %ginv
        if rec_qk(g):
            qk = "  kernel.launch @g_gdn_qk_norm[%t](%t, %gs, %ginv) : [index](index, buffer, buffer)"
            assert FRONT.count(qk) == 1, "decode.gdn.rec_qk: the plain chain only"
            FRONT = FRONT.replace(qk, "  scf.if %gemm {\n  " + qk + "\n  }")
        MIX = f"{FRONT}\n{REC}\n{GATE}"
    QKV = ["  " + lin(fmt_of(nm("attn_qkv_gate")), "%h", "%s_h", f"%wqkvz_{i}", sz("attn_qkv_gate"), "%gqz", "%nH", "%nCZ", H) + "\n",
           "  kernel.launch @g_split_qkv_gate[%t](%t, %gqz, %gq, %gz) : [index](index, buffer, buffer, buffer)\n"] if QZ else [
        "  " + lin(fmt_of(nm("attn_qkv")), "%h", "%s_h", f"%wqkv_{i}", sz("attn_qkv"), "%gq", "%nH", "%nC", H) + "\n",
        "  " + lin(fmt_of(nm("attn_gate")), "%h", "%s_h", f"%wz_{i}", sz("attn_gate"), "%gz", "%nH", "%nVD", H) + "\n"]
    T = P + QKV + [
        ab_q8("  " + lin_mv(fmt_of(nm("ssm_alpha")), "%h", f"%walpha_{i}", sz("ssm_alpha"), "%galpha", "%nHV", H), True) + "\n",
        ab_q8("  " + lin_mv(fmt_of(nm("ssm_beta")), "%h", f"%wbeta_{i}", sz("ssm_beta"), "%gbeta", "%nHV", H), False) + "\n",
        f"""{MIX}
  scf.if %gemm {{
    kernel.launch @g_row_scale_f16[%t](%t, %nVD, %o, %s_o, %o16) : [index](index, index, buffer, buffer, buffer)
  }}
""",
        "  " + lin(fmt_of(nm("ssm_out")), "%o", "%s_o", f"%wout_{i}", sz("ssm_out"), "%y", "%nVD", "%nH", VD) + "\n"]
    return "".join(T)


def qkvz_split_on():
    """choice prefill.gdn.qkvz_split (QKVZ_SPLIT, opt-in; qwen4exp's one attn_qkv_gate projection): in m256 GEMM epochs the projection
    GEMM stores its first C columns into %gq and the rest into %gz itself (g_gemm_<fmt>_store_m256_qz), so g_split_qkv_gate (a copy of
    the whole [t, C + Z] f32 row) runs only in the other epochs. Same values."""
    return bool(GDN) and bool(CFG["gdn"].get("qkv_gate")) and os.environ.get("QKVZ_SPLIT", "0").lower() not in ("", "0", "false", "no", "off")


def _kernel_def(text, name):
    """The full kernel.def text of export `name` in `text` (up to the next top-level def), or None."""
    m = re.search(r'(?ms)^kernel\.def (?:target\(@\w+\) )?export\("%s"\) .*?(?=^(?:kernel\.def|func\.def|command\.def|template\.|global\.)|\Z)' % re.escape(name), text)
    return m.group(0) if m else None


def qz_kernel(k, name, new, C, Z):
    """g_gemm_<fmt>_store_m256 text `k` (kernel `name`) -> `new`: an extra output %y2; a 128-column tile at or beyond column C stores
    into %y2 [rows, Z] at column - C, the others into %y [rows, C] (row strides C and Z instead of n = C + Z)."""
    assert C % 128 == 0 and Z % 128 == 0, (C, Z)
    def rep(a, b):
        nonlocal k
        assert k.count(a) == 1, (name, a, k.count(a))
        k = k.replace(a, b)
    rep(f'export("{name}") @{name}(', f'export("{new}") @{new}(')
    rep("%w: buffer, %y: buffer) {", "%w: buffer, %y: buffer, %y2: buffer) {")
    lines = k.split("\n")
    a = next(i for i, ln in enumerate(lines) if ln.startswith("  %y_layout = encoding.layout.strided [%n, %c1]"))
    hdr = lines[a:a + 4]
    assert hdr[1].startswith("  %tile_first = index.madd %row_origin, %n, %out_origin") and hdr[2].startswith("  %tile_offset = ") \
        and hdr[3].startswith("  %y_view = buffer.view %y[%tile_offset]"), (name, hdr)
    b = max(i for i, ln in enumerate(lines) if "vector.fragment.store<result>" in ln and "%y_view[" in ln)
    body = lines[a + 4:b + 1]
    stores = [ln for ln in body if "vector.fragment.store<result>" in ln]
    rest = [ln for ln in body if "vector.fragment.store<result>" not in ln]
    assert len(stores) == 16 and not any("%y_view" in ln or "%y_layout" in ln for ln in rest), name
    def branch(buf, stride, col, pfx):
        h = [f"    %{pfx}_layout = encoding.layout.strided [{stride}, %c1] : encoding<layout>",
             f"    %{pfx}_first = index.madd %row_origin, {stride}, {col} : index",
             f"    %{pfx}_offset = index.scale %{pfx}_first, %four : index, offset -> offset",
             f"    %y_view = buffer.view {buf}[%{pfx}_offset] : buffer -> view<256x128xf32, %{pfx}_layout>"]
        return h + ["  " + ln.replace("%y_layout", f"%{pfx}_layout") for ln in stores]
    out = rest + [f"  %qz_c = index.constant {C} : index", f"  %qz_z = index.constant {Z} : index",
                  "  %qz_is_z = index.cmp uge, %out_origin, %qz_c : index", "  scf.if %qz_is_z {",
                  "    %qz_col_raw = index.sub %out_origin, %qz_c : index",
                  f"    %qz_col = index.assume %qz_col_raw [range(%qz_col_raw, 0, {Z - 128}), multiple_of(%qz_col_raw, 128)] : index"] \
        + branch("%y2", "%qz_z", "%qz_col", "qzz") + ["  } else {"] + branch("%y", "%qz_c", "%out_origin", "qzq") + ["  }"]
    return "\n".join(lines[:a] + out + lines[b + 1:])


def qkvz_split(text):
    """QKVZ_SPLIT (qkvz_split_on): the m256 launches of the attn_qkv_gate GEMM (output %gqz) become g_gemm_<fmt>_store_m256_qz into
    %gq / %gz, g_split_qkv_gate runs only when that launch did not, and the _qz kernels (and gfx12 twins) join the library."""
    G = GDN
    C, Z = G["C"], G["VD"]
    fmts = set()
    def launch(m):
        fmts.add(m.group("f"))
        return (f"{m.group('ind')}kernel.launch @g_gemm_{m.group('f')}_store_m256_qz[{m.group('g')}]({m.group('a')}, %gq, %gz) : "
                f"[{m.group('gt')}]({m.group('at')}, buffer)")
    text, n = re.subn(r"(?m)^(?P<ind>\s*)kernel\.launch @g_gemm_(?P<f>\w+?)_store_m256\[(?P<g>[^\]]*)\]\((?P<a>[^)]*), %gqz\) : \[(?P<gt>[^\]]*)\]\((?P<at>[^)]*)\)$", launch, text)
    blk = re.compile(r"(?m)^(?P<ind>\s*)scf\.if %gemm \{\n\s*kernel\.launch @g_split_qkv_gate_lv\[[^\n]*\n\s*\} else \{\n\s*kernel\.launch @g_split_qkv_gate\[[^\n]*\n\s*\}\n")
    def wrap(m):
        i = m.group("ind")
        b = "".join("  " + ln + "\n" for ln in m.group(0).rstrip("\n").split("\n"))
        bb = "".join("  " + ln + "\n" for ln in b.rstrip("\n").split("\n"))
        bbb = "".join("  " + ln + "\n" for ln in bb.rstrip("\n").split("\n"))
        return (f"{i}scf.if %mm {{\n{i}  scf.if %big {{\n{i}    scf.if %huge {{\n{i}    }} else {{\n{bbb}{i}    }}\n"
                f"{i}  }} else {{\n{bb}{i}  }}\n{i}}} else {{\n{b}{i}}}\n")
    text, nb = blk.subn(lambda m: wrap(m).replace("@g_split_qkv_gate", "@QZ_DONE_split"), text)
    plain = re.compile(r"(?m)^(?P<ind>\s*)kernel\.launch @g_split_qkv_gate\[[^\n]*\n")   # programs without the _lv form
    text, np_ = plain.subn(lambda m: wrap(m).replace("@g_split_qkv_gate", "@QZ_DONE_split"), text)
    text = text.replace("@QZ_DONE_split", "@g_split_qkv_gate")
    assert n == nb + np_, (n, nb, np_)
    first = text.index("command.def ")
    first = text.rfind("\n", 0, first) + 1
    defs = []
    for f in sorted(fmts):
        for sfx in ("", "_rdna4"):
            k = _kernel_def(text, f"g_gemm_{f}_store_m256{sfx}")
            if k is not None:
                defs.append(qz_kernel(k, f"g_gemm_{f}_store_m256{sfx}", f"g_gemm_{f}_store_m256_qz{sfx}", C, Z))
    text = text[:first] + "\n".join(defs) + "\n" + text[first:]
    return text, n


def ab_q8(text, first):
    """GDN_AB_Q8 (mxfp4s, GEMM-shape epochs): the alpha / beta projections as the 16-token int8 matvec on h quantized once to int8
    (g_quant_q8 before alpha) instead of the f32 4-token matvec over h (two reads of the f32 rows)."""
    if os.environ.get("GDN_AB_Q8", "") in ("", "0") or "@g_mv_mxfp4s_k5120_t4[" not in text:
        return text
    def sub(m):
        ind, line = m.group(1), m.group(2)
        new = line.replace("@g_mv_mxfp4s_k5120_t4[", "@g_mv_mxfp4s_k5120_t16_q8[", 1).replace("%zero_i32, %h,", "%zero_i32, %h16q,", 1)
        q = f"{ind}kernel.launch @g_quant_q8[%t, %nH](%t, %nH, %h, %h16q) : [index, index](index, index, buffer, buffer)\n" if first else ""
        return q + ind + new
    return re.sub(r"^( *)(kernel\.launch @g_mv_mxfp4s_k5120_t4\[.*)$", sub, text, count=1, flags=re.M)


def gelu_scalar(o, x, ind="      "):
    """o = gelu_tanh(x) = x * logistic(2 sqrt(2/pi) (x + 0.044715 x^3)) (llama.cpp's GELU)."""
    return (f"{ind}%{o}_x2 = scalar.mulf %{x}, %{x} : f32\n{ind}%{o}_x3 = scalar.mulf %{o}_x2, %{x} : f32\n"
            f"{ind}%{o}_ca = scalar.constant 0.044715 : f32\n{ind}%{o}_cb = scalar.constant -1.5957691216057308 : f32\n"
            f"{ind}%{o}_in = scalar.fmaf %{o}_x3, %{o}_ca, %{x} : f32\n{ind}%{o}_ar = scalar.mulf %{o}_in, %{o}_cb : f32\n"
            f"{ind}%{o}_ex = scalar.expf<afn> %{o}_ar : f32\n{ind}%{o}_one = scalar.constant 1.0 : f32\n"
            f"{ind}%{o}_de = scalar.addf %{o}_ex, %{o}_one : f32\n{ind}%{o} = scalar.divf %{x}, %{o}_de : f32")


def gelu_vectors(text):
    """Replace `%o = vector.siluf<afn> %x : vector<NxT>` lines by gelu-tanh (GEGLU FFN)."""
    import re
    def sub(m):
        ind, o, x, ty = m.group(1), m.group(2), m.group(3), m.group(4)
        return (f"{ind}%{o}_x2 = vector.mulf %{x}, %{x} : {ty}\n{ind}%{o}_x3 = vector.mulf %{o}_x2, %{x} : {ty}\n"
                f"{ind}%{o}_ca = vector.splatf 0.044715 : {ty}\n{ind}%{o}_cb = vector.splatf 1.5957691216057308 : {ty}\n"
                f"{ind}%{o}_in = vector.fmaf %{o}_x3, %{o}_ca, %{x} : {ty}\n{ind}%{o}_ar = vector.mulf %{o}_in, %{o}_cb : {ty}\n"
                f"{ind}%{o}_sg = vector.logisticf<afn> %{o}_ar : {ty}\n{ind}%{o} = vector.mulf %{x}, %{o}_sg : {ty}")
    return re.sub(r"( *)%(\w+) = vector\.siluf<afn> %(\w+) : (vector<\w+>)", sub, text)


def split_qkv():
    """g_split_qkv: a fused attn_qkv projection's rows [q (QH heads) | k (KVH) | v (KVH)] -> q, k, v (QKV_FUSED)."""
    NHT = QH + 2 * KVH
    return f"""
// Fused attention projection (cfg attn_qkv, spark2_5): each token's attn_qkv row is [q ({QH} heads) | k ({KVH}) | v ({KVH})]
// of {D} values per head; copied into the q, k and v buffers the rest of the layer reads.
kernel.def export("g_split_qkv") @g_split_qkv(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %qkv: buffer, %q: buffer, %k: buffer, %v: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %call = index.constant {NHT * D} : index
  %cd = index.constant {D} : index
  %cqh = index.constant {QH} : index
  %ckh = index.constant {QH + KVH} : index
  %c256 = index.constant 256 : index
  %in_view = buffer.view %qkv[%zero] : buffer -> view<[%tokens]x{NHT}x{D}xf32>
  %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
  %k_view = buffer.view %k[%zero] : buffer -> view<[%tokens]x{KVH}x{D}xf32>
  %v_view = buffer.view %v[%zero] : buffer -> view<[%tokens]x{KVH}x{D}xf32>
  scf.for %i = [%thread to %call step %c256] {{
    %bi = index.assume %i [range(%i, 0, {NHT * D - 1})] : index
    %h_value = index.div %bi, %cd : index
    %h = index.assume %h_value [range(%h_value, 0, {NHT - 1})] : index
    %d_value = index.rem %bi, %cd : index
    %d = index.assume %d_value [range(%d_value, 0, {D - 1})] : index
    %x = view.load %in_view[%token, %h, %d] : view<[%tokens]x{NHT}x{D}xf32> -> f32
    %is_q = index.cmp ult, %h, %cqh : index
    scf.if %is_q {{
      %qh = index.assume %h [range(%h, 0, {QH - 1})] : index
      view.store %x, %q_view[%token, %qh, %d] : f32, view<[%tokens]x{QH}x{D}xf32>
    }} else {{
      %is_k = index.cmp ult, %h, %ckh : index
      scf.if %is_k {{
        %kh_value = index.sub %h, %cqh : index
        %kh = index.assume %kh_value [range(%kh_value, 0, {KVH - 1})] : index
        view.store %x, %k_view[%token, %kh, %d] : f32, view<[%tokens]x{KVH}x{D}xf32>
      }} else {{
        %vh_value = index.sub %h, %ckh : index
        %vh = index.assume %vh_value [range(%vh_value, 0, {KVH - 1})] : index
        view.store %x, %v_view[%token, %vh, %d] : f32, view<[%tokens]x{KVH}x{D}xf32>
      }}
    }}
  }}
  kernel.return
}}
"""


def gate_heads():
    """g_gate_heads: a per-head gate logit (HEAD_GATE) broadcast over the head's D dims (attn_gate_act softplus, laguna:
    softplus(logit), which the combine / flash kernels multiply by as it is)."""
    return f"""
// Per-head attention gate (cfg attn_gate "per_head", spark2_5): gate[t, h, d] = gh[t, h], the head's pre-sigmoid logit;
// the attention combine / flash kernels then scale o[t, h, d] by sigmoid(gate[t, h, d]) as for an elementwise gate.
kernel.def export("g_gate_heads") @g_gate_heads(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %gh: buffer, %gate: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %cqd = index.constant {QH * D} : index
  %cd = index.constant {D} : index
  %c256 = index.constant 256 : index
  %gh_view = buffer.view %gh[%zero] : buffer -> view<[%tokens]x{QH}xf32>
  %g_view = buffer.view %gate[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>
  scf.for %i = [%thread to %cqd step %c256] {{
    %bi = index.assume %i [range(%i, 0, {QH * D - 1})] : index
    %h_value = index.div %bi, %cd : index
    %h = index.assume %h_value [range(%h_value, 0, {QH - 1})] : index
    %d_value = index.rem %bi, %cd : index
    %d = index.assume %d_value [range(%d_value, 0, {D - 1})] : index
    %x = view.load %gh_view[%token, %h] : view<[%tokens]x{QH}xf32> -> f32{"""
    %xs = scalar.softplusf<afn> %x : f32""" if GATE_ACT == "softplus" else ""}
    view.store %x{"s" if GATE_ACT == "softplus" else ""}, %g_view[%token, %h, %d] : f32, view<[%tokens]x{QH}x{D}xf32>
  }}
  kernel.return
}}
"""


def geglu_mul():
    """g_silu_mul for GEGLU models: SILU_MUL with the channels viewed as [n/4]x4 groups, so the vector footprint is
    in bounds by the view's static extent (SILU_MUL's is proven only from the launch's constant n, so it compiles in
    the model but not as a kernel-test root); gelu_vectors() then swaps silu for gelu-tanh."""
    t = SILU_MUL.replace("silu(f[t, c])", "gelu(f[t, c])")
    for old, new in (
        ("  %c1024 = index.constant 1024 : index\n", "  %c0 = index.constant 0 : index\n  %c256 = index.constant 256 : index\n"
         "  %n4_value = index.div %n, %c4 : index\n  %n4 = index.assume %n4_value [range(%n4_value, 1, 16384)] : index\n"),
        ("view<[%tokens]x[%n]xf32>", "view<[%tokens]x[%n4]x4xf32>"),
        ("  %first = index.mul %lane, %c4 : index\n  scf.for %c0v = [%first to %n step %c1024] {\n"
         "    %c = index.assume %c0v [range(%c0v, 0, 65532), multiple_of(%c0v, 4), lt(%c0v, %n)] : index\n",
         "  scf.for %c0v = [%lane to %n4 step %c256] {\n    %c = index.assume %c0v [range(%c0v, 0, 16383), lt(%c0v, %n4)] : index\n"),
        ("[%token, %c]", "[%token, %c, %c0]"),
        ("    %sg = vector.logisticf<afn> %g : vector<4xf32>\n    %s = vector.mulf %g, %sg : vector<4xf32>\n",
         "    %s = vector.siluf<afn> %g : vector<4xf32>\n")):
        assert old in t, old
        t = t.replace(old, new)
    return t


def with_heads(h, gen):
    """gen() with the query-head count h (a layer_heads layer narrower than QH), its kernels and functions renamed
    with the suffix _h<h>."""
    import re
    global QH, G
    saved = QH, G
    QH, G = h, h // KVH
    try:
        text = gen()
    finally:
        QH, G = saved
    names = set(re.findall(r"(?:kernel|func)\.def (?:target\(@\w+\) )?(?:export\(\"\w+\"\) |inline )?@(\w+)\(", text))
    text = re.sub(r'(@|export\(")(' + "|".join(sorted(names, key=len, reverse=True)) + r')\b', rf"\1\2_h{h}", text)
    return re.sub(rf"_rdna4_h{h}\b", f"_h{h}_rdna4", text)   # a gfx12 twin K_rdna4 of K_h<h> is K_h<h>_rdna4


NARROW_KERNELS = r"@(g_qk_rope_store(?:_swa)?|g_attention_flash2|g16_attention_split_listed|g16_attention_combine_listed|g_attention_split|g_attention_combine|g_gate_heads)\["


def qk_rope_swa():
    """g_qk_rope_store_swa: g_qk_rope_store with the sliding layers' rotary dims and base (SWA_ROPE), without the
    frequency factors (llama.cpp lfm3: rope_freqs belongs to the global layers) or YaRN (llama.cpp's swa rope is
    unscaled)."""
    return qk_rope(RD_SWA, THETA_SWA, "g_qk_rope_store_swa", None, None)


SILU_MUL = r"""
// f[t, c] = silu(f[t, c]) * u[t, c] for the first n channels of each token (gate/up in different formats).
kernel.def export("g_silu_mul") @g_silu_mul(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %n_arg: index, %f: buffer, %u: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %n = index.assume %n_arg [range(%n_arg, 4, 65536), multiple_of(%n_arg, 4)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c4 = index.constant 4 : index
  %c1024 = index.constant 1024 : index
  %f_view = buffer.view %f[%zero] : buffer -> view<[%tokens]x[%n]xf32>
  %u_view = buffer.view %u[%zero] : buffer -> view<[%tokens]x[%n]xf32>
  %first = index.mul %lane, %c4 : index
  scf.for %c0v = [%first to %n step %c1024] {
    %c = index.assume %c0v [range(%c0v, 0, 65532), multiple_of(%c0v, 4), lt(%c0v, %n)] : index
    %g = vector.load %f_view[%token, %c] : view<[%tokens]x[%n]xf32> -> vector<4xf32>
    %v = vector.load %u_view[%token, %c] : view<[%tokens]x[%n]xf32> -> vector<4xf32>
    %sg = vector.logisticf<afn> %g : vector<4xf32>
    %s = vector.mulf %g, %sg : vector<4xf32>
    %o = vector.mulf %s, %v : vector<4xf32>
    vector.store %o, %f_view[%token, %c] : vector<4xf32>, view<[%tokens]x[%n]xf32>
  }
  kernel.return
}
"""
BIAS_ADD = """
// y[t, c] += b[c] over the hidden row of each token (the attention output projection's bias, cfg attn_out_bias).
kernel.def export("g_bias_add") @g_bias_add(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %n_arg: index, %y: buffer, %b: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c4 = index.constant 4 : index
  %c1024 = index.constant 1024 : index
  %cH = index.constant @H@ : index
  %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x@H@xf32>
  %b_view = buffer.view %b[%zero] : buffer -> view<@H@xf32>
  %first = index.mul %lane, %c4 : index
  scf.for %c0v = [%first to %cH step %c1024] {
    %c = index.assume %c0v [range(%c0v, 0, @H4@), multiple_of(%c0v, 4)] : index
    %v = vector.load %y_view[%token, %c] : view<[%tokens]x@H@xf32> -> vector<4xf32>
    %bv = vector.load %b_view[%c] : view<@H@xf32> -> vector<4xf32>
    %o = vector.addf %v, %bv : vector<4xf32>
    vector.store %o, %y_view[%token, %c] : vector<4xf32>, view<[%tokens]x@H@xf32>
  }
  kernel.return
}
""".replace("@H4@", str(H - 4)).replace("@H@", str(H))
# LAST_OUT=1 (opt-in, A/B it per port): the last layer's post-attention work runs only on the rows the head reads
# (llama.cpp's inp_out_ids). Measured: Qwen3.8-27B prefill +1 % (within noise), Muse-Glimmer-30B -3.5 %. Off for drafters that read the trunk's final hidden rows (MTP, Gemma-4 assistant) or a DFlash tap
# after the last layer.
LAST_OUT = os.environ.get("LAST_OUT", "0") == "1" and not (gen_draft.enabled() and gen_draft.DRAFT["kind"] in ("mtp", "assist"))
if LAST_OUT and gen_draft.enabled() and gen_draft.DRAFT["kind"] == "dflash":
    import gen_dflash as _gd
    LAST_OUT = CFG["layers"] not in _gd.config(gen_draft.DRAFT["gguf"])["target_layers"]   # a tap after the last layer

# llama.cpp's output-row selection (inp_out_ids / ggml_get_rows before the last layer's output projection and
# FFN): a prefill epoch only needs the last layer's post-attention rows that feed the head, one per span.
ROWS_SELECT = r"""
// dst[s] = src[row of span s's output token] (zeros for an unselected or absent span); one workgroup per span.
kernel.def export("g_rows_gather") @g_rows_gather(%spans: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%spans_arg: index, %tokens_arg: index, %width_arg: index, %metadata: buffer, %src: buffer, %dst: buffer) {
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 4, 65536), multiple_of(%width_arg, 4)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c4 = index.constant 4 : index
  %c256 = index.constant 256 : index
  %c1_i32 = scalar.constant 1 : i32
  %c0_i32 = scalar.constant 0 : i32
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %row, %live = func.call @g_span_output_row(%metadata, %spans, %span, %tokens) : (buffer, index, index, index) -> (index, i1)
  %quads = index.div %width, %c4 : index
  %src_view = buffer.view %src[%zero] : buffer -> view<[%tokens]x[%quads]x4xf32>
  %dst_view = buffer.view %dst[%zero] : buffer -> view<[%spans]x[%quads]x4xf32>
  %z4 = vector.splatf 0.0 : vector<4xf32>
  scf.for %q = [%lane to %quads step %c256] {
    %qb = index.assume %q [lt(%q, %quads)] : index
    %v = scf.if %live -> (vector<4xf32>) {
      %vv = vector.load %src_view[%row, %qb, %c0] : view<[%tokens]x[%quads]x4xf32> -> vector<4xf32>
      scf.yield %vv : vector<4xf32>
    } else {
      scf.yield %z4 : vector<4xf32>
    }
    vector.store %v, %dst_view[%span, %qb, %c0] : vector<4xf32>, view<[%spans]x[%quads]x4xf32>
  }
  kernel.return
}

// dst[row of span s's output token] = src[s] for every selected span.
kernel.def export("g_rows_scatter") @g_rows_scatter(%spans: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%spans_arg: index, %tokens_arg: index, %width_arg: index, %metadata: buffer, %src: buffer, %dst: buffer) {
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 4, 65536), multiple_of(%width_arg, 4)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c4 = index.constant 4 : index
  %c256 = index.constant 256 : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %row, %live = func.call @g_span_output_row(%metadata, %spans, %span, %tokens) : (buffer, index, index, index) -> (index, i1)
  scf.if %live {
    %quads = index.div %width, %c4 : index
    %src_view = buffer.view %src[%zero] : buffer -> view<[%spans]x[%quads]x4xf32>
    %dst_view = buffer.view %dst[%zero] : buffer -> view<[%tokens]x[%quads]x4xf32>
    scf.for %q = [%lane to %quads step %c256] {
      %qb = index.assume %q [lt(%q, %quads)] : index
      %v = vector.load %src_view[%span, %qb, %c0] : view<[%spans]x[%quads]x4xf32> -> vector<4xf32>
      vector.store %v, %dst_view[%row, %qb, %c0] : vector<4xf32>, view<[%tokens]x[%quads]x4xf32>
    }
  }
  kernel.return
}

// The epoch row of span `span`'s last token (the one the head reads) and whether the span is selected.
func.def inline @g_span_output_row(%metadata: buffer, %spans: index, %span: index, %tokens: index) -> (index, i1) {
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1_i32 = scalar.constant 1 : i32
  %c0_i32 = scalar.constant 0 : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %in_count = index.cmp ult, %span, %count : index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
  %bspan = index.assume %span [lt(%span, %spans)] : index
  %flags = view.load %packets[%bspan, 6] : view<[%spans]x9xi32> -> i32
  %bits = scalar.andi %flags, %c1_i32 : i32
  %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
  %length32 = view.load %packets[%bspan, 0] : view<[%spans]x9xi32> -> i32
  %input32 = view.load %packets[%bspan, 4] : view<[%spans]x9xi32> -> i32
  %last32 = scalar.addi %input32, %length32 : i32
  %tok32 = scalar.subi %last32, %c1_i32 : i32
  %tok_ok = scalar.cmpi sge, %tok32, %c0_i32 : i32
  %tok_bound = scalar.assume %tok32 [range(%tok32, -1, 8191)] : i32
  %tok_value = index.cast %tok_bound : i32 to index
  %in_range = index.cmp ult, %tok_value, %tokens : index
  %a = scalar.andi %in_count, %selected : i1
  %b = scalar.andi %a, %tok_ok : i1
  %live = scalar.andi %b, %in_range : i1
  %row_value = scf.select %live, %tok_value, %c0 : index
  %row = index.assume %row_value [lt(%row_value, %tokens)] : index
  func.return %row, %live : index, i1
}
"""

# Prefill GEMM tile order per port (A/B it: rows fastest reuses each weight tile across a chunk's row tiles, columns
# fastest reuses each activation tile): cfg["gemm_n_fastest"] false = rows fastest. Muse-Glimmer-30B +4/+7/+6 % at
# 2k/8k/32k; Qwen3.8-27B and Bolt tie; Flint -4 % at 8k. An explicit GEMM_N_FASTEST still wins.
if "gemm_n_fastest" in CFG:
    os.environ.setdefault("GEMM_N_FASTEST", "1" if CFG["gemm_n_fastest"] else "0")
LAST_OUT_SAFE = r"g_row_scale_f16|g_gemm_\w+|g_mv_\w+|g_post_add_norm|g_silu_mul|g_bias_add"   # row-local post-attention kernels
ANCHOR_POST_ATTN = "  scf.if %gemm {\n    kernel.launch @g_row_scale_f16[%t](%t, %nQ, %o, %s_o, %o16)"


# Fewest epoch rows for the 128-row / 256-row GEMM tiles (choices prefill.gemm.m128_min_rows / m256_min_rows; legacy 128 / 256).
# A short epoch (an image prompt of ~250 tokens) on 256-row tiles gives a 1024-wide projection 8 workgroups on 40 CUs.
GEMM_M128_MIN = int(os.environ.get("GEMM_M128_MIN", "128") or 128)
GEMM_M256_MIN = int(os.environ.get("GEMM_M256_MIN", "256") or 256)


def last_out_select_program(program):
    """Apply last_out_select to the last trunk layer of the generated @llm_advance program (the text between the
    last `// ---- layer` marker and the head) and append the gather/scatter kernels."""
    end = program.find("\n  %head = command.parameter %weights") + 1
    start = program.rfind("  // ---- layer ", 0, end) if end else -1
    if start < 0 or ANCHOR_POST_ATTN not in program[start:end] or program[start:end].count(ANCHOR_POST_ATTN) != 1:
        return program   # a kit whose last layer is not the starter's attention layer: unchanged
    import re as _re
    tail = program[start:end].split(ANCHOR_POST_ATTN, 1)[1]
    other = {k for k in _re.findall(r"kernel\.launch @(\w+)", tail) if not _re.fullmatch(LAST_OUT_SAFE, k)}
    if other:   # kernels that may index other per-token state (MoE routing, per-layer embeddings): unchanged
        return program
    return program[:start] + last_out_select(program[start:end]) + program[end:] + "\n" + ROWS_SELECT


def last_out_select(text):
    """llama.cpp's output-row selection for the last layer: on prefill-shaped epochs (%gemm) its attention output
    projection, residual, FFN and final norm run on one row per span (the row the head reads) instead of every
    token: gather those rows of %o / %x, run a renamed copy of the post-attention text on them, scatter the final
    %h rows back. K/V of the last layer are still written for every token. The verify program (every drafted
    token feeds the head) sets %outsel_on false."""
    import re as _re
    anchor = ANCHOR_POST_ATTN
    head, tail = text.split(anchor, 1)
    tail = anchor + tail
    defs = set(_re.findall(r"(?m)^\s*((?:%\w+(?:, )?)+) = ", tail))
    names = set()
    for d in defs:
        names.update(n.strip() for n in d.split(","))
    ren = {n: n + "_os" for n in names}
    ren.update({"%o": "%os", "%o16": "%os16", "%s_o": "%s_os", "%x": "%xs", "%y": "%ys", "%h": "%hs", "%h16": "%hs16",
                "%s_h": "%s_hs", "%f": "%fs", "%f16": "%fs16", "%s_f": "%s_fs", "%fu": "%fus",
                "%o16q": "%os16q", "%h16q": "%hs16q", "%f16q": "%fs16q",
                "%t": "%ts", "%gemm": "%gemm_os", "%single": "%single_os", "%big": "%big_os", "%huge": "%huge_os"})
    comp = _re.sub(r"%\w+", lambda m: ren.get(m.group(0), m.group(0)), tail)
    sizes = (f"""  %outsel_on = scalar.constant true : i1
  %outsel = scalar.andi %gemm, %outsel_on : i1
  %ts = index.add %spans, %c0 : index
  %c64_os = index.constant 64 : index
  %c128_os = index.constant 128 : index
  %gemm_os = index.cmp uge, %ts, %c64_os : index
  %single_os = index.cmp eq, %ts, %c1 : index
{f"  %c_m128min_os = index.constant {GEMM_M128_MIN} : index" + chr(10) if GEMM_M128_MIN != 128 else ""}  %big_os = index.cmp uge, %ts, {"%c128_os" if GEMM_M128_MIN == 128 else "%c_m128min_os"} : index
  %c256_os = index.constant 256 : index
  %ts_rem256 = index.rem %ts, %c256_os : index
  %c0_os256 = index.constant 0 : index
  %ts_full256 = index.cmp eq, %ts_rem256, %c0_os256 : index
{f"  %c_m256min_os = index.constant {GEMM_M256_MIN} : index" + chr(10) if GEMM_M256_MIN != 256 else ""}  %ts_ge256 = index.cmp uge, %ts, {"%c256_os" if GEMM_M256_MIN == 256 else "%c_m256min_os"} : index
  %huge_os = scalar.andi %ts_full256, %ts_ge256 : i1
  %xs_size = index.scale %ts, %row_bytes : index, offset -> offset
  %os_size = index.scale %ts, %wide_bytes : index, offset -> offset
  %fs_size = index.scale %ts, %ffn_bytes : index, offset -> offset
  %ss_bytes = index.constant 8 : offset
  %ss_size = index.scale %ts, %ss_bytes : index, offset -> offset
  %h16s_bytes = index.constant {H * 2} : offset
  %o16s_bytes = index.constant {QH * D * 2} : offset
  %f16s_bytes = index.constant {FF * 2} : offset
  %hs16_size = index.scale %ts, %h16s_bytes : index, offset -> offset
  %os16_size = index.scale %ts, %o16s_bytes : index, offset -> offset
  %fs16_size = index.scale %ts, %f16s_bytes : index, offset -> offset
  %xs = buffer.alloca<global> align(256) %xs_size : buffer
  %ys = buffer.alloca<global> align(256) %xs_size : buffer
  %hs = buffer.alloca<global> align(256) %xs_size : buffer
  %os = buffer.alloca<global> align(256) %os_size : buffer
  %fs = buffer.alloca<global> align(256) %fs_size : buffer
""" + ("  %fus = buffer.alloca<global> align(256) %fs_size : buffer\n" if MIXED_FFN else "") + """  %s_hs = buffer.alloca<global> align(256) %ss_size : buffer
  %s_os = buffer.alloca<global> align(256) %ss_size : buffer
  %s_fs = buffer.alloca<global> align(256) %ss_size : buffer
  %hs16 = buffer.alloca<global> align(256) %hs16_size : buffer
  %os16 = buffer.alloca<global> align(256) %os16_size : buffer
  %fs16 = buffer.alloca<global> align(256) %fs16_size : buffer
""")
    gather = (f"""  %nQ_os = index.constant {QH * D} : index
  %nH_os = index.constant {H} : index
  kernel.launch @g_rows_gather[%spans](%spans, %t, %nQ_os, %metadata, %o, %os) : [index](index, index, index, buffer, buffer, buffer)
  kernel.launch @g_rows_gather[%spans](%spans, %t, %nH_os, %metadata, %x, %xs) : [index](index, index, index, buffer, buffer, buffer)
""")
    scatter = "  kernel.launch @g_rows_scatter[%spans](%spans, %t, %nH_os, %metadata, %hs, %h) : [index](index, index, index, buffer, buffer, buffer)\n"
    return (head + sizes + "  scf.if %outsel {\n" + gather + comp + scatter + "  } else {\n" + tail + "  }\n")


MODEL_PARTS = {}   # model() records its pieces here for the speculative-decoding programs (draft/gen_draft.py)


def rope_bias(block, tag, ind="  "):
    """(parameter lines, launch args, launch types) of block's attention projection biases (QKV_BIAS), which
    g_qk_rope_store takes after its other arguments. Empty for a model without biases."""
    width = {"q": QH * D, "k": KVH * D, "v": KVH * D}
    return ("".join(f'{ind}%{p}_bias_{tag} = command.parameter %weights, "{block}attn_{p}.bias" : view<{width[p]}xf32>\n' for p in QKV_BIAS),
            "".join(f", %{p}_bias_{tag}" for p in QKV_BIAS), "".join(f", view<{width[p]}xf32>" for p in QKV_BIAS))


def hf_rename(text):
    """A safetensors checkpoint addresses tensors by their HF names: every command.parameter of a tensor that the config maps
    (cfg tensors[<internal name>]["hf"], and "<internal name>#scale" for the scale plane of a split-plane weight) takes its HF key.
    The internal GGUF-style names stay the generator's vocabulary (llm_config.json, kernel tests)."""
    import re as _re
    names = {}
    for n, t in TENS.items():
        if t.get("hf"):
            names[n] = t["hf"]
        if t.get("hf_scale"):
            names[n + "#scale"] = t["hf_scale"]
    if not names:
        return text
    # the scale plane of a split-plane weight: a second parameter beside it, <var>_sc, under the internal name "<name>#scale"
    DRAFTER_ROOTS = ("%w_enc", "%w_ctx", "%w_draft")   # a DFlash drafter's own checkpoint (GGUF names that may equal the target's internal names)

    def scale_line(m):
        t = TENS.get(m.group(4))
        if m.group(3) in DRAFTER_ROOTS or not (t and t["type"] in SPLIT):
            return m.group(0)
        return m.group(0) + f'\n{m.group(1)}{m.group(2)}_sc = command.parameter {m.group(3)}, "{m.group(4)}#scale" : view<{int(m.group(5)) // SCALE_DIV[t["type"]]}xi8>'
    text = _re.sub(r'^([ \t]*)(%\w+) = command\.parameter (%\w+), "([^"]+)" : view<(\d+)xi8>$', scale_line, text, flags=_re.M)
    unmapped = set()
    assert not (gen_draft.enabled() and gen_draft.DRAFT["kind"] == "assist"), \
        "a safetensors target with a separate assistant checkpoint: the assistant's parameter names would collide with the map"

    def sub(m):
        if m.group(2) in DRAFTER_ROOTS:
            return m.group(0)
        if m.group(3) in names:
            return m.group(1) + names[m.group(3)] + m.group(4)
        if m.group(2) == "%weights":
            unmapped.add(m.group(3))
        return m.group(0)
    text = _re.sub(r'(command\.parameter (%\w+), ")([^"]+)(")', sub, text)
    assert not unmapped, f"safetensors: parameters with no HF key in the config: {sorted(unmapped)[:8]}"
    return text


def model():
    """Command program: embed, then a statically unrolled layer loop (each
    layer's tensor formats come from the GGUF), then the argmax head."""
    QD, KD = QH * D, KVH * D
    sliding = set(CFG.get("sliding_layers", []))
    global NARROW_ROPE
    NARROW_ROPE = {(LH[i], i in sliding) for i in range(L) if LH[i] != QH and i not in RECUR}
    nope = set(CFG.get("nope_layers", []))
    head_name = "output.weight" if "output.weight" in TENS else "token_embd.weight"
    head_fmt = fmt_of(head_name)
    hsize = tensor_bytes(head_name)
    esize = tensor_bytes("token_embd.weight")
    L_ = [f"""
{LOGITS_DEF}config.decl @llm.context : %value: index where [range(%value, 16, 262144)]

config.decl @llm.spans : %value: index where [range(%value, 1, 8192)]

config.decl @llm.tokens : %value: index where [range(%value, 1, 8192)]

config.decl @llm.pool : %value: index where [range(%value, 16, 2147483584)]

command.def public @llm_advance() launch(%weights: buffer, %residual: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer, %outputs: buffer) {{
  %t = config.get @llm.tokens : index
  %spans = config.get @llm.spans : index
  %context = config.get @llm.context : index
  %pool = config.get @llm.pool : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %nH = index.constant {H} : index
  %nFF = index.constant {FF} : index
""" + ("" if FF_UNIFORM else "".join(f"  %nFF{w} = index.constant {w} : index\n" for w in sorted(set(FFL)))) + "".join(
        f"  %nQ{h} = index.constant {h * D} : index\n" + (f"  %nQH{h} = index.constant {h} : index\n" if HEAD_GATE else "")
        for h in NARROW) + f"""  %nQ = index.constant {QD} : index
  %nKV = index.constant {KD} : index
  %zero_i32 = scalar.constant 0 : i32
  %one_i32 = scalar.constant 1 : i32
  %row_bytes = index.constant {H * 4} : offset
  %wide_bytes = index.constant {max(QD, GDN["VD"] if GDN else 0) * 4} : offset
  %kv_bytes = index.constant {KD * 4} : offset
  %info_bytes = index.constant 16 : offset
  %ffn_bytes = index.constant {FF * 4} : offset
  %partial_bytes = index.constant {CHUNKS * 8} : offset
  %x_size = index.scale %t, %row_bytes : index, offset -> offset
  %q_size = index.scale %t, %wide_bytes : index, offset -> offset
  %kv_size = index.scale %t, %kv_bytes : index, offset -> offset
  %info_size = index.scale %t, %info_bytes : index, offset -> offset
  %ffn_size = index.scale %t, %ffn_bytes : index, offset -> offset
  %partial_size = index.scale %spans, %partial_bytes : index, offset -> offset
  %logit_bytes = index.constant {CHUNKS * 128 * 4} : offset
  %logit_size = index.scale %spans, %logit_bytes : index, offset -> offset
  %logits = buffer.alloca<global> align(256) %logit_size : buffer
  %x = buffer.alloca<global> align(256) %x_size : buffer
  %h = buffer.alloca<global> align(256) %x_size : buffer
  %y = buffer.alloca<global> align(256) %x_size : buffer
  %q = buffer.alloca<global> align(256) %q_size : buffer
  %o = buffer.alloca<global> align(256) %q_size : buffer
  %k = buffer.alloca<global> align(256) %kv_size : buffer
  %v = buffer.alloca<global> align(256) %kv_size : buffer
  %info = buffer.alloca<global> align(256) %info_size : buffer
  %f = buffer.alloca<global> align(256) %ffn_size : buffer
{"  %fu = buffer.alloca<global> align(256) %ffn_size : buffer" + chr(10) if MIXED_FFN else ""}  %partials = buffer.alloca<global> align(256) %partial_size : buffer
  // 64 splits per head for decode, 16 for the prefill fallback.
  %c64 = index.constant 64 : index
  // NO_GEMM=1 (diagnostic build): %c_never keeps every epoch on the decode kernels.
  %c_never = index.constant 1000000 : index
  %c128 = index.constant 128 : index
  %prefill_shape = index.cmp uge, %t, {"%c_never" if os.environ.get("NO_GEMM") else "%c64"} : index
  %pacc_dec = index.constant {QH * 64 * D * 4} : offset
  %pacc_pre = index.constant {QH * 16 * D * 4} : offset
  %pml_dec = index.constant {QH * 64 * 2 * 4} : offset
  %pml_pre = index.constant {QH * 16 * 2 * 4} : offset
  %pacc_bytes = scf.select %prefill_shape, %pacc_pre, %pacc_dec : offset
  %pml_bytes = scf.select %prefill_shape, %pml_pre, %pml_dec : offset
  %pacc_size = index.scale %t, %pacc_bytes : index, offset -> offset
  %pml_size = index.scale %t, %pml_bytes : index, offset -> offset
  %pacc = buffer.alloca<global> align(256) %pacc_size : buffer
  %pml = buffer.alloca<global> align(256) %pml_size : buffer
  %gemm = index.cmp uge, %t, {"%c_never" if os.environ.get("NO_GEMM") else "%c64"} : index
  %single = index.cmp eq, %t, %c1 : index
{f"  %c_m128min = index.constant {GEMM_M128_MIN} : index" + chr(10) if GEMM_M128_MIN != 128 else ""}  %big = index.cmp uge, %t, {"%c128" if GEMM_M128_MIN == 128 else "%c_m128min"} : index
  %scale_entry = index.constant 8 : offset
  %scale_size = index.scale %t, %scale_entry : index, offset -> offset
  %s_h = buffer.alloca<global> align(256) %scale_size : buffer
  %s_o = buffer.alloca<global> align(256) %scale_size : buffer
  %s_f = buffer.alloca<global> align(256) %scale_size : buffer
  %half_row = index.constant {H * 2} : offset
  %half_wide = index.constant {max(QD, GDN["VD"] if GDN else 0) * 2} : offset
  %half_ffn = index.constant {FF * 2} : offset
  %h16_size = index.scale %t, %half_row : index, offset -> offset
  %o16_size = index.scale %t, %half_wide : index, offset -> offset
  %f16_size = index.scale %t, %half_ffn : index, offset -> offset
  // 256-row GEMM tiles (_m256) when the epoch's rows are a multiple of 256.
  %c256_rows = index.constant 256 : index
{f"  %c_m256min = index.constant {GEMM_M256_MIN} : index" + chr(10) if GEMM_M256_MIN != 256 else ""}  %t_rem256 = index.rem %t, %c256_rows : index
  %t_full256 = index.cmp eq, %t_rem256, %c0 : index
  %t_ge256 = index.cmp uge, %t, {"%c256_rows" if GEMM_M256_MIN == 256 else "%c_m256min"} : index
  %huge = scalar.andi %t_full256, %t_ge256 : i1
  %h16 = buffer.alloca<global> align(256) %h16_size : buffer
  %o16 = buffer.alloca<global> align(256) %o16_size : buffer
  %f16 = buffer.alloca<global> align(256) %f16_size : buffer
"""]
    if GATE:
        L_.append("  %gate = buffer.alloca<global> align(256) %q_size : buffer\n")
    if HEAD_GATE:
        L_.append(f"  %nQH = index.constant {QH} : index\n  %gh_bytes = index.constant {QH * 4} : offset\n"
                  "  %gh_size = index.scale %t, %gh_bytes : index, offset -> offset\n  %gh = buffer.alloca<global> align(256) %gh_size : buffer\n")
    if QKV_FUSED:
        L_.append(f"  %nQKV = index.constant {(QH + 2 * KVH) * D} : index\n  %qkv_bytes = index.constant {(QH + 2 * KVH) * D * 4} : offset\n"
                  "  %qkv_size = index.scale %t, %qkv_bytes : index, offset -> offset\n  %qkv = buffer.alloca<global> align(256) %qkv_size : buffer\n")
    if FUSED_Q:
        L_.append(f"  %qg_bytes = index.constant {2 * QD * 4} : offset\n  %qg_size = index.scale %t, %qg_bytes : index, offset -> offset\n"
                  "  %qg = buffer.alloca<global> align(256) %qg_size : buffer\n"
                  f"  %nQ2 = index.constant {2 * QD} : index\n")
    if GDN:
        g = GDN
        for name, width in (("gq", g["C"]), ("gs", g["C"]), ("gz", g["VD"]), ("graw", g["VD"]), ("ginv", 2 * g["HK"]), ("galpha", g["HV"]), ("gbeta", g["HV"])):
            gw = name == "gs" and (fused_mode(g) or fused11_mode(g))   # gfx12 fused GDN prefill: %gs (unused there) also holds the chunk workspace, ceil(t / 32) + spans + 1 slots
            L_.append(f"  %{name}_bytes = index.constant {width * 4} : offset\n  %{name}_size{'_own' if gw else ''} = index.scale %t, %{name}_bytes : index, offset -> offset\n")
            if gw:
                from gen_gdn_fused import nslots_bytes
                L_.append(f"  %gw_c31 = index.constant 31 : index\n  %gw_c32 = index.constant 32 : index\n  %gw_a = index.add %t, %gw_c31 : index\n"
                          f"  %gw_b = index.div %gw_a, %gw_c32 : index\n  %gw_c = index.add %gw_b, %spans : index\n  %gw_one = index.constant 1 : index\n"
                          f"  %gw_n = index.add %gw_c, %gw_one : index\n  %gw_slot = index.constant {nslots_bytes(g) // 256} : index\n"
                          f"  %gw_units = index.mul %gw_n, %gw_slot : index\n  %gs_row = index.constant {width * 4 // 256} : index\n"
                          f"  %gs_c63 = index.constant 63 : index\n  %gs_c64 = index.constant 64 : index\n  %gs_ta = index.add %t, %gs_c63 : index\n  %gs_tb = index.div %gs_ta, %gs_c64 : index\n  %gs_tp = index.mul %gs_tb, %gs_c64 : index\n  %gs_units = index.mul %gs_tp, %gs_row : index\n  %gs_umax = index.max %gs_units, %gw_units : index\n"
                          f"  %gs_unit = index.constant 256 : offset\n  %gs_size = index.scale %gs_umax, %gs_unit : index, offset -> offset\n")
            L_.append(f"  %{name} = buffer.alloca<global> align(256) %{name}_size : buffer\n")
        L_.append(f"  %nC = index.constant {g['C']} : index\n  %nVD = index.constant {g['VD']} : index\n  %nHV = index.constant {g['HV']} : index\n")
        if CFG["gdn"].get("qkv_gate"):   # one fused qkv + gate projection (qwen4exp attn_qkv_gate), split into %gq / %gz
            L_.append(f"  %nCZ = index.constant {g['C'] + g['VD']} : index\n  %gqz_bytes = index.constant {(g['C'] + g['VD']) * 4} : offset\n"
                      "  %gqz_size = index.scale %t, %gqz_bytes : index, offset -> offset\n  %gqz = buffer.alloca<global> align(256) %gqz_size : buffer\n")
    if not QK_NORM:
        L_.append("  %no_norm = buffer.alloca<global> align(256) %row_bytes : buffer\n")
    if HCW:   # the residual streams: %x holds HC rows of H f32 per token (the head mixer's output, the MTP drafter's carried hidden)
        L_[0] = L_[0].replace("  %x = buffer.alloca<global> align(256) %x_size : buffer\n", "", 1)
        L_.append(HCW.prologue() + X_HC_ALLOCA)
    if MOE:   # its own part: the MTP drafter programs reuse the prologue (all parts but the last), MoE layer included
        L_.append("\n" + moe_alloc())
    if QSA:   # the QSA scratch (gen_qsa.buffers), in the prologue: the MTP programs allocate it too
        L_.append("  // QSA sparse attention scratch (gen_qsa.py)\n" + gen_qsa.buffers(QGEO, tp="%t", context="%context") + "\n")
    L_.append(f"""{"" if MOE else chr(10)}  kernel.launch @g_token_info[%t](%t, %spans, %metadata, %info) : [index](index, index, buffer, buffer)
  %list_entry = index.constant 4 : offset
  %list_size = index.scale %t, %list_entry : index, offset -> offset
  %count_size = index.constant 256 : offset
  %flash_tiles = buffer.alloca<global> align(256) %list_size : buffer
  %fallback_list = buffer.alloca<global> align(256) %list_size : buffer
  %fallback_count = buffer.alloca<global> align(256) %count_size : buffer
  scf.if %gemm {{
    kernel.launch @g_attention_fallback_list[%t](%t, %info, %flash_tiles, %fallback_list, %fallback_count) : [index](index, buffer, buffer, buffer, buffer)
  }}
{qsa_epoch(2 * CFG.get("kv_layers", L)) if QSA else ""}  %embedding = command.parameter %weights, "token_embd.weight" : view<{esize}xi8>
""" + (HCW.embed(esize, VISION) if HCW else f"""  %first_norm = command.parameter %weights, "blk.0.attn_norm.weight" : view<{H}xf32>
  kernel.launch @g_embed[%t](%t, %tokens{", %metadata, %info" if VISION else ""}, %embedding, %first_norm, %x, %h) : [index](index, buffer{", buffer, buffer" if VISION else ""}, view<{esize}xi8>, view<{H}xf32>, buffer, buffer)
  %output_norm = command.parameter %weights, "output_norm.weight" : view<{H}xf32>
"""))
    gate0 = "%gate" if GATE else "%q"
    attn_ordinal = {i: n for n, i in enumerate(j for j in range(L) if j not in RECUR)}
    gdn_ordinal = {i: n for n, i in enumerate(sorted(RECUR))}
    def hc_pre(i):
        """Layer i's attention mixer: layer 0 reads the embedded streams; a PLE layer first joins the previous FFN output
        (g_hc_post_pin_x16) and adds its n-gram embedding; others join the previous FFN output in the pre kernel."""
        if i >= L:   # the MTP NextN block: its own f32 streams (eh_proj's output, hc_llm.mtp_input)
            return HCW.block(i, "attn", ("pp", None, "%injA"), lin, f32=True)
        if i == 0:
            return HCW.block(i, "attn", ("pp", None, "%injA"), lin)
        if PLE_NG and i in PLE_NG["layers"]:
            return HCW.ple(i, lin, fmt_of, tensor_bytes, stream=bool(PLE_NG.get("stream"))) + HCW.block(i, "attn", ("pp", None, "%injA"), lin)
        return HCW.block(i, "attn", ("post", "%injB", "%injA"), lin)

    def qsa_layer(i, A, gate):
        """Layer i's attention text A with QSA (gen_qsa.py): the indexer before the K/V store, the dense kernels on qsa_info
        (positions below NSEL; the sparse tokens are not live there) and their own flash work lists, then the sparse tokens.
        The MTP block (i >= L): slot 0 of the draft region's indexer plane, its own plan (the drafter's passes)."""
        assert not SINKS and gate in ("%gate", "%q") and LH[i] == QH, "QSA: gated attention without sinks, uniform heads"
        b = f"blk.{i}."
        ty = lambda n: f"view<{tensor_bytes(b + n)}xi8>"
        nty = f"view<{QGEO.ID}xf32>"
        tys = (ty("indexer.k_proj.weight"), ty("indexer.q_proj.weight"), nty, nty)
        pars = "".join(f'  %qsa_{v}_{i} = command.parameter %weights, "{b}indexer.{n}.weight" : {t}\n'
                       for v, n, t in zip(("wk", "wq", "kn", "qn"), ("k_proj", "q_proj", "k_norm", "q_norm"), tys))
        pre = (qsa_epoch(2 * len(CFG["mtp"]["layers"])) if i >= L else "") + pars + gen_qsa.index_launches(
            QGEO, 0 if i >= L else QSA_SLOT[i], "%h", f"%qsa_wk_{i}", f"%qsa_wq_{i}", f"%qsa_kn_{i}", f"%qsa_qn_{i}", t="%t",
            info="%info", types=tys) + "\n"
        a = A.index("  kernel.launch @g_qk_rope_store")
        e = A.index("  scf.if %gemm {\n    kernel.launch @g_row_scale_f16[%t](%t, ", a)
        dense = A[A.index("\n", a) + 1:e]
        assert dense.count("%info") == 5 and "%flash_tiles" in dense, dense
        dense = (dense.replace("%info", "%qsa_info").replace("%flash_tiles", "%qsa_flash_tiles")
                 .replace("%fallback_list", "%qsa_fallback_list").replace("%fallback_count", "%qsa_fallback_count"))
        post = gen_qsa.attend_launches(f"%layer_{i}", q="%q", gate=gate, o="%o", t="%t", info="%info") + "\n"
        return A[:a] + pre + A[a:A.index("\n", a) + 1] + dense + post + A[e:]

    def layer_text(i, ordinal=None, last_norm=None, kind_note=None):
        """Text of trunk layer i (tensors blk.i.*). ordinal overrides its attention KV-plane ordinal and
        last_norm names the norm applied to its output (default: next layer's attn_norm / output_norm)."""
        b = f"blk.{i}."
        nm = lambda n: b + n + ".weight"
        sz = lambda n: tensor_bytes(nm(n))
        par = lambda var, n, ty=None: f'    %{var}_{i} = command.parameter %weights, "{nm(n)}" : {ty or f"view<{sz(n)}xi8>"}\n'
        nq, nqh, qd = ("%nQ", "%nQH", QD) if LH[i] == QH else (f"%nQ{LH[i]}", f"%nQH{LH[i]}", LH[i] * D)
        kind = kind_note or (" (gated delta-net)" if i in RECUR else (" (sliding)" if i in sliding else "") + (" (no RoPE)" if i in nope else ""))
        T = [f"  // ---- layer {i}{kind}\n  scf.if %gemm {{\n    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)\n  }}\n",
             f"  %layer_{i} = index.constant {attn_ordinal.get(i, gdn_ordinal.get(i)) if ordinal is None else ordinal} : index\n  %sliding_{i} = scalar.constant {1 if i in sliding else 0} : i32\n  %rope_{i} = scalar.constant {0 if i in nope else 1} : i32\n"]
        if HCW:   # hyper-connections: the attention mixer makes %h (and %h16) from the residual streams
            T[0] = hc_pre(i) + f"  // ---- layer {i}{kind}\n"
        if i not in MOE_LAYERS:
            T += [par("w_gate", "ffn_gate"), par("w_up", "ffn_up"), par("w_down", "ffn_down")]
        if not HCW:
            T += [par("ffn_norm", FFN_NORM, f"view<{H}xf32>")]
        if SINKS:
            T.append(par("sinks", "attn_sinks", f"view<{QH}xf32>"))
        if i in RECUR:
            T.append(gdn_layer(i, b, nm, sz, par))
        elif QKV_FUSED:
            T += [par("wqkv", "attn_qkv"), par("wo", "attn_output")]
        else:
            T += [par("wq", "attn_q"), par("wk", "attn_k"), par("wv", "attn_v"), par("wo", "attn_output")]
        if i in RECUR:
            pass
        elif GATE and not FUSED_Q:
            T.append(par("wg", "attn_gate"))
        if QK_NORM and i not in RECUR:
            T += [par("q_norm", "attn_q_norm", f"view<{D}xf32>"), par("k_norm", "attn_k_norm", f"view<{D}xf32>")]
        bias_par, bias_args, bias_types = rope_bias(b, i, "    ") if i not in RECUR else ("", "", "")
        T.append(bias_par)
        if POST_NORM:
            T += [par("post_attn", "post_attention_norm", f"view<{H}xf32>"), par("post_ffn", "post_ffw_norm", f"view<{H}xf32>")]
        if FUSED_Q and i not in RECUR:
            T.append("  " + lin(fmt_of(nm("attn_q")), "%h", "%s_h", f"%wq_{i}", sz("attn_q"), "%qg", "%nH", "%nQ2", H) + "\n")
            T.append("  kernel.launch @g_split_qgate[%t](%t, %qg, %q, %gate) : [index](index, buffer, buffer, buffer)\n")
        # same format and size: one dual-weight launch at 8/16 tokens (PAIR_PROJ)
        same = lambda a, b: fmt_of(nm(a)) == fmt_of(nm(b)) and sz(a) == sz(b)
        qg = GATE and not FUSED_Q and not HEAD_GATE and not QKV_FUSED and i not in RECUR and same("attn_q", "attn_gate") and PAIR_PROJ in ("1", "qg")
        if i in RECUR or FUSED_Q:
            pass
        elif QKV_FUSED:
            T.append("  " + lin(fmt_of(nm("attn_qkv")), "%h", "%s_h", f"%wqkv_{i}", sz("attn_qkv"), "%qkv", "%nH", "%nQKV", H) + "\n")
            T.append("  kernel.launch @g_split_qkv[%t](%t, %qkv, %q, %k, %v) : [index](index, buffer, buffer, buffer, buffer)\n")
        elif qg:
            T.append("  " + lin2(fmt_of(nm("attn_q")), "%h", "%s_h", f"%wq_{i}", f"%wg_{i}", sz("attn_q"), "%q", "%gate", "%nH", "%nQ", H) + "\n")
        else:
            T.append("  " + lin(fmt_of(nm("attn_q")), "%h", "%s_h", f"%wq_{i}", sz("attn_q"), "%q", "%nH", nq, H) + "\n")
        if i in RECUR or QKV_FUSED:
          pass
        elif same("attn_k", "attn_v") and PAIR_PROJ in ("1", "kv"):
          T.append("  " + lin2(fmt_of(nm("attn_k")), "%h", "%s_h", f"%wk_{i}", f"%wv_{i}", sz("attn_k"), "%k", "%v", "%nH", "%nKV", H) + "\n")
        else:
          T.append("  " + lin(fmt_of(nm("attn_k")), "%h", "%s_h", f"%wk_{i}", sz("attn_k"), "%k", "%nH", "%nKV", H) + "\n")
          T.append("  " + lin(fmt_of(nm("attn_v")), "%h", "%s_h", f"%wv_{i}", sz("attn_v"), "%v", "%nH", "%nKV", H) + "\n")
        if HEAD_GATE and i not in RECUR:   # one logit per query head (n = QH: always the matvec kernels)
            T.append("  " + lin_mv(fmt_of(nm("attn_gate")), "%h", f"%wg_{i}", sz("attn_gate"), "%gh", nqh, H) + "\n")
            T.append("  kernel.launch @g_gate_heads[%t](%t, %gh, %gate) : [index](index, buffer, buffer)\n")
        elif GATE and not FUSED_Q and i not in RECUR and not qg:
            T.append("  " + lin(fmt_of(nm("attn_gate")), "%h", "%s_h", f"%wg_{i}", sz("attn_gate"), "%gate", "%nH", "%nQ", H) + "\n")
        qn, kn = (f"%q_norm_{i}", f"%k_norm_{i}") if QK_NORM else ("%no_norm", "%no_norm")
        gate, gty = (f"%sinks_{i}", f"view<{QH}xf32>") if SINKS else (gate0, "buffer")
        nty = f"view<{D}xf32>" if QK_NORM else "buffer"
        if i not in RECUR:
          rope_k = "g_qk_rope_store_swa" if SWA_ROPE and i in sliding else "g_qk_rope_store"
          T.append(f"""  kernel.launch @{rope_k}[%t](%t, %layer_{i}, %rope_{i}, %context, %pool, %q, %k, %v, {qn}, {kn}, %info, %origins, %arena{", %metadata, %tokens" if MROPE else ""}{bias_args}) : [index](index, index, i32, index, index, buffer, buffer, buffer, {nty}, {nty}, buffer, buffer, buffer{", buffer, buffer" if MROPE else ""}{bias_types})
  scf.if %gemm {{
    kernel.launch @g_attention_flash2[%t](%t, %layer_{i}, %sliding_{i}, %context, %pool, %q, {gate}, %info, %flash_tiles, %origins, %arena, %o) : [index](index, index, i32, index, index, buffer, {gty}, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g16_attention_split_listed[%fallback_count](%t, %fallback_list, %layer_{i}, %sliding_{i}, %context, %pool, %q, %info, %origins, %arena, %pacc, %pml) : [buffer](index, buffer, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g16_attention_combine_listed[%fallback_count](%t, %fallback_list, %sliding_{i}, %info, %pacc, %pml, {gate}, %o) : [buffer](index, buffer, i32, buffer, buffer, buffer, {gty}, buffer)
  }} else {{
    kernel.launch @g_attention_split[%t](%t, %layer_{i}, %sliding_{i}, %context, %pool, %q, %info, %origins, %arena, %pacc, %pml) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g_attention_combine[%t](%t, %sliding_{i}, %info, %pacc, %pml, {gate}, %o) : [index](index, i32, buffer, buffer, buffer, {gty}, buffer)
  }}
  scf.if %gemm {{
    kernel.launch @g_row_scale_f16[%t](%t, {nq}, %o, %s_o, %o16) : [index](index, index, buffer, buffer, buffer)
  }}
""")

        if i in QSA_SLOT or (i >= L and QSA_MTP):
            T[-1] = qsa_layer(i, T[-1], gate)
        if i not in RECUR:
          T.append("  " + lin(fmt_of(nm("attn_output")), "%o", "%s_o", f"%wo_{i}", sz("attn_output"), "%y", nq, "%nH", qd) + "\n")
          if OUT_BIAS:   # attention output projection bias (gpt-oss attn_output.bias)
            T.append(f'  %bo_{i} = command.parameter %weights, "{b}attn_output.bias" : view<{H}xf32>\n'
                     f"  kernel.launch @g_bias_add[%t](%t, %nH, %y, %bo_{i}) : [index](index, index, buffer, view<{H}xf32>)\n")
        if HCW:   # the attention output joins the streams (inject of the attention mixer, %injA) in the FFN mixer's pre kernel
            T.append(HCW.block(i, "ffn", ("post", "%injA", "%injB"), lin, f32=i >= L))
        else:
            pa = f"%post_attn_{i}" if POST_NORM else f"%ffn_norm_{i}"
            T.append(f"  kernel.launch @g_post_add_norm[%t](%t, %y, {pa}, %x, %ffn_norm_{i}, %h) : [index](index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, buffer)\n")
            T.append(f"  scf.if %gemm {{\n    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)\n  }}\n")
        if i in MOE_LAYERS:
          T.append(moe_layer(i, b, nm, sz, par))
        else:
          fg, fu = fmt_of(nm("ffn_gate")), fmt_of(nm("ffn_up"))
          if fg == fu:
              T.append("  " + lin(fg, "%h", "%s_h", (f"%w_gate_{i}", f"%w_up_{i}"), sz("ffn_gate"), "%f", "%nH", nff(i), H, mode="swiglu") + "\n")
          else:   # gate and up in different formats (unsloth UD mixes): two projections, then silu(gate) * up
              mixed = (M256_MIXED and GEMM_M256 and {fg, fu} <= M256_MIXED_FMTS and int(NVAL.get(nff(i), 0) or 0) % 64 == 0
                       and int(NVAL.get(nff(i), 0) or 0) > 0)
              if mixed:
                  MIXED_PAIRS.add((fg, fu))
                  T.append(f"""  scf.if %huge {{
    kernel.launch @g_gemm_{fg}_{fu}_swiglu_m256_f16o[%t, {nff(i)}](%t, %nH, {nff(i)}, %h16, %s_h, %w_gate_{i}, %w_up_{i}, %f16, %s_f) : [index, index](index, index, index, buffer, buffer, view<{sz("ffn_gate")}xi8>, view<{sz("ffn_up")}xi8>, buffer, buffer)
  }} else {{
""")
              T.append("  " + lin(fg, "%h", "%s_h", f"%w_gate_{i}", sz("ffn_gate"), "%f", "%nH", nff(i), H) + "\n")
              T.append("  " + lin(fu, "%h", "%s_h", f"%w_up_{i}", sz("ffn_up"), "%fu", "%nH", nff(i), H) + "\n")
              T.append(f"  kernel.launch @g_silu_mul[%t](%t, {nff(i)}, %f, %fu) : [index](index, index, buffer, buffer)\n")
          T.append(f"  scf.if %gemm {{\n    kernel.launch @g_row_scale_f16[%t](%t, {nff(i)}, %f, %s_f, %f16) : [index](index, index, buffer, buffer, buffer)\n  }}\n")
          if fg != fu and mixed:
              T.append("  }\n")
          T.append("  " + lin(fmt_of(nm("ffn_down")), "%f", "%s_f", f"%w_down_{i}", sz("ffn_down"), "%y", nff(i), "%nH", FFL[i]) + "\n")
        pf = f"%post_ffn_{i}" if POST_NORM else f"%ffn_norm_{i}"
        if HCW:   # the FFN output joins the streams in the next mixer (%y, inject %injB)
            pass
        elif last_norm:
            nn = last_norm
        elif i == L - 1:
            nn = "%output_norm"
        else:
            T.append(f'  %next_norm_{i} = command.parameter %weights, "blk.{i + 1}.attn_norm.weight" : view<{H}xf32>\n')
            nn = f"%next_norm_{i}"
        if not HCW:
            T.append(f"  kernel.launch @g_post_add_norm[%t](%t, %y, {pf}, %x, {nn}, %h) : [index](index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, buffer)\n")
        text = "".join(T).replace("\n    %", "\n  %").replace("\n      ", "\n    ")
        if LH[i] != QH:   # this layer's attention kernels: the variants for its head count
            import re
            text = re.sub(NARROW_KERNELS, rf"@\1_h{LH[i]}[", text)
        return text

    MODEL_PARTS.update(layer_text=layer_text, prologue="".join(L_[:-1]), attn_ordinal=attn_ordinal)  # [-1]: token info + embed
    if PLE_NG:   # the n-gram history commit skips speculative spans; after acceptance it re-runs over the accepted rows (%replay).
        # Its inputs (%tokens, %ple_gvn_i) are the verify pass's own and nothing later overwrites them: no capture buffers.
        MODEL_PARTS.setdefault("replay", []).append(
            {"name": "ple", "match": "  kernel.launch @g_ple_commit[%spans]", "buffers": [],
             "replay": lambda k: (f"  kernel.launch @g_ple_commit[%spans](%t, %spans, %replay, %origins, %arena, %tokens, %ple_gvn_{sorted(PLE_NG['layers'])[k]})"
                                  " : [index](index, index, buffer, buffer, buffer, buffer, buffer)\n")})
    for i in range(L):
        L_.append(layer_text(i))
    L_.append((HCW.head_mixer(lin) if HCW else "") + f"""
  %head = command.parameter %weights, "{head_name}" : view<{hsize}xi8>
  %one_span = index.cmp eq, %spans, %c1 : index
  scf.if %one_span {{
    kernel.launch @g_head_mv[%spans](%spans, %t, %metadata, %h, %head, %partials, %logits) : [index](index, index, buffer, buffer, view<{hsize}xi8>, buffer, buffer)
  }} else {{
    kernel.launch @g_head_mv_t4[%spans](%spans, %t, %metadata, %h, %head, %partials, %logits) : [index](index, index, buffer, buffer, view<{hsize}xi8>, buffer, buffer)
  }}
  kernel.launch @g_head_select[%spans](%spans, %metadata, %partials, %logits, %outputs) : [index](index, buffer, buffer, buffer, buffer)
{LOGITS_TAIL}  command.return
}}
""")
    return "".join(L_), head_fmt


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.environ.get("LLM_OUT") or os.path.join(here, "out")
    os.makedirs(out_dir, exist_ok=True)
    program, head_fmt = model()  # first: records the mv / GEMM variants it launches
    TRUNK_Q8 = bool(USED_MVQ or USED_MOEQ)   # the trunk (verified path) has int8-activation matvecs; MTP_BLOCK_PREP / the bf16 proposal head add them to the MTP programs alone
    program = deepstack_wiring(program) if DEEPSTACK else program
    program = last_out_select_program(program) if LAST_OUT else program
    spec_kernels = ""
    MTP_ONLY_Q8 = False
    if gen_draft.enabled():   # before the kernel list is emitted: these programs record mv / GEMM variants too
        head_name = "output.weight" if "output.weight" in TENS else "token_embd.weight"
        gfacts = dict(H=H, HG=HG, EPS=EPS, D=D, KD=KVH * D, QK_NORM=QK_NORM, VISION=bool(VISION), MROPE=bool(MROPE),
                      GDN=GDN, NG=len(RECUR), gdn_layers=[(i, n) for n, i in enumerate(sorted(RECUR))],
                      head_name=head_name, head_size=tensor_bytes(head_name), esize=tensor_bytes("token_embd.weight"),
                      prologue=MODEL_PARTS.get("prologue"), layer_text=MODEL_PARTS.get("layer_text"), lin=lin, lin2=lin2, pair_kv=PAIR_PROJ in ("1", "kv"),
                      fmt=fmt_of, size=tensor_bytes, mtp_layer=MTP_LAYER, replay=MODEL_PARTS.get("replay", []), rope_bias=rope_bias,
                      hc=HCW, hc_x_alloca=X_HC_ALLOCA, qsa=(QGEO, gen_qsa, 2 * len(CFG["mtp"]["layers"])) if QSA_MTP else None)
        # PROPOSE_HEAD_ROWS=N (MTP and DFlash proposals, Q6_K head): the proposals' head pass reads a load-time Q4_0 copy of the head's
        # rows [0, N) plus the added tokens' rows (a reduced draft vocabulary, prep_weights.subset_entry); verification keeps the head
        PROWS = int(os.environ.get("PROPOSE_HEAD_ROWS", "0") or 0)
        if PROWS > 0 and os.environ.get("PROPOSE_HEAD_PIECES") == "1" and PROWS >= V:
            PROWS = V   # every row: the full head as a Q4_0 copy (rows past the vocabulary mean all of it)
        HPREP, PHEAD_ROWS = {}, None
        if PROWS > 0 and gen_draft.DRAFT["kind"] in ("mtp", "dflash") and (gen_draft.DRAFT["kind"] == "dflash" or MTP_LAYER is not None):
            import prep_weights
            PSRC = {"bf16": "bf16r", "f16": "f16r"}.get(src_fmt(head_name), src_fmt(head_name))   # bf16r / f16r: BF16 / F16 rows re-encoded
            assert PSRC in prep_weights.SRC_SUPER and ACT_Q8 and H % 32 == 0, \
                f"PROPOSE_HEAD_ROWS needs a Q6_K or BF16 head with int8 activations (head {src_fmt(head_name)}, ACT_Q8={ACT_Q8})"
            PBASE = base_vocab() or V
            PDST = "q6_k" if os.environ.get("PROPOSE_HEAD", "q4_0") == "q6_k" and PSRC == "q6_k" else "q4_0"   # q6_k: the rows kept as they are (no re-rounding)
            HPREP = {TENS[head_name].get("hf", head_name): prep_weights.subset_entry(PSRC, PDST, PROWS, PBASE, V, H)}
            HKEY = TENS[head_name].get("hf", head_name)
            PHEAD_ROWS = prep_weights.subset_rows(PROWS, PBASE, V)
            _hpol = HPREP
            if os.environ.get("PROPOSE_HEAD_PIECES") == "1":   # choice draft.propose.head_pieces: the copy as HEAD_PIECE_ROWS-row prepared tensors
                assert PSRC == "bf16r", "PROPOSE_HEAD_PIECES: a BF16 (safetensors) head"
                _hpol, _sizes = prep_weights.piece_entries(PDST, HKEY, PROWS, PBASE, V, H, HEAD_PIECE_ROWS, HKEY + "#p")
                HEAD_PIECES.append(("%w_phead", HKEY, HKEY + "#p", _sizes, PDST, "_p40", PHEAD_ROWS[2]))
                # The pieces' keys are not checkpoint tensors, so the main weight policy prepares them (one load-time preparation plan; a
                # separate head_weights.loom plan made the first load of a fresh R9700 VM fail, RESOURCE_EXHAUSTED); build_draft binds the
                # proposals' head root with it.
                PHEAD_MAIN.update(_hpol)
                open(os.path.join(out_dir, "phead_main"), "w").write("")
            if not PHEAD_MAIN:
                open(os.path.join(out_dir, "head_weights.loom"), "w", newline="\n").write(prep_weights.policy(_hpol, "the proposal head"))
            gfacts["phead"] = prep_weights.dst_bytes(PDST, HPREP[HKEY][2])
            if PHEAD_ROWS[2] < V:
                gfacts["phead_rows"] = (PHEAD_ROWS[2], PHEAD_ROWS[0], PHEAD_ROWS[1] - PHEAD_ROWS[0])
        if gen_draft.DRAFT["kind"] == "dflash":
            import gen_dflash
            dcfg = gen_dflash.config(gen_draft.DRAFT["gguf"])
            assert dcfg["hidden"] == H, f"drafter hidden {dcfg['hidden']} != target {H}"
            # BF16/F16 drafter matrices are converted to Q8_0 at load (gen_dflash.prep_*, DRAFTER_PREP=0 keeps them)
            import prep_weights
            DPREP = gen_dflash.prep_tensors(dcfg["tensors"])
            DT = dcfg["tensors"] = gen_dflash.apply_prep(dcfg["tensors"], DPREP)
            if DPREP:
                open(os.path.join(out_dir, "draft_weights.loom"), "w", newline="\n").write(prep_weights.policy(DPREP, "the drafter"))
            # The proposals' head pass reads a load-time Q4_0 copy of the target's head (PROPOSE_HEAD=off: the head)
            if not HPREP and os.environ.get("PROPOSE_HEAD", "q4_0") == "q4_0" and fmt_of(head_name) in prep_weights.SRC and ACT_Q8 and H % 32 == 0:
                HPREP = {head_name: (fmt_of(head_name), "q4_0", V * H // 32)}
                open(os.path.join(out_dir, "head_weights.loom"), "w", newline="\n").write(prep_weights.policy(HPREP, "the proposal head"))
                gfacts["phead"] = prep_weights.dst_bytes("q4_0", V * H // 32)
            def dsize(name):
                t = DT[name]
                n = 1
                for d in t["shape"]:
                    n *= d
                return n * 4 if t["type"] == "f32" else n // SB[t["type"]] * FMT[t["type"]]
            gfacts.update(dflash=dcfg, dflash_taps=[t - 1 for t in dcfg["target_layers"]], L=L, CHUNKS=CHUNKS, V=V,
                          allreduce=allreduce, ALLRED_SETUP=ALLRED_SETUP,
                          row_bytes=row_bytes, FMT=FMT, SB=SB, dfmt=lambda n: DT[n]["type"], dsize=dsize,
                          EFMT=EFMT, embed_plain=not EMBED_NORM and not _ES)
        if gen_draft.DRAFT["kind"] == "assist":
            import gen_assist
            acfg = gen_assist.config(gen_draft.DRAFT["gguf"])
            assert acfg["H"] == H and acfg["vocab"] == V, f"assistant out {acfg['H']} / vocab {acfg['vocab']} != target {H} / {V}"
            AT = acfg["tensors"]
            # ASSIST_HEAD_Q4=1 / ASSIST_HEAD_Q5=1 (with ASSIST_HEAD_ARGMAX): the assistant's Q8_0 head (token_embd.weight, V x 256) is converted to Q4_0 / Q5_0 at
            # load (draft_weights.loom on the assistant's root, prep_weights.py) and the proposals' head kernel reads that copy.
            # Proposals only feed verification, so the rounding changes which drafts are accepted, never the output.
            _apf = "q4_0" if os.environ.get("ASSIST_HEAD_Q4", "0") == "1" else "q5_0" if os.environ.get("ASSIST_HEAD_Q5", "0") == "1" else None
            assert not (os.environ.get("ASSIST_HEAD_Q4", "0") == "1" and os.environ.get("ASSIST_HEAD_Q5", "0") == "1"), "ASSIST_HEAD_Q4 and ASSIST_HEAD_Q5 are exclusive"
            if (_apf and os.environ.get("ASSIST_HEAD_ARGMAX", "0") == "1" and ACT_Q8
                    and AT["token_embd.weight"]["type"] == "q8_0" and acfg["E"] == 256 and V % 128 == 0):
                import prep_weights
                _ape = {"token_embd.weight": ("q8_0", _apf, V * 256 // 32)}
                open(os.path.join(out_dir, "draft_weights.loom"), "w", newline="\n").write(prep_weights.policy(_ape, "the assistant's head"))
                AT["token_embd.weight"] = dict(AT["token_embd.weight"], type=_apf, source="q8_0")
                gfacts["assist_prep"] = _ape
            def asize(name):
                t = AT[name]
                n = 1
                for d in t["shape"]:
                    n *= d
                return n * 4 if t["type"] == "f32" else n // SB[t["type"]] * FMT[t["type"]]
            gfacts.update(assist=acfg, QH=QH, KVH=KVH, KVH_G=CFG.get("kv_heads_global") or KVH, V=V, EFMT=EFMT, row_bytes=row_bytes, FMT=FMT, SB=SB,
                          afmt=lambda n: AT[n]["type"], asize=asize,
                          assist_attention=gen_assist.target_attention(program, L, L - 2, L - 1))
        spec = [gen_draft.advance_program(program, gfacts), gen_draft.verify_program(program, gfacts)]
        if MTP_LAYER is not None:
            spec.append(gen_draft.mtp_programs(gfacts))
        if gen_draft.DRAFT["kind"] == "dflash":
            spec.append(gen_dflash.programs(gfacts))
        if gen_draft.DRAFT["kind"] == "ngram":
            import gen_ngram
            spec.append(gen_ngram.programs(gfacts))
        if gen_draft.DRAFT["kind"] == "assist":
            spec.append(gen_assist.programs(gfacts))
        # 5-63-token epochs (depth > 3, or several drafting streams) take the f16 WMMA GEMM: one weight pass per step
        # (4 drafting streams at depth 3: 69 vs 146 ms per epoch on Bolt-E4B), at the price of rare near-tie flips vs
        # 1-token decode. SPEC_EXACT=1 keeps the 4-token matvec (decode's rounding) at every width instead.
        # ACT_Q8: the int8 matvec streams weights once per 16 tokens, so the GEMM takes over later (SPEC_MM_FROM).
        MTP_ONLY_Q8 = bool(MBLK_PREP or (PHEAD_ROWS and src_fmt(head_name) == "bf16")) and not TRUNK_Q8
        mm_from = int(os.environ.get("SPEC_MM_FROM", "17" if USED_MVQ and not MTP_ONLY_Q8 else "5"))
        program = "\n".join(spec) if os.environ.get("SPEC_EXACT") == "1" else gen_draft.small_gemm("\n".join(spec), mm_from)
        # The drafter's catch-up (warm) program only feeds proposals, never the output, so it takes the GEMM from
        # DRAFT_MM_FROM tokens (4 drafting streams commit ~10 tokens per step: DFlash's 33280-wide fc on the f32 4-token
        # matvec re-read its weights per 4 tokens; Muse-Glimmer c4 epoch 161.5 -> 157.6 ms). Proposals keep the int8
        # matvec (the GEMM from 5 there: 161.5 -> 173.4 ms).
        import re as _re
        _wm = _re.search(r"command\.def public @llm_\w+_warm\(\).*?\n\}\n", program, _re.S)
        if _wm and "%c5_mm = index.constant" in _wm.group(0):
            program = program[:_wm.start()] + _re.sub(r"%c5_mm = index\.constant \d+ : index", "%c5_mm = index.constant "
                      + os.environ.get("DRAFT_MM_FROM", "5") + " : index", _wm.group(0), count=1) + program[_wm.end():]
        spec_kernels = gen_draft.kernels(gfacts)
        if gen_draft.DRAFT["kind"] == "mtp" and "phead" in gfacts:
            spec_kernels += prep_weights.library({e[:2] for e in HPREP.values()})
        if PHEAD_ROWS and PHEAD_ROWS[2] < V:   # a reduced vocabulary: its own select (row -> token id)
            spec_kernels += head_select_propose(PHEAD_ROWS[2], PHEAD_ROWS[0], PHEAD_ROWS[1])
        if gen_draft.DRAFT["kind"] == "dflash":
            spec_kernels += gen_dflash.kernels(gfacts) + prep_weights.library({e[:2] for e in list(DPREP.values()) + list(HPREP.values())})
        if gen_draft.DRAFT["kind"] == "ngram":
            spec_kernels += gen_ngram.kernels(gfacts)
        if gen_draft.DRAFT["kind"] == "assist":
            spec_kernels += gen_draft.mtp_kernels(gfacts) + gen_assist.kernels(gfacts)
            if "assist_prep" in gfacts:
                spec_kernels += prep_weights.library({e[:2] for e in gfacts["assist_prep"].values()})
    if any(t["type"] == "q5_0" for t in TENS.values()) or (gen_draft.enabled() and "assist_prep" in gfacts
                                                          and any(e[1] == "q5_0" for e in gfacts["assist_prep"].values())):
        COMMON += Q5_0
    if any(t["type"] == "mxfp4" for t in TENS.values()):
        COMMON += MXFP4
    if any(t["type"] in SPLIT for t in TENS.values()):
        COMMON += MXFP4S
    if (CFG.get("source") or {}).get("kind") == "safetensors" and any(t["type"] == "bf16" for t in TENS.values()) and "func.def inline @g_bf16_values" not in COMMON:   # bf16 embedding / head / MTP block (safetensors)
        COMMON += BF16_VALUES
    # A head without int8 activations (BF16 safetensors with a reduced-vocabulary proposal copy, or an F16/BF16 GGUF head with
    # the DFlash proposals' Q4_0 copy): only the proposals run the int8 head (over the Q4_0 copy);
    # the verified head keeps its f32-activation kernels.
    PH_ONLY = bool(spec_kernels and "phead" in gfacts and head_fmt not in IQ_FMTS)
    if "mxfp4s" in IQ_FMTS and any(t["type"] in SPLIT for t in TENS.values()):   # choice decode.mxfp4s.act_q8
        from gen_mxfp4s import mxfp4s_icodes as _mx_icodes
        COMMON += _mx_icodes()
    if HCW:
        program = hc_llm.mm_cond(program)
    if USED_MVQ or USED_MOEQ or PH_ONLY:   # ACT_Q8: int8-activation matvecs, their weight-code helpers and g_quant_q8
        if ({f for f, *_ in USED_MVQ} | {head_fmt}) & {"iq4_xs", "iq4_nl"}:   # choice decode.iq4.act_q8 (trunk matvecs or an IQ4 head)
            COMMON += IQ4_ICODES
        COMMON += ICODES + "".join(mv(fmt, K, R=R, TG=TG, swiglu=sw == 1, pair=sw == 2, suffix=f"_r{R}" if R != 16 else "", iq=True)
                                   for fmt, K, sw, R, TG in sorted(USED_MVQ))
        program = (quant_wiring_mtp_only(program) if MTP_ONLY_Q8 else
                   quant_wiring_per_program(program) if os.environ.get("ACT_Q8_PER_PROGRAM", "0") == "1" else quant_wiring(program))
        if head_fmt in IQ_FMTS:
            COMMON += "".join(head_mv(tg, head_fmt, iq=True) for tg in (1, 4, 8, 16))
            program = head_wiring(program)
        if spec_kernels and "phead" in gfacts and (head_fmt in IQ_FMTS or PH_ONLY):   # the proposals' head: the Q4_0 copy's variants
            _rows = PHEAD_ROWS[2] if PHEAD_ROWS else V   # a reduced draft vocabulary has fewer rows
            _V, _CH = V, CHUNKS
            V, CHUNKS = _rows, (_rows + 127) // 128
            _pf, _ps = ("q6_k", "_pq6") if PHEAD_ROWS and HPREP[HKEY][1] == "q6_k" else ("q4_0", "_p40")
            COMMON += "".join(head_mv(tg, _pf, iq=True, suffix=_ps) for tg in (1, 4, 8, 16))
            import gen_phead_rescore   # choice draft.propose.rescore (PROPOSE_RESCORE): Q4_0 screen + exact Q6_K re-score of its best chunks
            _rsc = gen_phead_rescore.rescore_chunks()
            if _rsc:
                assert _ps == "_p40" and PHEAD_ROWS and gen_draft.DRAFT["kind"] == "mtp" and fmt_of(head_name) == "q6_k", \
                    "PROPOSE_RESCORE: MTP proposals over a Q4_0 row-subset copy (PROPOSE_HEAD=q4_0, PROPOSE_HEAD_ROWS) of a Q6_K head"
                _rs_q6 = head_mv(1, "q6_k", iq=True, suffix="_pq6")
            V, CHUNKS = _V, _CH
            _pm = _re.search(r"command\.def public @llm_" + gen_draft.DRAFT["kind"] + r"_propose\(\).*?\n\}\n", program, _re.S)
            _pt = head_wiring(_pm.group(0)) if PH_ONLY else _pm.group(0)
            _pt = _re.sub(r"@(g_head_mv\w*_q8)\[", r"@\1" + _ps + "[", _pt)
            if PHEAD_ROWS and PHEAD_ROWS[2] < V:
                _pt = _pt.replace("@g_head_select[", "@g_head_select_p[")
            program = program[:_pm.start()] + _pt + program[_pm.end():]
            if _rsc:
                program, _rs_k = gen_phead_rescore.rewrite(program, spec_kernels, _rs_q6, _rsc, PHEAD_ROWS[2], PHEAD_ROWS[0],
                                                           PHEAD_ROWS[1] - PHEAD_ROWS[0], tensor_bytes(head_name))
                COMMON += _rs_k
    if os.environ.get("ROW_SCALE_LIVE", "1") != "0":   # after quant_wiring (it matches g_row_scale_f16); =0 A/B it off
        program = live_row_scale(program)
        COMMON += ROW_SCALE_LIVE
    if os.environ.get("POST_ADD_ROW_SCALE", "1") != "0":   # after live_row_scale; =0 A/B it off
        program, _fused = fuse_post_add_row_scale(program)
        COMMON += _fused
    from gen_mxfp4s import f8_enabled as _f8_on2
    if os.environ.get("SILU_MUL_RS", "1") == "1" and not GELU and not _f8_on2():   # f8: its swiglu-triple matcher needs g_silu_mul_lv   # after live_row_scale; the 17 mixed-format FFNs of Qwen3.8-27B
        program, _fused = fuse_silu_mul_row_scale(program)
        COMMON += _fused
    if os.environ.get("GDN_NORM_RS", "1") == "1" and RECUR:
        program, _fused = fuse_gdn_norm_row_scale(program)
        COMMON += _fused
    assert not (RES_SCALE and os.environ.get("VERIFY_FUSE", "") in ("swq", "swqn", "full")), "residual_scale: the fused verify layers (gen_pstep) add the branch unscaled"
    if os.environ.get("VERIFY_FUSE", "") in ("swq", "swqn", "full") and spec_kernels and USED_MVQ:   # choice decode.verify.fuse (gen_pstep.py): fused layers for 2-4 token epochs
        import gen_pstep
        def _pz_src(name):
            f, k, r = re.match(r"g_mv_(\w+?)_k(\d+)_t4_q8_r(\d+)$", name).groups()
            return mv(f, int(k), R=int(r), TG=4, suffix=f"_r{r}" if int(r) != 16 else "", iq=True)
        program, _pk = gen_pstep.fuse_verify(program, _pz_src, EPS, H, G=int(os.environ.get("MV_PERSIST", "0") or 0),
                                             n_of=lambda vt, k: int(re.search(r"\d+", vt).group(0)) * 2 // k, mode="swq" if os.environ["VERIFY_FUSE"] == "swqn" else os.environ["VERIFY_FUSE"],
                                             norm_src=_re.search(r'^kernel\.def export\("g_post_add_norm"\)(?:.|\n)*?^\}\n', NORMS, _re.M).group(0) if os.environ["VERIFY_FUSE"] == "swqn" else None)
        COMMON += "".join(_pk[n] for n in sorted(_pk))
    if any(f == "f32" for f, *_ in USED_MV | USED_MV_R) or "f32" in USED_GEMM:
        COMMON += F32_VALUES
    if any(f == "f16" for f, *_ in USED_MV | USED_MV_R) or "f16" in USED_GEMM:
        COMMON += F16_VALUES
    if (any(f == "bf16" for f, *_ in USED_MV | USED_MV_R) or "bf16" in USED_GEMM) and "@g_bf16_values(" not in COMMON:
        COMMON += BF16_VALUES
    if {f for f, *_ in USED_MV | USED_MV_R} & LOWBIT or set(USED_GEMM) & LOWBIT or any(t["type"] in LOWBIT for t in TENS.values()):
        COMMON += "\n" + open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant_values.loom")).read()
    parts = [f"// Generated by gen_llm.py from {os.path.basename(os.environ.get('LLM_CONFIG') or sys.argv[1])}.\n", COMMON.replace("%c8_q6", "%c8q6").replace(
        "  %c64 = index.constant 64 : index\n  %qh_base", "  %c64 = index.constant 64 : index\n  %c8q6 = index.constant 8 : index\n  %qh_base")]
    for TG in (1, 4):
        for fmt, K, sw in sorted((f, k, w) for f, k, w, t in USED_MV if t == TG):
            parts.append(mv(fmt, K, TG=TG, swiglu=sw))
    for fmt, K, sw, R, TG in sorted(USED_MV_R):
        parts.append(mv(fmt, K, R=R, TG=TG, swiglu=sw, suffix=f"_r{R}"))
    parts += [NORMS, ROW_SCALE, qk_rope(), attention().replace("%not_uniform = scalar.xori %uniform, %true : i1", "%not_uniform = scalar.ori %uniform, %true : i1") if NO_FLASH else attention(),
              head(), head_mv(1, head_fmt), head_mv(4, head_fmt)] + ([head_topk()] if topk_parallel() else []) + [penalty_kernels()]
    if FUSED_Q:
        parts.append(split_qgate(QH, D))
    if SWA_ROPE:
        parts.append(qk_rope_swa())
    if QKV_FUSED:
        parts.append(split_qkv())
    if HEAD_GATE:
        parts.append(gate_heads())
    for h in NARROW:
        parts.append(with_heads(h, lambda: "".join(qk_rope_swa() if swa and SWA_ROPE else qk_rope() for hh, swa in sorted(NARROW_ROPE) if hh == h)
                                + attention()[:-len(FALLBACK)] + (gate_heads() if HEAD_GATE else "")))
    if RECUR:
        parts.append(gdn_kernels(CFG, EPS))
    if QSA:   # both qsa_attend_tiles twins where the program is dual-target (dual_target.py picks one per device)
        from gen_gemm_rdna4 import enabled as _r4_q
        parts.append(gen_qsa.kernels(QGEO, archs=("rdna3", "rdna4") if _r4_q() else ("rdna3",)))
    if HCW and MOE and os.environ.get("MOE_HC_CMB", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice moe.prefill.hc_combine
        program, _ncmb = moe_hc_combine(program)
        HCW.geo["moe_used"] = MOE["used"]
        print("moe combine folded into the HC post:", _ncmb)
    if HCW and os.environ.get("HC_POST_TOK", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice prefill.hc.post_tok
        _npt = 0
        for _o, _n in (("@g_hc_pp_post_inv_live_x16[", "@g_hc_pt_post_inv_live_x16["),
                       ("@g_hc_pp_post_cmb_inv_live_x16[", "@g_hc_pt_post_cmb_inv_live_x16[")):
            _npt += program.count(_o); program = program.replace(_o, _n)
        print("hc post per token:", _npt)
    if HCW and os.environ.get("HC_POST_SKIP", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice prefill.hc.post_skip
        _nsk = 0   # prefill (@llm_advance) only: verify and decode keep their kernels
        _a = program.index("command.def public @llm_advance("); _b = program.find("\ncommand.def ", _a + 1); _b = len(program) if _b < 0 else _b
        _adv = program[_a:_b]
        for _k in ("g_hc_pp_post_inv_live", "g_hc_pp_post_cmb_inv_live", "g_hc_pt_post_inv_live", "g_hc_pt_post_cmb_inv_live",
                   "g_hc_pp_post_h16_live", "g_hc_pp_post_h16_live_kt", "g_hc_pp_post_cmb_h16_live", "g_hc_pp_post_cmb_h16_live_kt"):
            _nsk += _adv.count(f"@{_k}_x16["); _adv = _adv.replace(f"@{_k}_x16[", f"@{_k}_dsk_x16[")
        program = program[:_a] + _adv + program[_b:]
        print("hc post dead-row skip:", _nsk)
    if HCW:   # hyper-connection mixers, the fused prefill GEMMs, the n-gram embedding (hc_llm.py, gen_hc*.py, gen_ple.py)
        from gen_gemm_rdna4 import enabled as _r4_on
        parts.append(HCW.kernels(program, _r4_on()))
        if PLE_NG:
            import gen_ple
            _pgeo = gen_ple.geometry(CFG, arena_base=GDN["ple_base"])
            if HCW.geo.get("x16_pad"):   # prefill.hc.rebuild: the f16 residual's padded rows (hc_llm, gen_hc.x16_stride)
                _pgeo["x16_pad"] = HCW.geo["x16_pad"]
            if PLE_NG.get("stream"):   # the per-epoch request stage the controller runs before the target stage (build.py patches the controller)
                assert gen_draft.enabled(), "a streamed n-gram embedding table needs the drafted controller (the residual allocation holds the row cache)"
                program += "\n" + gen_ple.stream_commands(_pgeo)["llm_ple_requests"].replace(" target(@device)", "", 1)   # dual_target.py adds the target
            parts += [gen_ple.emit(n, _pgeo, "r9700" if PLE_NG.get("stream") else "strix") for n in sorted(set(re.findall(r"@(g_ple_\w+)\[", program)))]
            if "func.def inline @g_gdn_publish(" not in "".join(parts):
                from gen_gdn import SLOT as _gslot
                parts.append(_gslot[_gslot.index("// Whether span `span` publishes"):_gslot.index("// Span `span` of the epoch")])
    if LOGITS:   # opt-in logits readback (the tail of @llm_advance launches it under the card config llm.logits)
        parts.append(logits_export())
    if spec_kernels:
        parts.append(spec_kernels)
    if MIXED_FFN:   # GEGLU: gelu(gate) * up, on 4-value groups (bounds provable without the launch: kernel-testable)
        parts.append(gelu_vectors(geglu_mul()) if GELU else SILU_MUL)
    if OUT_BIAS:
        parts.append(BIAS_ADD)
    if MOE:
        import importlib.util
        _spec = importlib.util.spec_from_file_location("gen_gemm_mod", os.path.join(here, "gen_gemm.py"))
        _gg = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_gg)
        parts.append(moe_kernels(ROW_SCALE, _gg.gemm))
    _ug = {f: set(m) for f, m in USED_GEMM.items()}
    _acc256 = []
    if resid_epi_on():   # the output GEMMs' accumulate kernels (256 rows only unless acc was already in use)
        for f, m in _ug.items():
            if "store" in m and "acc" not in m and f not in GEMM_HELPER:
                m.add("acc"); _acc256.append(f)
    env = dict(os.environ, GEMM_FORMATS=",".join(f"{f}:{'+'.join(sorted(m))}" for f, m in sorted(_ug.items())))
    if _acc256:
        env["GEMM_ACC_M256_ONLY"] = ",".join(sorted(_acc256))
    if qg_split_on():
        env["GEMM_QGS_FMTS"] = ",".join(sorted({fmt_of(f"blk.{i}.attn_q.weight") for i in range(L) if f"blk.{i}.attn_q.weight" in TENS}))
        env["GEMM_QGS_D"] = str(D)
    if MIXED_PAIRS:   # gen_gemm.py emits the mixed-format f16-output swiglu m256 kernels (choice prefill.gemm.m256_mixed)
        env["GEMM_M256_MIXED"] = ",".join(f"{a}:{b}" for a, b in sorted(MIXED_PAIRS))
    from gen_gemm_rdna4 import f16o_swiglu as _f16o_env
    if _f16o_env(CFG):
        env["GEMM_F16O_ON"] = "swiglu"   # gen_gemm.py emits the f16-output swiglu twins (gen_gemm_rdna4.with_twins)
    # Prefill GEMM switches, ON by default; set GEMM_N_FASTEST=0 / GEMM_SKIP_PADDING=0 to A/B them off.
    env.setdefault("GEMM_SKIP_PADDING", "1"); env.setdefault("GEMM_N_FASTEST", "1")
    gemm_text = subprocess.run([sys.executable, os.path.join(here, "gen_gemm.py")], capture_output=True, text=True, check=True, env=env).stdout
    parts.append(gelu_vectors(gemm_text) if GELU else gemm_text)
    parts.append(open(os.path.join(here, "tile_uniform.loom")).read())
    if not NO_FLASH:
        flash2 = os.path.join(out_dir, "flash2.loom")
        subprocess.run([sys.executable, os.path.join(here, "gen_flash2.py")], check=True,
                       env=dict(os.environ, FLASH2_TARGET="llm", FLASH2_OUT=flash2, LLM_CONFIG=os.environ.get("LLM_CONFIG") or sys.argv[1]))
        parts.append(open(flash2).read())
        for h in NARROW:   # narrower layers' flash prefill: the same generator at their head count
            hcfg, hout = (os.path.join(out_dir, f"flash2_h{h}.{x}") for x in ("json", "loom"))
            json.dump(dict(CFG, heads=h), open(hcfg, "w"))
            subprocess.run([sys.executable, os.path.join(here, "gen_flash2.py")], check=True,
                           env=dict(os.environ, FLASH2_TARGET="llm", FLASH2_OUT=hout, LLM_CONFIG=hcfg))
            parts.append(with_heads(h, lambda: open(hout).read()))
            os.remove(hcfg)
    if topk_parallel():
        program = topk_wiring(program)
    program = penalty_wiring(program)
    parts.append(program)
    text = "\n".join(parts)
    if "_attention_flash2_partial\")" in text:   # the blocks a run covers in part: their kernel after each launch
        text = re.sub(r"^( *)kernel\.launch @(\w+)_attention_flash2(_h\d+)?\[(.*)$",
                      r"\g<0>\n\1kernel.launch @\2_attention_flash2_partial\3[\4",
                      text, flags=re.M)
    if "_attention_flash2_deep\")" in text:   # depth dispatch (gen_flash2.py): its deep pairs' kernel after each launch
        text = re.sub(r"^( *)kernel\.launch @(\w+)_attention_flash2(_h\d+)?\[(.*)$",
                      r"\g<0>\n\1kernel.launch @\2_attention_flash2_deep\3[\4",
                      text, flags=re.M)
    if FUSED_Q and os.environ.get("ROPE_QG") == "1" and "g_qk_rope_store_h" not in text and "g_qk_rope_store_swa" not in text:   # choice prefill.attn.rope_qg (rope_qg.py)
        from rope_qg import fuse as _rope_qg
        text, _nqg = _rope_qg(text)
        print("rope_qg launches:", _nqg)
    if os.environ.get("LIVE_ROW_SKIP", "1") != "0":   # =0 A/B it off
        text = live_row_skip(text)
    if qkvz_split_on():   # choice prefill.gdn.qkvz_split
        text, _nqz = qkvz_split(text)
        print("qkvz split launches:", _nqz)
    if GDN and os.environ.get("GDN_AB_WMMA", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice prefill.gdn.ab_wmma (gen_gdn_ab.py)
        import gen_gdn_ab
        text, _nab = gen_gdn_ab.fuse(text)
        if _nab:
            _first = text.index("command.def ")   # kernels (and their gfx12 twins) before the programs that launch them
            _first = text.rfind("\n", 0, _first) + 1
            text = text[:_first] + "".join(gen_gdn_ab.kernel(H, GDN["HV"], _f) + "\n" for _f in sorted(gen_gdn_ab.USED)) + text[_first:]
        print("alpha/beta wmma layers:", _nab)
    if GDN:
        import gen_gdn_cq
        if gen_gdn_cq.on():   # choice prefill.gdn.conv_qkn (gen_gdn_cq.py)
            text, _ncq = gen_gdn_cq.fuse(text)
            if _ncq:
                _first = text.index("command.def ")
                _first = text.rfind("\n", 0, _first) + 1
                text = text[:_first] + gen_gdn_cq.kernel(CFG, EPS) + "\n" + text[_first:]
            print("gdn conv+qk-norm tile layers:", _ncq)
        import gen_gdn_qzc
        if gen_gdn_qzc.on() and qkvz_split_on():   # choice prefill.gdn.qz_conv (gen_gdn_qzc.py)
            from gen_gdn import gdn_geometry as _gg
            _G = _gg(CFG)
            text, _nqzc, _used = gen_gdn_qzc.fuse(text, _G["C"], _G["K"])
            if _nqzc:
                _first = text.index("command.def ")
                _first = text.rfind("\n", 0, _first) + 1
                _defs = [gen_gdn_cq.kernel(CFG, EPS, fix=True)]
                for _qn in sorted(_used):
                    for _sfx in ("", "_rdna4"):
                        _k = _kernel_def(text, _qn + _sfx)
                        if _k is not None:
                            _defs.append(gen_gdn_qzc.kernel(_k, _qn + _sfx, _qn + "c" + _sfx, _G["C"], _G["HK"], _G["DK"], _G["K"], EPS))
                text = text[:_first] + "\n".join(_defs) + "\n" + text[_first:]
            print("gdn qkv GEMM conv epilogue layers:", _nqzc)
    if os.environ.get("POST_NORM_NOH_ALL", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice prefill.fuse.post_norm_noh_all
        text, _nnoh = noh_dead_h(text)
        print("noh (dead h) norms:", _nnoh)
    if GDN and os.environ.get("GDN_O16", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice prefill.gdn.o16
        text, _no16 = gdn_o16(text)
        print("gdn o16 layers:", _no16)
    if qg_split_on():   # choice prefill.fuse.qg_split
        text, _nqgs = qg_split(text)
        print("qg split layers:", _nqgs)
    if resid_epi_on():   # choice prefill.fuse.resid_epi
        text, _nre, _refmts = resid_epi(text)
        _first = text.index("command.def ")
        _first = text.rfind("\n", 0, _first) + 1
        _kn = "".join(add_norm_rs(noh) for noh in (False, True) if f"@g_add_norm_rs_live{'_noh' if noh else ''}_lv[" in text)
        text = text[:_first] + _kn + "\n" + text[_first:]
        assert all(f'export("g_gemm_{f}_acc_m256")' in text for f in _refmts), _refmts
        print("resid_epi pairs:", _nre, sorted(_refmts))
    from gen_gemm_rdna4 import f16o_swiglu as _f16o_on
    if _f16o_on(CFG):   # gfx12: swiglu GEMM + the row scale of its result (f16o_fuse.py; env GEMM_F16O=swiglu or llm_config rdna4_f16_ffn)
        from f16o_fuse import fuse as _f16o_fuse
        text, _nf16o = _f16o_fuse(text)
        print("f16o groups:", _nf16o)
    if os.environ.get("GEMM_M256_F16O", "0").lower() not in ("", "0", "false", "no", "off"):   # gfx11: choice prefill.gemm.m256_f16o
        from f16o_fuse import fuse as _f16o_fuse11
        text, _nf16o11 = _f16o_fuse11(text, gfx11=True, mm=os.environ.get("GEMM_M256_F16O_MM", "0").strip().lower() not in ("", "0", "false", "no", "off"))
        print("m256 f16o swiglu launches:", _nf16o11)
    from gen_mxfp4s import f8_enabled as _f8s_on
    if _f8s_on():   # gfx12: the split-plane MXFP4 prefill GEMMs on fp8 WMMA (choice prefill.gemm.mxfp4s_f8; gen_mxfp4s.fuse_mxfp4s_f8)
        from gen_mxfp4s import fuse_mxfp4s_f8 as _f8s_fuse
        text, _nf8s = _f8s_fuse(text)
        print("mxfp4s fp8 groups:", _nf8s)
        from gen_mxfp4s import ab_f8_enabled as _abf8_on
        if GDN and _abf8_on():   # gfx12: the GDN alpha / beta projections as one paired skinny fp8 GEMM (choice prefill.gdn.ab_f8)
            from gen_mxfp4s import ab_f8 as _abf8
            text, _nab = _abf8(text, GDN["HV"], H)
            print("alpha/beta fp8 layers:", _nab)
    if (FUSED_Q and os.environ.get("ROPE_QG_DEC", "0").strip().lower() not in ("", "0", "false", "no", "off")
            and "g_qk_rope_store_qg\")" not in text and "g_qk_rope_store_h" not in text and "g_qk_rope_store_swa" not in text):   # choice decode.attn.rope_qg
        # after the GEMM-epoch rewrites (live-row twins, QG_SPLIT's epilogue split) only the non-GEMM epochs still launch the plain
        # g_split_qgate + g_qk_rope_store pair: rope_qg.fuse folds exactly those (GEMM epochs keep g_split_qgate_lv / the epilogue split)
        from rope_qg import SPLIT as _QG_SPLIT, fuse as _rope_qg
        _nsplit = sum(1 for _l in text.split("\n") if _l.strip() == _QG_SPLIT)
        text, _nqgd = _rope_qg(text)
        assert _nqgd == _nsplit, (_nqgd, _nsplit)
        print("rope_qg decode layers:", _nqgd)
    if os.environ.get("MV_CAT", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice decode.mv.cat (mv_rows.cat_fuse)
        from mv_rows import cat_fuse as _mv_cat
        text, _ncat = _mv_cat(text)
        print("mv_cat: launches merged:", _ncat)
    if seg_tokens():
        text = seg_attention(text)
    SRC_PREP = {n: t for n, t in TENS.items() if t.get("prep") and f'"{n}"' in text}   # safetensors: the small tensors the programs read, converted at load (hf_names/*.json "prep")
    MB_USED = {n: e for n, e in MBLK_PREP.items() if f'"{n}"' in text}   # MTP_BLOCK_PREP: the NextN block's matrices the programs read
    HC_USED = {n: e for n, e in HC_PREP.items() if f'"{n}"' in text}   # hc_llm: the mixers' copies (hc.weights), ssm_alpha / beta F32, PLE conv F32
    # choice decode.head.screen (head_screen.py): an F16 GGUF head's greedy argmax through a load-time Q8_0 copy plus an exact
    # refinement of the rows that can still win; the copy is a new key the main weight policy prepares from the head
    HSCREEN = None
    if os.environ.get("HEAD_SCREEN", "0") == "1":
        _hn = "output.weight" if "output.weight" in TENS else "token_embd.weight"
        assert src_fmt(_hn) == "f16" and not VHEAD_PREP and not _SC and H % 32 == 0 and H <= 1024 and _LS == 1.0, \
            "HEAD_SCREEN: an F16 head of hidden <= 1024 without softcap / logit scale"
        HSCREEN = (_hn, V * H // 32 * 34)
    if SRC_PREP or MB_USED or VHEAD_PREP or PHEAD_MAIN or HSCREEN or HC_USED:
        import prep_weights
        entries = {t["hf"]: ("bf16e", "f32_" + t["prep"]["op"], int(math.prod(t["shape"]))) for t in SRC_PREP.values()}
        assert all(t["prep"]["src"] == "bf16" for t in SRC_PREP.values()), "prepared tensors are bf16 in the checkpoint"
        entries.update({TENS[n]["hf"]: e for n, e in MB_USED.items()})
        entries.update(PHEAD_MAIN)
        entries.update(HC_USED)
        if VHEAD_PREP:   # the verified head: a Q8_0 copy of every row, HEAD_PIECE_ROWS rows per prepared tensor
            _hk = TENS["output.weight"]["hf"]
            _ve, _vs = prep_weights.piece_entries(VHEAD_PREP, _hk, V, V, V, H, HEAD_PIECE_ROWS, _hk + "#v")
            entries.update(_ve)
            HEAD_PIECES.append(("%weights", _hk, _hk + "#v", _vs, VHEAD_PREP, "", V))
        if HSCREEN:   # the screen's Q8_0 copy: every row of the F16 head, read through an explicit source key
            import head_screen
            entries[HSCREEN[0] + head_screen.SCREEN_KEY_SUFFIX] = ("f16", "q8_0", V * H // 32, (V * H * 2, V * H // 32, 0, 0, 0, 0, HSCREEN[0]))
        _lib = prep_weights.library({e[:2] for e in entries.values()}, have=text)   # the converters (their stage programs are roots of the weight policy)
        if "config.decl @llm.prep_blocks" in text and "config.decl @llm.prep_blocks" in _lib:   # the proposal head's converters (spec_kernels) declared the shared configs already
            _lib = _lib.replace("config.decl @llm.prep_blocks : i64\n\nconfig.decl @llm.prep_input : i64\n\n", "", 1)
        text += "\n" + _lib
        open(os.path.join(out_dir, "weights.loom"), "w", newline="\n").write(
            prep_weights.policy(entries, "the safetensors checkpoint's bf16 norms, A_log, dt_bias and conv1d" + (" and the MTP block's matrices" if MB_USED else "")
                                + (" and the verified head's Q8_0 copy" if VHEAD_PREP else "") + (" and the proposal head's Q4_0 pieces" if PHEAD_MAIN else "")
                                + (" and the head screen's Q8_0 copy" if HSCREEN else "")))
    text = hf_rename(text)
    if HEAD_PIECES:   # heads read as several prepared tensors (draft.propose.head_pieces, decode.head.verify): one launch per piece
        _pk = []
        for _root, _key, _prefix, _sizes, _pfmt, _suf, _rows in HEAD_PIECES:
            text, _used = head_pieces(text, _root, _key, _prefix, _sizes, _rows)
            _V, _CH = V, CHUNKS
            V, CHUNKS = _rows, (_rows + 127) // 128
            for _kn, _lc in sorted(_used):
                _m = re.match(r"g_head_mv(?:_t(\d+))?(_q8)?(\w*)$", _kn)
                assert _m and _m.group(3) == _suf and _m.group(2), f"head piece kernel {_kn}"
                _pk.append(head_mv(int(_m.group(1) or 1), _pfmt, iq=True, suffix=_suf, piece=_lc))
            V, CHUNKS = _V, _CH
            _pk.append(f"// head pieces: {_prefix} rows={_rows} piece={_sizes[0]} n={len(_sizes)} fmt={_pfmt} suffix={_suf} on {_root}\n")
        text += "\n" + "".join(_pk)
    if os.environ.get("GEMM_PRUNE", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice prefill.gemm.prune
        text, _pruned = prune_gemm(text)
        print("pruned unlaunched GEMM kernels:", _pruned)
    if gemm_cat2_on():   # choice prefill.gemm.cat2 (before m256_order: it orders the combined width)
        text, _ncat2 = gemm_cat2(text)
        print("cat2 GEMM pairs:", _ncat2)
    if os.environ.get("GEMM_M256_ORDER", "").strip():   # choice prefill.gemm.m256_order
        text, _ord = gemm_order(text, os.environ["GEMM_M256_ORDER"])
        print("per-width GEMM order copies:", _ord)
    if os.environ.get("GEMM_SHAPE_PROF", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice prefill.gemm.shape_prof
        text, _sp = gemm_shape_prof(text)
        print("per-shape GEMM kernel copies:", _sp)
    if HSCREEN:   # choice decode.head.screen: every F16 head dispatch over %weights -> screen + threshold + refine
        text, _nhs = head_screen.rewrite(text, HSCREEN[0], HSCREEN[1])
        assert _nhs, "HEAD_SCREEN: no head dispatch rewritten"
        _first = text.index("command.def ")
        text = text[:_first] + head_screen.kernels(V, H, CHUNKS, NW=int(os.environ.get("HEAD_WAVE_ROWS", "8") or 8)) + "\n" + text[_first:]
        print("head screen: dispatches", _nhs)
    if os.environ.get("MOE_ROUTE_OVERLAP", "0").strip().lower() not in ("", "0", "false", "no", "off"):   # choice moe.route.prefill_overlap
        text, _nov = moe_route_overlap(text, routed=os.environ["MOE_ROUTE_OVERLAP"].strip() == "2")   # 2: the routed expert GEMMs too
        print("moe route overlap layers:", _nov)
    if GDN:
        import gen_gdn_dq   # choices decode.gdn.qz_store (GDN_DEC_QZ), decode.gdn.ab_concurrent (GDN_AB_CONC)
        text, _ndq, _dqk = gen_gdn_dq.rewrite(text)
        if _ndq:
            print("gdn decode front layers:", _ndq, "qz matvecs:", _dqk)
    import gen_xpad   # choice prefill.gemm.xpad: padded f16 activation rows in whole 256-row epochs
    if gen_xpad.pad():
        text, _nxp, _kxp = gen_xpad.rewrite(text, gen_xpad.pad())
        print("xpad launches:", _nxp, "kernels:", len(_kxp))
    from formats import lift_context_cap   # choice context.kernel_max: the position / context bounds above 262144 (default: unchanged)
    text = lift_context_cap(text)
    out =os.path.join(out_dir, "model.loom")
    open(out, "w", newline="\n").write(text)
    print("wrote", out)
