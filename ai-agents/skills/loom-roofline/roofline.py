#!/usr/bin/env python3
"""Roofline + target picker for a GGUF LLM on a Loom device.

usage: roofline.py MODEL.gguf [--cfg cfg.json] [--baseline perf.json] [--out roofline.json]
                   [--bw 228e9] [--power 85w|123w|spec | --flops 59e12] [--ctx 1000,2000,16000,32000]

Reads tensor sizes straight from the GGUF, plus (optionally) the port's cfg.json for
geometry the GGUF does not spell out (sliding_layers, head_dim_swa, kv_layers for KV
sharing). Prints, per metric, the hardware ceiling, the *practical* ceiling (ceiling x
the efficiency Loom has demonstrated on this hardware, see EFF), and - if --baseline
gives llama.cpp numbers - the target, stretch and margin over llama.cpp.

--baseline is perf_log.jsonl (its latest llama.cpp rows are used), or a JSON object of
llama.cpp ROCm numbers, keys as in perf.py output:
  {"decode_tps": 52.7, "decode_tps_2k": 48.7, "prefill_1000": 1593, "prefill_2000": 1678,
   "c4_steady": 157}
"""
import argparse, fnmatch, json, math, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loom-kb"))
import registry  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loom-benchmark", "scripts"))
from bench_common import perf_metrics  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loom-port-llm", "starter"))
from formats import split_parts  # noqa: E402

# Demonstrated efficiencies on Strix Halo (fraction of the roofline actually reached by
# a tuned Loom port, end to end). Update these when a port beats them; cite the source.
EFF = {
    "decode": 0.90,      # dense. Bolt-E4B 61.1 / 68.1 (the loom-kb `roofline` topic (`kb.py route --topic roofline`))
    "decode_moe": 0.78,  # expert gather. Flint 101 / 130
    "prefill": 0.33,     # of the SPEC-peak ceiling (efficiency() rescales to the power mode's). End to end. Bolt-E4B with d256/d512 flash prefill: 2339 / 7094 (Flint 0.22-0.28)
    "c4": 0.70,          # dense. Bolt 0.65-0.66
    "c4_moe": 0.85,      # Flint 0.74, LFM2.5-24B-A2B 0.91
}
# The same for speculative decoding, against drafted_ceiling() (tokens per verify pass = 1 + acceptance x depth,
# drafter cost not counted, so these sit below EFF). Measured on the published loom-fun cards, DFlash depth 3.
EFF_DRAFTED = {
    "decode": 0.69,      # dense. Qwen3.8-27B 29.2 / 42.4 (Muse-Glimmer-30B 0.68, Bolt-E4B 0.48)
    "decode_moe": 0.52,  # Flint 92.4 / 177.8 (the only drafted MoE port so far)
    "c4": 0.45,          # dense, 4 streams. Muse-Glimmer-30B 68.8 / 151.4 (Qwen3.8-27B 0.37, Bolt-E4B 0.29)
    "c4_moe": 0.44,      # Flint 134.2 / 301.8
}
# Stretch: plausible with known-but-unbuilt levers (not yet demonstrated end to end).
STRETCH = {
    "decode": 0.95,      # small-op fusion + attention at the bandwidth limit
    "decode_moe": 0.88,  # batched expert gather
    "prefill": 0.45,     # GEMM efficiency already seen in isolation, plus flash attention
    "c4": 0.85,
    "c4_moe": 0.95,
}
# Fixed per-layer cost per decode step (launches, norms, small kernels, sync) that does
# not shrink with model size. Best seen: Bolt-E4B 1.69 ms over 42 layers = 40 us.
# It dominates small models (Qwen2.5-0.5B: 1.8 ms of weights, 24 layers).
LAYER_US = 35
LAYER_US = 35
# K/V streaming at long context needs no small kernels: the bytes are one long contiguous read per head. The best
# demonstrated fraction of the bandwidth ceiling on decode @32k: llama.cpp ROCm 0.965 / Vulkan 0.955 (VL-8B and
# Qwen3-8B, whose K/V is half of the pass bytes there), Loom 0.92. The EFF decode cap (0.90, set by the per-layer small
# kernels) applies to the weight bytes only; the K/V bytes of a decode row at ctx tokens stream at KV_EFF.
KV_EFF = 0.97
# The 4-stream row (c4_steady.py): each stream sends a ~30-token prompt and decodes 400 tokens (its --max-tokens default), timed in the
# window where all four decode: the mean context a stream's pass reads is ~30 + 400 / 2 = 230 tokens of K/V (it was modeled at 600, which
# over-counted the K/V a 4-stream pass reads).
C4_CTX = 230
GATHERED = re.compile(r"(^|\.)(token_embd|per_layer_token_embd)\.weight$")
EXPERT = re.compile(r"_exps\.weight$")


def load(path):
    import gguf
    r = gguf.GGUFReader(path)
    meta = {}
    for f in r.fields.values():
        try:
            v = f.contents()
        except Exception:
            continue
        meta[f.name] = v
    tensors = {t.name: (int(t.n_bytes), [int(x) for x in t.shape]) for t in r.tensors}
    for part in split_parts(path)[1:]:   # a split GGUF: the tensors of every part
        tensors.update({t.name: (int(t.n_bytes), [int(x) for x in t.shape]) for t in gguf.GGUFReader(part).tensors})
    return meta, tensors


def geometry(meta, cfg):
    arch = meta.get("general.architecture", "")
    g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
    first = lambda v: v[0] if isinstance(v, list) else v
    L = int(cfg.get("layers", g("block_count")))
    hidden = int(cfg.get("hidden", g("embedding_length")))
    heads = int(cfg.get("heads", first(g("attention.head_count"))))
    kvh = int(cfg.get("kv_heads", first(g("attention.head_count_kv", heads))))
    hd = int(cfg.get("head_dim", g("attention.key_length", hidden // heads)))
    hd_swa = int(cfg.get("head_dim_swa", g("attention.key_length_swa", hd)))
    window = int(cfg.get("sliding_window", g("attention.sliding_window", 0)) or 0)
    pat = g("attention.sliding_window_pattern")
    if "sliding_layers" in cfg:
        sliding = set(cfg["sliding_layers"])
    elif isinstance(pat, list) and len(pat) == L:
        sliding = {i for i, s in enumerate(pat) if s}
    else:
        sliding = set()
    kv_layers = int(cfg.get("kv_layers", L))
    n_exp = int(g("expert_count", 0) or 0)
    n_used = int(g("expert_used_count", 0) or 0)
    # Gemma-4 12B/26B/31B: the global layers have fewer KV heads (cfg kv_heads_global; kv_heads is the sliding count)
    kvh_l = [kvh if i in sliding else int(cfg.get("kv_heads_global") or kvh) for i in range(L)]
    # qwen4exp (reference/qwen4exp-example): sparse indexed attention (an indexer scores the compressed keys, the top_k
    # positions are attended) and a per-layer-embedding table of which a token reads one row per hash head
    ratios = g("attention.compress_ratios") or []
    # MLA (deepseek2, absorbed): one cache row per token (kv_lora latent + rope dims) serves as K, and its first kv_lora
    # values as V, so the cache is read once (not K + V) and attention's PV product is kv_lora wide
    # values as V, so the cache is read once (not K + V) and attention's PV product is kv_lora wide. Prefill is cheaper
    # expanded (as vLLM/SGLang/llama.cpp run it): kv_b turns each key's latent into per-head K nope + V, then attention is
    # (nope + rope) wide for QK and v wide for PV; the expansion is 2 * kv_lora * heads * (nope + v) flops per key.
    mcfg = cfg.get("mla") or {}
    mla = mcfg.get("kv_lora") or int(g("attention.kv_lora_rank", 0) or 0)
    mla_qk = int(mcfg.get("kq_dims") or g("attention.key_length_mla", 0) or 0)
    mla_vd = int(mcfg.get("v_dims") or g("attention.value_length_mla", 0) or 0)
    return dict(arch=arch, mla_v=int(mla), mla_qk=mla_qk, mla_vd=mla_vd, L=L, hidden=hidden, heads=heads, kvh=kvh, kvh_l=kvh_l, hd=hd, hd_swa=hd_swa,
                window=window, sliding=sliding, kv_layers=kv_layers, kv_shared_from=int(cfg.get("kv_shared_from") or 0), n_exp=n_exp, n_used=n_used,
                top_k=int(g("attention.indexer.top_k", 0) or 0), idx_heads=int(g("attention.indexer.head_count", 0) or 0),
                idx_dim=int(g("attention.indexer.key_length", 0) or 0), ratios=list(ratios) if len(ratios) == L else [],
                gather_rows=len(g("ple.head_vocab_sizes", []) or []),
                # recurrent state (gated delta-net / Mamba): inner x state_size f32 values per recurrent layer
                state_vals=(int(g("ssm.inner_size", 0) or 0) * int(g("ssm.state_size", 0) or 0)
                            or int((cfg.get("gdn") or {}).get("inner", 0)) * int((cfg.get("gdn") or {}).get("head_k", 0))),
                # the prefill chunk (build.py --prefill default): the weights stream once per chunk
                chunk=int(cfg.get("prefill_capacity") or (4096 if n_exp else 2048 if cfg.get("kv_shared_from") else 1024)))


def weight_bytes(tensors, geo):
    """Bytes of weights streamed per decode step (1 token), and matmul params for flops. Lookup tables are gathered:
    one row per token (token_embd), or one row per hash head (qwen4exp's per_layer_token_embd: 16 rows of 90 B out of
    26.8 GiB, so the table is in the footprint but not in the bandwidth). Hyper-connection matrices (hc_*) stream like
    any weight; the 4 residual streams' activations are negligible next to them."""
    tied = "output.weight" not in tensors
    read, params, head_bytes, detail = 0.0, 0.0, 0, {}
    for name, (nb, shape) in tensors.items():
        numel = math.prod(shape)
        if GATHERED.search(name):
            rows = shape[-1] if len(shape) > 1 else 1
            b = nb / rows * (geo["gather_rows"] or 1) if "per_layer" in name else nb / rows   # rows read per token
            if tied and name == "token_embd.weight":
                b, head_bytes = nb, nb          # tied head reads it all
                params += numel
            kind = "embed/head"
        elif EXPERT.search(name) and geo["n_exp"]:
            b = nb * geo["n_used"] / geo["n_exp"]
            params += numel * geo["n_used"] / geo["n_exp"]
            kind = "experts (active)"
        else:
            b = nb
            if len(shape) > 1:
                params += numel
            if name == "output.weight":
                head_bytes = nb
                kind = "embed/head"
            else:
                kind = "attn" if ".attn_" in name else "ffn" if ".ffn_" in name else "other"
        read += b
        detail[kind] = detail.get(kind, 0) + b
    return read, params, head_bytes, detail


def attn_layers(tensors, L):
    """Layers that attend: those with a q projection. Hybrids (LFM2 short-conv, Mamba,
    delta-net) have attention in only some blocks; KV-shared layers still have q."""
    # Gated delta-net layers (qwen35/qwen3next) have a fused attn_qkv but no attention: they carry ssm_* tensors.
    recurrent = {i for i in range(L) if f"blk.{i}.ssm_a" in tensors or f"blk.{i}.ssm_conv1d.weight" in tensors}
    found = {i for i in range(L) if i not in recurrent and any(f"blk.{i}.attn_q{s}.weight" in tensors for s in ("", "kv"))}
    return found or set(range(L))


def sparse_ratio(geo, i):
    """The indexer's key compression ratio of attention layer i (qwen4exp), 0 for a dense layer."""
    return geo["ratios"][i] if geo["top_k"] and geo["ratios"] else 0


def kv_read_bytes(geo, ctx):
    """F16 K+V bytes read per decode token with `ctx` tokens cached (every attending layer). A sparse-attention layer
    reads the top_k selected positions' K+V plus its indexer's keys (ctx / ratio positions, BF16): an estimate, the
    selection itself is not modelled."""
    tot = 0
    for i in sorted(geo["attn"]):
        sl = i in geo["sliding"]
        hd = geo["hd_swa"] if sl else geo["hd"]
        n = min(ctx, geo["window"]) if (sl and geo["window"]) else ctx
        if sparse_ratio(geo, i):
            tot += (ctx // geo["ratios"][i]) * geo["idx_dim"] * 2
            n = min(n, geo["top_k"])
        tot += (1 if geo.get("mla_v") else 2) * geo["kvh_l"][i] * hd * 2 * n
    return tot


def attn_flops_per_token(geo, P):
    """Prefill attention flops per prompt token, causal, prompt length P. KV-shared layers (Gemma-4 E2B/E4B, kv_shared_from)
    run on each prompt chunk's last row only (llama.cpp's gemma4 graph and Loom's prefill.prune_shared both prune them), so
    they attend no prompt token."""
    tot = 0
    for i in sorted(geo["attn"]):
        if geo.get("kv_shared_from") and i >= geo["kv_shared_from"]:
            continue
        sl = i in geo["sliding"]
        hd = geo["hd_swa"] if sl else geo["hd"]
        avg = min(P / 2, geo["window"]) if (sl and geo["window"]) else P / 2
        if sparse_ratio(geo, i):   # the indexer scores every compressed key, attention covers the top_k only
            tot += 2 * geo["idx_heads"] * geo["idx_dim"] * (P / 2) / geo["ratios"][i]
            avg = min(avg, geo["top_k"])
        absorbed = 2 * geo["heads"] * (hd + (geo.get("mla_v") or hd)) * avg
        if geo.get("mla_v") and geo.get("mla_qk") and geo.get("mla_vd"):
            nope = geo["mla_qk"] - (hd - geo["mla_v"])
            expanded = (2 * geo["heads"] * (geo["mla_qk"] + geo["mla_vd"]) * avg
                        + 2 * geo["mla_v"] * geo["heads"] * (nope + geo["mla_vd"]))
            absorbed = min(absorbed, expanded)
        tot += absorbed
    return tot


# Devices (--device): the memory bandwidth a streaming kernel reaches and the peak dense f16 WMMA rate
# (CUs x 512 flops/clock x boost clock on RDNA3/3.5; RDNA4 doubles the dense f16 WMMA rate per CU: x 1024). The CLI's --bw / --flops override them.
# EFF / STRETCH / LAYER_US above were calibrated on Strix Halo; on another device they are an out-of-sample estimate
# until a row in the loom-kb `roofline` topic (`kb.py route --topic roofline`) says otherwise.
# The device presets are rows of the registry (loom-kb/device/<family>/<device>/device.json "roofline": spec presets and the DevLab
# runner's measured one, e.g. radeon-r9700 vs radeon-r9700s); the notes on bandwidth and peak flops live there.
# Compute ceilings are stated at a power mode: "flops" is the spec sheet's peak (the "spec" mode); a preset's "power_modes"
# hold measured sustained random-data WMMA rates per platform power limit (Strix Halo: 85 W BIOS balanced, the DevLab
# runners' mode, is the default; 123 W BIOS performance). Every compute ceiling and prefill efficiency is "@ <mode label>".
DEVICES = {k: dict(name=p["name"], bw=p["bw"], flops=p["flops"],
                   power_modes={"spec": {"label": "spec", "flops": p["flops"]}, **p.get("power_modes", {})},
                   power_default=p.get("power_default", "spec"))
           for k, p in registry.roofline_presets().items()}
AT_CEILING = registry.methodology()["roofline"]["at_ceiling"]
DEVICE_KEY = "strix-halo"


def compute_ceiling(device=DEVICE_KEY, power=None, flops=None):
    """The compute ceiling of a device preset: {"flops", "label", "mode", "spec_flops"}. power: a key of the preset's
    power_modes ("spec" always exists; None = the preset's power_default). flops: an explicit override (label "override")."""
    dev = DEVICES[device]
    mode = power or dev["power_default"]
    if mode not in dev["power_modes"]:
        raise ValueError(f"{device}: no power mode {mode!r} (have {', '.join(sorted(dev['power_modes']))})")
    pm = dev["power_modes"][mode]
    if flops and flops != pm["flops"]:
        return dict(flops=flops, label="override", mode="override", spec_flops=dev["flops"])
    return dict(flops=pm["flops"], label=pm["label"], mode=mode, spec_flops=dev["flops"])


DEVICE, BW = DEVICES[DEVICE_KEY]["name"], DEVICES[DEVICE_KEY]["bw"]
COMPUTE = compute_ceiling()
FLOPS = COMPUTE["flops"]   # the default power mode's sustained rate (Strix Halo: 85 W); DEVICES[...]["flops"] is the spec peak


def shape_of(meta, tensors, cfg=None):
    """What the ceilings need from a GGUF's metadata and tensors (plus the port's cfg.json): geometry, the weight
    bytes one decode token reads (by kind), the matmul params and the head's params."""
    geo = geometry(meta, cfg or {})
    geo["attn"] = attn_layers(tensors, geo["L"])
    recurrent = sum(1 for i in range(geo["L"]) if f"blk.{i}.ssm_a" in tensors or f"blk.{i}.ssm_conv1d.weight" in tensors)
    geo["state_bytes"] = 2 * 4 * geo.get("state_vals", 0) * recurrent   # f32 state read and written once per pass
    wb, params, head, detail = weight_bytes(tensors, geo)
    hb = tensors.get("output.weight", tensors.get("token_embd.weight"))[1]
    ks = geo.get("kv_shared_from") or 0   # matmul params of the KV-shared layers (pruned to a chunk's last row in prefill)
    shared = sum(math.prod(sh) for n, (_, sh) in tensors.items()
                 if ks and len(sh) > 1 and (mm := re.match(r"blk\.(\d+)\.", n)) and int(mm.group(1)) >= ks and not EXPERT.search(n))
    return dict(geo=geo, wb=wb, params=params, head=head, detail=detail, head_params=hb[0] * hb[1], shared_params=shared)


def model_shape(gguf_path, cfg=None):
    meta, tensors = load(gguf_path)
    return shape_of(meta, tensors, cfg)


TENSOR_BYTES = {"bf16": 2.0, "f16": 2.0, "f32": 4.0, "mxfp4s": 17 / 32}   # bytes per element of a llm_config.json tensor type (mxfp4s: 4-bit nibbles + one E8M0 scale per 32)


def model_shape_from_config(cfg):
    """The same model shape for a package with no GGUF (a safetensors checkpoint): the tensor table and geometry of its llm_config.json
    (internal GGUF-style names, shapes [in, out], type -> bytes per element). The next-token-prediction block (blk.L, L = layers) is a
    drafter: like the drafter's passes, its weights are not counted (a verify pass and an undrafted decode read the trunk only)."""
    L = int(cfg["layers"])
    tensors = {}
    for name, t in cfg["tensors"].items():
        m = re.match(r"blk\.(\d+)\.", name)
        if m and int(m.group(1)) >= L:
            continue
        bpe = TENSOR_BYTES.get(t["type"])
        if bpe is None:
            raise ValueError(f"{name}: tensor type {t['type']!r} has no byte size in roofline.TENSOR_BYTES")
        tensors[name] = (int(math.prod(t["shape"]) * bpe), [int(x) for x in t["shape"]])
    return shape_of({"general.architecture": cfg["arch"]}, tensors, cfg)


def pass_bytes(m, tokens=1, ctx=0, streams=1):
    """Bytes one forward pass reads when it decodes `tokens` tokens at once (one per stream, or a verify pass):
    the weights once (MoE: the expected distinct experts those tokens route to) plus each stream's KV at ctx."""
    w, exp = m["wb"], m["detail"].get("experts (active)", 0)
    if exp and tokens > 1:   # tokens route independently: ~min(n_exp, tokens*k) distinct experts per layer
        n, k = m["geo"]["n_exp"], m["geo"]["n_used"]
        w = w - exp + exp * n * (1 - (1 - k / n) ** tokens) / k
    return w + streams * (kv_read_bytes(m["geo"], ctx) + m["geo"].get("state_bytes", 0))


def ceilings(m, bw=BW, flops=FLOPS, ctxs=(1000, 2000, 16000, 32000), gain=1.0):
    """Hardware ceilings in tok/s by roofline.json metric name: decode_tps (no context), decode_tps_<c//1000>k and
    prefill_<P> for each size in ctxs, c4_steady (4 streams, KV at C4_CTX tokens). gain multiplies decode and c4 (a
    measured drafting gain, --draft-tune)."""
    out = {"decode_tps": bw / pass_bytes(m) * gain}
    for c in ctxs:
        out[f"decode_tps_{c // 1000}k"] = bw / pass_bytes(m, ctx=c) * gain
    for P in ctxs:   # 2 flops per matmul param per token, the head on the last token only, causal attention
        # KV-shared layers (kv_shared_from) are pruned to the chunk's last row: their matmuls cost nothing per prompt token.
        # The math and the weight stream (once per chunk, the experts the chunk's tokens route to) overlap: the slower bounds
        out[f"prefill_{P}"] = 1 / max(prefill_flops(m, P) / flops, chunk_weight_bytes(m, P) / bw)
    out["c4_steady"] = 4 * bw / pass_bytes(m, tokens=4, ctx=C4_CTX, streams=4) * gain
    if m["geo"]["n_exp"]:   # MoE: streams of similar text share experts; the hard bound (all 4 tokens on the same experts) is what a measurement may not exceed
        out["c4_steady_shared"] = 4 * bw / (pass_bytes(m, ctx=C4_CTX) + 3 * (kv_read_bytes(m["geo"], C4_CTX) + m["geo"].get("state_bytes", 0))) * gain
    return out


def prefill_flops(m, P):
    """Matmul and causal attention flops per prompt token at prompt length P."""
    return 2 * (m["params"] - m["head_params"] - m.get("shared_params", 0)) + attn_flops_per_token(m["geo"], P)


def chunk_weight_bytes(m, P):
    """Weight bytes per prompt token: the weights stream once per prefill chunk (min(P, the chunk)), the experts as the
    union the chunk's tokens route to."""
    c = max(1, min(P, m["geo"].get("chunk") or P))
    return (pass_bytes(m, tokens=c) - m["geo"].get("state_bytes", 0)) / c


def drafted_ceiling(m, depth, acceptance, bw=BW, ctx=0, streams=1):
    """Decode ceiling with speculative decoding at `depth` drafted tokens and `acceptance` (accepted / proposed draft
    tokens, the spec gate's count): each verify pass checks depth+1 positions per stream and commits on average
    1 + acceptance*depth tokens per stream, for one read of the weights (MoE: the distinct experts of all those
    positions) and of each stream's KV. The drafter's own passes are not counted: an upper bound."""
    return streams * (1 + acceptance * depth) * bw / pass_bytes(m, tokens=streams * (depth + 1), ctx=ctx, streams=streams)


# The drafted rows by roofline.json metric name: (KV context read per decoded token, streams). card_lib.DRAFTED_ROWS
# names the same rows by card key.
DRAFTED_ROWS = {"decode_tps": (0, 1), "decode_tps_2k": (2000, 1), "decode_tps_32k": (32000, 1), "c4_steady": (C4_CTX, 4)}


def drafted_row_ceiling(m, metric, depth, acceptance, bw=BW):
    """A drafted row's ceiling (roofline.json metric name) at `acceptance`, ideally the one its own timed requests
    measured (perf.py, c4_steady.py "acceptance"): drafted_ceiling() at the row's context and streams. None for a
    row speculative decoding does not apply to. The card (make_info.py roofline) and audit.py both use this."""
    if metric not in DRAFTED_ROWS or acceptance is None or not depth:
        return None
    ctx, streams = DRAFTED_ROWS[metric]
    return drafted_ceiling(m, depth, acceptance, bw, ctx=ctx, streams=streams)


def efficiency(m, metric, ceiling, table=None, tokens_per_pass=None, compute=None):
    """The fraction of `ceiling` Loom ports have demonstrated for this kind of metric (table EFF, or STRETCH):
    prefill, c4 (dense / MoE) or decode (dense / MoE), decode capped by the fixed per-layer cost (LAYER_US).
    tokens_per_pass: a drafted_ceiling() (speculative decoding): EFF_DRAFTED, the per-layer cost paid once per pass.
    compute: the compute_ceiling() the prefill ceiling used (None: the spec peak, any device): the table's prefill fraction is of the
    spec-peak ceiling, so it scales by spec / flops (the target in tok/s does not depend on the power mode's label)."""
    table = table or (EFF_DRAFTED if tokens_per_pass else EFF)
    moe = bool(m["geo"]["n_exp"])
    if metric.startswith("prefill"):
        if compute is None:   # no power mode given: the ceiling is the spec peak the table was calibrated against
            return min(1.0, table["prefill"])
        eff = table["prefill"] * compute["spec_flops"] / compute["flops"]
        if "params" in m and metric.split("_")[-1].isdigit():   # a row the per-chunk weight stream bounds below its compute
            spec_tps = compute["spec_flops"] / prefill_flops(m, int(metric.split("_")[-1]))   # ceiling: the same tok/s target
            eff = min(eff, table["prefill"] * spec_tps / ceiling)
        return min(1.0, eff)
    if metric.startswith("c4"):
        return table["c4_moe" if moe else "c4"]
    floor_ms = m["geo"]["L"] * LAYER_US / 1000
    t = (tokens_per_pass or 1) * 1000
    eff = min(table["decode_moe" if moe else "decode"], (t / (t / ceiling + floor_ms)) / ceiling)
    ctx = decode_ctx(metric)
    if ctx:   # the K/V share of the pass streams at KV_EFF, the weight share at eff
        kv = kv_read_bytes(m["geo"], ctx)
        share = kv / pass_bytes(m, ctx=ctx)
        eff = 1 / ((1 - share) / eff + share / max(KV_EFF, eff))
    return eff


def decode_ctx(metric):
    """The context of a decode row by roofline.json metric name (decode_tps_32k, or the card key decode_32k): 0 if none."""
    mt = re.fullmatch(r"decode(?:_tps)?_(\d+)k", metric)
    return int(mt.group(1)) * 1000 if mt else 0


def derived_buckets(m, metric, bw=BW, flops=FLOPS):
    """The buckets a row's ceiling is made of, from the GGUF alone, in ms per pass (decode: one undrafted token; c4: one
    pass of the 4 streams, the MoE experts their routing union; prefill: one prompt token): decode and c4 read each
    weight kind (bytes_by_kind) and their K/V at bw, prefill runs the matmuls and causal attention at flops.
    Returns (buckets, tokens per pass): 1000 x tokens / the floors' sum is the row's ceiling before a drafting gain."""
    if metric.startswith("prefill_"):
        P = int(metric.split("_")[1])
        mm = 2 * (m["params"] - m["head_params"] - m.get("shared_params", 0))
        out = {k: dict(flops=f, floor_ms=1e3 * f / flops, bound="compute")
               for k, f in (("matmul", mm), ("attention", attn_flops_per_token(m["geo"], P)))}
        extra = 1e3 * (chunk_weight_bytes(m, P) / bw - prefill_flops(m, P) / flops)
        if extra > 0:   # the weight stream the math cannot hide (small chunks, MoE)
            out["weights beyond math"] = dict(floor_ms=extra, bound="bandwidth",
                                              basis=f"{chunk_weight_bytes(m, P):.0f} weight bytes per token, beyond the math time")
        return out, 1
    c4 = metric.startswith("c4")
    if not (c4 or metric.startswith("decode")) or metric == "c4_steady_shared":
        return None, 1
    tokens, ctx = (4, C4_CTX) if c4 else (1, decode_ctx(metric))
    detail = dict(m["detail"])
    if c4 and detail.get("experts (active)"):   # the 4 tokens' distinct experts (pass_bytes)
        detail["experts (active)"] = pass_bytes(dict(m, wb=detail["experts (active)"]), tokens=4)
    out = {k: dict(bytes=b, floor_ms=1e3 * b / bw, bound="bandwidth") for k, b in detail.items()}
    kv = tokens * kv_read_bytes(m["geo"], ctx)
    if m["geo"].get("state_bytes"):
        out["recurrent state"] = dict(bytes=tokens * m["geo"]["state_bytes"], floor_ms=1e3 * tokens * m["geo"]["state_bytes"] / bw,
                                      bound="bandwidth")
    if kv:
        out["kv"] = dict(bytes=kv, floor_ms=1e3 * kv / bw, bound="bandwidth")
    return out, tokens


def bucket_roof(spec, bw=BW, flops=FLOPS):
    """A row's measured buckets (one --buckets entry): {"tokens_per_step": T (default 1), BUCKET: {bytes, flops, bw,
    flops_rate, irreducible_ms, basis}}, every bucket per step (a prefill token, an undrafted decode token, a verify step
    of a drafted row, a pass of the 4 streams). T is the tokens one step commits at the measured acceptance (drafted
    decode: 1 + acceptance x depth; c4: 4 x that). A bucket's floor is the slower of its DRAM bytes at its measured
    bandwidth (default: the device's) and its FLOPs at the measured rate of the instruction it must use (default: the
    device's dense f16 rate), plus, on top, its irreducible costs in ms (format decode, softmax, WMMA granularity,
    serial recurrence steps). Returns ({bucket: {..., floor_ms, bound}}, the row's roof = 1000 x T / the floors' sum)."""
    out, tps = {}, spec.get("tokens_per_step", 1)
    for name, b in spec.items():
        if name == "tokens_per_step":
            continue
        if b.get("bw", bw) <= 0 or b.get("flops_rate", flops) <= 0:
            raise ValueError(f"bucket {name}: rates must be positive")
        t_bw = 1e3 * b.get("bytes", 0) / b.get("bw", bw)
        t_fl = 1e3 * b.get("flops", 0) / b.get("flops_rate", flops)
        irr = b.get("irreducible_ms", 0)
        out[name] = dict(b, floor_ms=max(t_bw, t_fl) + irr,
                         bound="irreducible" if irr > max(t_bw, t_fl) else "bandwidth" if t_bw >= t_fl else "compute")
    total = sum(r["floor_ms"] for r in out.values())
    if total <= 0 or tps <= 0:
        raise ValueError("a --buckets entry needs a positive floor sum and tokens_per_step")
    return out, 1e3 * tps / total


def buckets_for(metric, table):
    """The --buckets entry of a row: its exact metric name, else the longest glob that matches it. A glob reaches a
    c4 row only when it starts with "c4" (its steps are 4-stream passes, not one token)."""
    if metric in table:
        return table[metric]
    hits = sorted((k for k in table if fnmatch.fnmatch(metric, k) and (k.startswith("c4") or not metric.startswith("c4"))),
                  key=lambda k: (-len(k), k))
    return table[hits[0]] if hits else None


def pick_target(name, base, ceiling, eff, stretch):
    """target = ceiling x demonstrated efficiency; stretch = ceiling x STRETCH.

    The margin over llama.cpp is reported as is, with no cap and no label: it is
    whatever the hardware allows given llama.cpp's own efficiency (2x-6x is normal
    when llama.cpp is far from the roofline). The only class is 'at-ceiling'
    (< 3 % headroom): the ceiling probably undercounts; the baseline is then the target's floor, never its cap.
    """
    practical, st = ceiling * eff, ceiling * stretch
    r = dict(metric=name, ceiling=round(ceiling, 1), target=round(practical, 1),
             stretch=round(st, 1))
    if base is None:
        return r
    h = practical / base - 1
    r.update(baseline=base, baseline_eff=round(base / ceiling, 3),
             margin=round(h, 3), stretch_margin=round(st / base - 1, 3),
             at_ceiling=h < AT_CEILING)
    if h < AT_CEILING:
        r["target"] = max(base, r["target"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--cfg")
    ap.add_argument("--baseline")
    ap.add_argument("--out")
    ap.add_argument("--device", default=DEVICE_KEY, choices=sorted(DEVICES),
                    help="hardware preset for --bw / --flops (default strix-halo)")
    ap.add_argument("--bw", type=float, default=None, help="streaming bandwidth, bytes/s (default: the --device preset)")
    ap.add_argument("--flops", type=float, default=None, help="dense f16 flop/s (default: the --device preset at --power)")
    ap.add_argument("--power", default=None,
                    help="power mode of the compute ceiling: a key of the preset's power_modes, or 'spec' for the spec-sheet peak "
                         "(default: the preset's power_default; strix-halo: 85w, the DevLab runners' BIOS mode; also 123w)")
    ap.add_argument("--ctx", default="1000,2000,16000,32000")
    ap.add_argument("--budget-h", type=float, default=0.5,
                    help="the user's time budget for optimization (default 0.5 h; qualify.sh computes it for end-to-end jobs); saved for progress.py")
    ap.add_argument("--reserve-min", type=float, default=10,
                    help="minutes kept back at the end of the budget for the final gates + report "
                         "(qualify.sh passes 0: its budget already excludes them)")
    ap.add_argument("--draft-tune", default=None,
                    help="bench/draft_tune.json: with a drafter chosen, the decode and c4 ceilings are multiplied by its "
                         "measured gain (tok/s with drafting / without, same requests): one weight pass then commits "
                         "several tokens, so the 1-token bandwidth ceiling no longer bounds decode")
    ap.add_argument("--goal", action="append", default=[],
                    help="user target, METRIC=TOK_S (e.g. decode_tps=70); replaces target/stretch for it")
    ap.add_argument("--buckets", default=None,
                    help="JSON {METRIC or glob: {tokens_per_step, BUCKET: {bytes, flops, bw, flops_rate, irreducible_ms, basis}}}: "
                         "a row's measured buckets per step (loom-kb method/decisions.md, 'Targets'). The row's target becomes "
                         "max(0.9 x their roof, --leader, the baseline) and its stretch the roof")
    ap.add_argument("--leader", action="append", default=[],
                    help="the best published number of a row, METRIC=TOK_S: a floor on its target, never a cap")
    a = ap.parse_args()
    dev = DEVICES[a.device]
    a.bw = a.bw or dev["bw"]
    try:
        comp = compute_ceiling(a.device, a.power, a.flops)
    except ValueError as e:
        ap.error(str(e))
    a.flops = comp["flops"]
    cfg = json.load(open(a.cfg)) if a.cfg else {}
    m = model_shape(a.gguf, cfg)
    geo, wb, params, head, detail = m["geo"], m["wb"], m["params"], m["head"], m["detail"]
    base = {}
    if a.baseline and a.baseline.endswith(".jsonl"):   # perf_log.jsonl: latest llama.cpp rows
        for l in open(a.baseline):
            r = json.loads(l)
            if r.get("kind") != "llama":
                continue
            base.update(perf_metrics(r))
    elif a.baseline:
        base = json.load(open(a.baseline))
    ctxs = [int(x) for x in a.ctx.split(",")]

    gain = 1.0
    if a.draft_tune and os.path.exists(a.draft_tune):
        # the better of the two measured drafting gains: Loom's (draft_tune.json) and llama.cpp's own
        # (llamacpp_spec.json, same directory): either shows what drafting gets on this model and text
        for f in (a.draft_tune, os.path.join(os.path.dirname(a.draft_tune) or ".", "llamacpp_spec.json")):
            if os.path.exists(f):
                try:
                    t = json.load(open(f))
                except ValueError:   # empty or partial: that tuning step failed; no drafting gain from it
                    continue
                if t.get("kind", "none") != "none" and t.get("baseline_tps"):
                    gain = max(gain, t["decode_tps"] / t["baseline_tps"])
    rows = [pick_target(k, base.get(k), c, efficiency(m, k, c, compute=comp), efficiency(m, k, c, STRETCH, compute=comp))
            for k, c in ceilings(m, a.bw, a.flops, ctxs, gain).items() if k != "c4_steady_shared"]
    if m["geo"]["n_exp"]:   # the c4 ceiling assumes independent routing; streams of similar text share experts, so the hard
        # bound (all 4 tokens on the same experts) is what a measurement may not exceed (Qwen3-30B-A3B: 1.17 x ceiling)
        for r in rows:
            if r["metric"] == "c4_steady":
                r["bound"] = round(4 * a.bw / (pass_bytes(m, ctx=C4_CTX) + 3 * (kv_read_bytes(m["geo"], C4_CTX) + m["geo"].get("state_bytes", 0))) * gain, 1)
    table = json.load(open(a.buckets)) if a.buckets else {}
    leaders = {g.split("=")[0]: float(g.split("=")[1]) for g in a.leader}
    for r in rows:   # each row's bucket floors and roof: measured (--buckets) where given, else derived from the GGUF
        spec = buckets_for(r["metric"], table)
        if spec:
            try:
                bk, roof = bucket_roof(spec, a.bw, a.flops)
            except ValueError as e:
                ap.error(f"{r['metric']}: {e}")
            tps = spec.get("tokens_per_step", 1)
            r.update(target=round(max(0.9 * roof, leaders.get(r["metric"], 0), r.get("baseline") or 0), 1),
                     stretch=round(roof, 1))
        else:
            bk, tokens = derived_buckets(m, r["metric"], a.bw, a.flops)
            tps = tokens * (gain if r["metric"].startswith(("decode", "c4")) else 1)
            roof = r["ceiling"]
            if leaders.get(r["metric"], 0) > r["target"]:
                r["target"] = leaders[r["metric"]]
        if bk:
            r.update(bucket_source="measured" if spec else "gguf", roof=round(roof, 1), tokens_per_step=round(tps, 3),
                     buckets={k: dict(v, floor_ms=round(v["floor_ms"], 5)) for k, v in bk.items()})

    out = dict(gguf=a.gguf, cfg=a.cfg and os.path.abspath(a.cfg), geometry={k: (sorted(v) if isinstance(v, set) else v)
                                      for k, v in geo.items()},
               weight_bytes_per_token=round(wb), head_bytes=head,
               bytes_by_kind={k: round(v) for k, v in detail.items()},
               matmul_params=round(params), efficiency_assumed=EFF, stretch_assumed=STRETCH,
               device=dev["name"] if a.bw == dev["bw"] and comp["mode"] != "override" else dev["name"] + ", overridden", bw=a.bw, flops=a.flops,
               power_mode=comp["label"], flops_spec=comp["spec_flops"], draft_gain=round(gain, 3), metrics=rows,
               campaign=dict(budget_h=a.budget_h, reserve_min=a.reserve_min,
                             goals={g.split("=")[0]: float(g.split("=")[1]) for g in a.goal}))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(f"weights read / decode token: {wb/1e9:.3f} GB  (head {head/1e9:.3f} GB)  "
          + "  ".join(f"{k} {v/1e9:.2f}" for k, v in detail.items()))
    at = f" @ {comp['label']}" if comp["label"] != "spec" else " (spec)"
    print(f"matmul params: {params/1e9:.2f} B    BW {a.bw/1e9:.0f} GB/s   compute {a.flops/1e12:.1f} TFLOP/s{at}"
          + (f" (spec {comp['spec_flops']/1e12:.0f})" if comp["spec_flops"] != a.flops else "")
          + (f"   decode/c4 ceilings x{gain:.2f} (measured drafting gain, --draft-tune)" if gain > 1 else ""))
    hdr = (f"{'metric':24} {'ceiling':>9} {'llama.cpp':>9} {'eff':>5} "
           f"{'TARGET':>9} {'margin':>8} {'stretch':>9} {'margin':>8}")
    print(hdr)
    for r in rows:
        b = r.get("baseline")
        line = f"{r['metric'] + (at if r['metric'].startswith('prefill') else ''):24} {r['ceiling']:9.1f} "
        if b:
            line += (f"{b:9.1f} {r['baseline_eff']:5.2f} {r['target']:9.1f} {r['margin']:+8.0%} "
                     f"{r['stretch']:9.1f} {r['stretch_margin']:+8.0%}"
                     + ("  at-ceiling: recount the roof" if r["at_ceiling"] else ""))
        else:
            line += f"{'-':>9} {'-':>5} {r['target']:9.1f} {'':>8} {r['stretch']:9.1f}"
        if r.get("bucket_source") == "measured":
            line += f"  roof {r['roof']:.1f} (" + ", ".join(f"{k} {v['floor_ms']:.3f} ms" for k, v in r["buckets"].items()) + ")"
        print(line)

if __name__ == "__main__":
    main()
