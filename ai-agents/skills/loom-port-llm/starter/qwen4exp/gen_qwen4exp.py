"""The qwen4exp family generator (Qwen3.8-Flash-Next and its siblings): cfg.json -> a loom-serve package.

qwen4exp is a Qwen3.5-style hybrid (gated delta-net + gated attention, 512-expert MoE with a shared expert) with
hyper-connections (hc residual streams, low-rank mixers before every sublayer and the head, no output norm), a PLE
n-gram hash module (a 26.8 GiB table read on demand into a bounded row cache), QSA sparse attention (an indexer
scores 4-cell key blocks, the top blocks plus the open tail are attended), a sigmoid GDN output gate, and an MTP
block with its own mixers. Spec: llama.cpp src/models/qwen4exp.cpp.

The programs are the templates in template/ (owned here; translated from the SDK-0.3-qualified hand-written
hrx-loom-library package, SOURCE names the commit, refresh.py re-flattens a newer one). This module generates
what depends on the checkpoint:
  * program/config.loom: the PLE hash constants (multipliers, head primes and row offsets, the window's EOS id);
  * model.json: the variant and preset for the requested drafting and image input, the port's parameter files
    (GGUF parts, MTP head, projector), execution (context, rows, prefill, draft depth, max tokens), sampling;
  * llm_config.json: the cfg plus `family` (name, template source, variant, preset, memory figures) and the SDK pin
    (loom-setup/sdk.json; the templates use the text-service v2 ABI of hrx-loom >= 0.3);
  * memory figures from the tensor table (resident = every tensor but per_layer_token_embd; KV and recurrent bytes
    from the template's declared state geometry, valid because the geometry guard below holds).
Geometry the templates are specialised to and the generator does not parameterise yet is checked (GEOMETRY): a
sibling with other dimensions stops with the list of fields instead of producing a wrong package.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "template")
sys.path.insert(0, os.path.dirname(HERE))
import kit_source  # noqa: E402

ARCH = "qwen4exp"
# The template package's variants and presets per (drafting, image input).
VARIANTS = {(False, False): ("ud-q4-k-xl", "chat"), (True, False): ("ud-q4-k-xl-mtp", "mtp"),
            (False, True): ("ud-q4-k-xl-vision", "vision"), (True, True): ("ud-q4-k-xl-vision-mtp", "vision-mtp")}
# Geometry the templates are written for: cfg field (or qwen4exp metadata key under cfg["arch_meta"]) -> value.
GEOMETRY = {
    "hidden": 2560, "layers": 48, "heads": 24, "kv_heads": 2, "head_dim": 256, "vocab": 248320, "rope_dims": 64,
    "meta:hyper_connection.count": 4, "meta:hyper_connection.low_rank": 320,
    "meta:expert_count": 512, "meta:expert_used_count": 10, "meta:expert_feed_forward_length": 640,
    "meta:expert_shared_feed_forward_length": 640, "meta:full_attention_interval": 4,
    "meta:ssm.conv_kernel": 4, "meta:ssm.state_size": 128, "meta:ssm.group_count": 16, "meta:ssm.time_step_rank": 48,
    "meta:ssm.inner_size": 6144, "meta:rope.dimension_sections": [11, 11, 10, 0], "meta:rope.freq_base": 10000000.0,
    "meta:attention.indexer.head_count": 4, "meta:attention.indexer.key_length": 128, "meta:attention.indexer.top_k": 2048,
    "meta:ple.layers": [1], "meta:ple.ngram_size": 3, "meta:ple.heads_per_ngram": 8, "meta:ple.conv_kernel": 4,
    "meta:embedding_length_per_layer_input": 160,
}
# Tensor formats the template kernels decode, per tensor role (blk.N.<role> or a global name).
FORMATS = {
    "ffn_down_exps.weight": {"q5_1", "q8_0"}, "ffn_gate_exps.weight": {"q4_k", "q5_k"}, "ffn_up_exps.weight": {"q4_k", "q5_k"},
    "per_layer_token_embd.weight": {"iq4_nl"}, "token_embd.weight": {"q8_0"}, "output.weight": {"q8_0"},
    "indexer.k_proj.weight": {"bf16"}, "indexer.q_proj.weight": {"bf16"},
}
FORMATS_DEFAULT = {"q8_0", "f32"}   # every other matrix and vector
PLE_TABLE = "per_layer_token_embd.weight"
SOURCE = json.load(open(os.path.join(HERE, "SOURCE.json"), encoding="utf-8"))


def geometry_misses(cfg):
    """The GEOMETRY fields where cfg differs from the templates' (empty: the Flash-Next geometry)."""
    meta = arch_meta(cfg)
    bad = []
    for k, want in GEOMETRY.items():
        have = meta.get(k[5:]) if k.startswith("meta:") else cfg.get(k)
        if isinstance(want, float) and isinstance(have, (int, float)):
            ok = abs(have - want) <= 1e-6 * abs(want)
        else:
            ok = have == want
        if not ok:
            bad.append(f"{k}: {have!r} (templates: {want!r})")
    return bad


def applies(cfg):
    """The template path builds the Flash-Next geometry; any other qwen4exp checkpoint goes through the generic
    generator (gen_llm.py) with the cfg generic() derives."""
    return cfg.get("arch") == ARCH and not geometry_misses(cfg)


def mrope_media_ktest(cfg):
    """make_kernel_tests.py's qk_rope_mrope_media case (M-RoPE in a media epoch, image tokens' three positions): qwen4exp
    only. It was validated on Qwen4-35B-A3B; the other mrope models keep the kernel tests they had."""
    return cfg.get("arch") == ARCH and bool(cfg.get("mrope"))


def generic(cfg):
    """Fills cfg (inspect_gguf.py's, or a published card's llm_config.json) with the qwen4exp keys the generic generator
    reads, all derived from the checkpoint (llama.cpp src/models/qwen4exp.cpp):
      hc          {count, rank}: hyper-connection streams and mixer rank (hyper_connection.*)
      ple_ngram   the n-gram hash embedding module (ple.*: layer, hash constants, heads, head_dim, conv kernel, table format)
      gdn         output_gate "sigmoid" (o = norm(raw) * w * sigmoid(z)); fused attn_qkv_gate / ssm_beta_alpha tensors
      moe         norm_weights True (build_moe_ffn norm_w)
      mtp         {layers, gguf}: the NextN block's sidecar GGUF (mtp-*.gguf next to the checkpoint), its tensors merged;
                  a config may name it (gguf) and a per-device one (gguf_device {device: file}: e.g. the R9700 program set's)
      qsa         the sparse-attention indexer's geometry and mode (sparse: gen_qsa.py)
      mrope       {sections, interleaved}: with image input whose block has M-RoPE (vision.mrope), llama.cpp's IMRoPE of the
                  attention q / k, the indexer query and the pooled indexer keys (rope.dimension_sections; a card's
                  llm_config.json written before add_vision.py derived it carries only vision.mrope)
    Keys a hand-built package carried (ggml_prep, mtp_gguf, ple) are dropped: the generator derives its own."""
    import glob
    meta = arch_meta(cfg)
    T = cfg["tensors"]
    for k in ("ggml_prep", "mtp_gguf", "ple"):
        cfg.pop(k, None)
    cfg["hc"] = {"count": int(meta["hyper_connection.count"]), "rank": int(meta["hyper_connection.low_rank"])}
    _stream = (cfg.get("ple_ngram") or {}).get("stream")
    if meta.get("ple.layers"):
        layers = [int(x) for x in meta["ple.layers"]]
        n = int(meta["ple.ngram_size"])
        cfg["ple_ngram"] = {
            "layers": layers, "ngram_size": n, "heads_per_ngram": int(meta["ple.heads_per_ngram"]),
            "heads": (n - 1) * int(meta["ple.heads_per_ngram"]), "head_dim": int(meta["embedding_length_per_layer_input"]),
            "conv_kernel": int(meta["ple.conv_kernel"]), "eos_token_id": int(meta["ple.eos_token_id"]),
            "image_token_id": int(meta.get("ple.image_token_id") or 0),
            "multipliers": [int(x) for x in meta["ple.layer_multipliers"]],
            "head_offsets": [int(x) for x in meta["ple.head_offsets"]],
            "head_vocab_sizes": [int(x) for x in meta["ple.head_vocab_sizes"]],
            "table": PLE_TABLE, "quant": T[PLE_TABLE]["type"], "rows": T[PLE_TABLE]["shape"][1]}
        if _stream:   # build.py's R9700 program set: the table read per epoch (gen_ple.stream_package)
            cfg["ple_ngram"]["stream"] = True
    g = cfg["gdn"]
    g["output_gate"] = "sigmoid"
    i0 = cfg["recurrent_layers"][0]
    if f"blk.{i0}.attn_qkv_gate.weight" in T:
        g["qkv_gate"] = True     # one [qkv | z] projection, split after the GEMM
    if f"blk.{i0}.ssm_beta_alpha.weight" in T:
        g["beta_alpha"] = True   # [beta | alpha] rows in one BF16 tensor (load-time split, prep policy)
    cfg["moe"]["norm_weights"] = True
    cfg["post_norms"] = False
    per_layer = [int(r or 0) for r in meta.get("attention.compress_ratios") or []]
    ratios = sorted({r for r in per_layer if r})
    if ratios:   # mode: "sparse" (default: gen_qsa.py, the model's own attention; dense attends every key and diverges from it past
        # the first selection window, ~2k tokens) or "dense" (a config that already chose a mode keeps it)
        cfg["qsa"] = {"compress_ratios": ratios, "heads": int(meta["attention.indexer.head_count"]),
                      "key_length": int(meta["attention.indexer.key_length"]), "top_k": int(meta["attention.indexer.top_k"]),
                      "layers": [i for i, r in enumerate(per_layer) if r and i < cfg["layers"]],
                      "mode": (cfg.get("qsa") or {}).get("mode", "sparse")}
    if (cfg.get("vision") or {}).get("mrope") and not cfg.get("mrope"):   # LLAMA_ROPE_TYPE_IMROPE (llama_model_rope_type)
        cfg["mrope"] = {"sections": [int(x) for x in meta["rope.dimension_sections"]], "interleaved": True}
    gguf_dir = os.path.dirname(os.path.abspath(cfg["gguf"]))
    mtp = (cfg.get("mtp") or {}).get("gguf")
    if mtp and not os.path.isabs(mtp) and os.path.exists(os.path.join(gguf_dir, mtp)):   # a sidecar named next to the checkpoint
        mtp = os.path.join(gguf_dir, mtp)
    if mtp and (cfg.get("mtp") or {}).get("gguf_device") and not os.path.exists(mtp):   # a named head with per-device ones: no guessing
        raise SystemExit(f"mtp.gguf {mtp}: not found (next to the checkpoint or as given)")
    if not (mtp and os.path.exists(mtp)):
        found = sorted(glob.glob(os.path.join(gguf_dir, "mtp-*.gguf")))
        mtp = found[0] if len(found) == 1 else None
    if mtp:
        import gguf
        r = gguf.GGUFReader(mtp)
        nextn = int(r.fields[f"{ARCH}.nextn_predict_layers"].contents())
        blocks = int(r.fields[f"{ARCH}.block_count"].contents())
        cfg["mtp"] = {"layers": list(range(blocks - nextn, blocks)), "gguf": mtp,
                      **({"gguf_device": cfg["mtp"]["gguf_device"]} if (cfg.get("mtp") or {}).get("gguf_device") else {})}
        for t in r.tensors:   # the head's own tensors (token_embd / output: the target's)
            if t.name not in T:
                T[t.name] = {"type": t.tensor_type.name.lower(), "shape": [int(x) for x in t.shape]}
    else:
        cfg.pop("mtp", None)
    return cfg


def generic_from_gguf(path):
    """The GEOMETRY fields of a qwen4exp GGUF (port.sh's `arch` helper decides template vs generic from them)."""
    import gguf
    r = gguf.GGUFReader(path)
    f = lambda k, d=None: (lambda x: list(x) if isinstance(x, (list, tuple)) else x)(r.fields[k].contents()) if k in r.fields else d
    cfg = {"arch": ARCH, "hidden": f(f"{ARCH}.embedding_length"), "layers": f(f"{ARCH}.block_count"),
           "heads": f(f"{ARCH}.attention.head_count"), "kv_heads": f(f"{ARCH}.attention.head_count_kv"),
           "head_dim": f(f"{ARCH}.attention.key_length"), "vocab": len(r.fields["tokenizer.ggml.tokens"].data),
           "rope_dims": f(f"{ARCH}.rope.dimension_count"), "gguf": path}
    arch_meta(cfg)
    return cfg


def arch_meta(cfg):
    """cfg["arch_meta"] (inspect_gguf.py writes it), else read from the GGUF header: an llm_config.json written before the
    generator existed (a published catalog card being regenerated) has none."""
    if not cfg.get("arch_meta"):
        import gguf
        r = gguf.GGUFReader(cfg["gguf"])
        cfg["arch_meta"] = {k[len(ARCH) + 1:]: (lambda v: list(v) if isinstance(v, (list, tuple)) else v)(f.contents())
                            for k, f in r.fields.items() if k.startswith(ARCH + ".")}
    return cfg["arch_meta"]


def check(cfg):
    """Exit with every geometry field and tensor format the templates do not cover."""
    meta = arch_meta(cfg)
    bad = geometry_misses(cfg)
    ratios = {r for r in meta.get("attention.compress_ratios") or [] if r}
    if ratios != {4}:
        bad.append(f"meta:attention.compress_ratios: {sorted(ratios)} (templates: 4)")
    for name, t in (cfg.get("tensors") or {}).items():
        role = re.sub(r"^blk\.\d+\.", "", name)
        allowed = FORMATS.get(role, FORMATS_DEFAULT)
        if t["type"] not in allowed:
            bad.append(f"{name}: {t['type']} (templates decode {sorted(allowed)})")
    if bad:
        sys.exit("qwen4exp generator: the templates are specialised to the Flash-Next geometry; parameterise them for:\n  "
                 + "\n  ".join(bad[:40]) + ("\n  ..." if len(bad) > 40 else ""))


# F32 tensors the templates pack to BF16 in place at load (program/weights.loom, flash_next_prepare_bf16): exact only
# when every value is BF16-representable (the low 16 bits of each F32 are zero), which build() checks on the data.
BF16_PACKED = re.compile(r"blk\.\d+\.(ffn_gate_inp|ffn_gate_inp_shexp|ssm_alpha|ssm_beta)\.weight")


def check_bf16_packed(paths):
    """Exit when a tensor program/weights.loom packs to BF16 has a value BF16 cannot hold (the packing truncates)."""
    import gguf
    import numpy as np
    bad = []
    for path in paths:
        for t in gguf.GGUFReader(path).tensors:
            if BF16_PACKED.fullmatch(t.name):
                if t.tensor_type != gguf.GGMLQuantizationType.F32:
                    bad.append(f"{t.name}: {t.tensor_type.name} (templates: F32)")
                elif np.any(np.asarray(t.data).view(np.uint32) & 0xFFFF):
                    bad.append(f"{t.name}: not BF16-exact")
    if bad:
        sys.exit("qwen4exp generator: weights.loom packs these F32 tensors to BF16 at load, which would round them:\n  "
                 + "\n  ".join(bad[:40]))


def config_loom(cfg):
    """program/config.loom with the checkpoint's PLE hash constants (the rest of the file is the template's)."""
    meta = cfg["arch_meta"]
    text = open(os.path.join(TEMPLATE, "program", "config.loom"), encoding="utf-8").read()
    lines = [f"config.def @flash_next.ple.eos = {int(meta['ple.eos_token_id'])} : i32\n"]
    for i, m in enumerate(meta["ple.layer_multipliers"]):
        lines.append(f"config.def @flash_next.ple.multiplier_{i} = {int(m)} : i64\n")
    for i, (p, o) in enumerate(zip(meta["ple.head_vocab_sizes"], meta["ple.head_offsets"])):
        lines.append(f"config.def @flash_next.ple.prime_{i} = {int(p)} : i64\n")
        lines.append(f"config.def @flash_next.ple.offset_{i} = {int(o)} : i32\n")
    block = "\n".join(lines)
    start = text.index("config.def @flash_next.ple.eos")
    end = text.index("\n// ", start)   # the next commented definition after the PLE block
    text = text[:start] + block + text[end:]
    if "expert_prefill" in cfg:   # routed-expert prefill design (kernel/expert_matrix.loom): 0 original, 1/2 lane-resident
        design = int(cfg["expert_prefill"])
        if design not in (0, 1, 2):
            sys.exit(f"qwen4exp: expert_prefill must be 0, 1 or 2, not {design}")
        text = re.sub(r"(config\.def @flash_next\.expert_prefill = )\d+", rf"\g<1>{design}", text)
    return text


def tensor_bytes(t):
    import gguf
    block, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[t["type"].upper()]]
    n = 1
    for d in t["shape"]:
        n *= d
    return n // block * size


def gguf_tensors(path):
    import gguf
    return {t.name: {"type": t.tensor_type.name.lower(), "shape": [int(x) for x in t.shape]} for t in gguf.GGUFReader(path).tensors}


def memory(cfg, mtp_gguf=None, mmproj=None):
    """The package's memory figures (catalog.build's `memory` block): resident weights, KV and recurrent state."""
    T = cfg["tensors"]
    template = json.load(open(os.path.join(TEMPLATE, "model.json"), encoding="utf-8"))
    state = template["services"]["chat"]["constraints"]["state_storage"]
    mem = {"resident_weights_bytes": sum(tensor_bytes(t) for n, t in T.items() if n != PLE_TABLE),
           "kv_bytes_per_position": state["kv_bytes_per_pooled_token"],
           "recurrent_bytes_per_row": state["recurrent_endpoint_bytes"],
           "workspace_gib": 4, "over_cap": True,
           "note": f"the {tensor_bytes(T[PLE_TABLE]) / 2**30:.1f} GiB {PLE_TABLE} table is read on demand into a bounded row cache, not resident"}
    if mtp_gguf:   # the head's own tensors; token_embd/output share the target's storage (same parameter identities)
        M = gguf_tensors(mtp_gguf)
        mem["mtp_weights_bytes"] = sum(tensor_bytes(t) for n, t in M.items() if n not in ("token_embd.weight", "output.weight"))
        mem["mtp_kv_bytes_per_position"] = state["mtp_cache_bytes_per_pooled_token"]
    if mmproj:
        mem["vision_weights_bytes"] = sum(tensor_bytes(t) for t in gguf_tensors(mmproj).values())
    return mem


def meta_for(cfg, gguf_dir):
    """The catalog.json-shaped description catalog.build consumes, derived from the checkpoint."""
    import glob

    def sibling(pattern):   # the repo's MTP head / projector, linked next to the GGUF by port.sh (one candidate only)
        found = sorted(glob.glob(os.path.join(gguf_dir, pattern)))
        return found[0] if len(found) == 1 else None
    mtp = (cfg.get("mtp") or {}).get("gguf") or sibling("mtp-*.gguf")
    mtp = mtp if mtp and os.path.exists(mtp) else (os.path.join(gguf_dir, os.path.basename(mtp)) if mtp else None)
    if mtp and not os.path.exists(mtp):   # the config names the other form of the head (shared / full): use the one port.sh linked
        mtp = sibling("mtp-*.gguf") or mtp
    vis = cfg.get("vision") or {}
    mmproj = vis.get("mmproj") or sibling("mmproj-*.gguf")
    mmproj = mmproj if mmproj and os.path.exists(mmproj) else (os.path.join(gguf_dir, os.path.basename(mmproj)) if mmproj else None)
    have_mtp, have_vis = bool(mtp and os.path.exists(mtp)), bool(mmproj and os.path.exists(mmproj))
    m = {"variant": VARIANTS[False, False][0], "preset": VARIANTS[False, False][1],
         "memory": memory(cfg, mtp if have_mtp else None, mmproj if have_vis else None),
         "sdk": kit_source.sdk_pin(os.path.dirname(HERE)), "prefill_capacity": cfg.get("prefill_capacity") or 4096,
         "serve": {"args": ["--pool_backing=fixed"], "committed_bytes": 97000000000},
         # the templates' chat program (shared/program/text/qwen3_8/chat.loom) starts with thinking off unless the request
         # sets enable_thinking, while the Jinja template (llama.cpp, the goldens) starts on: the gates request it explicitly
         "loom_thinking_default": False}
    if have_mtp:
        m["mtp_variant"], m["mtp_preset"] = VARIANTS[True, False]
    if have_vis:
        v, p = VARIANTS[False, True]
        m["vision"] = {"variant": v, "preset": p,
                       "block": {"family": "qwen3vl_merger", "img_begin": "<|vision_start|>", "img_end": "<|vision_end|>", "mrope": True}}
        if have_mtp:
            m["vision"]["mtp_variant"], m["vision"]["mtp_preset"] = VARIANTS[True, True]
    return m, mtp if have_mtp else None, mmproj if have_vis else None


def build(a, cfg, tokenizer):
    """build.py's entry for arch qwen4exp: writes a.package (catalog.build does the package plumbing)."""
    import catalog
    check(cfg)
    gguf_dir = os.path.dirname(os.path.abspath(cfg["gguf"]))
    meta, mtp, mmproj = meta_for(cfg, gguf_dir)
    weights = catalog.split_parts(os.path.abspath(cfg["gguf"])) + ([mtp] if mtp else [])
    if all(os.path.exists(path) for path in weights):   # a missing part gets catalog.build's own message below
        check_bf16_packed(weights)
    files = {"model": [os.path.basename(p) for p in catalog.split_parts(os.path.abspath(cfg["gguf"]))],
             "draft": [os.path.basename(mtp)] if mtp else [], "vision": [os.path.basename(mmproj)] if mmproj else []}

    def post(pkg, card, bench):
        with open(os.path.join(pkg, "program", "config.loom"), "w", encoding="utf-8", newline="\n") as f:
            f.write(config_loom(cfg))
        bench.pop("catalog", None)   # regenerated from a catalog card's config: the package is generated now
        bench["family"] = {"name": ARCH, "source": SOURCE, "variant": bench.pop("_variant"), "preset": bench.pop("_preset"),
                           "draft_kinds": ["mtp"] if mtp else [], "memory": meta["memory"]}
        if mtp and (bench.get("draft") or {}).get("kind") == "mtp":   # a draft-off build (SPEC=off) records no drafter
            bench["mtp"] = {"gguf": mtp, "layers": (cfg.get("mtp") or {}).get("layers", [])}
        elif not (bench.get("draft") or {}).get("kind"):
            bench.pop("mtp", None)   # carried over from a published drafting card's config
            bench.pop("serve", None)   # the drafting package's serve flags (catalog.py writes them for the MTP variant only)

    catalog.build(a, cfg, TEMPLATE, tokenizer, cat=meta, port_files=files, key=None, post=post)


# The sidecar weight files the templates use: the Q8_0 MTP head (variant *-mtp) and the BF16 projector (variant *-vision).
# port.sh fetches them next to the GGUF (SPEC=off / VISION=0 leave them out). The MTP head comes in two forms with the same
# blk.48 tensors: MTP/mtp-*-shared-Q8_0.gguf (nextn_shared_target_tensors: no token_embd/output copies; its nextn
# compress ratio is written as 0, the converters' placeholder for the same ratio-4 indexer) and the full mtp-*-Q8_0.gguf
# (repeats the target's token_embd/output). The templates read token_embd/output from the target either way, so the
# shared file is preferred (1.35 GB less to fetch); the full file is used when a repo has only that.
SIDECARS = {"draft": r"(MTP/)?mtp-[^/]*Q8_0\.gguf", "vision": r"mmproj-BF16\.gguf"}
# The generic path (another geometry, e.g. a ggml-org repo): the MTP head quantised like the checkpoint (QUANT: the
# checkpoint's file-name suffix, e.g. Q4_K_M); the projector is the standard vision step's (add_vision.py).
SIDECARS_GENERIC = {"draft": r"mtp-[^/]*-{quant}\.gguf"}
PREFER = {"draft": lambda n: ("-shared-" not in n, n)}


def main(argv):
    """port.sh's helpers: `arch GGUF` prints qwen4exp when this generator's templates build the GGUF, qwen4exp-generic for
    another qwen4exp geometry (the generic generator); `sidecars REPO [--generic QUANT] [draft] [vision]` the repo files to fetch; `pin OUT.json` writes the SDK pin (ensure_sdk.sh reads it before anything is built)."""
    if len(argv) == 2 and argv[0] == "arch":
        import gguf
        f = gguf.GGUFReader(argv[1]).fields.get("general.architecture")
        if f is not None and f.contents() == ARCH:   # qwen4exp-generic: another geometry, built by the generic generator
            print(ARCH if applies(generic_from_gguf(argv[1])) else ARCH + "-generic")
        else:
            print("")
    elif len(argv) >= 2 and argv[0] == "sidecars":
        import urllib.request
        kinds, rev, quant = argv[2:], "main", None
        if kinds[:1] == ["--revision"]:
            rev, kinds = kinds[1], kinds[2:]
        if kinds[:1] == ["--generic"]:
            quant, kinds = kinds[1], kinds[2:]
        tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{argv[1]}/tree/{rev}?recursive=true", timeout=60))
        names = [f["path"] for f in tree if f.get("type") == "file"]
        for kind in kinds or list(SIDECARS):
            if quant is not None:
                if kind not in SIDECARS_GENERIC:
                    continue
                pat = SIDECARS_GENERIC[kind].format(quant=re.escape(quant))
            else:
                pat = SIDECARS[kind]
            hit = sorted((n for n in names if re.fullmatch(pat, n)), key=PREFER.get(kind, lambda n: n))
            print(*hit[:1])
    elif len(argv) == 2 and argv[0] == "pin":
        json.dump({"sdk": kit_source.sdk_pin(os.path.dirname(HERE))}, open(argv[1], "w"), indent=1)
    else:
        sys.exit("usage: gen_qwen4exp.py arch GGUF | sidecars REPO [--revision REV] [--generic QUANT] [draft] [vision] | pin OUT.json")


if __name__ == "__main__":
    main(sys.argv[1:])
