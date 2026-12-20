"""Finds and downloads a DFlash/DFlash2 drafter GGUF for a ported model (port.sh runs it after inspect).

usage: find_drafter.py CFG.json TARGET_REPO [--download] [--repo ORG/NAME[:FILE]]
Prints DRAFTER_RESULT {"gguf": path | null, "repo": ..., "file": ..., "reason": ...} and, with --download, records
cfg["drafter"] = {"gguf", "repo", "file"} in CFG.json.

Candidates are HF repos named after the target's base model with "DFlash" in the name and GGUF files (z-lab, the
DFlash authors, first; then by downloads). A candidate is accepted only when its header (HTTP range read; nothing
large is downloaded until one passes) says: arch dflash, the target's hidden size, tap layers inside the target's
trunk, the target's vocabulary size, a mask token, tensor formats the starter's kernels support (Q4_K/Q5_K/Q6_K/Q8_0,
F32, and BF16/F16 as published: some vendors publish only a BF16 drafter), and no drafter feature the kernels lack
(reduced draft vocabulary, shared K/V, ...). DSpark drafters (a DFlash backbone plus a Markov head; dspark-*.gguf in the
target's own GGUF repo is searched first) are accepted without the rnn head variant. A BF16/F16 drafter is used as-is by default, so the package's model.json
references the vendor's own file (loom-fetch resolves it to the vendor repo; no converted weights to host).
--requantize (or DRAFTER_REQUANT=1) instead writes a Q8_0 copy next to CFG.json (half the bytes per proposal, but a
local file a published card cannot reference). A drafter already in the HF cache is used as is (any revision); otherwise the
preferred quant is Q4_K_M, then Q5_K_M, Q6_K, Q8_0, BF16/F16. Repos are searched by the base model's name (the GGUF repo
without -GGUF, its general.name, the name without an -Instruct suffix) and ranked: same model name first, z-lab (the DFlash
authors) next, then downloads. Whether the drafter is worth using is decided later by measurement (draft/tune.py): a
drafter that does not speed decoding up is not selected.

Gemma-4 family targets (cfg arch gemma4) also get a Gemma-4 "assistant" (GGUF arch gemma4-assistant, Gemma 4's own
multi-token-prediction head, draft/gen_assist.py): the target's own GGUF repo is searched first for mtp-*.gguf (Unsloth's
QAT repos ship the exact-QAT assistant there), then repos named "<model>-assistant" by the base name and, since assistants
are published for the Google base models, by "gemma-4 assistant"; one is accepted when its header matches the target
(output width = hidden size, vocabulary, KV heads per layer kind, head dims) and recorded as cfg["assistant"].
Prints ASSISTANT_RESULT {...} too.
"""
import argparse
import json
import os
import re
import struct
import sys
import urllib.request

SUPPORTED = {"F32", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "BF16", "F16"}   # DFlash drafters (BF16/F16: f32-activation matvec, f16 GEMM)
ASSIST_SUPPORTED = {"F32", "Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}   # Gemma-4 assistants (gen_assist.py; Q4_0: the QAT ones)
REQUANT = {"BF16", "F16"}       # converted to Q8_0 on download only with --requantize (requantize())
QUANT_ORDER = ["Q4_K_M", "Q4_K", "Q5_K_M", "Q5_K", "Q6_K", "Q8_0", "BF16", "F16"]   # read on every proposal: lighter first
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
         13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
         22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}


def header(repo, path, nbytes=24_000_000):
    """GGUF metadata and tensor infos from the first bytes of a remote file."""
    url = f"https://huggingface.co/{repo}/resolve/main/{path}"
    data = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes - 1}"}), timeout=60).read()
    o = 4
    def rd(fmt):
        nonlocal o
        v = struct.unpack_from(fmt, data, o); o += struct.calcsize(fmt); return v[0]
    def rs():
        nonlocal o
        n = rd("<Q"); s = data[o:o + n].decode("utf8", "replace"); o += n; return s
    sizes = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    def val(t, keep=True):
        if t == 8:
            return rs()
        if t == 9:
            et, n = rd("<I"), rd("<Q")
            v = [val(et) for _ in range(n)]
            return v if n <= 64 else {"len": n}
        return rd(sizes[t])
    rd("<I"); nt = rd("<Q"); nk = rd("<Q")
    kv = {}
    for _ in range(nk):
        k = rs(); t = rd("<I"); kv[k] = val(t)
    tensors = {}
    for _ in range(nt):
        n = rs(); nd = rd("<I"); dims = [rd("<Q") for _ in range(nd)]; tt = rd("<I"); rd("<Q")
        tensors[n] = (TYPES.get(tt, str(tt)), dims)
    return kv, tensors


def base_name(cfg, target_repo):
    name = (cfg.get("name") or "").strip()
    repo = target_repo.split("/")[-1]
    repo = re.sub(r"(?i)[-_]?(gguf|mtp|instruct-gguf)$", "", repo)
    repo = re.sub(r"(?i)[-_]?gguf$", "", repo)
    # prefer the repo name (it carries size/variant), fall back to general.name
    return repo or name.replace(" ", "-")


def _norm(name):
    """Model name without org, drafter/format suffixes and separators: 'nvidia/X-4GB-DFlash' -> 'x4gb'."""
    n = name.split("/")[-1].lower()
    n = re.sub(r"(dflash\d*|dspark|gguf|mtp)", "", n)
    return re.sub(r"[^a-z0-9.]", "", n)


def candidates(base, names=()):
    """DFlash repos for the base model. HF search is a substring match on the repo id, so the base name alone also
    finds vendor variants (nvidia/<base>-4GB-DFlash); the header check decides compatibility."""
    from huggingface_hub import HfApi
    api = HfApi()
    seen, out = set(), []
    stems = [base, base.split("-Instruct")[0], *names]
    queries = []
    for st in dict.fromkeys(x for x in stems if x):
        queries += [f"{st}-DFlash", st]
    for q in dict.fromkeys(queries):
        try:
            found = list(api.list_models(search=q, limit=100, sort="downloads"))
        except Exception:  # noqa: BLE001
            continue
        for m in found:
            if m.id in seen or not any(k in m.id.lower() for k in ("dflash", "dspark")):
                continue
            seen.add(m.id)
            out.append(m)
    want = {_norm(x) for x in stems if x}
    def key(m):
        exact = _norm(m.id) in want
        return (0 if exact else 1, 0 if m.id.lower().startswith("z-lab/") else 1, -(m.downloads or 0))
    return sorted(out, key=key)


def cached(repo):
    """{file: path} of this repo's GGUFs in the HF cache (any revision), as pick_gguf.py."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pick_gguf import cached_files
    return cached_files(repo)


def pick_file(api, repo):
    have = cached(repo)
    files = [s.rfilename for s in api.model_info(repo).siblings if s.rfilename.endswith(".gguf") and not re.search(r"-of-\d", s.rfilename)]
    files += [f for f in have if f not in files]
    def rank(f):
        u = f.upper()
        for i, q in enumerate(QUANT_ORDER):
            if q in u:
                return i
        return len(QUANT_ORDER)
    files = [f for f in files if rank(f) < len(QUANT_ORDER)]
    return sorted(files, key=lambda f: (f not in have, rank(f)))


def check(cfg, kv, tensors):
    a = lambda k, d=None: kv.get(f"dflash.{k}", d)
    if kv.get("general.architecture") != "dflash":
        return "not arch dflash"
    if a("embedding_length") != cfg["hidden"]:
        return f"hidden {a('embedding_length')} != {cfg['hidden']}"
    taps = a("target_layers") or []
    if not taps or max(taps) > cfg["layers"] or min(taps) < 1:
        return f"tap layers {taps} outside the {cfg['layers']}-layer trunk"
    if kv.get("tokenizer.ggml.mask_token_id") is None:
        return "no mask token"
    unsupported = [what for what, present in (
        ("a reduced draft vocabulary (d2t)", "d2t" in tensors),
        ("its own token embedding / head", "token_embd.weight" in tensors or "output.weight" in tensors),
        ("shared K/V (no attn_v)", "blk.0.attn_k.weight" in tensors and "blk.0.attn_v.weight" not in tensors),
        ("attention sinks", "blk.0.attn_sinks.weight" in tensors),
        ("a lilicorr scorer", any(n.startswith("lilicorr") for n in tensors)),
        # DSpark: the plain Markov head (markov_w1/w2, optional w2 bias and confidence head) is implemented; its rnn
        # variant (joint_proj, markov_ctx_*: Inkling-2) and learned mask embeddings are not
        ("a DSpark rnn Markov head", any(n.startswith(("joint_proj", "markov_ctx")) for n in tensors) or bool(a("has_markov_context"))),
        ("DSpark mask embeddings", "mask_embd.weight" in tensors),
        ("a Markov head of another vocabulary", "markov_w1.weight" in tensors
         and (tensors["markov_w1.weight"][1][-1] != cfg["vocab"] or tensors.get("markov_w2.weight", ("", [0]))[1][-1] != cfg["vocab"])),
        ("a Markov head on scaled or softcapped logits", "markov_w1.weight" in tensors
         and bool(a("logit_scale") or a("final_logit_softcapping") or cfg.get("logit_scale") or cfg.get("logit_softcap") or cfg.get("logit_divisor"))),
        ("hyper-connections (DSpark)", bool(kv.get("dflash.hyper_connection_count") or kv.get("dflash.hc_mult"))),
        ("an attention value scale", bool(a("attention.value_scale"))),
        ("a causal draft block", a("attention.causal") is True),
    ) if present]
    if unsupported:
        return "drafter uses " + ", ".join(unsupported) + " (not implemented by draft/gen_dflash.py)"
    toks = kv.get("tokenizer.ggml.tokens")
    n = toks.get("len") if isinstance(toks, dict) else (len(toks) if toks else None)
    if n is not None and abs(n - cfg["vocab"]) > 0 and n > cfg["vocab"]:
        return f"vocabulary {n} > target {cfg['vocab']}"
    bad = sorted({t for t, _ in tensors.values()} - SUPPORTED)
    if bad:
        return f"tensor formats {bad} not supported"
    if (a("attention.key_length") or 0) not in (64, 128, 256):
        return f"head_dim {a('attention.key_length')}"
    return None


def requantize(src, dst):
    """Copy a DFlash GGUF with its BF16/F16 matrices as Q8_0 (vectors and odd shapes as F32): the starter's
    kernels decode Q8_0, and the drafter, read on every proposal, gets half the bytes of BF16."""
    import numpy as np
    import gguf
    r = gguf.GGUFReader(src)
    w = gguf.GGUFWriter(dst, r.fields["general.architecture"].contents())
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        t = f.types[0]
        if t == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, f.contents(), t, sub_type=f.types[-1])
        else:
            w.add_key_value(k, f.contents(), t)
    Q = gguf.GGMLQuantizationType
    for t in r.tensors:
        shape = [int(x) for x in t.shape]                 # ggml order: shape[0] is the row length
        if t.tensor_type in (Q.BF16, Q.F16):
            if t.tensor_type == Q.BF16:
                v = (np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                v = np.asarray(t.data).view(np.float16).astype(np.float32)
            v = v.reshape(list(reversed(shape)))
            if len(shape) >= 2 and shape[0] % 32 == 0:
                w.add_tensor(t.name, gguf.quants.quantize(v, Q.Q8_0), raw_dtype=Q.Q8_0)   # byte-shaped rows
            else:
                w.add_tensor(t.name, v)
        else:
            w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return dst


def check_assistant(cfg, kv, tensors):
    a = lambda k, d=None: kv.get(f"gemma4-assistant.{k}", d)
    if kv.get("general.architecture") != "gemma4-assistant":
        return "not arch gemma4-assistant"
    want = {"embedding_length_out": cfg["hidden"],
            "attention.key_length": cfg["head_dim"], "attention.key_length_swa": cfg.get("head_dim_swa") or cfg["head_dim"]}
    for k, v in want.items():
        if a(k) != v:
            return f"{k} {a(k)} != target {v}"
    # KV heads per layer kind: one number (E2B/E4B), or one per layer (26B-A4B / 31B: sliding 16, full 4 on the 31B)
    kv, swa = a("attention.head_count_kv"), a("attention.sliding_window_pattern") or []
    kvl = kv if isinstance(kv, list) else [kv] * max(len(swa), 1)
    kinds = [sorted({kvl[i] for i in range(len(kvl)) if i < len(swa) and bool(swa[i]) == s}) for s in (True, False)]
    have = (kinds[0] or kinds[1] or sorted(set(kvl)), kinds[1] or kinds[0] or sorted(set(kvl)))
    target = ([cfg["kv_heads"]], [cfg.get("kv_heads_global") or cfg["kv_heads"]])
    if have != target:
        return f"KV heads (sliding, full) {have} != target {target}"
    emb = tensors.get("token_embd.weight")
    if not emb or emb[1][-1] != cfg["vocab"]:
        return f"vocabulary {emb[1][-1] if emb else None} != target {cfg['vocab']}"
    bad = sorted({t for t, _ in tensors.values()} - ASSIST_SUPPORTED)
    if bad:
        return f"tensor formats {bad} not supported"
    if any(n.startswith(("masked_embd", "blk.0.attn_k.")) for n in tensors):
        return "masked-embedding head or own K/V (not implemented by draft/gen_assist.py)"
    return None


def find_assistant(cfg, target_repo, api, download, tried):
    """A Gemma-4 assistant for a gemma4-family target, or None (and the reason)."""
    if cfg.get("arch") != "gemma4":
        return None, "target is not a gemma4-family model"
    # The target's own GGUF repo first: Unsloth's QAT repos ship the exact-QAT assistant as mtp-<model>.gguf (root, what
    # llama.cpp's -hf auto-discovery loads) and MTP/mtp-<model>-<QUANT>.gguf.
    try:
        own = [x.rfilename for x in api.model_info(target_repo).siblings if re.match(r"(?i)(MTP/)?mtp-.*\.gguf$", x.rfilename)]
    except Exception as e:  # noqa: BLE001
        own = []
        tried.append(f"{target_repo}: {e}")
    own.sort(key=lambda f: (0 if "/" not in f else 1 if "Q4_0" in f.upper() else 2 if "Q8_0" in f.upper() else 3))   # the root (recommended) file first
    for f in own[:3]:
        try:
            kv, tensors = header(target_repo, f)
        except Exception as e:  # noqa: BLE001
            tried.append(f"{target_repo}/{f}: header {e}"); continue
        why = check_assistant(cfg, kv, tensors)
        if why:
            tried.append(f"{target_repo}/{f}: {why}"); continue
        out = {"repo": target_repo, "file": f, "gguf": None}
        if download:
            from huggingface_hub import hf_hub_download
            out["gguf"] = cached(target_repo).get(f) or hf_hub_download(target_repo, f)
        return out, "ok"
    base = base_name(cfg, target_repo)
    seen, found = set(), []
    for q in dict.fromkeys([f"{base}-assistant", base.split("-Instruct")[0] + "-assistant", "gemma-4 assistant", "gemma-4-assistant"]):
        try:
            for m in api.list_models(search=q, limit=100, sort="downloads"):
                if m.id not in seen and "assistant" in m.id.lower() and "gguf" in m.id.lower():
                    seen.add(m.id); found.append(m)
        except Exception:  # noqa: BLE001
            pass
    want = _norm(base)
    found.sort(key=lambda m: (0 if want and want in _norm(m.id) else 1, -(m.downloads or 0)))
    for m in found[:12]:
        try:
            files = [x.rfilename for x in api.model_info(m.id).siblings if x.rfilename.endswith(".gguf")]
        except Exception as e:  # noqa: BLE001
            tried.append(f"{m.id}: {e}"); continue
        have = cached(m.id)
        files.sort(key=lambda f: (f not in have, 0 if "Q8_0" in f.upper() else 1))   # tiny: keep the drafter accurate
        for f in files[:2]:
            try:
                kv, tensors = header(m.id, f)
            except Exception as e:  # noqa: BLE001
                tried.append(f"{m.id}/{f}: header {e}"); continue
            why = check_assistant(cfg, kv, tensors)
            if why:
                tried.append(f"{m.id}/{f}: {why}"); continue
            out = {"repo": m.id, "file": f, "gguf": None}
            if download:
                from huggingface_hub import hf_hub_download
                out["gguf"] = have.get(f) or hf_hub_download(m.id, f)
            return out, "ok"
    return None, "no compatible Gemma-4 assistant found"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("target_repo")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--repo", default=None, help="use this drafter repo[:file] instead of searching")
    ap.add_argument("--requantize", action="store_true", default=os.environ.get("DRAFTER_REQUANT", "") not in ("", "0"),
                    help="convert a BF16/F16 drafter to a local Q8_0 copy (default: use the published file as-is, "
                         "which a published package can reference)")
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    result = {"gguf": None, "repo": None, "file": None, "reason": "no DFlash drafter found"}
    tried = []
    if a.repo:
        r, _, f = a.repo.partition(":")
        repos = [(r, [f] if f else pick_file(api, r))]
    else:
        base = base_name(cfg, a.target_repo)
        names = [(cfg.get("name") or "").strip().replace(" ", "-")]
        repos = [(m.id, None) for m in candidates(base, names)][:8]
        # A DSpark drafter the target's own GGUF repo ships next to the model (llama.cpp's layout, dspark-*.gguf from the
        # model maker) comes first: it is made for exactly this model. (Own-repo dflash-*.gguf files are not searched here.)
        try:
            own = [s.rfilename for s in api.model_info(a.target_repo).siblings if re.match(r"(?i)dspark[-_].*\.gguf$", s.rfilename)]
        except Exception as e:  # noqa: BLE001
            own = []
            tried.append(f"{a.target_repo}: {e}")
        if own:
            have = cached(a.target_repo)
            own.sort(key=lambda f: (f not in have, next((i for i, q in enumerate(QUANT_ORDER) if q in f.upper()), len(QUANT_ORDER))))
            repos.insert(0, (a.target_repo, own))
    for repo, files in repos:
        try:
            files = files or pick_file(api, repo)
        except Exception as e:  # noqa: BLE001
            tried.append(f"{repo}: {e}"); continue
        for f in files[:3]:
            try:
                kv, tensors = header(repo, f)
            except Exception as e:  # noqa: BLE001
                tried.append(f"{repo}/{f}: header {e}"); continue
            why = check(cfg, kv, tensors)
            if why:
                tried.append(f"{repo}/{f}: {why}"); continue
            result = {"gguf": None, "repo": repo, "file": f, "reason": "ok",
                      "kind": "dflash2" if "blk.0.attn_conv_proj.weight" in tensors else "dspark" if "markov_w1.weight" in tensors else "dflash",
                      "block_size": kv.get("dflash.block_size"),
                      "requantize": (sorted({t for t, _ in tensors.values()} & REQUANT) or None) if a.requantize else None}
            break
        if result["repo"]:
            break
    if result["repo"] and a.download:
        result["gguf"] = cached(result["repo"]).get(result["file"]) or hf_hub_download(result["repo"], result["file"])
        if result["requantize"]:
            out = os.path.join(os.path.dirname(os.path.abspath(a.cfg)), "drafter", re.sub(r"(?i)[-_.]?(bf16|f16)?\.gguf$", "", result["file"]) + "-Q8_0.gguf")
            if not os.path.exists(out):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                print(f"requantizing {result['file']} ({'/'.join(result['requantize'])}) to Q8_0: {out}")
                requantize(result["gguf"], out + ".tmp")
                os.replace(out + ".tmp", out)
            result["gguf"] = out
        cfg["drafter"] = {"gguf": result["gguf"], "repo": result["repo"], "file": result["file"]}
        json.dump(cfg, open(a.cfg, "w"), indent=1)
    assistant, why = find_assistant(cfg, a.target_repo, api, a.download, tried)
    if assistant and a.download:
        cfg = json.load(open(a.cfg))
        cfg["assistant"] = assistant
        json.dump(cfg, open(a.cfg, "w"), indent=1)
    for t in tried:
        print("skip", t)
    print("DRAFTER_RESULT", json.dumps(result))
    print("ASSISTANT_RESULT", json.dumps(assistant or {"reason": why}))


if __name__ == "__main__":
    main()
