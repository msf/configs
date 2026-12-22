#!/bin/bash
# One command from a Hugging Face GGUF repo to a served, tested Loom package.
# usage: [LOOM_ROOT=~/loom] [CATALOG=DIR|EXAMPLE] port.sh ORG/REPO[:FILE.gguf] WORKDIR [PORT] [MEMORY_GIB] [MODEL_ID]
#   positional: PORT (default 8160), MEMORY_GIB (default auto, see build.py --memory-gib), e.g. port.sh org/repo ~/work/m 8260 40
#   0. starts the end-to-end clock (WORKDIR/.e2e_start, unless it exists): qualify.sh sizes the
#      optimization budget from it
#   1. the GGUF (FILE, else pick_gguf.py: Q4_K_M by default, from the HF cache (or the repo that has it cached), formats the starter decodes
#      and that fits twice in GPU memory; header-only probe) and the base model's tokenizer.json
#   1b. find_reference.py: the best CATEGORY A loom-fun package (same architecture and family first; cards made by
#      the current skill only) -> WORKDIR/reference.json; its reference example kit is applied when it has one.
#      REFERENCE=off skips it, REFERENCE=loom-fun/REPO picks one
#   2. inspect_gguf.py: config + chat block derived from the template and verified (stops on any FAIL); then the
#      reference fills what inspect left open (cfg["reference"] records it; tune.py takes its drafting as a prior)
#   3. build.py at the native context, fitted to MEMORY_GIB
#   4. serve.sh (state in WORKDIR/state), kernel unit tests, smoke test (chat, thinking off, a tool call)
# CATALOG=DIR|EXAMPLE: the programs are a hand-written catalog package (DIR holds catalog.json + the package; EXAMPLE
#   names a reference kit that carries one, e.g. qwen4exp), not generated. Same stages, except: the GGUF files, their
#   revision and the tokenizer come from catalog.json (ORG/REPO:FILE overrides the file; REPO "catalog" = its repo),
#   no reference/vision/drafter lookup, build.py hands over to catalog.py, no generated kernel tests (the catalog's
#   are its own), and the Loom SDK is the one catalog.json pins (loom-setup/scripts/ensure_sdk.sh).
# WORKDIR/loom_root names the Loom install used (export it as LOOM_ROOT for qualify.sh, gates.sh, finalize.sh).
# Prints PORT_RESULT {...} with the package, model id, context and memory_bytes; the server keeps
# running (stop: LOOM_SERVE_STATE=WORKDIR/state stop.sh port). Exit codes: 2 download, 3 chat
# template needs a hand-written block, 4 build/serve, 5 kernel tests, 6 smoke test.
# DRY_RUN=1: stages 1-2 only, CPU, no weights (an uncached GGUF is a header-only sparse stub): which reference and kit a
# port would start from and whether inspect passes; prints DRY_RUN_RESULT {...}.
# STOP_AFTER=build: stages 1-3 (no serve, no GPU): the package is built, PORT_RESULT is printed, exit 0.
# Then run loom-benchmark/scripts/qualify.sh (or gates.sh). After hand-fixing cfg.json (exit 3), resume
# with FROM=build port.sh ORG/REPO WORKDIR [PORT] [MEMORY_GIB] [MODEL_ID] (stages 3-6; KIT=DIR uses your kit copy).
set -u
spec=$1; work=$(mkdir -p "$2" && cd "$2" && pwd); port=${3:-8160}; mem_gib=${4:-auto}; model_id=${5:-}
here=$(cd "$(dirname "$0")" && pwd); K=${KIT:-$here/starter}; S=$here/../loom-setup/scripts
export LOOM_KB_ROOT=${LOOM_KB_ROOT:-$here/../loom-kb}   # the choices build.py resolves (a kit copy finds the knowledge base here)
use_root() {   # the Loom install (SDK venv + tools venv) every later stage uses
  root=$1; bin=$root/.tools/bin; [ -d "$bin" ] || bin=$root/.tools/Scripts
  T=$bin/python; venv=$root/.venv; hf=$venv/bin/hf; [ -x "$hf" ] || hf=$venv/Scripts/hf
}
r=$("$S/ensure_sdk.sh" "${LOOM_ROOT:-$HOME/loom}" "$S/../sdk.json") || { echo "STOP: the SDK in loom-setup/sdk.json is not installed"; exit 4; }
use_root "$r"
export LOOM_SERVE_STATE=$work/state PYTHONDONTWRITEBYTECODE=1
repo=${spec%%:*}; file=""; [ "$spec" != "$repo" ] && file=${spec#*:}
cd "$work"
[ -s .e2e_start ] || date +%s > .e2e_start
step() { echo "== $* ($(date +%T))"; }
# A catalog package (hand-written programs): CATALOG=DIR|EXAMPLE builds the kit around it; a resumed port finds it in KIT.
if [ -n "${CATALOG:-}" ] && [ "${FROM:-}" != build ]; then
  rm -rf kit
  if [ -d "$here/reference/${CATALOG%-example}-example" ]; then "$here/reference/apply_example.sh" "$CATALOG" "$work/kit" | tail -1
  else
    "$here/reference/apply_example.sh" starter "$work/kit" | tail -1 && mkdir -p kit/catalog && cp -r "$CATALOG/." kit/catalog/ \
      && python3 kit/kit_source.py write kit --skills-dir "$here"
  fi
  K=$work/kit; export LOOM_KIT=$K
fi
unset CATALOG   # catalog.py finds it in the kit
catalog=""; [ -f "$K/catalog/catalog.json" ] && catalog=$K/catalog
if [ -n "$catalog" ]; then
  IFS='|' read -r crepo crev cfile ctok cextra < <(python3 -I "$K/catalog.py" source "$catalog")
  [ "$repo" != catalog ] || repo=$crepo
  [ -n "$file" ] || file=$cfile
  r=$("$S/ensure_sdk.sh" "$root" "$catalog/catalog.json") || { echo "STOP: the catalog package's SDK is not installed"; exit 4; }
  use_root "$r"
fi
echo "$root" > loom_root
ref=off; refpick=""   # 1b sets them (FROM=build keeps the reference cfg.json already records)

# FROM=build: resume after hand-fixing cfg.json (exit 3): reuse WORKDIR/gguf, tok and cfg.json, run 3-6.
if [ "${FROM:-}" = build ]; then
  gguf=$(ls "$work"/gguf/*.gguf | head -1); [ -f cfg.json ] && [ -f tok/tokenizer.json ] && [ -n "$gguf" ] || { echo "FROM=build needs WORKDIR/cfg.json, tok/tokenizer.json and gguf/"; exit 2; }
  [ -n "$model_id" ] || model_id=$("$T" -c "import json;print(json.load(open('cfg.json')).get('model_id') or '')")
  [ -n "$model_id" ] || { echo "FROM=build: pass MODEL_ID (5th argument)"; exit 2; }
else
step "1/6 download"
# A file already in the HF cache (any revision) is used as is; otherwise it is downloaded into the cache.
pick=$("$T" -I "$K/pick_gguf.py" "$repo" ${file:+--file "$file"}) || { echo "STOP: no usable GGUF in $repo (see above); pass ORG/REPO:FILE.gguf"; exit 2; }
file=$(printf '%s' "$pick" | cut -f1); cached=$(printf '%s' "$pick" | cut -f2)
if [ -n "$cached" ]; then
  echo "using the cached $file ($cached)"
elif [ "${DRY_RUN:-0}" = 1 ]; then
  # Plan only (no GPU, no weights): a header-only sparse stub stands in for the GGUF in stages 1b-2.
  mkdir -p gguf && rm -f "gguf/$(basename "$file")"
  "$T" -I "$K/pick_gguf.py" "$repo" --file "$file" --stub "gguf/$(basename "$file")" || exit 2
  cached=$work/gguf/$(basename "$file")
else
  # Into the shared HF cache (reused by later runs and by llama.cpp tools), symlinked into WORKDIR/gguf.
  "$hf" download "$repo" "$file" ${crev:+--revision "$crev"} > download.log 2>&1; echo "hf exit $?" >> download.log
  cached=$("$T" -I "$here/checkpoint_path.py" from-log download.log "$(basename "$file")") || exit 2
fi
[ -f "$cached" ] || { echo "download of $repo/$file failed (download.log):"; tail -5 download.log 2>/dev/null; exit 2; }
"$T" -I "$here/checkpoint_path.py" link "$cached" "gguf/$(basename "$file")" || exit 2
gguf=$work/gguf/$(basename "$file")
# A split GGUF (NAME-00001-of-0000N.gguf, formats.split_parts): every other part, from the same repo directory.
for pf in $("$T" -I -c "import sys; sys.path.insert(0, sys.argv[1]); import formats; print(*formats.split_parts(sys.argv[2])[1:])" "$K" "$file"); do
  pc=$(dirname "$cached")/$(basename "$pf")
  if [ ! -f "$pc" ] && [ "${DRY_RUN:-0}" = 1 ]; then
    "$T" -I "$K/pick_gguf.py" "$repo" --file "$pf" --stub "gguf/$(basename "$pf")" || exit 2; continue
  elif [ ! -f "$pc" ]; then
    "$hf" download "$repo" "$pf" ${crev:+--revision "$crev"} >> download.log 2>&1
    pc=$("$T" -I "$here/checkpoint_path.py" from-log download.log "$(basename "$pf")") || exit 2
  fi
  [ -f "$pc" ] || { echo "download of $repo/$pf failed (download.log)"; exit 2; }
  "$T" -I "$here/checkpoint_path.py" link "$pc" "gguf/$(basename "$pf")" || exit 2
done
# A catalog package's other weight files (its MTP head), from the snapshot root the GGUF's path is relative to.
for xf in ${cextra:-}; do
  [ "${DRY_RUN:-0}" = 1 ] && continue
  px=${cached%"$file"}$xf
  if [ ! -f "$px" ]; then
    "$hf" download "$repo" "$xf" ${crev:+--revision "$crev"} >> download.log 2>&1
    px=$("$T" -I "$here/checkpoint_path.py" from-log download.log "$(basename "$xf")") || exit 2
  fi
  "$T" -I "$here/checkpoint_path.py" link "$px" "gguf/$(basename "$xf")" || exit 2
done
# A family generator (starter/qwen4exp: arch qwen4exp) builds from its templates: its sidecar weights (Q8_0 MTP head,
# projector) come from the repo root next to the GGUF (SPEC=off / VISION=0 leave them out).
family=$("$T" -I "$K/qwen4exp/gen_qwen4exp.py" arch "$gguf" 2>/dev/null)
# Another qwen4exp geometry (qwen4exp-generic) is built by the generic generator: only its MTP head (mtp-*-<QUANT>.gguf)
# is fetched here; the projector comes through the standard vision step.
if [ "$family" = qwen4exp-generic ]; then
  case "${SPEC:-on}" in off|OFF|Off|0|no|NO|No|false|FALSE|False|none|NONE|None) ;; *)
    if [ "${DRY_RUN:-0}" != 1 ]; then
      quant=$(basename "$gguf" .gguf); quant=${quant##*-}
      for xf in $("$T" -I "$K/qwen4exp/gen_qwen4exp.py" sidecars "$repo" ${crev:+--revision "$crev"} --generic "$quant" draft); do
        px=${cached%"$file"}$xf
        if [ ! -f "$px" ]; then
          "$hf" download "$repo" "$xf" ${crev:+--revision "$crev"} >> download.log 2>&1
          px=$("$T" -I "$here/checkpoint_path.py" from-log download.log "$(basename "$xf")") || exit 2
        fi
        "$T" -I "$here/checkpoint_path.py" link "$px" "gguf/$(basename "$xf")" || exit 2
      done
    fi;;
  esac
  family=""
fi
if [ -n "$family" ] && [ "${DRY_RUN:-0}" != 1 ]; then
  kinds=""; case "${SPEC:-on}" in off|OFF|Off|0|no|NO|No|false|FALSE|False|none|NONE|None) ;; *) kinds=draft;; esac; [ "${VISION:-1}" = 0 ] || kinds="$kinds vision"
  for xf in $([ -n "$kinds" ] && "$T" -I "$K/qwen4exp/gen_qwen4exp.py" sidecars "$repo" ${crev:+--revision "$crev"} $kinds); do
    px=${cached%"$file"}$xf
    if [ ! -f "$px" ]; then
      "$hf" download "$repo" "$xf" ${crev:+--revision "$crev"} >> download.log 2>&1
      px=$("$T" -I "$here/checkpoint_path.py" from-log download.log "$(basename "$xf")") || exit 2
    fi
    "$T" -I "$here/checkpoint_path.py" link "$px" "gguf/$(basename "$xf")" || exit 2
  done
fi
# Prefer the checkpoint's declared base or its publisher. TOKENIZER_REPO selects another reviewed source.
tokrepos=$("$T" - "$gguf" "$repo" <<'EOF'
import re, sys
from urllib.parse import urlparse
from gguf import GGUFReader
r = GGUFReader(sys.argv[1]); out = []
for k, f in r.fields.items():
    if re.fullmatch(r"general\.base_model\.\d+\.repo_url", k):
        url = urlparse(f.contents())
        if url.scheme == "https" and url.netloc == "huggingface.co":
            out.append(url.path.strip("/"))
repo = sys.argv[2]; base = re.sub(r"[-_.]gguf$", "", repo, flags=re.I)
# The GGUF repo's model card names its base model (ggml-org/X-GGUF -> Qwen/X) when the GGUF itself doesn't.
try:
    import json, urllib.request
    bm = (json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=20)).get("cardData") or {}).get("base_model")
    out += [bm] if isinstance(bm, str) else bm if isinstance(bm, list) else []
except Exception:
    pass
out += [base, repo]
out.append(base + "-Instruct")
repo_id = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*")
print(" ".join(dict.fromkeys(value for value in out if isinstance(value, str) and repo_id.fullmatch(value))))
EOF
)
tokrepos="${ctok:+$ctok }$tokrepos"
if [ -n "${TOKENIZER_REPO:-}" ]; then
  [[ $TOKENIZER_REPO =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "TOKENIZER_REPO must be ORG/REPO" >&2; exit 2; }
  tokrepos=$TOKENIZER_REPO
fi
# A candidate must carry, with the GGUF's ids, the control and user-defined tokens (types 3, 4) its chat template uses:
# the base model named in a fine-tune's GGUF can lack them (Mellum2 base: <|im_start|>/<|im_end|> are plain text there
# and loom-serve finds no terminal marker; Qwen3-1.7B-Base: no <think>/<tool_response>, which Loom splits into pieces
# where llama.cpp sees one token, and diverges at the first generated token). Use the first matching candidate.
# Pure-whitespace tokens (gemma-3's indentation runs) are ordinary
# vocabulary, and the `special` flag is not required: Glimmer and LFM2 keep their markup tokens unflagged on purpose
# (chat.nonspecial_tokens), which the old flag check rejected.
tok_ok() {
  "$T" - "$gguf" "$1" <<'EOF'
import json, sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1]); f = lambda k: r.fields[k].contents() if k in r.fields else None
toks, types, tpl = f("tokenizer.ggml.tokens") or [], f("tokenizer.ggml.token_type") or [], f("tokenizer.chat_template") or ""
have = {a["content"]: a["id"] for a in json.load(open(sys.argv[2], encoding="utf-8")).get("added_tokens", [])}
missing = [t for i, (t, ty) in enumerate(zip(toks, types)) if ty in (3, 4) and t.strip() and t in tpl and have.get(t) != i]
print(f"tokenizer: {sys.argv[2]} lacks the template's special tokens {missing[:6]}" if missing else "", end="")
sys.exit(1 if missing else 0)
EOF
}
mkdir -p tok; rm -rf tok/cand
tokenizer_found=
for tr in $tokrepos; do
  "$hf" download "$tr" tokenizer.json --local-dir tok/cand >/dev/null 2>&1 || continue
  if tok_ok tok/cand/tokenizer.json; then
    mv tok/cand/tokenizer.json tok/tokenizer.json
    echo "tokenizer from $tr"
    tokenizer_found=1
    break
  fi
  echo " ($tr)"; rm -rf tok/cand
done
rm -rf tok/cand
if [ -z "$tokenizer_found" ] && [ -z "${TOKENIZER_REPO:-}" ] && [ -f tok/tokenizer.json ] && tok_ok tok/tokenizer.json; then
  tokenizer_found=1
fi
[ -n "$tokenizer_found" ] || {
  echo "no matching tokenizer.json found in: $tokrepos (select a verified tokenizer with TOKENIZER_REPO=ORG/REPO)" >&2; exit 2;
}
[ -n "$model_id" ] || model_id=$(echo "$tokrepos" | cut -d' ' -f1)

# A published, gate-passing port of the same architecture (or one sharing building blocks) is the starting point:
# its kit (reference example), its reviewed config, its chat block and its measured drafting choice. Category A only.
ref=$(echo "${REFERENCE:-auto}" | tr 'A-Z' 'a-z'); refpick=""; [ -z "$catalog$family" ] || ref=off
case "$ref" in off|0|no|none) ref=off;; auto|on|1|yes) ;; *) refpick=${REFERENCE};; esac
if [ "$ref" != off ]; then
  step "1b reference (category A loom-fun packages)"
  "$T" -I "$here/find_reference.py" rank "$gguf" --repo "$repo" ${refpick:+--top 100} -o reference.json > reference.log 2>&1 || echo "reference lookup failed (reference.log); continuing from scratch"
  grep -v "^REFERENCE_RESULT" reference.log | head -8
  ex=$("$T" -c "
import json, sys; r = json.load(open('reference.json')); p = '$refpick'
x = next((x for x in r['ranked'] if (p and x['repo'] == p) or (not p and x['arch'] == r['target'].get('arch'))), None)
# No category A package of this architecture: an example kit of it still is a gate-passing port (examples.json)
ex = (x or {}).get('kit_example') or ('' if x or p else next((k for k, e in json.load(open('$here/reference/examples.json')).items()
                                                               if isinstance(e, dict) and r['target'].get('arch') in [e.get('arch')] + e.get('archs', [])), ''))
print(ex)" 2>/dev/null)
  if [ -z "${KIT:-}" ] && [ -n "$ex" ] && [ -d "$here/reference/$ex-example" ]; then
    rm -rf kit; "$here/reference/apply_example.sh" "$ex" "$work/kit" | tail -1 && K=$work/kit && export LOOM_KIT=$K
  fi
fi

step "2/6 inspect (chat block derived from the template and verified)"
"$T" -I "$K/inspect_gguf.py" "$gguf" cfg.json 2>&1 | tee inspect.log | grep -v "^chat OK"
irc=${PIPESTATUS[0]}
# The starter's coverage checks (formats, head_dim) don't apply to an example kit (gemma4: bf16, head_dim 512): its own
# build and kernel tests decide, as after apply_example.sh + FROM=build.
hd="\\|WARNING: no kernels\\|WARNING: head_dim"; [ "$K" = "$here/starter" ] && [ -z "$family" ] || hd=""
# The template's chat block could not be derived: a same-architecture reference's block, verified against THIS
# model's template (chat_probe.py --verify), replaces the hand-written block when every probe matches.
if [ "$irc" = 0 ] && [ "$ref" != off ] && [ -s reference.json ] && [ -f cfg.json ] && grep -q "^chat FAIL\|not derivable\|WARNING: no chat block" inspect.log \
   && ! grep -q "Traceback$hd" inspect.log; then
  "$T" -I "$here/find_reference.py" apply cfg.json reference.json ${refpick:+--pick "$refpick"} --chat-failed | tee -a reference.log
  # No chat block in cfg.json (the reference had none to give): nothing to verify; inspect.log keeps its FAIL / STOP.
  if ! "$T" -c "import json, sys; sys.exit(0 if json.load(open('cfg.json')).get('chat') else 1)" 2>/dev/null; then
    echo "no chat block in cfg.json after the reference step: chat verify skipped (fill the chat block by hand)"
  elif "$T" -I "$K/chat_probe.py" "$gguf" --verify cfg.json > chat_verify.log 2>&1; then
    echo "chat block from the reference: verified against this template ($(grep -c '^OK' chat_verify.log) probes OK)"
    sed -i 's/^chat FAIL/chat (replaced by the reference) FAIL/; s/not derivable/not derivable (reference block verified)/; s/WARNING: no chat block/no chat block (reference block verified)/' inspect.log
  else
    echo "the reference's chat block does not match this template (chat_verify.log)"
  fi
fi
# The deepseek2 example supplies JoyAI's call_lead and assistant_suffix when derivation cannot recover them.
# Verify that reviewed block against this model's template before using it.
if [ "$irc" = 0 ] && [ "${ex:-}" = deepseek2 ] && [ -f "$here/reference/$ex-example/cfg.json" ] && [ -f cfg.json ] \
   && grep -q "^chat FAIL\|not derivable\|WARNING: no chat block" inspect.log && ! grep -q "Traceback$hd" inspect.log; then
  cp cfg.json cfg.derived.json
  "$T" - "$here/reference/$ex-example/cfg.json" <<'EOF'
import json, sys
c, e = json.load(open("cfg.json", encoding="utf-8")), json.load(open(sys.argv[1], encoding="utf-8"))
if e.get("chat"):
    c["chat"] = e["chat"]
    json.dump(c, open("cfg.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
EOF
  if "$T" -I "$K/chat_probe.py" "$gguf" --verify cfg.json > chat_verify.log 2>&1; then
    echo "chat block from reference/$ex-example: verified against this template ($(grep -c '^OK' chat_verify.log) probes OK)"
    sed -i 's/^chat FAIL/chat (replaced by the example) FAIL/; s/not derivable/not derivable (example block verified)/; s/WARNING: no chat block/no chat block (example block verified)/' inspect.log
  else
    echo "reference/$ex-example's chat block does not match this template (chat_verify.log)"; mv cfg.derived.json cfg.json
  fi
fi
# ("not derivable automatically": the sed above marks a verified reference block between those words)
if [ "$irc" != 0 ] || grep -q "^chat FAIL\|not derivable automatically\|WARNING: no chat block$hd\|WARNING: unsupported layout\|Traceback" inspect.log; then
  arch=$("$T" -c "import json;print(json.load(open('cfg.json')).get('arch',''))" 2>/dev/null)
  for ex in $("$T" -c "import json; print(' '.join(k for k, v in json.load(open('$here/reference/examples.json')).items() if isinstance(v, dict) and '$arch' in [v.get('arch')] + v.get('archs', [])))" 2>/dev/null); do
    echo "HINT: reference/$ex-example is a working port of arch '$arch': $here/reference/apply_example.sh $ex kit cfg.json (merges the reviewed config too), then FROM=build KIT=kit $0 $spec $work $port $mem_gib $model_id"
  done
  echo "STOP: see inspect.log; fix cfg.json (chat block / formats) by hand as loom-port-llm/SKILL.md describes, then rerun build.py"; exit 3
fi
if [ "${DRY_RUN:-0}" = 1 ]; then   # plan only: what the reference gives this port, then stop before vision, drafter and build
  [ "$ref" != off ] && [ -s reference.json ] && "$T" -I "$here/find_reference.py" apply cfg.json reference.json ${refpick:+--pick "$refpick"} | tee -a reference.log
  echo "DRY_RUN_RESULT $("$T" - "$K" "$model_id" <<'EOF'
import json, os, sys
c = json.load(open("cfg.json")); r = json.load(open("reference.json")) if os.path.exists("reference.json") else {}
best = next((x for x in r.get("ranked", []) if x.get("arch") == c.get("arch")), None)
print(json.dumps({"arch": c.get("arch"), "model_id": sys.argv[2], "kit": sys.argv[1], "reference": best and best["repo"], "reference_score": best and best["score"],
                  "inspect": "ok", "chat": (c.get("chat") or {}).get("call_format"), "moe": bool(c.get("moe")),
                  "hybrid": bool(c.get("recurrent_layers")), "mtp": bool(c.get("mtp")),
                  "taken_from_reference": (c.get("reference") or {}).get("taken")}))
EOF
)"
  exit 0
fi

fi  # FROM=build
# A family generator's package runs on the SDK it pins (gen_qwen4exp.py pin: loom-setup/sdk.json)
[ -n "${family:-}" ] || family=$("$T" -I "$K/qwen4exp/gen_qwen4exp.py" arch "$gguf" 2>/dev/null)
[ "$family" = qwen4exp-generic ] && family=""
if [ -n "$family" ]; then
  "$T" -I "$K/qwen4exp/gen_qwen4exp.py" pin family_sdk.json && r=$("$S/ensure_sdk.sh" "$root" family_sdk.json) \
    || { echo "STOP: the $family templates' SDK is not installed"; exit 4; }
  use_root "$r"
  echo "$root" > loom_root
fi

# Image input: when the repo ships a vision projector (mmproj GGUF) of a family starter/vision has an
# encoder plan for, cfg.json gets a "vision" block and the package an image component. VISION=0 skips it;
# MMPROJ=file picks a projector; VISION_REPO=org/name takes it from another repo (a GGUF repo that ships none). An unsupported family prints the reason and the port stays text-only
# (the loom-kb vision node (`kb.py route --facets vision`): adding a family).
if [ -z "$catalog$family" ] && [ "${VISION:-1}" != 0 ] && ! "$T" -c "import json,sys; sys.exit(0 if json.load(open('cfg.json')).get('vision') else 1)"; then
  step "2b vision"
  HF=$hf "$T" "$K/vision/add_vision.py" cfg.json "${VISION_REPO:-$repo}" ${MMPROJ:-} | tee vision.log | grep -v "^$"
fi

# Speculative decoding is on by default: an MTP/NextN block in the GGUF (inspect records cfg["mtp"]) or a DFlash
# drafter published for the base model (found and validated here) is used; draft/tune.py later keeps whichever
# decodes fastest, or none. SPEC=off disables it; DRAFTER_REPO=org/name[:file] picks a drafter.
spec_off=$(echo "${SPEC:-on}" | tr 'A-Z' 'a-z')
if [ -z "$catalog$family" ] && [ "$spec_off" != off ] && [ "$spec_off" != 0 ] && ! "$T" -c "import json,sys; sys.exit(0 if json.load(open('cfg.json')).get('drafter') else 1)"; then
  step "2c drafter"
  "$T" "$K/draft/find_drafter.py" cfg.json "$repo" --download ${DRAFTER_REPO:+--repo "$DRAFTER_REPO"} > drafter.log 2>&1 || true
  grep "^DRAFTER_RESULT" drafter.log
fi

if [ "$ref" != off ] && [ -s reference.json ] && [ -f cfg.json ] && ! "$T" -c "import json,sys; sys.exit(0 if json.load(open('cfg.json')).get('reference') else 1)"; then
  "$T" -I "$here/find_reference.py" apply cfg.json reference.json ${refpick:+--pick "$refpick"} | tee -a reference.log
fi
# CONTEXT_LENGTH=N: the context the card serves, when the GGUF's own value is lower than the model's native one
# (a published card's context; the kernel tests and gates then run at it). Applied to cfg.json before the build.
if [ -n "${CONTEXT_LENGTH:-}" ] && [ -f cfg.json ]; then
  "$T" -c "import json; c = json.load(open('cfg.json')); c['context_length'] = int('$CONTEXT_LENGTH'); json.dump(c, open('cfg.json', 'w'), indent=1, ensure_ascii=False)"
  echo "context_length set to $CONTEXT_LENGTH (CONTEXT_LENGTH)"
fi
# PREFILL_CAPACITY=N: the prefill chunk the card's preset serves (a model node's exec.prefill_capacity for this device), so the gates and the
# performance session measure the published preset. Applied to cfg.json before the build.
if [ -n "${PREFILL_CAPACITY:-}" ] && [ -f cfg.json ]; then
  "$T" -c "import json; c = json.load(open('cfg.json')); c['prefill_capacity'] = int('$PREFILL_CAPACITY'); json.dump(c, open('cfg.json', 'w'), indent=1, ensure_ascii=False)"
  echo "prefill_capacity set to $PREFILL_CAPACITY (PREFILL_CAPACITY)"
fi

step "3/6 build"
# Automatically select the measured JoyAI variant. For another port, preserve the existing slug or opt in with SLUG=.
"$T" - "${SLUG:-}" "$repo" <<'PY'
import json, os, sys
c = json.load(open("cfg.json", encoding="utf-8"))
previous = c.copy()
if sys.argv[1]:
    c["slug"] = sys.argv[1]
elif (c.get("arch") == "deepseek2" and sys.argv[2].lower() == "jdopensource/joyai-llm-flash-gguf"
      and os.path.basename(c.get("gguf") or "") == "JoyAI-LLM-Flash-IQ4_XS.gguf"):
    if not c.get("slug"):
        c["slug"] = "jdopensource-JoyAI-LLM-Flash-loom"
    if c["slug"] == "jdopensource-JoyAI-LLM-Flash-loom":
        c.setdefault("prefill_capacity", 8192)
if c != previous:
    json.dump(c, open("cfg.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
if c.get("slug"):
    print(f"package slug: {c['slug']}")
PY
"$T" "$K/build.py" cfg.json pkg --tokenizer tok/tokenizer.json --model-id "$model_id" --memory-gib "$mem_gib" $([ -n "$catalog" ] && case "${SPEC:-on}" in off|OFF|0) echo --draft none;; esac) | tee build.log
[ "${PIPESTATUS[0]}" = 0 ] || { echo "STOP: build.py failed (build.log)"; exit 4; }
mem=$(grep -o -- "--memory_bytes=[0-9]*" build.log | cut -d= -f2)
ctx=$(grep -o "^context [0-9]*" build.log | cut -d' ' -f2)
if [ "${STOP_AFTER:-}" = build ]; then echo "PORT_RESULT {\"package\": \"$work/pkg\", \"model_id\": \"$model_id\", \"context\": ${ctx:-0}, \"memory_bytes\": ${mem:-0}, \"stopped_after\": \"build\"}"; exit 0; fi

step "4/6 serve"
"$S/stop.sh" port >/dev/null 2>&1
VENV=$venv "$S/serve.sh" port "$port" amdgpu "$mem" pkg/model.json || exit 4

step "5/6 kernel unit tests"
if [ -n "$catalog$family" ]; then
  # No ktest.log: the card shows the kernel_tests gate as having no evidence here (the catalog's tests run in its own CI;
  # a family generator's templates carry no generated kernel tests)
  echo "skipped: ${catalog:+a catalog package's kernel tests are the catalog's own (Bazel)}${family:+the $family templates have no generated kernel tests}"
else
# the built package's config: its "resolved" block is the environment the kernels were generated with (cfg.json can carry the
# reference package's block, find_reference.py "took resolved": tests generated with another model's choices miss kernels)
"$T" -I "$K/make_kernel_tests.py" pkg/llm_config.json ktest > ktest.log 2>&1 || { tail -5 ktest.log; echo "STOP: make_kernel_tests.py failed (ktest.log)"; exit 5; }
VENV=$venv "$K/run_kernel_tests.sh" pkg ktest | tee ktest.log | tail -3
grep -q "^FAIL\|Traceback" ktest.log && { echo "STOP: kernel tests failed (ktest.log); see the bring-up debugging order in SKILL.md"; exit 5; }
fi
vmm=$("$T" -c "import json; print((json.load(open('cfg.json')).get('vision') or {}).get('mmproj', ''))")
[ -z "$family" ] || vmm=$("$T" "$here/../loom-benchmark/scripts/pkg_file.py" pkg/llm_config.json vision.mmproj)
if [ -n "$vmm" ] && [ -z "$family" ]; then   # vision kernels (the starter's encoder; a family generator's templates carry their own) vs NumPy, then the whole encoder vs ref_vit.py at a small size
  # H W: a square of 4 x 4 merged patches; anyres (granite4_vision): a 4:3 source image (an overview + 2 x 2 tiles, unpadded rows)
  hw=$("$T" -c "import sys; sys.path.insert(0, '$K/vision'); import encoder, preprocess as P; c = encoder.config('$vmm'); s = 4 * c['patch'] * P.FAMILY[c['family']]['merge'] if c['family'] in P.FAMILY else 0; print(f'{s} {s}' if s else '480 640')")
  # the encoder test plans the package's encoder: its resolved vision choices (facet/vision scope rules) as the generator saw them
  venv_env=$("$T" -c "import json; print(' '.join(f'{k}={v}' for k, v in (json.load(open('pkg/llm_config.json')).get('resolved') or {}).get('env', {}).items() if k.startswith('VISION_')))")
  env $venv_env VENV=$venv "$K/vision/tests/run_tests.sh" "$vmm" $hw > vtest.log 2>&1; rc=$?; grep -c "^PASS" vtest.log | sed 's/^/vision kernel tests passed: /'; tail -1 vtest.log
  [ $rc = 0 ] || { echo "STOP: vision tests failed (vtest.log); see the loom-kb vision node (`kb.py route --facets vision`)"; exit 5; }
fi

step "6/6 smoke test"
if [ -n "$vmm" ]; then   # one image: the component compiles, rows reach the text model, the answer is about the image
  "$T" - "$here/../loom-benchmark/scripts" "http://127.0.0.1:$port" <<'EOF' || exit 6
import sys; sys.path.insert(0, sys.argv[1])
import requests, vision_golden as V
im, _ = V.builtin_images()["shapes"]
model = requests.get(sys.argv[2] + "/v1/models", timeout=30).json()["data"][0]["id"]
r = V.request(sys.argv[2], model, V.data_url(im), V.SHAPES_QUESTION, 256, False)
ok = "error" not in r and any(V.about_shapes(r.get(k)) for k in ("content", "reasoning"))
print("image:", "OK" if ok else "FAIL", repr(r.get("content") or r.get("reasoning") or r.get("error"))[:150], "prompt tokens", r.get("prompt_tokens"))
sys.exit(0 if ok else 1)
EOF
fi
smoke() {
"$T" - "$work/pkg" "http://127.0.0.1:$port" "$here/../loom-benchmark/scripts/card" <<'EOF'
import json, sys, requests
pkg, url = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3]); import card_lib   # tool_calling(): the test gates.sh and the card use
cfg = json.load(open(pkg + "/llm_config.json")); model = cfg["model_id"]; chat = cfg["chat"]
off = {"chat_template_kwargs": {"enable_thinking": False}} if chat.get("thinking") == "toggle" else {}
def post(body):
    r = requests.post(url + "/v1/chat/completions", json={"model": model, **body}, timeout=600).json()
    if "choices" not in r:   # the server's error, for the log (a failing request has no choices)
        sys.exit(f"smoke: the server answered {json.dumps(r)[:600]}")
    return r
ok = True
r = post({"messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}], "max_tokens": 600, "temperature": 0})
m = r["choices"][0]["message"]; good = "paris" in ((m.get("content") or "") + (m.get("reasoning_content") or "")).lower()
print("chat:", "OK" if good else "FAIL", repr((m.get("content") or "")[:80])); ok &= good
# A template that renders reasoning in history reads as thinking "always" (chat_probe), but some such models never
# reason (Qwen3-*-Instruct-2507): their replies end inside the reasoning channel, never emitting think_close. Two
# finished replies with no content say so (exit 7: port.sh rebuilds with thinking never, chat_probe.thinking_never).
if chat.get("thinking") == "always":
    r2 = post({"messages": [{"role": "user", "content": "Name the three primary colors."}], "max_tokens": 600, "temperature": 0})
    inside = [x["finish_reason"] == "stop" and not (x["message"].get("content") or "").strip()
              and (x["message"].get("reasoning_content") or "").strip() for x in (r["choices"][0], r2["choices"][0])]
    if all(inside):
        print("thinking: both replies ended inside the reasoning channel (no think_close): the model does not think")
        sys.exit(7)
if card_lib.tool_calling(chat):
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r = post({"messages": [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}], "tools": tools,
              "max_tokens": 600, "temperature": 0, **off})
    calls = r["choices"][0]["message"].get("tool_calls") or []
    good = bool(calls) and calls[0]["function"]["name"] == "get_weather" and "paris" in calls[0]["function"]["arguments"].lower()
    print("tool call:", "OK" if good else "FAIL", json.dumps(calls)[:200]); ok &= good
    if not good:   # what the model said instead (the parse or the prompt is wrong when the model meant to call)
        m = r["choices"][0]["message"]
        print("  instead:", r["choices"][0].get("finish_reason"), repr(m.get("content"))[:600], repr(m.get("reasoning_content"))[:600])
        print("  message:", json.dumps(m)[:1500], "usage:", r.get("usage"))
        import collections
        first = collections.Counter()   # Loom's first-token distribution at temperature 1 (an empty content is a hidden call marker)
        for seed in range(40):
            r4 = post({"messages": [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}], "tools": tools, "max_tokens": 1, "temperature": 1.0, "seed": seed, **off})
            first[r4["choices"][0]["message"].get("content")] += 1
        print("  first token at temperature 1 (40 draws):", dict(first))
        r5 = post({"messages": [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "What's the weather in Paris right now? Use the tool."}], "tools": tools, "max_tokens": 40, "temperature": 0, **off})
        print("  with a system message:", r5["choices"][0].get("finish_reason"), repr(r5["choices"][0]["message"].get("content")), json.dumps(r5["choices"][0]["message"].get("tool_calls")))
        for n_tok in (1, 2, 3, 4, 6, 10, 18):   # the reply cut after n tokens: a model that skips the call tags from a parse that drops them
            r3 = post({"messages": [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}], "tools": tools, "max_tokens": n_tok, "temperature": 0, **off})
            m3 = r3["choices"][0]["message"]
            print(f"  max_tokens {n_tok}:", r3["choices"][0].get("finish_reason"), repr(m3.get("content")), json.dumps(m3.get("tool_calls")))
else:
    print("tool call: skipped (chat-only block: the template ignores tools)")
n = requests.post(url + "/v1/chat/completions/input_tokens", json={"model": model, "messages": [{"role": "user", "content": "hi"}]}).json()
print("input_tokens:", n)
sys.exit(0 if ok else 1)
EOF
}
smoke; rc=$?
if [ $rc = 7 ]; then   # the model never thinks: thinking never (verified against the template), rebuild, serve, smoke again
  "$T" -I "$K/chat_probe.py" "$gguf" --never cfg.json > chat_never.log 2>&1 || { echo "STOP: the thinking-never block does not verify (chat_never.log)"; exit 6; }
  echo "rebuilding with thinking never ($(grep -c '^OK' chat_never.log) probes OK)"
  "$T" "$K/build.py" cfg.json pkg --tokenizer tok/tokenizer.json --model-id "$model_id" --memory-gib "$mem_gib" > build.log 2>&1 || { echo "STOP: build.py failed (build.log)"; exit 4; }
  "$S/stop.sh" port >/dev/null 2>&1
  VENV=$venv "$S/serve.sh" port "$port" amdgpu "$mem" pkg/model.json || exit 4
  smoke; rc=$?
fi
[ $rc = 0 ] || { [ "${SMOKE_SOFT:-0}" = 1 ] && echo "smoke failed (SMOKE_SOFT=1: continuing so the gates show why)"; } || exit 6
# Speculative decoding must not change a single token: the same package with drafting off is the reference
# (loom-benchmark/scripts/spec_check.py). One model is loaded at a time.
draft=$("$T" -c "import json; print(json.load(open('pkg/llm_config.json')).get('draft') or {})" 2>/dev/null)
if [ "$draft" != "{}" ] && [ -n "$draft" ]; then
  SC=$here/../loom-benchmark/scripts/spec_check.py
  "$T" "$SC" record "http://127.0.0.1:$port" "$model_id" spec_draft.jsonl && "$T" "$SC" card pkg >/dev/null || exit 6
  curl -s "http://127.0.0.1:$port/metrics" > spec_metrics.txt
  "$S/stop.sh" port >/dev/null 2>&1
  VENV=$venv "$S/serve.sh" port "$port" amdgpu "$mem" pkg/model_target.json >/dev/null || exit 4
  "$T" "$SC" record "http://127.0.0.1:$port" "$model_id" spec_target.jsonl || exit 6
  "$S/stop.sh" port >/dev/null 2>&1
  VENV=$venv "$S/serve.sh" port "$port" amdgpu "$mem" pkg/model.json >/dev/null || exit 4
  "$T" "$SC" compare spec_target.jsonl spec_draft.jsonl | tail -3
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "STOP: drafting changed the output (spec_check); see the loom-kb `speculative` topic (`kb.py route --topic speculative`)"; exit 6; }
fi
echo "PORT_RESULT $(printf '{"package": "%s", "model_id": "%s", "context": %s, "memory_bytes": %s, "port": %s, "gguf": "%s", "loom_root": "%s", "draft": %s}' "$work/pkg" "$model_id" "${ctx:-0}" "$mem" "$port" "$gguf" "$root" "$("$T" -c "import json; print(json.dumps(json.load(open('pkg/llm_config.json')).get('draft')))")")"
