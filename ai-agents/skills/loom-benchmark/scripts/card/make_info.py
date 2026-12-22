#!/usr/bin/env python3
"""Write a card's info.json (schema loom-card/3) from measurement evidence.

info.json holds only what no package file records (see info_schema.json); render_card.py combines it with the
package's model.json, model.json.lock and llm_config.json. Both scripts are pure functions of their inputs (no
clock, no environment: the generator commit is an input, by default the checkout's HEAD), so the same inputs give
byte-identical files.

  make_info.py build PKG --repo loom-fun/NAME [--org ORG] [--generator-commit SHA] [--evidence EV.json ...]
                         [--memory-bytes N] [--output DIR] [--license ID] [--report generated|attached]
                         [--gpus ID,ID] [--gpu-memory GPU=N] [--served-context GPU=N] [--fit VERDICT.json]
                         [--from-info OLD.json] [--next-steps FILE] [--status paused|active] [-o PKG/info.json]
      PKG holds model.json (and model.json.lock, llm_config.json): card values the package already implies
      (tags, the default --output, a memory_bytes in model.json) are dropped. Evidence files apply in order.
      --generator-commit: the loom-skills commit of these card scripts (default: this checkout's HEAD, or
      "unknown" outside a git checkout).
      --from-info OLD.json: start from a published info.json (its sessions, gates, sources and roofline) and apply
      the evidence files on top: how a card is regenerated when only new evidence arrives. Performance sessions from
      anywhere but DevLab (a local machine's, from cards made before DevLab became the only performance source) and
      an older card's "devlab" sweeps are dropped.
      --reset-performance: drop OLD.json's performance sessions (its further-backend baselines stay): the card's
      performance is re-measured from scratch by the evidence given (a devlab-perf job on new programs or settings).
      --repo defaults to OLD.json's repo. --org ORG: the card's repo is ORG/NAME (NAME from --repo or OLD.json): how the
      staging flow (--org loom-fun-staging) gives the same repo names under another org; the Quick start fetches from it.
      GPUs (card_lib.GPUS: strix-halo, radeon-r9700): evidence says which GPU measured it (an evidence file's "gpu",
      else the GPU its source device names, else strix-halo), and info.json keeps every GPU's gates, performance and
      roofline under devices.<gpu> (an OLD.json of loom-card/2 is its strix-halo entry, unchanged). --gpus lists the
      GPUs the card covers: one without evidence gets state not_measured (the card says this package has no results
      there yet). --gpu-memory GPU=N: loom-serve --memory_bytes on that GPU (default: the package's, at most the GPU's
      memory); --served-context GPU=N: the tokens per request that GPU serves when its memory holds less KV cache than
      the native context needs. --fit VERDICT.json: both, and state unsupported for a package that does not fit, for
      radeon-r9700, from the fit table (a list of {slug, w: weight bytes, kv: KV bytes at ctx tokens, ctx, need}).
      --next-steps FILE: the card's next steps, one per line (a leading "- " is dropped; an empty FILE removes
      them); --status paused|active (active removes the status). Both are kept from OLD.json unless given.

      fleet/devices/<device>.json (loom-device-results/1; README there): a GPU with no DevLab runner (the gfx1201 16 GB class, gfx1150) is on the
      card where its file says this package's model fits: its devices entry gets serve_args, served_context (max_context below the
      native one), the evidence of the entry (a "machine" source) and, when the file asks, shares_section_with; its preset (chat-16gb) is
      written into model.json. --device-results DIR (none: ignore the files; default $LOOM_DEVICE_RESULTS, else fleet/devices).
  make_info.py devices [DIR]: validate the device results files and summarize them.

  make_info.py perf [--gpu GPU] --loom-jsonl LOOM.jsonl --llama-jsonl LLAMA.jsonl [--c4-loom F] [--c4-llama F] [--c4-llama-drafted F]
                    --baseline-version llamacpp-rocm/bNNNN [--baseline-args "ARGS"] [--metrics decode,...]
                    [--command CMD ...] [--package PKG] [--date YYYY-MM-DD] [SOURCE] -o perf_evidence.json
      perf.py logs (one engine per file; or --perf-log perf_log.jsonl with finalize.sh's labels final /
      llama-final) -> one measurement session ("aggregate": "median"): the rows split into serve sessions at devlab_perf.sh's
      {"session_end": V} lines (no markers: each row is a session); a session's value is the median of its samples (a row measured
      with perf.py --repeat-rows logs "samples"), the metric the median over the sessions (loom_runs: those values; runs.samples:
      the samples per session of the repeated rows); 4 streams: the median of the c4_steady.py runs. --metrics keeps only those metrics (a session that re-measured
      some rows). --package records which programs were measured (card_lib.programs_sha256). Rows that carry the
      drafted-token acceptance of their decode requests (perf.py "acceptance", c4_steady.py JSON lines) give each
      drafted metric its session's "acceptance" (median over the sessions).
      streams4 (methodology rule 4: drafting when it is faster): --c4-loom is the shipped preset's c4 (its drafting gate decides; a drafted
      run's acceptance is the row's; "loom_load": --c4-loom-load preset|nodraft, preset by default for a run that drafted, unstated for an older log;
      "loom_drafted": whether the run drafted, from its acceptance and per-stream counts); --c4-llama the baseline engine undrafted and --c4-llama-drafted with its drafting flags (or
      unsupported:REASON): the faster is the row's baseline ("baseline_drafting"), the slower kept as "baseline_alternative".
      --backend B --merge-rows: this session's rows of the further backend replace those rows of the stored session at build (its other
      rows stay; each replaced row records its job as "baseline_from"; a --differs line replaces that engine's one stored line on its topic,
      the text before ": "); without it the session replaces the stored one. --merge-rows without --backend (the main baseline, its files
      only): each row's value replaces the baseline of the session the card shows for that row, naming this job (baseline_from; the card's
      reuse note names both jobs, methodology rule 17); refused for a build other than the card's.
      --baseline-from-info OLD.json (instead of --llama-jsonl): a Loom-only job. Each row's llama.cpp value (and its runs) is the one OLD.json's card shows for
      --gpu, and the row records where it was measured (metric "baseline_from": the old session's date and source, which build puts into sources): the card
      says Loom and llama.cpp come from different jobs on the same runner type, never "same job".

  make_info.py gates [--gpu GPU] FILE [FILE ...] [--time YYYY-MM-DDTHH:MM:SS] [--level L] [--spec-log F] [--package PKG]
                     [SOURCE] -o gates_evidence.json
      gates.sh's gates.json (verdicts, level, ts), a gates.out with its "GATES ..." line, or a kernel test
      log ending in "N/M passed" (make_kernel_tests.py) -> gate evidence. A gates JSON may give a per-gate "detail"
      (logits_V.json of devlab_perf.sh: gate `logits`; a `gufo` gate in old evidence is dropped, card_lib.RETIRED_GATES). The spec gate's "acceptance N% of M
      proposals" (gates_spec.log or gates.out next to the file, or --spec-log) -> the spec_acceptance metric, from a
      DevLab (or factory) source only, like every card performance value.

  make_info.py equivalent --gpu GPU --proof PROOF.json --package PKG [--compared-programs SHA] [--proof-url U] [SOURCE] -o ev.json
      fleet/stage_equiv.py proved this package's default-path stages identical (after canonicalization) to the build whose
      sessions the card shows: those sessions stand for this package on GPU (remeasure block, result "identical", band 0, the
      proof named on the card). Refused unless the proof says equivalent.

  make_info.py roofline [--gpu GPU] --package PKG [--gguf G] [--cfg cfg.json] [--acceptance A | --evidence EV.json ...] [--skills-commit SHA]
                        -o roofline_evidence.json
      The hardware ceiling of every card metric that has one (loom-roofline/roofline.py; needs the `gguf` Python
      package: run it with the tools venv). --gguf defaults to the checkpoint model.json.lock pins, in the Hugging
      Face cache; --cfg to PKG/llm_config.json. A drafting package's decode and 4-stream rows are ceilings of
      speculative decoding: verify passes per second x (1 + acceptance x depth) tokens per pass. Per row, the
      acceptance measured in the same session as the card's value of that row (its "acceptance": perf.py and
      c4_steady.py read loom-serve's counters around the timed requests), from PKG/info.json's sessions with the
      --evidence files' sessions on top (a first card has no info.json yet); a row whose session recorded none
      falls back to the spec gate's: --acceptance, else the card's spec_acceptance (none: no ceiling). Each row
      records which ("acceptance_from": session | spec_gate): the gate's text can accept far more or less than the
      row's workload, which moves that row's ceiling by the same factor.

  SOURCE (perf and gates): --source-kind devlab|factory|local|machine|xsj (perf: default devlab; gates: default local) [--run ID --url URL] [--device auto|none|FILE.json]
      xsj: an XSJ-enabled GPU without DevLab labels. Requires --gpu, the lab --run ID, captured --device and --hrx-loom
      JSON files, and --package with --fetched-programs (the program digest captured on the leased host).
      [--hrx-loom auto|none|FILE.json]. auto records this machine's device and the Loom SDK under $LOOM_ROOT
      (../machine_info.py); on downloaded DevLab job files: --device none --hrx-loom none. Card performance comes
      only from AMD DevLab Dispatch (a devlab-perf job or a scripted DevLab port, kind devlab; the loom-factory
      workflow, kind factory), or from a named machine or an XSJ lab run for a GPU without a DevLab runner. perf refuses --source-kind local
      unless it names a non-default power mode with its evidence (--power-mode 123w --power-evidence power_steps.json: one local job
      that re-measured every engine at that power, methodology rule 18). Gates may come from any source.

Evidence file (loom-card-evidence/2), every block optional:
  {"evidence": "loom-card-evidence/2", "gpu": "strix-halo" | "radeon-r9700",   # the GPU that produced it (perf, gates, roofline
                                      # --gpu; without: the GPU the SOURCE's device names, else strix-halo)
   "card": {"license", "tags", "output", "memory_bytes", "features"},
   "versions": {"package": {"skills_commit", "hrx_loom"}},          # recovered, for packages built unstamped
   "performance": {"baseline": {"name", "version", "args"},
                   "session": {"date", "source": SOURCE, "runs", "commands", "programs_sha256",
                               "metrics": {METRIC: {"loom", "baseline", "loom_runs", "baseline_runs", "acceptance"}}}},
   "gates": [{"name", "status", "level", "time", "source": SOURCE, "detail", "programs_sha256"}],
   "roofline": {"device", "tool", "checkpoint", "drafting", "metrics"}}
  SOURCE: {"kind", "run", "url", "device", "hrx_loom"}
Merge rules: card keys and versions: the later file wins. performance: sessions append in order and per metric
the last session that measured it is the card's value (card_lib card_metrics); the baseline is the last one given.
For XSJ, the descriptor must match across retained ROCm measurements, which take precedence over unmeasured descriptors.
Limitations from retained XSJ sessions stay with the configuration that recorded them.
gates: per gate the latest evidence wins (gate_supersedes: a published date-only gate is older than new evidence of that day; equal
times: the later file), except that on the same programs_sha256 a later pass at a lower level (dev < fast < quick <
full) does not replace a pass at a higher level; a later failure always does. roofline: the later file wins. A "devlab"
block (an older Loom-only sweep) is ignored. Unknown metric and gate names are kept.
"""
import argparse
import ast
import datetime
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from card_lib import (DEFAULT_GPU, DRAFTED_ROWS, EVIDENCE_ID, GPUS, METRIC_KEYS, PERF_SOURCE_KINDS, perf_source_ok,  # noqa: E402
                      HF, RETIRED_GATES, ROOFLINE_METRIC, SCHEMA_ID, build_tag, card_metrics, derived_tags, dumps, gate_applies, gpu_from_device,
                      gpu_view, load_info, load_json, load_package, metric_applies, native_context, over_context, package_facts,
                      programs_sha256, require_valid, gpu_preset, gpu_preset_name, with_fit_preset, served_context, fit_served_context, upstream_facts, with_gate_features, write_json,
                      SERVE_HEADROOM, registry, fit_rows, non_targets, load_device_results, validate_device_results, with_device_preset, DEVICE_RESULTS_ID, card_serve_args, quick_start, serves,
                      historical_xsj_gate, xsj_enabled, xsj_evidence_errors, xsj_measurement_errors, xsj_vulkan_comparison_errors,
                      CAVEAT_MAX, DEVICE_RESULTS_DIR, text_errors)


# ---------------------------------------------------------------- sources

def source_arg(a):
    """The SOURCE block of a perf/gates evidence file from the command line."""
    if a.source_kind == "xsj" and (not a.gpu or a.device in (None, "auto", "none") or a.hrx_loom in (None, "auto", "none")):
        sys.exit("XSJ evidence requires --gpu and both --device and --hrx-loom JSON files captured on the leased host")

    def ident(v, auto):
        if v in (None, "auto"):
            return auto()
        if v == "none":
            return None
        return load_json(v)

    def auto_device():
        from machine_info import detect_device
        return detect_device()

    def auto_sdk():
        from machine_info import hrx_loom_identity
        return hrx_loom_identity()
    return {"kind": a.source_kind, "run": str(a.run) if a.run else None, "url": a.url,
            "device": ident(a.device, auto_device), "hrx_loom": ident(a.hrx_loom, auto_sdk)}


def gpu_key(a, src):
    """{"gpu": id} for an evidence file: --gpu, else the GPU the SOURCE's device names; {} when neither says (then
    build reads it as strix-halo, the only GPU before loom-card/3)."""
    gpu = getattr(a, "gpu", None) or gpu_from_device((src or {}).get("device"))
    return {"gpu": gpu} if gpu else {}


def source_id(src):
    base = src["kind"]
    if src.get("run"):
        base += f"-{src['run']}"
    job = re.search(r"/job/(\d+)", src.get("url") or "") if src["kind"] != "xsj" else None
    if job:
        base += f"-job{job.group(1)}"
    return base


class Sources:
    """Interns SOURCE blocks: equal blocks share one id; different blocks with the same base id get -2, -3, ..."""

    def __init__(self):
        self.by_id = {}

    def add(self, src):
        src = {**{k: src.get(k) for k in ("kind", "run", "url", "device", "hrx_loom")},
               **{k: src[k] for k in ("power_mode", "power") if src.get(k)}}   # a local session at a power mode keeps its evidence
        base = source_id(src)
        if src["kind"] == "xsj" and base in self.by_id and self.by_id[base] != src:
            raise SystemExit(f"{base}: conflicting source records for the same XSJ run")
        for n in range(1, 1000):
            sid = base if n == 1 else f"{base}-{n}"
            if sid not in self.by_id:
                self.by_id[sid] = src
                return sid
            if self.by_id[sid] == src:
                return sid
        raise SystemExit("too many distinct sources")


# ---------------------------------------------------------------- build

GATE_LEVELS = ("dev", "fast", "quick", "full")   # gates.sh LEVEL, weakest first


def gate_supersedes(new, cur):
    """Whether gate evidence `new` replaces `cur` on the card. Each is ((when, order), evidence, published row):
    `when` is an evidence time (YYYY-MM-DDTHH:MM:SS) or a published row's date (YYYY-MM-DD); order is the evidence
    file's position (-1: the published card). A later run wins, so a later failure always shows (a regression) and
    a pass on other programs replaces evidence on older ones; but on the same programs_sha256 a later pass at a
    lower level does not replace a pass at a higher level (a quick sweep after a full one keeps the full pass; a
    higher-level pass replaces a lower one whatever the order the evidence arrives in).
    Dates and times compare at the coarser precision (a published date-only gate vs a timestamped job of that day
    is a tie, broken by file order: the new evidence), so publishing a card never reorders its evidence."""
    def row(e):
        return e[2] if e[2] is not None else e[1]
    def when(e):
        t = (e[0][0] or "").replace(" ", "T")
        return t[:10], t[11:]
    (nd, nt), (cd, ct) = when(new), when(cur)
    later = (nd, nt if nt and ct else "", new[0][1]) >= (cd, ct if nt and ct else "", cur[0][1])
    n, c = row(new), row(cur)
    if n["status"] == c["status"] == "pass" and n.get("programs_sha256") and n.get("programs_sha256") == c.get("programs_sha256"):
        rank = lambda r: GATE_LEVELS.index(r["level"]) if r.get("level") in GATE_LEVELS else -1
        return rank(n) > rank(c) if rank(n) != rank(c) else later
    return later


def evidence_gpu(ev, src=None):
    """The GPU an evidence block belongs to: the file's "gpu", else the GPU its SOURCE's device names, else strix-halo
    (every card measurement before loom-card/3 came from a Strix Halo)."""
    return ev.get("gpu") or gpu_from_device((src or {}).get("device")) or DEFAULT_GPU


def fit_tables(specs):
    """[(gpu, fit table path)] of the --fit arguments: GPU=PATH, 'auto' (every registry device whose fit table exists in this checkout), or a
    path (the device whose device.json fit_table has that file name, else radeon-r9700: the legacy single table)."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
    out = []
    for spec in specs or []:
        if spec == "auto":
            out += [(g, os.path.join(repo_root, registry.fit_table(g))) for g in GPUS if os.path.exists(os.path.join(repo_root, registry.fit_table(g)))]
        elif "=" in spec and spec.split("=")[0] in GPUS:
            out.append(tuple(spec.split("=", 1)))
        else:
            hit = [g for g in GPUS if os.path.basename(registry.fit_table(g)) == os.path.basename(spec)]
            out.append((hit[0] if hit else "radeon-r9700", spec))
    return out


def fit_settings(verdict_path, repo, gpu="radeon-r9700"):   # gpu: any device with a fit table (device.json fit_table)
    """(memory_bytes, served_context, required_bytes) of a package on a GPU from the fit table: the table's row of the
    repo's name. required_bytes is set (and nothing else) when the package does not fit the GPU's memory; memory_bytes
    and served_context only when the KV cache of the native context does not fit (the GPU's whole memory is the pool
    and bounds the context); all None when the native context fits."""
    rows = list(fit_rows(verdict_path, gpu).values())   # the settings of the scope rules are part of each row
    name = repo.split("/")[-1]
    row = next((r for r in rows if r["slug"] == name), None)
    if row is None:
        sys.exit(f"{verdict_path}: no row for {name}")
    mem = GPUS[gpu]["memory_bytes"]
    if mem is None:
        return None, None, None   # the device takes the package's own memory (Strix Halo): nothing to fit
    need = row["w"] + row["kv"] + SERVE_HEADROOM
    if need > mem and row["kv"] == 0:   # weights alone (no KV cache to cut): the model does not fit
        return None, None, int(need)
    if row["w"] + SERVE_HEADROOM >= mem:
        return None, None, int(need)
    ctx = fit_served_context(row, mem)
    if ctx is None:
        return None, None, None   # the native context fits: the package's own memory_bytes (at most the GPU's) serves it
    return mem, ctx, None


def write_gpu_preset(pkg_dir, model, verdict_path, repo, ctx, gpu="radeon-r9700"):
    """Add the `<first>-r9700` preset to the package's model.json from the scope rules' exec.* settings for the device (card_lib.fit_rows
    puts them on the fit row as "r9700_execution"; model nodes: skills/loom-kb/model/<slug>) (idempotent: the same
    settings give the same file); returns the execution the preset sets, or None when the row has no block (model.json is
    then left as it is, whatever presets a build gave it). The default preset, programs, weights and lock are untouched."""
    row = fit_rows(verdict_path, gpu).get(repo.split("/")[-1])   # the fit's sizing + the serving settings the scope rules give (exec.*)
    doc = with_fit_preset(model, row, ctx, gpu)   # card_lib: devlab_perf.sh adds the same preset to a built variant (device_jobs.py --build)
    if doc is None:
        return None
    with open(os.path.join(pkg_dir, "model.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return doc["presets"][gpu_preset_name(doc, gpu)]["execution"]


def device_native_context(feats):
    return native_context(feats)


def write_device_preset(pkg_dir, gpu, doc, entry):
    """Add the GPU's `<first><suffix>` preset (chat-16gb) to the package's model.json from its fleet/devices entry: a copy of the preset of
    the device whose programs it serves (doc["same_programs_as"]: the R9700's, when the package has one), with the entry's `execution` over
    it and context_capacity = the entry's max_context. Written when the file asks for it for every model (preset.always), or the entry has
    execution overrides or admits less context than the base preset serves; otherwise the GPU reuses the default preset. Returns the preset
    name written, else None. Idempotent; the default preset, programs, weights and lock are untouched."""
    path = os.path.join(pkg_dir, "model.json")
    model = load_json(path)
    first = next(iter(model["presets"]))
    other = doc.get("same_programs_as")
    base = f"{first}{GPUS[other].get('preset_suffix', '')}" if other in GPUS else None
    base_ex = (model["presets"].get(base) or model["presets"][first])["execution"]
    ex = dict(entry.get("execution") or {})
    if entry.get("max_context"):
        ex.setdefault("context_capacity", entry["max_context"])
    needed = ((doc.get("preset") or {}).get("always") or entry.get("execution")
              or (ex.get("context_capacity") or 0) < (base_ex.get("context_capacity") or 1 << 62))
    if not needed or not ex:
        return None
    new = with_device_preset(model, gpu, ex, base)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(new, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return gpu_preset_name(new, gpu)


def device_meta(gpu, doc, entry, feats, weight_bytes=None, sdk=None):
    """The devices entry fields a fleet/devices entry gives its GPU on a card: how it is served and the context it admits."""
    # a file entry's own flags as they are; else the GPU's registry flags plus --parameter_mode=preload where the device's preload rule says so
    args = list(entry["serve_args"]) if "serve_args" in entry else card_serve_args(gpu, weight_bytes, sdk)
    m = {"serve_args": args}
    mem = next((int(x.split("=", 1)[1]) for x in args if x.startswith("--memory_bytes=") and x.split("=", 1)[1].isdigit()), None)
    if mem:
        m["memory_bytes"] = mem
    native = device_native_context(feats)
    if entry.get("max_context") and (not native or entry["max_context"] < native):
        m["served_context"] = entry["max_context"]
    return m


XSJ_STREAMS4_FLAGS = "Four-stream flags: "
XSJ_LIMITATIONS = "Limitations in XSJ lab run"


def validate_xsj_baseline_notes(baseline, path):
    if baseline is not None and not isinstance(baseline, dict):
        sys.exit(f"{path}: expected a baseline object")
    notes = (baseline or {}).get("differs", [])
    if not isinstance(notes, list):
        sys.exit(f"{path}.differs: expected an array of strings")
    for i, note in enumerate(notes):
        if not isinstance(note, str):
            sys.exit(f"{path}.differs[{i}]: expected a string")


def xsj_limitation_heading(runs, separate_descriptor, path):
    run_label = f"run {next(iter(runs))}" if len(runs) == 1 else "runs"
    heading = f"Limitations in XSJ lab {run_label}"
    if separate_descriptor is None:
        return [heading]

    name, version, args = separate_descriptor
    build = f"{name} {version}" if version and name != "llama.cpp" else version or name
    heading += f" with a separate ROCm configuration {build}"
    location = f"While applying {path}: {heading}"
    errors = text_errors(location, heading, CAVEAT_MAX)
    if errors:
        sys.exit("\n".join(errors))
    if args is None or args == "":
        return [heading]

    location += ".args"
    if not isinstance(args, str) or "`" in args or "\r" in args or args != args.strip():
        sys.exit(f"{location}: cannot render the exact separate ROCm arguments as a code span")
    inline = f"{heading} `{args}`"
    if not text_errors(location, inline, CAVEAT_MAX):
        return [inline]
    argument_note = f"Arguments `{args}`"
    errors = text_errors(location, argument_note, CAVEAT_MAX)
    if errors:
        sys.exit(f"{location}: cannot render the exact separate ROCm arguments\n" + "\n".join(errors))
    return [heading, argument_note]


def merge_xsj_rocm_baseline(previous, sessions, incoming, session, path, gpu):
    # The report keeps every session, including samples for rows replaced in the README.
    def measured(rows):
        return {k for s in rows for k, m in s["metrics"].items()
                if m.get("baseline") is not None or m.get("baseline_runs")}

    def descriptor(baseline):
        b = baseline or {}
        return b.get("name", "llama.cpp"), b.get("version"), b.get("args")

    def split_notes(baseline):
        notes = (baseline or {}).get("differs", [])
        # Generated run-specific sections follow the shared descriptor's notes in stored cards.
        start = next((i for i, note in enumerate(notes) if note.startswith(XSJ_LIMITATIONS)), len(notes))
        return notes[:start], notes[start:]

    def conflict(detail):
        sys.exit(f"{path}: incompatible XSJ ROCm baseline descriptors for {gpu}: {detail}. "
                 "Use --reset-performance with --from-info, or replace the GPU's device results.")

    retained_rows = measured(sessions)
    new_rows = measured([session] if session else [])
    old_descriptor, new_descriptor = descriptor(previous), descriptor(incoming)
    compatible = old_descriptor == new_descriptor
    if retained_rows and new_rows and not compatible:
        conflict(f"retained {old_descriptor!r}, incoming {new_descriptor!r}")
    if not incoming and not new_rows:
        return previous

    # The descriptor with actual ROCm timings takes precedence. Otherwise use the latest one.
    keep_previous = bool(retained_rows and not new_rows)
    main, other = (previous, incoming) if keep_previous else (incoming, previous)
    main_rows, other_rows = (retained_rows, new_rows) if keep_previous else (new_rows, retained_rows)
    notes, history = split_notes(main)
    other_notes, other_history = split_notes(other)
    limitations = [n for n in other_notes if not n.startswith(XSJ_STREAMS4_FLAGS)]
    if compatible and "streams4" in other_rows:
        other_flags = [n for n in other_notes if n.startswith(XSJ_STREAMS4_FLAGS)]
        if "streams4" in main_rows:
            main_flags = [n for n in notes if n.startswith(XSJ_STREAMS4_FLAGS)]
            if {n.removesuffix(".") for n in main_flags} != {n.removesuffix(".") for n in other_flags}:
                conflict("the retained and incoming four-stream server arguments differ")
        else:
            notes = [n for n in notes if not n.startswith(XSJ_STREAMS4_FLAGS)] + other_flags

    if limitations:
        if compatible and bool(main_rows) == bool(other_rows):
            notes = list(dict.fromkeys(notes + limitations))
        else:
            # A distinct unavailable run's reason must not describe the measured workload.
            if keep_previous:
                runs = {session["source"]["run"]} if session else set()
            else:
                runs = {s["source"].removeprefix("xsj-") for s in sessions}
            separate = None if compatible else descriptor(other)
            other_history = xsj_limitation_heading(runs, separate, path) + limitations + other_history

    notes += history + other_history
    if notes == (main or {}).get("differs", []):
        return main
    return dict(main or dict(zip(("name", "version", "args"), descriptor(main))), differs=notes)


NIGHTLY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".github", "nightly-models.json")


def card_bench_setups(path, repo):
    """{gpu: benchmark setup} of the card REPO from PATH (.github/nightly-models.json "bench": the one record of where a card's rows are
    measured; a GPU it does not name uses DevLab at its default power, card_lib.bench_setup). {} when the file or the entry is absent."""
    if not path or path == "none" or not os.path.exists(path) or not repo:
        return {}
    slug = repo.split("/")[-1]
    for m in load_json(path).get("models", []):
        if m["repo"].split("/")[-1] == slug:
            bench = m.get("bench") or {}
            bad = [g for g in bench if g not in GPUS]
            if bad:
                sys.exit(f"{path}: {slug} bench names unknown GPUs {bad}")
            return bench
    return {}


def cmd_build(a):
    pkg = load_package(a.pkg)
    measured_programs = programs_sha256(a.pkg) or ""
    upstream = None
    if a.upstream == "probe":
        ckpt = package_facts(pkg)["checkpoint"]
        legacy = "call_format" not in (pkg["cfg"].get("chat") or {})   # its chat block says nothing about tools: read the GGUF's template
        url = f"{HF}/{ckpt['repo']}/resolve/{ckpt.get('revision') or 'main'}/{ckpt['file']}" if legacy else None
        upstream = upstream_facts(ckpt["repo"], pkg["cfg"].get("model_id"), url)
    facts = package_facts(pkg, upstream)
    card, versions = {}, {}
    G = {}   # gpu -> {"baseline", "sessions", "gates", "baselines", "roofline", "meta"}: everything one GPU measured

    def gpu_state(gpu):
        return G.setdefault(gpu, {"baseline": None, "sessions": [], "gates": {}, "baselines": {}, "roofline": None, "meta": {}, "data": False,
                                  "remeasure": None})
    card_features = {}   # evidence-established feature statuses (import_card.py: greedy-only sampling)
    sources = Sources()
    if a.from_info:   # a published card: its data first, then the new evidence on top
        old = load_info(a.from_info)   # loom-card/2: its one GPU is strix-halo
        require_valid(old, a.from_info)
        a.repo = a.repo or old["repo"]
        if (old["repo"].split("/")[-1] if a.org else old["repo"]) != (a.repo.split("/")[-1] if a.org else a.repo):
            sys.exit(f"{a.from_info} is the card of {old['repo']}, not {a.repo}")
        card = json.loads(json.dumps(old["card"]))
        card_features = {k: v for k, v in card.pop("features", {}).items() if k == "sampling"}   # evidence; the rest is recomputed
        if any(historical_xsj_gate(g, (d.get("gates") or {}).get("sampling"), measured_programs)
               for g, d in old["devices"].items()):
            card_features.pop("sampling", None)
        measured = {g["programs_sha256"] for d in old["devices"].values() for g in (d.get("gates") or {}).values()
                    if g.get("programs_sha256")}
        if card.get("memory_bytes") and a.memory_bytes is None and measured and programs_sha256(a.pkg) not in measured:
            sys.exit(f"{a.from_info}: its gates measured other programs than {a.pkg}; its card.memory_bytes "
                     f"({card['memory_bytes']}) is the old build's. Pass --memory-bytes (build.py prints the new one).")
        versions = {k: v for k, v in old["versions"].items() if k != "card_generator"}
        sources.by_id = dict(old["sources"])
        src_of = lambda s: (old.get("sources") or {}).get(s["source"])
        for gpu, dev in old["devices"].items():
            st = gpu_state(gpu)
            st["meta"] = {k: dev[k] for k in ("state", "required_bytes", "reason", "memory_bytes", "served_context", "serve_args", "shares_section_with") if k in dev}
            st["data"] = "state" not in dev
            if dev.get("performance"):
                keep_baselines = not (a.reset_performance and xsj_enabled(gpu))
                if keep_baselines:
                    st["baseline"] = dev["performance"]["baseline"]
                    st["baselines"] = json.loads(json.dumps(dev["performance"].get("baselines") or {}))
                st["sessions"] = [] if a.reset_performance else [s for s in dev["performance"]["sessions"]
                                                                if perf_source_ok(src_of(s))]
                dropped = len(dev["performance"]["sessions"]) - len(st["sessions"])
                if dropped:
                    print(f"--from-info ({gpu}): dropped {dropped} performance session(s)"
                          + ("" if a.reset_performance else " not measured on DevLab"), file=sys.stderr)
            for name, g in (dev.get("gates") or {}).items():   # a published gate has a date, not a time: later evidence that day wins
                if name in RETIRED_GATES or not gate_applies(name, facts["kind"], facts["features"], facts.get("logits", True)):   # e.g. spec after drafting was turned off: shown n/a
                    continue
                st["gates"][name] = ((g.get("date") or "", -1), None, g)
            st["roofline"] = dev.get("roofline")
            st["remeasure"] = dev.get("remeasure")
        if a.report is None:
            a.report = old.get("report")
        if a.status is None:
            a.status = old.get("status")
        if a.next_steps is None:
            a.next_steps = old.get("next_steps")
    for spec in a.perf_from or []:   # GPU=INFO.json: that card's performance on GPU (sessions, baselines and their sources) as published
        gpu, _, path = spec.partition("=")
        if gpu not in GPUS or not path:
            sys.exit(f"--perf-from {spec}: expected GPU=INFO.json with GPU one of {', '.join(GPUS)}")
        other = load_info(path)
        require_valid(other, path)
        if other["repo"].split("/")[-1] != (a.repo or "").split("/")[-1]:
            sys.exit(f"--perf-from {path} is the card of {other['repo']}, not {a.repo}")
        dev = (other.get("devices") or {}).get(gpu) or {}
        if not dev.get("performance"):
            sys.exit(f"--perf-from {path}: no {gpu} performance")
        st = gpu_state(gpu)
        st["data"] = True
        osrc = lambda sid: sources.add(other["sources"][sid])
        perf = json.loads(json.dumps(dev["performance"]))
        st["baseline"] = perf["baseline"]
        st["sessions"] = [dict(s, source=osrc(s["source"])) for s in perf["sessions"]]
        st["baselines"] = {b: dict(x, session=dict(x["session"], source=osrc(x["session"]["source"]), metrics={
            k: dict(m, baseline_from=dict(m["baseline_from"], source=osrc(m["baseline_from"]["source"]))) if m.get("baseline_from") else m
            for k, m in x["session"]["metrics"].items()})) for b, x in (perf.get("baselines") or {}).items()}
    # fleet/devices data files: a GPU with no DevLab runner shows only where its file has data for this card's model (fits true); the
    # entry's evidence applies after the --evidence files, like any evidence
    slug = (a.repo or "").split("/")[-1]
    dev_serve = {}
    evs = [(path, None) for path in a.evidence or []]
    if slug and a.device_results != "none":
        device_dir = a.device_results or os.environ.get("LOOM_DEVICE_RESULTS") or DEVICE_RESULTS_DIR
        for gpu, doc in load_device_results(device_dir).items():
            entry = doc["models"].get(slug)
            if entry and entry["fits"]:
                dev_serve[gpu] = (doc, entry)
                evs += [(f"{device_dir} ({gpu}).models.{slug}.evidence[{j}]", dict(e, gpu=gpu))
                        for j, e in enumerate(entry.get("evidence") or [])]
    for gpu in dev_serve:   # the device file is the only source of that GPU's data: an --from-info card's earlier copy of it is replaced, not doubled
        G.pop(gpu, None)
    for i, (path, ev) in enumerate(evs):
        ev = ev or load_json(path)
        if ev.get("evidence") != EVIDENCE_ID:
            sys.exit(f"{path}: not a {EVIDENCE_ID} file")
        ps = ((ev.get("performance") or {}).get("session") or {}).get("source")
        errs = xsj_evidence_errors(ev, evidence_gpu(ev, ps), path, measured_programs)
        if errs:
            sys.exit("\n".join(errs))
        c = ev.get("card") or {}
        card.update({k: v for k, v in c.items() if v is not None and k != "features"})
        if c.get("features"):
            card_features.update(c["features"])
        if (ev.get("versions") or {}).get("package"):
            versions.setdefault("package", {}).update(ev["versions"]["package"])
        perf = ev.get("performance") or {}
        session = perf.get("session")
        gpu = evidence_gpu(ev, (session or {}).get("source"))
        if xsj_enabled(gpu):
            validate_xsj_baseline_notes(perf.get("baseline"), f"{path}.performance.baseline")
        st = gpu_state(gpu)
        # Package feature/version metadata alone is not a device measurement.
        # Gates and rooflines mark their own source GPU below.
        if session:
            st["data"] = True
        if ev.get("serve"):   # how this GPU serves the package: {"memory_bytes", "served_context"}
            st["meta"].update({k: v for k, v in ev["serve"].items() if v is not None})
        if perf.get("backend"):   # a further llama.cpp backend (make_info.py perf --backend): kept apart from the sessions
            sess = dict(session, source=sources.add(session["source"]))
            prev = st["baselines"].get(perf["backend"])
            if perf.get("merge") and prev:   # perf --metrics on a further backend: those rows replace the stored session's, each naming its job
                rows = {k: dict(m, baseline_from={"date": sess["date"], "source": sess["source"]}) for k, m in sess["metrics"].items()}
                differs = merged_differs(prev["baseline"].get("differs") or [], perf["baseline"].get("differs") or [])
                st["baselines"][perf["backend"]] = {"baseline": dict(prev["baseline"], **({"differs": differs} if differs else {})),
                                                    "session": dict(prev["session"], metrics={**prev["session"]["metrics"], **rows})}
            else:
                st["baselines"][perf["backend"]] = {"baseline": perf["baseline"], "session": sess}
        elif perf.get("merge"):   # the main baseline's rows re-measured alone (perf --merge-rows)
            merge_baseline_rows(st, perf, dict(session, source=sources.add(session["source"])), path)
        else:
            if perf and xsj_enabled(gpu):
                st["baseline"] = merge_xsj_rocm_baseline(st["baseline"], st["sessions"],
                                                         perf.get("baseline"), session, path, gpu)
            elif perf.get("baseline"):
                st["baseline"] = perf["baseline"]
            if session:
                s = dict(session)
                s["source"] = sources.add(s["source"])
                s["metrics"] = {k: (dict(m, baseline_from=dict(m["baseline_from"], source=sources.add(m["baseline_from"]["source"])))
                                    if m.get("baseline_from") else m) for k, m in s["metrics"].items()}
                st["sessions"].append({k: v for k, v in s.items() if v is not None or k in ("date",)})
        for g in ev.get("gates") or []:
            if xsj_enabled(g.get("gpu") or evidence_gpu(ev, g.get("source"))):
                sources.add(g["source"])
            if g["name"] in RETIRED_GATES:   # evidence from before the needle gates were removed
                continue
            gst = gpu_state(g.get("gpu") or evidence_gpu(ev, g.get("source")))
            gst["data"] = True
            new = ((g.get("time") or "", i), g, None)
            if g["name"] not in gst["gates"] or gate_supersedes(new, gst["gates"][g["name"]]):
                gst["gates"][g["name"]] = new
        if ev.get("remeasure"):   # make_info.py remeasure: a same-runner A/B of this package against the build the table shows
            mst = gpu_state(evidence_gpu(ev))
            mst["data"] = True
            prev = mst["remeasure"]
            mst["remeasure"] = dict(ev["remeasure"], source=sources.add(ev["remeasure"]["source"]))
            if ev["remeasure"].get("first_source"):
                mst["remeasure"]["first_source"] = sources.add(ev["remeasure"]["first_source"])
            if ev["remeasure"]["result"] == "identical":   # the proof covers the build it compared with, and what that build's own re-measure stood for
                chain = prev and prev["programs_sha256"] == ev["remeasure"]["compared_programs"]
                mst["remeasure"]["carried_programs"] = [ev["remeasure"]["compared_programs"]] + ([prev["compared_programs"]] if chain else [])
                if chain:   # the A/B that re-measured the compared build stays on the card
                    mst["remeasure"]["previous"] = prev
        if ev.get("roofline"):
            rst = gpu_state(ev.get("gpu") or gpu_from_device({"name": ev["roofline"]["device"]["name"]}) or DEFAULT_GPU)
            rst["roofline"], rst["data"] = ev["roofline"], True
        if ev.get("devlab"):
            print(f"{path}: ignored its Loom-only DevLab sweep (card performance is make_info.py perf on a devlab-perf job)", file=sys.stderr)
    for gpu, state in G.items():
        vk = state["baselines"].get("vulkan")
        if xsj_enabled(gpu) and vk and (state["baseline"] or {}).get("name", "llama.cpp") == "llama.cpp":
            errs = xsj_vulkan_comparison_errors(state["sessions"], vk["session"], f"{gpu}.performance.baselines.vulkan.session")
            if errs:
                sys.exit("\n".join(errs))
    if not a.repo:
        sys.exit("make_info.py build: --repo is required without --from-info")
    if a.org:   # the same repo name under another org (the staging flow)
        a.repo = f"{a.org}/{a.repo.split('/')[-1]}"
    if not a.generator_commit:
        a.generator_commit = skills_checkout(__file__)[0]
    for k, v in (("license", a.license), ("output", a.output), ("memory_bytes", a.memory_bytes)):
        if v is not None:
            card[k] = v
    # what the package's own files already say is not repeated
    gpus = [g for g in GPUS if g in G or g in (a.gpus or "").split(",")]
    tags = [t for t in card.get("tags") or [] if t not in derived_tags(facts["features"], gpus or (DEFAULT_GPU,))]
    card.pop("tags", None)
    if tags:
        card["tags"] = tags
    if card.get("output") == facts["output"]:
        card.pop("output")
    if facts["memory_bytes"] is not None:
        card.pop("memory_bytes", None)
    if "license" in card and card["license"] is None:
        card.pop("license")
    if facts["generator"]:
        versions.pop("package", None)   # the build stamp in llm_config.json wins

    # per-GPU serving settings: the command line, then the fit table
    for spec, key in ((a.gpu_memory, "memory_bytes"), (a.served_context, "served_context")):
        for item in spec or []:
            gpu, _, n = item.partition("=")
            if gpu not in GPUS or not n.isdigit():
                sys.exit(f"--{key.replace('_', '-')} {item}: expected GPU=N with GPU one of {', '.join(GPUS)}")
            gpu_state(gpu)["meta"][key] = int(n)
    for gpu, fit in fit_tables(a.fit):
        if gpu in gpus or gpu in G:
            mem, ctx, need = fit_settings(fit, a.repo, gpu)
            m = gpu_state(gpu)["meta"]
            if need is not None:
                m.update(state="unsupported", required_bytes=need)
            else:
                m.pop("state", None)
                m.pop("required_bytes", None)
                for k in ("memory_bytes", "served_context"):
                    m.pop(k, None)
                if mem is not None:
                    m["memory_bytes"] = mem
                if ctx is not None:
                    m["served_context"] = ctx
                if need is None:
                    write_gpu_preset(a.pkg, pkg["model"], fit, a.repo, ctx, gpu)
    for gpu, (doc, entry) in dev_serve.items():   # how the GPU serves this package (fleet/devices), and its preset
        m = gpu_state(gpu)["meta"]
        for k in ("state", "required_bytes", "memory_bytes", "served_context"):
            m.pop(k, None)
        m.update(device_meta(gpu, doc, entry, facts["features"], facts.get("weight_bytes"), facts.get("sdk")))
        write_device_preset(a.pkg, gpu, doc, entry)
    for gpu, (doc, entry) in dev_serve.items():   # a GPU that shares another's performance section: that GPU is on the card
        share = doc.get("share_section_with")
        if share and (share in G or share in (a.gpus or "").split(",")):
            gpu_state(gpu)["meta"]["shares_section_with"] = share
    setups = card_bench_setups(a.nightly, a.repo)   # where each GPU's rows are measured: the card's repo-tracked entry, stamped every build
    for gpu in sorted(set(G) | set(setups)):
        m = gpu_state(gpu)["meta"]
        m.pop("bench_setup", None)
        if setups.get(gpu):
            m["bench_setup"] = setups[gpu]
    gpus = [g for g in GPUS if g in G or g in (a.gpus or "").split(",")]
    for g in (a.gpus or "").split(",") if a.gpus else []:
        if g and g not in GPUS:
            sys.exit(f"--gpus {g}: not one of {', '.join(GPUS)}")
    pcfg = os.path.join(a.pkg, "llm_config.json")
    for g, why in non_targets(load_json(pcfg) if os.path.exists(pcfg) else {}).items():   # a format without a fast path on the device's family
        if g in gpus and not G.get(g, {}).get("data"):
            gpu_state(g)["meta"].update(state="not_a_target", reason=why)

    def gate_rows(gates):
        out = {}
        for name in sorted(gates):
            if gates[name][2] is not None:   # kept from --from-info as published
                out[name] = gates[name][2]
                continue
            g = gates[name][1]
            t = g.get("time")
            row = {"status": g["status"], "level": g.get("level"), "date": t[:10] if t else None,
                   "source": sources.add(g["source"]), "detail": g.get("detail")}
            if g.get("programs_sha256"):
                row["programs_sha256"] = g["programs_sha256"]
            out[name] = row
        return out
    gate_out = {g: gate_rows(G[g]["gates"]) for g in G}
    # every feature, so a dashboard reads them from info.json alone: the package's and upstream's facts, then the gates'
    # sampling proof, then evidence (an old report's greedy-only sampling, only without a sampling gate). The sampling
    # gate of any GPU proves it.
    feats = facts["features"]
    any_gates = {}
    for g in GPUS:
        for n, row in (gate_out.get(g) or {}).items():
            if not historical_xsj_gate(g, row, measured_programs):
                any_gates.setdefault(n, row)
    if "sampling" in card_features and "sampling" not in any_gates:
        feats["sampling"] = card_features["sampling"]
    card["features"] = {**with_gate_features(feats, facts["kind"], any_gates), **{k: v for k, v in card_features.items() if k != "sampling"}}
    devices = {}
    for gpu in gpus:
        st = G.get(gpu) or {"meta": {}, "sessions": [], "baselines": {}, "gates": {}, "baseline": None, "roofline": None, "data": False}
        d = dict(st["meta"])
        has = st["data"] or bool(gate_out.get(gpu) or st["sessions"] or st["baselines"] or st["roofline"])
        if has:
            d.pop("state", None)
            d.pop("required_bytes", None)
            d.pop("reason", None)
            d["gates"] = gate_out.get(gpu) or {}
            if st["sessions"] or (st["baselines"] and xsj_enabled(gpu)):
                d["performance"] = {"baseline": st["baseline"] or {"name": "llama.cpp", "version": None, "args": None},
                                    "sessions": st["sessions"]}
                if st["baselines"]:
                    d["performance"]["baselines"] = st["baselines"]
            if st["roofline"]:
                d["roofline"] = st["roofline"]
            if st.get("remeasure") and st["remeasure"]["programs_sha256"] == programs_sha256(a.pkg):   # about this package only
                d["remeasure"] = st["remeasure"]
                for k, imp in (st["remeasure"].get("improved") or {}).items():   # confirmed faster in 2 runs: the card value is the runs' mean
                    row = next((s["metrics"][k] for s in reversed(st["sessions"]) if k in s["metrics"]), None)
                    if row is not None:
                        row["loom"], row["loom_runs"] = imp["loom"], imp["runs"]
            cap = GPUS[gpu]["memory_bytes"]
            base_mem = facts["memory_bytes"] or card.get("memory_bytes")
            if cap and "memory_bytes" not in d and base_mem and base_mem > cap:
                d["memory_bytes"] = cap   # the package's budget is more than this GPU has
        elif "state" not in d:
            d["state"] = "not_measured"
        devices[gpu] = d
    info = {"schema": SCHEMA_ID, "repo": a.repo, "card": card,
            "versions": {"card_generator": a.generator_commit, **versions},
            "sources": sources.by_id, "devices": devices}
    served = package_facts(load_package(a.pkg))   # model.json as written above, with the GPU presets added
    for gpu in [g for g in devices if serves(info, g)] or [g for g in devices if g == DEFAULT_GPU]:
        devices[gpu]["quick_start"] = quick_start(info, served, gpu)
    if a.report:
        info["report"] = a.report
    if a.status and a.status != "active":
        info["status"] = a.status
    if a.next_steps:
        info["next_steps"] = a.next_steps
    used = {s["source"] for d in devices.values() for s in (d.get("performance") or {}).get("sessions", [])}
    used |= {m["baseline_from"]["source"] for d in devices.values() for s in (d.get("performance") or {}).get("sessions", [])
             for m in s["metrics"].values() if m.get("baseline_from")}
    used |= {b["session"]["source"] for d in devices.values() for b in ((d.get("performance") or {}).get("baselines") or {}).values()}
    used |= {m["baseline_from"]["source"] for d in devices.values() for b in ((d.get("performance") or {}).get("baselines") or {}).values()
             for m in b["session"]["metrics"].values() if m.get("baseline_from")}
    used |= {g["source"] for d in devices.values() for g in (d.get("gates") or {}).values()}
    for d in devices.values():
        r = d.get("remeasure")
        while r:   # a chained re-measure (identical on top of a re-measured build) keeps its previous blocks' sources
            used |= {r["source"]} | ({r["first_source"]} if r.get("first_source") else set())
            r = r.get("previous")
    info["sources"] = {k: v for k, v in sources.by_id.items() if k in used}
    require_valid(info, programs=measured_programs)
    out = dumps(info)
    if a.o == "-":
        sys.stdout.write(out)
    else:
        a.o = a.o or os.path.join(a.pkg, "info.json")
        with open(a.o, "w", encoding="utf-8", newline="\n") as f:
            f.write(out)
        print(f"wrote {a.o}", file=sys.stderr)


# ---------------------------------------------------------------- perf logs -> evidence

DOC = {1000: "prefill_1k", 2000: "prefill_2k", 8000: "prefill_8k", 16000: "prefill_16k", 32000: "prefill_32k"}


def perf_rows(path, kind=None, label=None):
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if kind and r.get("kind", kind) != kind:
            continue
        if label and r.get("label", label) != label:
            continue
        rows.append(r)
    return rows


DECODE = (("decode_tps", "decode"), ("decode_tps_2k", "decode_2k"), ("decode_tps_32k", "decode_32k"))


def metric_samples(rows):
    """{metric: [values]} of perf.py rows (prefill samples bucketed by prompt tokens, as bench_common does). A row measured
    with --repeat-rows carries r["samples"] {metric: [the repeats]} (card metric names): those replace its single value."""
    out = {}
    for r in rows:
        one = {}
        for k, m in DECODE:
            if r.get(k) is not None:
                one.setdefault(m, []).append(r[k])
        for p in r.get("prefill", []) + r.get("prefill_long", []):
            n = min(DOC, key=lambda x: abs(x - p["prompt_tokens"]))
            one.setdefault(DOC[n], []).append(p["prefill_tps"])
        if r.get("agg_tps") is not None:
            one.setdefault("streams4", []).append(r["agg_tps"])
        one.update({m: v for m, v in (r.get("samples") or {}).items() if v})
        for m, v in one.items():
            out.setdefault(m, []).extend(v)
    return out


def split_sessions(rows):
    """Rows split into serve sessions: devlab_perf.sh writes {"session_end": V} after each session's runs. Rows without any
    marker (older runs, a single local log): every row is its own session (a round)."""
    out, cur, marked = [], [], False
    for r in rows:
        if "session_end" in r:
            marked = True
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(r)
    if cur:
        out.append(cur)
    return out if marked else [[r] for s_ in out for r in s_]


def read_rows(path):
    """The JSON rows of a perf / c4 log (lines that are not JSON objects are skipped; a bare number is a c4 agg_tps)."""
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
        elif line:
            try:
                rows.append({"agg_tps": float(line)})
            except ValueError:
                pass
    return rows


def session_values(rows, fn=None):
    """({metric: [per-session value]}, {metric: [per-session sample counts]}) of rows split into sessions: a session's
    value is the MEDIAN of its samples (the one rule of every card value, the Strix A/B and the llama.cpp rows)."""
    fn = fn or metric_samples
    out, counts = {}, {}
    for sess in split_sessions(rows):
        for k, vals in fn(sess).items():
            if vals:
                out.setdefault(k, []).append(statistics.median(vals))
                counts.setdefault(k, []).append(len(vals))
    return out, counts


def acceptance_samples(rows, c4_path=None):
    """{metric: [drafted-token acceptance]} of perf.py rows ("acceptance" per decode request) and c4_steady.py JSON
    lines ("acceptance" over the 4 streams): the acceptance of the text each drafted metric decoded."""
    out = {}
    for r in rows:
        for k, m in DECODE:
            if (r.get("acceptance") or {}).get(k) is not None:
                out.setdefault(m, []).append(r["acceptance"][k])
    for line in open(c4_path, encoding="utf-8") if c4_path else []:
        if line.strip().startswith("{") and json.loads(line).get("acceptance") is not None:
            out.setdefault("streams4", []).append(json.loads(line)["acceptance"])
    return out


def with_acceptance(metrics, acc):
    """Adds each metric's session acceptance (median over the sessions of each session's median) to metrics, in place."""
    for k, vals in acc.items():
        if k in metrics and vals:
            metrics[k]["acceptance"] = round(statistics.median(vals), 3)
    return metrics


def loom_sessions(rows, c4_path=None):
    """The Loom (or one llama.cpp engine's) measurement as per-session values: ({metric: [per-session median]},
    {metric: [per-session sample counts]}, {metric: [per-session median acceptance]}); streams4 from the c4_steady.py log
    (a session = one serve session of its runs; the value of a session is the median of its runs). One function for
    the cards (cmd_perf) and the Strix A/B (strix_ab_compare.py)."""
    vals, counts = session_values(rows)
    acc, _ = session_values(rows, acceptance_samples)
    if c4_path:
        sess = c4_sessions(c4_path)
        if sess:
            vals["streams4"] = [statistics.median(v) for v, _ in sess]
            counts["streams4"] = [len(v) for v, _ in sess]
        a4 = [statistics.median(a) for _, a in sess if a]
        if a4:
            acc["streams4"] = a4
    return vals, counts, acc


def c4_sessions(path):
    """The aggregate rates of c4_steady.py's runs (its JSON lines, or one number per line), per serve session
    ({"session_end": V} markers; a file without any is one session). A run that measured nothing (a rate <= 0, or a
    window <= 0 s: every stream failed) is skipped, with a note: a crash, not data."""
    rows = read_rows(path)
    out = []
    for rs in (split_sessions(rows) if any("session_end" in r for r in rows) else [rows]):
        vals = []
        for r in rs:
            if r.get("agg_tps") is None:
                continue
            if r["agg_tps"] <= 0 or r.get("window_s", 1) <= 0:
                print(f"{path}: skipped an invalid c4_steady run: {json.dumps(r)[:120]}", file=sys.stderr)
                continue
            vals.append(r["agg_tps"])
        if vals:
            out.append((vals, [r["acceptance"] for r in rs if r.get("acceptance") is not None]))
    return out


def c4_samples(path):
    """All the runs of c4_sessions, flat."""
    return [v for vals, _ in c4_sessions(path) for v in vals]


def summary(key, vals):
    """A card value: the median of the per-session values (a session recorded before this rule has no "aggregate" key:
    it is the mean of N rounds and is never recomputed)."""
    if not vals:
        return None
    return round(statistics.median(vals), 1)


def baseline_version(text, backend="rocm"):
    tag = build_tag(text)
    return f"llamacpp-{backend}/{tag}" if tag and text == tag else text


def refused_tokens(rows, package, measured):
    """{card metric: prompt tokens} of the long documents the Loom server refused (perf.py rows' over_context) and
    the session did not measure: each prompt re-rendered from its row's nonce and counted with the package's
    tokenizer (null without --package, or for a row from before perf.py logged its nonce)."""
    if not any(r.get("over_context") for r in rows):
        return {}
    from bench_common import Package, long_prompt   # needs requests: only when a document was refused
    card_key = {v: k for k, v in ROOFLINE_METRIC.items()}
    pkg = Package(package) if package and os.path.exists(os.path.join(package, "tokenizer.json")) else None
    out = {}
    for r in rows:
        for k in r.get("over_context", []):
            if card_key[k] in measured:
                continue
            n = None
            if pkg and r.get("nonce"):
                think = {"on": True, "off": False}.get(r.get("thinking"))
                msgs = [{"role": "user", "content": long_prompt(k, r["nonce"])}]
                n = len(pkg.ids(pkg.render_messages(msgs, None, think)))
            prev = out.get(card_key[k])
            out[card_key[k]] = n if prev is None else (prev if n is None else min(prev, n))
    return out


def runs_of(key, sessions, c4_path):
    """The per-run values a card metric records: the per-session medians; streams4: its runs (c4_steady.py), whose median
    is also the median of the session medians when the job had one session."""
    return c4_samples(c4_path) if key == "streams4" and c4_path else sessions[key]


def drafted_file(spec):
    """The c4_steady.py log of --c4-llama-drafted (None for unsupported:REASON)."""
    return None if not spec or spec.startswith("unsupported:") else spec


def faster_streams4(metrics, drafted):
    """Methodology rule 4: the baseline engine's 4 streams count with its faster load. metrics["streams4"] holds the undrafted
    load (--c4-llama, may be absent); DRAFTED is the drafted load's c4_steady.py log, or unsupported:REASON. Sets baseline /
    baseline_runs to the faster load, baseline_drafting to which, and keeps the other as baseline_alternative (diagnostic)."""
    m = metrics["streams4"]
    und = {"drafting": "undrafted", "baseline": m.get("baseline"), "baseline_runs": m.get("baseline_runs")}
    if drafted.startswith("unsupported:"):
        dr = {"drafting": "drafted", "baseline": None, "reason": drafted.split(":", 1)[1].strip()}
    else:
        vals, _ = c4_sessions_values(drafted)
        dr = {"drafting": "drafted", "baseline": summary("streams4", vals), "baseline_runs": c4_samples(drafted)}
    loads = [x for x in (dr, und) if x["baseline"] is not None]
    if not loads:
        sys.exit(f"--c4-llama-drafted {drafted}: no 4-stream rate with or without drafting")
    win = max(loads, key=lambda x: x["baseline"])
    other = und if win is dr else dr
    m["baseline"], m["baseline_drafting"] = win["baseline"], win["drafting"]
    if win.get("baseline_runs"):
        m["baseline_runs"] = win["baseline_runs"]
    else:
        m.pop("baseline_runs", None)
    if other["baseline"] is not None or other.get("reason"):
        m["baseline_alternative"] = {k: v for k, v in other.items() if v is not None or k == "baseline"}


def c4_drafted(path):
    """Whether a c4_steady.py log's server drafted: True when a run reports acceptance, False when every run decoded one token per
    event on every stream (no drafted token accepted or proposed), None when the log cannot tell (an older log without the counts)."""
    runs = []
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict) and "agg_tps" in r:
            runs.append(r)
    if any(r.get("acceptance") is not None for r in runs):
        return True
    if runs and all(r.get("per_stream_events") and r.get("per_stream_events") == r.get("per_stream_tokens") for r in runs):
        return False
    return None


def gate_finding(preset_c4, nodraft_c4, band):
    """Methodology rule 4's check of the shipped preset's drafting gate at 4 streams: a sentence when the draft_depth 0 diagnostic run
    (NODRAFT_C4) beats the preset's (PRESET_C4) by more than BAND (the gate picked the slower load: a finding to report, never a reason to
    show the other load), else None. Either log missing or without a rate: None."""
    if not (preset_c4 and nodraft_c4 and os.path.exists(preset_c4) and os.path.exists(nodraft_c4)):
        return None
    p, n = c4_sessions_values(preset_c4)[0], c4_sessions_values(nodraft_c4)[0]
    if not p or not n:
        return None
    p, n = statistics.median(p), statistics.median(n)
    if n > p * (1 + band):
        return (f"the drafting gate picked the slower 4-stream load: shipped preset {p:.1f} tok/s, drafting off {n:.1f} tok/s "
                f"({(n / p - 1) * 100:+.1f} %)")
    return None


def c4_sessions_values(path):
    """([per-session median], [per-session run counts]) of a c4_steady.py log, as loom_sessions reads it."""
    sess = c4_sessions(path)
    return [statistics.median(v) for v, _ in sess], [len(v) for v, _ in sess]


def merged_differs(stored, new):
    """The differs lines of an engine after a merged job: each NEW line replaces the one stored line of this engine on its topic (the text
    before ": ", e.g. "engine"), the first such line only; a line on a topic not stored is added."""
    out, used = list(stored), set()
    topic = lambda t: t.split(": ", 1)[0] if ": " in t else None
    for n in new:
        if n in out:
            continue
        i = next((j for j, d in enumerate(out) if j not in used and topic(n) and topic(d) == topic(n)), None)
        if i is None:
            out.append(n)
            used.add(len(out) - 1)
        else:
            out[i] = n
            used.add(i)
    return out


def merge_baseline_rows(st, perf, sess, path):
    """make_info.py perf --merge-rows of the main baseline (llama.cpp ROCm, or vLLM): each row's value replaces the baseline of the session
    the card shows for that row (its Loom value stays, from its own job), recording this job as baseline_from (the card's reuse note names
    both jobs, methodology rule 17). Refused for a row no session shows or a build other than the card's."""
    base = st.get("baseline") or {}
    want = (perf.get("baseline") or {}).get("version")
    if want and base.get("version") and want != base["version"]:
        sys.exit(f"{path}: the rows were measured on {want}, the card's baseline is {base['version']}: a merged row needs the card's build")
    for k, m in sess["metrics"].items():
        i = next((j for j in range(len(st["sessions"]) - 1, -1, -1) if k in st["sessions"][j]["metrics"]), None)
        if i is None:
            sys.exit(f"{path}: no stored session shows {k}: a merged baseline row needs the card's Loom row")
        row = {f: v for f, v in st["sessions"][i]["metrics"][k].items()
               if f not in ("baseline", "baseline_runs", "baseline_drafting", "baseline_alternative", "baseline_from")}
        row.update({f: m[f] for f in ("baseline", "baseline_runs", "baseline_drafting", "baseline_alternative") if m.get(f) is not None},
                   baseline_from={"date": sess["date"], "source": sess["source"]})
        st["sessions"][i] = dict(st["sessions"][i], metrics={**st["sessions"][i]["metrics"], k: row})


def copy_baselines(metrics, old, gpu):
    """Sets each metric's llama.cpp value (baseline, baseline_runs) from the card OLD's value of GPU (card_metrics: the last session that measured the row)
    and records where that value was measured: baseline_from = {"date", "source": the source block}, the original provenance of the value (a value that
    OLD itself took from another job keeps its own). Rows OLD has no llama.cpp value for keep none. Stops when nothing could be copied."""
    require_valid(old)
    view = gpu_view(old, gpu)
    sessions = (view.get("performance") or {}).get("sessions") or []
    shown = card_metrics(view)
    n = 0
    for k, m in metrics.items():
        row, i = shown.get(k, (None, None))
        if not row or row.get("baseline") is None:
            continue
        m["baseline"] = row["baseline"]
        if row.get("baseline_runs"):
            m["baseline_runs"] = row["baseline_runs"]
        for f in ("baseline_drafting", "baseline_alternative"):   # streams4: which load the value is (methodology rule 4)
            if row.get(f) is not None:
                m[f] = row[f]
        bf = row.get("baseline_from") or {"date": sessions[i]["date"], "source": sessions[i]["source"]}
        m["baseline_from"] = {"date": bf["date"], "source": old["sources"][bf["source"]]}
        n += 1
    if not n:
        sys.exit(f"{old.get('repo')}: no llama.cpp value on {gpu} to copy: a Loom-only job needs the previous card's table")


def measurement_identity(a):
    """Read the recorded source and check the benchmark's program stamp against the package being carded."""
    src = source_arg(a)
    digest = programs_sha256(a.package) if a.package else None
    if a.source_kind == "xsj" and not a.package:
        sys.exit("XSJ evidence requires --package with the programs measured on the leased host")
    gpu = gpu_key(a, src).get("gpu")
    row = {"programs_sha256": a.fetched_programs}
    errs = xsj_measurement_errors(row, src, gpu, f"{a.cmd} (--run, --device, --hrx-loom, --fetched-programs)", digest or "")
    if errs:
        sys.exit("\n".join(errs))
    if a.fetched_programs and a.package and a.fetched_programs != digest:
        sys.exit(f"the run fetched programs {a.fetched_programs[:12]}, the package has {digest[:12] if digest else 'no programs'}: "
                 "the card was republished in between; re-run")
    return src, digest


def cmd_perf(a):
    if a.source_kind == "local" and not (a.power_mode and a.power_evidence):
        sys.exit("perf --source-kind local: a card's performance comes from AMD DevLab Dispatch (a devlab-perf job: loom-fleet "
                 "reference/publish.md step 3), or from a local machine at a named non-default power mode with its evidence "
                 "(--power-mode LABEL --power-evidence power_steps.json; every engine re-measured in that job, methodology rule 18)")
    if a.source_kind != "local" and a.power_mode:
        sys.exit("--power-mode belongs to a local session (--source-kind local); DevLab runners run at their registered default")
    if a.source_kind not in PERF_SOURCE_KINDS + ("local",):
        sys.exit(f"perf --source-kind {a.source_kind}: not a performance source")
    if a.source_kind == "xsj" and a.baseline_from_info:
        sys.exit("XSJ performance requires its own baseline measurements instead of --baseline-from-info")
    src, psha = measurement_identity(a)
    if a.perf_log:
        loom_rows = perf_rows(a.perf_log, "loom", a.loom_label)
        llama_rows = perf_rows(a.perf_log, "llama", a.llama_label)
    else:
        loom_rows = perf_rows(a.loom_jsonl) if a.loom_jsonl else []
        llama_rows = perf_rows(a.llama_jsonl) if a.llama_jsonl else []
    ls, lcount, lacc = loom_sessions(loom_rows, a.c4_loom)
    bs, bcount, _ = loom_sessions(llama_rows, a.c4_llama)
    keep = a.metrics.split(",") if a.metrics else METRIC_KEYS
    extra = a.backend != "rocm"   # a further llama.cpp backend: a baseline-only session (no Loom values)
    if extra and (loom_rows or a.c4_loom):
        sys.exit(f"perf --backend {a.backend}: the session holds the {a.backend} engine's runs only (no Loom files)")
    rows_only = extra or a.merge_rows   # the main baseline's rows re-measured alone (--merge-rows): baseline values only, merged at build
    if a.merge_rows and not extra and (loom_rows or a.c4_loom or a.baseline_from_info):
        sys.exit("perf --merge-rows (the main baseline): the baseline engine's files only; Loom's rows go in a session of their own")
    metrics = {}
    for k in keep:
        if k not in ls and k not in bs:
            continue
        m = {"baseline": summary(k, bs.get(k))} if rows_only else {"loom": summary(k, ls.get(k)), "baseline": summary(k, bs.get(k))}
        if ls.get(k):
            m["loom_runs"] = runs_of(k, ls, a.c4_loom)
        if bs.get(k):
            m["baseline_runs"] = runs_of(k, bs, a.c4_llama)
        metrics[k] = m
    with_acceptance(metrics, lacc)
    if a.c4_loom and "streams4" in metrics and not extra:   # which Loom load the 4-stream row is (methodology rule 4: the shipped preset)
        drafted = c4_drafted(a.c4_loom)
        if drafted is not None:
            metrics["streams4"]["loom_drafted"] = drafted
        # stated by the caller; a run with acceptance can only be a drafting load, i.e. the preset; an older undrafted log stays unlabelled
        load = a.c4_loom_load or ("nodraft" if a.c4_loom_nodraft else "preset" if drafted else None)
        if load:
            metrics["streams4"]["loom_load"] = load
    if a.c4_llama_drafted and "streams4" in keep:
        metrics.setdefault("streams4", {"baseline": None} if rows_only else {"loom": None, "baseline": None})
        faster_streams4(metrics, a.c4_llama_drafted)
    if a.baseline_from_info:
        if extra or llama_rows:
            sys.exit("--baseline-from-info replaces the llama.cpp logs: give a Loom-only job's files")
        if not a.gpu:
            sys.exit("--baseline-from-info needs --gpu (whose table's llama.cpp rows are copied)")
        copy_baselines(metrics, load_info(a.baseline_from_info), a.gpu)
    if rows_only:
        ls, lcount = bs, bcount   # the runs counted are the baseline engine's
    dp = [len(ls[k]) for k in keep if k in ls and k != "streams4"]
    runs = {"decode_prefill": max(dp) if dp else None,
            "streams4": (len((metrics.get("streams4") or {}).get("baseline_runs") or []) or None) if rows_only and "streams4" in keep else
                        len(runs_of("streams4", ls, a.c4_loom)) if "streams4" in keep and ls.get("streams4") else None}
    rep = {k: max(lcount[k]) for k in keep if k in lcount and k != "streams4" and max(lcount[k]) > 1}
    if rep:
        runs["samples"] = rep   # rows measured several times per session (perf.py --repeat-rows): samples per session
    c4_rows = [r for f in (a.c4_loom, a.c4_llama, drafted_file(a.c4_llama_drafted)) if f for r in read_rows(f)]   # c4_steady.py lines carry their time
    date = a.date or max([r["time"][:10] for r in loom_rows + llama_rows + c4_rows if r.get("time")] or [None], key=lambda x: x or "")
    if not date:   # a session without a day renders as "Measured not recorded" on the card
        sys.exit("perf: no row carries a time (an older c4_steady.py log): give --date YYYY-MM-DD, the job's day")
    commands = list(a.command or [])
    if a.commands_file:
        commands += [line.rstrip("\n") for line in open(a.commands_file, encoding="utf-8") if line.strip()]
    if a.power_mode:
        dev = registry.roofline_presets()[GPUS[a.gpu or DEFAULT_GPU]["roofline"]]   # the registry row roofline.py reads
        modes, default = dev.get("power_modes") or {}, dev.get("power_default", "spec")
        if a.power_mode not in modes or a.power_mode == default:
            sys.exit(f"--power-mode {a.power_mode}: not a non-default power mode of {dev['name']} "
                     f"(measured modes {', '.join(sorted(modes)) or 'none'}; default {default})")
        pw = power_block(a.power_evidence, a.power_mode)
        if not pw["engines"]:
            sys.exit(f"--power-evidence {a.power_evidence}: no per-engine power samples (power_steps.py output of the job)")
        src.update(power_mode=a.power_mode, power=pw)
    session = {"date": date, "source": src, "runs": runs, "aggregate": "median", "metrics": metrics,
               "programs_sha256": psha}
    if not extra:
        session["commands"] = commands
    over = refused_tokens(loom_rows, a.package, set(ls))
    if over and not extra:   # perf.py: the Loom server refused these documents as over its context (card_lib.over_context)
        session["over_context"] = over
    perf = {"session": session}
    if a.baseline_version or a.baseline_args or a.baseline_name != "llama.cpp" or (a.source_kind == "xsj" and a.differs):
        perf["baseline"] = {"name": a.baseline_name, "version": baseline_version(a.baseline_version, a.backend) if a.baseline_version else None,
                            "args": a.baseline_args}
    if extra:
        perf["backend"] = a.backend
        if a.merge_rows:   # some rows of this backend re-measured: build merges them into the stored session (each row names its job)
            perf["merge"] = True
        perf["baseline"] = dict(perf.get("baseline") or {"name": a.baseline_name, "version": None, "args": None})
        if a.baseline_sha256:
            perf["baseline"]["sha256"] = a.baseline_sha256
        if a.baseline_model:   # another engine running ITS OWN model file (Gufo): named on the card, never the margin's baseline
            perf["baseline"]["model"] = {"file": a.baseline_model, "sha256": a.baseline_model_sha256, "label": a.baseline_label}
        elif a.baseline_label:   # the same engine in another configuration (llama.cpp -lm mmap): its own column header
            perf["baseline"]["label"] = a.baseline_label
    elif a.baseline_model:
        sys.exit("--baseline-model is for a further baseline engine (--backend NAME other than rocm)")
    elif a.merge_rows:   # the main baseline's rows re-measured alone: build puts each into the row the card shows (baseline_from: this job)
        perf["merge"] = True
    if a.differs and "baseline" in perf:   # the main baseline too: a Loom-side note or a cell llama.cpp cannot run (rule: never silent)
        perf["baseline"]["differs"] = a.differs
    write_json(a.o, {"evidence": EVIDENCE_ID, **gpu_key(a, session["source"]), "performance": perf})
    print(f"wrote {a.o}: " + ", ".join(f"{k} {m.get('loom')}/{m['baseline']}" for k, m in metrics.items()), file=sys.stderr)


def power_block(path, mode):
    """The power evidence of a local session (.github/scripts/power_steps.py's power_steps.json): per engine the median W and GHz of
    its busy samples, and the steps outside the expected band."""
    d = load_json(path)
    flags = [f"{r['step']}: {r['flag']}" for r in d.get("steps") or [] if r.get("flag")]
    return {"mode": mode, "sampler": d.get("source"), "busy_w": d.get("busy_w"), "band": d.get("band"),
            "engines": {k: {x: v[x] for x in ("median_w", "median_ghz", "p95_w", "busy") if x in v} for k, v in (d.get("engines") or {}).items()},
            "flags": flags}


# ---------------------------------------------------------------- gate results -> evidence

ACCEPT = re.compile(r"acceptance (\d+(?:\.\d+)?)% of (\d+) proposals")


def gates_from_file(path, time, level):
    text = open(path, encoding="utf-8").read()
    src_gates = []
    if text.lstrip().startswith("{"):
        g = json.loads(text)
        time = time or g.get("ts")
        level = level or g.get("level")
        for n, x in g.get("gates", {}).items():
            src_gates.append((n, "pass" if x.get("pass") else "fail", x.get("detail")))   # logits_V.json / conformance_V.json carry a detail
        return src_gates, time, level
    m = re.search(r"^GATES (PASS|FAIL) level=(\w+) \d+s (\{.*\})\s*$", text, re.M)
    if m:
        level = level or m.group(2)
        for n, v in ast.literal_eval(m.group(3)).items():
            src_gates.append((n, "pass" if v == "PASS" else "fail", None))
        return src_gates, time, level
    m = re.search(r"^(\d+)/(\d+) passed\s*$", text, re.M)
    if m:
        ok = m.group(1) == m.group(2)
        failed = re.findall(r"^FAIL (\S+)", text, re.M)
        return [("kernel_tests", "pass" if ok else "fail",
                 f"{m.group(1)}/{m.group(2)}" + (f"; failed: {', '.join(failed)}" if failed else ""))], time, level
    sys.exit(f"{path}: no gates.json, GATES line or 'N/M passed' line found")


def acceptance(paths):
    """The spec gate's acceptance fraction from the first file that reports one, or None."""
    for p in paths:
        if p and os.path.isfile(p):
            found = ACCEPT.findall(open(p, encoding="utf-8", errors="replace").read())
            if found:
                return round(float(found[-1][0]) / 100, 3)
    return None


def cmd_devices(a):
    """Validate the per-device results files and list, per device, the models it serves (a data file's author runs this before a PR)."""
    docs = load_device_results(a.dir)   # exits on an invalid file
    for gpu, doc in docs.items():
        fits = [s for s, m in doc["models"].items() if m["fits"]]
        measured = [s for s in fits if doc["models"][s].get("evidence")]
        print(f"{gpu}: {len(doc['models'])} models, {len(fits)} fit, {len(measured)} with evidence"
              + (f", shares the {doc['share_section_with']} section" if doc.get("share_section_with") else ""))
    if not docs:
        print("no device results files")


def cmd_gates(a):
    src, psha = measurement_identity(a)
    out, spec_date, logs = [], None, [a.spec_log] if a.spec_log else []
    for path in a.files:
        gs, time, level = gates_from_file(path, a.time, a.level)
        if not time:
            sys.exit(f"{path}: no timestamp in the file; pass --time")
        for n, st, detail in gs:
            out.append({"name": n, "status": st, "level": None if n == "kernel_tests" else level, "time": time,
                        "source": src, "detail": detail, "programs_sha256": psha})
            if n == "spec":
                spec_date = time[:10]
        if not a.spec_log:
            d = os.path.dirname(os.path.abspath(path))
            logs += [os.path.join(d, "gates_spec.log"), path if path.endswith(".out") else os.path.join(d, "gates.out")]
    ev = {"evidence": EVIDENCE_ID, **gpu_key(a, src), "gates": out}
    acc = acceptance(logs) if spec_date and a.source_kind in PERF_SOURCE_KINDS else None
    if acc is not None:
        ev["performance"] = {"session": {"date": spec_date, "source": src, "runs": {"decode_prefill": None, "streams4": None},
                                         "commands": [], "programs_sha256": psha,
                                         "metrics": {"spec_acceptance": {"loom": acc}}}}
    write_json(a.o, ev)
    print(f"wrote {a.o}: " + ", ".join(f"{g['name']}={g['status']}" for g in out)
          + (f", spec_acceptance={acc}" if acc is not None else ""), file=sys.stderr)


# ---------------------------------------------------------------- same-runner re-measure (A/B) -> evidence

def cmd_remeasure(a):
    """A strix_ab_compare.py result (the package re-measured against the build whose sessions the card shows, one
    runner, one job): every card metric within the band, else refused (the stop rule, not a card fact)."""
    x = load_json(a.cmp)
    a.gpu = a.gpu or DEFAULT_GPU
    if not a.package:
        sys.exit("remeasure: --package (the package re-measured) is required")
    improved = {}   # out of margin only by rows FASTER than the card in both runs (the ratchet): their new values go on the card
    if x["verdict"] == "out_of_margin" and not x.get("gate_failures"):
        if not a.first_cmp:
            sys.exit(f"{a.cmp}: verdict out_of_margin: --first-cmp (the first run's comparison) is needed to confirm the rows are faster in both runs")
        f = load_json(a.first_cmp)
        if (x.get("first_run") or {}).get("job") != f.get("job"):
            sys.exit(f"{a.first_cmp}: is not the first run {a.cmp} was compared with ({(x.get('first_run') or {}).get('job')})")
        slower = []
        for k in x["out_of_margin"]:
            if k.startswith("acceptance:"):   # informational: not a card row
                continue
            r1, r2 = f["metrics"][k], x["metrics"][k]
            if not (r1["ratio"] and r2["ratio"] and r1["ratio"] > 1 and r2["ratio"] > 1):
                slower.append(k)
            else:
                improved[k] = {"published": r2.get("card"), "loom": round((r1["new"] + r2["new"]) / 2, 1), "runs": [r1["new"], r2["new"]]}
        if slower:
            sys.exit(f"{a.cmp}: {', '.join(slower)} outside the band in both runs and not faster: refused (not within the band)")
        # out of margin only by acceptance rows (informational, not card rows): a plain within-band re-measure
    elif (x["verdict"] == "gate_fail" and x.get("gate_failures") and set(x["gate_failures"]) <= set(a.accept_gate_failure or [])
          and all(k.startswith("acceptance:") for k in x.get("out_of_band") or [])):
        pass   # every perf row within its band; the failed gates are named by the person who accepted them and stay in the card's gate table
    elif x["verdict"] != "pass" or x.get("gate_failures"):
        sys.exit(f"{a.cmp}: verdict {x['verdict']} (out of band {x.get('out_of_band')}, gate failures {x.get('gate_failures')}): not within the band")
    # a confirming re-run (strix_ab_compare.py --prev) may pass with a metric outside the band in the opposite direction to the
    # first run: the card names it
    exc = {k: m["ratio"] for k, m in x["metrics"].items() if m["status"] != "PASS" and k not in improved
           and not (x["verdict"] == "out_of_margin" and k.startswith("acceptance:"))}
    here = programs_sha256(a.package)
    if a.fetched_programs and a.fetched_programs != here:
        sys.exit(f"the run fetched programs {a.fetched_programs[:12]}, the package has {here[:12]}: re-run")
    old = a.compared_programs
    if not old:   # the compared build's programs at the revision the job fetched
        import tempfile
        from huggingface_hub import hf_hub_download, list_repo_files
        with tempfile.TemporaryDirectory() as t:
            for f in list_repo_files(a.compared_repo, revision=a.compared_revision):
                if f.startswith("program/") and f.endswith(".loom"):
                    hf_hub_download(a.compared_repo, f, revision=a.compared_revision, local_dir=t)
            old = programs_sha256(t)
    src = source_arg(a)
    date = a.date or x.get("date")
    if not date:
        sys.exit("--date is required (the job's day)")
    first_src = None
    if improved:
        if not (a.first_run and a.first_url):
            sys.exit("remeasure: --first-run and --first-url (the first run's links) are required with improved rows")
        first_src = dict(src, run=str(a.first_run), url=a.first_url)
    ev = {"evidence": EVIDENCE_ID, "gpu": a.gpu, "remeasure": {
        "date": date, "source": src, "band": x["band"], "programs_sha256": here, "compared_programs": old,
        "result": "improved" if improved else "within", **({"bands": x["bands"]} if x.get("bands") else {}),
        **({"improved": improved, "first_source": first_src} if improved else {}),
        "worst_metric": x.get("worst_metric"), "worst_ratio": x.get("worst_ratio"),
        "ratios": {k: m["ratio"] for k, m in x["metrics"].items()}, **({"exceptions": exc} if exc else {})}}
    write_json(a.o, ev)
    print(f"wrote {a.o}: {a.gpu} within +-{x['band']:.0%}" + (f" except {', '.join(improved)} (faster in both runs)" if improved else "") + f" (worst {x.get('worst_metric')} {x.get('worst_ratio')}); programs {here[:12]} ~ {old[:12]}", file=sys.stderr)


def cmd_equivalent(a):
    """Evidence that this package's default-path stages are identical (after canonicalization: fleet/stage_equiv.py) to the build
    whose performance sessions the card shows: those sessions stand for this package (the remeasure block with result
    "identical", band 0, and the proof). Refused unless the proof says equivalent."""
    a.gpu = a.gpu or DEFAULT_GPU
    if not a.package:
        sys.exit("equivalent: --package is required")
    x = load_json(a.proof)
    if x.get("equivalent") is not True:
        sys.exit(f"{a.proof}: not equivalent: no carry-over")
    here = programs_sha256(a.package)
    old = a.compared_programs or x.get("compared_programs")
    if not old:
        sys.exit("equivalent: --compared-programs (programs_sha256 of the build the card's table measured) is required")
    if old == here:
        sys.exit("equivalent: the compared build has the same programs: nothing to carry over")
    src = source_arg(a)
    date = a.date or (a.time or "")[:10] or datetime.date.today().isoformat()
    ev = {"evidence": EVIDENCE_ID, "gpu": a.gpu, "remeasure": {
        "date": date, "source": src, "band": 0, "programs_sha256": here, "compared_programs": old, "result": "identical",
        "proof": {"tool": x.get("tool") or "fleet/stage_equiv.py", "summary": x.get("summary") or "default-path stages identical after canonicalization",
                  "url": a.proof_url or x.get("url")}}}
    write_json(a.o, ev)
    print(f"wrote {a.o}: {a.gpu} programs {here[:12]} carry the sessions measured on {old[:12]} (default path identical)", file=sys.stderr)


# ---------------------------------------------------------------- roofline -> evidence

def skills_checkout(path):
    """(commit, dirty) of the loom-skills checkout holding path, or ("unknown", None)."""
    import subprocess
    d = os.path.dirname(os.path.abspath(path))
    try:
        sha = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", d, "status", "--porcelain", "--", os.path.basename(path)],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


def cached_gguf(ck):
    """The checkpoint model.json.lock pins, in the Hugging Face cache, or None."""
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    p = os.path.join(hub, "models--" + ck["repo"].replace("/", "--"), "snapshots", ck["revision"] or "", ck["file"])
    return p if ck.get("revision") and os.path.exists(p) else None


def gguf_header_stub(url, path, fetch=None):
    """Write PATH: the GGUF at URL with only its header (metadata and tensor table) read, as a sparse file of the full
    size, so GGUFReader sees every tensor's offset and size without the weights. Range reads grow from 16 MiB until the
    parsed data offset lies inside the bytes read (parsing is sequential, so every byte it consumed was real)."""
    import gguf
    import urllib.error
    import urllib.request

    def http(start, n):
        req = urllib.request.Request(url, headers={"User-Agent": "loom-skills-roofline", "Range": f"bytes={start}-{start + n - 1}"})
        tok = os.environ.get("HF_TOKEN")
        tf = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "token")
        if not tok and os.path.isfile(tf):
            tok = open(tf).read().strip()
        if tok:   # urllib drops Authorization on the cross-host redirect to the CDN (unredirected header)
            req.add_unredirected_header("Authorization", "Bearer " + tok)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:   # Range ignored: never read the whole file
                    sys.exit(f"{url}: the server ignored the range request (HTTP {r.status}); pass --gguf")
                return r.read(n), int(r.headers["Content-Range"].rpartition("/")[2])
        except urllib.error.HTTPError as e:
            sys.exit(f"{url}: HTTP {e.code} reading the GGUF header (gated repo: set HF_TOKEN); pass --gguf")
    fetch = fetch or http
    n = 16 << 20
    while True:
        data, size = fetch(0, n)
        with open(path, "wb") as f:
            f.write(data)
            f.truncate(size)
        try:
            if gguf.GGUFReader(path).data_offset <= len(data):
                return path
        except Exception:   # a header cut short parses zeros: read more
            pass
        if len(data) >= size or n >= 1 << 30:
            sys.exit(f"{url}: no complete GGUF header in the first {len(data)} bytes")
        n *= 4


def remote_gguf(ck, workdir):
    """The checkpoint model.json.lock pins, as header-only sparse copies (every split part) under WORKDIR with their real
    file names: the roofline reads only metadata and tensor sizes, so the weights are never downloaded."""
    from formats import split_parts   # on the path once roofline.py is imported
    if not ck.get("repo") or not ck.get("revision"):
        return None
    first = os.path.join(workdir, ck["file"])
    for part in split_parts(first):
        os.makedirs(os.path.dirname(part), exist_ok=True)
        rel = os.path.relpath(part, workdir).replace(os.sep, "/")
        gguf_header_stub(f"https://huggingface.co/{ck['repo']}/resolve/{ck['revision']}/{rel}", part)
    return first


def streams4_depth(cfg, spec, pkg=None, gpu=None):
    """The drafts per stream a verify pass checks at 4 streams on GPU: the occupancy gate's reduced depth (choice draft.gate.occ_depth)
    of the program set that GPU's preset serves (model.json preset "programs": llm_config_<programs>.json when the package has one,
    else CFG), else that preset's draft_depth, else the package's draft depth."""
    depth = spec[1] if spec else None
    if pkg and gpu:
        mp = os.path.join(pkg, "model.json")
        model = load_json(mp) if os.path.exists(mp) else {}
        name = gpu_preset({"presets": list(model.get("presets") or {}), "preset": next(iter(model.get("presets") or {}), None)}, gpu)
        pre = (model.get("presets") or {}).get(name) or {}
        own = os.path.join(pkg, f"llm_config_{pre['programs']}.json") if pre.get("programs") not in (None, "source") else None
        if own and os.path.exists(own):
            cfg = load_json(own)
        depth = (pre.get("execution") or {}).get("draft_depth") or depth
    occ = ((((cfg or {}).get("resolved") or {}).get("choices") or {}).get("draft.gate.occ_depth") or {}).get("value")
    return int(occ) if occ else depth


def roofline_block(facts, m, acceptance, R, bw, flops, tool, checkpoint, row_acceptance=None, skip=(), compute=None, c4_depth=None):
    """info.json "roofline" from roofline.py's model shape m (R: the roofline module). A drafted row's ceiling counts
    row_acceptance[metric] (measured in the row's own session) when given, else `acceptance` (the spec gate's).
    c4_depth: the drafts per stream at 4 streams (streams4_depth; default the preset's depth)."""
    ceil = R.ceilings(m, bw, flops, (1000, 2000, 8000, 16000, 32000))
    spec = facts["spec"]
    tpp = round(1 + acceptance * spec[1], 3) if spec and acceptance is not None else None
    metrics = {}
    for key, rk in ROOFLINE_METRIC.items():
        if not metric_applies(key, facts["kind"], facts["features"]):
            continue
        if key in skip:   # a document longer than the model's native context was never measured: no ceiling to show
            continue
        c = ceil[rk]
        basis = None
        if key == "streams4" and ceil.get("c4_steady_shared"):   # MoE: the 4 streams' experts overlap; the ceiling a run may not exceed
            c, basis = ceil["c4_steady_shared"], "shared-experts"
        row = {"ceiling": round(c, 1), "efficiency": round(R.efficiency(m, rk, c, compute=compute), 3)}
        if basis:
            row["basis"] = basis
        # A drafted row (4 streams too, when the shipped preset drafts there: methodology rule 4) counts the acceptance measured in the
        # row's own session on THIS package; with none (or 0: an undrafted 4-stream run) the row shows the single-pass ceiling.
        if spec and key in DRAFTED_ROWS:
            acc = (row_acceptance or {}).get(key)
            depth = (c4_depth or spec[1]) if key == "streams4" else spec[1]
            if acc:
                t = round(1 + acc * depth, 3)
                if key == "streams4":
                    # a hard bound never below the row's own undrafted one: the single-pass 4-stream bound (MoE: shared experts) times the
                    # tokens per verify pass at the measured acceptance and the depth the 4 streams run
                    d = max(c * t, R.drafted_row_ceiling(m, rk, depth, acc, bw)) if not basis else c * t
                else:
                    d = R.drafted_row_ceiling(m, rk, depth, acc, bw)
                row.update(ceiling=round(d, 1), efficiency=round(R.efficiency(m, rk, d, tokens_per_pass=t), 3),
                           acceptance=acc, acceptance_from="session", tokens_per_pass=t, single_pass=round(c, 1))
                if depth != spec[1]:
                    row["depth"] = depth
        metrics[key] = row
    preset = next((d["name"] for d in R.DEVICES.values() if d["bw"] == bw and any(p["flops"] == flops for p in d["power_modes"].values())), None)
    dev = {"name": preset or f"{R.DEVICE}, overridden", "bandwidth_bytes_per_s": bw, "peak_flops": flops}
    if compute and compute["label"] != "spec":   # a measured sustained rate at a power mode: say which, and keep the spec peak
        dev.update(power_mode=compute["label"], spec_peak_flops=compute["spec_flops"])
    return {"device": dev,
            "tool": tool, "checkpoint": checkpoint,
            "drafting": ({"method": spec[0], "depth": spec[1], "acceptance": acceptance, "tokens_per_pass": tpp}
                         if spec else None),
            "metrics": metrics}


def drafted_acceptance(facts, sessions, override=None):
    """(the spec gate's acceptance, {drafted metric: acceptance measured in its own session}) for the roofline, from
    measurement sessions combined as a build combines them (PKG/info.json's, then the new evidence's: per metric the
    last session that measured it). override: the gate's acceptance given on the command line."""
    if not facts["spec"]:
        return None, {}
    card = card_metrics({"performance": {"sessions": sessions}})
    gate = override if override is not None else card.get("spec_acceptance", ({}, 0))[0].get("loom")
    return gate, {k: card[k][0]["acceptance"] for k in DRAFTED_ROWS if card.get(k, ({}, 0))[0].get("acceptance") is not None}


SCREEN_REFINE_ROWS = 128   # rows the exact refine re-reads per token: a handful whose upper bound reaches the threshold (head_screen.py)


def screened_head(m, cfg):
    """The model shape a package with decode.head.screen reads (starter/head_screen.py): per decoded token a Q8_0 copy of the head
    (34 bytes per 32 values) plus the few F16 rows the exact refine re-reads, instead of the whole head. Unchanged otherwise."""
    if not (((cfg.get("resolved") or {}).get("choices") or {}).get("decode.head.screen") or {}).get("value") or not m["head_params"]:
        return m
    rows = m["head_params"] // m["geo"]["hidden"]
    screen = m["head_params"] * 34 / 32 + SCREEN_REFINE_ROWS * m["head"] / rows
    return dict(m, wb=m["wb"] - m["head"] + screen, head=screen) if screen < m["head"] else m


def cmd_roofline(a):
    import hashlib
    rdir = os.path.join(HERE, "..", "..", "..", "loom-roofline")
    sys.path.insert(0, rdir)
    import roofline as R
    if a.device is None:
        a.device = GPUS[a.gpu or DEFAULT_GPU]["roofline"]   # the preset of the GPU (radeon-r9700: the DevLab R9700S runner)
    dev = R.DEVICES[a.device]
    try:
        comp = R.compute_ceiling(a.device, a.power, a.flops)
    except ValueError as e:   # e.g. --power 85w on a device without power modes
        sys.exit(f"make_info.py roofline: {e}")
    a.bw, a.flops = a.bw or dev["bw"], comp["flops"]
    facts = package_facts(load_package(a.package))
    cfg_p = a.cfg or os.path.join(a.package, "llm_config.json")
    cfg = load_json(cfg_p) if os.path.exists(cfg_p) else {}
    st = (cfg.get("source") or {}).get("kind") == "safetensors"   # an HF safetensors checkpoint: the shape comes from llm_config.json, not a GGUF header
    shape = None
    gguf = None if st else (a.gguf or cached_gguf(facts["checkpoint"]))
    if not gguf and not st:   # not cached: read the pinned revision's header over HTTP (no weights); the stubs never outlive the shape
        import shutil
        import tempfile
        stub = tempfile.mkdtemp(prefix="roofline-gguf-")
        try:
            gguf = remote_gguf(facts["checkpoint"], stub)
            if not gguf:
                sys.exit(f"{facts['checkpoint']['file']}: no pinned repo and revision in model.json.lock and not in the Hugging Face cache; pass --gguf")
            shape = R.model_shape(gguf, cfg)
        finally:
            shutil.rmtree(stub, ignore_errors=True)
    info_p = os.path.join(a.package, "info.json")
    gpu = a.gpu or gpu_from_device({"name": dev["name"]}) or DEFAULT_GPU
    sessions = list(((gpu_view(load_info(info_p), gpu).get("performance") or {}).get("sessions") or [])
                    if os.path.exists(info_p) else [])
    for path in a.evidence or []:
        ev = load_json(path)
        s = (ev.get("performance") or {}).get("session")
        if s and evidence_gpu(ev, s.get("source")) == gpu:
            sessions.append(s)
    # a drafted ceiling counts acceptance measured on THIS package's programs only: another build's acceptance (an older drafter, depth
    # or n-gram package) says nothing about it; without a current one the card shows the single-pass ceiling
    here = programs_sha256(a.package)
    all_sessions = sessions
    sessions = [s for s in sessions if s.get("programs_sha256") == here]
    acc, row_acc = drafted_acceptance(facts, sessions, a.acceptance)
    script = os.path.join(rdir, "roofline.py")
    commit, dirty = skills_checkout(script)
    with open(script, "rb") as f:
        tool = {"script": "skills/loom-roofline/roofline.py", "sha256": hashlib.sha256(f.read()).hexdigest(),
                "skills_commit": a.skills_commit or commit}
    if dirty and not a.skills_commit:
        tool["dirty"] = True
    skip = over_context({"performance": {"sessions": all_sessions}}, a.served_context or native_context(facts["features"]))
    if st and "tensors" not in cfg:   # a published llm_config.json carries no tensor table: the checkpoint's header (HTTP range reads of the pinned revision)
        sys.path.insert(0, os.path.join(rdir, "..", "loom-port-llm", "starter"))
        import inspect_safetensors
        src = inspect_safetensors.load_hf(cfg["source"]["repo"], cfg["source"]["revision"])
        cfg = dict(cfg, tensors=inspect_safetensors.build_config(src, drop_chat=True)["tensors"])
    if st:
        shape = R.model_shape_from_config(cfg)
    elif shape is None:
        shape = R.model_shape(gguf, cfg)
    shape = screened_head(shape, cfg)
    block = roofline_block(facts, shape, acc, R, a.bw, a.flops, tool, facts["checkpoint"]["file"] if st else os.path.basename(gguf), row_acc, skip, comp,
                           streams4_depth(cfg, facts["spec"], a.package, gpu))
    write_json(a.o, {"evidence": EVIDENCE_ID, "gpu": gpu, "roofline": block})
    print(f"wrote {a.o}: " + ", ".join(f"{k} {r['ceiling']}" for k, r in block["metrics"].items())
          + "".join(f"; {k} acceptance {r['acceptance']} ({r['acceptance_from']})" for k, r in block["metrics"].items()
                    if r.get("acceptance_from")),
          file=sys.stderr)


def next_steps_file(path):
    with open(path, encoding="utf-8") as f:
        return [re.sub(r"^[-*]\s+", "", ln.strip()) for ln in f if ln.strip()]


def add_source_args(p, kind, xsj=False):
    kinds = [*PERF_SOURCE_KINDS, "local"]
    if not xsj:
        kinds.remove("xsj")
    p.add_argument("--source-kind", default=kind, choices=kinds)
    p.add_argument("--run")
    p.add_argument("--url")
    p.add_argument("--device", default="auto", help="auto (this machine), none, or a JSON file with {cpu, gpu, os} "
                   "(XSJ also requires recorded host, arch and driver)")
    p.add_argument("--hrx-loom", default="auto", help="auto (the SDK under $LOOM_ROOT), none, or a JSON file")
    p.add_argument("--package", help="the package measured (records card_lib.programs_sha256 of its programs)")
    p.add_argument("--gpu", choices=sorted(GPUS), help="the GPU that measured (default: the one the source's device names, "
                   "else strix-halo; a DevLab job's downloaded files carry no device: pass it)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("pkg")
    b.add_argument("--repo", help="loom-fun/NAME (default with --from-info: its repo)")
    b.add_argument("--org", help="the Hugging Face org of the card's repo (the repo name stays): staging cards use loom-fun-staging")
    b.add_argument("--gpus", help="comma-separated GPU ids the card covers (card_lib.GPUS); one without evidence is not_measured")
    b.add_argument("--gpu-memory", action="append", metavar="GPU=BYTES", help="loom-serve --memory_bytes on that GPU (repeat)")
    b.add_argument("--served-context", action="append", metavar="GPU=TOKENS", help="tokens per request that GPU serves (repeat)")
    b.add_argument("--nightly", default=NIGHTLY, help="the card registry whose \"bench\" entry says where each GPU's rows are measured "
                   "(default: this checkout's .github/nightly-models.json; none: every GPU on DevLab)")
    b.add_argument("--fit", action="append", metavar="VERDICT.json", help="a fit table (repeat; GPU=PATH names the device): the device's memory_bytes, served context or "
                   "unsupported state. A path takes the device whose device.json fit_table has that file name, else radeon-r9700; 'auto' = the table of every "
                   "registry device that has one in this checkout")
    b.add_argument("--generator-commit", help="loom-skills commit of the card scripts, or 'unknown' (default: this "
                   "checkout's HEAD)")
    b.add_argument("--evidence", nargs="*")
    b.add_argument("--device-results", default=None, help="the directory of per-device results files (default: $LOOM_DEVICE_RESULTS, else this checkout's "
                   "fleet/devices; none: no device files): a GPU with no DevLab runner is on the card where its file says this model fits")
    b.add_argument("--memory-bytes", type=int)
    b.add_argument("--output")
    b.add_argument("--license")
    b.add_argument("--report", choices=["generated", "attached"])
    b.add_argument("--from-info", help="a published info.json to start from (regenerating a card with new evidence)")
    b.add_argument("--reset-performance", action="store_true", help="drop --from-info's performance sessions (re-measured from scratch)")
    b.add_argument("--perf-from", action="append", metavar="GPU=INFO.json", help="take that GPU's performance (sessions, baselines, their sources) "
                   "from another card's info.json (the staging flow: the loom-fun card's Strix table, with a remeasure evidence)")
    b.add_argument("--status", choices=["paused", "active"], help="paused: work on this model has stopped (active: clears it)")
    b.add_argument("--next-steps", type=next_steps_file, help="a file of next steps, one per line (empty: none)")
    b.add_argument("--upstream", choices=["probe", "none"], default=os.environ.get("LOOM_CARD_UPSTREAM", "probe"),
                   help="probe: ask Hugging Face what the upstream model has (vision: an mmproj or vision_config; audio: audio_* "
                   "config keys; an older package: the GGUF chat template), for the features that are n/a when it has none; "
                   "none: offline, they are not determined")
    b.add_argument("-o", help="where to write the card (default: PKG/info.json, the file render_card.py and publish_package.py read; never the current directory)")
    p = sub.add_parser("perf")
    p.add_argument("--perf-log")
    p.add_argument("--loom-label", default="final")
    p.add_argument("--llama-label", default="llama-final")
    p.add_argument("--loom-jsonl")
    p.add_argument("--llama-jsonl")
    p.add_argument("--c4-loom")
    p.add_argument("--c4-loom-nodraft", action="store_true", help="--c4-loom is the draft_depth 0 variant's run (devlab_perf.sh c4:nodraft), "
                   "not the shipped preset's: recorded as streams4 loom_load nodraft (a diagnostic load; the row measures the shipped preset)")
    p.add_argument("--c4-loom-load", choices=["preset", "nodraft"], help="which Loom load --c4-loom ran (devlab_perf.sh c4:card / c4:staging: "
                   "preset); default: preset when its runs drafted (acceptance), else unstated (a log written before methodology rule 4)")
    p.add_argument("--c4-llama", help="the baseline engine's 4 streams without drafting (llamac4@BACKEND.nodraft)")
    p.add_argument("--c4-llama-drafted", metavar="FILE|unsupported:REASON",
                   help="the baseline engine's 4 streams with its drafting flags (llamac4@BACKEND): with --c4-llama the faster load is the "
                   "streams4 baseline (methodology rule 4) and the slower one is kept as baseline_alternative; unsupported:REASON when the "
                   "server cannot draft with 4 slots (the row stays undrafted and says why)")
    p.add_argument("--baseline-from-info", help="a Loom-only job: the llama.cpp rows are the ones this published info.json shows for --gpu (see the module docstring)")
    p.add_argument("--baseline-name", default="llama.cpp")
    p.add_argument("--baseline-version", help="the baseline build, e.g. llamacpp-rocm/b1355 (a bare bNNNN tag is expanded)")
    p.add_argument("--backend", default="rocm", help="the llama.cpp backend measured: rocm (the card's baseline, with Loom) "
                   "or another (vulkan; rocm-mmap / vulkan-mmap with --baseline-label for a -lm mmap column): a baseline-only session recorded under performance.baselines.BACKEND")
    p.add_argument("--baseline-sha256", help="sha256 of the baseline release archive (--backend other than rocm)")
    p.add_argument("--power-mode", help="local sessions only: the platform power mode the job ran at (a key of the device preset's "
                   "power_modes, e.g. 123w for a Strix Halo in BIOS performance mode); every engine of the table measured in that job")
    p.add_argument("--power-evidence", help="power_steps.json of the job (devlab_perf.sh POWER_LOG=1): median W / GHz per engine")
    p.add_argument("--baseline-model", help="--backend other than rocm: the model FILE the engine ran when it is not the card's GGUF "
                   "(e.g. Gufo on its own OWNER/REPO/FILE): shown on the card, the column is then never the margin's baseline")
    p.add_argument("--baseline-model-sha256")
    p.add_argument("--baseline-label", help="the column header of that engine (default its name; a llama.cpp backend: \"llama.cpp BACKEND\")")
    p.add_argument("--differs", action="append", help="a server setting that differs from the main baseline's or that this backend could not run, with the reason, one line (repeat)")
    p.add_argument("--fetched-programs", help="programs_sha256 captured by the job (its programs_sha256.txt): refused if "
                   "it differs from --package's, i.e. the card was republished after the run fetched it")
    p.add_argument("--baseline-args", help="the baseline server's exact arguments, model path, host and port left out")
    p.add_argument("--metrics", help="comma-separated metrics this session provides (default: all it measured)")
    p.add_argument("--merge-rows", action="store_true", help="merge these rows at build instead of adding a session (each row names its job): "
                   "--backend other than rocm into that backend's stored session; the main baseline into the row the card shows")
    p.add_argument("--command", action="append", help="a measuring command, for REPORT.md (repeat)")
    p.add_argument("--commands-file", help="measuring commands, one per line")
    p.add_argument("--date", help="YYYY-MM-DD (default: the latest Loom row's time)")
    add_source_args(p, "devlab", xsj=True)
    p.add_argument("-o", required=True)
    g = sub.add_parser("gates")
    g.add_argument("files", nargs="+")
    g.add_argument("--time", help="ISO time of the run when the file has none (gates.out, kernel test log)")
    g.add_argument("--level")
    g.add_argument("--spec-log", help="the spec gate's log with 'acceptance N%% of M proposals' (default: next to FILE)")
    g.add_argument("--fetched-programs", help="programs_sha256 captured by the job (required for XSJ)")
    add_source_args(g, "local", xsj=True)
    g.add_argument("-o", required=True)
    r = sub.add_parser("roofline")
    r.add_argument("--package", required=True, help="the package (model.json, model.json.lock, llm_config.json)")
    r.add_argument("--gguf", help="the checkpoint (default: model.json.lock's, from the Hugging Face cache, else its header read over HTTP)")
    r.add_argument("--cfg", help="the port's cfg.json (default: PKG/llm_config.json)")
    r.add_argument("--acceptance", type=float, help="the spec gate's acceptance, the fallback for drafted rows whose "
                   "session recorded none (default: the card's spec_acceptance, from the --evidence files or PKG/info.json)")
    r.add_argument("--evidence", nargs="*", help="evidence files whose sessions count on top of PKG/info.json's (perf: the "
                   "rows' acceptance; gates: spec_acceptance), e.g. a first card's, which has no info.json yet")
    r.add_argument("--skills-commit", help="record this loom-skills commit instead of the checkout's")
    r.add_argument("--device", default=None, help="roofline.py device preset for --bw / --flops (roofline.DEVICES; default: the "
                   "--gpu's: strix-halo, radeon-r9700 -> radeon-r9700s, the DevLab R9700S runner)")
    r.add_argument("--bw", type=float, default=None, help="memory bandwidth, bytes/s (default: the --device preset)")
    r.add_argument("--gpu", choices=sorted(GPUS), help="the GPU the ceilings are for (default strix-halo); sets --device")
    r.add_argument("--served-context", type=int, help="tokens per request the GPU serves, when less than the native context: "
                   "documents longer than it were refused, so they have no ceiling")
    r.add_argument("--flops", type=float, default=None, help="compute FLOP/s (default: the --device preset at --power)")
    r.add_argument("--power", default=None, help="power mode of the compute ceiling (roofline.py --power: a key of the preset's "
                   "power_modes or 'spec'; default the preset's power_default, strix-halo 85w = the DevLab runners' mode)")
    r.add_argument("-o", required=True)
    m = sub.add_parser("remeasure", help="a same-runner A/B of this package against the build the card's table shows (strix_ab_compare.py --json)")
    m.add_argument("--cmp", required=True, help="strix_ab_compare.py --json output (verdict pass)")
    m.add_argument("--compared-programs", help="programs_sha256 of the build compared with (default: computed from --compared-repo at --compared-revision)")
    m.add_argument("--compared-repo", help="ORG/NAME the old build was fetched from (e.g. loom-fun/NAME)")
    m.add_argument("--compared-revision", help="its commit the job fetched (model_fun.json's document URL)")
    m.add_argument("--fetched-programs", help="programs_sha256 the job fetched for the package (programs_sha256.txt)")
    m.add_argument("--date", help="YYYY-MM-DD of the job")
    m.add_argument("--first-cmp", help="the first run's strix_ab_compare.py --json, when --cmp is the confirming re-run with verdict out_of_margin: "
                   "rows faster than the card in both runs get the mean of the two runs' medians as the card value")
    m.add_argument("--first-run", help="the first run's Actions run id (with --first-cmp)")
    m.add_argument("--accept-gate-failure", action="append", help="a failed gate of the cmp (e.g. ktest:staging) a person accepted: the re-measure "
                   "goes on the card (rows within the band) and the gate stays failed in the gate table")
    m.add_argument("--first-url", help="the first run's job URL (with --first-cmp)")
    add_source_args(m, "devlab")
    m.add_argument("-o", required=True)
    e = sub.add_parser("equivalent", help="the package's default-path stages are identical to the build the card's table measured (fleet/stage_equiv.py): no re-measure")
    e.add_argument("--proof", required=True, help="stage_equiv.py's JSON: {equivalent: true, tool, summary, url, compared_programs}")
    e.add_argument("--compared-programs", help="programs_sha256 of the build the card's table measured")
    e.add_argument("--proof-url", help="link to the proof's run")
    e.add_argument("--date", help="YYYY-MM-DD of the proof")
    e.add_argument("--time")
    add_source_args(e, "local")
    e.add_argument("-o", required=True)
    dv = sub.add_parser("devices", help="validate fleet/devices/*.json (loom-device-results/1) and summarize them")
    dv.add_argument("dir", nargs="?", default=None, help="the directory (default: $LOOM_DEVICE_RESULTS, else fleet/devices)")
    a = ap.parse_args(argv)
    {"devices": cmd_devices, "build": cmd_build, "equivalent": cmd_equivalent, "perf": cmd_perf, "gates": cmd_gates, "roofline": cmd_roofline, "remeasure": cmd_remeasure}[a.cmd](a)


if __name__ == "__main__":
    main()
