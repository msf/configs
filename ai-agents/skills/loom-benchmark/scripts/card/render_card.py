#!/usr/bin/env python3
"""Render a loom-fun card's README.md (and a generated REPORT.md) from the files of its repository (schema loom-card/3).

usage: render_card.py DIR [-o README.md]           (-o - prints to stdout; default: DIR/README.md)
       render_card.py --check DIR README.md        exit 1 unless README.md is exactly what DIR renders to

DIR holds model.json, model.json.lock, llm_config.json and info.json (a package, or those files downloaded from
the card's repo). Sources, revisions and files come from model.json.lock; context, rows, presets and drafting from
model.json; features, the drafter and the generating commit and SDK from llm_config.json; measurements, gate
evidence, device, baseline and dates from info.json. With info.json "report": "generated" it also writes
DIR/REPORT.md (methodology, commands, per-run numbers); with "attached", DIR/REPORT.md must already exist.

A pure function of those files (and DIR/program/*.loom, whose hash REPORT.md compares with the measured one):
no clock, no environment. Every sentence is part of this template; only the filled-in values differ between
cards. Never edit a rendered README by hand: change the data (make_info.py) or this template, and re-render.
"""
import argparse
import html
import json
import math
import os
import re
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from card_lib import (DEFAULT_GPU, bench_setup, power_limit_text, FEATURES, GATE_NAMES, GATES, GPUS, HF, LOOM_URL, METHOD, METRIC_KEYS, METRICS, SCHEMA_ID, SKILLS_URL,  # noqa: E402
                      TIMED, PRELOAD_FLAG, preload_mode, card_gpus, card_metrics, derived_tags, beyond_context, gate_applies, generator_commit, gpu_context, gpu_memory, recorded_quick_start, serves,
                      gpu_view, has_results, has_runner, load_info, load_json, load_package, metric_applies, native_context, over_context,
                      package_facts, programs_sha256, require_valid, stale_metrics, with_gate_features, historical_xsj_gate, xsj_enabled)
from matched_spec import TIE_BAND, classification  # noqa: E402
from sdk_pin import sdk_at_least  # noqa: E402

YES, NO, NA, MISSING = "✅", "❌", "—", "—"
FIT = "doesn't fit"   # a row or gate that needs more context than the GPU's memory serves: accepted, not a failure
UNKNOWN = "?"   # a feature that could not be determined: neither supported, nor n/a, nor a failure
SUP = "¹²³⁴⁵⁶⁷⁸⁹"
ABOVE = "‡"   # a Loom value above its modeled ceiling
STALE = "†"   # a Loom value measured on programs other than this repository's (card_lib.stale_metrics)
LEMONADE_GPUS = ("strix-halo", "radeon-r9700", "gfx1201-16gb")   # the targets Lemonade's loom recipe maps a detected GPU to
LEMONADE_INSTALL_URL = "https://lemonade-server.ai/docs/guide/install/"
SHORT = {"decode": "decode", "decode_2k": "decode at 2k", "decode_32k": "decode at 32k", "streams4": "4 streams"}


def mark(i):
    return SUP[i - 1] if i <= len(SUP) else f"[{i}]"


def num(key, v):
    if v is None:
        return MISSING
    return f"{round(v * 100)} %" if key == "spec_acceptance" else f"{v:.1f}"


def count(v):
    return f"{v:,}"


def text(v):
    return "not recorded" if v in (None, "") else v


def hf(repo):
    return f"[{repo}]({HF}/{repo})"


def short(sha):
    return f"`{sha[:7]}`"


def src_text(s):
    if not s:
        return "not recorded"
    name = {"local": "local run" + (f" {s['run']}" if s.get("run") and s.get("power_mode") else ""), "devlab": "DevLab Dispatch run", "factory": "loom-factory run", "machine": "named-machine run", "xsj": "XSJ lab run"}.get(s["kind"], f"{s['kind']} run")
    if s["kind"] in ("local", "machine"):
        return name
    label = f"{name} {s['run']}" if s.get("run") else name
    return f"[{label}]({s['url']})" if s.get("url") else label


def device_text(d):
    return ", ".join(d[k] for k in ("cpu", "gpu", "os") if d.get(k)) if d else "not recorded"


def source_device_text(src):
    d = src["device"]
    base = device_text(d)
    if src["kind"] == "xsj":
        return f"`{d['host']}` ({d['arch']}), {base}, driver `{d['driver']}`"
    return base


def sdk_text(x):
    """An hrx-loom identity (loom-install.json or a recovered one) in one neutral phrase."""
    if not isinstance(x, dict):
        return "unknown"
    v = f"`{x['hrx_loom']}`" if x.get("hrx_loom") else "version unknown"
    detail = []
    if x.get("hrx_system_sha"):
        detail.append(f"hrx-system {short(x['hrx_system_sha'])}")
    elif x.get("fingerprint"):
        detail.append(f"install fingerprint `{x['fingerprint']}`")
    else:
        detail.append("hrx-system commit unknown")
    if x.get("recovered"):
        detail.append("recovered")
    return f"{v} ({', '.join(detail)})"


def skills_text(gen, versions):
    """The loom-skills commit that generated the programs: llm_config.json's build stamp, else the recovered one."""
    commit, how = generator_commit(gen, versions)
    if how == "stamp":
        out = short(commit)
        if gen.get("dirty"):
            out += " (with local changes)"
        if (gen.get("kit") or {}).get("modified"):
            out += " (kit edited after copying)"
        return out
    return f"{short(commit)} (recovered)" if how == "recovered" else "unknown"


def package_sdk(gen, versions):
    if gen:
        return sdk_text(gen.get("hrx_loom"))
    return sdk_text((versions.get("package") or {}).get("hrx_loom"))


LEARN_MORE = "Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/)."


def required_sdk(facts, versions, sources):
    """The hrx-loom build the Quick start must install: llm_config.json "sdk" (an explicit requirement, possibly a CI
    build), else the PyPI release that generated the programs, else the one the card's package record or its
    measurement sessions name (only when every named session agrees). A derived pin is only used when that build is a
    PyPI release (a CI build is not installable by version, so it needs the explicit "sdk"). Never hardcoded per model."""
    pin = facts.get("sdk")
    if pin and (pin.get("source") == "ci" or pin.get("hrx_loom")):
        return pin
    gen = (facts.get("generator") or {}).get("hrx_loom")
    pypi = lambda x: isinstance(x, dict) and x.get("hrx_loom") and (x.get("source") == "pypi" or release(x))
    for x in (gen, (versions.get("package") or {}).get("hrx_loom")):
        if pypi(x):
            return x
    seen = {x["hrx_loom"] for x in (s.get("hrx_loom") for s in sources.values()) if pypi(x)}
    return {"hrx_loom": seen.pop(), "source": "pypi"} if len(seen) == 1 else None


RELEASE_URL = "https://github.com/ROCm/hrx-system/releases/download"


def release(pin):
    """True for a pin the Quick start can install from a GitHub release: source "release" with the wheel's sha256."""
    return isinstance(pin, dict) and pin.get("source") == "release" and bool(pin.get("hrx_loom") and pin.get("wheel_sha256"))


def sdk02(pin):
    """True for a pin of hrx-loom 0.2 or later (a release candidate or PyPI): loom-fetch takes `huggingface:REPO[:PRESET]`, loom-serve the package directory."""
    return sdk_at_least(pin, (0, 2))


def release_wheel(pin):
    """(tag, wheel file name, url#sha256) of a release pin's Linux wheel (the pin names the sdk's own tag in "branch")."""
    tag = pin.get("branch") or f"v{pin['hrx_loom']}"
    whl = f"hrx_loom-{pin['hrx_loom']}-py3-none-manylinux_2_39_x86_64.whl"
    return tag, whl, f"{RELEASE_URL}/{tag}/{whl}#sha256={pin['wheel_sha256']}"


def valid_rate(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def margin(loom, base):
    if loom is None or not valid_rate(base):
        return MISSING
    return f"{round((loom / base - 1) * 100):+d} %"


def margin_baseline(key, metric, base, extra):
    """The displayed row's baseline; additional backends never replace its raw evidence."""
    value = metric.get("baseline")
    if base["name"] != "llama.cpp":
        return value   # safetensors cards retain their vLLM baseline
    vulkan = extra.get("vulkan") or {}
    vk = ((vulkan.get("session") or {}).get("metrics") or {}).get(key, {}).get("baseline")
    values = [v for v in (value, vk) if valid_rate(v)]
    return max(values, default=None)


LLAMA_METHOD = {"draft-dflash": "DFlash", "draft-dspark": "DSpark", "draft-mtp": "MTP", "ngram-simple": "n-gram", "ngram-mod": "n-gram"}


def loom_method(spec, drafter):
    """The card name of Loom's drafting method: a DSpark drafter (a DFlash trunk with a Markov head, file dspark-*.gguf) runs on
    the DFlash path but is the method llama.cpp calls draft-dspark."""
    if not spec:
        return None
    m = METHOD.get(spec[0], spec[0])
    if spec[0] == "dflash" and drafter and re.search(r"(^|[/ ])dspark[-_][^/]*\.gguf$", drafter, re.I):
        return "DSpark"
    return m


def llama_draft(args):
    """(method, n-max or None) of a llama.cpp server's arguments, (None, None) without speculative decoding."""
    m = re.search(r"--spec-type (\S+)", args or "")
    n = re.search(r"--spec-draft-n-max (\d+)", args or "")
    return (LLAMA_METHOD.get(m.group(1), m.group(1)) if m else None), (int(n.group(1)) if n else None)


def vllm_draft(args):
    """(method, num_speculative_tokens or None) of a vLLM server's arguments (--speculative-config JSON), (None, None) without drafting."""
    m = re.search(r"--speculative-config\s+'?(\{[^']*\})", args or "")
    if not m:
        return None, None
    try:
        c = json.loads(m.group(1))
    except ValueError:
        return "drafting", None
    return LLAMA_METHOD.get("draft-" + str(c.get("method")), str(c.get("method", "drafting")).upper() if c.get("method") != "mtp" else "MTP"), c.get("num_speculative_tokens")


def has_baseline_values(perf_metrics_):
    """Whether any shown row carries a baseline value."""
    return any((m or {}).get("baseline") is not None for m in perf_metrics_)


def later_job(src, date, loom_src, loom_date):
    """Whether a row's baseline job SRC ran after its Loom job LOOM_SRC: by run identity (DevLab run ids grow with time), else by date."""
    runs = [str((x or {}).get("run") or "") for x in (src, loom_src)]
    if all(r.isdigit() for r in runs):
        return int(runs[0]) > int(runs[1])
    return (date or "") > (loom_date or "")


def baseline_reuse_note(base, cross):
    when = lambda ds: "; ".join(f"{text(d)} ({src_text(s)})" for d, s in ds)
    same = cross.get("same_job") or []
    later, n = cross.get("later") or [], len(cross.get("reused") or [])   # rows whose baseline came from a later job than Loom's (a fill)
    why = (f"{base['name']} was not re-measured for this package" if not later else f"{base['name']} re-measured in a later job" if len(later) == n
           else f"{base['name']} re-measured in a later job for {', '.join(later)}, not re-measured for this package for the other rows")
    return (f"- {base['name']} measured on {when(cross['llama'])}, Loom on {when(cross['loom'])}: same runner type, different jobs "
            + (f"({why})." if not same else f"({why}, except {', '.join(same)}: both engines in the same job)."))


S4_OLD = "- 4 streams: both engines loaded with drafting off, 4 parallel requests, aggregate tokens per second."


def streams4_line(spec, s4, engines):
    """The 4-stream methodology bullet (methodology rule 4: Loom's shipped preset, whose drafting gate decides; each baseline engine's
    faster of its drafted and undrafted loads). s4: {"loom": the
    shown streams4 metric, ENGINE NAME: that baseline engine's streams4 metric}; engines: [(name, baseline block)]. A row measured
    before the rule (no baseline_drafting on any engine, no Loom acceptance) keeps the bullet it was measured under."""
    s4 = s4 or {}
    loom = s4.get("loom") or {}
    measured = {n: s4.get(n) or {} for n, _ in engines}
    if not spec or not (loom.get("loom_load") == "preset" or any(m.get("baseline_drafting") for m in measured.values())):
        return S4_OLD
    drafted = loom.get("loom_drafted")
    out = ("- 4 streams: 4 parallel requests, aggregate tokens per second. "
           + ("Loom is loaded with drafting off (draft_depth 0)." if loom.get("loom_load") == "nodraft" else
              "Loom: no record of which load ran." if loom.get("loom_load") != "preset" else
              "Loom serves its shipped preset; its drafting gate decides"
              + ((f": it drafted there (acceptance {pct_of(loom['acceptance'])})" if loom.get("acceptance") else ": it drafted there")
                 if drafted else ": it did not draft there" if drafted is False else "") + "."))
    parts = []
    for n, m in measured.items():
        alt = m.get("baseline_alternative") or {}
        if not m.get("baseline_drafting"):
            parts.append(f"{n} undrafted only (its drafted load not measured)" if m.get("baseline") is not None else f"{n} not measured")
        elif alt.get("reason"):
            parts.append(f"{n} {m['baseline_drafting']} (its drafting is not supported with 4 slots)")
        elif alt.get("baseline") is not None:
            parts.append(f"{n} {m['baseline_drafting']}, the faster of its two loads on 4 slots (the {alt['drafting']} one: "
                         f"{num('streams4', alt['baseline'])} tok/s)")
        else:
            parts.append(f"{n} {m['baseline_drafting']}")
    if parts:
        out += " Baseline 4-stream load (each engine's faster of drafted and undrafted where both were measured): " + "; ".join(parts) + "."
    return out


def methodology_other(base, spec, drafter, values, runs_c4, measured, cross=None, s4=None):
    """The methodology of a card whose baseline engine is not llama.cpp (a safetensors checkpoint llama.cpp cannot read): vLLM ROCm on the
    same runner, same requests, timed by the client on both engines; or no baseline at all (measured False) with the reason."""
    name = f"{base['name']} ROCm"
    loom_m = loom_method(spec, drafter)
    notes = [f"{name}: {u}" if not u.startswith("Loom:") else u for u in (base.get("differs") or [])]
    if not measured:
        out = [f"- No baseline engine is measured on this card: llama.cpp cannot read the safetensors checkpoint, and {name} has no rows yet. "
               "The Loom column is one DevLab session on the same runner and job as the roofline; rates are timed by the client. "
               + values + f" (4 streams: median of {runs_c4}).",
               "- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; "
               "prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode."]
    else:
        ver = f"{name} `{base['version']}`" if base.get("version") else f"{name} (build not recorded)"
        m, n = vllm_draft(base.get("args"))
        if spec and m == loom_m:
            draft = f"{loom_m}" + (f" ({drafter})" if drafter else "") + " on both engines" + f"; draft depth: Loom {spec[1]}, {base['name']} {n or 'default'} (each engine its own)"
        else:
            draft = f"Loom {loom_m + ' depth ' + str(spec[1]) if spec else 'no drafting'}; {name} {m or 'no drafting'} (NOT the same choice on both engines)"
        where = "DevLab runner type, different jobs" if cross else "DevLab runner and job"
        out = [f"- Compared: Loom against {ver}; the same checkpoint, the same {where}, the same prompts (llama.cpp cannot read a safetensors "
               f"checkpoint); Loom served with the active wait. {values} (4 streams: median of {runs_c4}); both engines are timed by the client "
               "(first streamed token and the stream's token rate).",
               f"- Out of the box on both engines: Loom serves the preset shipped in this package; {name} runs its defaults plus only the server "
               "arguments listed below. No tuning sweep on either engine.",
               f"- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): {draft}. Each engine is loaded once for all these rows.",
               streams4_line(spec, s4, [(name, base)]),
               "- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; "
               "prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within "
               f"+-{round(TIE_BAND * 100)} % (the measured same-runner noise) is a tie.",
               f"- {name} server arguments: " + (f"`{base['args']}`." if base.get("args") else "not recorded.")]
        if cross:
            out.insert(1, baseline_reuse_note(base, cross))
    if notes:
        out.append("- Not supported / not measured: " + "; ".join(notes) + ".")
    return out


NO_DRAFTER = "no MTP head in the GGUF and no drafter published for this exact model"


def no_draft_reason(repo):
    """Why a card drafts on neither engine: the classification's own evidence for the model (a drafter can exist and still not be
    used, e.g. one trained for another model, or one the package does not implement), else the generic reason."""
    try:
        c = classification(repo) if repo else {}
    except (KeyError, OSError, ValueError):
        c = {}
    ev = (c.get("evidence") or "").strip().rstrip(".")
    if c.get("choice", "none") != "none":   # a card measured before its package adopted the classified drafter
        return f"this package does not use the classified {c['choice']} drafter yet"
    if not ev or ev.startswith("no MTP head in the GGUF; no drafter from the model maker"):
        return NO_DRAFTER
    return ev


def column_name(b, x):
    """Name a further baseline by backend or engine label."""
    bl = x["baseline"]
    if bl.get("label"):   # a further configuration of the same engine (llama.cpp -lm mmap): never the margin's baseline
        return f"{bl['label']}, {LLAMA_BACKENDS.get(b.split('-')[0], b)}" if bl["name"] == "llama.cpp" else bl["label"]
    if bl["name"] == "llama.cpp":
        return f"llama.cpp {b.capitalize()}"
    return (bl.get("model") or {}).get("label") or bl["name"]


LLAMA_BACKENDS = {"rocm": "ROCm", "vulkan": "Vulkan"}
ENGINE_NAMES = {"loom": "Loom", "llamacpp-rocm": "llama.cpp ROCm", "llamacpp-vulkan": "llama.cpp Vulkan", "llamacpp-rocm-mmap": "llama.cpp ROCm -lm mmap",
                "llamacpp-vulkan-mmap": "llama.cpp Vulkan -lm mmap", "gufo": "Gufo"}


def xsj_baseline_notes(engine, baseline):
    """Render the configured flags and keep other notes in their recorded wording."""
    lines = []
    for note in baseline.get("differs") or []:
        if note.startswith("Four-stream flags: "):
            flags = note.removeprefix("Four-stream flags: ").removesuffix(".")
            lines.append(f"- {engine} four-stream server arguments: `{flags}`.")
            continue
        line = note if note.startswith("Loom:") else f"{engine}: {note}"
        lines.append(f"- {line}" + ("" if line.endswith((".", "!", "?")) else "."))
    return lines


def bench_setup_line(setup, g):
    """The line above a GPU's table: where its rows were measured and at what power limit (card_lib.bench_setup)."""
    runner = GPUS[g]["runner"]
    if setup["where"] == "local":
        return (f"Benchmark setup: {setup['machine']} (a local machine), {GPUS[g]['short']} at the {power_limit_text(setup['power_mode'])} power limit "
                f"(the DevLab {runner} runners run at {power_limit_text(bench_setup(None, g)['power_mode'])}):")   # notes are for the measurer only
    return f"Benchmark setup: AMD DevLab Dispatch {runner} runners at the {power_limit_text(setup['power_mode'])} power limit:"


def local_power_line(psrc, g):
    """A local session at a named power mode (card_lib.perf_source_ok): where, at what power, and that every engine ran in that job."""
    pw = psrc.get("power") or {}
    eng = pw.get("engines") or {}
    order = sorted(eng, key=lambda k: (list(ENGINE_NAMES).index(k) if k in ENGINE_NAMES else len(ENGINE_NAMES), k))
    per = ", ".join(f"{ENGINE_NAMES.get(k, k)} {eng[k]['median_w']:.0f} W / {eng[k]['median_ghz']:.2f} GHz" for k in order if eng[k].get("median_w"))
    runner = GPUS[g]["runner"]
    out = (f"- Measured on {device_text(psrc['device'])}, a local machine (not an AMD DevLab Dispatch runner), in its "
           f"{psrc['power_mode'].replace('w', ' W')} power mode (BIOS performance mode); the DevLab {runner} runners run at 85 W. "
           "Every engine in this table was measured in the same job, interleaved, at the same power"
           + (f": {per} (median package power and GPU clock while busy, amdgpu hwmon samples every 0.2 s)" if per else "") + ".")
    if pw.get("flags"):
        out += " Steps outside the expected band: " + "; ".join(pw["flags"]) + " (memory-bound decode draws less than the limit)."
    return out


def methodology(base, extra, spec, drafter, values, runs_c4, machine=False, cross=None, measured=True, repo=None, local=False, xsj=False, loom_timed=True,
                s4=None):
    """The card's methodology: the same short template on every card, filled from the card's own data (baseline server
    arguments, drafting setting, runs). Anything that differs between the engines is stated as it is, not smoothed over.
    cross: {"llama": [(date, source)], "loom": [(date, source)] (the sessions of those rows)} when the llama.cpp rows were measured in another job than the Loom rows (a Loom-only
    job; the row's baseline_from): the card says so instead of "the same job".
    s4: {"loom": the shown streams4 metric, ENGINE NAME: that engine's streams4 metric} (streams4_line)."""
    if base["name"] != "llama.cpp":
        return methodology_other(base, spec, drafter, values, runs_c4, measured, cross, s4)
    vk = next((x["baseline"] for b, x in extra.items() if b == "vulkan"), None)
    engines = [(base["name"] + " ROCm", base)] + ([(base["name"] + " Vulkan", vk)] if vk else [])
    ver = ", ".join(f"{n} `{b['version']}`" if b.get("version") else f"{n} (build not recorded)" for n, b in engines)
    loom_m = loom_method(spec, drafter)
    ll = [(n, *llama_draft(b.get("args"))) for n, b in engines]
    if spec is None and all(m is None for _, m, _ in ll):
        draft = f"no drafting on either engine ({no_draft_reason(repo)})"
        depth = ""
    elif spec and all(m is not None and (m == loom_m or (loom_m == "assistant drafter" and m == "MTP")) for _, m, _ in ll):
        if xsj and drafter:
            draft = (f"{loom_m} on both engines, using {drafter} in Loom and the drafter files listed in the "
                     "llama.cpp server arguments")
        else:
            d = f" ({drafter})" if drafter else ""
            draft = f"{loom_m}{d} on both engines"
        depth = "; draft depth: Loom " + str(spec[1]) + ", llama.cpp --spec-draft-n-max " + " / ".join(
            (str(n) if n else "llama.cpp default") for _, _, n in ll[:1]) + " (each engine its own)"
    else:
        draft = ("Loom " + (f"{loom_m} depth {spec[1]}" if spec else "no drafting") + "; "
                 + "; ".join(f"{n} " + (f"{m}" + (f" n-max {k}" if k else "") if m else "no drafting") for n, m, k in ll)
                 + " (NOT the same choice on both engines)")
        depth = ""
    where = ("DevLab runner type, different jobs" if cross else "machine, power mode and job" if local
             else ("machine and session" if machine else "DevLab runner and job"))
    setup = ("the same GGUF and prompt workloads, with matched measurements from the same XSJ lab run. Loom served with the active wait."
             if xsj else f"the same GGUF, the same {where}, the same prompts; Loom served with the active wait.")
    summary = (f"- Compared: Loom against {ver}; {setup} {values} (4 streams: median of {runs_c4}); "
               "Loom is timed by the client, llama.cpp by its server.")
    if xsj and not loom_timed:
        summary = f"- Baseline configuration: {ver}. Loom timings are not recorded for this package."
    out = [summary,
           "- Out of the box on both engines: Loom serves the preset shipped in this package; llama.cpp runs its build defaults "
           "plus only the server arguments listed below (" + ("offload, context and slots, and on the 1-stream rows the drafting flags "
           "that match Loom's drafting" + (", and on 4 streams where they are faster" if any(((s4 or {}).get(n) or {}).get("baseline_drafting") == "drafted" for n, _ in engines) else "")
           if any(m for _, m, _ in ll) else "offload, context and slots") + "). No tuning sweep on either engine.",
           f"- Drafting, 1-stream rows (decode, decode_2k, decode_32k, prefill): {draft}{depth}. Each engine is loaded once for "
           "all these rows.",
           streams4_line(spec, s4, [(n, b) for n, b in engines] + [(n, None) for n in (s4 or {}) if n != "loom" and n not in dict(engines)]),
           "- Rows: decode = short-context decode; decode_2k / decode_32k = decode after a ~2k / ~32k-token context; "
           "prefill_Nk = prompt processing of an N k-token prompt; streams4 = 4-stream aggregate decode. A margin within "
           f"+-{round(TIE_BAND * 100)} % (the measured same-runner noise) is a tie."]
    if cross:
        out.insert(1, baseline_reuse_note(base, cross))
    for n, b in engines:
        out.append(f"- {n} server arguments: " + (f"`{b['args']}`." if b.get("args") else "not recorded."))
    if xsj:
        for n, b in engines:
            out.extend(xsj_baseline_notes(n, b))
    else:
        ns = [u if u.startswith("Loom:") else f"{n}: {u}" for n, b in engines for u in (b.get("differs") or [])]
        ns += [f"{n}: 4 streams with drafting: {r}" for n, _ in engines
               if (r := (((s4 or {}).get(n) or {}).get("baseline_alternative") or {}).get("reason"))]
        if ns:
            out.append("- Not supported / not measured: " + "; ".join(ns) + ".")
    return out


def drafting(spec):
    return f"on ({METHOD.get(spec[0], spec[0])}, depth {spec[1]})" if spec else "off"


def feature_detail(key, f):
    st, v = f["status"], f["value"] or {}
    if st == "no":
        detail = {"sampling": "greedy decoding only"}.get(key, "not supported by Loom (the upstream model has it)")
        reason = v.get("reason") if isinstance(v, dict) else None
        return detail + (f"; {reason}" if reason else "")
    if st == "unknown":
        return "not determined"
    if st == "n/a":
        return "not applicable"
    if key == "api":
        return ("OpenAI-style `/v1/chat/completions`" if v.get("style") == "openai"
                else f"`{v.get('endpoint')}`: choice, score and noul decisions")
    if key == "tool_calling":
        return "OpenAI-style `tools` and `tool_calls`"
    if key == "thinking":
        if v.get("mode") == "always":
            return "always on"
        if v.get("default"):
            return 'on by default; `chat_template_kwargs: {"enable_thinking": false}` turns it off'
        return 'off by default; `chat_template_kwargs: {"enable_thinking": true}` turns it on'
    if key == "reasoning_effort":
        d = f" (default {v['default']})" if v.get("default") else ""
        return "`reasoning_effort`: " + ", ".join(v.get("levels") or []) + d
    if key == "speculative_decoding" and not v.get("method"):
        return f"available, disabled ({', '.join(v.get('available') or [])})"
    if key == "speculative_decoding":
        out = f"{METHOD.get(v.get('method'), v.get('method'))}, depth {v.get('depth')}, on by default"
        return out + (f"; drafter {hf(v['drafter'])}" if v.get("drafter") else "")
    if key == "image_input":
        return f"OpenAI-style `image_url` parts; projector `{v.get('projector')}`"
    if key == "sampling":
        return ", ".join(f"`{o}`" for o in (v.get("options") or ["temperature", "top_p", "top_k", "seed"]))
    if key == "context":
        return f"{count(v['tokens'])} tokens per request"
    if key == "concurrency":
        parts = []
        if v.get("rows"):
            parts.append(f"{v['rows']} concurrent requests")
        if v.get("pending_requests"):
            parts.append(f"{v['pending_requests']} pending requests")
        return ", ".join(parts)
    if key == "max_output_tokens":
        return f"{count(v['max_tokens'])} (preset `max_tokens`)"
    return "supported"


def load(d, programs):
    info = load_info(os.path.join(d, "info.json"))
    require_valid(info, programs=programs or "")
    facts = package_facts(load_package(d))
    feats = {k: dict(v) for k, v in facts["features"].items()}
    gates = all_gates(info, programs)
    feats = with_gate_features(feats, facts["kind"], gates)
    historical_sampling = "sampling" not in gates and any(
        historical_xsj_gate(g, (d.get("gates") or {}).get("sampling"), programs) for g, d in info["devices"].items())
    for k, v in (info["card"].get("features") or {}).items():
        if k in feats and not (k == "sampling" and historical_sampling):
            feats[k] = {"status": v["status"], "value": v.get("value")}
    return info, facts, feats


def all_gates(info, programs):
    """Every gate's evidence on the card, the first GPU (card order) that has it: what the package's features need."""
    out = {}
    for g in card_gpus(info):
        for n, row in (info["devices"][g].get("gates") or {}).items():
            if not historical_xsj_gate(g, row, programs):
                out.setdefault(n, row)
    return out


def pct(v, ceiling):
    return f"{round(v / ceiling * 100)} %" if v is not None and ceiling else MISSING


def pct_of(a):
    return f"{round(a * 100)} %"


def row_acceptance(dr, row):
    """(acceptance, "session" | "gate") a drafted roofline row's ceiling counts, or (None, None) without a ceiling.
    Rows written before per-row acceptance used the spec gate's (drafting.acceptance)."""
    if row.get("ceiling") is None:
        return None, None
    if row.get("acceptance") is not None:
        return row["acceptance"], "session" if row.get("acceptance_from") == "session" else "gate"
    return dr.get("acceptance"), "gate"


def s4_drafted_ceiling(view):
    """Whether the roofline's 4-stream row is the drafted one of methodology rule 4: the shown streams4 row measured the shipped preset
    (loom_load preset) and its ceiling counts that session's acceptance. A card measured before the rule keeps its old text."""
    m = (card_metrics(view).get("streams4") or ({}, None))[0]
    return m.get("loom_load") == "preset" and ((((view.get("roofline") or {}).get("metrics") or {}).get("streams4") or {}).get("acceptance_from") == "session")


def drafted_note(dr, metrics, s4_drafted=False):
    """How the drafted rows' ceilings count speculative decoding: per row, the acceptance measured in the row's own session on this
    package; a row without one shows the single-pass ceiling. 4 streams draft when the shipped preset drafts there (methodology rule 4):
    a drafted 4-stream row is its single-pass bound times the tokens per verify pass at its own session's acceptance and the depth its
    verify passes check, so it never sits below the undrafted bound."""
    drafted = {k: m for k, m in metrics.items() if k in SHORT and k != "streams4" and m.get("acceptance_from") == "session"}
    single = [k for k in SHORT if k in metrics and k != "streams4" and k not in drafted]
    c4 = metrics.get("streams4") or {}
    out = ""
    if drafted:
        out += (f"; decode rows with speculative decoding: verify passes × (1 + acceptance × depth {dr['depth']}) tokens per pass, "
                "the drafter's cost not counted, with the acceptance measured in the row's own session: "
                + ", ".join(f"{SHORT[k]} {pct_of(m['acceptance'])}" for k, m in drafted.items()))
    if single:
        out += ("; " if out else "; ") + "single-pass ceiling (no acceptance measured on this package) for " + ", ".join(SHORT[k] for k in single)
    if s4_drafted and c4.get("acceptance_from") == "session":
        return out + (f"; 4 streams drafted (the shipped preset drafts there): the single-pass 4-stream bound × (1 + acceptance "
                      f"{pct_of(c4['acceptance'])} × depth {c4.get('depth', dr['depth'])}) tokens per stream per verify pass, the drafter's cost not "
                      "counted, the acceptance measured in the row's own session")
    return out + "; 4 streams run without drafting, so its ceiling is single-pass"


def basis_note(metrics):
    """A mixture-of-experts model's 4-stream ceiling is the bound with the four streams on the same experts."""
    if any(m.get("basis") == "shared-experts" for m in metrics.values()):
        return "; the 4-stream ceiling of this mixture-of-experts model assumes the four streams route to the same experts (the bound a run may not exceed)"
    return ""


def power_note(d):
    """' sustained at 85 W (spec 59)' for a compute ceiling measured at a platform power mode; '' for a spec-sheet peak."""
    return f" sustained at {d['power_mode']} (spec {d['spec_peak_flops'] / 1e12:.0f})" if d.get("power_mode") else ""


def roofline_note(info):
    """The footnote that says what the roofline column is."""
    r = info.get("roofline")
    if r:
        t, d, dr = r["tool"], r["device"], r.get("drafting")
        commit = short(t["skills_commit"]) if t["skills_commit"] != "unknown" else "unknown commit"
        out = (f"Roofline: the hardware ceiling for this {'checkpoint' if str(r.get('checkpoint', '')).endswith('.safetensors') else 'GGUF'} on {d['name']} at {d['bandwidth_bytes_per_s'] / 1e9:.0f} GB/s "
               f"and {d['peak_flops'] / 1e12:.0f} TFLOP/s{power_note(d)}, from loom-roofline `roofline.py` (loom-skills {commit}"
               + (", with local changes" if t.get("dirty") else "") + ")")
        if dr:
            out += drafted_note(dr, r["metrics"], s4_drafted_ceiling(info))
        out += basis_note(r["metrics"]) + "."
    else:
        out = "Roofline: not computed."
    return out


def gib(n):
    return f"{n / 2**30:.0f} GiB"


def gpu_title(g):
    """Strix Halo (gfx1151); Radeon AI PRO R9700 (gfx1201, 32 GB); a device's own card.title (Radeon gfx1201, 16 GB (RX 9070 XT, RX 9070))"""
    if GPUS[g].get("title"):
        return GPUS[g]["title"]
    return f"{GPUS[g]['short']} ({GPUS[g]['arch']}" + (f", {GPUS[g]['memory']}" if GPUS[g]["memory"] else "") + ")"


def gpu_label(g):
    """The Quick start block's summary: `AMD Radeon AI PRO R9700 (gfx1201, 32 GB)`; a device with its own card.title uses it as it is"""
    return GPUS[g].get("title") or f"{GPUS[g]['name']} ({gpu_arch(g)})"


def gpu_arch(g):
    return GPUS[g]["arch"] + (f", {GPUS[g]['memory']}" if GPUS[g]["memory"] else "")


def gpu_line(info, g):
    """The one factual line of a GPU the card has no results for: not yet re-measured, or the package does not fit."""
    dev = info["devices"][g]
    if dev.get("state") == "unsupported":
        return (f"{GPUS[g]['name']} ({gpu_arch(g)}): this package does not fit its "
                f"{GPUS[g]['memory'] or 'memory'} (it needs about {dev['required_bytes'] / 1e9:.0f} GB).")
    if "serve_args" in dev and not has_runner(g):   # a fleet/devices entry: the package serves here, nothing is measured yet
        return f"{GPUS[g]['name']} ({gpu_arch(g)}): the package serves here (see Quick start); its performance is not measured yet."
    if dev.get("state") == "not_a_target":
        return f"{GPUS[g]['name']} ({gpu_arch(g)}): not a target of this package, not measured: {dev['reason']}"
    if not has_runner(g):   # no DevLab runner is registered for the device: it cannot be measured, so the card does not claim to serve it
        return f"{GPUS[g]['name']} ({gpu_arch(g)}): not measured (no runner for this GPU yet)."
    return f"{GPUS[g]['name']} ({gpu_arch(g)}): the results for this package are not yet re-measured."


def single_layout(info):
    """True for a card of one GPU with results (every other GPU, if any, is one the package does not fit): the card
    reads exactly as the cards of one GPU always did. Otherwise each GPU gets its own table and column."""
    gpus = card_gpus(info)
    res = [g for g in gpus if has_results(info["devices"][g])]
    return len(res) == 1 and all(info["devices"][g].get("state") in ("unsupported", "not_a_target") for g in gpus if g not in res)


def serve_command(info, facts, feats, gpu, output, bare=False):
    """bare: SDK 0.2 takes the package directory (it finds model.json in it); 0.1 needs the model.json path."""
    model = f"--model={output}" if bare else f"--model={output}/model.json"
    qs = recorded_quick_start(info, facts, gpu)
    return " ".join(["loom-serve", model] + [shlex.quote(a) for a in [f"--device={qs['device']}"] + qs["args"]])



def chat_request(model, feats):
    """A copyable request using model.json's exact selector and supported reasoning controls."""
    body = {"model": model["model"]["id"], "messages": [{"role": "user", "content": "Hello"}]}
    thinking = feats.get("thinking") or {}
    effort = feats.get("reasoning_effort") or {}
    note = "In another terminal:"
    if thinking.get("status") == "yes" and (thinking.get("value") or {}).get("mode") == "toggle":
        body["chat_template_kwargs"] = {"enable_thinking": False}
        note = "In another terminal (optional thinking is turned off):"
    elif effort.get("status") == "yes":
        levels = (effort.get("value") or {}).get("levels") or []
        lowest = next((x for x in ("none", "minimal", "low", "medium", "high", "max") if x in levels), None)
        if lowest:
            body["reasoning_effort"] = lowest
            note = f"In another terminal (`reasoning_effort` is set to `{lowest}`):"
    payload = shlex.quote(json.dumps(body, ensure_ascii=True))
    return [note, "", "```bash", "curl http://127.0.0.1:8080/v1/chat/completions \\",
            "  -H 'Content-Type: application/json' \\", f"  -d {payload}", "```", ""]



def quickstart_flag_notes(fetch, serve):
    """Explain only the flags present in this GPU's emitted commands."""
    args = shlex.split(fetch) + shlex.split(serve)
    notes = []
    if "--materialize=copy" in args:
        notes.append("`--materialize=copy` puts copies of the fetched package files in the output directory.")
    if any(a.startswith("--device=") and "completion_spin_ns=4294967295" in a for a in args):
        notes.append("`completion_spin_ns=4294967295` enables active waiting for GPU completions (uses CPU while GPU work is in flight); the card's performance measurements use this setting.")
    if "--pool_backing=fixed" in args:
        notes.append("`--pool_backing=fixed` commits the preset's memory pool up front instead of growing elastic backing.")
    if any(a.startswith("--memory_bytes=") for a in args):
        notes.append("`--memory_bytes` sets the serving memory budget for this GPU.")
    for flag, kind in (("--state_slab_bytes", "state"), ("--weight_slab_bytes", "weight")):
        if any(a.startswith(flag + "=") for a in args):
            notes.append(f"`{flag}` sets the allocation slab size for {kind} memory.")
    if PRELOAD_FLAG in args:
        notes.append(f"`{PRELOAD_FLAG}` only changes how the weights are loaded on the host, so the performance rows were measured without it unless their job served with it.")
    return ["- " + note for note in notes]


def remeasure_lines(rm, g, sources, on):
    """The card lines about a same-runner A/B re-measure block (`on`: what was re-measured, "this package" or "programs SHA")."""
    L = []
    exc = "".join(f", {k} {(r - 1) * 100:+.1f} %" for k, r in (rm.get("exceptions") or {}).items() if r)
    imp = rm.get("improved") or {}
    bands = sorted({round(b * 100, 1) for b in (rm.get("bands") or {}).values()})
    within = (f"+-{round(rm['band'] * 100)} %" if len(bands) < 2 else
              f"the per-row bands (methodology, {bands[0]:g}-{bands[-1]:g} %)")
    srcs = ", ".join(src_text(sources[sid]) for sid in (rm.get("first_source"), rm["source"]) if sid)
    L.append(f"- {GPUS[g]['short']} re-measured on {on} on {text(rm['date'])}: within {within} of "
             + ("the published" if imp else "these") + " values"
             + (f" except {', '.join(imp)} (faster, confirmed in 2 runs; new values shown)" if imp else "")
             + (f"{', and' if imp else ' except'}{exc[1:]} (not repeated in the same direction by the first run)" if exc else "")
             + f" ({srcs}).")
    if imp:
        runs = ", ".join("%s %.1f and %.1f" % (k, *v["runs"][:2]) for k, v in imp.items())
        was = ", ".join("%s %.1f" % (k, v["published"]) for k, v in imp.items() if v.get("published"))
        L.append(f"- {', '.join(imp)}: the card value is the mean of the two re-measure runs' medians (each the median of "
                 f"3 sessions; {runs}); the published value was {was}; llama.cpp values are as published (not re-measured).")
    return L


def perf_section(L, info, facts, feats, d, g, here, ctx):
    """One GPU's performance table, methodology and footnotes (appended to L). ctx: the tokens per request that GPU serves."""
    kind = facts["kind"]
    view = gpu_view(info, g)
    sources, perf = info["sources"], view.get("performance") or {"baseline": {"name": "llama.cpp", "version": None, "args": None}, "sessions": []}
    base, sessions = perf["baseline"], perf["sessions"]
    bname = base["name"]
    shown = card_metrics(view)
    rows = {k: shown[k] for k, _ in METRICS if k in shown and metric_applies(k, kind, feats, view, ctx)}
    counts = {}
    for k, (_, i) in rows.items():
        counts[i] = counts.get(i, 0) + 1
    primary = min(counts, key=lambda i: (-counts[i], i)) if counts else None
    pkey = (sessions[primary]["source"], sessions[primary]["date"]) if primary is not None else None
    notes = []
    roof = (view.get("roofline") or {}).get("metrics") or {}
    stale = stale_metrics(view, here, kind, feats)
    # Additional llama.cpp backends contribute to the best llama.cpp margin. Other engines have their own margins.
    extra = dict(sorted((perf.get("baselines") or {}).items(), key=lambda kv: kv[1]["baseline"]["name"] != "llama.cpp"))   # llama.cpp backends first
    xnames = {b: column_name(b, x) for b, x in extra.items()}
    others = {b: x["session"]["metrics"] for b, x in extra.items() if x["baseline"]["name"] != "llama.cpp"
              and any(k != "spec_acceptance" and m.get("loom") is not None
                      and valid_rate(x["session"]["metrics"].get(k, {}).get("baseline")) for k, (m, _) in rows.items())}
    # A labelled llama.cpp configuration (-lm mmap) gets its own column, outside the best llama.cpp margin: the best of the
    # backends that share its label.
    configs = {}
    for b, x in extra.items():
        if x["baseline"]["name"] == "llama.cpp" and x["baseline"].get("label"):
            configs.setdefault(x["baseline"]["label"], []).append(x["session"]["metrics"])
    configs = {lb: ms for lb, ms in configs.items() if any(k != "spec_acceptance" and m.get("loom") is not None
               and any(valid_rate(x.get(k, {}).get("baseline")) for x in ms) for k, (m, _) in rows.items())}
    headers = ["metric", "Loom"]
    if bname == "llama.cpp":
        headers.append("margin vs best llama.cpp")
    headers.append("Loom % of roofline")
    if bname != "llama.cpp":
        headers.append(f"margin vs {bname}")
    headers.extend(f"margin vs {lb}" for lb in configs)
    headers.extend(f"margin vs {xnames[b]}" for b in others)
    setup = bench_setup((info.get("devices") or {}).get(g, {}).get("bench_setup"), g)   # the card's benchmark setup (methodology rule 18)
    if setup and rows:
        L += [bench_setup_line(setup, g), ""]
    L += ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]

    def marked(key, v, i, stale_keys):
        """A value with its session's footnote mark (sessions other than the primary one) and the stale mark."""
        out = num(key, v)
        if i is not None and (sessions[i]["source"], sessions[i]["date"]) != pkey:
            nk = (sessions[i]["source"], sessions[i]["date"])
            if nk not in notes:
                notes.append(nk)
            out += f" {mark(notes.index(nk) + 1)}"
        return out + (f" {STALE}" if key in stale_keys else "")
    above = []
    for key, label in METRICS:
        if not metric_applies(key, kind, feats, view, ctx):
            cell = FIT if beyond_context(view, key, ctx, native_context(feats)) else "n/a"
            L.append(f"| {label} |" + f" {cell} |" * (len(headers) - 1))
            continue
        m, i = shown.get(key, ({"loom": None, "baseline": None}, None))
        loom = marked(key, m.get("loom"), i, stale)
        ceiling = (roof.get(key) or {}).get("ceiling")
        if key == "spec_acceptance":
            cells = ["n/a"] * (len(headers) - 2)
        else:
            over100 = m.get("loom") is not None and ceiling and m["loom"] > ceiling
            if over100 and ABOVE not in above:
                above.append(ABOVE)
            ratio = pct(m.get("loom"), ceiling) + (f" {ABOVE}" if over100 else "")
            comparison = margin(m.get("loom"), margin_baseline(key, m, base, extra))
            cells = [comparison, ratio] if bname == "llama.cpp" else [ratio, comparison]
            cells.extend(margin(m.get("loom"), max((v for v in (x.get(key, {}).get("baseline") for x in ms) if valid_rate(v)), default=None))
                         for ms in configs.values())
            cells.extend(margin(m.get("loom"), metrics.get(key, {}).get("baseline")) for metrics in others.values())
        L.append("| " + " | ".join([label, loom, *cells]) + " |")

    def runs_of(keys, med):
        vals = set()
        for k in keys:
            if k in rows:
                m, i = rows[k]
                n = len(m.get("loom_runs") or []) or sessions[i]["runs"]["streams4" if med else "decode_prefill"]
                if n:
                    vals.add(n)
        return "–".join(str(v) for v in sorted(vals)) if vals else "not recorded"

    def values_of(keys):
        """How the 1-stream values were aggregated, per session provenance: a session recorded with "aggregate": "median" is
        the median over its sessions of each session's median sample; a session without the key is the mean of its rounds
        (measured before that rule: never relabelled). Rows from both kinds are named separately."""
        groups = {}
        for k in keys:
            if k in rows:
                groups.setdefault(sessions[rows[k][1]].get("aggregate"), []).append(k)
        parts = []
        for agg, ks in groups.items():
            n = runs_of(ks, False)
            if agg != "median":
                parts.append((f"the mean of {n} rounds", ks))
                continue
            t = f"the median of {n} sessions"
            rep = {}
            for k in ks:
                c = (sessions[rows[k][1]]["runs"].get("samples") or {}).get(k, 1)
                if c > 1:
                    rep.setdefault(c, []).append(k)
            if rep:
                t += (" (a session's value is the median of its samples: "
                      + "; ".join(f"{c} samples for {', '.join(v)}" for c, v in sorted(rep.items()))
                      + ("; one sample for the others" if sum(map(len, rep.values())) < len(ks) else "") + ")")
            parts.append((t, ks))
        if not parts:
            return "Values are the mean of not recorded rounds"
        return "Values are " + (parts[0][0] if len(parts) == 1 else "; ".join(f"{t} for {', '.join(ks)}" for t, ks in parts))
    tps_keys = [k for k, _ in METRICS if k not in ("streams4", "spec_acceptance")]
    psrc = sources[sessions[primary]["source"]] if primary is not None else None
    drafter = None
    if facts["drafter"]:
        drafter = f"{facts['drafter']['repo']} / {facts['drafter']['file']}"
    machine = bool(psrc) and psrc["kind"] == "machine"   # a GPU with no DevLab runner: a named machine measured it
    local = bool(psrc) and psrc["kind"] == "local" and bool(psrc.get("power_mode"))   # a local machine at a named power mode
    xsj = xsj_enabled(g)
    loom_timed = any(k != "spec_acceptance" and m.get("loom") is not None for k, (m, _) in rows.items())
    bfs = sorted({(m["baseline_from"]["date"] or "", m["baseline_from"]["source"]) for m, _ in rows.values() if m.get("baseline_from")})
    cross = {"llama": [(d or None, sources[sid]) for d, sid in bfs],
             # the Loom side of those rows: their own sessions (a Loom row re-measured alone, e.g. a 4-stream fill, names its job)
             "loom": [(d, sources[sid]) for d, sid in sorted({(sessions[i]["date"] or "", sessions[i]["source"]) for m, i in rows.values()
                                                               if m.get("baseline_from")})],
             "reused": [k for k, (m, _) in rows.items() if m.get("baseline_from")],
             "later": [k for k, (m, i) in rows.items() if m.get("baseline_from") and later_job(sources[m["baseline_from"]["source"]], m["baseline_from"]["date"],
                                                                                             sources[sessions[i]["source"]], sessions[i]["date"])],
             "same_job": [k for k, (m, _) in rows.items() if m.get("baseline") is not None and not m.get("baseline_from")]} if bfs and primary is not None else None
    s4m = (rows.get("streams4") or ({}, None))[0]
    s4 = {"loom": s4m, f"{base['name']} ROCm": s4m,
          **{f"{base['name']} {b.capitalize()}": x["session"]["metrics"].get("streams4") or {} for b, x in extra.items() if b == "vulkan"},
          **{column_name(b, x): x["session"]["metrics"]["streams4"] for b, x in extra.items()   # a further engine's column (Gufo): its 4-stream load too
             if x["baseline"]["name"] != "llama.cpp" and (x["session"]["metrics"].get("streams4") or {}).get("baseline") is not None}}
    L += ["", "**Methodology**", "", *methodology(base, extra, facts["spec"], drafter, values_of(tps_keys), runs_of(["streams4"], True), machine, cross,
                                                        has_baseline_values(m for m, _ in (shown[k] for k, _ in METRICS if k in shown)), info.get("repo"), local, xsj, loom_timed,
                                                        s4),
          (local_power_line(psrc, g) if local else
           "- Measurement sources record the XSJ lab run ID and leased host."
           if xsj else
           f"- Measured on {device_text(psrc['device'])}, a named machine (this GPU has no DevLab runner); both engines ran on it."
           if machine else f"- Measured on AMD DevLab Dispatch {GPUS[g]['runner']} runners (`devlab-perf` jobs); runners differ between sessions.")]
    if bname == "llama.cpp":
        L.append("- Margin vs best llama.cpp: (Loom / max(ROCm, Vulkan) - 1) × 100 %, using the available measured "
                 "tokens/s for each row on this GPU. With only one valid backend, that backend is used.")
    for lb in configs:
        L.append(f"- Margin vs {lb}: (Loom / max(ROCm, Vulkan) - 1) × 100 % in that llama.cpp configuration; not part of the best llama.cpp margin.")
    if others or bname != "llama.cpp":
        L.append("- Other engine margins use (Loom / engine - 1) × 100 % for each row.")
    L.append("- Raw throughput, roofline ceilings and measurement sources are in [info.json](info.json).")
    if psrc:
        L.append(f"- Measured {text(sessions[primary]['date'])}; device {source_device_text(psrc)}; "
                 f"hrx-loom {sdk_text(psrc['hrx_loom'])}; source: {src_text(psrc)}.")
    for i, (sid, date) in enumerate(notes, 1):
        s = sources[sid]
        L.append(f"- {mark(i)} Measured {text(date)}; device {source_device_text(s)}; hrx-loom {sdk_text(s['hrx_loom'])}; "
                 f"source: {src_text(s)}.")
    rm = view.get("remeasure")
    if rm and rm["programs_sha256"] == here and rm["result"] == "identical":   # the default-path stages equal the measured build's: no re-measure
        pr = rm["proof"]
        L.append(f"- {GPUS[g]['short']} performance measured on programs {short(rm['compared_programs'])}; the default path of this package "
                 f"(sha256 {short(here)}) is identical after canonicalization ({pr['summary']}"
                 + (f"; [proof]({pr['url']})" if pr.get("url") else "") + f"; checked {text(rm['date'])}).")
        if rm.get("previous"):   # the build compared with was itself re-measured against the table's: that stays said
            L.extend(remeasure_lines(rm["previous"], g, sources, f"programs {short(rm['compared_programs'])}"))
    elif rm and rm["programs_sha256"] == here:   # a same-runner A/B of this package against the build the table measured
        L.extend(remeasure_lines(rm, g, sources, "this package"))
    for b, x in extra.items():
        xb, xs = x["baseline"], x["session"]
        src = sources[xs["source"]]
        provenance = (f"; device {source_device_text(src)}; hrx-loom {sdk_text(src['hrx_loom'])}" if xsj else "")
        later = {}   # rows re-measured in a later job (make_info.py perf --backend B --merge-rows --metrics ...): each names its own job
        for k, xm in xs["metrics"].items():
            if xm.get("baseline_from"):
                later.setdefault((xm["baseline_from"]["date"], xm["baseline_from"]["source"]), []).append(k)
        later_text = "".join(f"; {', '.join(ks)} measured {text(d)}; source: {src_text(sources[sid])}" for (d, sid), ks in sorted(later.items()))
        if xb["name"] != "llama.cpp":   # another engine (Gufo): its own drafting (and maybe its own model file); never the margin's baseline
            mdl = xb.get("model") or {}
            same = bool(mdl.get("sha256")) and mdl["sha256"] == ((facts.get("checkpoint") or {}).get("sha256"))
            L.append(f"- {xnames[b]}: {xb['name']}" + (f" `{xb['version']}`" if xb.get("version") else "")
                     + ((f" running this card's GGUF, the same file `{mdl['file']}` (sha256 {short(mdl['sha256'])})" if same else
                         f" running its OWN model file `{mdl['file']}`" + (f" (sha256 {short(mdl['sha256'])})" if mdl.get("sha256") else "")
                         + ", not this card's GGUF") if mdl.get("file") else "")
                     + "; timed by the client like Loom" + (f"; server arguments `{xb['args']}`" if xb.get("args") else "")
                     + f"; measured {text(xs['date'])}; source: {src_text(src)}{provenance}{later_text}.")
            for u in xb.get("differs") or []:
                L.append(f"  - {u}")
            continue
        L.append(f"- {xnames[b]}: measured {text(xs['date'])}; source: {src_text(src)}{provenance}{later_text}"
                 + "." + (f" Archive sha256 {short(xb['sha256'])}." if xb.get("sha256") else ""))
        for u in (xb.get("differs") or []) if xb.get("label") else []:   # a further configuration (-lm mmap): what differs from the defaults
            L.append(f"  - {u}")
    for sha in sorted(set(stale.values())):
        L.append(f"- {STALE} Measured on programs other than this repository's (sha256 {short(sha)}, this repository's "
                 f"{short(here)}): the value describes another build of the package until a session re-measures it.")
    if metric_applies("spec_acceptance", kind, feats):
        L.append("- Drafted tokens accepted: the share of the drafter's proposed tokens the model accepted during the "
                 "`spec` gate's requests.")
    if above:
        bw = ((view.get("roofline") or {}).get("device") or {}).get("bandwidth_bytes_per_s") or 216e9
        L.append(f"- {ABOVE} measured above the modeled ceiling; the roofline is an estimate ({bw / 1e9:.0f} GB/s effective bandwidth).")
    L.append("- " + roofline_note(view))
    native = native_context(feats)
    nofit_keys = [k for k in METRIC_KEYS if beyond_context(view, k, ctx, native)]
    nofit = ", ".join(nofit_keys)
    oc = ", ".join(sorted(over_context(view, ctx) - set(nofit_keys)))
    served = ctx != native
    if nofit:   # the user's rule: what does not fit this GPU's memory is not expected to be done
        L.append(f"- {FIT} ({nofit}): the document is longer than the {ctx:,}-token context this GPU serves; not expected "
                 "to be measured, not a failure.")
    L += [f"- {MISSING} not measured; n/a not applicable" + (
        f" ({oc}: the document is longer than the " + (f"{ctx:,}-token context this GPU serves" if served else
                                                       f"model's native {ctx}-token context") + ")" if oc else "") + ".", ""]


def render(d):
    here = programs_sha256(d)
    info, facts, feats = load(d, here)
    c, card, kind = facts["checkpoint"], info["card"], facts["kind"]
    sources, versions = info["sources"], info["versions"]
    gpus = card_gpus(info)
    solo = single_layout(info)
    live = [g for g in gpus if has_results(info["devices"][g])]
    named = [g for g in gpus if serves(info, g)]
    shared = {g: info["devices"][g]["shares_section_with"] for g in gpus   # a GPU printed in another's performance section (same programs, no results of its own)
              if info["devices"][g].get("shares_section_with") in live}
    output = card.get("output") or facts["output"] or facts["name"]
    native = native_context(feats)

    # The package (its Loom programs and card) is MIT; the weights keep the checkpoint's license (base_model).
    L = ["---", f"base_model: {c['repo']}", "license: mit"]
    tags = derived_tags(feats, named) + [t for t in card.get("tags") or [] if t not in derived_tags(feats, named)]
    st = c["file"].endswith(".safetensors")   # an HF safetensors checkpoint (inspect_safetensors.py), not a GGUF
    if st:
        tags = ["safetensors" if t == "gguf" else t for t in tags]
    L += ["tags:", *[f"- {t}" for t in tags], "---", ""]

    quant = f" ({c['quant']})" if c["quant"] else ""
    names = [GPUS[g]["name"] for g in named]
    where = (", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]) if names else GPUS[DEFAULT_GPU]["name"]
    L += [f"# {facts['name']}{quant} for AMD Loom", "",
          f"A [Loom]({LOOM_URL}) package (`.loom` programs and a `model.json` card) for the unmodified {'safetensors' if st else 'GGUF'} checkpoint "
          f"{hf(c['repo'])} (`{c['file']}`), generated on an {where} with the "
          f"[loom-skills]({SKILLS_URL}) workflow. {LEARN_MORE}" if solo or len(named) < 2 else
          f"A [Loom]({LOOM_URL}) package (`.loom` programs and a `model.json` card) for the unmodified {'safetensors' if st else 'GGUF'} checkpoint "
          f"{hf(c['repo'])} (`{c['file']}`), for the {where} GPUs, generated with the "
          f"[loom-skills]({SKILLS_URL}) workflow. {LEARN_MORE}", ""]

    pin = required_sdk(facts, versions, sources)
    facts = {**facts, "sdk": pin}
    # The released PyPI SDK uses auto materialization for a normal installation.
    # Keep explicit copy for legacy pins and builds from other sources.
    fetch_materialization = [] if sdk_at_least(pin, (0, 3)) and pin.get("source", "pypi") == "pypi" else ["--materialize=copy"]

    def fetch_for(g):   # the fetch command of a GPU: its preset (the R9700's own when the package has one)
        pr = recorded_quick_start(info, facts, g)["preset"]   # always named: a preset added later must not break a published command
        if sdk02(pin):   # SDK 0.2: SOURCE is PROVIDER:OWNER/REPO[:PRESET]; the revision is resolved and pinned by loom-fetch
            source = [f"huggingface:{info['repo']}" + (f":{pr}" if pr else "")]
        else:
            source = [f"{HF}/{info['repo']}/resolve/main/model.json"] + ([f"--preset={pr}"] if pr else [])
        return " ".join(["loom-fetch", *source, *fetch_materialization, f"--output={output}"])
    api = ("answers OpenAI-style `/v1/chat/completions` requests" if kind == "chat"
           else f"answers SystemOne decision requests at `{feats['api']['value']['endpoint']}`")
    if release(pin):   # a GitHub release is not on PyPI: install the wheel by URL, checked against its sha256
        install = [f"pipx install 'hrx-loom[hf] @ {release_wheel(pin)[2]}'"]
    elif pin and pin.get("source") == "ci":
        root = f"~/loom-{pin['artifact_id']}"
        install = [f"git clone {SKILLS_URL}",
                   f"loom-skills/skills/loom-setup/scripts/install_loom.sh {root} ci:{pin['artifact_id']}",
                   f"source {root}/.venv/bin/activate"]
    elif pin and pin.get("hrx_loom"):
        install = [f'pipx install "hrx-loom[hf]=={pin["hrx_loom"]}"']
    else:
        install = ['pipx install "hrx-loom[hf]"']   # no SDK version recorded anywhere (cannot happen for a built card)
    # a GPU with no runner, no results and no recorded serving is not measured at all: no Quick start for it (its line below says so)
    serving = [g for g in gpus if serves(info, g)] or [DEFAULT_GPU]
    bare = sdk02(pin)

    def served_context_line(g, here):   # a GPU whose memory holds less KV cache than the native context needs serves a shorter context
        sc = info["devices"][g].get("served_context")
        if not sc:
            return None
        qa = recorded_quick_start(info, facts, g)["args"]   # the flags the Quick start serves this GPU with
        mem = next((a for a in qa if a.startswith("--memory_bytes=")), None)
        if "--pool_backing=fixed" in qa:
            bound = "the package's preset sizes the memory pool (`--pool_backing=fixed` commits it up front)"
        elif "--pool_backing=elastic" in qa:
            bound = "`--pool_backing=elastic` grows the memory pool as needed"
            if mem:
                bound += f" within the `{mem}` budget"
        else:
            mem = mem or f"--memory_bytes={gpu_memory(info, facts['memory_bytes'], g)}"
            bound = f"`{mem}` bounds the memory pool"
        if here:
            return f"On this GPU, {bound}: this package serves up to {sc:,} tokens per request (its native context is {native:,})."
        return (f"On the {GPUS[g]['name']}, {bound}: this package serves up to {sc:,} tokens per request there "
                f"(its native context is {native:,}); the package files are the same on every GPU.")

    def preset_line(g, here):   # a GPU's own preset: what it sets differently from the default preset (same programs, weights, tokenizer)
        pr = recorded_quick_start(info, facts, g)["preset"]
        if not (pr and pr != facts["preset"] and g != DEFAULT_GPU):
            return None
        pm = load_package(d)["model"]["presets"]
        diff = {k: v for k, v in pm[pr]["execution"].items() if pm[next(iter(pm))]["execution"].get(k) != v}
        if not diff:
            return None
        return (f"{'On this GPU' if here else 'On the ' + GPUS[g]['name']}, the Quick start fetches the `{pr}` preset of `model.json`: the default preset with "
                + ", ".join(f"`{k}` {v:,}" if isinstance(v, int) and not isinstance(v, bool) else f"`{k}` {v}" for k, v in sorted(diff.items()))
                + f" for its {GPUS[g]['memory'] or 'memory'}. The programs, weights and tokenizer are the same.")
    def stock_line(g):   # a GPU whose host copy of the weights does not fit beside its memory keeps the default parameter mode (device.json card.preload_max_weight_bytes)
        if (preload_mode(g, facts.get("weight_bytes"), pin) is None or "serve_args" in (info["devices"].get(g) or {})
                or PRELOAD_FLAG in recorded_quick_start(info, facts, g)["args"]):   # the recorded Quick start preloads: no memlock limit to work around
            return None
        return ("On a stock host (8 MiB memlock) start loom-serve as `systemd-run --user --pty --same-dir -p SystemCallFilter=~io_uring_setup "
                "-p SystemCallErrorNumber=ENOSYS loom-serve ...` (no root; IREE falls back to its POSIX proactor), or raise `ulimit -l`.")
    request = chat_request(load_package(d)["model"], feats) if kind == "chat" else []
    L += ["## Quick start", ""]
    # Lemonade's loom recipe serves chat bundles on a published SDK, on the GPUs it detects, with the quick_start info.json records for that GPU
    lemonade = (kind == "chat" and not (pin and pin.get("source") == "ci")
                and any(g in LEMONADE_GPUS and ((info["devices"].get(g) or {}).get("quick_start")) for g in serving))
    if lemonade:
        L += [f"With [Lemonade]({LEMONADE_INSTALL_URL}):", "", "```bash", f"lemonade pull {info['repo']}", "```", ""]
    if len(serving) == 1:
        if lemonade:
            L += ["To run with `loom-serve` directly:", ""]
        L += ["```bash", *install, fetch_for(serving[0]), serve_command(info, facts, feats, serving[0], output, bare), "```", ""]
        L += quickstart_flag_notes(fetch_for(serving[0]), serve_command(info, facts, feats, serving[0], output, bare)) + [""]
        if stock_line(serving[0]):
            L += [stock_line(serving[0]), ""]
    else:   # one collapsed block per GPU, each self-contained: install, fetch with that GPU's preset, serve with that GPU's flags
        L += ["To run with `loom-serve` directly, open your GPU and copy its commands:" if lemonade else "Open your GPU and copy its commands.", ""]
        for g in serving:
            L += ["<details>", f"<summary>{html.escape(gpu_label(g), quote=False)}</summary>", "",
                  "```bash", *install, fetch_for(g), serve_command(info, facts, feats, g, output, bare), "```", ""]
            L += quickstart_flag_notes(fetch_for(g), serve_command(info, facts, feats, g, output, bare)) + [""]
            for line in (served_context_line(g, True), stock_line(g)):   # GPU-specific startup notes precede the request example
                if line:
                    L += [line, ""]
            L += ["</details>", ""]
    if request:
        L += ["## Send a request", "", *request]
    if release(pin):
        tag, whl, _ = release_wheel(pin)
        L += [f"hrx-loom {pin['hrx_loom']} is a pre-release published on its [GitHub release]({RELEASE_URL.replace('/download', '/tag')}/{tag}), "
              f"not on PyPI (the command above checks the wheel's sha256). On Windows install `{whl.replace('manylinux_2_39_x86_64', 'win_amd64')}` "
              "from the same release.", ""]
    if pin and pin.get("source") == "ci":
        sha = (pin.get("hrx_system_sha") or "")[:8]
        L += [f"This package needs an hrx-loom development build (hrx-loom {pin.get('hrx_loom')}, ROCm/hrx-system "
              f"`{sha}`, CI artifact `{pin['artifact_id']}`); the PyPI release does not run it yet. `install_loom.sh` "
              "downloads that wheel with an authenticated GitHub CLI (`gh auth login`). "
              f"**These instructions expire on {pin.get('expires') or 'the artifact expiry date'}**, when GitHub "
              "deletes the CI artifact; after that the package's SDK pin has to be refreshed to a newer build "
              "(or a PyPI release that has the features), and this card republished.", ""]
    if kind != "chat":
        L += [f"The server listens on `127.0.0.1:8080` and {api}.", ""]
    if len(serving) == 1:   # one GPU: its sentences follow the commands (a card of several GPUs says them inside each GPU's block)
        for g in serving:
            for line in (served_context_line(g, False), preset_line(g, False)):
                if line:
                    L += [line, ""]
    for g in gpus:
        if info["devices"][g].get("state") in ("unsupported", "not_a_target"):
            L += [gpu_line(info, g), ""]

    # ---- performance
    first = next(iter(live), None)
    bname = ((info["devices"][first].get("performance") or {}).get("baseline") or {}).get("name", "llama.cpp") if first else "llama.cpp"
    L += [f"## Performance vs {bname}", ""]
    if solo:
        perf_section(L, info, facts, feats, d, live[0], here, gpu_context(info, live[0], native))
    else:
        for g in gpus:
            if g in shared:
                continue   # printed in its host's section
            members = [m for m, h in shared.items() if h == g]
            L += [f"### {gpu_title(g)}" if not members else
                  f"### {GPUS[g]['short']} / {' / '.join(GPUS[m]['short'].removeprefix('Radeon ') for m in members)} "
                  f"({GPUS[g]['arch']}, {' / '.join([GPUS[g]['memory']] + [GPUS[m]['memory'] for m in members])})", ""]
            if has_results(info["devices"][g]):
                perf_section(L, info, facts, feats, d, g, here, gpu_context(info, g, native))
                for m in members:
                    L += [f"The {GPUS[m]['name']} shares this section: it runs the same programs, and the numbers above were measured on the {GPUS[g]['name']}.", ""]
            else:
                L += [gpu_line(info, g), ""]

    # ---- features
    L += ["## Features", "", "| feature | status | detail |", "|---|---|---|"]
    for key, label in FEATURES:
        f = feats[key]
        st = {"yes": YES, "no": NO, "unknown": UNKNOWN, "n/a": NA}[f["status"]]
        detail = feature_detail(key, f)
        served = [g for g in gpus if serves(info, g)]   # a GPU the package does not fit (or does not target) gets no context line
        if key == "context" and not solo and f["status"] == "yes" and any(info["devices"][g].get("served_context") for g in served):
            # the GPUs serve different contexts: one line per GPU, so no reader takes one GPU's number for another's
            def ctx_line(g):
                sc = info["devices"][g].get("served_context")
                if not sc:
                    return f"{GPUS[g]['short']}: {count(f['value']['tokens'])} tokens per request"
                mem = GPUS[g]["memory"]
                return f"{GPUS[g]['short']}: {count(sc)} tokens per request (limited by its {mem + ' of ' if mem else ''}memory)"
            detail = "<br>".join(ctx_line(g) for g in served)
        L.append(f"| {label} | {st} | {detail} |")
    L.append("")

    # ---- correctness
    cols = [live[0]] if solo else [g for g in gpus if g not in shared]
    head = "| gate | description | result |" if solo else "| gate | description | " + " | ".join(
        GPUS[g]["short"] + "".join(" / " + GPUS[m]["short"].removeprefix("Radeon ") for m, h in shared.items() if h == g) for g in cols) + " |"
    L += ["## Correctness", "", head, "|---|---|" + "---|" * len(cols)]
    ev = []

    def gate_cell(g, name, desc):
        dev = info["devices"][g]
        if not has_results(dev):
            return MISSING + ((" not yet re-measured" if has_runner(g) else " not measured") if dev.get("state") == "not_measured" else " does not fit")
        gt = dev["gates"].get(name)
        if gt is None and beyond_context(gpu_view(info, g), name, gpu_context(info, g, native), native):
            return f"{FIT} (needs more context than the {gpu_context(info, g, native):,} tokens this GPU serves)"
        if gt is None:
            return f"{NO} no evidence" if gate_applies(name, kind, feats, facts.get("logits", True)) else f"{NA} not applicable"
        key = (gt["source"], gt["level"], gt["date"])
        gsha = gt.get("programs_sha256")
        rmg = dev.get("remeasure") or {}
        if gsha and gsha != here and gsha in rmg.get("carried_programs", []) and rmg.get("programs_sha256") == here and gt["status"] == "pass":
            gsha = here   # the default path is proven identical to the build this pass ran on (the performance line says so)
        if gsha and gsha != here and gt["status"] == "pass":   # a pass on other programs says nothing about this package
            if xsj_enabled(g):
                if key not in ev:
                    ev.append(key)
                return (f"{UNKNOWN} not re-run on this package (the last pass was on a previous build, sha256 {short(gsha)}) "
                        f"{mark(ev.index(key) + 1)}")
            return (f"{UNKNOWN} not re-run on this package (the last pass was on a previous build, sha256 {short(gsha)}; "
                    f"the nightly gates re-run it)")
        if gsha and gsha != here:   # a failure is never hidden
            if key not in ev:
                ev.append(key)
            return f"{NO} fail on a previous build (sha256 {short(gsha)}), not re-run on this package {mark(ev.index(key) + 1)}"
        if key not in ev:
            ev.append(key)
        res = (f"{YES} pass" if gt["status"] == "pass" else f"{NO} fail")
        return res + (f" ({gt['detail']})" if gt["detail"] else "") + f" {mark(ev.index(key) + 1)}"
    for name, desc in GATES:
        L.append(f"| `{name}` | {desc} | " + " | ".join(gate_cell(g, name, desc) for g in cols) + " |")
    L.append("")
    for i, (sid, level, date) in enumerate(ev, 1):
        s = sources[sid]
        lv = f", LEVEL={level}" if level else ""
        L.append(f"- {mark(i)} {src_text(s)}{lv}, {text(date)}; device {source_device_text(s)}; "
                 f"hrx-loom {sdk_text(s['hrx_loom'])}.")
    L += ["- Gates are the loom-benchmark correctness gates (`gates.sh`); a gate without a recorded run shows no evidence.", ""]

    # ---- files
    L += ["## Files", "",
          "- `model.json` / `model.json.lock`: the card and the pinned source files (sha256 checked by `loom-fetch`).",
          "- `program/*.loom`, `weights.loom`: the generated Loom programs.",
          "- `tokenizer.json`: the tokenizer.",
          "- `llm_config.json`: the configuration the programs were generated from.",
          "- `info.json`: the measurements, gate evidence and versions this card shows; everything else comes from the "
          "files above."]
    if info.get("report") == "generated":
        L.append("- `REPORT.md`: how the values above were measured: setup, commands and the value of every run.")
    elif info.get("report") == "attached":
        L.append("- `REPORT.md`: the report written when this package was made.")
    L += ["", f"Versions: card schema `{SCHEMA_ID}`; loom-skills {skills_text(facts['generator'], versions)}; "
              f"hrx-loom {package_sdk(facts['generator'], versions)}; card generator "
              f"{short(versions['card_generator']) if versions['card_generator'] != 'unknown' else 'unknown'}.", "",
          "Source files, fetched by `loom-fetch` from their own repositories:", ""]
    for role, x in (("checkpoint", c), ("drafter", facts["drafter"]), ("projector", facts["projector"])):
        if x:
            rev = f" @ `{x['revision'][:7]}`" if x["revision"] else ""
            L.append(f"- {role}: {hf(x['repo'])}{rev}, `{x['file']}`")
    paused, steps = info.get("status") == "paused", [f"- {x}" for x in info.get("next_steps") or []]
    if paused or steps:   # last: what would be done if work continued
        L += ["", "## Next steps", ""]
        if paused:
            L += ["Work on this model is paused."] + ([""] if steps else [])
        L += steps
    return "\n".join(L) + "\n"


def engine_of(info, gpus, facts):
    """(baseline engine name, "GGUF" | "safetensors checkpoint") for the report's method text."""
    names = {((gpu_view(info, g).get("performance") or {}).get("baseline") or {}).get("name") for g in gpus} - {None}
    return (sorted(names)[0] if names else "llama.cpp"), ("checkpoint" if facts["checkpoint"]["file"].endswith(".safetensors") else "GGUF")


def local_power_gpus(info, gpus):
    """The GPUs whose shown performance comes from a local session at a named power mode (card_lib.perf_source_ok)."""
    out = []
    for g in gpus:
        ss = (gpu_view(info, g).get("performance") or {}).get("sessions") or []
        if any((info["sources"].get(s["source"]) or {}).get("power_mode") for s in ss):
            out.append(g)
    return out


def method_text(gpus, aggs=(None,), engine="llama.cpp", checkpoint="GGUF", local=()):
    """The report's method bullets; the runner is the one GPU's (the same text a one-GPU card always had). aggs: the
    "aggregate" of every session shown (None: the mean of its runs, recorded before the median rule)."""
    aggs = set(aggs)
    value = ("the card shows the median over the sessions of each session's median sample (a session without an \"aggregate\" "
             "key was measured as the mean of its runs: its row says so)" if aggs == {"median"} else
             "the card shows the mean of the runs" if aggs <= {None} else
             "the card shows, per session, the median over its sessions (\"aggregate\": \"median\") or the mean of its runs (older sessions)")
    dl = [g for g in gpus if has_runner(g)]
    runner = " or ".join(GPUS[g]["runner"] for g in dl) if dl else GPUS[DEFAULT_GPU]["runner"] if not gpus else ""
    xsj = [GPUS[g]["short"] for g in gpus if xsj_enabled(g)]
    machines = [GPUS[g]["short"] for g in gpus if not has_runner(g) and not xsj_enabled(g)]
    origins = []
    if runner:
        subject = "DevLab performance values" if xsj else "Every other performance value" if local else "Every performance value"
        verb = "come" if xsj else "comes"
        origins.append(f"- {subject} {verb} from a `devlab-perf` job (loom-skills) on an AMD DevLab Dispatch {runner} runner: "
                       f"Loom, served with the active wait (`--device=amdgpu://?completion_spin_ns=4294967295`), and {engine} on the same "
                       "runner, with the published programs.")
        if machines:
            origins[-1] += f" The {', '.join(machines)} values come from named machines (the sessions below record them), not DevLab runners."
    elif machines:
        subject = f"The {', '.join(machines)} performance values come" if xsj else "Every performance value comes"
        origins.append(f"- {subject} from a measuring session on a named machine (the {', '.join(machines)} has no DevLab runner; "
                       "the session below records the device and SDK): Loom, served with the active wait "
                       f"(`--device=amdgpu://?completion_spin_ns=4294967295`), and {engine} on the same machine, with the published programs.")
    if local:
        origins[-1] += (f" The {', '.join(GPUS[g]['short'] for g in local)} values (Loom and every baseline engine) come from a local machine at a named power mode (the sessions below "
                        "record the device, the power mode and each engine's measured power); every engine of that table was re-measured in that job at that "
                        "power.")
    if xsj:
        origins.append(f"- The {', '.join(xsj)} measurements record the XSJ lab run ID, leased host, hardware, SDK and package program digest.")
    return [
    "- `perf.py` (loom-benchmark) sends real-text requests: a short prompt for decode, decode after 2k and 32k tokens "
    "of context, and prefill of documents of about 1k, 2k, 8k, 16k and 32k tokens. Each run gives one value per "
    f"metric; {value}.",
    "- `c4_steady.py` runs 4 concurrent streams and reports the aggregate decode rate over the window in which all "
    "4 are decoding; the card shows the median of the runs.",
    f"- One engine runs at a time on the same machine, with the same {checkpoint}. Loom rates are timed by the client; "
    + ("llama.cpp rates come from its server-side `timings`." if engine == "llama.cpp" else f"{engine} rates are timed by the client the same way."),
    *origins,
    "- Drafted tokens accepted is the `spec` gate's count: accepted over proposed draft tokens across its requests.",
    "- Gates are loom-benchmark's `gates.sh` at the LEVEL shown; DevLab runs are the nightly-gates workflow on AMD "
    "DevLab Dispatch.",
    "- Roofline: per metric, the rate at the hardware limit computed from the " + ("GGUF's" if checkpoint == "GGUF" else "checkpoint's") + " tensors by loom-roofline "
    "`roofline.py`: decode is memory bandwidth / bytes read per token (weights, active experts, KV cache), prefill is "
    "peak FLOP/s / flops per token, 4 streams reads the weights once for 4 tokens. With speculative decoding, decode "
    "and 4 streams are verify passes per second x (1 + acceptance x depth) tokens per pass, with the acceptance measured "
    "in the row's own session (loom-serve's drafted-token counters around perf.py's decode request, or around "
    "c4_steady.py's streams), else the `spec` gate's.",
    ]


def report_gpu(L, info, facts, g, here, h, single):
    """One GPU's part of REPORT.md: baseline, sessions, further baselines, roofline and gate evidence, under headings
    of level h ("##" for a one-GPU card, "###" under the GPU's own heading)."""
    sources = info["sources"]
    view = gpu_view(info, g)
    perf = view.get("performance") or {"baseline": {"name": "llama.cpp", "version": None, "args": None}, "sessions": []}
    base = perf["baseline"]
    xsj = xsj_enabled(g)

    def prog(sha):
        if not sha:
            return "not recorded"
        rel = "" if here is None else (", the same as this repository's programs" if sha == here
                                       else ", not the same as this repository's programs")
        return f"sha256 `{sha}`{rel}"
    if xsj and base.get("differs"):
        L += xsj_baseline_notes(f"{base['name']} ROCm", base) + [""]
    labels = dict(METRICS)
    for i, s in enumerate(perf["sessions"], 1):
        src = sources[s["source"]]
        L += [f"{h} Session {i}: {src_text(src)}, {text(s['date'])}", "",
              f"- Device: {source_device_text(src)}.",
              f"- Loom SDK: hrx-loom {sdk_text(src['hrx_loom'])}.",
              f"- Programs measured: {prog(s.get('programs_sha256'))}."]
        if s.get("aggregate") == "median":
            sm = s["runs"].get("samples") or {}
            L.append(f"- Values: the median over {s['runs'].get('decode_prefill') or 'the'} sessions"
                     + (f" (4 streams: over {s['runs']['streams4']} runs)" if s["runs"].get("streams4") else "") + ", a session's "
                     "value being the median of its samples" + (f" ({', '.join(f'{k}: {c}' for k, c in sm.items())} per session)" if sm else "") + ".")
        if s.get("commands"):
            L += ["- Commands:", "", "```bash", *s["commands"], "```"]
        L += ["", "| metric | engine | runs | value |", "|---|---|---|---|"]
        order = [x for x, _ in METRICS]
        for k, m in sorted(s["metrics"].items(), key=lambda kv: (order.index(kv[0]) if kv[0] in labels else len(order), kv[0])):
            for eng, v, runs in (("Loom", m.get("loom"), m.get("loom_runs")), (base["name"], m.get("baseline"), m.get("baseline_runs"))):
                if v is None and not runs:
                    continue
                r = ", ".join(str(x) for x in runs) if runs else MISSING
                acc = (f" ({pct_of(m['acceptance'])} of drafted tokens accepted)"
                       if eng == "Loom" and m.get("acceptance") is not None else "")
                L.append(f"| {labels.get(k, k)} | {eng} | {r} | {num(k, v)}{acc} |")
        L.append("")
    for b, x in (perf.get("baselines") or {}).items():
        xs, xb = x["session"], x["baseline"]
        src = sources[xs["source"]]
        title = xb["name"] if b.lower() == xb["name"].lower() else f"{xb['name']} {b.capitalize()}"
        L += [f"{h} {title}: {src_text(src)}, {text(xs['date'])}", "",
              f"- Build: {('`' + xb['version'] + '`') if xb['version'] else 'not recorded'}; server arguments "
              + (f"`{xb['args']}`" if xb["args"] else "not recorded") + ".",
              f"- Device: {source_device_text(src)}."]
        if src["kind"] == "xsj":
            L += [f"- Loom SDK: hrx-loom {sdk_text(src['hrx_loom'])}.",
                  f"- Package programs: {prog(xs.get('programs_sha256'))}."]
        if xsj:
            L.extend(xsj_baseline_notes(title, xb))
        else:
            L += [f"- Differs from {base['name']}: {u}." for u in xb.get("differs") or []]
        L += ["", "| metric | runs | value |", "|---|---|---|"]
        order = [k for k, _ in METRICS]
        for k, m in sorted(xs["metrics"].items(), key=lambda kv: (order.index(kv[0]) if kv[0] in labels else len(order), kv[0])):
            L.append(f"| {labels.get(k, k)} | {', '.join(str(v) for v in m.get('baseline_runs') or []) or MISSING} | {num(k, m.get('baseline'))} |")
        L.append("")
    r = view.get("roofline")
    if r:
        t, d, dr = r["tool"], r["device"], r.get("drafting")
        L += [f"{h} Roofline", "",
              f"- Device: {d['name']}, {d['bandwidth_bytes_per_s'] / 1e9:.0f} GB/s, {d['peak_flops'] / 1e12:.0f} TFLOP/s{power_note(d)}.",
              f"- Tool: `{t['script']}` sha256 `{t['sha256']}`, loom-skills "
              + (f"`{t['skills_commit']}`" if t["skills_commit"] != "unknown" else "commit unknown")
              + (" (with local changes)" if t.get("dirty") else "") + ".",
              f"- Checkpoint: `{text(r.get('checkpoint'))}`."]
        if dr:
            L.append(f"- Speculative decoding: {METHOD.get(dr['method'], dr['method'])}, depth {dr['depth']}; a drafted row's "
                     "ceiling counts the acceptance measured in its own session on this package; a row without one shows the single-pass "
                     "ceiling; 4 streams " + ("draft as the shipped preset does there." if s4_drafted_ceiling(view)
                                              else "run without drafting."))
        L += ["", "| metric | ceiling | without drafting | " + ("acceptance | " if dr else "") + "demonstrated efficiency |",
              "|---|---|---|" + ("---|" if dr else "") + "---|"]
        for k, row in sorted(r["metrics"].items(), key=lambda kv: [x for x, _ in METRICS].index(kv[0])
                             if kv[0] in labels else len(METRICS)):
            if k in labels:
                acc = ""
                if dr:
                    a_k, how = row_acceptance(dr, row) if "single_pass" in row else (None, None)
                    acc = (f"{pct_of(a_k)} ({'session' if how == 'session' else '`spec` gate'})" if how else MISSING) + " | "
                L.append(f"| {labels[k]} | {num(k, row.get('ceiling'))} | {num(k, row.get('single_pass'))} | {acc}"
                         + (f"{round(row['efficiency'] * 100)} %" if row.get("efficiency") is not None else MISSING) + " |")
        L.append("")
    L += [f"{h} Gate evidence", ""]
    groups = []
    gates = view["gates"]
    for name in GATE_NAMES + sorted(set(gates) - set(GATE_NAMES)):
        gt = gates.get(name)
        if not gt:
            continue
        key = (gt["source"], gt["level"], gt["date"], gt.get("programs_sha256"))
        if key not in [k for k, _ in groups]:
            groups.append((key, []))
        dict(groups)[key].append(f"`{name}` {gt['status']}" + (f" ({gt['detail']})" if gt["detail"] else ""))
    for (sid, level, date, sha), names in groups:
        s = sources[sid]
        L += [f"{'###' if h == '##' else '####'} {src_text(s)}" + (f", LEVEL={level}" if level else "") + f", {text(date)}", "",
              f"- Gates: {', '.join(names)}.",
              f"- Device: {source_device_text(s)}.",
              f"- Loom SDK: hrx-loom {sdk_text(s['hrx_loom'])}.",
              f"- Programs: {prog(sha)}.", ""]
    if not groups:
        L += ["No gate evidence is recorded.", ""]


def render_report(d):
    here = programs_sha256(d)
    info, facts, feats = load(d, here)
    versions = info["versions"]
    c = facts["checkpoint"]
    gpus = card_gpus(info)
    live = [g for g in gpus if has_results(info["devices"][g])]
    solo = single_layout(info)
    base_line = lambda b: (f"- Baseline: {b['name']} " + (f"`{b['version']}`" if b["version"] else "(build not recorded)")
                           + ", server arguments " + (f"`{b['args']}`" if b["args"] else "not recorded")
                           + " (model path, host and port left out).")
    L = [f"# {facts['name']} for AMD Loom: measurement report", "",
         f"How the values on this repository's model card were measured. Generated from `info.json` (schema "
         f"`{SCHEMA_ID}`) by the loom-skills card generator; the card's README.md is rendered from the same data.", "",
         "## Setup", "",
         f"- Package: this repository. Programs generated by loom-skills {skills_text(facts['generator'], versions)} with "
         f"hrx-loom {package_sdk(facts['generator'], versions)}.",
         f"- Checkpoint: {hf(c['repo'])}" + (f" @ `{c['revision']}`" if c["revision"] else "") + f", `{c['file']}`"
         + (f", sha256 `{c['sha256']}`" if c["sha256"] else "") + "."]
    if facts["drafter"]:
        x = facts["drafter"]
        L.append(f"- Drafter: {hf(x['repo'])}" + (f" @ `{x['revision']}`" if x["revision"] else "") + f", `{x['file']}`; "
                 f"Loom speculative decoding {drafting(facts['spec'])}.")
    if solo:
        perf = gpu_view(info, live[0]).get("performance") or {"baseline": {"name": "llama.cpp", "version": None, "args": None}}
        L.append(base_line(perf["baseline"]))
    L += ["- Programs measured: the sha256 below is card_lib.programs_sha256, over `program/*.loom` without each file's "
          "first-line generator comment.", "",
          "## Method", "", *method_text(live, [s.get("aggregate") for g in live
                                                    for s in (gpu_view(info, g).get("performance") or {}).get("sessions", [])],
                                       *engine_of(info, live, facts), local_power_gpus(info, live)), ""]
    if solo:
        report_gpu(L, info, facts, live[0], here, "##", True)
    else:
        for g in gpus:
            if info["devices"][g].get("shares_section_with") in live:
                continue   # its host's section holds the measurements (card: one shared section)
            L += [f"## {GPUS[g]['name']} ({gpu_arch(g)})", ""]
            if not has_results(info["devices"][g]):
                L += [gpu_line(info, g), ""]
                continue
            perf = gpu_view(info, g).get("performance") or {"baseline": {"name": "llama.cpp", "version": None, "args": None}}
            L += [base_line(perf["baseline"]), ""]
            report_gpu(L, info, facts, g, here, "###", False)
    while L[-1] == "":
        L.pop()
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("readme", nargs="?", help="with --check: the README to compare")
    ap.add_argument("-o")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    out = render(a.dir)
    info = load_json(os.path.join(a.dir, "info.json"))
    if a.check:
        checks = [(a.readme, out)]
        if info.get("report") == "generated":
            checks.append((os.path.join(os.path.dirname(os.path.abspath(a.readme)), "REPORT.md"), render_report(a.dir)))
        bad = 0
        for path, want in checks:
            with open(path, encoding="utf-8", newline="") as f:
                same = f.read() == want
            print(("OK   " if same else "DIFF ") + path)
            bad |= not same
        sys.exit(bad)
    if info.get("report") == "attached" and not os.path.isfile(os.path.join(a.dir, "REPORT.md")):
        sys.exit(f"info.json says REPORT.md is attached, but {a.dir}/REPORT.md is missing")
    dest = a.o or os.path.join(a.dir, "README.md")
    if dest == "-":
        sys.stdout.write(out)
    else:
        with open(dest, "w", encoding="utf-8", newline="\n") as f:
            f.write(out)
        print(f"wrote {dest}", file=sys.stderr)
    if info.get("report") == "generated":
        rp = os.path.join(a.dir, "REPORT.md") if dest == "-" else os.path.join(os.path.dirname(os.path.abspath(dest)), "REPORT.md")
        with open(rp, "w", encoding="utf-8", newline="\n") as f:
            f.write(render_report(a.dir))
        print(f"wrote {rp}", file=sys.stderr)


if __name__ == "__main__":
    main()
