#!/usr/bin/env python3
"""Resource probe of one served package, and the resource verdict over an A/B's sessions. The rule is loom-kb
method/decisions.md section 3, row "Does a change save energy or GPU time?"; this script measures and applies it.

usage: res_probe.py URL MODEL [--scenarios dec,dec2k,c4] [--tokens 400] [--nonce TEXT] [--out res.json] [--power PATH | --pci ADDR]
       res_probe.py --judge BASE.json... --vs VARIANT.json... [--prof-base P.json... --prof-vs P.json...] [--json OUT.json]
  dec    one essay request (short prompt), N tokens
  dec2k  one request after the ~2000-token benchmark document, N tokens
  c4     four concurrent essays, N tokens each
Per scenario:
  tps            single stream: (tokens - 1) / (stream end - first token), as perf.py; c4: the tokens decoded while all four
                 streams run / that window, as c4_steady.py. Context only: speed is judged by methodology rule 13 (ab_perf.py).
  tok_per_step   committed tokens per verify step; rows_per_step: positions the model verifies per step per stream (1 plus the
                 drafted tokens). From this MODEL's loom-serve /metrics counters between the moment every stream has its first
                 token and the moment the first stream finishes: no prefill epochs, and with c4 only steps where all four decode.
  j_per_tok      energy the GPU package (APU) or board (discrete card) uses per generated token: mean power x the window / the
                 tokens generated in it. The window runs from the last stream's first token + 0.5 s (past the sensor's
                 smoothing) to the first stream's last token. The energy window starts after the first token, so a cached
                 prefix does not change it.
The sensor is the amdgpu hwmon power1_input (power1_average when there is no input), in microwatts. With several amdgpu devices
give --pci (the serving GPU's PCI address, e.g. 0000:03:00.0) or --power. Without a sensor, energy is null; read errors are
counted and printed to stderr. Give every session of one A/B the same --nonce, so both builds decode the same text.

--judge prints, per scenario and measure, the medians, the spread and FREED, COSTS or TIE, with the bands of methodology.json
"resources". --prof-base / --prof-vs add GPU busy ms per step, the total over all kernels: each file a profile_stats.py --json
output with its profile_requests.py output beside it as PREFIX.req.json (busy ms / that run's completed_epochs). Profiled
sessions are separate serves from the probe sessions. rows_per_step, tok_per_step and tps print as info.
"""
import argparse
import glob
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "loom-benchmark", "scripts"))
ESSAY = "Write a detailed 300-word essay about the history of the printing press."
FIELDS = ("decode_tokens", "completed_epochs", "draft_proposed_tokens", "draft_accepted_inputs")
INFO = ("rows_per_step", "tok_per_step", "tps")   # explain a result, decide nothing
SCENARIOS = ("dec", "dec2k", "c4")


def power_sensor(pci=None):
    found = []
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            if open(os.path.join(d, "name")).read().strip() != "amdgpu":
                continue
        except OSError:
            continue
        addr = os.path.basename(os.path.realpath(os.path.join(d, "device")))
        f = next((os.path.join(d, n) for n in ("power1_input", "power1_average") if os.path.exists(os.path.join(d, n))), None)
        if f:
            found.append((addr, f))
    if pci:
        match = [f for addr, f in found if addr == pci]
        if not match:
            raise SystemExit(f"no amdgpu power sensor at PCI {pci}; found {found}")
        return match[0]
    if len(found) > 1:
        raise SystemExit(f"several amdgpu power sensors {found}: give --pci (the serving GPU) or --power")
    return found[0][1] if found else None


def counters(url, model):
    """This model's cumulative loom-serve counters (its loom_serve_model_observation_total lines in /metrics)."""
    from bench_common import server_draft_counters
    return server_draft_counters(url, model, FIELDS)


def probe(a):
    from bench_common import doc, stream, thinking_extra
    th = thinking_extra("off")
    nonce = a.nonce or str(time.time())
    sensor = a.power or power_sensor(a.pci)
    samples, errors, stop = [], [], threading.Event()

    def sampler():
        while sensor and not stop.is_set():
            try:
                samples.append((time.perf_counter(), int(open(sensor).read()) / 1e6))
            except (OSError, ValueError) as e:
                if not errors:
                    print(f"res_probe: power sensor {sensor}: {e}", file=sys.stderr)
                errors.append(str(e))
            time.sleep(0.02)

    def run(contents):
        """Streams every content concurrently. The token callback only records arrival times; this thread takes the counter
        snapshots: when the last stream has its first token, and when the first stream finishes."""
        n = len(contents)
        arrivals = [[] for _ in range(n)]
        all_started = threading.Event()

        def on_token(i, t):
            arrivals[i].append(t)
            if len(arrivals[i]) == 1 and all(arrivals):
                all_started.set()

        def one(i):
            s = stream(a.url, a.model, [{"role": "user", "content": contents[i]}], a.tokens, extra=th,
                       on_token=lambda t: on_token(i, t))
            if s["status"] != 200 or not arrivals[i]:
                raise SystemExit(f"HTTP {s['status']}: {s.get('error')}")
            return s

        with ThreadPoolExecutor(n) as ex:
            futs = [ex.submit(one, i) for i in range(n)]
            while not all_started.wait(0.005) and not any(f.done() for f in futs):
                pass
            start = counters(a.url, a.model) if not any(f.done() for f in futs) else {}
            wait(futs, return_when=FIRST_COMPLETED)
            end = counters(a.url, a.model)
            out = [f.result() for f in futs]
        return out, arrivals, start, end

    threading.Thread(target=sampler, daemon=True).start()
    time.sleep(3.0)
    res = {"model": a.model, "nonce": nonce, "sensor": sensor,
           "idle_w": round(statistics.mean(w for _, w in samples), 2) if samples else None}
    run([f"[warm-up {nonce}] Say hi."])
    for sc in a.scenarios.split(","):
        if sc == "c4":
            contents = [f"[{nonce} {i}] {ESSAY}" for i in range(4)]
        elif sc == "dec":
            contents = [f"[{nonce}] {ESSAY}"]
        elif sc == "dec2k":
            contents = [f"[{nonce}] Write a long, detailed essay discussing this documentation.\n\n" + doc(2000)]
        else:
            raise SystemExit(f"unknown scenario {sc}")
        out, arr, start, end = run(contents)
        if "completed_epochs" not in start or "completed_epochs" not in end:
            raise SystemExit(f"res_probe: {sc}: no completed_epochs counter for model {a.model} in {a.url}/metrics, "
                             "or a stream finished before every stream had its first token")
        d = {k: end.get(k, 0) - start.get(k, 0) for k in end}
        steps = d["completed_epochs"]
        if steps <= 0:
            raise SystemExit(f"res_probe: {sc}: no verify step between the last first token and the first finish")
        w0, w1 = max(x[0] for x in arr), min(x[-1] for x in arr)
        if len(out) == 1:
            tps = out[0]["decode_tps"]
        else:
            steady = sum(s["tokens"] * sum(1 for t in x if w0 <= t <= w1) / len(x) for s, x in zip(out, arr))
            tps = steady / (w1 - w0) if w1 > w0 else None
        e0 = w0 + 0.5
        win = [w for t, w in samples if e0 <= t <= w1]
        mean_w = statistics.mean(win) if win else None
        in_win = sum(s["tokens"] * sum(1 for t in x if e0 <= t <= w1) / len(x) for s, x in zip(out, arr))
        r = {"scenario": sc, "tokens": sum(s["tokens"] for s in out), "tps": tps and round(tps, 2), "steps": int(steps),
             "tok_per_step": round(d.get("decode_tokens", 0) / steps, 3),
             "rows_per_step": round(1 + d.get("draft_proposed_tokens", 0) / steps / len(out), 3),
             "window_s": round(w1 - e0, 3), "mean_w": mean_w and round(mean_w, 2),
             "j_per_tok": round(mean_w * (w1 - e0) / in_win, 4) if mean_w and in_win and w1 > e0 else None}
        res[sc] = r
        print(json.dumps(r), flush=True)
    stop.set()
    res["sensor_errors"] = len(errors)
    json.dump(res, open(a.out, "w"), indent=1)


def prof_ms_per_step(path):
    """(scenario, GPU busy ms per step) of one profiled session: profile_stats.py busy_ms / profile_requests.py completed_epochs."""
    req = path[:-len(".json")] + ".req.json"
    if not os.path.exists(req):
        raise SystemExit(f"{path}: no {req} (the profile_requests.py output) beside it")
    stats = json.load(open(path))
    lines = [x for x in open(req).read().splitlines() if x.startswith("{")]
    epochs = json.loads(lines[-1]).get("completed_epochs") if lines else None
    if not epochs:
        raise SystemExit(f"{req}: no completed_epochs (profile_requests.py records it)")
    return stats["scenario"], stats["busy_ms"] / epochs


def judge(base_files, var_files, prof_base=(), prof_var=()):
    sys.path.insert(0, os.path.join(HERE, "..", "loom-kb"))
    import registry
    m = registry.methodology()
    bands, need = m["resources"], m["resources_sessions"]
    vals = {}   # (scenario, measure) -> ([base], [variant])
    for side, files in ((0, base_files), (1, var_files)):
        for f in files:
            r = json.load(open(f))
            for sc in SCENARIOS:
                for k in ("j_per_tok",) + INFO:
                    if sc in r and r[sc].get(k) is not None:
                        vals.setdefault((sc, k), ([], []))[side].append(r[sc][k])
    for side, files in ((0, prof_base), (1, prof_var)):
        for f in files:
            sc, v = prof_ms_per_step(f)
            vals.setdefault((sc, "device_ms_per_step"), ([], []))[side].append(v)
    spread = lambda xs: (max(xs) - min(xs)) / statistics.median(xs)
    verdicts = {}
    for (sc, k), (b, v) in sorted(vals.items(), key=lambda kv: (SCENARIOS.index(kv[0][0]) if kv[0][0] in SCENARIOS else 9, kv[0][1])):
        if not b or not v:
            continue
        mb, mv = statistics.median(b), statistics.median(v)
        sp = max(spread(b), spread(v))   # the larger of the two builds' spreads
        row = {"base_median": round(mb, 4), "var_median": round(mv, 4), "change": round(mv / mb - 1, 4),
               "spread": round(sp, 4), "base": b, "var": v}
        if k in INFO:
            row["verdict"] = "info"
            note = "info" + ("; speed verdict: methodology rule 13 (ab_perf.py)" if k == "tps" else "")
        else:
            thr = max(bands[k]["band"], sp)
            saving = 1 - mv / mb
            verdict = "FREED" if saving > thr else "COSTS" if saving < -thr else "TIE"
            if verdict != "TIE" and (len(b) < need or len(v) < need):
                verdict = f"TIE ({len(b)}+{len(v)} sessions < {need}+{need})"
            row.update(band=bands[k]["band"], threshold=round(thr, 4), verdict=verdict)
            note = f"threshold {thr:.1%}  {verdict}"
        verdicts[f"{sc}.{k}"] = row
        print(f"{sc:6s} {k:18s} {mb:9.4f} -> {mv:9.4f} ({row['change']:+.1%})  {note}")
    return verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?")
    ap.add_argument("model", nargs="?")
    ap.add_argument("--scenarios", default="dec,dec2k,c4")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--out", default="res.json")
    ap.add_argument("--nonce", default=None, help="prompt prefix shared by the sessions of one A/B (default: the time)")
    ap.add_argument("--power", default=None, help="power sensor file in microwatts (default: the amdgpu hwmon)")
    ap.add_argument("--pci", default=None, help="the serving GPU's PCI address, to pick its amdgpu hwmon")
    ap.add_argument("--judge", nargs="+", help="base sessions' res_probe JSON files")
    ap.add_argument("--vs", nargs="+", help="variant sessions' res_probe JSON files")
    ap.add_argument("--prof-base", nargs="+", default=[], help="base sessions' profile_stats.py --json files")
    ap.add_argument("--prof-vs", nargs="+", default=[], help="variant sessions' profile_stats.py --json files")
    ap.add_argument("--json", default=None, help="--judge: write the verdicts here")
    a = ap.parse_args()
    if a.judge:
        if not a.vs:
            ap.error("--judge needs --vs")
        v = judge(a.judge, a.vs, a.prof_base, a.prof_vs)
        if a.json:
            json.dump(v, open(a.json, "w"), indent=1)
        return
    if not (a.url and a.model):
        ap.error("URL and MODEL are required to probe")
    probe(a)


if __name__ == "__main__":
    main()
