"""Repeat determinism of greedy decoding on long prompts across fresh servers (devlab_perf.sh step coldrepeat:V[:N]).

  run URL --model ID --log FILE.jsonl [--max-tokens 160]
      on a freshly started loom-serve, three greedy requests, each appended to FILE as one JSON line:
        cold:  "Summarize ..." + doc(16000)          (~16k tokens, nothing cached)
        prime: "Describe ..." + doc(8000)            (~8k tokens; leaves a 4096-token prefix checkpoint)
        warm:  "Describe ..." + doc(16000)           (resumes that checkpoint, over pages the cold request left)
      a request that fails (HTTP error, no choices) is logged as {"kind", "error"} and the run exits 1.
  check FILE.jsonl --runs N
      every kind (cold, prime, warm) has exactly N records (one per fresh server, N >= 2), none failed, and per kind the
      texts are identical: prints one line per kind and DETERMINISM PASS / FAIL; exit 1 on FAIL.

A run-to-run difference on the cold request is a race or uninitialized read in the prefill path (a QSA union that lost
mask bits, qsa.sync.global_barrier, gave 4 different texts in 4 fresh-server runs on Strix Halo); one on the warm request
only points at the prefix-checkpoint resume path. A prefix-cache hit may legitimately round differently from a full
prefill, so warm texts are compared with warm texts only.
"""
import argparse
import hashlib
import json
import sys

KINDS = (("cold", "Summarize this documentation in one sentence, then list its three main topics.", 16000),
         ("prime", "Describe the structure of this documentation briefly.", 8000),
         ("warm", "Describe the structure of this documentation briefly.", 16000))


def run(a):
    import requests
    from bench_common import doc
    failed = 0
    with open(a.log, "a") as f:
        for kind, text, n in KINDS:
            try:
                r = requests.post(a.url + "/v1/chat/completions", timeout=1800, json={
                    "model": a.model, "messages": [{"role": "user", "content": f"{text}\n\n" + doc(n)}],
                    "max_tokens": a.max_tokens, "temperature": 0})
                r.raise_for_status()
                r = r.json()
                m, u = r["choices"][0]["message"], r.get("usage") or {}
            except Exception as e:   # noqa: BLE001  any failure is a failed run, recorded (check counts it)
                f.write(json.dumps({"kind": kind, "error": f"{type(e).__name__}: {e}"[:300]}) + "\n")
                print(kind, "ERROR", e, flush=True)
                failed += 1
                continue
            out = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
            rec = {"kind": kind, "prompt_tokens": u.get("prompt_tokens"),
                   "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   "sha": hashlib.sha256(out.encode()).hexdigest()[:16], "text": out}
            f.write(json.dumps(rec) + "\n")
            print(kind, rec["prompt_tokens"], rec["cached"], rec["sha"], flush=True)
    return 1 if failed else 0


def check(path, runs):
    """(ok, lines): every kind of KINDS has exactly `runs` (>= 2) records, none failed, one distinct text per kind."""
    recs = {k: [] for k, _, _ in KINDS}
    errors = 0
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if "error" in r or "sha" not in r:
                errors += 1
            else:
                recs.setdefault(r["kind"], []).append(r["sha"])
    lines = [f"{k}: {len(v)} of {runs} runs, {len(set(v))} distinct texts" for k, v in recs.items()]
    ok = runs >= 2 and errors == 0 and all(len(v) == runs and len(set(v)) == 1 for v in recs.values())
    why = "" if ok else (f"; {errors} failed requests" if errors else "")
    return ok, lines + [f"DETERMINISM {'PASS' if ok else 'FAIL'} ({'; '.join(lines)}{why})"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("url")
    r.add_argument("--model", required=True)
    r.add_argument("--log", required=True)
    r.add_argument("--max-tokens", type=int, default=160)
    c = sub.add_parser("check")
    c.add_argument("log")
    c.add_argument("--runs", type=int, required=True, help="fresh-server runs expected (the step's N)")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    ok, lines = check(a.log, a.runs)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
