#!/bin/bash
# usage: VENV=~/loom/.venv run_kernel_tests.sh PACKAGE TESTDIR   (TESTDIR from make_kernel_tests.py)
pkg=$(cd "$1" && pwd); dir=$2; venv=${VENV:-$HOME/loom/.venv}
bin=$venv/bin; [ -d "$bin" ] || bin=$venv/Scripts   # Windows venvs use Scripts/
cd "$dir" || exit 1
# The device's architecture (DEVICE_ARCH, else rocminfo / amd-smi): on gfx12 the cases launch the K_rdna4 twin of every
# kernel that has one and skip cases of gfx11-only kernels. Keep only cases whose kernels the generator emitted (mixed
# tensor formats or a changed generator can drop a variant a case launches: that was a SYMBOL error for the whole file).
arch=${DEVICE_ARCH:-$( (rocminfo 2>/dev/null | grep -o -m1 'gfx[1-9][0-9a-f]*' | head -1) || true)}
[ -n "$arch" ] || arch=$( (amd-smi static --asic 2>/dev/null | grep -o -m1 'gfx[1-9][0-9a-f]*' | head -1) || true)
echo "device arch: ${arch:-unknown}"
"$bin/python" "$(dirname "$0")/ktest_select.py" "$pkg/program/llm.loom" cases.loom-test cases_used.loom-test "$arch"
# A split library (split_library.py: program/llm_kernels_N.loom): ktest_select.py wrote one case file per library file,
# cases_used.<file>.loom-test; each runs against its own file (kernel files are separate modules: one combined file
# would put their encoding kernels past hrx-loom's 16-bit value ids again).
rm -rf combined.loom combined.*.loom out.json out.*.json err.txt err.*.txt each
# A device fault in one case (a GPU page fault or hang) ends loom-test before it writes its report, which loses every
# other case of the file. Then each case of that file runs alone (each/): the faulting case fails by name and the others
# keep their results; a compile/link error (PARSE, TYPE, SYMBOL in stderr) fails the file without them. Each lone case
# gets KTEST_CASE_TIMEOUT seconds (default 600: a hang costs one case's limit, not the whole step's).
# KTEST_LOOM_ARGS: extra loom-test flags (e.g. --sanitizer=access --sanitizer-reporting=report-only).
limit=(); timeout --version >/dev/null 2>&1 && limit=(timeout -k 10 "${KTEST_CASE_TIMEOUT:-600}")   # coreutils timeout (not Windows' timeout.exe)
run_file() {   # run_file MODULE OUT ERR
  "$bin/loom-test" "$1" --device=${DEVICE:-amdgpu} $KTEST_LOOM_ARGS > "$2" 2> "$3"
  grep -v '^{"format' "$3" | head -20
  "$bin/python" -c 'import json, sys; json.load(open(sys.argv[1]))["samples"]' "$2" 2>/dev/null && return
  grep -v '^{"format' "$3" | grep -qE '\b(PARSE|TYPE|SYMBOL)\b' && return   # a compile/link error: every case would fail the same way
  mkdir -p each
  for c in $(grep -oE '^check\.case public @[A-Za-z0-9_.]+' "$1" | sed 's/.*@//'); do
    "${limit[@]}" "$bin/loom-test" "$1" --device=${DEVICE:-amdgpu} --case=@$c $KTEST_LOOM_ARGS > "each/${2%.json}.$c.json" 2> "each/${2%.json}.$c.err" \
      || [ $? != 124 ] || echo "loom-test timed out after ${KTEST_CASE_TIMEOUT:-600} s on @$c" >> "each/${2%.json}.$c.err"
  done
}
if ls cases_used.*.loom-test >/dev/null 2>&1; then
  for c in cases_used.*.loom-test; do g=${c#cases_used.}; g=${g%.loom-test}
    cat "$pkg/program/$g.loom" "$c" > "combined.$g.loom"
    run_file "combined.$g.loom" "out.$g.json" "err.$g.txt"
  done
else
  cat "$pkg/program/llm.loom" cases_used.loom-test > combined.loom
  run_file combined.loom out.json err.txt
fi
"$bin/python" - <<'PY'
import glob, json, os, re, sys
def report(o):
    try:
        return json.load(open(o))["samples"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
def diagnostics(e, o):
    err = [l for l in open(e, errors="replace") if not l.startswith('{"format')] if os.path.exists(e) else []
    return "".join(err[-30:]) or open(o, errors="replace").read()[-3000:]
def skipped(o):
    try:
        return {s["case"].lstrip("@") for s in json.load(open(o)).get("skipped_cases") or []}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return set()
def no_result(case, why):   # a case without a sample of its own: always a FAIL (a negative control too)
    return {"case": case, "passed": False, "no_result": True, "expectations": {}, "issues": [{"message": why}]}
samples = []
for o in sorted(glob.glob("out.json") + glob.glob("out.*.json")):
    tag = o[:-len(".json")]
    module = "combined" + tag[len("out"):] + ".loom"
    listed = re.findall(r"(?m)^check\.case public @([A-Za-z0-9_.]+)", open(module, errors="replace").read())
    got, skip = report(o), skipped(o)
    if got is None:
        e = o.replace("out", "err", 1).replace(".json", ".txt")
        runs = [(c, report(f"each/{tag}.{c}.json")) for c in listed if os.path.exists(f"each/{tag}.{c}.json")]
        if not any(r is not None for _, r in runs):   # no case ran alone either: a compile/link error (PARSE, TYPE, SYMBOL...)
            print(f"FAIL compile: loom-test produced no results ({o}). Diagnostics ({e} / {o}):")
            print(diagnostics(e, o))
            print("(a case launching a kernel the generator no longer emits shows up as a SYMBOL error: regenerate the tests "
                  "with make_kernel_tests.py after changing the generator)")
            sys.exit(1)
        print(f"loom-test stopped without a report on {o} (device fault?): its {len(runs)} cases ran one at a time")
        got = []
        for c, r in runs:
            skip |= skipped(f"each/{tag}.{c}.json")
            if r is None:   # this case stopped loom-test on its own
                why = " ".join(l.strip() for l in diagnostics(f"each/{tag}.{c}.err", f"each/{tag}.{c}.json").splitlines() if l.strip())
                r = [no_result(c, "loom-test stopped without a report: " + why)]
            got += r
    # every case the module lists has a result: a case the report leaves out (an empty report, a case the fallback did
    # not reach) fails instead of disappearing from the count
    seen = {s["case"].lstrip("@") for s in got}
    for c in listed:
        if c in skip and c not in seen:
            print(f"SKIP {c}: loom-test skipped it")
        elif c not in seen:
            got.append(no_result(c, f"no result for this case in {o}"))
    samples += got
d = {"samples": samples}
bad = 0
for s in d["samples"]:
    fails = [f.get("detail", f.get("message", "")) if isinstance(f, dict) else str(f) for f in s["expectations"].get("failures", [])]
    issues = [i.get("message", "") for i in s.get("issues", [])]
    neg = "_negcontrol" in s["case"]   # a negative control must FAIL (it feeds the kernel data in the wrong layout)
    ok = False if s.get("no_result") else (not s["passed"]) if neg else s["passed"]   # a crash never counts as a control's failure
    bad += not ok
    print(("PASS " if ok else "FAIL ") + s["case"] + (" (negative control failed, as it must)" if neg and ok else " (negative control passed: the test cannot see a layout error)" if neg else ""), *(x[:300] for x in issues + fails[:2]))
print(f"{len(d['samples']) - bad}/{len(d['samples'])} passed")
sys.exit(1 if bad else 0)
PY
