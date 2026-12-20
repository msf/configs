#!/bin/bash
# usage: check.sh [UPDATE=1]   - the card generator is deterministic and its output matches the golden files (CI)
# Builds info.json from fixture packages and evidence (make_info.py perf/gates/build, import_card.py), renders
# README.md and REPORT.md (render_card.py) from fixture copies of every file a card repo holds (model.json,
# model.json.lock, llm_config.json, program/, info.json) and diffs them against test/*/expected/. UPDATE=1
# rewrites the expected files after an intended template change; review the diff before committing it.
set -eu
bad=0
here=$(cd "$(dirname "$0")" && pwd); C=$here/..; tmp=$(mktemp -d); trap '[ -n "${KEEP:-}" ] || rm -rf "$tmp"' EXIT; echo "tmp $tmp"
export LOOM_CARD_UPSTREAM=none   # offline: vision and audio the package lacks are n/a (no upstream probe)
py() { python3 -I "$@"; }
export LOOM_DEVICE_RESULTS=none   # hermetic: the cards below read no fleet/devices data file unless a case passes --device-results
F=$here/flint; D=$here/d1
GEN=0123456789abcdef0123456789abcdef01234567   # the card generator commit is an input, never read by the renderer
SRC=(--device "$F/evidence/device.json" --hrx-loom "$F/evidence/hrx_loom.json" --package "$F/pkg")
# a current card: a stamped package (llm_config.json "generator"), drafting, a DevLab perf session (devlab-perf), a
# second session that re-measured two rows a day later on another build of the programs (stale: the card marks those
# rows; its decode rows carry their drafted-token acceptance), DevLab quick gates with the spec gate's acceptance, and
# nightly DevLab gates (an older failing agent run that the later pass supersedes, retired needle gates, which build drops); REPORT.md
# generated.
py "$C/make_info.py" perf --loom-jsonl "$F/evidence/loom.jsonl" --llama-jsonl "$F/evidence/llama.jsonl" \
  --c4-loom "$F/evidence/c4_loom_runs.txt" --c4-llama "$F/evidence/c4_llama_runs.txt" --baseline-version b1355 \
  --baseline-args "-ngl 99 -cram 0 --spec-type draft-dflash --spec-draft-model ~/drafter.gguf --spec-draft-n-max 3 -ngld 99 -c 65536 -kvu -np 4" \
  --command "perf.py http://127.0.0.1:8431 loom --model flint --log loom.jsonl --no-campaign" \
  --date 2026-11-06 "${SRC[@]}" --run 3001 -o "$tmp/perf.json" 2>/dev/null
mkdir -p "$tmp/rebuilt"; cp -r "$F/pkg/." "$tmp/rebuilt/"; echo "// another build" >> "$tmp/rebuilt/program/llm.loom"
py "$C/make_info.py" perf --loom-jsonl "$F/evidence/verify_loom.jsonl" --llama-jsonl "$F/evidence/verify_llama.jsonl" \
  --metrics decode,prefill_1k "${SRC[@]}" --run 3002 --package "$tmp/rebuilt" -o "$tmp/perf2.json" 2>/dev/null
dlrows() {  # dlrows IN OUT FACTOR: the verify rows as a DevLab runner measured them (rates x FACTOR: a real gap)
  py -c "import json, sys; f = float(sys.argv[3]); rs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for r in rs:
    r['decode_tps'] = round(r['decode_tps'] * f, 1); r['prefill'] = [dict(p, prefill_tps=round(p['prefill_tps'] * f, 1)) for p in r['prefill']]
open(sys.argv[2], 'w').write(''.join(json.dumps(r) + '\n' for r in rs))" "$@"
}
dlrows "$F/evidence/verify_llama.jsonl" "$tmp/dl_llama.jsonl" 0.95
py "$C/make_info.py" gates "$F/evidence/gates.json" "${SRC[@]}" --source-kind devlab --run 3003 -o "$tmp/gates.json" 2>/dev/null
# the roofline (evidence/roofline.json: `make_info.py roofline --package pkg --acceptance 0.68` on the real GGUF; CI
# has neither the GGUF nor the gguf package)
mkdir -p "$tmp/flint" "$tmp/d1"
cp -r "$F/pkg/." "$tmp/flint/"
py "$C/make_info.py" build "$tmp/flint" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --memory-bytes 67000000000 \
  --output flint --report generated --evidence "$tmp/perf.json" "$tmp/gates.json" "$tmp/perf2.json" "$F/evidence/devlab.json" \
  "$F/evidence/roofline.json" -o "$tmp/flint/info.json" 2>/dev/null
# --from-info: regenerating a published card with only the new evidence gives the same info.json
py "$C/make_info.py" build "$tmp/flint" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --memory-bytes 67000000000 \
  --output flint --report generated --evidence "$tmp/perf.json" "$tmp/gates.json" "$tmp/perf2.json" "$F/evidence/devlab.json" \
  -o "$tmp/flint_old.json" 2>/dev/null
# (--repo comes from the old info.json; without --generator-commit it is this checkout's HEAD)
py "$C/make_info.py" build "$tmp/flint" --generator-commit $GEN --from-info "$tmp/flint_old.json" \
  --evidence "$F/evidence/roofline.json" -o "$tmp/flint_regen.json" 2>/dev/null
py "$C/make_info.py" build "$tmp/flint" --from-info "$tmp/flint_old.json" -o "$tmp/flint_head.json" 2>/dev/null
head_sha=$(git -C "$C" rev-parse HEAD 2>/dev/null || echo unknown)
# a card published before DevLab became the only performance source: a local perf session (a local source, as
# published cards recorded them) and Loom-only DevLab sweeps (evidence/devlab_sweeps.json). --from-info drops both:
# the result validates and has neither; perf refuses --source-kind local
mkdir -p "$tmp/old"; cp -r "$F/pkg/." "$tmp/old/"
py -c "import json, sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
i, s = c.load_json(sys.argv[2]), c.load_json(sys.argv[3]); i['sources'].update(s['sources']); i['devlab'] = {'sweeps': s['sweeps']}
i['sources']['local-1'] = {'kind': 'local', 'run': None, 'url': None, 'device': None, 'hrx_loom': None}
i['devices']['strix-halo']['performance']['sessions'].append(dict(i['devices']['strix-halo']['performance']['sessions'][0], source='local-1', date='2026-11-09'))
c.write_json(sys.argv[4], i)" "$C" "$tmp/flint/info.json" "$F/evidence/devlab_sweeps.json" "$tmp/old_pub.json"
py "$C/make_info.py" build "$tmp/old" --generator-commit $GEN --from-info "$tmp/old_pub.json" -o "$tmp/old/info.json" 2>/dev/null
py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
o, f = c.load_json(sys.argv[2]), c.load_json(sys.argv[3])
assert c.validate(o) == [], 'not valid'
assert 'devlab' not in o and all(v['kind'] != 'local' for k, v in o['sources'].items() if k in {s['source'] for s in o['devices']['strix-halo']['performance']['sessions']})
assert o['devices']['strix-halo']['performance']['sessions'] == f['devices']['strix-halo']['performance']['sessions'], 'only the local session should go'" "$C" "$tmp/old/info.json" "$tmp/flint/info.json" \
  && ! py "$C/make_info.py" perf --loom-jsonl "$F/evidence/loom.jsonl" "${SRC[@]}" --source-kind local -o "$tmp/perf_local.json" 2>/dev/null \
  && echo "OK   flint: --from-info drops local perf sessions and old DevLab sweeps; perf refuses a local source" \
  || { echo "FAIL flint: local perf sessions or old DevLab sweeps survive, or a local perf source is accepted"; bad=1; }
# the performance guardrails loom-fleet org_status.py applies (card_lib.perf_flags, with the repo's programs: stale)
py -c "import sys; sys.path.insert(0, '$C'); import card_lib as c; print(c.dumps(c.perf_flags(c.load_json('$tmp/flint/info.json'), programs=c.programs_sha256('$F/pkg'))), end='')" \
  > "$tmp/flint/flags.json"
# the acceptance each drafted roofline row counts: its session's (perf.py's counters) where recorded, else the spec gate's
py "$here/roofline_rows.py" "$C" "$F/pkg" "$tmp/flint/info.json" > "$tmp/flint/roofline_rows.json"
# a pre-loom-card/1 decision-model card through the one-time importer: an unstamped package (versions
# recovered from the factory run and the report), its narrative report attached as REPORT.md
cp "$D/repo/model.json" "$D/repo/model.json.lock" "$tmp/d1/"
py "$C/import_card.py" "$D/repo" --lookups "$D/lookups.json" --report-out "$tmp/d1/REPORT.md" -o "$tmp/d1_ev.json" 2>/dev/null
py "$C/make_info.py" build "$tmp/d1" --repo loom-fun/LiquidAI-d1-2B-loom --generator-commit $GEN --report attached \
  --evidence "$tmp/d1_ev.json" -o "$tmp/d1/info.json" 2>/dev/null
cmp -s "$tmp/flint/info.json" "$tmp/flint_regen.json" && echo "OK   flint: --from-info regenerates the same info.json" \
  || { echo "FAIL flint: --from-info + new evidence differs from building from all evidence"; diff "$tmp/flint/info.json" "$tmp/flint_regen.json"; bad=1; }
py -c "import json, sys; v = json.load(open(sys.argv[1]))['versions']['card_generator']; sys.exit(v != sys.argv[2])" \
  "$tmp/flint_head.json" "$head_sha" && echo "OK   flint: build without --generator-commit records the checkout's HEAD" \
  || { echo "FAIL flint: build without --generator-commit did not record $head_sha"; bad=1; }
# gate merge rules (make_info.py gate_supersedes): on the same programs a later lower-level pass keeps the higher-level
# pass, a later failure always shows, and a pass on new programs replaces evidence on older ones; a published card's
# date-only gate vs a timestamped job of the same day behaves the same
gev() {  # gev OUT STATUS LEVEL TIME PROGRAMS_SHA256: one agent gate's evidence
  py -c "import json, sys; o, st, lv, t, p = sys.argv[1:]; json.dump({'evidence': 'loom-card-evidence/2', 'gates': [{'name': 'agent',
    'status': st, 'level': lv, 'time': t, 'source': {'kind': 'local'}, 'detail': None, 'programs_sha256': p}]}, open(o, 'w'))" "$@"
}
gate_case() {  # gate_case WHAT STATUS/LEVEL/SHA [--from-info F] --evidence EV...: the card's agent gate after the merge
  local what=$1 want=$2 got; shift 2
  py "$C/make_info.py" build "$tmp/flint" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --output flint "$@" \
    -o "$tmp/gc.json" 2>/dev/null
  got=$(py -c "import json, sys; g = json.load(open(sys.argv[1]))['devices']['strix-halo']['gates']['agent']; print(g['status'], g['level'], g.get('programs_sha256'), sep='/')" "$tmp/gc.json")
  [ "$got" = "$want" ] && echo "OK   gates: $what" || { echo "FAIL gates: $what: $got, expected $want"; bad=1; }
}
gev "$tmp/g_full.json" pass full 2026-11-06T07:00:00 aaa
gev "$tmp/g_quick.json" pass quick 2026-11-07T07:00:00 aaa
gev "$tmp/g_qfail.json" fail quick 2026-11-07T07:00:00 aaa
gev "$tmp/g_new.json" pass full 2026-11-07T07:00:00 bbb
gate_case "quick pass after a full pass keeps the full pass" pass/full/aaa --evidence "$tmp/g_full.json" "$tmp/g_quick.json"
gate_case "quick pass after a full pass, evidence in the other order" pass/full/aaa --evidence "$tmp/g_quick.json" "$tmp/g_full.json"
gate_case "quick fail after a full pass shows the failure" fail/quick/aaa --evidence "$tmp/g_full.json" "$tmp/g_qfail.json"
gate_case "full pass on new programs replaces the old programs' full pass" pass/full/bbb --evidence "$tmp/g_full.json" "$tmp/g_new.json"
cp "$tmp/gc.json" "$tmp/g_pub.json"   # a published card (date-only gates): full pass on bbb on 2026-11-07
gev "$tmp/g_sameday.json" pass quick 2026-11-07T09:00:00 bbb
gate_case "published full pass, a same-day quick pass keeps it" pass/full/bbb --from-info "$tmp/g_pub.json" --evidence "$tmp/g_sameday.json"
gev "$tmp/g_sameday.json" fail quick 2026-11-07T09:00:00 bbb
gate_case "published full pass, a same-day quick fail shows" fail/quick/bbb --from-info "$tmp/g_pub.json" --evidence "$tmp/g_sameday.json"
# a card with a failing gate is published as is (loom-fleet publish.md step 2): it validates, renders the gate as a failure, and
# org_status counts it as failing (action fix)
mkdir -p "$tmp/failing"; cp -r "$F/pkg/." "$tmp/failing/"
py "$C/make_info.py" build "$tmp/failing" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --output flint --report generated \
  --evidence "$tmp/gates.json" "$tmp/g_qfail.json" -o "$tmp/failing/info.json" 2>/dev/null
py "$C/render_card.py" "$tmp/failing" 2>/dev/null
py -c "import sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]); import card_lib as c, render_card as r
from org_status import assess
assert c.validate(c.load_json(sys.argv[3] + '/info.json')) == [], 'not valid'
rows = [l for l in open(sys.argv[3] + '/README.md') if l.startswith('| \x60agent\x60 |')]
assert len(rows) == 1 and f'| {r.NO} fail' in rows[0], rows
assert assess('loom-fun/ggml-org-Flint-loom', sys.argv[3])['failing'] == ['agent']" "$C" "$here/../../../../loom-fleet/scripts" "$tmp/failing" \
  && echo "OK   failing: a card with a failing gate validates, renders it as fail and org_status counts it failing" \
  || { echo "FAIL failing: a card with a failing gate does not publish as failing"; bad=1; }
# a gate passed on OTHER programs is no evidence for this package: the card says "not re-run", never a pass
mkdir -p "$tmp/oldgate"; cp -r "$tmp/flint/." "$tmp/oldgate/"
py -c "import json, sys; p = sys.argv[1] + '/info.json'; i = json.load(open(p)); g = i['devices']['strix-halo']['gates']['golden']; g['status'] = 'pass'; g['programs_sha256'] = 'ab' * 32; json.dump(i, open(p, 'w'), indent=1)" "$tmp/oldgate"
py "$C/render_card.py" "$tmp/oldgate" >/dev/null 2>&1
grep -E '^\| `golden` \|' "$tmp/oldgate/README.md" | grep -q 'not re-run on this package' \
  && echo "OK   gates: a pass stamped with other programs renders as not re-run" \
  || { echo "FAIL gates: a pass on other programs still renders as a pass"; bad=1; }
# a card from one devlab-perf job: one table (llama.cpp, Loom, margin, roofline), a footnote says where the numbers are
# from, and the session's device and SDK (pull_devlab.py --identity: runner.txt, install.log) and runs per value are on the card
dlrows "$F/evidence/verify_loom.jsonl" "$tmp/dl_loom.jsonl" 0.6
py "$C/pull_devlab.py" --identity "$here/devlab_job" --device-out "$tmp/jd.json" --hrx-out "$tmp/jh.json" 2>/dev/null
py "$C/make_info.py" perf --loom-jsonl "$tmp/dl_loom.jsonl" --llama-jsonl "$tmp/dl_llama.jsonl" --metrics decode,prefill_1k \
  "${SRC[@]}" --source-kind devlab --run 3003 --device "$tmp/jd.json" --hrx-loom "$tmp/jh.json" -o "$tmp/perf_dl2.json" 2>/dev/null
mkdir -p "$tmp/dlonly"; cp -r "$F/pkg/." "$tmp/dlonly/"
py "$C/make_info.py" build "$tmp/dlonly" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --output flint \
  --evidence "$tmp/gates.json" "$tmp/perf_dl2.json" -o "$tmp/dlonly/info.json" 2>/dev/null
py "$C/render_card.py" "$tmp/dlonly" 2>/dev/null
py -c "import sys; r = open(sys.argv[1] + '/README.md').read()
assert '| metric | Loom | margin vs best llama.cpp | Loom % of roofline |\n' in r, 'header'
assert 'local ÷ DevLab' not in r and 'DevLab Loom' not in r, 'local columns'
row = [l for l in r.splitlines() if l.startswith('| decode tok/s')][0]
assert row.count('|') == 5 and '—' not in row.split('|')[2] and '—' not in row.split('|')[3], row
rows = [l for l in r.split('## Performance')[1].split('\\n- ')[0].splitlines() if l.startswith('|')]
assert len(rows) > 5 and all(l.count('|') == 5 for l in rows), rows
assert 'Measured on AMD DevLab Dispatch Strix Halo runners' in r and 'Values are the median of' in r and '**Methodology**' in r
assert 'device not recorded' not in r and 'hrx-loom unknown' not in r, 'footnote'
assert 'X2-LA03-S03-D01' in r and '0.2.0.dev0' in r, 'device/sdk'" "$tmp/dlonly" \
  && echo "OK   devlab-only: a card from a devlab-perf job renders one table with the runner and SDK" \
  || { echo "FAIL devlab-only: DevLab-only card does not render as expected"; bad=1; }
# sampling rule (methodology rule 5): serve sessions end at {"session_end"} lines, a row measured several times in one run
# (perf.py --repeat-rows) logs its "samples"; every metric = median over sessions of each session's median sample, the session
# says "aggregate": "median" (+ runs.samples), and a card shows per session the method its numbers were measured with: a session
# without the key is the mean of its rounds and keeps saying so, next to the median ones
printf '%s\n' \
  '{"label": "m", "kind": "loom", "time": "2026-11-14 10:00:00", "decode_tps": 50.0, "decode_tps_2k": 110.0, "samples": {"decode_2k": [100.0, 110.0, 120.0]}}' '{"session_end": "m"}' \
  '{"label": "m", "kind": "loom", "time": "2026-11-14 10:10:00", "decode_tps": 54.0, "decode_tps_2k": 130.0, "samples": {"decode_2k": [125.0, 130.0, 140.0]}}' '{"session_end": "m"}' \
  '{"label": "m", "kind": "loom", "time": "2026-11-14 10:20:00", "decode_tps": 52.0, "decode_tps_2k": 95.0, "samples": {"decode_2k": [90.0, 95.0, 100.0]}}' '{"session_end": "m"}' \
  > "$tmp/med_loom.jsonl"
py "$C/make_info.py" perf --loom-jsonl "$tmp/med_loom.jsonl" "${SRC[@]}" --source-kind devlab --run 3010 --device "$tmp/jd.json" --hrx-loom "$tmp/jh.json" -o "$tmp/perf_med.json" 2>/dev/null
py "$C/make_info.py" perf --loom-jsonl "$F/evidence/verify_loom.jsonl" "${SRC[@]}" --source-kind devlab --run 3011 --device "$tmp/jd.json" --hrx-loom "$tmp/jh.json" -o "$tmp/perf_unmarked.json" 2>/dev/null
mkdir -p "$tmp/medcard"; cp -r "$F/pkg/." "$tmp/medcard/"
py "$C/make_info.py" build "$tmp/medcard" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --output flint \
  --evidence "$tmp/gates.json" "$tmp/perf_med.json" -o "$tmp/medcard/info.json" 2>/dev/null
py "$C/render_card.py" "$tmp/medcard" 2>/dev/null
mkdir -p "$tmp/medcard/mix" "$tmp/medcard/legacy"
py -c "
import json, sys, copy
d, med, unm = sys.argv[1], json.load(open(sys.argv[2]))['performance']['session'], json.load(open(sys.argv[3]))['performance']['session']
m = med['metrics']
assert med['aggregate'] == 'median' and med['runs']['decode_prefill'] == 3 and med['runs']['samples'] == {'decode_2k': 3}, med['runs']
assert m['decode_2k']['loom'] == 110.0 and m['decode_2k']['loom_runs'] == [110.0, 130.0, 95.0] and m['decode']['loom'] == 52.0, m
assert unm['aggregate'] == 'median' and 'samples' not in unm['runs'], unm['runs']   # rows without markers: each row a round
i = json.load(open(d + '/info.json')); sess = i['devices']['strix-halo']['performance']['sessions']
assert [x.get('aggregate') for x in sess] == [None, 'median'], 'build: a legacy DevLab session and the median one'
m = copy.deepcopy(i); lg = m['devices']['strix-halo']['performance']['sessions'][0]   # the legacy session re-measured decode last
lg['date'] = '2026-11-15'; lg['runs'] = {'decode_prefill': 3, 'streams4': 3}; lg['metrics'] = {'decode': dict(sess[1]['metrics']['decode'], loom_runs=[50.0, 54.0, 52.0])}
m['devices']['strix-halo']['performance']['sessions'] = [m['devices']['strix-halo']['performance']['sessions'][1], lg]
import os; os.makedirs(d + '/mixed', exist_ok=True); json.dump(m, open(d + '/mixed/info.json', 'w'), indent=1)
for name, keep in (('median', lambda x: x.get('aggregate')), ('legacy', lambda x: not x.get('aggregate'))):
    j = copy.deepcopy(i); j['devices']['strix-halo']['performance']['sessions'] = [x for x in sess if keep(x)]
    os.makedirs(d + '/' + name, exist_ok=True); json.dump(j, open(d + '/' + name + '/info.json', 'w'), indent=1)
" "$tmp/medcard" "$tmp/perf_med.json" "$tmp/perf_unmarked.json" \
  && for v in mixed median legacy; do rm -rf "$tmp/$v"; mkdir "$tmp/$v"; cp -r "$tmp/medcard/." "$tmp/$v/"; rm -rf "$tmp/$v/median" "$tmp/$v/legacy" "$tmp/$v/mixed"; cp "$tmp/medcard/$v/info.json" "$tmp/$v/info.json"; py "$C/render_card.py" "$tmp/$v" 2>/dev/null; done \
  && py -c "
import sys
line = lambda d: [l for l in open(d + '/README.md').read().splitlines() if 'Values are' in l][0]
mixed, med, leg = line(sys.argv[4]), line(sys.argv[2]), line(sys.argv[3])
assert \"Values are the median of 3 sessions (a session's value is the median of its samples: 3 samples for decode_2k; one sample for the others) (4 streams\" in med, med
assert 'the mean of' not in med.split('Loom is timed')[0], med
assert 'Values are the mean of ' in leg and ' rounds (4 streams' in leg and 'median of 3 sessions' not in leg, leg
# a card with both: each row says the method it was measured with, old numbers are never relabelled
assert 'the mean of ' in mixed and ' rounds for ' in mixed and 'the median of 3 sessions' in mixed and 'samples for decode_2k' in mixed, mixed" "$tmp/medcard" "$tmp/median" "$tmp/legacy" "$tmp/mixed" \
  && echo "OK   sampling: median over sessions of each session's median sample, recorded and rendered per session (legacy mean sessions keep their label)" \
  || { echo "FAIL sampling: median-over-sessions aggregation or its card text"; bad=1; }
# the spec gate's acceptance is a drafting statistic, not a timing: a DevLab nightly job's (pull_devlab.evidence, from
# its gates_spec.log, stamped with the job's programs) replaces a stale spec_acceptance; a job without a spec gate
# carries none
py "$C/make_info.py" gates "$F/evidence/gates.json" "${SRC[@]}" --package "$tmp/rebuilt" --source-kind devlab --run 4000 -o "$tmp/gates_old.json" 2>/dev/null
mkdir -p "$tmp/job/spec" "$tmp/job/nospec"
py -c "import json, sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
p = c.programs_sha256(sys.argv[2]); d = sys.argv[3]
for sub, gates in (('spec', {'golden': {'pass': True}, 'spec': {'pass': True}}), ('nospec', {'golden': {'pass': True}})):
    json.dump({'repo': 'loom-fun/ggml-org-Flint-loom', 'slug': 'flint', 'level': 'quick', 'programs_sha256': p},
              open(f'{d}/{sub}/summary.json', 'w'))
    json.dump({'verdict': 'PASS', 'level': 'quick', 'ts': '2026-11-08T03:00:00', 'gates': gates}, open(f'{d}/{sub}/gates.json', 'w'))
open(f'{d}/spec/gates_spec.log', 'w').write('SPEC_CHECK PASS: 13/13 completions identical, 0 near-tie, acceptance 65% of 4278 proposals\n')
open(f'{d}/nospec/gates_spec.log', 'w').write('SPEC_CHECK PASS: 13/13 completions identical, 0 near-tie, acceptance 99% of 10 proposals\n')
from pull_devlab import evidence
for sub in ('spec', 'nospec'):
    s, g = c.load_json(f'{d}/{sub}/summary.json'), c.load_json(f'{d}/{sub}/gates.json')
    c.write_json(f'{d}/ev_{sub}.json', evidence([(s, g, f'{d}/{sub}', 'https://example.invalid/job/1')], 4004))" \
  "$C" "$F/pkg" "$tmp/job"
py "$C/make_info.py" build "$tmp/flint" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --output flint \
  --evidence "$tmp/perf.json" "$tmp/gates_old.json" -o "$tmp/acc_old.json" 2>/dev/null
py "$C/make_info.py" build "$tmp/flint" --generator-commit $GEN --from-info "$tmp/acc_old.json" \
  --evidence "$tmp/job/ev_spec.json" -o "$tmp/acc_new.json" 2>/dev/null
py "$C/make_info.py" build "$tmp/flint" --generator-commit $GEN --from-info "$tmp/acc_old.json" \
  --evidence "$tmp/job/ev_nospec.json" -o "$tmp/acc_nospec.json" 2>/dev/null
got=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
p = c.programs_sha256(sys.argv[2])
def st(f):
    i = c.load_json(f); fl = c.perf_flags(i, programs=p)
    return f\"{c.card_metrics(i)['spec_acceptance'][0]['loom']}:{'stale' if 'spec_acceptance' in fl['stale'] else 'fresh'}\"
print(st(sys.argv[3]), st(sys.argv[4]), st(sys.argv[5]), sep='/')" "$C" "$F/pkg" "$tmp/acc_old.json" "$tmp/acc_new.json" "$tmp/acc_nospec.json")
want=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
a = c.card_metrics(c.load_json(sys.argv[2]))['spec_acceptance'][0]['loom']; print(f'{a}:stale/0.65:fresh/{a}:stale')" \
  "$C" "$tmp/acc_old.json")
[ "$got" = "$want" ] && echo "OK   flags: a DevLab spec gate's acceptance replaces a stale spec_acceptance (gates only: none)" \
  || { echo "FAIL flags: DevLab spec acceptance: $got, expected $want"; bad=1; }
# equivalent default path (the logits campaign): a package whose programs changed but whose default-path stages are identical after
# canonicalization (fleet/stage_equiv.py's proof) keeps the performance sessions measured on the old programs: no dagger, one card line
# naming the old programs and the proof; a proof that says not equivalent is refused
printf '%s' '{"equivalent": true, "tool": "fleet/stage_equiv.py", "summary": "52/52 default-path stages identical", "url": "https://example.invalid/proof/1"}' > "$tmp/proof.json"
printf '%s' '{"equivalent": false}' > "$tmp/proof_no.json"
old_sha=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c; print(c.programs_sha256(sys.argv[2]))" "$C" "$F/pkg")
py "$C/make_info.py" equivalent --gpu strix-halo --proof "$tmp/proof.json" --package "$tmp/rebuilt" --compared-programs "$old_sha" --date 2026-11-14 \
  --source-kind local --device none --hrx-loom none -o "$tmp/ev_eq.json" 2>/dev/null
mkdir -p "$tmp/eq" "$tmp/eq_no"; cp -r "$tmp/rebuilt/." "$tmp/eq/"; cp -r "$tmp/rebuilt/." "$tmp/eq_no/"
py "$C/make_info.py" build "$tmp/eq" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --output flint \
  --evidence "$tmp/perf.json" "$tmp/ev_eq.json" -o "$tmp/eq/info.json" 2>/dev/null
py "$C/make_info.py" build "$tmp/eq_no" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --output flint \
  --evidence "$tmp/perf.json" -o "$tmp/eq_no/info.json" 2>/dev/null
py "$C/render_card.py" "$tmp/eq" >/dev/null 2>&1; py "$C/render_card.py" "$tmp/eq_no" >/dev/null 2>&1
py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
i, n = c.load_json(sys.argv[2] + '/info.json'), c.load_json(sys.argv[3] + '/info.json')
p = c.programs_sha256(sys.argv[2]); assert c.validate(i) == [], c.validate(i)
assert c.perf_flags(i, programs=p)['stale'] == {} and c.perf_flags(n, programs=p)['stale'], 'carry-over must clear exactly the stale flags'
r = i['devices']['strix-halo']['remeasure']; assert r['result'] == 'identical' and r['band'] == 0 and r['proof']['url']
t, tn = open(sys.argv[2] + '/README.md').read(), open(sys.argv[3] + '/README.md').read()
assert 'is identical after canonicalization (52/52 default-path stages identical' in t and '\u2020' in tn
assert '\u2020' not in t" "$C" "$tmp/eq" "$tmp/eq_no" \
  && ! py "$C/make_info.py" equivalent --gpu strix-halo --proof "$tmp/proof_no.json" --package "$tmp/rebuilt" --compared-programs "$old_sha" \
       --source-kind local --device none --hrx-loom none -o "$tmp/ev_eq_no.json" 2>/dev/null \
  && echo "OK   equivalent: an identical default path carries the measured sessions (no stale mark, the proof on the card); not equivalent is refused" \
  || { echo "FAIL equivalent: carry-over of measured sessions for an identical default path"; bad=1; }
# a paused card (make_info.py build --from-info --next-steps --status paused): README.md is the same card with a final
# "Next steps" section after everything else, org_status reports paused; without the fields nothing changes
printf '%s\n' '- retry the agent gate on DevLab' '' 'measure `decode_32k` in a devlab-perf job' > "$tmp/next.txt"
mkdir -p "$tmp/paused"; cp -r "$F/pkg/." "$tmp/paused/"
py "$C/make_info.py" build "$tmp/paused" --generator-commit $GEN --from-info "$tmp/failing/info.json" --next-steps "$tmp/next.txt" \
  --status paused -o "$tmp/paused/info.json" 2>/dev/null
py "$C/render_card.py" "$tmp/paused" 2>/dev/null
py "$C/make_info.py" build "$tmp/paused" --generator-commit $GEN --from-info "$tmp/paused/info.json" --next-steps /dev/null \
  --status active -o "$tmp/unpaused.json" 2>/dev/null
printf '\n## Next steps\n\nWork on this model is paused.\n\n- retry the agent gate on DevLab\n- measure `decode_32k` in a devlab-perf job\n' \
  | cat "$tmp/failing/README.md" - | cmp -s - "$tmp/paused/README.md" && cmp -s "$tmp/failing/info.json" "$tmp/unpaused.json" \
  && py -c "import sys; sys.path.insert(0, sys.argv[1]); from org_status import assess
a, b = assess('loom-fun/ggml-org-Flint-loom', sys.argv[2]), assess('loom-fun/ggml-org-Flint-loom', sys.argv[3])
assert a.get('paused') is True and 'paused' not in b and a['failing'] == b['failing']" "$here/../../../../loom-fleet/scripts" \
  "$tmp/paused" "$tmp/failing" \
  && echo "OK   paused: next steps render last, org_status reports paused, and clearing them gives the card back" \
  || { echo "FAIL paused: a paused card's next steps do not render or clear as expected"; bad=1; }
# a document longer than the model's native context (perf.py: the Loom server's HTTP 400, logged in over_context with
# the prompt tokens make_info.py counts) is not applicable: org_status does not ask for it and the card shows n/a. It
# stays required when the refused prompt fits the native context (a package built smaller), when the native context
# is unknown, or once a session measured it.
echo '{"label": "loom", "kind": "loom", "time": "2026-11-07 10:00:00", "nonce": "1.0", "prefill_long": [{"prompt_tokens": 8650, "prefill_tps": 5000.0}, {"prompt_tokens": 17351, "prefill_tps": 4000.0}], "over_context": ["prefill_32000", "decode_tps_32k"], "decode_tps_32k": null}' \
  > "$tmp/oc_loom.jsonl"
py "$C/make_info.py" perf --loom-jsonl "$tmp/oc_loom.jsonl" "${SRC[@]}" -o "$tmp/perf_oc.json" 2>/dev/null
mkdir -p "$tmp/oc" "$tmp/oc_native"; cp -r "$F/pkg/." "$tmp/oc/"; cp -r "$F/pkg/." "$tmp/oc_native/"
py -c "import json, sys
c = json.load(open(sys.argv[1])); c['context_length'] = 32768; json.dump(c, open(sys.argv[1], 'w'))
for n, f in (34937, sys.argv[3]), (30000, sys.argv[4]):
    e = json.load(open(sys.argv[2])); e['performance']['session']['over_context'] = {'prefill_32k': n, 'decode_32k': n}
    json.dump(e, open(f, 'w'))" "$tmp/oc_native/llm_config.json" "$tmp/perf_oc.json" "$tmp/perf_oc_long.json" "$tmp/perf_oc_fits.json"
for e in long fits both; do
  ev="$tmp/perf_oc_long.json"; [ $e = fits ] && ev="$tmp/perf_oc_fits.json"; [ $e = both ] && ev="$ev $tmp/perf.json"
  py "$C/make_info.py" build "$tmp/oc_native" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --output flint \
    --evidence "$tmp/gates.json" $ev -o "$tmp/oc_$e.json" 2>/dev/null
done
py "$C/make_info.py" build "$tmp/oc" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --output flint \
  --evidence "$tmp/gates.json" "$tmp/perf_oc_long.json" -o "$tmp/oc/info.json" 2>/dev/null
cp "$tmp/oc_long.json" "$tmp/oc_native/info.json"; py "$C/render_card.py" "$tmp/oc_native" 2>/dev/null
py -c "import sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]); import card_lib as c
from org_status import assess
long = {'metric:prefill_32k', 'metric:decode_32k'}
miss = assess('loom-fun/ggml-org-Flint-loom', sys.argv[3])['missing']
assert not long & set(miss) and 'metric:prefill_16k' not in miss and 'metric:prefill_1k' in miss, miss
rows = [l for l in open(sys.argv[3] + '/README.md') if l.startswith('| prefill tok/s, 32k document |' + ' n/a |' * 3)]
assert rows and \"longer than the model's native 32768-token context\" in open(sys.argv[3] + '/README.md').read()
assert long <= set(assess('loom-fun/ggml-org-Flint-loom', sys.argv[4])['missing']), 'native context unknown'
facts = c.package_facts(c.load_package(sys.argv[3]))
for f in sys.argv[5:]:   # a refusal within the native context, and a measured value: still required
    assert c.over_context(c.load_json(f), c.native_context(facts['features'])) == set(), f" \
  "$C" "$here/../../../../loom-fleet/scripts" "$tmp/oc_native" "$tmp/oc" "$tmp/oc_fits.json" "$tmp/oc_both.json" \
  && echo "OK   over context: n/a only past the native context; required within it, without it, or once measured" \
  || { echo "FAIL over context: a refused long document is not judged against the native context"; bad=1; }
# c4_steady.py runs that measured nothing (every stream failed: rate -0.0, a negative window) are not samples
printf '%s\n' '{"streams": 4, "window_s": 2.5, "agg_tps": 110.0}' '{"streams": 4, "window_s": -3.1, "agg_tps": -0.0}' 0 112.5 \
  > "$tmp/c4_bad.txt"
got=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); from make_info import c4_samples; print(c4_samples(sys.argv[2]))" "$C" "$tmp/c4_bad.txt" 2>/dev/null)
[ "$got" = "[110.0, 112.5]" ] && echo "OK   c4: invalid c4_steady runs are skipped" || { echo "FAIL c4: $got, expected [110.0, 112.5]"; bad=1; }
# a second llama.cpp backend (make_info.py perf --backend vulkan: a baseline-only DevLab session under
# performance.baselines): validates, renders as one more column and a footnote with its build, archive
# sha256 and the settings it could not run, changes no headline value or guardrail (card_lib.card_metrics/perf_flags),
# the latest Vulkan evidence replaces the earlier one, --from-info carries it over, a run that fetched other programs
# than the package is refused, and the card without it renders as before (the goldens)
dlrows "$F/evidence/verify_llama.jsonl" "$tmp/vk_llama.jsonl" 0.8
VK=(--backend vulkan --baseline-version b12211 --baseline-name llama.cpp --baseline-sha256 aabbccdd00112233445566778899aabbccddeeff00112233445566778899aabb
    --baseline-args "-cram 0 --spec-type draft-dflash -c 65536 -kvu -np 4" --differs "vision projector (--mmproj): not loaded, the workloads are text-only"
    --metrics decode,prefill_1k --source-kind devlab --run 5005 --device none --hrx-loom none --package "$F/pkg")
py "$C/make_info.py" perf --llama-jsonl "$tmp/vk_llama.jsonl" "${VK[@]}" -o "$tmp/vk1.json" 2>/dev/null
py "$C/make_info.py" perf --llama-jsonl "$tmp/dl_llama.jsonl" "${VK[@]}" -o "$tmp/vk2.json" 2>/dev/null
mkdir -p "$tmp/vk"; cp -r "$F/pkg/." "$tmp/vk/"
py "$C/make_info.py" build "$tmp/vk" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --memory-bytes 67000000000 --output flint \
  --report generated --evidence "$tmp/perf.json" "$tmp/gates.json" "$tmp/perf2.json" "$F/evidence/devlab.json" \
  "$F/evidence/roofline.json" "$tmp/vk1.json" -o "$tmp/vk/info.json" 2>/dev/null
py "$C/make_info.py" build "$tmp/vk" --generator-commit $GEN --from-info "$tmp/vk/info.json" --evidence "$tmp/vk2.json" -o "$tmp/vk_new.json" 2>/dev/null
py "$C/make_info.py" build "$tmp/vk" --generator-commit $GEN --from-info "$tmp/vk_new.json" -o "$tmp/vk_same.json" 2>/dev/null
py "$C/render_card.py" "$tmp/vk" 2>/dev/null
py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
base, vk, new = (c.load_json(f) for f in sys.argv[2:5]); p = c.programs_sha256(sys.argv[5])
assert c.validate(vk) == [] and c.validate(new) == [], 'not valid'
bd, vd, nd = (c.normalize(x)['devices']['strix-halo'] for x in (base, vk, new))
b = vd['performance']['baselines']['vulkan']; n = nd['performance']['baselines']['vulkan']
assert b['baseline']['version'] == 'llamacpp-vulkan/b12211' and b['baseline']['sha256'].startswith('aabbcc') and len(b['baseline']['differs']) == 1
assert b['session']['metrics']['decode'] == {'baseline': 56.5, 'baseline_runs': [56.2, 56.8]} and 'loom' not in b['session']['metrics']['decode'], b['session']['metrics']['decode']
assert n['session']['metrics']['decode']['baseline'] != b['session']['metrics']['decode']['baseline'], 'the later Vulkan evidence did not replace the earlier'
assert nd['performance']['baselines'].keys() == {'vulkan'} and 'baselines' not in bd['performance']
assert vd['performance']['sessions'] == bd['performance']['sessions'] and vk['sources'].keys() >= base['sources'].keys()
assert c.perf_flags(vk, programs=p) == c.perf_flags(base, programs=p) and \
    {k: v[0]['loom'] for k, v in c.card_metrics(vk).items()} == {k: v[0]['loom'] for k, v in c.card_metrics(base).items()}" \
  "$C" "$tmp/flint/info.json" "$tmp/vk/info.json" "$tmp/vk_new.json" "$F/pkg" \
  && cmp -s "$tmp/vk_new.json" "$tmp/vk_same.json" \
  && ! grep -q '| llama.cpp Vulkan |' "$tmp/vk/README.md" && grep -q 'Not supported / not measured: llama.cpp Vulkan: vision projector' "$tmp/vk/README.md" \
  && grep -q '^## llama.cpp Vulkan: DevLab Dispatch run 5005' "$tmp/vk/REPORT.md" \
  && echo "OK   vulkan: the backend has provenance in the report without a raw throughput column on the card" \
  || { echo "FAIL vulkan: the second backend's session does not validate, render or leave the card's values alone"; bad=1; }
py "$C/make_info.py" perf --llama-jsonl "$tmp/vk_llama.jsonl" "${VK[@]}" --fetched-programs 0000 -o "$tmp/vk_bad.json" 2>/dev/null \
  && { echo "FAIL vulkan: a run that fetched other programs than the package was accepted"; bad=1; } \
  || echo "OK   vulkan: a run that fetched other programs than the package is refused"
# streams4 drafts when that is faster (methodology rule 4): Loom's c4 is the shipped preset's (its acceptance marks a drafted run); llama.cpp
# is measured with and without its drafting at 4 slots and the faster counts (the slower kept as baseline_alternative; a server that cannot
# draft with 4 slots stays undrafted with the reason); a further backend's --merge-rows session replaces only its rows; a drafted 4-stream
# roofline row counts its session's acceptance at the occupancy depth; the card's 4-stream bullet names each engine's load
printf '%s\n' '{"streams": 4, "window_s": 8, "agg_tps": 190.0, "acceptance": 0.6, "time": "2026-11-08 10:00:00"}' \
  '{"streams": 4, "window_s": 8, "agg_tps": 192.0, "acceptance": 0.62, "time": "2026-11-08 10:00:09"}' '{"session_end": "card"}' > "$tmp/c4d_loom.txt"
printf '%s\n' '{"streams": 4, "window_s": 8, "agg_tps": 100.0}' '{"streams": 4, "window_s": 8, "agg_tps": 102.0}' '{"session_end": "l"}' > "$tmp/c4d_und.txt"
printf '%s\n' '{"streams": 4, "window_s": 8, "agg_tps": 120.0}' '{"streams": 4, "window_s": 8, "agg_tps": 122.0}' '{"session_end": "l"}' > "$tmp/c4d_dr.txt"
S4=(--metrics streams4 --baseline-version b1355 --baseline-args "-ngl 99 -cram 0 -c 65536 -kvu -np 4" "${SRC[@]}" --run 3005)
py "$C/make_info.py" perf --c4-loom "$tmp/c4d_loom.txt" --c4-llama "$tmp/c4d_und.txt" --c4-llama-drafted "$tmp/c4d_dr.txt" "${S4[@]}" -o "$tmp/s4.json" 2>/dev/null
py "$C/make_info.py" perf --c4-loom "$tmp/c4d_loom.txt" --c4-llama "$tmp/c4d_und.txt" --c4-llama-drafted "unsupported:the server refuses -np 4 with drafting" \
  "${S4[@]}" -o "$tmp/s4u.json" 2>/dev/null
py "$C/make_info.py" perf --c4-llama "$tmp/c4d_dr.txt" --c4-llama-drafted "$tmp/c4d_und.txt" --merge-rows --backend vulkan --baseline-version b12211 \
  --baseline-args "-ngl 99 -c 36864 -np 4" --metrics streams4 --date 2026-11-09 --source-kind devlab --run 5006 --device none --hrx-loom none --package "$F/pkg" -o "$tmp/s4vk.json" 2>/dev/null
# Gufo's 4 streams count its faster load too (devlab_perf.sh gufoc4 + gufoc4d in one job, make_info.py perf --backend gufo)
printf '%s\n' '{"streams": 4, "window_s": 8, "agg_tps": 100.0}' '{"streams": 4, "window_s": 8, "agg_tps": 102.0}' '{"streams": 4, "window_s": 8, "agg_tps": 104.0}' '{"session_end": "gufo"}' > "$tmp/c4g_und.txt"
printf '%s\n' '{"streams": 4, "window_s": 8, "agg_tps": 130.0}' '{"streams": 4, "window_s": 8, "agg_tps": 131.0}' '{"streams": 4, "window_s": 8, "agg_tps": 129.0}' '{"session_end": "gufo"}' > "$tmp/c4g_dr.txt"
py "$C/make_info.py" perf --c4-llama "$tmp/c4g_und.txt" --c4-llama-drafted "$tmp/c4g_dr.txt" --backend gufo --baseline-name Gufo --baseline-version "0.40.0 (37f2000)" \
  --baseline-model unsloth/Q-GGUF/q.gguf --baseline-label "Gufo (UD-Q4_K_XL)" --differs "drafting: Gufo's built-in MTP head" --metrics streams4 \
  --date 2026-11-09 --source-kind devlab --run 5007 --device none --hrx-loom none --package "$F/pkg" -o "$tmp/s4gf.json" 2>/dev/null
py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
g = c.load_json(sys.argv[2])['performance']['session']['metrics']['streams4']
assert (g['baseline'], g['baseline_drafting'], g['baseline_runs']) == (130.0, 'drafted', [130.0, 131.0, 129.0]), g
assert g['baseline_alternative'] == {'drafting': 'undrafted', 'baseline': 102.0, 'baseline_runs': [100.0, 102.0, 104.0]}, g" "$C" "$tmp/s4gf.json" \
  && echo "OK   streams4: Gufo's 4-stream row is its faster load, the slower kept as the alternative" \
  || { echo "FAIL streams4: Gufo's drafted and undrafted 4-stream loads"; bad=1; }
py "$C/make_info.py" build "$tmp/vk" --generator-commit $GEN --from-info "$tmp/vk/info.json" --evidence "$tmp/s4.json" "$tmp/s4vk.json" -o "$tmp/vk/info.json" 2>/dev/null
# a Gufo row re-measured in a later job (--merge-rows) names its own job on the Gufo source line, as a llama.cpp backend's does
cp -r "$tmp/vk" "$tmp/gf"
py "$C/make_info.py" perf --c4-llama "$tmp/c4g_dr.txt" --c4-llama-drafted "$tmp/c4g_und.txt" --backend gufo --merge-rows --baseline-name Gufo \
  --baseline-version "0.40.0 (37f2000)" --baseline-model unsloth/Q-GGUF/q.gguf --baseline-label "Gufo (UD-Q4_K_XL)" --metrics streams4 \
  --date 2026-11-10 --source-kind devlab --run 5008 --device none --hrx-loom none --package "$F/pkg" -o "$tmp/s4gf2.json" 2>/dev/null
py "$C/make_info.py" build "$tmp/gf" --generator-commit $GEN --from-info "$tmp/gf/info.json" --evidence "$tmp/s4gf.json" -o "$tmp/gf/info.json" 2>/dev/null \
  && py "$C/make_info.py" build "$tmp/gf" --generator-commit $GEN --from-info "$tmp/gf/info.json" --evidence "$tmp/s4gf2.json" -o "$tmp/gf/info.json" 2>/dev/null \
  && py "$C/render_card.py" "$tmp/gf" >/dev/null 2>&1 \
  && grep -q '^- Gufo (UD-Q4_K_XL): Gufo .*measured 2026-11-09; source: DevLab Dispatch run 5007.*; streams4 measured 2026-11-10; source: DevLab Dispatch run 5008' "$tmp/gf/README.md" \
  && echo "OK   streams4: a merged Gufo row names its own job" \
  || { echo "FAIL streams4: a Gufo row re-measured in a later job does not name its job"; bad=1; }
py "$C/render_card.py" "$tmp/vk" 2>/dev/null
py -c "import sys, types; sys.path.insert(0, sys.argv[1]); import card_lib as c, make_info as mi
ev, evu, vk = (c.load_json(f) for f in sys.argv[2:5])
m = ev['performance']['session']['metrics']['streams4']
assert (m['loom'], m['acceptance'], m['baseline'], m['baseline_drafting'], m['baseline_runs']) == (191.0, 0.61, 121.0, 'drafted', [120.0, 122.0]), m
assert m['baseline_alternative'] == {'drafting': 'undrafted', 'baseline': 101.0, 'baseline_runs': [100.0, 102.0]}, m
u = evu['performance']['session']['metrics']['streams4']
assert (u['baseline'], u['baseline_drafting'], u['baseline_alternative']) == (101.0, 'undrafted', {'drafting': 'drafted', 'baseline': None, 'reason': 'the server refuses -np 4 with drafting'}), u
assert c.validate(vk) == [], c.validate(vk)
v = c.normalize(vk)['devices']['strix-halo']['performance']['baselines']['vulkan']['session']
assert v['metrics']['decode']['baseline'] == 56.5 and 'baseline_from' not in v['metrics']['decode'], 'a merged session lost its other rows'
assert (v['metrics']['streams4']['baseline'], v['metrics']['streams4']['baseline_drafting']) == (121.0, 'undrafted'), v['metrics']['streams4']
assert v['metrics']['streams4']['baseline_from']['source'] in vk['sources'], v['metrics']['streams4']
assert mi.streams4_depth({'resolved': {'choices': {'draft.gate.occ_depth': {'value': 1}}}}, ('mtp', 3)) == 1 and mi.streams4_depth({}, ('mtp', 3)) == 3
R = types.SimpleNamespace(ceilings=lambda *a: {'decode_tps': 100.0, 'c4_steady': 300.0, 'c4_steady_shared': 400.0},
                          efficiency=lambda *a, **k: 0.5, drafted_row_ceiling=lambda m, rk, d, acc, bw: 1000.0 * (1 + acc * d), DEVICES={}, DEVICE='stub')
facts = {'spec': ('mtp', 3), 'kind': 'chat', 'features': {'context': {'value': {'native': 32768}}}}
mi.ROOFLINE_METRIC, keep = {'decode': 'decode_tps', 'streams4': 'c4_steady'}, mi.ROOFLINE_METRIC
r = mi.roofline_block(facts, {}, 0.5, R, 1, 1, {}, 'x', {'streams4': 0.6}, compute=None, c4_depth=1)['metrics']['streams4']
mi.ROOFLINE_METRIC = keep
assert (r['ceiling'], r['tokens_per_pass'], r['depth'], r['single_pass'], r['acceptance_from'], r.get('basis')) == (640.0, 1.6, 1, 400.0, 'session', 'shared-experts'), r
R.ceilings = lambda *a: {'decode_tps': 100.0, 'c4_steady': 300.0}   # a dense model: never below the undrafted bound x tokens per pass
mi.ROOFLINE_METRIC = {'decode': 'decode_tps', 'streams4': 'c4_steady'}
r = mi.roofline_block(facts, {}, 0.5, R, 1, 1, {}, 'x', {'streams4': 0.6}, compute=None, c4_depth=1)['metrics']['streams4']
mi.ROOFLINE_METRIC = keep
assert (r['ceiling'], r['single_pass'], 'basis' in r) == (1600.0, 300.0, False), r
assert (m['loom_load'], m['loom_drafted']) == ('preset', True), m   # a run with acceptance can only be the preset's drafting load
import os, tempfile
t = tempfile.mkdtemp()
import json
und = os.path.join(t, 'und.txt'); open(und, 'w').write(json.dumps({'agg_tps': 150.0, 'per_stream_events': [9, 9], 'per_stream_tokens': [9, 9]}) + chr(10))
old = os.path.join(t, 'old.txt'); open(old, 'w').write(json.dumps({'agg_tps': 150.0}) + chr(10))
assert (mi.c4_drafted(sys.argv[6]), mi.c4_drafted(und), mi.c4_drafted(old)) == (True, False, None)
assert mi.gate_finding(sys.argv[6], und, 0.04) is None and 'slower 4-stream load' in mi.gate_finding(old.replace('old', 'und'), sys.argv[6], 0.04)
md = open(sys.argv[5]).read()
assert '4 parallel requests, aggregate tokens per second. Loom serves its shipped preset; its drafting gate decides: it drafted there (acceptance 61 %)' in md, 'Loom 4-stream load'
assert 'llama.cpp ROCm drafted, the faster of its two loads on 4 slots (the undrafted one: 101.0 tok/s)' in md, 'llama.cpp ROCm 4-stream load'
assert 'streams4 measured 2026-11-09; source: DevLab Dispatch run 5006' in md, 'the merged Vulkan row names its job'" \
  "$C" "$tmp/s4.json" "$tmp/s4u.json" "$tmp/vk/info.json" "$tmp/vk/README.md" "$tmp/c4d_loom.txt" \
  && echo "OK   streams4: each engine drafts when faster (Loom's preset, llama.cpp's faster load), merged backend rows, drafted 4-stream ceiling" \
  || { echo "FAIL streams4: the faster-load rule, the merged backend row or the drafted 4-stream ceiling"; bad=1; }
# ---- two GPUs (loom-card/3): Strix Halo (gfx1151) and the AMD Radeon AI PRO R9700 (gfx1201, 32 GB). The R9700 fixture
# (test/r9700) is a Qwen3-0.6B package with MADE-UP R9700 numbers: a test fixture, not a measurement; only its roofline is
# computed (roofline.py --device radeon-r9700s).
R=$here/r9700
RSRC=(--package "$R/pkg" --source-kind devlab --run 9000001 --url https://github.com/loom-fun/loom-skills/actions/runs/9000001
      --device "$R/evidence/device.json" --hrx-loom "$R/evidence/hrx_loom.json" --gpu radeon-r9700)
ROCM=(--baseline-version b1374 --baseline-args "-ngl 99 -cram 0 -c 65536 -kvu -np 4")
VKA=(--backend vulkan --baseline-version b12211 --baseline-sha256 aabbccdd00112233445566778899aabbccddeeff00112233445566778899aabb
     --baseline-args "-ngl 99 -cram 0 -c 65536 -kvu -np 4")
SUB=decode,decode_2k,prefill_1k,prefill_2k,prefill_8k,prefill_16k,streams4   # a session that could not run the 32k documents
py "$C/make_info.py" gates "$R/evidence/gates.json" "${RSRC[@]}" -o "$tmp/r_gates.json" 2>/dev/null
py "$C/make_info.py" perf --loom-jsonl "$R/evidence/loom.jsonl" --llama-jsonl "$R/evidence/llama.jsonl" --c4-loom "$R/evidence/c4_loom_runs.txt" \
  --c4-llama "$R/evidence/c4_llama_runs.txt" "${ROCM[@]}" "${RSRC[@]}" -o "$tmp/r_perf.json" 2>/dev/null
py "$C/make_info.py" perf --llama-jsonl "$R/evidence/llama_vulkan.jsonl" --c4-llama "$R/evidence/c4_llama_vulkan_runs.txt" "${VKA[@]}" "${RSRC[@]}" \
  -o "$tmp/r_vk.json" 2>/dev/null
py "$C/make_info.py" perf --loom-jsonl "$R/evidence/loom.jsonl" --llama-jsonl "$R/evidence/llama.jsonl" --c4-loom "$R/evidence/c4_loom_runs.txt" \
  --c4-llama "$R/evidence/c4_llama_runs.txt" "${ROCM[@]}" --metrics $SUB "${RSRC[@]}" -o "$tmp/r_perf_sub.json" 2>/dev/null
py "$C/make_info.py" perf --llama-jsonl "$R/evidence/llama_vulkan.jsonl" --c4-llama "$R/evidence/c4_llama_vulkan_runs.txt" "${VKA[@]}" --metrics $SUB \
  "${RSRC[@]}" -o "$tmp/r_vk_sub.json" 2>/dev/null
py -c "import json, sys; e = json.load(open(sys.argv[1])); e['performance']['session']['over_context'] = {'prefill_32k': 31420, 'decode_32k': 31420}
json.dump(e, open(sys.argv[1], 'w'))" "$tmp/r_perf_sub.json"   # perf.py: the server refused the 32k documents (HTTP 400)
# the existing Strix Halo card of this model (a loom-card/2 info.json, the real loom-fun numbers), its programs the fixture's
RSHA=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c; print(c.programs_sha256(sys.argv[2]))" "$C" "$R/pkg")
sed "s/f9325ef2fd831f13958945c00c61300296a0f2189307734198c299bafbd40416/$RSHA/g; s/d91ff13a6b13e6eb5c51807da3a99c6443e4a02f54bb73eed8ea86195a2c307c/$RSHA/g; s/fcdc910801f92377c703811a3710899955739623fbba76d58ad3bced8ec06aae/$RSHA/g; s/bfb43417dd7be1529c08e4aa650611461f9d90df1040fbaae8d8c20c24a0cea2/$RSHA/g" \
  "$R/strix_info.json" > "$tmp/r_strix_info.json"
R3=(--generator-commit $GEN --report generated)
# two GPUs: the Strix Halo card as it was (--from-info: a loom-card/2 file is its strix-halo entry) plus the R9700 evidence
mkdir -p "$tmp/r9700_two"; cp -r "$R/pkg/." "$tmp/r9700_two/"
py "$C/make_info.py" build "$tmp/r9700_two" --from-info "$tmp/r_strix_info.json" "${R3[@]}" --org loom-fun-staging --gpus strix-halo,radeon-r9700 \
  --fit "$R/fit_native.json" --evidence "$tmp/r_gates.json" "$tmp/r_perf.json" "$tmp/r_vk.json" "$R/evidence/roofline.json" -o "$tmp/r9700_two/info.json" 2>/dev/null
# the package does not fit the R9700: Strix Halo only, with one line saying so
mkdir -p "$tmp/r9700_none"; cp -r "$R/pkg/." "$tmp/r9700_none/"
py "$C/make_info.py" build "$tmp/r9700_none" --from-info "$tmp/r_strix_info.json" "${R3[@]}" --gpus strix-halo,radeon-r9700 \
  --fit "$R/fit_none.json" -o "$tmp/r9700_none/info.json" 2>/dev/null
# a staging card: R9700 results only (Strix Halo not yet re-measured), a context the R9700's 32 GB cannot hold
mkdir -p "$tmp/r9700_staging"; cp -r "$R/pkg/." "$tmp/r9700_staging/"
py "$C/make_info.py" build "$tmp/r9700_staging" --repo loom-fun/unsloth-Qwen3-0.6B-loom --org loom-fun-staging "${R3[@]}" --memory-bytes 17000000000 \
  --gpus strix-halo,radeon-r9700 --fit "$R/fit_reduced.json" --evidence "$tmp/r_gates.json" "$tmp/r_perf_sub.json" "$tmp/r_vk_sub.json" \
  "$R/evidence/roofline_reduced.json" -o "$tmp/r9700_staging/info.json" 2>/dev/null
# the same staging card, its package with a second preset for the R9700 (build.py --prefill-r9700: larger prefill chunk, same programs):
# the R9700 Quick start fetches that preset, the Strix Halo one the default
rm -rf "$tmp/r9700_preset"; cp -r "$tmp/r9700_staging" "$tmp/r9700_preset"
py -c "import json, sys; m = json.load(open(sys.argv[1])); p = m['presets']; f = next(iter(p))
p[f + '-r9700'] = json.loads(json.dumps(p[f])); p[f + '-r9700']['execution']['prefill_capacity'] = 4096
json.dump(m, open(sys.argv[1], 'w'), indent=1)" "$tmp/r9700_preset/model.json"
# a package that needs other serving settings on the R9700 (fit row "r9700_execution"): make_info.py build --fit writes the
# `<first>-r9700` preset into its model.json (default preset, programs and lock untouched), served context included; the card's R9700
# Quick start fetches it and says what it sets
mkdir -p "$tmp/r9700_exec"; cp -r "$R/pkg/." "$tmp/r9700_exec/"
py "$C/make_info.py" build "$tmp/r9700_exec" --repo loom-fun/unsloth-Qwen3-0.6B-loom --org loom-fun-staging "${R3[@]}" --memory-bytes 17000000000 \
  --gpus strix-halo,radeon-r9700 --fit "$R/fit_preset.json" --evidence "$tmp/r_gates.json" "$tmp/r_perf_sub.json" "$tmp/r_vk_sub.json" \
  "$R/evidence/roofline_reduced.json" -o "$tmp/r9700_exec/info.json" 2>/dev/null
py -c "import json, sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
d = sys.argv[2]; m = c.load_json(d + '/model.json'); old = c.load_json(sys.argv[3] + '/model.json')
assert c.validate(c.load_json(d + '/info.json')) == []
assert list(m['presets']) == ['chat', 'chat-r9700'], list(m['presets'])
assert m['presets']['chat'] == old['presets']['chat'], 'the default preset (Strix Halo) changed'
assert {k: v for k, v in m.items() if k != 'presets'} == {k: v for k, v in old.items() if k != 'presets'}
ex = m['presets']['chat-r9700']['execution']
assert ex['prefill_capacity'] == 2048 and ex['rows'] == 2 and ex['context_capacity'] == ex['pool_capacity'] == 20480, ex
assert {k: v for k, v in ex.items() if k not in ('prefill_capacity', 'rows', 'context_capacity', 'pool_capacity')} == {k: v for k, v in old['presets']['chat']['execution'].items() if k not in ('prefill_capacity', 'rows', 'context_capacity', 'pool_capacity')}
assert c.with_gpu_preset(m, ex) == m   # idempotent" "$C" "$tmp/r9700_exec" "$R/pkg" \
  && echo "OK   r9700 preset: the fit row's r9700_execution adds the chat-r9700 preset (Strix preset and programs untouched), served context included" \
  || { echo "FAIL r9700 preset: the fit-row preset is wrong"; bad=1; }
# a row without the block whose native context fits leaves model.json as it is (a reduced served context gets a preset: fixed backing)
mkdir -p "$tmp/r9700_noexec"; cp -r "$R/pkg/." "$tmp/r9700_noexec/"
py "$C/make_info.py" build "$tmp/r9700_noexec" --repo loom-fun/unsloth-Qwen3-0.6B-loom --org loom-fun-staging "${R3[@]}" --memory-bytes 17000000000 \
  --gpus strix-halo,radeon-r9700 --fit "$R/fit_native.json" -o "$tmp/r9700_noexec/info.json" 2>/dev/null
cmp -s "$tmp/r9700_noexec/model.json" "$R/pkg/model.json" && echo "OK   r9700 preset: a fit row without r9700_execution at native context leaves model.json alone" || { echo "FAIL r9700 preset: model.json changed without a block"; bad=1; }
# ---- four GPUs (fleet/devices data files, fixture): Strix Halo and the R9700 as in r9700_exec, the gfx1201 16 GB class (no DevLab runner; shares the
# R9700's section; its preset chat-16gb is the R9700's with context_capacity = its max context) and gfx1150 (no DevLab runner, a named machine:
# its own performance section, its preset only because its entry overrides prefill_capacity). The fixture's numbers are made up.
DV=$here/devices
MSRC=(--package "$R/pkg" --source-kind machine --device "$DV/machine.json" --hrx-loom "$R/evidence/hrx_loom.json" --gpu gfx1150)
py "$C/make_info.py" perf --loom-jsonl "$R/evidence/loom.jsonl" --llama-jsonl "$R/evidence/llama.jsonl" --c4-loom "$R/evidence/c4_loom_runs.txt" \
  --c4-llama "$R/evidence/c4_llama_runs.txt" "${ROCM[@]}" --metrics $SUB "${MSRC[@]}" -o "$tmp/m_perf.json" 2>/dev/null
py "$C/make_info.py" gates "$R/evidence/gates.json" "${MSRC[@]}" -o "$tmp/m_gates.json" 2>/dev/null
mkdir -p "$tmp/dev4"
py -c "import json, sys
for n in ('gfx1201-16gb', 'gfx1150'):
    d = json.load(open(sys.argv[1] + '/' + n + '.json'))
    if n == 'gfx1150':   # the named machine's session and gates ride in the entry
        d['models']['unsloth-Qwen3-0.6B-loom']['evidence'] = [json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))]
    json.dump(d, open(sys.argv[4] + '/' + n + '.json', 'w'), indent=1)" "$DV" "$tmp/m_perf.json" "$tmp/m_gates.json" "$tmp/dev4"
py "$C/make_info.py" devices "$tmp/dev4" > "$tmp/dev4.txt" 2>&1 \
  && grep -q "gfx1150: 1 models, 1 fit, 1 with evidence" "$tmp/dev4.txt" && grep -q "gfx1201-16gb: 2 models, 1 fit, 0 with evidence, shares the radeon-r9700 section" "$tmp/dev4.txt" \
  && echo "OK   devices: the data files validate and summarize" || { echo "FAIL devices: $(cat "$tmp/dev4.txt")"; bad=1; }
mkdir -p "$tmp/gpus4"; cp -r "$R/pkg/." "$tmp/gpus4/"
py "$C/make_info.py" build "$tmp/gpus4" --repo loom-fun/unsloth-Qwen3-0.6B-loom --org loom-fun-staging "${R3[@]}" --memory-bytes 17000000000 \
  --device-results "$tmp/dev4" --gpus strix-halo,radeon-r9700 --fit "$R/fit_preset.json" --evidence "$tmp/r_gates.json" "$tmp/r_perf_sub.json" "$tmp/r_vk_sub.json" \
  "$R/evidence/roofline_reduced.json" -o "$tmp/gpus4/info.json" 2>/dev/null
py -c "import json, sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
d = sys.argv[2]; m = c.load_json(d + '/model.json'); old = c.load_json(sys.argv[3] + '/model.json'); i = c.load_json(d + '/info.json')
assert c.validate(i) == [], c.validate(i)
assert list(m['presets']) == ['chat', 'chat-r9700', 'chat-gfx1150', 'chat-16gb'], list(m['presets'])
assert m['presets']['chat'] == old['presets']['chat'] and {k: v for k, v in m.items() if k != 'presets'} == {k: v for k, v in old.items() if k != 'presets'}
x, g, r = (m['presets'][n]['execution'] for n in ('chat-16gb', 'chat-gfx1150', 'chat-r9700'))
assert x == dict(r, context_capacity=18432, pool_capacity=18432), (x, r)   # the R9700 preset, context_capacity = the 16 GB class's max context (a v0.1 pool_capacity follows it)
assert g == dict(old['presets']['chat']['execution'], prefill_capacity=512, context_capacity=16384, pool_capacity=16384), g
assert sorted(i['devices']) == sorted(['strix-halo', 'radeon-r9700', 'gfx1201-16gb', 'gfx1150']), list(i['devices'])
dv = i['devices']
qs = dv['gfx1201-16gb'].pop('quick_start'); assert qs['preset'] == 'chat-16gb' and qs['args'] == dv['gfx1201-16gb']['serve_args'], qs
assert dv['gfx1201-16gb'] == {'state': 'not_measured', 'serve_args': ['--memory_bytes=15000000000', '--state_slab_bytes=4mib', '--weight_slab_bytes=64mib', '--parameter_mode=preload'], 'memory_bytes': 15000000000,
                                 'served_context': 18432, 'shares_section_with': 'radeon-r9700'}, dv['gfx1201-16gb']
assert dv['gfx1150']['served_context'] == 16384 and dv['gfx1150']['serve_args'] == [] and c.has_results(dv['gfx1150']) and dv['gfx1150']['gates']
assert {s['kind'] for s in i['sources'].values() if s['device'] and 'gfx1150' in (s['device'].get('gpu') or '')} == {'machine'}
assert all(c.serves(i, g) for g in dv)
assert c.with_device_preset(m, 'gfx1201-16gb', {'context_capacity': 18432}, 'chat-r9700') == m   # idempotent" "$C" "$tmp/gpus4" "$R/pkg" \
  && echo "OK   gpus4: build adds the gfx1201 16 GB class and gfx1150 entries, their presets (R9700-based, default untouched) and the machine evidence" \
  || { echo "FAIL gpus4: four-GPU info.json or presets are wrong"; bad=1; }
# a hrx-loom 0.2.0 PyPI pin (llm_config.json "sdk": {"hrx_loom": "0.2.0", "source": "pypi"}): every GPU's block installs `hrx-loom[hf]==0.2.0` from PyPI (no
# wheel URL, no pre-release note), fetches `huggingface:REPO:PRESET` and serves the package directory
mkdir -p "$tmp/gpus4_pypi"; cp -r "$tmp/gpus4/." "$tmp/gpus4_pypi/"
py -c "import json, sys; p = sys.argv[1] + '/llm_config.json'; c = json.load(open(p)); c['sdk'] = {'hrx_loom': '0.2.0', 'source': 'pypi'}; json.dump(c, open(p, 'w'), indent=1)" "$tmp/gpus4_pypi"
py "$C/render_card.py" "$tmp/gpus4_pypi" 2>/dev/null
py -c "import sys; r = open(sys.argv[1] + '/README.md').read()
assert r.count('pipx install \"hrx-loom[hf]==0.2.0\"') == 4 and r.count('<details>') == 4 == r.count('</details>'), r
assert 'pre-release' not in r and 'releases/download' not in r and 'loom-fetch huggingface:loom-fun-staging/unsloth-Qwen3-0.6B-loom:chat-16gb --materialize=copy' in r
assert \"loom-serve --model=Qwen3-0.6B '--device=amdgpu://?completion_spin_ns=4294967295' --memory_bytes=15000000000 --state_slab_bytes=4mib\" in r and '/model.json' not in r.split('## Performance')[0].split('loom-serve')[1]" "$tmp/gpus4_pypi" \
  && echo "OK   gpus4: a PyPI 0.2.0 pin installs hrx-loom[hf]==0.2.0 in every GPU's block, no pre-release note" \
  || { echo "FAIL gpus4: PyPI 0.2.0 Quick start"; bad=1; }
# the data file is the only source of a device's data: rebuilding the card from itself (--from-info) with the same files doubles nothing
mkdir -p "$tmp/gpus4b"; cp -r "$tmp/gpus4/." "$tmp/gpus4b/"
py "$C/make_info.py" build "$tmp/gpus4b" --from-info "$tmp/gpus4/info.json" --generator-commit $GEN --device-results "$tmp/dev4" --report generated -o "$tmp/gpus4b/info.json" 2>/dev/null
cmp -s "$tmp/gpus4/info.json" "$tmp/gpus4b/info.json" && echo "OK   gpus4: --from-info with the same device files regenerates the same info.json" \
  || { echo "FAIL gpus4: --from-info changed info.json"; diff "$tmp/gpus4/info.json" "$tmp/gpus4b/info.json" | head; bad=1; }
for n in r9700_two r9700_none r9700_staging r9700_preset r9700_exec gpus4; do
  py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
assert c.validate(c.load_json(sys.argv[2])) == [], c.validate(c.load_json(sys.argv[2]))" "$C" "$tmp/$n/info.json" \
    || { echo "FAIL $n: info.json is not valid"; bad=1; }
done
py -c "import json, sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
two, none, stg = (json.load(open(f'{d}/info.json')) for d in sys.argv[2:5])
assert two['schema'] == 'loom-card/3' and two['repo'] == 'loom-fun-staging/unsloth-Qwen3-0.6B-loom'
assert sorted(two['devices']) == ['radeon-r9700', 'strix-halo'] and all(c.has_results(d) for d in two['devices'].values())
old = c.normalize(json.load(open(sys.argv[5])))['devices']['strix-halo']
assert two['devices']['strix-halo']['gates'] == old['gates'] and two['devices']['strix-halo']['performance'] == old['performance'], 'strix entry changed'
assert two['devices']['radeon-r9700']['roofline']['device']['name'].startswith('AMD Radeon AI PRO R9700S'), 'roofline device'
assert 'memory_bytes' not in two['devices']['radeon-r9700'] and 'served_context' not in two['devices']['radeon-r9700']
assert none['devices']['radeon-r9700'] == {'state': 'unsupported', 'required_bytes': 82400000000} and c.has_results(none['devices']['strix-halo'])
assert {k: v for k, v in stg['devices']['strix-halo'].items() if k != 'quick_start'} == {'state': 'not_measured'}, stg['devices']['strix-halo']
r = stg['devices']['radeon-r9700']
assert r['memory_bytes'] == 34000000000 and r['served_context'] == 20480 and r['performance']['sessions'][0]['over_context'], r.keys()
assert set(r['gates']) >= {'golden', 'agent'} and 'performance' in r and 'roofline' in r" \
  "$C" "$tmp/r9700_two" "$tmp/r9700_none" "$tmp/r9700_staging" "$tmp/r_strix_info.json" \
  && echo "OK   r9700: the strix-halo entry is the loom-card/2 card unchanged; R9700 evidence, state and served context are recorded per GPU" \
  || { echo "FAIL r9700: two-GPU info.json is wrong"; bad=1; }
# loom-card/2 reads as one GPU: the old cards render as before (the schema string of the Versions line moved; the Strix Quick start serves --pool_backing=fixed)
for n in flint d1; do
  mkdir -p "$tmp/legacy_$n"; cp -r "$F/pkg/." "$tmp/legacy_$n/" 2>/dev/null; [ $n = d1 ] && { rm -rf "$tmp/legacy_$n"; mkdir -p "$tmp/legacy_$n"; cp -r "$tmp/d1/." "$tmp/legacy_$n/"; }
  cp "$here/legacy/$n/info.json" "$tmp/legacy_$n/info.json"
  [ $n = d1 ] && cp "$here/legacy/d1/REPORT.md" "$tmp/legacy_$n/REPORT.md"
  py "$C/render_card.py" "$tmp/legacy_$n" 2>/dev/null
  for f in README.md REPORT.md; do
    if [ "${UPDATE:-0}" = 1 ]; then
      sed 's#card schema `loom-card/3`#card schema `loom-card/2`#; s#(schema `loom-card/3`)#(schema `loom-card/2`)#' "$tmp/legacy_$n/$f" > "$here/legacy/$n/$f"
    fi
    sed 's#card schema `loom-card/2`#card schema `loom-card/3`#; s#(schema `loom-card/2`)#(schema `loom-card/3`)#' "$here/legacy/$n/$f" > "$tmp/legacy_$n.$f"
    cmp -s "$tmp/legacy_$n.$f" "$tmp/legacy_$n/$f" && echo "OK   legacy $n/$f: a loom-card/2 card renders as it did (schema string aside)" \
      || { echo "FAIL legacy $n/$f: a loom-card/2 card renders differently"; diff "$tmp/legacy_$n.$f" "$tmp/legacy_$n/$f" | head -20; bad=1; }
  done
done
# the publish target is a parameter: the same repo names under another org (staging: --org loom-fun-staging), loom-fun by default;
# a card whose repo is not the target (its Quick start fetches from it) is refused; --dry-run needs no token and no network
got=$(py "$C/publish_package.py" upload "$tmp/r9700_two" --repo loom-fun/unsloth-Qwen3-0.6B-loom --org loom-fun-staging --dry-run 2>&1 | head -1)
case "$got" in "dry run: would upload "*"to https://huggingface.co/loom-fun-staging/unsloth-Qwen3-0.6B-loom"*) echo "OK   publish: --org sends the same repo name to another org";;
  *) echo "FAIL publish: --org loom-fun-staging: $got"; bad=1;; esac
py "$C/publish_package.py" upload "$tmp/r9700_two" --repo loom-fun/unsloth-Qwen3-0.6B-loom --dry-run >/dev/null 2>&1 \
  && { echo "FAIL publish: a staging card was accepted for the default org (loom-fun)"; bad=1; } \
  || echo "OK   publish: a card of another repo than the target is refused (default org loom-fun)"
py "$C/publish_package.py" upload "$tmp/r9700_none" --repo unsloth-Qwen3-0.6B-loom --dry-run 2>&1 | grep -q "huggingface.co/loom-fun/unsloth-Qwen3-0.6B-loom" \
  && echo "OK   publish: the default org is loom-fun (a bare NAME works)" || { echo "FAIL publish: default org"; bad=1; }
# the GPU an evidence file belongs to: its "gpu", else the one its source's device names, else strix-halo
got=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
print(c.gpu_from_device({'cpu': 'AMD RYZEN AI MAX+ 395 w/ Radeon 8060S', 'gpu': 'AMD Radeon 8060S Graphics'}),
      c.gpu_from_device({'cpu': 'AMD EPYC', 'gpu': 'AMD Radeon AI PRO R9700S'}), c.gpu_from_device({'cpu': 'AMD Strix Halo (DevLab Dispatch runner X2)', 'os': 'Linux'}),
      c.gpu_from_device(None), c.served_context(396705472, 1.5e6, 34000000000))" "$C")
[ "$got" = "strix-halo radeon-r9700 strix-halo None 20480" ] && echo "OK   gpu detection and served context" || { echo "FAIL gpu detection: $got"; bad=1; }
# the ratchet: a confirming re-run out of margin only by a row FASTER than the card in both runs (prefill_8k +3.1 / +3.4 %) is accepted;
# the card keeps every published value except that row (the mean of the two runs' medians), llama.cpp and speedups follow, the
# re-measure line names the row; a row slower beyond its band in both runs, or a missing first run, is refused
RT=$here/ratchet; FSHA=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c; print(c.programs_sha256(sys.argv[2]))" "$C" "$tmp/flint")
RM=(--package "$tmp/flint" --compared-programs "$FSHA" --fetched-programs "$FSHA" --date 2026-11-14 --url https://example.invalid/run/3011 --device none --hrx-loom none --source-kind devlab --run 3011)
py "$C/make_info.py" remeasure --cmp "$RT/cmp2.json" --first-cmp "$RT/cmp1.json" --first-run 3010 --first-url https://example.invalid/run/3010 "${RM[@]}" -o "$tmp/ratchet_ev.json" 2>/dev/null \
  && echo "OK   ratchet: rows faster than the card in both runs are accepted" || { echo "FAIL ratchet: improved row refused"; bad=1; }
py "$C/make_info.py" remeasure --cmp "$RT/cmp2.json" "${RM[@]}" -o "$tmp/ratchet_ev0.json" 2>/dev/null \
  && { echo "FAIL ratchet: accepted without the first run"; bad=1; } || echo "OK   ratchet: out_of_margin without --first-cmp is refused"
for v in cmp1 cmp2; do py -c "import json, sys; x = json.load(open(sys.argv[1])); m = x['metrics']['prefill_8k']; m['ratio'] = 0.95; m['new'] = round(m['old'] * 0.95, 1); m['status'] = 'OUT'
json.dump(x, open(sys.argv[2], 'w'))" "$RT/$v.json" "$tmp/slow_$v.json"; done
py "$C/make_info.py" remeasure --cmp "$tmp/slow_cmp2.json" --first-cmp "$tmp/slow_cmp1.json" --first-run 3010 --first-url https://example.invalid/run/3010 "${RM[@]}" -o "$tmp/ratchet_ev1.json" 2>/dev/null \
  && { echo "FAIL ratchet: a slower row accepted"; bad=1; } || echo "OK   ratchet: a row slower than its band in both runs is refused"
mkdir -p "$tmp/ratchet"; cp -r "$tmp/flint/." "$tmp/ratchet/"
py "$C/make_info.py" build "$tmp/ratchet" --generator-commit $GEN --from-info "$tmp/flint/info.json" --evidence "$tmp/ratchet_ev.json" -o "$tmp/ratchet/info.json" 2>/dev/null
py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
a, b = (c.single(c.load_json(f)) for f in sys.argv[2:4]); assert c.validate(c.load_json(sys.argv[3])) == []
ma, mb = ({k: m for k, (m, _) in c.card_metrics(i).items()} for i in (a, b))
assert [k for k in ma if ma[k] != mb[k]] == ['prefill_8k'], [k for k in ma if ma[k] != mb[k]]
assert mb['prefill_8k']['loom'] == round((1424.7 * 1.031 + 1424.7 * 1.034) / 2, 1) and mb['prefill_8k']['baseline'] == ma['prefill_8k']['baseline']
assert b['remeasure']['improved']['prefill_8k']['published'] == 1424.7" "$C" "$tmp/flint/info.json" "$tmp/ratchet/info.json" \
  && echo "OK   ratchet: only the improved row's Loom value changed (mean of the two runs), llama.cpp kept" || { echo "FAIL ratchet: card values"; bad=1; }
# hrx-loom 0.2.0rc1 packages (llm_config.json "sdk": a release pin): the Quick start installs the release wheel by URL (sha256 checked),
# fetches `huggingface:REPO[:PRESET]`, serves the directory; sdk02: one preset, sdk02_presets: Strix Halo and R9700 presets
SDK02='{"hrx_loom": "0.2.0rc1", "source": "release", "branch": "v0.2.0rc1", "hrx_system_sha": "0123456789abcdef0123456789abcdef01234567", "wheel_sha256": "869ba98dea2fef8355aa190f962241cf62b067b7f5788b5d59b55cebd30658cd"}'
for pair in r9700_none:sdk02 r9700_preset:sdk02_presets; do
  rm -rf "$tmp/${pair#*:}"; cp -r "$tmp/${pair%:*}" "$tmp/${pair#*:}"
  py -c "import json, sys; p = sys.argv[1] + '/llm_config.json'; c = json.load(open(p)); c['sdk'] = json.loads(sys.argv[2])
json.dump(c, open(p, 'w'), indent=1)" "$tmp/${pair#*:}" "$SDK02"
done
# a SDK 0.2 package's R9700 preset carries no pool_capacity (context_capacity and memory_bytes size the pool); a v0.1 preset's is clamped
py -c "import json, sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
m = c.load_json(sys.argv[2] + '/model.json'); ex = {k: v for k, v in m['presets']['chat']['execution'].items() if k != 'pool_capacity'}
m['presets']['chat']['execution'] = ex
alt = c.with_gpu_preset(m, c.gpu_preset_execution({'r9700_execution': {'prefill_capacity': 2048}}, 20480))['presets']['chat-r9700']['execution']
assert alt['context_capacity'] == 20480 and 'pool_capacity' not in alt, alt
assert c.EXEC_KEYS == ('prefill_capacity', 'context_capacity', 'rows', 'draft_depth', 'cache_target_bytes')" "$C" "$R/pkg" \
  && echo "OK   r9700 preset: no pool_capacity on SDK 0.2" || { echo "FAIL r9700 preset: pool_capacity written"; bad=1; }
# a Loom-only card (regen.py --mode sdk-loom): Loom rows from a later job on the same runner type, the llama.cpp rows copied from the previous card
# with their own date and run (metric baseline_from); the methodology says "different jobs", never "the same job". flint is the previous card.
mkdir -p "$tmp/loomonly"; cp -r "$F/pkg/." "$tmp/loomonly/"
py "$C/make_info.py" perf --gpu strix-halo --loom-jsonl "$F/evidence/loom.jsonl" --c4-loom "$F/evidence/c4_loom_runs.txt" --baseline-from-info "$tmp/flint/info.json" \
  --date 2026-11-16 "${SRC[@]}" --run 3004 -o "$tmp/lo_perf.json" 2>/dev/null
py "$C/make_info.py" build "$tmp/loomonly" --repo loom-fun/ggml-org-Flint-loom --generator-commit $GEN --memory-bytes 67000000000 --output flint --report generated \
  --from-info "$tmp/flint/info.json" --reset-performance --evidence "$tmp/lo_perf.json" -o "$tmp/loomonly/info.json" 2>/dev/null
py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
o, p = c.load_json(sys.argv[2]), c.load_json(sys.argv[3])
assert c.validate(o) == [], c.validate(o)
od, pd = (c.normalize(x)['devices']['strix-halo']['performance'] for x in (o, p))
assert len(od['sessions']) == 1 and od['sessions'][0]['date'] == '2026-11-16', 'the previous Loom sessions must go'
want = {k: m['baseline'] for k, (m, _) in c.card_metrics({'performance': pd}).items() if m.get('baseline') is not None}
got = {k: m['baseline'] for k, m in od['sessions'][0]['metrics'].items() if m.get('baseline') is not None}
assert got and got == {k: want[k] for k in got}, 'the llama.cpp values are the previous card\'s'
assert all(m['baseline_from']['date'] in ('2026-11-06', '2026-11-07') and m['baseline_from']['source'] in o['sources'] for m in od['sessions'][0]['metrics'].values() if m.get('baseline') is not None)
assert od['baseline'] == pd['baseline'], 'the baseline block (build, arguments) is the previous card\'s'" "$C" "$tmp/loomonly/info.json" "$tmp/flint/info.json" \
  && echo "OK   loomonly: Loom rows of the new job, llama.cpp rows and their provenance of the previous card" \
  || { echo "FAIL loomonly: the Loom-only card does not carry the previous card's llama.cpp rows"; bad=1; }
! py "$C/make_info.py" perf --gpu radeon-r9700 --loom-jsonl "$F/evidence/loom.jsonl" --baseline-from-info "$tmp/flint/info.json" "${SRC[@]}" --run 3005 -o "$tmp/lo_none.json" 2>/dev/null \
  && echo "OK   loomonly: a device the previous card has no table for stops" || { echo "FAIL loomonly: perf --baseline-from-info accepted a device without a table"; bad=1; }
for n in flint d1 ratchet r9700_two r9700_none r9700_staging r9700_preset r9700_exec gpus4 sdk02 sdk02_presets loomonly; do
  files="info.json README.md REPORT.md"; [ "$n" = flint ] && files="$files flags.json roofline_rows.json"
  py "$C/render_card.py" "$tmp/$n" 2>/dev/null
  py "$C/render_card.py" "$tmp/$n" -o "$tmp/${n}_README2.md" 2>/dev/null
  cmp -s "$tmp/$n/README.md" "$tmp/${n}_README2.md" || { echo "FAIL $n: two renders differ"; bad=1; }
  if [ "${UPDATE:-0}" = 1 ]; then
    mkdir -p "$here/$n/expected"
    for f in $files; do cp "$tmp/$n/$f" "$here/$n/expected/$f"; done
    echo "updated $n/expected"; continue
  fi
  for f in $files; do
    if diff -u "$here/$n/expected/$f" "$tmp/$n/$f"; then echo "OK   $n/$f"; else echo "FAIL $n/$f differs from the golden file"; bad=1; fi
  done
  # the golden README (and generated REPORT) must be exactly what the golden info.json renders to with the package files
  cp "$here/$n/expected/info.json" "$tmp/$n/info.json"; cp "$here/$n/expected/README.md" "$tmp/$n/README.md"
  [ "$n" = d1 ] && cp "$here/$n/expected/REPORT.md" "$tmp/$n/REPORT.md"
  py "$C/render_card.py" --check "$tmp/$n" "$tmp/$n/README.md" >/dev/null \
    || { echo "FAIL $n: expected/README.md is not the render of expected/info.json"; bad=1; }
done
# Chat cards share one visible request after all GPU-specific quick-start blocks. Exercise one-, two- and four-GPU
# cards so moving the example cannot duplicate it or drop the per-GPU fetch/serve commands.
py -c "from pathlib import Path
import json, shlex, sys
root = Path(sys.argv[1])
for name, gpus in ((\"flint\", 1), (\"r9700_two\", 2), (\"gpus4\", 4)):
    card = root / name
    readme = (card / \"README.md\").read_text()
    assert readme.count(\"## Send a request\") == 1, (name, \"request heading count\")
    assert readme.count(\"curl http://127.0.0.1:8080/v1/chat/completions\") == 1, (name, \"curl count\")
    assert \"The server listens on 127.0.0.1:8080\" not in readme, (name, \"redundant API sentence\")
    start = readme.index(\"## Quick start\")
    heading = readme.index(\"## Send a request\")
    quickstart = readme[start:heading]
    assert quickstart.count(\"loom-fetch \" ) == gpus, (name, \"fetch commands\")
    assert quickstart.count(\"loom-serve \" ) == gpus, (name, \"serve commands\")
    details = 0 if gpus == 1 else gpus
    assert readme.count(\"<details>\") == readme.count(\"</details>\") == details, (name, \"GPU details\")
    assert readme.rfind(\"</details>\", start, heading) < heading, (name, \"request inside GPU details\")
    section = readme[heading:]
    assert \"In another terminal\" in section, (name, \"terminal cue\")
    command = next(line for line in section.splitlines() if line.lstrip().startswith(\"-d \"))
    body = json.loads(shlex.split(command.strip())[1])
    model = json.loads((card / \"model.json\").read_text())
    assert body[\"model\"] == model[\"model\"][\"id\"], (name, \"model selector\")
    assert body[\"messages\"] == [{\"role\": \"user\", \"content\": \"Hello\"}], (name, \"payload\")
    print(f\"OK   {name}: one visible shared request; {gpus} GPU quick-start command sets intact\")" "$tmp" \
  || { echo "FAIL shared request: one-/two-/four-GPU layout contract"; bad=1; }
# Quick start pins the hrx-loom the package was generated with (flint: PyPI 0.1.0 recorded in llm_config.json);
# a card with no recorded SDK (d1 fixture) is the only one that installs unpinned
grep -qF 'pipx install "hrx-loom[hf]==0.1.0"' "$tmp/flint/README.md" && echo "OK   quick start pins the recorded hrx-loom version" \
  || { echo "FAIL flint: Quick start does not pin hrx-loom==0.1.0"; bad=1; }
# the first paragraph of every card ends with the ecosystem link, exactly once
for n in flint d1; do
  got=$(awk '/^# /{f=1;next} f&&NF{print;exit}' "$tmp/$n/README.md")
  case "$got" in *" "'Learn more on the [Loom ecosystem website](https://loom-fun.github.io/loom-dev/).') ;; *) echo "FAIL $n: first paragraph does not end with the ecosystem link"; bad=1;; esac
  [ "$(grep -cF 'loom-fun.github.io/loom-dev/' "$tmp/$n/README.md")" = 1 ] || { echo "FAIL $n: ecosystem link not exactly once"; bad=1; }
done
# quant_of: any-case names (gguf-my-repo writes q4_k_m) without loosening the boundary guard
got=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
print(*[c.quant_of(n) for n in ('hyperclovax-1.5b-q4_k_m.gguf', 'x-Q4_K_Mfoo', 'x-Q4_K_M_foo', 'model-q4-k-m', 'x-Q8_0-q4_0')])" "$C")
[ "$got" = "Q4_K_M Q4_K Q4_K_M None Q8_0" ] && echo "OK   quant_of" || { echo "FAIL quant_of: $got"; bad=1; }
# features: n/a when the upstream model lacks it, no (red) only when upstream has it and Loom does not, unknown (a neutral ?)
# when upstream cannot be read; an unreadable config.json never reads as absent, an org-less model_id falls back to the base_model tag
got=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib as c
H = 'https://huggingface.co/'
fake = {H + 'api/models/o/m-GGUF': {'siblings': [{'rfilename': 'mmproj-m.gguf'}], 'tags': ['base_model:o/m']},
        H + 'o/m/resolve/main/config.json': {'audio_config': {}},
        H + 'api/models/o/t-GGUF': {'siblings': [], 'tags': ['base_model:o/t']}, H + 'o/t/resolve/main/config.json': {'hidden': 1},
        H + 'api/models/o/g-GGUF': {'siblings': [], 'tags': ['base_model:o/g']},
        H + 'api/models/o/g': {'config': {'architectures': ['XForCausalLM']}},
        H + 'api/models/o/u-GGUF': {'siblings': [], 'tags': ['base_model:o/u']},
        H + 'api/models/o/u': {'config': {'architectures': ['XForConditionalGeneration']}}}
up = c.upstream_facts('o/m-GGUF', 'bare-name', fetch_json=fake.get)
txt = c.upstream_facts('o/t-GGUF', 'o/t', fetch_json=fake.get)
gated = c.upstream_facts('o/g-GGUF', 'o/g', fetch_json=fake.get)
und = c.upstream_facts('o/u-GGUF', 'o/u', 'http://x/y.gguf', fetch_json=fake.get, fetch_template=lambda u: 'x {{ tools }} enable_thinking')
cfg = {'chat': {'call_format': 'none', 'thinking': 'never'}, 'drafter': {'tuned': [{'kind': 'none'}, {'kind': 'dflash'}]}}
f = c.derive_features({}, cfg, 'chat', {}, {}, None, up)
g = c.derive_features({}, {'chat': {'call_format': 'hermes', 'thinking': 'never'}}, 'chat', {}, {}, None, txt)
old = c.derive_features({}, {'chat': {}}, 'chat', {}, {}, None, und)
old0 = c.derive_features({}, {'chat': {}}, 'chat', {}, {}, None, None)
st = lambda d, *ks: [d[k]['status'] for k in ks]
print(up['vision'], up['audio'], txt['vision'], txt['audio'], gated['audio'], und['audio'], und['template'],
      *st(f, 'image_input', 'audio', 'tool_calling', 'thinking', 'speculative_decoding'), c.drafting(f),
      *st(g, 'image_input', 'audio', 'tool_calling', 'speculative_decoding'), *st(old, 'tool_calling', 'thinking', 'reasoning_effort', 'audio'),
      *st(old0, 'tool_calling', 'audio'))" "$C")
[ "$got" = "True True False False False None {'tools': True, 'thinking': True, 'reasoning_effort': False} no no n/a n/a yes False n/a n/a yes n/a no no n/a unknown unknown unknown" ] && echo "OK   features: n/a vs no vs not determined" || { echo "FAIL features: $got"; bad=1; }
# an available but disabled drafter reads "available, disabled (METHOD)", the method from the data
got=$(py -c "import sys; sys.path.insert(0, sys.argv[1]); import render_card as r
print(r.feature_detail('speculative_decoding', {'status': 'yes', 'value': {'method': None, 'available': ['dflash']}}))" "$C")
[ "$got" = "available, disabled (dflash)" ] && echo "OK   unused drafter detail" || { echo "FAIL unused drafter detail: $got"; bad=1; }
# org_status consistency checks: a nightly entry that differs from the card (memory_bytes, llama.cpp build) or is missing,
# and a generator commit that is not on main: not an ancestor of main and in no merged PR (a throwaway git repo with one
# commit on main and one on a branch; the PR lookup is injected: merged, open, unknown)
git init -q -b main "$tmp/skills" && git -C "$tmp/skills" -c user.name=t -c user.email=t@t commit -q --allow-empty -m m
git -C "$tmp/skills" checkout -q -b side && git -C "$tmp/skills" -c user.name=t -c user.email=t@t commit -q --allow-empty -m s
py -c "import json, subprocess, sys; sys.path.insert(0, sys.argv[1]); from org_status import assess, consistency_checks
r = assess('loom-fun/ggml-org-Flint-loom', sys.argv[2])
g = lambda ref: subprocess.check_output(['git', '-C', sys.argv[3], 'rev-parse', ref], text=True).strip()
card = {'memory_bytes': r['memory_bytes'], 'llamacpp': r['llamacpp']}
assert card == {'memory_bytes': 67000000000, 'llamacpp': 'b1355'}, card
ok = {r['repo']: dict(repo=r['repo'], **card)}
r['generator'] = g('main')
assert consistency_checks(r, ok, sys.argv[3]) == []
assert consistency_checks(r, None, None) == []
assert len(consistency_checks(r, {}, None)) == 1
assert len(consistency_checks(r, {r['repo']: dict(ok[r['repo']], memory_bytes=69000000000)}, None)) == 1
assert len(consistency_checks(r, {r['repo']: dict(ok[r['repo']], llamacpp='b1368')}, None)) == 1
r['generator'] = g('side')
assert len(consistency_checks(r, ok, sys.argv[3], lambda c: [{'merged_at': None}])) == 1
assert len(consistency_checks(r, ok, sys.argv[3], lambda c: [])) == 1
assert consistency_checks(r, ok, sys.argv[3], lambda c: [{'merged_at': '2026-11-08T00:00:00Z'}]) == []   # squash-merged
assert consistency_checks(r, ok, sys.argv[3], lambda c: None) == []   # unknown never flags
from org_status import merged_prs
def fake(merged):   # GitHub: a refs/pull/N/merge commit is in no PR; its second parent (the PR head) is in the PR
    def get(path):
        if path == 'commits/M/pulls': return []
        if path == 'commits/M': return {'commit': {'message': 'Merge H into B'}, 'parents': [{'sha': 'B'}, {'sha': 'H'}]}
        if path == 'commits/H/pulls': return [{'merged_at': merged}]
        return None
    return get
assert merged_prs('M', fake('2026-11-08')) == [{'merged_at': '2026-11-08'}]   # merge-ref of a merged PR
assert merged_prs('M', fake(None)) == [{'merged_at': None}]   # of an open one: still flagged
assert merged_prs('X', lambda p: []) == []   # a plain orphan commit: no PR
def wave(files):   # an open PR (a campaign wave) that changes only the given files
    return lambda path: ([{'number': 7, 'merged_at': None}] if path.endswith('/pulls') else [{'filename': f} for f in files])
assert merged_prs('H', wave(['.github/devlab/port.json']))[0]['merged_at']   # config only: the base generated the programs
assert not merged_prs('H', wave(['.github/devlab/port.json', 'skills/x.py']))[0]['merged_at']
from org_status import changed_files   # a temporary DevLab commit on top of main: config only counts as main, skills/ stays flagged
cmp = lambda files: (lambda path: {'files': [{'filename': f} for f in files]})
assert changed_files('T', cmp(['.github/devlab/port.json'])) == ['.github/devlab/port.json']
r['generator'] = g('side')
none = lambda c: []
assert consistency_checks(r, ok, sys.argv[3], none, lambda c: ['.github/devlab/port.json', '.github/devlab/perf.json']) == []
assert len(consistency_checks(r, ok, sys.argv[3], none, lambda c: ['.github/devlab/port.json', 'skills/x.py'])) == 1
assert consistency_checks(r, ok, sys.argv[3], none, lambda c: None) != [] and consistency_checks(r, ok, sys.argv[3], lambda c: None, lambda c: None) == []" "$here/../../../../loom-fleet/scripts" "$tmp/flint" "$tmp/skills" \
  && echo "OK   org_status checks: nightly entry matches the card, generator commit is on main or in a merged PR" \
  || { echo "FAIL org_status checks: nightly/generator consistency flags are wrong"; bad=1; }
py -c "import sys; sys.path.insert(0, sys.argv[1]); import matched_spec as m, json
assert m.TIE_BAND == 0.03
o = m.outcome   # win > +3 %, tie within +-3 %, loss < -3 % against the BETTER llama.cpp backend; missing = neutral
assert (o(104, 100), o(103, 100), o(97, 100), o(96.9, 100), o(120, [100, 125]), o(None, 100), o(100, []), o(100, None)) == ('win', 'tie', 'tie', 'loss', 'loss', None, None, None)
t = m.tally(['win', 'tie', None]); assert t['wins_or_ties_every_row'] and not t['wins_every_row'] and not t['loses_a_row']
assert m.tally(['win', 'win'])['wins_every_row'] and m.tally(['win', 'loss'])['loses_a_row'] and not m.tally([None])['wins_every_row']
import os; nightly = json.load(open(os.path.join(os.path.dirname(m.DATA), '..', '..', '..', '.github', 'nightly-models.json')))['models']
cls = json.load(open(m.DATA)); assert len(cls) == len(nightly) and set(cls) == {n['repo'] for n in nightly}   # one entry per nightly card
assert all(c['choice'] in ('mtp', 'dflash', 'assist', 'none') and 'ngram' not in c['llama_spec'] for c in cls.values()), 'ngram in the classification'
r = next(k for k, c in cls.items() if c['choice'] == 'dflash'); n = next(k for k, c in cls.items() if c['choice'] == 'none')
spec = cls[r]['llama_spec']; rows = m.row_states(r)
assert rows['streams4'] is None and rows['decode'] is True and m.row_states(n)['decode'] is False and m.row_states(n)['streams4'] is False
assert m.rule_violations(r, {'draft': {'kind': 'dflash'}}, {'rocm': spec, 'vulkan': spec}, {k: {'loom': bool(v), 'llama': bool(v)} for k, v in rows.items()}) == []
assert m.rule_violations(r, {'draft': {'kind': 'ngram'}}), 'a package drafting with n-gram'
assert m.rule_violations(n, {'draft': {'kind': 'dflash'}}), 'a package drafting where the rule says none (a drafter for another model)'
assert m.rule_violations(r, None, {'vulkan': '--spec-type ngram-simple'}), 'llama.cpp n-gram'
assert m.rule_violations(r, None, {'rocm': ''}), 'llama.cpp not drafting where the rule says drafting'
assert m.rule_violations(n, None, {'rocm': spec}), 'llama.cpp drafting where the rule says none'
assert m.rule_violations(r, None, None, {'streams4': {'loom': True, 'llama': False}}) == [], 'streams4 drafts when faster, per engine'
assert m.rule_violations(n, None, None, {'streams4': {'loom': True}}), 'streams4 drafted on a card without drafting'
assert m.rule_violations(r, None, None, {'decode_32k': {'llama': False}}), 'a per-row toggle'" "$C" \
  && echo "OK   methodology rule: tie band, outcome counts, drafting rule (no n-gram, one choice, per-row loads, streams4 drafted when faster)" \
  || { echo "FAIL methodology rule: matched_spec constants/checks"; bad=1; }
# card text: free text is one short factual caveat; rendered cards (README.md, REPORT.md) carry no narrative (first person,
# history, what was tried, ideas, run/PR chatter, local paths) outside code spans and links
py -c "import sys, re, glob; sys.path.insert(0, sys.argv[1]); import card_lib as c
for t in ('Tried and ruled out: a 32-row expert tile', 'we tried a bigger tile and it was slower', 'previously failed on the earlier run',
          'Remaining ideas: fused dequant', 'see PR #123', 'a drafter I made', 'fails. Then it was fixed.', 'x' * 300,
          'prefill_1k sits at about 18% of roofline (the far-from-roofline guardrail is 16.5%)'):
    assert c.text_errors('t', t, c.CAVEAT_MAX), t
for t in ('not supported: the DFlash drafter does not load in llama.cpp b1374', 'MTP head present but not yet supported by Loom (q4_0 NextN experts)',
          'llama.cpp loads org/X-GGUF dflash-Q8_0 (a conversion of the same z-lab/X-DFlash drafter)', 'vision projector (--mmproj): not loaded, the workloads are text-only'):
    assert not c.text_errors('t', t, c.CAVEAT_MAX), t
info = c.load_json(sys.argv[2] + '/info.json')
assert not c.free_text_errors(info)
assert c.free_text_errors(dict(info, status=None, next_steps=['measure decode_32k'])), 'next steps without status paused'
bad = 0
for p in glob.glob(sys.argv[3] + '/*/expected/README.md') + glob.glob(sys.argv[3] + '/*/expected/REPORT.md'):
    t = re.sub(r'\`\`\`.*?\`\`\`|\`[^\`]*\`|\]\([^)]*\)', ' ', open(p).read(), flags=re.S)
    h = c.narrative_hits(t)
    if h: print('narrative in', p, h); bad = 1
sys.exit(bad)" "$C" "$tmp/flint" "$here" \
  && echo "OK   card text: caveats are short factual lines, rendered cards carry no narrative" \
  || { echo "FAIL card text: narrative in free text or in a rendered card"; bad=1; }
# loom-dev's summarize_info.py (the website's reader, vendored in contract/ with its source commit) reads the golden cards
py "$here/contract/run_contract.py" >"$tmp/contract.log" 2>&1 \
  && echo "OK   contract: loom-dev summarize_info.py reads the golden loom-card/2 and loom-card/3 cards ($(grep -c '^OK' "$tmp/contract.log") checks)" \
  || { cat "$tmp/contract.log"; echo "FAIL contract: loom-dev summarize_info.py cannot read the golden cards"; bad=1; }
exit $bad
