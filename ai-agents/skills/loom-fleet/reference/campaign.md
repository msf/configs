# Running a campaign (a new GPU, many models, a refactor)

A campaign is a goal too big for one agent: a team under one tech lead, state in files, and lab GPU work. Start it with
`scripts/campaign/new_campaign.sh DIR NAME INTEGRATION_BRANCH BASE_BRANCH` (next to this skill's `SKILL.md`), then fill `BRIEF.md`.
Narrow changes inside a campaign are [targeted fixes](targeted-fix.md).

## Contents
- Roles
- State files
- Communication
- Branches, worktrees, PRs, review
- The invariant
- DevLab
- Regenerating many cards: `fleet/regen.py`
- Baselines, quant, models, gates
- Publishing and reporting
- Hygiene: disk, memory, gh
- Lanes: hand-back, staffing, no unworked row
- Velocity and the next-campaign dry run
- Working style

## Roles

| Role | Does | Never |
|---|---|---|
| PM (main session) | talks to the owner; relays instructions into inbox files; the only agent that asks the owner | review code, merge, spawn engineers |
| Tech lead | owns the integration branch; designs, splits work, writes task files, spawns engineers, reviews and merges their PRs, merges the base in, runs regeneration and publishing, writes the final report, opens the final PR | wait for the owner's go-ahead on technical details |
| Engineers | one task at a time in their own worktree; PR against the integration branch; read `notes/ENG_CONTRACT.md` and their task file first | open PRs into the base or another branch, publish outside the task |
| Dashboarder | keeps the tracker artifact current from `status.json` + `log.md` (counts, log entries, ETA, scope changes together, not counts alone); republishes only on an important change, at most hourly ("State files") | edit code or cards; republish on every change |

## Model selection and dispatch

Use the owner's model-family mapping for the role and the work it owns.

| Role or work | Codex | Claude |
|---|---|---|
| PM (main session) | Sol | Opus |
| Tech lead (design, integration, and review) | Astra | Opus |
| Engineer (owns implementation through testing and validation) | Sol | Sonnet for routine work, Opus for hard coding |
| Bounded support (dashboard updates, small prescribed edits, focused checks) | Sol | Sonnet |

Use the highest available version of the model family assigned to each role.
Use Sol for bounded support because the cost of mistakes and rework outweighs the savings from a cheaper model.
Use the engineer row for a worker who owns a fix or optimization through validation, including difficult kernel work.
Reserve the support row for tasks with a prescribed change or a clear expected result. On Claude, difficult kernel or architecture design
counts as hard coding. Medium reasoning effort should always be used.

At startup and resume, check the PM's main-session model and reasoning effort, then inspect the host catalog and dispatch controls for the
lead and workers. Record the selected family and ID, role, tier and reason, owner preference, and actual dispatch arguments/result.
If the PM session settings do not match, or the mapped family or a required setting is unavailable, state the limitation and continue
unaffected work. Inherit settings only when the parent's concrete model matches the assignment and its reasoning effort is medium.
Mark an unknown inherited identity `unverified`.

Before every spawn, resume, or nested delegation, check the actual model and reasoning arguments against this policy. Each task payload records
its own role, tier, reason, selected family/concrete ID, requested supported controls, and verification status. Pass the selected model and
medium reasoning effort on the actual call. When an override requires a fresh/no-history fork, use it and
provide a self-contained brief with the goal, scope, read-first files, constraints, and deliverables. Capture the accepted agent ID and actual
call result. Report the requested model separately from runtime identity; mark runtime identity `unverified` when the host does not expose it.
On resume, record continuing workers separately from new launches and do not relaunch or interrupt useful in-flight work solely to retier it.

Every task brief includes `Role`, `Tier`, `Reason`, `Host model`, `Dispatch`, and `Verification`. `Dispatch` records requested controls and the actual
call/result, including unavailable controls. `Verification` records host confirmation or says `unverified` with the limitation. Engineer briefs
are self-contained and point to files to read; never assume the conversation.

## State files (all in the campaign directory, all on disk, none in `/tmp`)

| File | Owner | Holds |
|---|---|---|
| `BRIEF.md` | PM / tech lead | goal verbatim, measures, deliverables, roles, binding rules; read fully by every agent |
| `DECISIONS.md` | tech lead | design decisions and deviations from the plan, each with the reason (plans are not gospel: replace a structurally wrong part and record why) |
| `TECHLEAD.md` | tech lead | its own handoff: branches, engineers in flight, next waves; read first after a restart or compaction |
| `status.json` | tech lead (`status.py set`, locked) | see below |
| `log.md` | everyone (`status.py log WHO TEXT`) | append-only, one line per event: `YYYY-MM-DD HH:MM who: what` |
| `inbox/<name>.md` | the writers | mailboxes: `techlead`, `pm`, `dashboard`, `eng-<id>` |
| `notes/` | tech lead | `ENG_CONTRACT.md`, `task_<id>.md` per engineer, recipes |
| `notes/techniques.md` | everyone (append) | optimization campaigns: one row per technique tried, win or loss, with its rows and resource columns (`loom-optimize` step 8); input to the skill and KB updates at the end |
| `eng/<id>/`, `wt/<id>/` | engineers | big outputs and worktrees (see Hygiene) |

`status.json`:
```json
{"workstreams": {"<id>": {"title": "", "owner": "", "stage": "", "pr": 0, "note": "", "updated": ""}},
 "models": {"<slug>": {"<device>": {"stage": "", "verdict": "", "run": ""}, "staging_url": "", "note": ""}},
 "measures": {"m1": {"status": "", "evidence": ""}},
 "velocity": {"stages": {"<stage>": {"start": "", "end": "", "agent_hours": 0, "runner_hours": 0, "note": ""}}}}
```
`python3 status.py --dir DIR set workstreams.guards.stage '"review"' workstreams.guards.pr NUMBER`. The tracker artifact is republished only when
something important happens (a model or workstream changes stage or verdict, a PR merges, a regression or blocker appears, a scope change or an
owner decision) and at most once per hour: diff against the last published state first and batch everything else into the next publish; the
local HTML copy may update freely. Each publish carries counts, the log, an ETA and scope changes together. (The artifact service allows about
200 publishes a day.)

## Communication

- Write to a mailbox by appending a dated line to `inbox/<name>.md`. To wait for mail run ONE background command
  `DIR/waitmail.sh <name> DIR` and read its output when it exits; read your own inbox between steps and obey `HALT`.
- **Agents never message each other directly and never use remote-session or messaging tools**: they raise a permission prompt on the
  owner's phone for trivial coordination. Mailbox files only; only the PM talks to the owner.
- What an agent decides itself and what goes to the owner: decision rules (`loom-kb` `method/decisions.md`, section 8). Owner-only
  items are one line in `inbox/pm.md`; only the PM talks to the owner, in short replies, the answer first.
- Repeated denials pause the whole session: briefs forbid likely-denied actions up front; read files outside the worktree with
  the shell.

## Branches, worktrees, PRs, review

- Integration branch `<campaign>` from the base. Engineer branch `<campaign>-<name>` in `wt/<name>`
  (`git worktree add -b <campaign>-<name> DIR/wt/<name> origin/<campaign>`). Never work in the main checkout.
- PRs only into the integration branch, never the base or another feature branch; the tech lead opens the one final PR into the base.
  PR body: what, why, evidence, a `loom-scope` block ([architecture.md](architecture.md) "Guards"), the closing credit line. Commit
  trailer exactly `Co-Authored-By: Claude <noreply@anthropic.com>` (plus a `Co-authored-by` line for an external contributor whose work it
  ports, decision rules section 9); no model names or versions anywhere in commit or PR text.
- Each PR is focused; the tech lead squash-merges; never stack PRs: branch off the latest integration branch and merge it back in when
  it moves. A PR with merge conflicts gets no CI runs.
- **Review, then merge without waiting for the owner**: an in-scope PR that passes review (DRY, meets its task's "Done when", scoped,
  tests, no duplicated package contents) is merged by the tech lead; a failing one goes back to its author. Gate-rule changes get a
  strict review and never loosen a gate. Closing superseded drafts and temporary evidence PRs is part of the job; at the end every PR
  opened is merged or closed. Changes to another team's repo: decision rules, section 8 (a PR there only when the brief asks; never merged).
- Task file = `templates/task.md`, one per engineer: read-first list, branch, scope block, numbered build items, proof, "Done when".
  Engineer contract = `templates/ENG_CONTRACT.md` (copied into `notes/` by `new_campaign.sh`). Waves: engineers whose work does not
  overlap run concurrently, each with a module ownership list; dependent work launches when its inputs merge.

## The invariant

Before any deliberate behaviour change, the **fleet program diff** (all published models, programs + `model.json`, both targets)
between the integration branch and its base is empty. Every deliberate change is then (1) a scope rule, (2) shown by the fleet diff to
touch exactly the models it declares, (3) A/B'd on DevLab. Refactors prove byte identity first; behaviour changes come later and
separately. Tools: `fleet/README.md`; process: [targeted-fix.md](targeted-fix.md).

For devices whose only measurement backend is leased XSJ hardware, run `kb.py route --arch <model-arch> --device <device> --topic xsj`.

## DevLab

- **Where GPU work runs**: decision rules, section 7 (devices with DevLab runners: DevLab Dispatch, GitHub Actions self-hosted runners;
  the local GPU is scarce, sequential and shared; local and DevLab work are decoupled).
- Runner labels: Strix Halo `[strix-halo, devlab-dispatch, Linux, self-hosted]` (always include `Linux`); Radeon R9700
  `[self-hosted, devlab-dispatch, radeon-r9700]` (31 GB host RAM, no HIP headers). The runner count of a device is
  `runner.concurrent_runners` in its `device.json` (the R9700: 8, measured over 156 jobs: 5.6 busy on average, queue median
  1 min, p90 20 min; the runners are not the bottleneck, a job's own length is). Other devices: the `runner.labels` field of
  `skills/loom-kb/device/<family>/<device>/device.json`.
- Iterate by labelling a draft PR: `devlab-perf` (workflow `devlab-perf.yml`, jobs from `.github/devlab/perf.json`), `devlab-debug`,
  `nightly-gates`. Labels and base changes go through the REST API (`gh pr edit` fails in this repo; re-adding a present label
  fires no event, so remove then add): `gh api -X POST repos/loom-fun/loom-skills/issues/N/labels -f 'labels[]=devlab-perf'`.
  `workflow_dispatch` works only once the workflow file is on the default branch.
- **Compare only within one job on one runner** (runners differ from each other and from any dev machine). Old and new variants
  interleave ABBA in the job. Loom perf runs serve with the active-wait device URI (`completion_spin_ns`, the default of `loom-setup/scripts/serve.sh`):
  the runners' memory fabric clocks otherwise stay low while Loom parks its CPU.
- Wait with ONE background until-loop on `gh run view RUN --json status`, **no faster than every 120 s**; never `gh run watch`;
  one central poller, not one per agent. Queue wait on a runner pool (10+ min on the R9700) is normal: do not re-trigger.
  Download with `gh run download RUN -D FRESH_DIR` (a fresh directory each time; unzip collides).
- Cancelling: a plain `gh run cancel` of a queued self-hosted matrix run can leave it queued or in progress for hours, holding the queue
  -> `gh api -X POST repos/OWNER/REPO/actions/runs/RUN/force-cancel`, then confirm with
  `gh run list --status queued` and `--status in_progress` that nothing of yours is left.
- Smoke tests use tight timeouts and log the server status endpoints while waiting, so a hang shows its cause.
- **Where runner time goes, fleet-wide** (every self-hosted GPU job of a two-week sample: 2,703 jobs, 976 runner-hours, split by the
  `== step` markers of their logs): card downloads 23 %, perf sessions 22 %, 4-stream rows 14 %, gates 12 %, server loads 7 %, kernel
  tests 3.5 %, reference engines 1.3 %; failed jobs 12 % and cancelled ones 4 % of the total. What bought nothing, and the fix: the 4-stream
  rows warmed an already warm server before each of their 3 runs (half their time; `c4_steady.py --runs`); a card downloaded again by
  every job of one card in one run (48 h; one job or one `"group"` per card and GPU type, decision rules section 7); the SDK uplift
  re-ran the unchanged baseline's gates, kernel tests and logits (32 h; only when the candidate's fails, `base_if_fail`); dead variants
  retried by every later step (8 h; not served again after two failed loads); card names that failed on the runner (7 h; the
  workflows' CPU preflight).
- **Two cuts measured and not made** (replayed on 185 SDK-uplift qualifications, no GPU):
  - *Dropping the uplift's same-job baseline sessions* (compare the candidate with the card's published rows, methodology rule 17).
    The published row is more than 3 % off the same runner's baseline on 13 % of rows (median 0.8 %, p90 3.6 %, up to 93 %). At the
    row band, 76 of 175 qualifications (43 %; 67 % counting improvements) would need a confirming ABBA, which costs about the
    sessions saved. At the uplift's 10 % threshold only 8 (5 %) would, but where a card row is far below today's baseline (Flash-Next
    decode, 1.9x) a regression of half would pass, and the runner guard (old side vs card) has nothing to check. The baseline
    sessions stay: the saving is small and the validity guard goes.
  - *`ab_jobs.py --sequential` as the default* (2+2 sessions, 6+6 near a reject threshold). On 96 of the 98 normal-speed 3+3 jobs it
    runs 31 % fewer perf sessions (perf is about 10 % of a job, so about 3 % of runner time). It misses no reject but makes one false
    one (prefill_8k 0.87 at 2+2, 0.99 at 3+3). It passes 8 of 759 rows that 3+3 finds regressed beyond their band (the promotion
    test). Also extending to 3+3 near the band edge (within 0.015) still saves 25 %, but 2 of those rows still pass. Extending to 6+6
    there saves 1 %. 3+3 stays the default; `--sequential` stays for questions that only the reject threshold decides.
- **Downloads go through the runners' Hugging Face caching mirror.** A large file the mirror has never served (a new 20+ GB GGUF) fails
  with read or HEAD timeouts for the first few jobs: re-run the same job (remove and re-add its label by REST) until it gets past the
  download. Never set `HF_ENDPOINT` or otherwise bypass the mirror.
- **Job anatomy and the iteration rule.** Measured on 156 R9700 jobs, a typical 95-minute experiment job is: setup + the 3
  builds 2.5 min (3 %), func 15 min (16 %), ktest 1 min (1 %), perf 9 min (10 %), gates against the vLLM reference about 70 min (72 %),
  including a gate of the unchanged base every time. Cost-wise a round is almost all gates, so:
  - **Iterate on perf only.** An optimization round runs the `iterate` preset (`ab_jobs.py` / `device_jobs.py --preset iterate`,
    `.github/scripts/job_presets.py`): build + ktest + perf + c4 (+ the A/B text match), no gates, and `smoke:V` (one served chat request:
    the model loads and answers) instead of func. About 15 minutes instead of 95.
  - **Gates on the builds to keep** (which ones, and what to do on a failure: decision rules, section 5). The `final` preset: func +
    ktest + `gates:V:dev` on the new variant, no perf (the iterations measured it); the unchanged base is not built or gated (its
    stored pass stands), except in a debug job for the one gate that failed when no stored base result on the same references exists. Hand-written experiment files follow the same two shapes. `full` (the generators' default; `regen.py` always uses it)
    is a card's first measurement; a card update runs `fill` (only what the card lacks on the package's programs: `publish.md`,
    "Fill missing evidence").
  - **Reference engines are invariant inputs: cached, not loaded** (methodology rule 16; the vLLM baseline rows are measured at campaign
    start and in the final card job only, iteration rounds never run vLLM or llama.cpp). A package's gates restore the references recorded
    once per engine version + checkpoint revision + request from the committed `.github/devlab/reference_cache/<org>__<repo>__<ENGINE>.tgz`
    (`vllm-<VERSION>` for a safetensors package, `llama-<BUILD>` for a GGUF card)
    (`skills/loom-benchmark/scripts/reference_cache.py`), so a gate run whose requests are all cached never starts vLLM (the job line
    says `references: N cached before gates, 0 recorded in this job, vLLM loaded: no`). A request that is not cached (a new prompt set,
    a new checkpoint revision, a changed vision case) is recorded by that job as before; add its `gates_V/llama_cache.tgz` to the store
    with `reference_cache.py merge --repo ORG/REPO --engine ENGINE TGZ` in the same PR. Job field `"reference_cache": "none"` forces a cold
    recording.
    The store is one coherent first recording plus a second, independent one: vLLM's answer to the same request varies between jobs (28 of 101
    keys recorded in different jobs differ in their tokens, mostly late near-tie flips), so `merge` only ever adds keys, never
    replaces one, and the store is not a union of every job's tgz. The second recording is the store's form of the `--alt` / golden2 rule: the same
    request under another salt (`bench_common.ALT_SALT_TEXT` "rec2" for golden/compare, `ALT_SALT_VISION` "2" for vision), taken by a DIFFERENT job
    (job `env` `"REFERENCE_ALT": "record"`: gates.sh then runs only golden + vision, requests a second recording only for keys that were in the store
    when the job started, and the job's `llama_cache.tgz` is merged). `compare.py` and `vision_golden.py` score a prompt/case the first recording
    fails against the second one (a cache hit, no engine load), no threshold or near-tie change; `compare.json` rows carry `alt_decided`, the
    summary counts them, and the vision result lists the cases. A fixed pair of recordings also makes the gate deterministic. Agent-turn requests contain Loom's own earlier replies: a change that alters
    Loom's text creates new keys (a miss, recorded by that job); a change that keeps the text identical never misses. The consistency gate asks the reference only to diagnose a concurrent-vs-alone mismatch (scheduling-dependent), so a mismatch
    is the one case in which a gate run on a cached store still loads vLLM.

## Regenerating many cards: `fleet/regen.py`

One command per step, state in one JSON file, resumable; no per-engineer helper scripts. `plan --device D [--mode ab|card] --all --state S.json`
(`--mode card` for a NEW device: one card measurement per model, no old package, no A/B, about 0.6-0.75x the runner time of an A/B job; `ab` regenerates a device
that has one) -> `submit` (experiment branch + `perf.json` + PR + label by REST; the device with the fewest runners first) -> `poll` in a >= 120 s
loop -> `collect` (fresh dir per job, `strix_ab_compare.py`, ratchet verdict) -> `rerun` + `submit` (ONE confirming `-r2` job for a model whose
verdict needs it) -> `ingest` (card from the job; Strix keeps the published table plus the re-measure line) -> `publish --dry-run` / `publish`
(card-only, `loom-fun-staging`). A confirmed regression, failed gate or text difference stops that model in `needs_decision`; the rest go on
(`accept` records a near-tie call made by the compare rule, decision rules section 5; never one the rule rejects). `status --status-json` writes `models.<slug>.<gpu>` for the dashboard. Time model: `fleet/README.md`.

**Escalation ladder for a new check or a fleet-wide change**. (1) Offline: `fleet/stage_equiv.py` and `fleet/link_check.py` over the whole fleet build (the fold
proof alone missed a package that did not link). (2) Pilot: one model, both GPUs, every new step. (3) Stratified sample across the axes the change
or check depends on (tool dialect, vocab size, draft kind, dense/MoE, model size vs VRAM, GPU): `fleet/sample_plan.py`, one job per stratum.
(4) The full per-model sweep only once the sample is clean. Each rung fixes what it finds before the next one starts.

## Baselines, quant, models, gates

- **Baselines are apples to apples and out of the box**: llama.cpp at build defaults plus the standard flags,
  with the package's drafting config on every row (4 streams: both off); no per-model sweeps, no best-of-configs mixing. Loom tuning
  counts only when baked into the package preset. Full rules: `skills/loom-benchmark/reference/methodology.md` and
  `skills/loom-kb/method/methodology.md`.
- **Reuse stored measurements when nothing they measured changed** (methodology rule 17): same model files and same engine binary
  (llama.cpp build, hrx-loom version) on the same GPU type means the stored rows stand. An SDK migration re-measures Loom only; llama.cpp
  and the old card are never re-run except a targeted ABBA confirmation of a row outside its band.
- **Quant and GGUF source**: decision rules, section 1 ("Which GGUF to start from").
- **Models, gates, drafting defaults**: decision rules, sections 4, 5 and 7. The shared box has room for one small build at a time;
  expensive gates run nightly (`nightly-gates.yml`), cards show them as not measured.

## Publishing and reporting

- **Publishing and reporting**: decision rules, section 9 (staging org unless the task names production, partial progress
  published, outcomes against the real targets). Never edit production repos in a refactor. The live-card check after every upload:
  `kb.py route --topic org`, "Publishing: verify the live card".

## Hygiene: disk, memory, gh

- Big files never go to `/tmp` or an agent scratchpad (usually tmpfs = RAM):
  use `DIR/eng/<id>/` on disk, and delete build outputs and kernel-test dumps when done.
- Watch `MemAvailable` (and process anonymous RSS), not only GPU memory: unified memory and CPU-side tables (llama.cpp copies large
  per-layer tables into anonymous RAM) OOM the session. Watchdogs kill below ~16 GiB available; one build at a time per engineer
  unless the task says otherwise; big runs in a memory-capped `systemd-run --user --scope -p MemoryMax=...`.
- Cache work that is reproducible (programs-only fleet builds, header stubs) instead of re-downloading weights.
- `gh` quirks here: labels and base changes via REST; `gh issue view` fails (use `gh api repos/OWNER/REPO/issues/N`); PRs with merge
  conflicts get no CI runs; do not use `gh run watch`.
- Regenerable outputs (anything a generator or build reproduces) do not belong in commits: verify regeneration byte for byte first.

## Lanes: hand-back, staffing, no unworked row

- **Hand-back acceptance.** A lane that hands back with its bucket still over budget carries either a wall (decisions.md section 1
  "Lowering a target": the measured cost that cannot be removed, why no design removes it, the alternatives priced) or the next design, derived from
  what limited the losing one. "Design X lost" alone is rejected and the lane restarted; the tech lead never accepts it as an end.
- **Staffing follows ms over budget.** Give each bucket (a group of kernels with one time budget) lanes in proportion to its share
  of the milliseconds it is over budget, summed over all rows (decisions.md section 2 "Which lever first"); each round the tech lead
  posts that table beside the running lanes in `log.md`.
- **No unworked row.** Every row below its target keeps at least one running lane on its bucket furthest over budget at all times. When a
  lane ends, its replacement is dispatched in the same round.
- **Speed-ups that change numbers.** When a speed-up changes the model's output numbers (even slightly), immediately start a second
  attempt at the same speed-up that keeps the numbers exactly the same, so the gain isn't stuck while we work out whether the change
  is acceptable. If a test failure caused by a numeric change isn't explained within a day, bring it to the owner with the evidence.
- **Investigation and publication are concurrent.** The tech lead keeps ranking the areas with the most improvement left and keeps
  lanes on them. Periodically it bundles the improvements that have passed the correctness gates into one stack (a checkpoint) and publishes it. Checkpointing,
  staging and publishing never pause the lanes; they share devices only through the normal lock/queue (section "DevLab").

## Velocity and the next-campaign dry run

Every campaign records `status.json` "velocity": per stage start, end, agent-hours, runner-hours and the note on what was automated or
reused. The goal is that campaign N+1 costs clearly less than campaign N, so each campaign ends with a **dry run** of a realistic
next one (a new device row such as gfx1100, or a new model in an existing family): perform it on a branch using only the repo's
files, measure the cost per stage (agent tokens, runner-hours) against the recorded one, and list every manual step as a defect to automate. A campaign whose
dry run is not cheaper than its predecessor is not finished.

## Adding a device row (no new kernels)

For a GPU whose ISA family exists (a discrete RDNA3 card shares gfx11-generic): copy `skills/loom-kb/device/<family>/<device>/device.json` + `README.md`
of a sibling, mark every value not measured as spec, add the device to the family's `family.json` `devices`, and add it to `info_schema.json`
(`devices` enum; a test checks it against the registry). Then: `build_fleet.py` + `diff_fleet.py` against the base must report 0 models touched;
`fit.py --device DEVICE --approx` gives which models fit (no builds; `fleet/fit_device.py` is the same); `new_device_impact.py DEVICE > impact.json; sample_plan.py impact.json --gpus DEVICE` gives the
first measurement wave; `roofline.py --device DEVICE` gives ceilings. The device row is the whole change for the tooling: the workflows read
the runner labels from the registry (`registry.runner_labels()`), `devlab_perf.sh` finds the device of a runner key (`runner_device.py`),
`ab_jobs.py` / `device_jobs.py --device DEVICE` write the measurement jobs (`r9700_jobs.py`, `strix_ab_jobs.py` are wrappers), `fit.py --device DEVICE` writes the
fit table (path: `fit_table`, default `.github/devlab/<device>_fit.json`), `make_info.py build --fit auto` and `build.py --prefill-device DEVICE=N` use the device's
preset suffix. Once a runner exists: fill `runner.labels` (include Linux) and `runner.key` in `device.json`, add its llama.cpp builds under the device in
`method/methodology.json` `baselines` (replacing the explicit `"none"`), then measure. A device with no runner gets no Quick start on a card: it reads "not measured".

## Working style

- The cost model, deciding instead of escalating, looking up an external claim yourself, and reporting outcomes: decision rules
  (principles, sections 8 and 9). Briefs, task files and reports never estimate or weigh human effort.
- When a practice is learned, land it in this repo (a reference file, a lint, a script) in the same campaign: the next agent starts
  from a fresh clone with no notes. [practices-checklist.md](practices-checklist.md) maps every rule to where it lives.
