# Publish, sweep, regenerate

How a package and its generated card reach the Hub, how the card's evidence is filled on DevLab, and when a regenerated
package may replace a published one. The sampled promotion check for targeted work (`fleet/promote_check.py`, the baseline
store) is [targeted-fix.md](targeted-fix.md) section 5; the ratchet's design is in [architecture.md](architecture.md);
`loom-benchmark/scripts/card/promote_staging.py` moves approved staging packages to their final repos on the owner's go-ahead.
SDK uplifts use the [per-model qualification workflow](../../loom-migrate/SKILL.md). Successful cards publish immediately and failed candidates go to staging.

**Release tags**. loom-skills: every promotion to `main` (with its loom-fun cards) tags the merge commit
`sdkX.Y.Z-uN`: X.Y.Z is the hrx-loom SDK version the release targets; N counts the promotions on that SDK, starting at 0 and resetting
to 0 on a new SDK (`sdk0.1.0-u0`, `sdk0.1.0-u1`, `sdk0.2.0-u0`, ...). No `v` prefix and no dot before N: the tag is deliberately not semver
(a semver tool would read `-N` as a pre-release) and stays unambiguous if the SDK ever uses four version parts.

<a id="card-tags"></a>**Card tags** (loom-fun): a card tag `vX.Y.Z` means exactly one thing: the last commit of that card repo that worked
with SDK X.Y.Z, before the card moved to a newer SDK, i.e. the repo's head at the time of the move. It is created only at that move,
never on a new card. The uplift publisher tags the exact production revision that supplied the baseline. Which loom-skills commit built a card is in its `info.json`
(`versions.card_generator`), so cards carry no release tag.

Which models need this work is [populate-org.md](populate-org.md).

For a device whose only lab measurement option is XSJ, use `kb.py route --arch <model-arch> --device <device> --topic xsj` for evidence collection and ingestion.

## 2. Publish the initial result

The worker publishes the package and its generated card (`loom-benchmark` "Hugging Face model card"; never
hand-written): `card/publish_package.py prepare PKG DIR --source REPO` (the GGUF repo), then `make_info.py build`
and `render_card.py DIR`, then `publish_package.py upload DIR --repo loom-fun/NAME` (`--card-only` for a card
update: README.md, info.json and REPORT.md only; `--parent-commit SHA` with the repo commit whose info.json the card
was built from, so a concurrent publish fails instead of being overwritten). Gates not yet run render as "no evidence"; that's expected and honest. The repo is now category A
and `org_status` shows it as `sweep` until step 3 fills it.

**Publish every port, done or not**, as soon as it has a package and gate evidence: failing gates, a failing
audit or perf flags don't hold it back. The card is the record of progress: a failing gate renders as fail, never
dropped or loosened, and `org_status` marks the repo `fix` (populate-org.md step 4). Add the card to
`.github/nightly-models.json` in the same PR, and republish as gates go green. Only `done` (below) needs every gate
passing.

**Card text rule: every fetch line names its preset**. The renderer always prints
`loom-fetch huggingface:REPO:PRESET ...` (legacy pins: `--preset=PRESET`), single-preset cards included (`...:chat`), on every GPU block.
A preset added to a published card later must never break a published command: hrx-loom 0.1.0 and 0.2.0 both refuse a multi-preset
card fetched without a preset ("select explicitly"). A card or doc that prints a fetch line without the preset is a bug
(`tests/test_fetch_preset.py` fails on it).

**The nightly entry matches the card exactly**: `memory_bytes`, the llama.cpp build and `features` (why: the nightly
gates serve with the entry's values, so a mismatch gates a different configuration than the card claims).
`org_status` prints a `CHECK:` for a missing or differing entry. A republish that changes any of them updates the
entry in a PR. A catalog-package card (`kit: "qwen4exp"`, loom-kb topic `catalog-ports`) has a `memory_bytes` above the
60 % default and an SDK pin in its `llm_config.json`: the nightly installs that SDK (`ensure_sdk.sh`) and needs a runner
with the headroom (`memcheck.sh`); refresh the pin before its `expires` (loom-setup "SDK pins").

**Memory budget** (one number for the whole card; details in the loom-kb `org` topic (`kb.py route --topic org`)):
- On every regeneration pass `make_info.py build --memory-bytes N` explicitly, N being build.py's printed value for
  the regenerated programs. It is not picked up from build.py, and a carried-over old value mislabels the card (it is refused when the programs
  changed).
- The gates, the devlab-perf job and the nightly entry all use that same N.
- A memory-capped package (budget below context plus pool headroom) keeps a measured 2 GiB margin (build.py):
  with pool equal to the context and no margin, a full-context request is refused with a 503.

**Pausing a model:** list what would be done next, one step per line in a file, and republish the card only (DIR
as in step 3.2): `make_info.py build DIR --from-info DIR/info.json --status paused --next-steps FILE`,
`render_card.py DIR`, `publish_package.py upload DIR --repo loom-fun/REPO --card-only --parent-commit $sha`. The
README then ends with a "Next steps" section. `org_status` keeps the repo's action and reports `paused: true`. To
resume, rebuild with `--status active --next-steps /dev/null`. A paused card keeps its evidence; use it also for a
model dropped from the target list (reason first in the steps).

## 3. Sweep on DevLab Dispatch: missing gates, the roofline and the performance job

For DevLab-backed devices, use the elastic pool to sweep cards' gates and performance in parallel. Use the
[leased XSJ workflow](../../loom-kb/topic/xsj.md) for a device whose only lab measurement option is XSJ.

1. The card is in `.github/nightly-models.json` (card, memory, kit, llama.cpp build; step 2). Run `nightly-gates.yml`
   (it runs on schedule, or `gh workflow run nightly-gates.yml -f models=loom-fun/REPO,... -f level=full`, or label
   a PR `nightly-gates`).
   **Wait at least 2 minutes after an upload before dispatching**: runners can still fetch the previous revision of the
   programs. If a run measured old programs, re-dispatch it.
2. When it finishes, per card, in a directory holding the repo's current `model.json`, `model.json.lock`,
   `llm_config.json` and `info.json` (re-read `info.json` from the Hub right before, at a known commit:
   `sha=$(curl -s https://huggingface.co/api/models/loom-fun/REPO/revision/main | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')`,
   then `curl -L -o DIR/info.json https://huggingface.co/loom-fun/REPO/resolve/$sha/info.json`):
   - `card/pull_devlab.py loom-fun/REPO --package DIR -o ev_devlab.json`: the gates, with the run, job URL and
     runner (skips jobs that measured an older revision of the package: it ingests only jobs whose `programs_sha256` equals the package's), and the spec gate's acceptance stamped with
     the job's programs: acceptance depends on the model, drafter and text, not the machine, so a sweep on the
     published programs replaces a stale `spec_acceptance` (speed stays local-only);
   - `card/make_info.py roofline --package DIR -o ev_roofline.json` (tools venv, CPU only: reads the GGUF header, from the HF cache or over HTTP, never the weights), once
     per card or after a session changed its acceptance (a first card, with no info.json yet: add
     `--evidence ev_perf.json ev_gates.json`). A drafted row's ceiling counts the acceptance measured in the row's own
     session (perf.py, c4_steady.py), else the spec gate's, and the card says which;
   - `card/make_info.py build DIR --from-info DIR/info.json --evidence ev_devlab.json ev_roofline.json ...` (the
     repo comes from info.json, the generator commit from the checkout), `render_card.py DIR`, and
     `publish_package.py upload DIR --repo loom-fun/REPO --card-only --parent-commit $sha` (fails if another worker
     published since: re-read and rebuild).
3. A DevLab-backed device with metrics missing or measured on other programs (`sweep`, `remeasure`): measure only what is missing
   ("Fill missing evidence" below); a card with nothing stored gets one `devlab-perf` job per card (`.github/devlab/perf.json`: card, memory_bytes, kit and llamacpp from `nightly-models.json`,
   llama_spec omitted = `matched`: llama.cpp gets the card's classified drafting choice (same method and drafter, its documented n-max;
   none if the classification says none; `../../loom-benchmark/reference/methodology.md`), an explicit `llama_spec` only overrides it (`{drafter}` = the
   card's drafter, `{hf:OWNER/REPO/FILE}` a Hub file, e.g. an MTP head the card doesn't ship); variant `{"name": "card"}`, steps `perf:card:1` x3 (6 for a fast model, decode > ~100 tok/s: also job field `"repeat_rows": 3`, perf.py `--repeat-rows`), the same count of `perf:card:1:long`, `c4:card`, `llama@rocm.np1:3 llama@rocm.np1:3:long` (6 for a fast model)
   `llamac4@rocm.nodraft llamac4@rocm` (methodology rule 4; every metric = the median over sessions of each session's median sample, methodology rule 5; `r9700_jobs.py` and `strix_ab_jobs.py` write exactly this) (files `perf_llamacpp-rocm.np1_nN.jsonl`, `c4_llamacpp-rocm.nodraft_n0.txt`, `c4_llamacpp-rocm_nN.txt`); several cards go in one experiment, one job each with its own card fields), then
   `make_info.py perf --loom-jsonl perf_card.jsonl --llama-jsonl perf_llamacpp-rocm.np1_nN.jsonl --c4-loom c4_card.txt --c4-loom-load preset
   --c4-llama c4_llamacpp-rocm.nodraft_n0.txt --c4-llama-drafted c4_llamacpp-rocm_nN.txt --package DIR --source-kind devlab --run ID --url JOB_URL --device JOB_DEVICE.json
   --hrx-loom JOB_HRX.json --baseline-version llamacpp-rocm/BUILD --baseline-args "$(cat llamacpp_args.txt)"
   --fetched-programs "$(cat programs_sha256.txt)"` on the job's artifact (write JOB_DEVICE.json and JOB_HRX.json with
   `card/pull_devlab.py --identity JOBDIR --device-out JOB_DEVICE.json --hrx-out JOB_HRX.json`: the runner and the SDK
   the job recorded; `none` if absent; `--source-kind devlab` is perf's default, `--source-kind local` is refused except for a power-mode card, below), and
   rebuild the card as above. A job that measured only 4-stream loads (a fill: only the stale or missing ones, methodology rule 17) goes
   in row by row, never as the row's new latest session, so every other value keeps its own job: Loom's alone with `--c4-loom ...
   --metrics streams4 --baseline-from-info info_prev.json` (as a Loom-only job); Loom's and llama.cpp ROCm's together as above, without
   `--loom-jsonl` / `--llama-jsonl`, with `--metrics streams4` and the card's `--baseline-args`; llama.cpp ROCm's alone with `--merge-rows
   --metrics streams4 --c4-llama ...` (no `--backend`: its value replaces the baseline of the row the card shows, on the card's build);
   Vulkan's and Gufo's with `--backend vulkan|gufo --merge-rows --metrics streams4`. Each merged row records its job (`baseline_from`):
   the card names both sides' runs (the reuse note for ROCm, "streams4 measured DATE; source" for Vulkan and Gufo). `fleet/regen.py`
   does this, and refuses a job with nothing to ingest.
   **Vulkan baseline** (every card, one job each; the same workloads and `llama_spec` as the ROCm baseline): job fields
   `llamacpp_vulkan: "b12211"`, variant `{"name": "card"}`, steps `llama@vulkan.np1:2 llama@vulkan.np1:2:long llamac4@vulkan.perslot.nodraft llamac4@vulkan` (the same drafting choice as ROCm on 1-stream rows; 4 streams both ways)
   (stored ROCm and Loom rows are reused while their inputs are unchanged, rule 17); at the card's own `memory_bytes`. Ingest:
   `make_info.py perf --backend vulkan --llama-jsonl perf_llamacpp-vulkan_nN.jsonl --c4-llama c4_llamacpp-vulkan.perslot.nodraft_n0.txt
   --c4-llama-drafted c4_llamacpp-vulkan_nN.txt
   --baseline-version b12211 --baseline-args "$(cat llamacpp_args-vulkan.txt)" --baseline-sha256 "$(cat
   llamacpp_release-vulkan.sha256)" --fetched-programs "$(cat programs_sha256.txt)" --differs "..." --package DIR
   --source-kind devlab --run ID --url JOB_URL --device none --hrx-loom none` (refused if the job fetched other
   programs than DIR's; a job that measured only the 4-stream rows: no `--llama-jsonl`, add `--merge-rows --metrics streams4`, so the stored
   Vulkan session keeps its other rows), then `make_info.py build --from-info` as above. Its numbers are another job's: compare
   engines by ratios, not across runners. KV layout (`vulkan_kv`, default auto): per-slot caches, except unified (as ROCm) for DFlash servers, where b12211 aborts on per-slot caches; the unified pool makes b12211 Vulkan attend with a dense mask (no GPU fused flash attention over K/V rows), so record that as a `--differs` line too. Every server argument that differs from the ROCm baseline, or that the Vulkan
   server could not run, goes in as `--differs "setting: reason"` (shown on the card), never changed silently. Nothing in `org_status` reads it.
4. For a DevLab-backed device, use the job in step 3 to fill missing standard measurements.

## Fill missing evidence (every card update)

Evidence counts by the package's programs and served settings, not by the job that measured it (methodology rule 17), so a
card update never re-runs what a job on the same programs already measured, staged or not:

1. Read the card's setup: `.github/nightly-models.json` `bench` per GPU (absent: DevLab at the device's default power; methodology
   rule 18). A GPU set up on a local machine is measured there ("Performance on DevLab-backed devices" below), never on DevLab; a
   DevLab GPU never gets a local bench.
2. Per GPU, list what is already there: `.github/scripts/evidence_fill.py --package PKG --gpu GPU --job JOBDIR ... -o HAVE.json`
   (PKG: the package to publish, with its device preset; JOBDIR: each downloaded job artifact that ran on that GPU, e.g. the round
   that picked the build). It prints, per item (func, kernel tests, gates, profile, short and long rows, 4 streams, llama.cpp), where
   the evidence is or `MISSING`, the `--fetched-programs` file to ingest a job's evidence with (`programs_sha256_<V>.txt` for a
   variant built in the job, `programs_sha256.txt` for the job's own card), and `ADD longout` when the package raised `max_tokens`.
   Stored llama.cpp and vLLM rows are kept for the build they were measured with (methodology rule 17); a fill job re-measures only a
   stale or missing load, e.g. a 4-stream row measured one way only (rule 4 measures llama.cpp's and Gufo's with and without drafting),
   and never re-runs another engine's row only to have it in the same job.
3. Ingest what jobs already measured (step 3 above, with that `--fetched-programs`), publish the card, then dispatch only the rest:
   `device_jobs.py --device GPU --preset fill --have HAVE.json SLUG` (or `ab_jobs.py ... --preset fill --have HAVE.json`). A job with
   nothing left is not written. `device_jobs.py --build` measures a package before it is staged, device preset included (the
   built variant gets the preset `make_info.py build --fit` writes), so staging never has to come first.
4. A card with a Gufo column records its setup in its `nightly-models.json` entry, `gufo` per GPU (the job field `gufo` of the
   `devlab_perf.sh` header, plus `label` and `differs` for the ingest). `ab_jobs.py --baselines` and `device_jobs.py` then add the
   field and `gufoperf:1` / `gufoperf:1:long` after each of the new variant's rows and `gufoc4` / `gufoc4d` (undrafted and drafted
   4 streams, always in the same job: rule 4 compares them) after its 4-stream rows to every full and fill job; stored Gufo rows
   count for the Gufo release they were measured with (`gufoperf:VERSION`; its 4 streams, `gufo_c4:VERSION`, only once measured both
   ways when the entry's `speculative` is not off). Ingest them as the local recipe below does, with the entry's `label` and
   `differs`, adding `--c4-llama-drafted c4_gufo_drafted.txt` beside `--c4-llama c4_gufo.txt`: Gufo's 4-stream row is its faster
   load (rule 4). When `gufoc4d` SKIPs (`speculative` off) leave the flag off; when it ERRORs (Gufo refuses to draft 4 sessions) pass
   `--c4-llama-drafted "unsupported:REASON"` with its message. A fill job that measured only Gufo's 4 streams (`gufoc4` + `gufoc4d`)
   is ingested with `--merge-rows --metrics streams4` and no `--llama-jsonl` (as a Vulkan fill above), so the stored 1-stream rows stay;
   an entry `differs` line replaces Gufo's one stored line on its topic (`engine: ...`). `fleet/regen.py` ingests Gufo's files this way.

## Regeneration safety

- Before publishing, A/B against the card's own published programs on the same DevLab runner for a DevLab-backed device.
  For an XSJ-only device, compare both revisions within one job on the same leased host. Measure decode, decode_32k,
  prefill 1k to 32k and streams4. Bisect main when a main build loses.
- Check that the card's generator commit is on main or in a merged PR (squash merges leave PR commits off main's
  history; `org_status` flags the rest). A card built from an unmerged branch silently loses that branch's features
  when regenerated from main (decode_32k halved this way); merge the feature first or keep the card.
- A kernel path that wins at some KV-head counts can lose at others: gate paths by shape and A/B across the
  org's shapes, not one card.

## Republishing an optimized card on the same SDK

A faster package that stays on the card's SDK goes through the SDK uplift qualification, not `regen.py` (`--mode ab` needs the new
package already in staging; for an A/B use `ab_jobs.py --base-ref --head-ref --build`) and not `promote_staging.py` (it refuses repos
that carry `uplift.json`). Route: dispatch `devlab-uplift.yml` with `publish=false` on the final PR head; merge the PR; download the
run's `uplift-result` artifact into a fresh directory (`gh run download RUN -n uplift-result -D DIR`); from a clean checkout of the
measured commit run `fleet/uplift_publish.py DIR/qualification.json DIR/package --report R.json --same-sdk` (dry run), then again
with `--execute`. `--same-sdk` accepts only a passing qualification on the baseline's own SDK and creates no card tag (no SDK
moved); the upload is CAS on the qualified baseline revision. Use this route rather than re-dispatching `devlab-uplift.yml` with `from_run`: that reuse works only once GitHub lists the merged
PR for the head commit (`commits/SHA/pulls`), which it may not do.

## Performance on DevLab-backed devices

The standard performance source for DevLab-backed devices is a `devlab-perf` job (Loom with the card's programs and llama.cpp on the
same runner). The DevLab runners' SMU firmware (BIOS 1.12, SMU 0x0a640600) lowers the memory-fabric clocks (FCLK/UCLK) while the CPU is idle
(prefill -25 to -52 % if Loom parks its CPU while the GPU works). Loom is served with an active wait (`serve.sh` turns `--device=amdgpu` into
`amdgpu://?completion_spin_ns=4294967295`; `LOOM_ACTIVE_WAIT=0` opts out, for A/B only). Local runs are for development only (the optimize/port loop, kernel A/B, quick checks), and
a Loom number measured without the active wait is not comparable with a card's.

**Exception: a card whose `bench` entry names a local machine** (`.github/nightly-models.json`, methodology rule 18). The DevLab
Strix Halo runners run at 85 W; a card set up on a local machine at another power mode (the GMKtec EVO-X2 in BIOS performance mode,
`123w`; follow the entry's `notes` before starting) comes from ONE local job on that machine that measures every engine of that GPU's
table at that power, interleaved:
`WORK=DIR LOCAL_HF_CACHE=1 POWER_LOG=1 POWER_BAND="120 125" MIN_MEMAVAIL_GB=40 flock GPU.lock .github/scripts/devlab_perf.sh EXP.json JOB`
with the card's normal steps (`perf:card:1` x3 short and long, `c4:card` (and `c4:nodraft`, a diagnostic, for a drafting card), `llama@rocm.np1:1` / `llama@vulkan.np1:1` rounds,
`llamac4@rocm.nodraft`, `llamac4@rocm`, `llamac4@vulkan.perslot.nodraft`, `llamac4@vulkan`) in ABBA rounds, plus `gufoperf:1[:long]` / `gufoc4` / `gufoc4d` when the card shows
Gufo (experiment field `gufo`: its pinned container image, model file and drafter; see the `devlab_perf.sh` header). When `--baseline-model-sha256` matches the card's GGUF, the card says "same file". Gufo has its own margin column and the best llama.cpp margin uses only llama.cpp backends. Ingest each engine
with `make_info.py perf --source-kind local --power-mode 123w --power-evidence OUT/power_steps.json --run JOB --device DEV.json`
(DEV.json names the machine; Vulkan and Gufo with `--backend vulkan|gufo`, Gufo also `--baseline-name Gufo --baseline-model
OWNER/REPO/FILE --baseline-model-sha256 SHA --baseline-label "Gufo (UD-Q4_K_XL)"` and `--differs` lines for its drafting), the
roofline with `make_info.py roofline --power 123w`. A further llama.cpp configuration (the `.mmap` step modifier, `-lm mmap`) is
ingested per backend with `--backend rocm-mmap|vulkan-mmap` and ONE `--baseline-label` for both: the card shows it as one margin
column (the faster backend) outside the best llama.cpp margin, and a local table states its power limit. Gates still come from DevLab (final preset), and the other GPUs' rows keep their
DevLab sources (labelled so on the card).

Card validation checks the assembled table, including ROCm rows from `--baseline-from-info` and carried Vulkan or reference-engine
columns. If any displayed timing comes from a named local power mode, all displayed timings for that GPU must come from the same
local job and power mode. When switching back to DevLab, replace the local baselines with DevLab measurements or remove their columns.
