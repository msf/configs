# Benchmark methodology: the one normative reference

Every card number, report and "Loom vs llama.cpp" claim follows these rules. The numbers are data in `methodology.json` next to this
file (a test checks that the numbers stated here match it). Other skills link here and summarize at most
two or three lines; if they disagree with this file, this file wins and the other text is a bug. Code: `scripts/card/matched_spec.py`
(`TIE_BAND`, `outcome`, `tally`, `rule_violations`) and `data/drafting_classification.json`; tests: `scripts/card/test/check.sh`.

## Contents

Drafting (rules 1-2); which configuration each row runs (3-6); reading the result (7-9); card text and publishing (10-12); A/B verdicts and evidence (13-14); safetensors cards (15); reference engines are invariant inputs (16); unchanged inputs keep their measurements (17); a non-default power mode re-measures every engine (18).

## Drafting (one choice per model)

1. **One drafting choice per model, used by both Loom and llama.cpp (ROCm and Vulkan).** In order: an MTP head in the card's own
   GGUF (`nextn_predict_layers`), else a DFlash drafter/assistant published for this exact model by its maker or Z-Lab (or a
   faithful GGUF conversion of that release), else no drafting. Never n-gram (opt-in experiments only, never on a card). Never a
   drafter trained for another model. Provenance you cannot verify means no drafting. Decided by availability, never by which
   engine is faster. Source: `data/drafting_classification.json` (+ `.md` with the provenance links). *Why: a speed-picked
   configuration is best-of-configurations in disguise.*
2. **Draft depth is per engine and need not match.** Loom: its tuned depth. llama.cpp: the drafter's documented
   `--spec-draft-n-max`, else llama.cpp's default. Both are recorded on the card. *Why: depth is engine-specific; tuning llama.cpp's n-max moves its geomean 0-6 % against the default, mostly noise.* (`pick_nmax.py` and the `:N` n-max
   steps stay as a diagnostic, not a card input.)

## Which configuration each row runs

3. **Single-stream rows (decode, decode_2k, decode_32k, prefill_1k..32k): each engine is loaded once with that choice for all rows.**
   Runtime-adaptive behaviour a real user also gets is allowed (Loom's `ctx_max` / `occ_min` gates). No per-metric load-time setting
   changes, no best-of-configurations. *Why: a user loads a server once.*
4. **streams4: drafting is used when it is faster.** Each engine serves 4 parallel requests.
   Loom serves its shipped preset; the preset's drafting gate decides whether it drafts at 4 streams (`draft.gate.occ_depth`, the
   occupancy gate), so the gate is what has to be right: the job also runs the same package with drafting off (variant `nodraft`,
   `draft_depth` 0, a diagnostic), and a preset whose gate picks the slower load is a finding to report, never a reason to show
   the other load. llama.cpp is measured with and without its drafting flags on a 4-slot server (`llamac4@rocm` and
   `llamac4@rocm.nodraft`, the same for Vulkan) and the card uses its faster load and names which. A server that cannot draft with
   4 slots stays undrafted and the card says why ("Not supported / not measured"). An engine measured one way only says so.
   *Why: a user serving 4 requests gets the faster of the loads the engine ships with; a fixed undrafted rule understates an
   engine whose drafting wins at 4 streams.*
5. **Fair measurement.** Same GGUF, same runner and job, same prompts (nonce'd; no prompt-cache reuse), Loom with the active
   wait, timing source disclosed (Loom client-side, llama.cpp server `timings`), one pinned llama.cpp build per backend. Compare
   engines only within one runner/job (ratios, never across runners). Standard measurements use DevLab where it has a runner for the device.
   For a device whose only lab option is XSJ, run `kb.py route --arch <model-arch> --device <device> --topic xsj`.
   **Sampling, identical for Loom and llama.cpp (ROCm and
   Vulkan): every metric is the MEDIAN over sessions (rounds); a session's value is the median of its samples.** A session is one
   serve session of the engine (a llama.cpp round: one `perf.py` run). A fast model (published or expected decode above ~100
   tok/s) gets 6 sessions, and `perf.py --repeat-rows 3` measures decode_2k, decode_32k and prefill_8k three times per session
   (median of 3 samples); every other model, and every other row, 3 sessions of one sample. streams4 is the median of its
   `c4_steady.py` runs (a session's runs, then the median over sessions). The Strix A/B uses the same code
   (`make_info.loom_sessions`, `card_lib.sampling_plan`). The card says which method each value was measured with
   (`aggregate: "median"` on the session; a session without it was measured earlier as the mean of N rounds and is never
   relabelled). *Why: a fast model's rate is bimodal per serve session and a mean follows the outlier.*
6. **A backend that cannot run the chosen drafter: that cell is "not supported" with the reason.** Never substitute another
   configuration. *Why: a substitute is a different comparison.*

## Reading the result

7. **Outcome per row against the better llama.cpp backend**: win > +3 %, tie within +-3 % (`TIE_BAND`, the measured same-runner
   noise), loss < -3 %. Not-supported and unmeasured cells are neutral. Cards and reports give three counts: wins every row,
   wins or ties every row, loses at least one row. Report the honest count; integrity beats win count.
8. **Correct means every required gate passed on the live programs (`programs_sha256`).** A gate stamped with another build renders
   "not re-run on this package", never as a pass. A card with a failing gate is published as such; gates are never loosened.
9. **Roofline.** Acceptance counts only from the displayed session on the current programs; missing or 0 acceptance gives the
   single-pass ceiling for that row; streams4's single-pass bound is the shared-experts one for MoE; a drafted streams4 row is
   that bound × (1 + its own session's acceptance × the depth its verify passes check, the occupancy gate's), so it never sits below it; no ceilings for rows
   beyond the native context; a value above its ceiling gets a footnote, never a tuned number (`loom-roofline`).

## Card text and publishing

10. **Card text.** A public card holds only what `render_card.py` generates, plus short caveats. Allowed: the title and first
    paragraph (with "Learn more on the Loom ecosystem website"), Quick start (pinned install, `loom-fetch`, `loom-serve`), the
    performance table with its generated Methodology bullets (5-8, same template on every card: what is compared, the drafting
    choice and each engine's depth, each engine's 4-stream load, what the rows mean with the tie band, the server arguments, every "not
    supported" cell with its reason, the measurement sessions) and footnotes, Features, Correctness (a gate without evidence says
    "no evidence"; one measured on other programs says "not re-run on this package"), Files, versions and sources, and, only for
    a paused card, Next steps. `REPORT.md` is generated from `info.json` (never attached or hand-written). Never hand-write a
    paragraph, and never put history in text: no "I/we", "tried", "previously", "ruled out", ideas, run/PR/agent chatter, local
    paths, or what a card does not do beyond the standard. A caveat is one short factual line (`differs`, at most 240 characters,
    one sentence): `not supported: <reason>`, `MTP head present but not yet supported by Loom (<reason>)`, `llama.cpp loads <repo>
    (a conversion of the same <drafter> drafter)`, a gate not run / not re-run. `card_lib.free_text_errors` (run by `validate`,
    `render_card.py`, `publish_package.py upload`) and `card/test/check.sh` enforce this. The hrx-loom install is pinned to the
    version the card recorded.
11. **Publishing.** `make_info.py build PKG -o PKG/info.json` (always `-o`), `publish_package.py upload ... --parent-commit SHA`,
    then fetch the live `info.json` and confirm the new session id (`performance.sessions[-1].source`) and the gates'
    `programs_sha256` equal the package's before saying "published". Publish partial progress; never fake a cell.
12. **Cards for two GPUs** (`loom-card/3`: Strix Halo `strix-halo`, gfx1151; AMD Radeon AI PRO R9700 `radeon-r9700`, gfx1201, 32 GB).
    Every rule above holds per GPU: each GPU has its own table, measured in one job on one runner of that GPU (never compare or
    mix values across GPUs), its own llama.cpp ROCm and Vulkan baselines on that runner, its own roofline (`roofline.py --device`:
    `strix-halo`, `radeon-r9700s` for the R9700 DevLab runner) and its own gate evidence. Evidence names its GPU (`make_info.py
    perf|gates|roofline --gpu`; else the GPU its source device names, else Strix Halo). The package is the same on both: one
    `model.json`, the context is native on a GPU with room for its KV cache; on a GPU whose memory holds less (`--fit`: weights + KV
    + 2 GB must fit the GPU's memory), the GPU's own serving (`device.json` `card.serve_args`: `--pool_backing=fixed` on Strix Halo and the R9700) commits the preset's pool eagerly, the preset's `context_capacity` is what that GPU holds, the card states the context served there (`served_context`)
    and a row or gate that needs more context than that (`decode_32k`, `prefill_32k`, `golden`'s 32k documents) reads `doesn't fit` in every column of that GPU (Loom, llama.cpp, roofline): an accepted outcome, not a failure and not "no evidence". The R9700's pool is 34.0 GB (the board reports 31.86 GiB). A package that does not fit a GPU's memory is that GPU's `unsupported` state (one factual
    line). A GPU without results for this package is `not_measured` (one factual line, no numbers copied from another package or
    program). Publishing goes to one org (`publish_package.py upload --org`, default `loom-fun`); the staging flow uses `--org
    loom-fun-staging` with the same repo names, and a card whose `info.json` repo is another org is refused.
13. **A/B verdicts use a band per row** (`methodology.json` `rows`; same runner, ABBA, medians of sessions; for unchanged inputs only to confirm a row that moved, rule 17). A row PASSes when its new/old
    ratio is within the band; there is no geomean: a gain on one row never pays for a loss on another. Not the card's tie band (rule 7),
    which stays +-3 % on every row. Bands (+-, and the ratio below which a 2+2-session canary rejects):
    <!-- bands -->
    - prefill_8k, prefill_16k, prefill_32k: +-2 %, reject below 0.95
    - prefill_1k, prefill_2k: +-3 %, reject below 0.94
    - decode: +-3.5 %, reject below 0.92
    - decode_32k: +-3 %, reject below 0.92
    - decode_2k, streams4: +-4 %, reject below 0.92
    <!-- /bands -->
    The bands were checked on true A/A pairs (same programs on both sides, `band_calibration_aa` in `methodology.json`): a row whose A/A
    spread exceeded its band in more than 5 % of pairs was widened. A ratio within 2 points of its reject threshold extends 2+2 sessions to 6+6. `strix_ab_compare.py --band X` forces one flat band.
    Acceptance rows are informational: reported, never a rerun or out_of_margin verdict alone. The ratchet's two runs may be concurrent replicas of one submission (`ab_jobs.py --replicas 2`) on different runners (`promote_check.py` records the runner names; one runner twice = two session sets, said so); the rule is unchanged. `--sequential` extends 2+2 to 6+6 inside the job. **Runner health:** an OLD side >10 % off the published card (Strix: loom-fun; R9700: staging) on any decode/prefill row (`runner_guard`) makes the run `degraded_runner` (compare verdict `rerun`): never a promotion or a regression; rerun on another runner.
14. **An unchanged default path keeps its evidence.** When `fleet/stage_equiv.py` proves a package's default-path stages identical to the measured one's, `make_info.py equivalent` carries that GPU's performance rows (the card names the proof); any other change re-measures.
    Host logits are the gates `logits` and `gufo` (`devlab_perf.sh` steps `logits:V`, `gufo:V`), never a performance row. The `logits` gate's llama.cpp comparison follows the golden (`logits_check.py`): top-1 equal per step (a divergence is judged by `near_tie` and ends that prompt); the other top-5 tokens both engines list agree within a tolerance by probability (larger p >= 0.5: 1.0 nat, >= 0.01: 1.5, >= 1e-4: 3.0, below: not compared), tiers set from the measured differences of one GGUF through the two engines' quantized matmuls (small dense <= 0.7 nat; mid-size/MoE 1.2 at p~0.1, 2.7 at p~1e-3); token spellings are normalized (special tokens, a sentencepiece piece's leading space) and tokens that print alike count by their best entry; llama.cpp's references are recorded and its server stopped before Gufo loads.
15. **Safetensors cards (a package whose `llm_config.json` has `source.kind` safetensors; owner decision).** llama.cpp cannot read the checkpoint, so the card has no llama.cpp rows (ROCm or Vulkan). Its baseline engine is vLLM ROCm on the same DevLab runner, with the same prompts and requests, out of the box (`vllm serve` plus `--max-model-len` and the card's drafting as `--speculative-config`, nothing else), both engines timed by the client. Rules 1-7 hold with vLLM in llama.cpp's place: the same drafting method (each engine its own depth), streams4 by rule 4 (vLLM's 4 streams are measured undrafted only, and the card says so), a win/tie/loss per row against vLLM. A device the package is not a target of (a weight format's `target_families` in `quant/<format>/format.json`: `mxfp4s` is the FP8-WMMA family rdna4) gets no job and no rows; the card says `not_a_target` with the reason. If vLLM cannot serve the checkpoint on the runner, the baseline column says so with the reason, never another engine in its place (`methodology.json` `safetensors_cards`).

16. **Reference engines are invariant inputs (owner decision).** The reference outputs of the gates (vLLM for a safetensors card, llama.cpp for a GGUF card) do not depend on the Loom build. They are recorded once, keyed by the engine version, the checkpoint revision (or GGUF) and the request (prompt set, gate set, sampling parameters: `bench_common.llama_completion`), stored in the repository (`.github/devlab/reference_cache/<org>__<repo>__<engine>.tgz`, `skills/loom-benchmark/scripts/reference_cache.py`) and restored by every `gates` step of `devlab_perf.sh`: a gate job loads the reference engine only for a request that is not cached (a changed key input), records it, and the PR that changed the key input merges the new entries into the store. The vLLM baseline rows (rule 15) are measured at the start of a campaign (orientation) and in the final card job (the same-job rule of the published comparison); iteration rounds never run vLLM or llama.cpp (`job_presets.py` `iterate`: perf only; `final`: gates once on the winner).

17. **Unchanged inputs keep their measurements (owner rule).** A stored row stays valid, and is reused, while every input it measured is unchanged, on the same GPU type (`strix-halo`, `radeon-r9700`, ...; any runner of that type): the model files (the GGUF, its drafter or MTP head, and for Loom the package programs), the engine binary (the llama.cpp build tag per backend, ROCm and Vulkan; the hrx-loom version), and the run configuration (llama.cpp server flags and drafting classification, Loom preset and wait mode). Never re-run a row only to have it "in the same job". An SDK or package change re-measures Loom only, never llama.cpp; a card reuses its stored llama.cpp rows; an old-vs-new A/B compares against the old package's stored rows and runs a same-runner ABBA job (rule 13) only to confirm a row that moved beyond its band (`methodology.json` `rows`). The card names each side's run and date, so a cross-job comparison is stated. Re-measure only when an input changed, the stored row came from a `degraded_runner`, or the row was never measured. Loom rows and gates are keyed by the package's programs (`programs_sha256`) and the settings the GPU serves them with, not by the job or the org: a row or gate measured in any DevLab job on a build with the same programs, served settings and SDK counts for the card, including a build measured before the package was staged, and a card update measures only what the card still lacks (loom-fleet `publish.md`, "Fill missing evidence"). A changed setting that no measured request depends on (a higher `max_tokens`) keeps every row and gate; only the check of that setting runs.

18. **Each card measures its rows in one recorded setup, and a card measured at a non-default power mode re-measures every baseline at that power, in the same job (owner rule).** Where a card's rows are measured is recorded per card and GPU in `.github/nightly-models.json` `bench` (a named local machine, its power mode, notes for whoever measures); a GPU it does not name is measured on DevLab at the device's default power. Every update re-measures in that setup and no other (a DevLab card never gets a local bench, a 123 W card is never filled with DevLab rows); `make_info.py build` stamps it into `info.json`, the card states it above the table, and `card_lib.validate` refuses a row from another setup. Changing a card's setup is the owner's decision. The platform power mode is an input of every row (rule 17): a Strix Halo in BIOS performance mode (~123 W sustained, local GMKtec EVO-X2) is not the DevLab runners' 85 W mode, so no row measured at another power (a stored DevLab llama.cpp row, an older Loom session) may sit in that GPU's table. The one job (`devlab_perf.sh` with `LOCAL_HF_CACHE=1 POWER_LOG=1`) measures Loom, llama.cpp ROCm and Vulkan (and any further engine shown, e.g. Gufo on its own model) interleaved, logs package power and GPU clock through every step (`power_steps.py`: median W / GHz per engine; steps outside the band are stated), and is ingested with `make_info.py perf --source-kind local --power-mode MODE --power-evidence power_steps.json` (refused without them). The card names the machine, the power mode, each engine's measured power and the DevLab runners' mode; the roofline of that GPU uses the same mode (`make_info.py roofline --power MODE`, spec peak shown). Other GPUs' rows keep their DevLab sources.

Local qualification (`qualify.sh`, `llama_spec_tune.py`, `tune.py`) is a development loop: its tables guide the optimizer, are
not card numbers, and may try configurations the card rule excludes. Audit a card with `matched_spec.rule_violations`.
