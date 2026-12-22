# Topic: optimize-loop (mechanics of the measure / ablate / change / verify loop)

## Contents

- Fast iteration (the budget is short)
- Steps 2 and 3: ablation and one change
- Profiling: per-kernel device time of a whole model, counters
- Ablation: known distortions
- Local pre-flight (no GPU): programs, compile report, ISA
- Pricing a design: measured kernel-to-model conversions
- Step 4: kernel A/B test
- Step 5: end-to-end gates
- Step 6: measure again and record
- Pitfalls: busy GPU, prefix caching

## Fast iteration (the budget is short)

- Build each variant into its own package dir with its own `--model-id`, and serve the
  baseline and the variant in ONE loom-serve (`serve.sh NAME PORT amdgpu MEM a/model.json
  b/model.json`), then alternate requests: an interleaved A/B is both faster and more
  reliable than restarting servers between runs. Use `--context 8192` for A/B packages
  (faster to serve, same kernels) and rebuild the winner at full context for the gates.
  Give that server headroom: `--memory_bytes` well above the sum of build.py's per-package
  figures (a tight budget skewed an A/B by model order).
- Generator switches (env vars) make a variant a rebuild, not an edit: try those first.
- **Live variants** (documented, hrx-system `loom/docs/src/serving/workflows/live-model-development.md`; not yet used here): with
  `definition.variant_capacity >= 4` and `checkpoint_capacity >= 1` in the model document, `POST /v1/models/variants` stages a
  complete native provider set (the programs, not prepare/control) against a ready registration, `/v1/models/variants/select`
  switches it model-wide at an epoch boundary without reloading weights, and `X-Loom-Checkpoint` pins a continuation so both arms
  start from the same state. The variant must keep stage bindings, control VM, weights and state layout.
- `perf.py` takes 1–3 min; for a decision on one metric, time just that metric
  (e.g. `bench_common.stream()` on the decode prompt, 3–5 interleaved rounds) and run the
  full `perf.py` only on the build you keep.

## Steps 2 and 3: ablation and one change

- **Per-kernel time first, ablation to confirm.** The HAL's dispatch statistics give every kernel's device time in one
   session (next section); hardware counters, executable traces and device metrics are UNIMPLEMENTED on gfx1151 and gfx1201.
   For a counter-like question (what does this kernel wait for?), or to cross-check a profile row, launch a kernel twice
   (or skip it) and measure end to end (read "Ablation: known distortions" first): `"${LOOM_SKILL_DIR}/../loom-optimize/ablate.py" PKG pkg_abl '@attn_decode'`
   writes the copy with its own model id; serve both in one loom-serve and run
   `ab_perf.py URL <id> <id>-abl-<name>`. The delta is that kernel's cost. Wrong outputs
   are fine for an ablation build; never ship one.
- **One change per variant** in the generator (kernel shape, fusion, tiling or dispatch), so its A/B attributes the gain; design the layer's data flow
   first (fused by default, `method/decisions.md` section 2) and take the change from that design, not from a single kernel's profile row.
   Keep the old variant behind an env switch (like `GEMM_SKIP_PADDING`, `GEMM_N_FASTEST`,
   `FLASH2_KT`; both GEMM switches are on by default, `=0` turns one off).

## Profiling: per-kernel device time of a whole model (devlab-perf step `profile:V`)

`loom-serve --device_profiling_mode=dispatch-events,executable-metadata --device_profiling_flush_interval_ms=5 --print_device_statistics`
makes the HAL time every dispatch on the device and print, at a graceful shutdown (`stop.sh`, SIGTERM), one row per kernel:
`dispatch NAME count=N total=T avg=A` (stderr, the serve log). Without `--device_profiling_mode` the flag prints queue-level rows only
(`dispatch_function_total=0`). **The flush interval matters**: each queue keeps 4096 records between flushes, a prefill dispatches
thousands of kernels per second and the rest is dropped (`dropped_records=N` in the output).
`devlab_perf.sh` step `profile:V[:probe,pf2k,pf8k,dec]` serves V once per scenario (so each table holds only that scenario's
requests), drives it with `profile_requests.py` and writes `out/profile_V_<scenario>.{md,json,serve.log}` through `profile_stats.py`
(families: `profile_families.json`, first regex that matches a kernel name wins; ms/token = total over the tokens the scenario
processed; decode adds ms per verify step from the draft counters). Compare the table's `busy` with the request `wall` for launch/idle overhead (2 % on the MXFP4 card); this says only that launch gaps are small, not that fusing cannot help: read the table's bytes per kernel for what crosses DRAM (`method/decisions.md` section 2).
Two sessions with the same number of requests but different prompt lengths separate per-token cost from per-request fixed cost
(a request that asks for 2 tokens also runs a decode step). One-time kernels
(`g_prep*`, first-use) are in the totals of the first request: they have their own family. A standalone `rocprofv3` does not apply:
the `amdgpu` device is the native libamdf driver, not ROCr.

Per-kernel timing of one kernel in isolation: `loom-benchmark --profile-final-batch=true` (`profile_replay` rows; devlab-kbench).
Compile-side facts without a GPU: `--compile-report=details` (spills, register pressure, instruction mix, `target_capability_rows`:
gfx1201 `matrix_fp8_native_kind` / `matrix_bf8_native_kind` = `unscaled`, `matrix_fp4_native_kind` = `none`).
`--profile-data=counters|counter-ranges|device-metrics|executable-traces` on gfx1201 (kbench suite `prof_counters_r9700`, run
43803638485, hrx-loom 0.1.0, `profile.c:636`) and on gfx1151 (SDK 0.3.0, `profile.c:633`): every one returns
`UNIMPLEMENTED; unsupported GPU profiling data families 0x10 ...`; the run does not fail, the decoded rows are `state: unavailable`. A named counter
(`--profile-counter=SQ_WAVES`) with `counters` exits non-zero with the same error. Not a flag problem: the HAL lacks these families (topic `sdk`).
`--device_profiling_filter_function=<glob>` limits the heavy per-dispatch records to matching kernels (fewer `dropped_records`).

## Ablation: known distortions

Doubling or skipping a kernel answers "what does this kernel cost" only when the second launch behaves like the first. Measured traps (R9700):
- **Caches.** The second launch of a weight matvec reads its weights from the 64 MB MALL / L2 the first one filled: doubling under-states
  a bandwidth-bound kernel. Compare a doubling row with the HAL profile of the same build; they agreed within ~10 % on
  the prefill producers and disagreed on the matvecs.
- **Power.** A variant that computes on zeros or skips its math draws less power and lets the rest of the GPU clock higher: zero
  operands made the fp8 WMMA GEMM 14-17 % faster on a power-capped card. An ablation that removes work is an upper bound.
- **State.** Doubling a non-idempotent launch (in-place updates such as `silu_mul`, the speculative-accept kernels, the head select of a
  verify, an in-place RoPE) corrupts the state: drafted acceptance fell to 0.00-0.27 and the row was void. Normalise a drafted row by tokens per step (`step ms = 1000 (1 + depth x acceptance) / tok/s`) and drop any variant
  whose acceptance moved.
- **Matching.** A dual-target build launches through `template.apply<@selN_...>` lines: a regex on the bare kernel launch matched nothing.
  `devlab_perf.sh` prints `ablation: doubled N launches`; check N before reading the row.
- **Coverage.** Double every launch family, not the suspects (a pass naming only GEMM, GDN, producers and attention left 12 % of a
  prefill unexplained). Only the sum over families says what is left.

## Local pre-flight (no GPU): programs, compile report, ISA

- **Programs.** `loom-opt PKG/program/<file>.loom --pass=canonicalize > /dev/null` over every generated program file of every variant
  parses and type-checks the launches in about a minute on the CPU (TYPE / SYMBOL errors that otherwise surface on the runner). Command-program lowering itself is first seen on a GPU (topic `sdk`).
- **Workflow failure propagation.** A benchmark child piped through `tee` must enable pipefail (GitHub Actions:
  explicit `shell: bash`). Default `bash -e` can report success when the child fails and `tee` succeeds; inspect
  every expected correctness assertion and raw timing record before accepting a green workflow as evidence.
- **Compile report.** `loom-compile K.loom --root=@K --target=amdgpu:gfx1151 --output=K.hsaco --compile-report=summary
  --compile-report-output=K.json` (well under a second), then read it with `loom-compile-report show K.json` (residency tier and the
  limiting resource with the units to the next tier, wait actions and full drains by reason, per-load lane geometry dense/gapped,
  LDS bank-service rounds per access, barrier realization, instruction mix), `loom-compile-report suggest K.json` (cited findings:
  `amdgpu.residency_cliff`, `amdgpu.lds_bank_service`, `amdgpu.pipeline_copy_waits`, `scf.compare_pipeline_depth`, lowering expansions;
  `--expand ID|all`) and `loom-compile-report diff base.json cand.json` (strict identity: same root, target, config). On the Qwen4
  Strix `g_attention_flash2` (SDK 0.3.0): 200 VGPR, 8 above the 7 -> 8 waves/SIMD tier; 16/16 `vt_tile` `ds_write_b16` sites
  bank-conflicted (2x service rounds); 70 full wait drains; 40 WMMA, matching `llvm-objdump` (40 `v_wmma`, 205 `s_waitcnt` = the
  report's 205 wait actions). Findings are hypotheses, ordered by static evidence, not by runtime benefit; time the change.
  Use it to price a hand-written conversion or a prologue before wiring it (an integer-bit f32 -> e4m3 conversion measured 54 VALU
  against 21 for the SDK's per 4 values, and was dropped without a run).
- **ISA.** `loom-compile --format=amdgpu-hsaco` writes the code object; ROCm's (or TheRock's) `llvm-objdump -d --mcpu=gfx1201` (the target
  of the device) disassembles it and `llvm-readelf --notes` gives VGPR, LDS and scratch. Count WMMA / SALU / VALU / waits per loop step
  and read where loads are waited on before spending a kbench round; a schedule annotation (`scf.for pipeline(N)`, split barriers)
  is checked here first (both were rejected from the ISA on the fp8 GEMM). With a GPU (not pre-flight), `loom-benchmark ...
  --artifact-bundle-dir=D --artifact-bundle-policy=full` also writes the SDK's own listing, `D/target_listings/*.amdgpu-assembly`.
  Fewer instructions is not speed by itself: a kernel that is not issue-bound does not get faster (device node, prefill).

## Pricing a design: measured kernel-to-model conversions

What a kernel-level gain became end to end (R9700, MXFP4 27B card): the rule is gain ~ the family's profiled share x the
kernel's reduction, minus what the fused kernel takes on.
- A fused verify FFN producer, -4 % in kbench on a family that is ~4 % of the drafted step: tie end to end.
- A fused GDN prefill, -31 % on its family in kbench, -37 % in the model, on a family that is ~9 % of prefill: +2-3 % prefill.
- A store GEMM -5..-7 % in kbench on about half of the GEMM time: +1-2 % prefill.
- Fusing a residual add into a GEMM epilogue removed 0.0084 ms/token from the producer and added 0.0072 to the GEMM: net +0.2 %. Judge a fusion by the sum of both kernels in the profile.
- Removing a write no kernel reads (an operand copy the consumer never loads) gave +8-10 % for a flag argument: audit every
  store of a hot path against its readers before designing new kernels.
- A technique ported from a leader is expected to keep the leader's measured net when the design is the same: a deferred recurrent-state fold that the
  source measured at ~0 tied here as well. A different design (fusion, device, shape) re-opens it.

## Step 4: kernel A/B test

4. **Kernel A/B test.** `python "${LOOM_SKILL_DIR}/../loom-optimize/ab_kernel.py" OLD/program/llm.loom
   NEW/program/llm.loom KERNEL ab.loom-test` puts the old kernel next to the new one
   as `KERNEL_old`; its docstring has a case skeleton. Launch both on identical
   inputs in a `check.case` and compare with `check.expect.approximate`. Include a
   **negative control**: an assertion that the output is not the initial fill,
   because two kernels that both write nothing agree. Put it in a separate case that
   is expected to fail and run `loom-test ab.loom-test --device=amdgpu
   --xfail=@ab_negative_control=EXPECT/003`; the skeleton in ab_kernel.py shows it. Use the real shapes, including edge counts
   (t=1, t=4, t=63/64, a partial last tile, mixed-sequence tiles, the full context).
   Run it with `loom-test` (see the cookbook in `loom-port-llm/reference/`).
   **Serving-shaped cases.** The runtime packs prompt rows, decode anchors and speculative verify spans into one epoch, out of packet
   order, with gaps and stale packets and with more configured spans than live ones; a kernel tested only on one clean span passed its
   kbench and failed the consistency gate (fused GDN). Give every new kernel a case in that shape. Reference
   quantizers mirror the hardware's sign of zero (e4m3 -0 is 0x80), and each new case draws from its own random generator (a shared
   stream shifted the data of every later case and failed an unrelated test). When a generator rewrites another program by text
   pattern (the verify program derived from advance), count the rewrite's anchors per branch in the derived program.
   **No local GPU free?** A/B kernel timings on DevLab with the `devlab-kbench` workflow: put the
   self-contained bench files (kernel plus a `check.case` and `check.benchmark`, kernels named `k_*`) in
   `.github/devlab/kbench/<suite>/`, list them in `.github/devlab/kbench.json` (first file is the baseline), push a
   branch and add the PR label `devlab-kbench` (`gh api -X POST repos/OWNER/REPO/issues/N/labels -f 'labels[]=devlab-kbench'`).
   Each suite runs its variants interleaved on one runner and publishes a median-ms table with % vs base as a step
   summary and artifact. Timing only: keep correctness checks in `loom-test`. See `.github/devlab/kbench/example/`.
   `devlab_kbench.sh` runs one loom-benchmark process per variant and repeat. From `--help` (not yet run here): one process can
   interleave candidates of one module, `--compare=@base,@cand --interleave=ABABA|round_robin --repetitions=N --sample=0`, and it
   rejects candidates whose materialized inputs differ; `--input-ring-count=1` times hot reuse, the default ring rotates ~32 MiB.

## Step 5: end-to-end gates

5. **End-to-end gates.** `LEVEL=dev gates.sh PKG URL GGUF BENCH_DIR` (`loom-benchmark`):
   - `consistency.py`: concurrent outputs must equal sequential outputs, and a prompt repeated
     alone must repeat exactly. This catches mixed-tile, padding and race bugs that single
     requests never hit.
   - `agent_golden.py`: the multi-turn tool loop (rendering, history reuse, stop tokens; thinking
     on and off).
   - `compare.py` on 12 short prompts and the 1k/2k goldens. Every divergence must be a near-tie
     (the compare rule, `bench_common.near_tie`).
   - a light touch of the rest: 2 images, 5–6 short drafted-vs-undrafted requests, sampling
     semantics.
   The llama.cpp goldens come from the cache `qualify.sh` filled, so this costs only the Loom
   side (a few minutes; `loom-benchmark` has the measured times). When to gate, which level, and what to do on a failure: `method/decisions.md` section 5.

## Step 6: measure again and record

6. **Measure again** on the same workloads. Run `perf.py` from `bench/` with a
   label for the build (add `--reverted` if you discard it). It logs the result
   and prints the controller verdict by itself (what to do with each verdict, and the keep rule: `method/decisions.md`
   sections 4 and 6). Commit a kept change with the numbers in the message. Keep the work dir (cfg.json, any
   generator copies you modified, the bench/ logs) under git: run `git init` once
   in the work dir, and gitignore everything big or regenerated: `pkg*/ ktest*/ gguf/ tok/ llamacpp*/ state/
bench/llama_cache/`. If the user doesn't
   want commits, skip git and rely on `bench/decisions.jsonl` plus a copy of each kept
   generator (`starter_<label>/`); `perf.py` then logs commit `-`.
   When you change the starter's generators, make a kit in the work dir first
   (`loom-port-llm/reference/apply_example.sh starter W/kit`: a plain copy cannot find the SDK pin) and edit it.

   Record design choices, including the rejected options and their numbers, in
   `bench/decisions.jsonl`, one JSON object per line (report.py renders it):
   `{"ts": "...", "decision": "prefill chunk", "chosen": "2048", "rejected": [{"option": "4096", "measured": "1k -12 %", "why": "slower short prefill"}]}`.

## Pitfalls: busy GPU, prefix caching

- **A busy GPU makes single runs meaningless** (check `pgrep -a 'loom-serve|llama-server'`):
  the same build swings 30–50 %. A/B interleaved (Fast iteration, above) with
  `"${LOOM_SKILL_DIR}/../loom-optimize/ab_perf.py" URL MODEL_A MODEL_B --metrics decode,prefill_1k,prefill_2k --rounds 5`:
  medians, B/A and a WINS/LOSES/TIE verdict against the noise band, logged to `ab_log.jsonl`. Always
  include the shortest size you report (a chunk size that won at 2k/8k lost 12 % at 1k on flint).
  Measure llama.cpp right next to the final Loom run, and say in the report that the GPU was shared.

- **Prefix caching.** Start every timed prompt with a nonce, as `perf.py` does.
- Lazy weight load, stale servers on the port, server- vs client-side timing and near-tie
  noise: see the `loom` hard rules and `loom-benchmark`.
