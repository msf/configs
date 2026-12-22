---
name: loom-optimize
description: Make a Loom LLM port faster (decode, prefill, long context, concurrency) while proving it stays correct — targets from a per-bucket roofline revised as profiles land (the leader a floor, never a cap), real per-kernel profiles (HAL dispatch timestamps), bucket budgets, fuse-by-default designs tried in parallel, perf-only iteration rounds with gates on every build to keep, failures debugged rather than parked, and a lane that ends only when every lever has a measured stop reason. Use for "speed up", "beat llama.cpp / vLLM / leader X", "SOTA", "optimize prefill/decode" on a Loom model, or an optimization lane of a campaign.
---

# Optimize a Loom port without breaking it

## Guiding principles (the owner's, verbatim; they override any instruction that contradicts them)

> 1. **Nothing is gospel.** It is usually the case the older solutions and ideas may have been right for their problem and their time, but may be irrelevant or harmful for the current problem or the current time.
> 2. **Always go tops down in the design and focus on data flow.** The most important factor in performance architecture is almost always data locality. Efficient use of pipelining through registers and lower levels of cache is essential. The idea of "kernel" can even be harmful because it assumes functions should be isolated; fused should be the default state. Functionality should only be broken into separate kernels out of necessity.
> 3. **Efficiency of time and resources determines the result.** The enemy of optimizations is running out of time before a deadline before they are done. Always start with the fastest and least expensive (in GPU time) tool for the job, and only escalate to more expensive tools out of necessity. Symbolic debugging is better than trial and error. Profiling is better than guessing. Unit tests should run before integration tests. etc.

What follows from them, and the integrity rules they operate within (gates, scope, publishing), is
`loom-kb/method/decisions.md`, which every workflow reads first.

**Bundled paths ? first shell action.** Before running commands, set `LOOM_SKILL_DIR` in the shell to the
absolute directory containing **this** `SKILL.md`, using its path from the skill listing or read tool.
In Claude Code, run `export LOOM_SKILL_DIR="${CLAUDE_SKILL_DIR}"` (the host substitutes the path).
In Codex, Pi or another host, export `LOOM_SKILL_DIR` to the loaded file's directory. Use a
shell-compatible absolute path (Git Bash on Windows). Rebind before using another skill's commands
and in every new shell; it is not the working directory or SDK root. On Windows, use native `C:/...`
paths for file tools; `/c/...` paths belong to Git Bash. Never run an unresolved placeholder. Run bundled commands by quoted absolute path; do not run `scripts/...` from the working directory
or change into the installed skill tree. Install the complete Loom suite: sibling paths are required.

This skill is the loop and its tools. **Every decision rule** (keep or revert, when to gate and what counts as a failure, stop
reasons, budgets, pricing, where GPU work runs, when to escalate, reporting, mandate) is `loom-kb` node `method/decisions.md`,
which `kb.py route` prints first; this file does not restate it. Facts (levers, their numbers, what did not help, recipes, SDK limits)
are in the other KB nodes at the most specific level; write what you learn back there.

## Before you start

- A package that passes the golden gate (`loom-port-llm` + `loom-benchmark`), a baseline row in `perf_log.jsonl` (`perf.py`), the
  baseline engine on the same checkpoint and workloads (llama.cpp ROCm for a GGUF card, vLLM ROCm for a safetensors card; methodology
  in `loom-benchmark`), and the ceilings from `loom-roofline` (`bench/roofline.json`; `qualify.sh` writes it).
- Route: `python3 "${LOOM_SKILL_DIR}/../loom-kb/kb.py" route --config PKG/llm_config.json --device DEVICE --topic optimize-loop,prefill,decode`
  (add `speculative,spec-tuning,long-context,concurrency,roofline` for those levers, `kernels-ir,sdk,ir-debug` before writing or
  debugging kernels). Read what it prints, the decision rules first.
- Mechanics (fast iteration, profiling recipe, ablation, kernel A/B, gates, recording, pitfalls): topic `optimize-loop`; the
  sections named below are its headings.
- Team work: the model-family mapping is `loom-fleet` reference `campaign.md`, "Model selection and dispatch"; DevLab job presets,
  runner rules and the reference store are `campaign.md`, "DevLab". Alternative designs of one lever run in parallel lanes, each with
  its own worktree, switch and A/B.

## The loop

1. **Targets per row.** For every card row (prefill 1k-32k, decode by prompt class, long-context decode, 4 streams): Loom's
   number, the leader's (same device class, comparable workload: engine, weight format, drafting; read its own benchmark docs
   and code) and the row's roof and target, set and revised by the decision rules, section 1 "Targets".
2. **Profile with the real profiler.** Per-kernel device time from the HAL (topic `optimize-loop`, "Profiling"; DevLab step
   `profile:V`): one session per scenario (pf2k, pf8k, drafted decode); two prefill lengths separate per-token from per-request
   cost; decode in ms per verify step and tokens per step. Compare device busy with request wall for launch/idle overhead. Doubling
   or skipping a kernel answers counter-like questions ("Ablation: known distortions"); hardware counters are not available on
   gfx11/gfx12 (topic `sdk`). Codegen questions (spills, waits, instruction mix) need no GPU: "Local pre-flight".
3. **Bucket roofs.** From the profile and the layer's data flow, each bucket's floor and budget (decision rules, section 1
   "Targets"), recorded with `roofline.py --buckets` (`loom-roofline`). Sum each bucket's families, compare with its budget and
   rank buckets by ms over budget (section 3).
4. **Design and price** two or three structurally different designs for the largest bucket (decision rules, section 2;
   conversions: "Pricing a design"). Start from the layer's data flow: what stays in registers/LDS/L2 and what crosses DRAM;
   fused by default, split only where a measured necessity says so (decisions.md Principles). **Architecture first**: before
   tuning single kernels in a bucket, the lane fixes the overall structure of the layer or row from the top down and compares it with
   the whole-row ceiling: what stays on chip and what goes through DRAM, which kernels are fused, how work is launched. **Measure the
   premise first**: before building a design, measure the most it could remove with a quick test (for example data kept in cache,
   zeroed operands, or a skipped stage: minutes of GPU; "Ablation: known distortions"). That also shows what limits the kernel
   (memory traffic, instruction issue, or on-chip memory) before the design assumes one. The measured bound ranks and sizes designs;
   small exact gains on the right structure are kept and stacked (step 8 records each).
5. **Kernel level first.** CPU: build every variant's programs and run `loom-opt` over them; read the ISA of a schedule or load
   change. Correctness: `ab_kernel.py` with serving-shaped cases ("Step 4"). Timing: the kernel alone, interleaved with the old one
   (`devlab-kbench`, or a local GPU the user assigned: decision rules, section 7).
6. **Perf-only rounds.** End-to-end A/B of base vs variant(s), interleaved ABBA: on DevLab the `iterate` preset, or `ab_perf.py` on one
   loom-serve on a local GPU the user assigned ("Fast iteration"). In a local round where the speed rows tie, 6+ sessions per build
   also measure the resources the change can free (decision rules, section 3, "What an end-to-end A/B measures" and "Does a change save energy or GPU time?"): `res_probe.py`
   per session with one `--nonce` for both sides, then `res_probe.py --judge` over the session files. GPU busy ms per step comes
   from HAL profiles (step 2) taken in separate sessions; never judge tok/s or energy per token from a profiled session (the
   profiler slows it). Give their `profile_stats.py --json` files to `--judge` as `--prof-base` / `--prof-vs`. Profile the winner
   (step 2) before the next design.
7. **Gates** on every build you intend to keep, numerics-moving variants as soon as they win (decision rules, section 5): `LEVEL=dev
   gates.sh` locally for a build that stays a loop check, the `final` preset on DevLab for a build headed to a card (its gate
   evidence comes from DevLab); never both on one GPU type (section 7). Against the cached references ("Step 5"). A failure is
   debugged, not parked (method and tools, cheapest rung first: topic `kernel-debug`).
8. **Record every technique, wins and losses**: `perf.py` with a label (`--reverted` for a discarded build), `bench/decisions.jsonl`
   ("Step 6"); in a campaign, one row per technique in its technique log, with the resource columns of step 6 beside the rows
   (base -> variant); facts to the KB node they were measured at (topic
   `kb-authoring`).

Repeat from step 2, revising the targets at the events section 1 names, until section 6 ends the row, then the lane. Report as section 9 says.
