---
name: loom-roofline
description: Roofline analysis for a Loom LLM port on Strix Halo (or another preset device such as the Radeon AI PRO R9700) — compute the hardware ceiling for decode, long-context decode, prefill and 4-stream throughput from the GGUF, compare llama.cpp ROCm's efficiency, and pick realistic, achievable, impressive per-metric optimization targets with a stopping rule. Use before any open-ended "optimize this model" / "make it fast" / "beat llama.cpp" request, when the user gives no target, or when asked "what's possible" / "is this target achievable".
---

# Roofline → targets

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

The point is to give the optimization loop (`loom-optimize`) a finish line in numbers: per row, the roof of its buckets
(bytes and FLOPs at the device's measured rates, plus irreducible costs), so a stopping decision is a measurement rather than
a debate. Targets start from the GGUF-derived ceilings below and are revised as profiles measure the model; how they are set,
raised and lowered is the decision rules, `loom-kb` node `method/decisions.md` section 1 "Targets".

## 0. Target and budget: what the user asked for

Read the request for two optional inputs: a **performance target** and a **time
budget**. A budget the user states covers what they asked for; by default it is the
whole job, from the first command to the published report (table row 1), including
builds, gates and reverted attempts. Report how long each phase took.

| User said | Goal | Budget (`--budget-h`) |
|---|---|---|
| Nothing, end-to-end job ("get X working, optimize, report") | The row targets (decision rules, section 1 "Targets") | **The model's roofline budget for the whole job** (`e2e_budget.py MODEL.gguf`: fixed agent work + optimization + the measured workload at this model's decode/prefill speed). `qualify.sh` passes what is left after the port and qualification, minus the final gates + report (at least 10 min) |
| Nothing, existing port ("optimize this model") | The row targets | **30 min** |
| A time only ("spend 3 hours", "quick pass", "overnight") | The row targets | As stated. "Quick" ≈ 0.5 h, "thorough" ≈ 4 h, "overnight" ≈ 8 h, "don't work all night" caps it |
| A target only ("+50 % decode", "70 tok/s") | The user's target (`--goal decode_tps=N`) | No fixed cap; the decision rules' stop reasons end it. If the projected time is more than ~2 h, say so with the numbers as soon as it is known |
| Both | The user's target | As stated. If the projected time exceeds the budget, say so early: give what the budget buys, and what the target would take |

What to do with a user's target or budget (finish line, hard cap, short budgets, when a target moves, which lever first) is
the decision rules, `loom-kb` node `method/decisions.md` sections 1 and 6. `qualify.sh` subtracts a reserve for the final gates, the server
restart and the report from the budget it computes (by hand: `--reserve-min`, default 10).

## 1. Inputs (all from the same session, on an idle machine)

- The GGUF and the port's `cfg.json`. The cfg supplies sliding layers, KV sharing
  (`kv_layers`) and `head_dim_swa`, which the GGUF may not spell out.
  qwen4exp needs no cfg: a per-layer-embedding table costs 16 rows (90 B) per token, not its 27 GiB; sparse indexed attention
  reads `indexer.top_k` positions plus the indexer's compressed keys (an estimate); hyper-connection matrices stream like any weight.
- llama.cpp ROCm numbers on the same GGUF, from the fastest build
  (`pick_llamacpp.sh`), measured with `perf.py --kind llama` into
  `bench/perf_log.jsonl`. `roofline.py --baseline bench/perf_log.jsonl` reads the
  latest llama.cpp rows from it.
- The current Loom numbers, if the port already exists.

## 2. Run

```bash
T=~/loom/.tools/bin/python; R="${LOOM_SKILL_DIR}"
# qualify.sh runs this for you, with the budget from section 0. By hand:
$T "$R/roofline.py" MODEL.gguf --cfg cfg.json --baseline bench/perf_log.jsonl --ctx 1000,2000,16000 --out bench/roofline.json \
   --budget-h 0.5          # the user's budget (section 0); add --goal decode_tps=70 for a user target
```
**Long-context models (context ≥ 128k):** add the long sizes to `--ctx` (e.g.
`--ctx 1000,2000,16000,131072`) and measure them (`perf.py --long`), so long prefill
gets a target. It is quadratic in attention and, for hybrids, sequential in the
recurrent layers, and it is what makes the full-context gate slow: Qwen3.5-0.8B
prefilled 2k tokens at ~3,500 tok/s but a 261k prompt at ~400 tok/s before any
optimization. Levers, cheapest first: a larger prefill chunk (`build.py --prefill 4096`),
flash2 at head_dim 256 in two 128-wide passes instead of reloading Q, and a chunked
parallel scan for gated delta-net layers.
Image input (a vision port): `vision_roofline.py MMPROJ --text MODEL.gguf --cfg cfg.json` gives the image TTFT floor per
vision-gate image (encoder + projector + the prompt's prefill); see the loom-kb `arch/vision/porting.md` note.
The script prints the bytes read per decode token, broken down by kind, so you can
see where decode time must go:
- head;
- attention;
- FFN;
- active experts;
- gathered embeddings, counted as 1 row per token, *not* the whole table.

Per metric it then prints a row:

| Column | Meaning |
|---|---|
| ceiling | Hardware roofline of the whole row, with peaks from microbenchmarks (streaming read; register-only WMMA at the power mode). Decode: the device bandwidth (Strix Halo 228 GB/s, measured) ÷ (weights + KV + recurrent state read and written per token). Prefill: the slower of the device's dense f16 WMMA rate **at a power mode** (`--power`; Strix Halo default 85 W: 43.8 TFLOP/s sustained, see Power modes below) ÷ (2·params + causal attention flops) per token and the weights streamed once per prefill chunk (`prefill_capacity`; the experts the chunk routes to) ÷ the bandwidth; prefill rows print `@ 85 W`. TARGET, `LAYER_US` and the efficiencies are targets, never ceilings. c4: 4 tokens per weight pass. For MoE, the 4 tokens route to their own experts, so those weights are read for each token. |
| eff | llama.cpp's fraction of the ceiling. **This, not Loom, decides how big the win can be.** At eff 0.75, the most Loom can gain is about 1.3×. At eff 0.15, 3–6× is on the table, and such results are routinely reported for new architectures, MoE and prefill. |
| TARGET | ceiling × the **best efficiency a Loom port has actually reached** on this hardware (`EFF` in the script; sources in the loom-kb `roofline` topic (`kb.py route --topic roofline`)). Realistic by construction. |
| margin | TARGET ÷ llama.cpp − 1. Reported as is, with no cap and no label. |
| stretch | ceiling × `STRETCH`: what the known but not yet built levers should give (GEMM efficiency already seen in isolation, small-op fusion, batched expert gather). |
| at-ceiling | Under 3 % headroom: llama.cpp is near the naive ceiling, which then probably undercounts: recount it. llama.cpp's number is the target's floor, never its cap. |

**Sanity-check the model before trusting it.** If llama.cpp's `eff` is above about
0.95 on any metric, the roofline undercounts. Check for a missed sliding window, KV
sharing, a gathered table counted in full, or a wrong expert count. Fix that before
setting targets.

**Devices.** `--device` selects the hardware preset (`roofline.DEVICES`); `--bw` / `--flops` still override it (an override is labelled `override`).
llama.cpp's MMQ prefill uses int8 WMMA: on gfx11 (Strix Halo, RDNA 3/3.5) iu8 WMMA runs at the SAME rate as f16 (measured, DevLab kbench), so the f16 ceiling holds for every engine there; on gfx12 (R9700) iu8 is twice the f16 rate, so llama.cpp's prefill can approach or pass an f16 ceiling. `make_info.py roofline --device` takes the same names and records the preset's name on the card.

| `--device` | GPU | bw (streaming) | flops (dense f16 WMMA) |
|---|---|---|---|
| `strix-halo` (default) | Ryzen AI Max+ 395, gfx1151, LPDDR5X-8000 256-bit | 228 GB/s measured streaming read (256 peak) | 43.8 TFLOP/s @ 85 W (default), 48.4 @ 123 W; spec 59 (40 CU x 512 x 2.9 GHz) |
| `radeon-r9700` | Radeon AI PRO R9700, gfx1201, 32 GB GDDR6 20 Gbps 256-bit | 613 GB/s measured (Loom streaming read on the DevLab R9700S; 640 peak) | 191 TFLOP/s (64 CU x 1024 x 2.92 GHz: RDNA4 doubles the dense f16 WMMA rate per CU; 383 is the sparse figure) |
| `radeon-r9700s` | R9700S: the DevLab `radeon-r9700` runners (same memory, 2.35 GHz max clock) | 613 GB/s measured | 214 TFLOP/s (measured peak f16 WMMA on the runner, devlab-kbench gemm_r9700) |

**Power modes (compute ceilings).** Strix Halo is power-limited: random-data WMMA never holds the spec clock, so the
spec-sheet peak is not a ceiling anyone reaches. A preset's `power_modes` (device.json `roofline`) hold the measured
sustained register-only random-f16 WMMA rate per platform power mode; `--power` picks one (`make_info.py roofline
--power` too), `spec` gives the spec-sheet peak, and the default is the preset's `power_default`: for Strix Halo `85w`,
the BIOS balanced mode of the DevLab runners where cards are measured. Use `--power 123w` for a machine in BIOS
performance mode (the hwmon `power1_input` PPT sensor settles near 123 W instead of 85 W under load). Every compute
ceiling and prefill efficiency is "@ <mode>": roofline.json records `power_mode` and `flops_spec`, a card's roofline
device records `power_mode` and `spec_peak_flops`. `EFF`/`STRETCH` prefill fractions are of the spec ceiling and are
rescaled to the mode (`efficiency(compute=...)`), so the prefill TARGET in tok/s is the same in every mode. Devices
without `power_modes` (R9700) use their `flops` as `spec`.

The efficiencies (`EFF`, `STRETCH`, `LAYER_US`) were all measured on Strix Halo. On another device, TARGET is an
out-of-sample estimate until a row in the loom-kb `roofline` topic (`kb.py route --topic roofline`) measures that device. On the R9700 in
particular: the fixed per-layer cost weighs about 3x more against a 3x faster weight stream, so expect a lower decode
efficiency for small models. The device also has 32 GB of VRAM, which the card's `--memory_bytes` must fit.
RDNA4 (gfx12) WMMA takes `vector<8xf16>` lhs/rhs fragments, where RDNA3 (gfx11) takes `vector<16xf16>`. The starter
kit's GEMM and flash-prefill kernels are written for gfx11; hrx-loom 0.1.0 rejected them on gfx1201 (AMDGPU/023), so a gfx12
port needed gfx12 variants. Check the loom-kb device node for the current state.

## 3. Pick the targets: realistic, achievable, impressive

- **Realistic.** Before the first profile, TARGET comes from an efficiency some port has already reached
  here, so it is not a guess; after it, the bucket roof (section 4) replaces it. Don't shade it down because the margin "looks too
  big". A large margin means llama.cpp is leaving the hardware idle.
- **Impressive.** Report each metric as a margin over llama.cpp ROCm. Choose a
  **headline set** of 2–4 metrics that matter for the use case:
  - decode tok/s always;
  - prefill at 1k–2k;
  - c4 if serving many users;
  - long-context decode/prefill if the model is advertised for long context.

  Lead with the metrics that have the most headroom.
- **Achievable.** Use the gap budget below to name the lever for each headline
  metric, and mark it **tuning** (existing kernels, retuned or fused) or **new
  kernel** (something the kit lacks: flash attention for head_dim ≠ 128, a new
  quant format, an MoE gather, GEMM pipelining). A new-kernel target is achievable
  when that kernel is built. Size it, schedule it, and don't lower the target to
  avoid it.
- **Past TARGET.** A row keeps going while any bucket is over its budget (decision rules, section 6); `stretch` is only a prior
  for that until the bucket roofs exist. Any result above TARGET raises `EFF` for every later port.
- Announce the targets in one short table (metric, leader, llama.cpp, roof, target, margin, lever, tuning/new kernel), then start
  working; the user can override them. A user's own target: the decision rules, section 1.

## 4. Gap budget: convert the target into milliseconds

For a throughput metric, `gap_ms = 1000/current − 1000/target` per token. For
decode, the time at the roofline is `1000/ceiling`; everything above it is overhead.
Attribute that overhead with a per-kernel profile (`loom-optimize` step 2: the
HAL's dispatch timestamps; doubling or skipping a kernel only as a cross-check), then read it against the layer's data flow:
a bucket that exists only because of a kernel boundary (an intermediate written to DRAM and read back) is removed by fusing,
not tuned. Typical buckets:
- matvecs under-filling the GPU, which is fixed with rows-per-workgroup / wave shape;
- attention;
- small-op kernels (norms, rope, PLE, gates);
- the head;
- per-step fixed cost.

**Feasibility check.** If the overhead the levers in hand can plausibly remove, summed over the profiled kernels, is smaller than
`gap_ms`, the target needs a lever you do not have yet (a new kernel, a more fused design): add it to the lever list and record
the gap in the log. The target stays (decision rules, section 1).

**Per-bucket roofs.** Every decode, prefill and c4 row of `roofline.json` carries `buckets` (each with `floor_ms` per step and
`bound`), `tokens_per_step` and `roof` (= 1000 x tokens_per_step / the floors' sum). Until a profile exists they are derived from
the GGUF: decode per undrafted token (tokens_per_step = the drafting gain), c4 per pass of 4 streams (the experts their routing
union), prefill per token (matmuls and attention at the WMMA rate). Then write the measured buckets per step, at the measured
tokens per step, and pass them with `--buckets` (one entry per row name or glob; a glob reaches c4 rows only if it starts with
`c4`) and the leaders with `--leader METRIC=TOK_S`; the row's `target` becomes max(0.9 x roof, leader, baseline), its `stretch` the roof:
```json
{"prefill_*": {"experts": {"bytes": 1.2e6, "flops": 3.1e8, "flops_rate": 37e12, "basis": "weights once per chunk"},
               "recurrence": {"bytes": 2e4, "irreducible_ms": 0.012, "basis": "serial steps, measured kernel"}},
 "decode_tps": {"tokens_per_step": 2.07, "experts": {"bytes": 1.96e9, "basis": "union of 3.2 verify rows"}}}
```
`bw` and `flops_rate` default to the device's. Re-run it at each revision event (decision rules, section 1 "Targets").

## 5. Steer by rate of approach (diminishing returns)

Optimization returns diminish, so the question is never "is there more to gain?"
(there always is, up to the ceiling). The question is **how fast this path is
closing the gap**, compared with the other paths available.

**Order is enforced.** `perf.py` exits with an error, naming the command to run, if
it can't find:
- `llamacpp_pick.json`, for a llama.cpp run (so run `pick_llamacpp.sh` first);
- `roofline.json`, for a Loom run.

Use `--no-campaign` only for ablation or ad-hoc builds. The final `compare.py` /
`consistency.py` print the audit's FAIL and WARN lines.

**Tracking is automatic.** Once `bench/roofline.json` exists, every Loom run of
`perf.py` (run from `bench/`) and `c4_steady.py --label NAME` does three things:
1. appends its numbers to `bench/targets.jsonl`, with the time and the git commit;
2. marks the first measurement of each metric as the start;
3. prints the controller verdict for each metric (`[campaign] … -> CONTINUE`).

Label every build (`perf.py URL LABEL`), and pass `--reverted` for a build you
discard: its time still counts. The budget and any user goals come from
`roofline.json` (set with `--budget-h` / `--goal`). To run the controller by hand:
```bash
$T "$R/progress.py" bench/roofline.json bench/targets.jsonl --metric decode_tps
```
It works in **ms per token** (gains add; percentages don't), as follows:
1. It takes the gap from the best kept build to the ceiling, the target and the
   stretch.
2. It measures the wall-clock rate at which the gap has closed over the trailing
   window. Time spent on reverted attempts counts.
3. It projects the time to the current goal: the target, then the stretch (the roof, once measured buckets exist).

The verdicts (what to do with each: decision rules, section 6). The horizon is what is left of the budget, minus the reserve.
- **CONTINUE**: at the current rate the goal is reached within the horizon. Keep
  going on this path.
- **REVIEW**: the ETA exceeds the horizon, or there has been no gain above noise
  for `--stall-min`. Do the plateau review below before any further attempt.
- **BUDGET**: the time is used up. Run the final gates on the best build, serve it
  and report.
- **DONE**: the recorded goal is met, or the gap to the ceiling is within noise. Check the row's buckets against their
  budgets before moving on (decision rules, section 6).

### Plateau review (REVIEW verdict): re-profile and pivot

1. **Re-profile the current best build.** Diminishing returns usually mean the cost
   has moved. The kernel you were optimizing may no longer be the biggest one.
2. **List candidate paths, each with an expected rate:**
   `expected ms/h = (ms the lever can remove, from the profile × the fraction
   plausibly removable) ÷ (runner-hours for its builds, A/B and gates)`.
   Draw the candidates from:
   - the rest of the profile's over-budget buckets;
   - the levers `kb.py route` prints for the model and device (`loom-optimize`);
   - a **new kernel** (section 3);
   - **forks from prior decisions**: reopen an option from `bench/decisions.jsonl`
     whose rejection reason no longer holds. For example, fusing the norm into the
     matvec lost when the matvec was under-filled, and may win now that it isn't.
     To fork, branch from that decision's commit (`git worktree add ../fork-X <commit>`),
     then build it with its own `--model-id` and serve it next to the best build
     (loom-kb topic `optimize-loop`, "Fast iteration"). Choose an
     earlier commit when a later choice blocks the lever, for example a layout that
     prevents a fusion.
3. **Pick the best candidate** and log the choice. A switch of path resets the stall timer, but not the measured rate. A review
   never stops a metric by itself: a metric stops only by the decision rules' section 6 (every lever has a stop reason, or the
   budget is spent).

**Record decision points** in `bench/decisions.jsonl`, written as you go and not
reconstructed at the end, whenever you choose one
design over another:
`{"ts", "commit", "decision", "chosen", "rejected": [{"option", "measured", "why"}]}`.
The rejected options, with their measured numbers and the reason, are what makes a
fork cheap to evaluate later instead of re-deriving it.

The stall timer defaults to half the budget, clamped to 20–90 min; a long budget tolerates a longer exploration, such as
building a new kernel, before a review. The kept build must pass its gates and a value near a target is re-measured before it is
called met or missed (decision rules, sections 3 and 5).

## 6. Report and recalibrate

The same ceilings go on every loom-fun model card: `roofline.py`'s `model_shape()`, `ceilings()`,
`drafted_ceiling()` and `efficiency()` are what `loom-benchmark`'s `card/make_info.py roofline` calls, so a card's
roofline column and this script never disagree. `EFF_DRAFTED` is `EFF` for speculative decoding (against
`drafted_ceiling()`); `loom-fleet` flags a card whose metric falls below half of either.


Run `audit.py` from `bench/` before writing the report. It is the definition of
done; see `loom-benchmark`. It must print `AUDIT PASS`. Use its headline table
(llama.cpp, Loom, margin, % of ceiling, target, met) in the report.

- Report each headline metric as the decision rules' section 9 says (roof, target with its revisions, achieved, % of the
  roof, margin vs llama.cpp and the leader, met / short with the reason). Include the approach curve (gap
  vs elapsed time, from `targets.jsonl`) and the stop or pivot decisions.
- If a port reached a higher efficiency than `EFF` (or `EFF_DRAFTED` with drafting), update it in `roofline.py`
  and add the row to the loom-kb `roofline` topic (`kb.py route --topic roofline`). Do the same for `STRETCH` if a
  port beat it. This is how the targets get more ambitious over time.
- If a target was missed, also add the row. A metric type (decode, prefill, c4) that keeps landing short means
  its efficiency is too optimistic.
