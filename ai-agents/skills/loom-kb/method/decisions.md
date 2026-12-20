# Decisions: situation -> action (the one normative source)

Every decision a port, optimization, benchmark or fleet agent makes is ruled here. Skills and the other KB nodes hold
mechanics (how) and measured facts (what happened); they point here for what to do. If another file states a decision rule that
disagrees with this one, this file wins and the other text is a bug. Measurement and card rules are `method/methodology.md`,
cited below by rule number and never restated. `kb.py route` prints this file first whenever a topic is named.

## Contents

- Principles
- 1 Start: route, targets, budget
- 2 Design and pricing
- 3 Measure
- 4 Keep, revert, default
- 5 Correctness: when to gate, what fails, what to do
- 6 Stop: a lever, a row, a lane
- 7 Where GPU work runs
- 8 Decide or escalate
- 9 Record, report, publish
- Mandate rules

## Principles

The owner's guiding principles, verbatim. Every rule below follows from them; where a rule here or anywhere in the skills
seems to contradict them, the principles win and the rule is a bug to fix.

> 1. **Nothing is gospel.** It is usually the case the older solutions and ideas may have been right for their problem and their time, but may be irrelevant or harmful for the current problem or the current time.
> 2. **Always go tops down in the design and focus on data flow.** The most important factor in performance architecture is almost always data locality. Efficient use of pipelining through registers and lower levels of cache is essential. The idea of "kernel" can even be harmful because it assumes functions should be isolated; fused should be the default state. Functionality should only be broken into separate kernels out of necessity.
> 3. **Efficiency of time and resources determines the result.** The enemy of optimizations is running out of time before a deadline before they are done. Always start with the fastest and least expensive (in GPU time) tool for the job, and only escalate to more expensive tools out of necessity. Symbolic debugging is better than trial and error. Profiling is better than guessing. Unit tests should run before integration tests. etc.

What follows from them here:

- **From 1:** a measured fact (a lost A/B, a "did not help", a reference engine's structure) holds for the device, shapes,
  design and SDK it was measured on. State it with those conditions; a change in any of them reopens it (section 1). The reference
  engine (llama.cpp, transformers) is the oracle for numerics and behaviour, never the template for program structure.
- **From 2:** design a layer or a bucket from its data flow first (what stays in registers, LDS and L2; what crosses DRAM), fused
  by default (section 2). Per-op kernels in a new port are a bring-up scaffold with kernel tests as their oracle; the target is
  fused. Judge by bytes moved and milliseconds per bucket, never by launch count or busy % (section 3).
- **From 3:** the resources are agent tokens and GPU/runner time, nothing else: never estimate, weigh or mention human effort or
  "complexity" (agents write the code), so the most aggressive design is a normal first candidate. The tool ladder is: CPU or
  symbolic check, kernel/unit test, profile, single-kernel bench, local end-to-end, DevLab job; escalate a rung only when the one
  below cannot answer (section 3). Only measurements decide (real profiles, same-job interleaved A/Bs, per-row bands); never compare an estimate with a measurement (an effort comparison
  uses blind estimates of both sides). Done beats perfect: a result inside its row's band is a tie; record it and move on
  (section 3). Decide technical details yourself and finish before reporting; only the owner's own decisions go to the owner
  (section 8).

The principles operate within these constraints, which none of them relaxes:

- **Correctness is a gate, never a trade-off.** Never loosen a gate, a threshold or the near-tie rule, and never relabel a failure.
  A failure of a fast change is a bug to debug, not a verdict on the design (section 5).
- **Change only the measured scope** (Mandate rules, below), and publish by methodology rules 10-12 (section 9).

## 1 Start: route, targets, budget

| Situation | Do |
|---|---|
| Any task | Read the skills from a fresh `origin/main` (`git fetch origin main`; a worktree, local `main` or installed copy can be behind) and say so in every brief you write. `kb.py route` with the model, device and topics; read what it prints. Start from a published category A package (topic `reference`). Do not repeat an A/B a node settled under the same conditions (device, shapes, design, SDK); a result from another device, shape, design or SDK is a prior, not a verdict: reopen it when one of those differs or the reason it lost no longer holds (the budget moved, a blocking layout changed) and say which condition changed. |
| No target given | Run `loom-roofline`, set the per-row targets by "Targets" below, announce them in one table and start; never ask for a number. |
| The user gave a target | Check it against the row's roof: above it, say so with the bucket floors; below the target "Targets" sets, say how much more is available. The user's target is the finish line. |
| Budget | A budget the user or brief states, or the end-to-end job's computed one (`e2e_budget.py`, passed by `qualify.sh`), is a hard cap: on `BUDGET`, run the final gates on the best build and report. A bare "optimize this model" request with no budget gets 30 min; with 30 min or less, one or two catalog levers. A campaign lane or brief that states no budget has none: section 6 ends it. Never start an attempt that cannot finish its gates inside a stated budget. |
| A ceiling sits far above every measured engine | Do not explain the gap away: price the costs every engine must pay first (topic `roofline`, "A ceiling no engine approaches"); where they move it by a few percent, the ceiling is a fair bar and the gap is in the kernels. |
| Which GGUF to start from | The file the card or model node pins, if any. Otherwise plain Q4_K_M (another Q4-tier file only when the repo has none), from the HF cache when it is there; never download a file cached under any repo or revision (`pick_gguf.py`, `loom-port-llm`). Only from the lab itself or a reputable quantizer (e.g. ggml-org, unsloth, bartowski, lmstudio-community), never from an unknown or unvetted account, not even a header stub; with no reputable Q4_K_M, convert and validate one yourself (topic `porting`, "No trustworthy GGUF"). A file that looks better (UD, imatrix, Q8_0, another uploader) never replaces the main weights on your own: a different quant is a separate card, made when the user asks. A missing tensor format is added to the kit, not dodged by switching quants. The draft head's file is an optimization choice judged by decode speed. |

### Targets: the bucket roof, revised as you learn

The bar is the hardware roofline of the row's whole data flow, not a leader's number and not a per-kernel or overlay ceiling:
an accelerator whose whole network ran as one pipelined dispatch with every intermediate on chip (Project Brainwave, FPGA)
held above 90 % of its arithmetic roof. A target set too low costs performance; one set on a naive ceiling costs GPU time.
Both are fixed by building the roof from the data flow and revising it with what the profiles measure.

| Situation | Do |
|---|---|
| Setting a row's target | Top down from the row's data flow (section 2). Split the row into buckets (the profile's kernel families grouped by what they compute: experts, dense projections, attention, recurrence, mixers, head, ...). Work per **step**: a prompt token for prefill, a token for undrafted decode, a verify step for a drafted row, one pass of all streams for the 4-stream row. A bucket's **floor** (its roof) is the slower of its DRAM bytes per step (only what must cross DRAM in the most fused design: weights once per step, the MoE experts as the union the step's rows route to, activations that cannot stay on chip) at the measured streaming bandwidth and its FLOPs at the measured sustained rate of the instruction its format needs (at the power mode), plus, added on top, its **irreducible costs** (time the bytes and FLOPs terms do not cover: format decode issue, softmax and exp, WMMA tile padding, serial recurrence steps, unavoidable grid-wide syncs), each with a measured or derived size. Its **budget** is floor / 0.9. The row's **roof** = 1000 x tokens per step / the sum of its floors, tokens per step at the row's measured acceptance (1 + acceptance x depth per stream). The **target** = max(0.9 x roof, the leader, a user's target). Acceptance (tokens per step) is a lever of its own: price it against its ceiling (`drafted_ceiling` at the drafter's best measured acceptance) like any bucket. `roofline.py --buckets --leader` writes each row's `buckets`, `roof`, `target` and `stretch` (= roof) to `bench/roofline.json` (loom-roofline). |
| The whole-row ceiling | One dataflow dispatch overlaps DRAM-bound and compute-bound buckets, so the row's hardware ceiling is the slower of the sum of its buckets' bytes / bandwidth and the sum of their FLOPs / each bucket's rate, plus the irreducible costs that cannot overlap (serial recurrence steps, grid-wide syncs). The bucket roof is slower than it and stays the target's basis. Once every bucket is at its roof, cross-bucket overlap (streaming the next weights during another bucket's math) is the row's next lever, with this ceiling as its goal (record it with `--goal` once the buckets are at their roofs), done within 0.9 of it or with a section-6 stop reason. Overlapped buckets are judged together: the dispatch's time against the sum of their floors. Intermediates count zero; peaks come from microbenchmarks at the run's power mode. `LAYER_US` and other per-layer or launch floors are never ceilings. The dependency critical path (dependent stages x the minimum hand-off latency) is a diagnostic, never a bar: it tells a latency gap (overlap streams across dependencies) from a resource gap (fix the kernel). |
| Before the first profile | The target is `roofline.py`'s TARGET (the GGUF ceiling x the demonstrated efficiency), at least the leader. The first measured bucket roof replaces it, up or down, and needs no wall. |
| The leader | A floor on ambition, never a cap and never a stop reason. A leader's number stands in for a bucket's ceiling only when that leader is shown fully optimized (a top-down data-flow design, maximally fused, each of its buckets at its own roof, from its profile); assume it is not. A leader above the whole-row ceiling means it undercounts: recount it. |
| Revise the targets | At each of these events, re-run `roofline.py --buckets` and log the change in `bench/decisions.jsonl`: (1) the profile of each kept build (section 4): bytes per bucket refreshed; (2) a fusion that removes a DRAM round trip: its bytes leave that bucket's floor; (3) a new leader number: the target is at least it; (4) a kernel above 90 % of its bucket's floor speed: a rate it beat becomes the rate of every bucket of its kind, and a kernel faster than its floor means the floor was wrong: recount; (5) a new measured acceptance: tokens per step. |
| Raising a target | Automatic at any of these events. |
| Lowering a target | Any change that raises a floor (more bytes, a lower rate, a new irreducible cost) lowers the target and needs a written **wall** in `bench/decisions.jsonl`: the specific cost, its measured or derived size, and why no design removes it, after the data-flow and fusion alternatives that would remove it are priced (section 2). An independent reviewer checks the wall before the target drops, like any decision in a PR. A ceiling that looks unreachable is never explained away: add the missing cost to its bucket with its size, or keep the target. A new kernel the target needs is scheduled, not a reason to lower it. |

## 2 Design and pricing

| Situation | Do |
|---|---|
| Structuring a new port, layer type or bucket | Top down: write the layer's data flow first (each tensor's producer and consumers, what fits in registers, LDS and L2, what must cross DRAM), then choose kernel boundaries only where a necessity forces one (a grid-wide dependency, a reduction across workgroups, a register or LDS limit, a measured loss). The reference engine's op boundaries are not the program structure. Per-op kernels are fine as a correctness scaffold, each with a kernel test, on the way to the fused target. |
| A bucket over its budget | The default design is the most fused one the constraints allow (producer work in the producing kernel's epilogue, a layer stage's front + body + epilogue in one kernel, whole-layer and persistent kernels). Un-fuse only where a measurement says so, and keep that measurement with the decision. Build two or three structurally different designs, in parallel lanes where possible. |
| Pricing a fused or persistent design | Expected gain = the family's profiled share x the fraction the design removes, minus what the fused kernel takes on (judge the sum of both kernels). Count every cost it removes from the profile's bytes per kernel against the bandwidth: intermediates kept in registers, LDS or L2 instead of a DRAM round trip, an activation read once instead of per consumer, weights streamed across op boundaries without each kernel's ramp and drain, grids filled at decode batch sizes, and launch gaps. Measured conversions: topic `optimize-loop`, "Pricing a design". |
| The device is ~99 % busy | It says only that launch gaps are small. It is never evidence that fusion or a megakernel cannot help. |
| An idea from a leader, a paper or another engine | Read its source and its measured net on comparable hardware before porting it; a technique the source measured at ~0 stays ~0 here unless your design, device or shapes differ. |
| Which lever first | Work down the buckets ranked by milliseconds over budget across the headline rows, GPU time in proportion to that gap; within a bucket, the highest expected gain per runner-hour, catalog levers with a measured gain on a similar model (topics `decode`, `prefill`) before untested ideas. |
| How a variant is built | A choice or env switch over the old path (the old variant stays selectable), generated by the generators, never hand-pasted IR, with kernel tests for every new kernel. |

## 3 Measure

| Situation | Do |
|---|---|
| Which tool answers the question | The cheapest one that can: a CPU, symbolic or IR check (shapes, strides, the program ABI, a numpy reference, the compiler's report), then a kernel or unit test at the failing or target shape, then a profile, then a single-kernel bench, then a local end-to-end run, then a DevLab job (one batched end-to-end job per round). Escalate a rung only when the one below cannot answer; unit and kernel tests run before integration tests and gates. A question a profile answers is never settled by trial-and-error rebuilds. |
| Where the time goes | The HAL per-dispatch profile, one session per scenario (topic `optimize-loop`, "Profiling"). It must be whole: no `dropped_records`, every launch in a family. Doubling or skipping a kernel is a cross-check only ("Ablation: known distortions"). |
| What to judge | The bucket (the sum of its families) against its own budget (floor / 0.9, section 1 "Targets"), not single kernels and not the leader. Rank buckets by milliseconds over budget, not percent. |
| What an end-to-end A/B measures | Always the row's speed in tokens per second. When the comparison runs on a local server, it also measures what the change saves. Two savings decide: the energy used per generated token (`res_probe.py`, with both builds given the same prompts), and the GPU's busy time per decoding step (`res_probe.py --judge --prof-base/--prof-vs`). Per-step GPU time comes from per-kernel timing profiles taken in separate sessions; never judge tokens per second or energy per token from a profiled session, since the profiler slows it. The same sessions also record how many positions the model verifies per step (1 plus the drafted tokens) and how many tokens it keeps per step. Those two numbers explain a result; they do not decide it. Memory traffic per token, estimated from the weight sizes, is a note only: the estimate cannot see a saved trip to memory. DevLab's quick `iterate` runs measure speed only. |
| Does a change save energy or GPU time? | Only when the speed rows tie: a speed win or loss is decided by speed. Run at least 6 sessions of each build, alternating old and new. Take the median of each build's sessions. The change saves the resource only if its median beats the old build's median by more than both of these: the metric's noise band (`methodology.json`, `resources`), and the spread. A build's spread is the largest minus the smallest of its sessions, over its median; use the larger of the two builds' spreads. Anything less is a tie. For GPU time the total busy time per step decides. The per-group numbers explain where it went: a saving in one group of kernels counts only if no other group costs more than its band. `res_probe.py --judge` applies this row. |
| A kernel A/B | Correctness with `ab_kernel.py` (negative control, serving-shaped cases), timing interleaved with the old kernel. A kernel that does not beat its noise in isolation does not go end to end. |
| An end-to-end A/B | Base and variant interleaved ABBA in one job on one runner (or one local loom-serve), base pinned to a sha. Iteration rounds are perf-only (DevLab `iterate` preset, local `ab_perf.py`) and never run a reference engine. |
| Is it a win, a tie or a loss? | Each row against its own band (methodology rule 13; `methodology.json` rows); no geomean, a gain never pays for a loss. Near a reject threshold the job extends to 6+6 sessions; do not add rounds beyond that to break a tie. Sessions per metric: methodology rule 5. |
| A stored measurement exists | Reuse it while its inputs are unchanged (methodology rule 17); a non-default power mode re-measures every engine (rule 18). |
| A run below the session plan | Its rates are diagnostic, never promotion evidence. |

## 4 Keep, revert, default

| Situation | Do |
|---|---|
| Wins its target row, no other row below its band | Keep it (a numerics-moving change once its gates pass, section 5) and re-profile so the next design starts from the new budget. |
| Ties on speed but saves energy or GPU time (section 3, "Does a change save energy or GPU time?") | Keep it as an optional switch and record how much it saves (GPU milliseconds per step and in which kernels, or joules per token). When a later change speeds up the kernels that compete for the same resource, compare it once more. It becomes the default only if that comparison wins a speed row by its band and it passes the correctness gates (section 5, "Correctness"). Otherwise it stays optional, with both results recorded. |
| Ties on speed and saves nothing | Not the default; the switch stays selectable, the result is recorded, move on. |
| Loses its row or costs another beyond its band | The default stays the old path; record the numbers and what bound the loser (ablate it), and design the next variant from that. A lost design is not a stop reason. |
| Wins in isolation, ties end to end | Re-price: the share was smaller than assumed. Not a stop reason by itself. |
| Greedy text moved | Not a reject reason. Gate it now (section 5); the gates decide. |
| Wins on some models or devices only | Enable it by a scope rule on the measured scope only; everything else keeps its behaviour (Mandate rule 2). |
| Speculative decoding | On by default whenever the GGUF has an MTP head or an exact-model drafter exists; the optimizer picks method and depth by decode speed; users opt out. n-gram is opt-in only, never on a card; a card's drafting choice is methodology rules 1-2. |
| Republishing a card | Only on `promote_check.py` `promote`; an improvement reaches the card after two confirming runs (loom-fleet `targeted-fix.md`, section 5). |

## 5 Correctness: when to gate, what fails, what to do

| Situation | Do |
|---|---|
| When to gate | Every build you intend to keep: the perf winner, and every variant that moves numerics (reordered or split sums, f16/fp8 intermediates, a fused softmax, an exact kernel that only reorders a sum) as soon as it wins its kernel or perf A/B, so that it can become the winner. A change whose A/B text match is bit-identical still runs the gates once before it becomes a default (the text match does not cover batching, served context or the tool loop). Otherwise rounds are perf-only, and a build reverted for speed needs no gates. |
| Which gates | First the cheap specific ones: kernel tests for every new or changed kernel, `chat_probe --verify` for a chat-glue change. Then `LEVEL=dev` (`gates.sh`) locally or the `final` preset on DevLab, against the cached references (methodology rule 16). `quick`/`full` only for a new port's first qualification and final build, otherwise nightly; never in the loop. No needle gates; the native-context admission probe stays. A change that moves device memory re-runs the served-context check at that context with every claimed feature: a request at that context must finish. |
| What counts as a failure | Golden/compare: a divergence that is not a near-tie by `bench_common.near_tie` (gap <= 1.0 + llama.cpp's own measured noise at that position, or the second recording; topic `benchmark`). A large gap is a failure even when the text reads fine; moved text with near-tie divergences is a pass. The other gates (consistency, agent, `spec`: drafting changes no token, sampling, vision) by their own rules (`loom-benchmark`). |
| A gate fails on a change | (1) Is it the change? Take the base's result for the same gate on the same reference store; if there is none, run that gate on the base in the debug job. (2) Is it llama.cpp's noise? For a remaining golden FAIL, re-record the prompt under llama.cpp's other legitimate numerics (topic `benchmark`); if llama.cpp's own top-1 moves or Loom's gap falls within 1.0 under one, it is a near-tie: document the per-setting top-5. (3) Otherwise it is a bug: root-cause and fix it (topic `kernel-debug` where present, topic `ir-debug`, topic `optimize-loop` "Step 4": kernel A/B against the old path or an f32 reference at the failing shape, bisect the fused stages, compare intermediates). The change stays opt-in while the fix is in progress, with the failing evidence and the root-cause status recorded. Never revert and forget it, never park it, never loosen the gate. |
| A kernel gives wrong results | Debug symbolically at the lowest rung first: reproduce with the kernel test (or `ab_kernel.py`) at the failing shape against an f32 reference (a numpy reference of the stage on the CPU where it helps), then compare intermediates and bisect fused stages (topic `kernel-debug`, topic `ir-debug`). The first rung needs no GPU: `view_lint.py` (record layouts across a command program) and `loom_interp.py`, this repo's numpy interpreter of the kernel IR (the SDK has no CPU path for these kernels), which runs the kernel tests on the CPU and reports races, out-of-bounds views, false `index.assume` facts and, with `--promote f64`, reordering vs a lost term. No full-model run, gate re-run or DevLab job until the kernel test reproduces and passes. |
| The root cause is inherent to the design | (It needs an order or precision no gate-passing form allows, with that evidence.) The Correctness stop reason (section 6); the switch stays opt-in with the record. |
| The kept default build | Must pass every gate before a lane stops or a default changes; a failing variant is opt-in only. |
| A card whose gate fails | Published with the failure shown, never hidden (methodology rules 8 and 11). |
| Changing a gate rule | A gate is never loosened to pass a model; the card shows the failure instead. A change to a gate rule must come from llama.cpp's own variation, be general, and show in its PR that mutants (a deliberately wrong Loom) still fail; it gets a strict review. |

## 6 Stop: a lever, a row, a lane

A lever (one way to shrink an over-budget bucket) is finished only with one of these stop reasons, each with its numbers:

| Stop reason | Evidence required |
|---|---|
| At the roof | the bucket within its budget (section 1 "Targets"): its floor / its measured time >= 0.9. An issue- or power-bound remainder of a compute bucket counts only once zero-operand / no-op ablations size it and 3+ restructurings moved < 3 %; it then enters the floor as an irreducible cost (a wall) |
| Ceiling below 1 % | the family's profiled share x the most any design could remove < 1 % of the row, priced by every cost a fused or persistent design removes (section 2), not by launch gaps alone |
| Diminishing returns | after 2+ structurally different designs, the last three each a tie by the row's band end to end that saves no GPU time in the lever's own bucket (section 3, "Does a change save energy or GPU time?"; an energy-only saving does not hold a lever open), or < 3 % on the lever's kernels in isolation |
| Leader's net is zero | the source measured ~0 for the technique on comparable hardware, and your A/B confirms |
| Correctness | root-caused: the debugging shows the failure is inherent to the design (section 5); a failure that is not root-caused is an open bug, not a stop reason |
| Costs another row more | measured: context, memory, another prompt class, or the 4-stream row |

Not stop reasons: matching or beating a leader; the first design lost; a kernel win that ties end to end; a speed tie that saves
GPU time in the lever's bucket (section 4, "Keep, revert, default": it stays an optional switch); diminishing returns judged per kernel instead of per
bucket; implementation effort or complexity; a correctness failure or garbage output; greedy text that moved; a busy device; a
`REVIEW` verdict.

| Situation | Do |
|---|---|
| A bucket at its roof | Stop spending on it, even when its row misses the leader. If every bucket is at its roof and the row is still below the leader, open the overlap lever (section 1, "The whole-row ceiling"). |
| A bucket over its budget | Keep going, even when its row beats the leader. |
| A row meets or beats the leader | Not done: continue while any of its buckets is over its budget. A user's stated target still ends the row (section 1). |
| A row is done | When every bucket is at its roof or every lever of every bucket over its budget has a stop reason, and the overlap lever (section 1) is within 0.9 of the whole-row ceiling or has a stop reason; report the gap per bucket with them. Then the bucket with the next-largest gap. |
| `perf.py` / `progress.py` verdict | `CONTINUE`: keep going. `REVIEW`: re-profile the best build and pick the next lever (`loom-roofline` "Plateau review"); it never stops a row by itself. `BUDGET`: final gates, report. `DONE`: the row's recorded goal is met; check its buckets against their budgets (rows above) before leaving it. |
| The lane | Ends when every row is done by the rules above or a stated budget is spent. |

## 7 Where GPU work runs

| Situation | Do |
|---|---|
| A shared runner pool (DevLab) serves the device | Every GPU job runs on the pool: kernel tests, debugging probes, smoke tests, A/Bs, profiles, gates and every performance number. A short iteration time is never a reason to go local; run the CPU and symbolic rungs first, then batch the hypotheses that still need a GPU into one pool job (section 3). CPU-only work (builds, ISA dumps) runs anywhere. |
| A user's own workstation GPU | Used only when the user asks for it in that task, or when no runner pool serves the device. Then one job at a time with nothing else on the GPU, kept busy with agent-in-the-loop work and never idle waiting on the pool; card numbers only from the measurement the methodology names (rule 5). A device whose only lab option is XSJ: topic `xsj`. |
| Any comparison | Within one job on one runner, ABBA; never across runners or GPUs. |
| Model size on a workstation or a shared box (other sessions or a desktop use its RAM) | One model at a time and nothing above 35B parameters (MoE: total, not active): an OOM there kills every session on the box. Pick a smaller target yourself without asking. A larger model runs only on dedicated runners, and only when its weights + KV pool fit the `loom` hard rules for RAM. |
| A DevLab job fails downloading a new large file | Re-run the same job until it gets past the download; never bypass the runners' mirror, never escalate it (loom-fleet `campaign.md` "DevLab"). |
| Correctness work (gates, kernel tests, a text match) | Once per GPU type, on one machine of that type (the rows above say which): its result follows the programs, model files, SDK and GPU type. Never repeat it on another machine of the same type (local Strix Halo, then a DevLab Strix Halo runner), except to rerun a degraded or infra-failed runner (methodology rule 13) or to tell a machine-specific failure (driver, firmware, memory) from a program bug. Performance is per runner job and power mode (methodology rules 5, 17 and 18). |
| A change that touches one GPU type | Run only that GPU type. A GPU type whose inputs are all unchanged (byte-identical programs, `model.json`, serve args and preset, model files, SDK, references) gets no job; the report says so. |
| A question one kernel or one layer answers | A kernel test or a `devlab-kbench` job, never a full-model job. |
| Laying out a DevLab round | One runner per card and GPU type: the round's variants of one card in one job, or jobs (devlab-perf) / variants (devlab-experiment) with one `"group"` (grouped jobs are still separate jobs: a comparison stays inside one job). Every runner starts with an empty disk and downloads the card again (`skills/loom-fleet/reference/campaign.md`, "Where runner time goes", has the cost). Separate runners only for replicas that must land on different runners. |
| Before submitting a DevLab job | Everything that can fail on a CPU fails there first: build every variant and run `loom-opt` over it, generate the kernel tests, and let the devlab-perf / devlab-experiment preflight check the experiment file's card references. A job that dies on a configuration error has already held a runner for its setup and download. |
| The unchanged baseline in the same job | Its performance sessions are the A/B's other side. When its result against the same references is stored or published (an SDK uplift's baseline card), its correctness checks run only when the candidate's same check fails (section 5; `devlab_perf.sh` job key `base_if_fail`); with nothing stored, section 5 applies. |

## 8 Decide or escalate

| Situation | Do |
|---|---|
| A technical choice (design, lever, keep/revert, debugging, a near-tie call by the rule, merging an in-scope PR that passed review, which agent owns a lane, which agent runs a runner job two agents planned) | Decide it yourself, finish, report the outcome in a line or two. Under a stated goal never pause for a go-ahead or end a turn with "should I proceed?". Finished means built, CI green and the before/after measurement in the PR: never report a draft plus the validation it still needs. |
| Follow-ups you filed during the task (gate gaps, tooling polish, investigations) | Not in the task's scope, even under an "all open issues" goal. When the user-facing outcome is done, stop and list them with one line of value each; the user picks. |
| Simplifying, streamlining or de-slopping | The same capabilities with less code and text. Before deleting code, ask whether any user loses a capability: if so, trim it or keep it opt-in; dropping a feature is a scope change only the user can approve. Committed outputs a generator reproduces are the first cuts (verify regeneration byte for byte). |
| A possible downside you would bring to the owner | First say what it changes in real use (output, speed, memory, something a user sees), with its measured size. If no user would notice it, it is not a downside: decide it yourself and do not raise it. Raise only downsides with a noticeable real-world effect, stated in those terms. |
| Only the owner can decide it (spending beyond the brief, scope, external commitments, production publishing, an action outside the brief, a change to the owner's Principles above, or merging something you believe should go in although it breaks them) | One line to the owner (in a campaign: `inbox/pm.md`); keep doing the unaffected work. |
| A PR that changes this file, methodology or another protected file | Not an owner decision unless it changes the Principles or breaks them: it is an `architecture` PR (mandate rule 4), reviewed by `method/review.md`, then merged like any other. |
| The work needs a protected file or a change outside the declared scope | Mandate rule 4: report the need and stop that change; do not work around it. |
| A change another team's repository needs | Describe it in the report; open a PR there only when the user or the brief asks for one, and never merge it. A bug whose fix is in the runtime or SDK (hrx-loom, loom-serve) is an issue in ROCm/hrx-system, not loom-skills. |
| An action was denied | Do not retry it; log it and move on. |
| The owner cites an external project or claim | Find and read it yourself (clone, benchmark docs, kernels) before asking anything. |
| A question from the owner | Answer it; a question is not a request for new work. |

## 9 Record, report, publish

- **Record every technique tried, win or loss**: `perf.py` with a label (`--reverted` for a discarded build), `bench/decisions.jsonl`
  with the rejected options and their numbers; in a campaign, one row of the technique log, with the energy and GPU-time savings beside the speed. Facts go to the KB node they were
  measured at (topic `kb-authoring`): the lesson and its evidence, not the diary.
- **Report per row**: Loom, the leader (source, date, workload), the baseline engine measured in the same job, the roof and target (with
  each revision and its reason), % of the roof, met or not, and the stop reason when not, with the gate summary; numbers from one machine, one checkpoint and the same
  workloads (`loom-benchmark`). Report outcomes against the real targets (native context, all gates, target perf), not the stopgaps
  passed on the way; list only what is still open. Add the calibration row to the device's roofline node (topic `roofline`).
- **Batch to finish**: land every code fix first, then one build, qualification and publish round; a result inside its row's band
  (section 3) never holds a delivery.
- **Credit external contributors**: work ported from someone else's package, design or kernel carries a
  `Co-authored-by` trailer for them (their GitHub noreply address, `ID+LOGIN@users.noreply.github.com`) on the commit and the
  squash-merge body, and the KB text naming the technique credits them.
- **Publish** by methodology rules 10-12: to the staging org unless the task names production; publish partial progress (a card shows
  its failing gates and rows as they are); verify the live card after every upload. Publishing a card is the job, not an extra approval.

## Mandate rules

These apply to `loom-port-llm`, `loom-optimize` and `loom-fleet` (every workflow that changes skills, kernels or cards).

1. **Declare the scope first**: the PR body carries a `loom-scope` block (kind, scopes, kernels; `loom-fleet/reference/architecture.md` "Guards")
   before any edit. Work only inside it.
2. **Opt in by scope**: a new optimization or setting applies to the measured scope (family, facet, device) and nothing
   wider; a model, GPU or quant it was not measured on keeps its old behaviour.
3. **Run `fleet/scope_lint.py` before opening the PR** and fix what it reports; a PR that reaches other models than its
   scope is split or declares `leak:` with the reason.
4. **Stop on out-of-mandate needs**: a change to a protected core file (generator core, `dual_target.py`, `build.py`,
   `kb.py`, `choices.py` legacy values, methodology, registries, card schema, workflows) is an `architecture` PR, not part
   of a targeted task. Report the need and stop; do not work around it.
5. **Review by `method/review.md`** before a change merges (its scope and checklist).

The process around these rules: `loom-fleet/reference/targeted-fix.md` (a narrow change, checklist) and
`loom-fleet/reference/campaign.md` (a team campaign); why the guards exist: `loom-fleet/reference/architecture.md`.
