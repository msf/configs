# Topic: kernel-debug (root-cause a wrong or numerics-moving kernel, cheapest rung first)

A fused or rewritten kernel that fails a gate, moves greedy text or disagrees with the old path is a bug to root-cause
(topic `optimize-loop`, gates). This node is the method; the tools are in `skills/loom-optimize/kdebug/`. Compile errors and
prover facts are topic `ir-debug`; SDK tool flags in general are topic `sdk`.

## Contents

- Rules
- The ladder
- Rung 1: static, no GPU
- Rung 2: loom_interp.py, the kernel IR on the CPU (no GPU)
- Rung 3: one kernel on the local GPU
- Rung 4: one full-model correctness run
- Reading a numerics move: bug or reordering
- Worked cases

## Rules

- **GPU seconds are the scarcest resource.** Do every check that can run without a GPU first. A GPU rung runs one kernel
  (or one fused chain) at the failing shape, never the model, and batches its runs into one `gpu.lock` slot.
- **Correctness does not depend on the machine.** The last rung is ONE full-model correctness run on whichever GPU is free.
  A correctness result is never re-run on another machine of the same GPU family (local Strix Halo and DevLab Strix Halo
  give the same answer). DevLab is for what differs there: 85 W performance, the other GPU family (R9700) and parallel
  capacity.
- Start from the evidence: which output, which shape (tokens, rows, dead rows, padding), which build. Reproduce it on the
  lowest rung that can show it, then climb only when that rung cannot.
- Every check gets a negative control (a deliberately broken variant that must be caught). A tool that reports nothing on
  the broken variant proves nothing on the real one.

## The ladder

| Rung | Tool | Wall time (measured) | Catches |
|---|---|---|---|
| 1 static | `view_lint.py PROGRAM.loom` | 1.3 s on a 7 MB program; BARRIER rule 10-12 s over a 58-model fleet build | a kernel reading a shared buffer with another record layout than its writer; global data handed between lanes across `kernel.barrier<workgroup>` |
| 1 static | generator text diff; `loom-compile --root=@k`; `loom-opt --dump-ir-after-all` | 0.1-1 s | changed math in the emitted text; prover diagnostics; which pass changed a kernel |
| 2 host | `loom_interp.py test FILE.loom` | 1-5 s per mixer case; 32 cases 110 s | wrong values; races (workgroup and grid barriers, per barrier memory space); out-of-bounds views; false `index.assume` facts; output bytes written 0 or 2+ times; barriers that never release |
| 2 host | `loom_interp.py --promote f64` + `npy_diff.py` | 4 s per case | lost term (persists in f64) vs reordering (vanishes); which side is more accurate; the first stage that moves |
| 3 GPU | `loom_interp.py slice` then `loom-test --sanitizer=none,race,access` | 0.3-1.6 s of GPU per run for 3 cases (the lock queue was 15-25 min) | the hardware's WMMA accumulation and afn math bit for bit; GPU-only behavior (co-residency); a check of the interpreter |
| 4 GPU | one `LEVEL=dev` gates run on the fixed build | minutes | the verdict |

## Rung 1: static, no GPU

- **Record-layout lint.** `python skills/loom-optimize/kdebug/view_lint.py b/<pkg>/program/llm.loom` maps every
  `kernel.launch` argument of every command program to the kernel parameter, and reports each kernel that reads a
  token-indexed buffer (`view<[%tokens]x...>`, zero offset, 2+ dims) with a record size no writer of that buffer uses.
  `--strict` also compares readers of buffers that no kernel in the program writes. Run it on every package build that
  added or changed a kernel.
- **Barrier-space lint (`BARRIER`, same tool).** Which memory each barrier orders: topic `sdk`, "barrier memory spaces".
  The lint reports a kernel of more than one wave that stores to a global buffer (a launch parameter or
  `buffer.alloca<global>`), crosses a `kernel.barrier<workgroup>` and then loads or atomically updates the same buffer at an
  address it cannot prove is the storing lane's own (same view, same index expression, affine in the workitem id). Not
  reported: a `kernel.barrier<global>`, or a release `buffer.fence` before a workgroup barrier and an acquire fence after it,
  between them; a write and a read that are both atomics (grid-barrier counters). Loop bodies are walked twice, `func.call`
  bodies are followed. Lanes of one wave inside a larger workgroup cannot be told apart statically: such a finding goes to
  rung 2, which models waves. `--no-barrier` skips the rule.
- **Text diff of the generator output.** Emit the old and new kernel from the same generator parameters and diff them
  before running anything; most "it moved numerics" questions are answered by reading which rounding points
  (`fptrunc`, `roundf`, `fptosi`) and which reductions changed.
- **The compiler's own checks.** `loom-compile FILE --root=@k --target=amdgpu:gfx1151 --output=k.hsaco` (prover
  `SUBRANGE/*` diagnostics: topic `ir-debug`), `--compile-report=summary` then `loom-compile-report show|diff` (spills,
  waits, register tier). IR at pass boundaries: `loom-opt FILE --pipeline=source-low --dump-ir-after-all
  --dump-ir-format=jsonl --dump-ir-output=DIR/`, then diff `DIR/ir/*` of two variants to see which pass made them differ;
  `--pass-reproducer=r.loom` writes a rerunnable file when a pass fails.
- `index.assume` is an unchecked promise the compiler optimizes on. Rung 2 checks every assume at run time;
  `sanitizer.assert.value %x [range(...)]` makes one checked on the GPU.

## Rung 2: loom_interp.py, the kernel IR on the CPU (no GPU)

`skills/loom-optimize/kdebug/loom_interp.py` executes the generator's kernel text on the CPU: every lane of every
workgroup in lockstep, in IR operation order and dtypes, with every memory access recorded. It runs the same
`check.case` records loom-test runs, so existing kernel tests (make_kernel_tests.py, hc_ktest.py, ab_kernel.py output)
run unchanged. It is the default first execution rung for every correctness question ("where does it diverge, and
why"), WMMA kernels included: on three parked numerics-moving kernels it answered both halves in 80-92 s of CPU with
0 GPU seconds, while the GPU rung answers only "where" (no f64) after a 15-25 min `gpu.lock` queue.

The SDK's CPU path covers less: `loom-test --device=task` (x86) rejects workgroup barriers, subgroup ops and workitem
ids, has no sanitizers, and maps no 16x16 WMMA fragments; the VM oracle profile runs only `func.def` references.
Rewriting workitem ids into a lane loop lets the barrier-free fifth of a program run there (49 of 247 kernels of a
decode+prefill program), bitwise equal to the interpreter and 38x faster on a 262 k-lane grid, but it cannot run a
kernel with a barrier, a subgroup op, WMMA or a grid barrier. Use it only to rerun a big barrier-free grid fast.

```
python loom_interp.py ops FILE.loom                       # ops it has no handler for; WMMA is modeled for gfx11 only
python loom_interp.py test FILE.loom --case @c            # PASS/FAIL per expectation + findings
python loom_interp.py test FILE.loom --promote f64 --dump-dir d64 --dump %lo   # f64 arithmetic, any SSA value dumped
python loom_interp.py test FILE.loom --workgroups K=0:4      # a window of K's grid (big grids); expectations SKIP, diff dumps
python loom_interp.py test FILE.loom --no-access-log          # numerics only: no race/coverage log, ~1 % of the memory
python npy_diff.py d32 d64                                # per-stage diff: max abs, median rel, ulps, int8 codes moved
```

Findings it prints (all but `COVERAGE` fail the run):
- `RACE`: two lanes touch a byte, one writes, and no barrier (same workgroup) or release-arrive -> acquire-wait (grid
  barrier) orders them (two atomics never race). A barrier orders the memory topic `sdk`, "barrier memory spaces", says (the
  fence pair: a release with no global store of the lane after it, then the barrier, then an acquire), and lanes of one
  subgroup see each other's global accesses without one. `--barrier-orders-all` makes every barrier order every buffer (to
  tell a barrier-space finding from another race). A grid barrier counts only the arrives its spin
  loop is guaranteed to have seen (the smallest counter value that ends the loop), not what lockstep happened to show.
  An arrive publishes the arriving lane's writes and its workgroup's writes before a workgroup barrier; a wait reaches
  the other lanes of its workgroup only after the next workgroup barrier.
- `OOB`: an index outside the view's dims, or bytes outside the buffer.
- `ASSUME`: an `index.assume` / `scalar.assume` fact that is false for some lane.
- `DEADLOCK`: a spin loop that never ends (barrier target and arrive count disagree).
- `DIVERGENT_BARRIER`: a `kernel.barrier` or workgroup collective reached by only part of a workgroup.
- `DIVIDE_BY_ZERO`: an integer division by zero in an active lane.
- `COVERAGE`: bytes of each written buffer written, and bytes written by more than one lane.

WMMA (`vector.fragment*`, `vector.mma`) follows the gfx11 wave32 16x16x16 layout, with exact products and one rounding
per mma. The gfx1151 WMMA unit is less exact than that: on an f16 GEMM (K = 2048) its error reached 2^-17 of
sum |a b| (median 2^-22.7) where the interpreter's model gives 2^-23.4, i.e. up to 3.9e-4 absolute on outputs of ~0.3.
So the interpreter answers "is the math right, is there a race, which side is more accurate", and the GPU rung answers
"how far does the hardware's WMMA move it". A wrong fragment layout would show as O(1) errors.

Numerics differences from the GPU: `<afn>` math is computed exactly, subgroup and workgroup reductions use a butterfly
tree, `fmaf` rounds once from f64. Other ops follow numpy's IEEE arithmetic in IR order, so a GPU-vs-interpreter
difference well beyond the ulps of those ops is worth explaining before trusting either side.

CPU rungs run under a memory cap (`systemd-run --user --scope -p MemoryMax=24G python loom_interp.py ...`), one large
run at a time; slice big grids (`--workgroups`, `slice --case`) rather than running them whole. The race and coverage log
costs ~100 bytes per accessed byte: a 24-workgroup attention case needs over 16 GiB with it and 0.14 GiB without it
(`--no-access-log`, 39 s). Over `--mem-limit` (default half of MemAvailable) a launch stops with a MemoryBudget message
suggesting a smaller window, instead of the machine killing the session.

Build the cases the way the model runs, not the way the old test did:
- the in-situ geometry (padded row strides, with NaN in the padding so a stray read poisons the output);
- real weights from the GGUF for several layers, not one;
- inputs with outliers and a range of scales (real residuals have channels 10-60x the rest), every packet size the
  kernel accepts (t = 1 and the maximum), dead rows mid-epoch;
- producer kernels from the program for metadata (token info, routes), not hand-made arrays: a reader with the wrong
  record layout agrees with a hand-made input built with the same wrong layout.

## Rung 3: one kernel on the local GPU

- `python loom_interp.py slice FILE.loom --case @a --case @b --json gpu.loom` keeps only those cases and the kernels and
  funcs they reach (loom-test compiles every kernel of the file it is given).
- One `gpu.lock` slot for all runs, each with `--file-output-root=DIR`:
  `loom-test gpu.loom --device=amdgpu --sanitizer=none|race|access --sanitizer-reporting=report-only`.
- `npy_diff.py gpu_dumps interp_dumps`: the GPU and the interpreter agree to the ulps of the ops listed above, or one
  of them is wrong.
- A kernel A/B against the old path (`ab_kernel.py`) needs its negative control (topic `ir-debug`).

## Rung 4: one full-model correctness run

Only a fix that passed rungs 1-3 goes to the model: one `LEVEL=dev` gates run (topic `optimize-loop`) on whichever GPU
is free. It is the verdict; it is not repeated on another machine of the same GPU family.

## Reading a numerics move: bug or reordering

Run the old and new kernel in the interpreter on the same stress cases, in f32 and with `--promote f64`.
- **Differs in f64 too:** different math (a lost or doubled term, a wrong index, a stale input): a bug. `npy_diff` over
  the per-stage dumps names the first stage that moves.
- **Agrees in f64, differs in f32:** the same math summed in another order or rounded at other points. Also diff each
  kernel's f32 run against its own f64 run: the one that moves more is the less accurate one. A large relative move with
  all int8 codes equal means a cancelling sum; a code that moves sits on a rounding boundary (|v - (k + 0.5)| ~ 1e-4).
- Reordering is not a bug, but it still moves greedy text at near-ties. The only fix that keeps such a kernel
  numerics-neutral is bit-exactness: reproduce the base's per-lane partition, reduction tree and rounding points, and
  show bitwise-equal outputs in the interpreter before any GPU run. Otherwise the variant is judged by the gates.

## Worked cases

| Case | Rung that found it | Wall time | Result |
|---|---|---|---|
| A reader viewing [t]x2 i32 token records over the [t]x4 records the token-info kernel writes (HC act kernel) | 1, `view_lint.py` on the pre-fix package | 1.3 s | 2 findings (verify and advance programs), 0 false positives on that and two later packages |
| Fused one-launch decode HC mixer with split grid barriers, ~0.6 nat shift at the first greedy divergence | 2, interpreter, 9 lane cases + 32 stress cases, f32 and f64; 3, three cases on the GPU | 22 s + 110 s + 4 s; GPU 2.5 s | no race, OOB, false fact or coverage gap (wait removed: 14 k racy bytes reported; off-by-one target: deadlock reported); no GPU sanitizer finding. One stress case moves 1.4e-4 in h (5 int8 codes) in f32 and nothing in f64; the chain's f32 down projection is the side off the f64 result, on the GPU too (1.37e-4 vs 4.8e-7). Reordering, not a bug |
| Packed QSA tile attention (8 tokens share the union of key tiles; WMMA), moves greedy text on 6k/15k prompts | 2, interpreter with `--no-access-log` (whole case), f32 and f64; races on a 3-workgroup window; 3, one GPU run | 39 s + 41 s (window with the log: 175 s, 5.3 GB); GPU 0.2 s after a 21 min lock queue | packed vs unpacked 4.8e-6 in f32 and still 4.8e-6 in f64, both sides 6.9e-6 off their own f64 run, same count of f16 rounding points: the f16 probability tile is rounded at a different running-max scale. Inherent to packing, not a lost term. GPU agrees (packed vs unpacked 4.8e-6; GPU vs interpreter 6.7e-6) |
| Alpha/beta projections as one f16 WMMA GEMM (greedy text moved) | 2, interpreter f32 + f64 + a numpy split of the error; 3, one GPU run | 28-38 s + 43 s; GPU 0.05 s | the f64 run equals the f16-weight reference bit for bit: the move is the f16 weights (3.2e-5 vs f32 weights), not a bug. The race log also showed waves 4-7 recomputing and rewriting the tiles of waves 0-3 (2x WMMA work) and 4 lanes staging each x row. The GPU's WMMA adds up to 3.9e-4 (above) |
| The interpreter itself rounded `roundf` half to even, so a 4-token case showed a 5.7e-3 move the GPU did not | 3, `npy_diff` of GPU dumps vs interpreter dumps | 0.2 s | fixed (half away from zero); interpreter and GPU now agree to 9.5e-7 on every float output. Rung 3 checks rung 2 |
