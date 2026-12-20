# Trial results: the baselines to beat

One row per end-to-end trial (fresh agent, `trial_prompt.md`, Strix Halo gfx1151). Append new rows; never edit kept ones (only the latest baseline per model is kept). Wall clock is install -> done; the target is the model's roofline budget
(`loom-roofline/e2e_budget.py`: Qwen3.5-0.8B 46, LFM2.5 53, Bolt-E4B 53, flint 75, Muse-Glimmer-30B 106 min). "Contended" = another trial shared the GPU
(perf numbers then only valid from `scripts/eval.sh` on a quiet GPU, see the table at the end).

## End-to-end trials

| Date | Model | Skill rev | Wall (min) | Manual port (min) | Final gates | Max gap | Agent loop | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-01 | Qwen3.5-0.8B | faster-e2e v13 | **24.1** (budget 46) | 0 | **full PASS, AUDIT PASS** | 0.36 | 6/6 | quiet GPU; decode +27 %, prefill 1k/2k +22/+28 %, c4 +57 %, 32k prefill -20 % vs llama.cpp b1360 |
| 2026-11-01 | flint | faster-e2e v13 | **58.2** (budget 75) | 2 | **full PASS, AUDIT PASS** (agent 6/6) | 0.50 | 6/6 | quiet GPU; starter stop-token restore working from scratch; decode +25 %, c4 +14 %, prefill 1k -35 % |
| 2026-11-01 | Bolt-E4B (gemma4) | streamline v1 | **43.5** (budget 53) | 2 | **full PASS, AUDIT PASS** | 0.35 | 6/6 | gemma4 example as starter.patch + chat/gemma4.loom splice; prefill 1k/2k +46/+59 %, decode @2k +13 %, c4 -4 % |
| 2026-11-01 | LFM2.5-24B-A2B | streamline v1 | **25** (budget 53) | 2 | **full PASS, AUDIT PASS** | 0.63 | 6/6 | apply_example.sh lfm2moe; beat b1361 on every metric (decode +12 %, prefill 2k/32k +27/+54 %, c4 +17 %); MOE_R=4 won here |
| 2026-11-01 | flint | streamline v1 | 68.8 (budget 75) | 3 | full: all PASS but compare (1 prompt, 2k doc, gap 1.027 vs b1361); AUDIT FAIL on it | 1.03 | 6/6 | compare divergence is a near-tie of the reference build (token 30, gap 1.027; f32/split-K/matvec-MoE variants each match 64/64); full-context 503 at the default 56 GiB pool, rebuilt at 72 GiB |
| 2026-11-02 | Muse-Glimmer-30B | streamline v1 | 78 (budget 106) | 2 | **full PASS, AUDIT PASS** | 0.41 | 7/7 | ATEM via chat/atem.loom splice; prefill 1k/2k/32k +14/+26/+32 %, decode +6 %, c4 -2 % |
| 2026-11-02 | Qwen3.5-0.8B | streamline v2 | 25.1 (budget 46) | 0 | **full PASS, AUDIT PASS** | 0.36 | 6/6 | consolidated scripts (_lib.sh, stream(), perf_metrics) |
| 2026-11-02 | Muse-Glimmer-30B | streamline v2 | 85 (budget 106) | 2 | **full PASS, AUDIT PASS** | 0.41 | 7/7 | A/Bs on the GPU during qualify's gates cost ~11 min of qualify |
| 2026-11-02 | flint (scripts only) | one model at a time, near_tie, auto budget | – | – | **full PASS, AUDIT PASS** | 0.56 | – | full-context needle at 260k served (pool 457k, 79 GB alone); the borderline prompt is a near-tie under the new rule; a 2 s sampler never saw Loom and llama.cpp loaded together (2,700+ samples, all five models) |

## Reference lookup: scripted runs, from scratch vs derived

`.github/scripts/port_e2e.sh` (port.sh -> qualify.sh -> finalize.sh, no agent; optimization = qualify's drafting
tune), gates without the long-context needle (deferred to the nightly DevLab sweep), plain Q4_K_M. Wall clock is
port start -> evidence written, GGUF download subtracted. Pairs run on the same machine type (DevLab or local).

| Model | Where | Reference | Wall (min) | Tune (min, candidates) | Gates | Notes |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | local | off | 20.4 | 3.5, 7 | PASS (golden, compare, vision, consistency, spec, agent, sampling, over-capacity), AUDIT PASS | published as the first reference |
| Qwen3.5-9B | DevLab | off | 26.8 | 4.8, 7 | PASS (no vision: projector download bug, fixed since) | |
| Qwen3.5-9B | DevLab | auto -> the 4B (score 182) | 26.5 | 4.5, 6 | PASS (same set) | first prior: neighbourhood only |
| Qwen3.5-9B | local | auto -> the 4B | 27.4 | 3.8, 4 | PASS incl. vision | ruled-out method gets one probe; published |
| Ornith-1.5-9B | local | off | 29.0 | 5.2, 7 | PASS incl. vision | adjacent family (qwen35 fine-tune, no base model in its card) |
| Ornith-1.5-9B | local | auto -> the 9B (score 134, by architecture + size) | 27.3 | 3.9, 4 | PASS incl. vision | -6 % wall; published |
| Gemma-4-E2B (port.sh only) | local | off / auto -> Bolt-E4B | exit 3 / exit 3 | – | – | off: formats, head_dim 512 and the chat block all open; auto: gemma4 kit + reviewed config applied, the reference's chat block verified on this template leaves 6 of 26 probes (assistant text next to tool calls) |

Plan of checks: lookup code only reached by REFERENCE=auto (starter path unchanged with REFERENCE=off: programs
byte-identical); tune.py prior only with cfg["reference"]; example configs verified byte-for-byte against the HF
path. Lesson: on the starter path port.sh was already automatic, so a same-family reference saves ~1 min (the
drafting search); its value is the kit and chat block on architectures the starter doesn't cover.

## Lessons with numbers (why the skill looks the way it does)
- The default "1 h of optimization" made every end-to-end job > 1 h by construction: the budget is now
  the whole job (the model's roofline budget, `e2e_budget.py`), sized by `qualify.sh`.
- Final gates re-recorded both llama.cpp goldens (6 min for golden2 on a 0.8B): the reference cache
  made a re-run cost only the Loom side (31 -> 9.5 min on Qwen3.5-0.8B).
- A reference example for the architecture family cut the Bolt hand port from ~45 to ~5 min.
- Gate cost on a 30B dense model is dominated by llama.cpp generating ~2,400 golden tokens at 9 tok/s:
  one question per long document, 64 tokens per short prompt (halves it).
- In-trial perf under contention swung 2-3x between back-to-back runs; only interleaved or quiet-GPU
  numbers decide.

## Image input

`port.sh` with stage 2b (no hand-work after the kit, as for text), then the vision gate
(`vision_golden.py`: 6 images, prompt tokens + replies vs llama.cpp b1362 `--mmproj`, one model at a time).
Encoder: whole-encoder per-row cosine vs `ref_vit.py` (which matches `llama-mtmd-debug`).

| Model | Projector | Port (stages 3-6) | Encoder cos | Vision gate | Text gates on the vision package |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | qwen3vl_merger (F16) + M-RoPE | 1 min | 0.99999 | PASS: 3 identical, 3 near-tie (max gap 0.13) | fast PASS (24 goldens up to 33k, max gap 0.36; consistency) |
| Bolt-E4B | gemma4v (BF16) | 1.5 min | 0.9999996 | PASS: 5 identical, 1 near-tie (0.01) | smoke (chat, tool call) |
| Gemma-4-E2B | gemma4v (F16) | dev package | 0.999998 | PASS: 5 identical, 1 near-tie (0.36) | smoke |
| Muse-Glimmer-30B | muse-glimmer (BF16) | 2 min | 0.99998 | PASS: 4 identical, 2 near-tie (0.31) | smoke |

Text-only programs of the starter (Qwen3.5) and of every example (Bolt, LFM2.5, flint, Glimmer configs)
are byte-identical to main's. LFM2.5 and flint ship no projector.

## Quiet-GPU evaluations (`scripts/eval.sh`), the only perf numbers to compare across revisions

Measured 2026-11-01 with `GATES=0 scripts/eval.sh` (perf only; the trials' own full gates are in the
table above), one package at a time on an idle GPU, llama.cpp b1360 (latest lemonade release), medians of
3 interleaved rounds. tok/s, Loom / llama.cpp (margin). Each package against its own GGUF (base Bolt used
UD-Q6_K_XL, the others the quant `pick_gguf.py` chose).

| Model | Skill rev | Decode | Prefill 1k | Prefill 2k | Prefill 32k |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | main ea305b0 | 223.9 / 181.4 (+23%) | 9111 / 7558 (+21%) | 9078 / 7425 (+22%) | 3566 / 4667 (-24%) |
| Qwen3.5-0.8B | faster-e2e v1 | 265.1 / 180.7 (+47%) | 9071 / 7494 (+21%) | 8991 / 7446 (+21%) | 3553 / 4606 (-23%) |
| Bolt-E4B | main ea305b0 | 40.7 / 33.9 (+20%) | 1863 / 1504 (+24%) | 1867 / 1470 (+27%) | 768 / - |
| Bolt-E4B | faster-e2e v6 | 47.0 / 40.0 (+18%) | 1855 / 1239 (+50%) | 1932 / 1214 (+59%) | 855 / - |
| LFM2.5-24B-A2B | faster-e2e v3 | 100.9 / 84.0 (+20%) | 1732 / 2000 (-13%) | 1882 / 2076 (-9%) | 1832 / 1647 (+11%) |
| flint | faster-e2e v7 | 61.0 / 46.9 (+30%) | 765 / 1212 (-37%) | 1226 / 1187 (+3%) | 1108 / 871 (+27%) |
| Muse-Glimmer-30B | faster-e2e v5 | 12.2 / 11.3 (+8%) | 388 / 335 (+16%) | 420 / 333 (+26%) | 408 / 307 (+33%) |

(Bolt 32k: the 32k document is ~35k tokens with Gemma's tokenizer, over eval.sh's 34k llama.cpp context.)
Open perf gaps worth a campaign: long prefill on Qwen3.5 (-23% at 32k, measured 2026-11-01 on the gated delta-net prefill design then
in use, which was sequential), short prefill on the MoE ports (LFM2.5, flint at 1k: flint's 4096 chunk regressed 1k).

## Cross-agent GPU validation (2026-11-09)

Qwen3-0.6B Q4_K_M (`unsloth/Qwen3-0.6B-GGUF`), using the published Qwen3-1.7B
cousin (`loom-fun/ggml-org-Qwen3-1.7B-loom`). Skills `451d63e`, hrx-loom 0.1.0,
Windows / Radeon 8060S. Each agent built its own package from the same checkpoint.

| Agent | GPU kernels | Correctness gates | Tool/history, thinking on and off |
|---|---|---|---|
| Claude Code 2.1.302 / Sonnet 5.5 | 57/57 | 7/7 PASS | PASS |
| Codex 0.167.0-alpha.3.2 / CLI default | 57/57 | 7/7 PASS | PASS |
| Pi 0.73.1 / local Qwen3.5-35B-A3B | 57/57 | 7/7 PASS | PASS |

Gates: golden, compare, consistency, spec, agent, agent_think_off, sampling.
Needle tests were excluded. All three also passed independent live tool-response
checks against their GPU deployments. Pi was rechecked against the same ROCm
`c08d28d` reference as Claude/Codex. Reference discovery exposed exact-target
metadata, but no exact-target code or weights were reused; these were not blinded
trials. Shared-machine timings do not establish stable performance gains.
