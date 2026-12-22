# Family gemma4: prefill

## Gemma-4-E2B prefill on the R9700 (gfx12): where the time is and what moved it

Share of the 2k / 8k / 16k / 32k prefill by kernel group (base stack): q4_k/q6_k GEMMs 63 / 55 / 48 / 38 %, flash attention d512
(7 global layers) 7.7 / 18.4 / 29.8 / 44.8 %, flash d256 (28 sliding layers) 9.8 / 8.2 / 6.4 / 4.9 %, row scale 9.3 / 6.7 / 5.9 / 4.6 %
(the f32 FFN tensor alone is ~60 % of it), norms ~4 %, f32 PLE GEMMs 1-3 %. A doubled launch site must be matched on
`apply<@selN_<kernel>` (a plain `g_gemm_` regex also hits the template providers and runs the kernel four times).
- **Swiglu GEMM + row scale as one gfx12 launch group (+4.2 / +5.4 / +4.6 / +4.1 / +3.1 % at 1k / 2k / 8k / 16k / 32k).** `g_row_scale_f16`
  reads the f32 FFN tensor twice (50-100 MB per layer at 2k rows, DRAM bound, ~5.6 % of the prefill) to write an f16 copy. The gfx12
  twin `<K>_f16o_rdna4` of the swiglu GEMM stores f16 itself and writes the scales its consumer reads, (1, 1) per live row and (0, 0)
  per dead one, from n-tile 0. The row scale only matters at |f| >= 8192 (f16 overflow protection), so the unscaled f16 result is the
  same numbers except for rows that large (a value above 65504 becomes inf). `f16o_fuse.py` rewrites the program with `// dual-group:`
  launch groups (dual_target.py): the gfx11 provider launches the swiglu GEMM and the row scale, the gfx12 provider the one twin.
  Opt-in per model: llm_config `rdna4_f16_ffn` (env `GEMM_F16O=swiglu`); `LOOM_RDNA4=0` and gfx11 are unchanged. The ktest cases
  (`gm_*_sw_*_f16o`) launch the twin directly on gfx12 and are skipped elsewhere.
- **Sliding flash (d256) from `gen_flash2s.py` (+4.7 / +2.9 / +2.3 / +1.4 / +1.0 %).** gemma4's sliding kernel is the generic
  `gen_flash2.py` (Q reloaded every key tile at head_dim 256); its gfx12 twin is the split-dims kernel (same launch signature;
  `FLASH2_SWA_TWIN=s`, set by the kit).
- **Lazy O^T rescale (+1.0 / +1.7 / +2.0 % at 8k / 16k / 32k; bit-identical).** The 64 multiplies per wave and key tile that rescale
  the output accumulators by exp(m_old - m_new) are skipped when no query column of the wave changed its running max
  (`kernel.subgroup.vote.any`); a column whose max did not move has alpha == 1 exactly.
- **d512 global-layer flash is issue bound, no single hotspot.** Ablations (`FLASH2_ABL`, outputs garbage) as share of the kernel at 32k:
  barriers 30 % (three per 16-key tile and 16 waves), V^T staging stores 20 %, S MMAs 22 %, PV MMAs 19 %, exp 17 %, global K/V loads
  12 %. ~650 instructions per wave and tile for 16 WMMAs; WMMA/VALU do not overlap. A workgroup may reserve at most 65536 bytes of
  workgroup memory on gfx1201 (TARGET/051). Per-token elementwise kernels (norm, row scale) are bandwidth bound: 64 / 128 / 256 threads
  per row are the same in the `e2b_small` kbench (norm 33 us, row scale 10 us at 2048 x 1536 f32). Tried on this SDK, not worth it
  (changes vs the stack above): prefetching the next K/V tile into registers (-6..-13 %: the loads sit behind an `scf.if` phi and are
  waited for at once), eight head groups per KV head / 4 waves per workgroup (`FLASH2_NG512=4`: -5..-11 %), two keys per staging lane
  with one 32-bit V^T store (-2..-4 %), S partials exchanged as lane vectors, mask-free hot loop, flat V^T store indices, hoisting the
  page-map pointer (each ~0 to +0.5 %), 16-key tiles for the sliding kernel (`FLASH2_KT256=16`: -0.5..-1.8 %), a two-barrier
  pipelined loop (`FLASH2_PIPE=1`, flash2_pipe.py: correct, -0.8..-3 %). The backend copies loaded vectors into other registers right
  away (`s_wait_loadcnt` before the first S MMA) and issues the K fragment loads one at a time with `s_wait_dscnt 0` before each WMMA
  (216 VGPRs), so IR-level prefetch restructures do not pay. The knobs stay opt-in.
- **d512 global-layer flash: two heads per wave, key-split loop (`FLASH2_B=2`, `flash2_b2.py`; +7.3 / +11.7 / +18.8 % at 8k / 16k / 32k,
  +2.6 % at 2k, +0.8 % at 1k over the stack above).** The kernel is bound by the K / V fragment loads, not the instruction count: each
  wave takes TWO query heads, so a K fragment and a V^T fragment feed two WMMAs and a workgroup requests half the K / V bytes per
  query row (128 WMMAs per wave and 64-key block, 2 barriers, single-buffered exchange: 40 KB of workgroup memory, three workgroups
  per WGP; double-buffered 50 KB is slower: 18.2k / 16.6k / 13.4k tok/s). Q^T of the two heads (32 KB f16) is staged once per
  workgroup; four heads per wave would need 64 KB. Did not move it (8k / 16k / 32k tok/s vs 17.1k / 15.2k / 11.9k): K and V^T
  fragments straight from the arena with `global_load_tr_b128` (`flash2_direct.py`, 17.4k / 15.5k / 12.3k) or shared through workgroup
  memory (17.2k / 15.2k / 12.0k), 256 dims per wave and two waves per head (spills 256 VGPRs, 14.7k / 12.0k / 8.4k), eight waves per
  workgroup instead of 16 (+2 / +3 / +4 %), a key-split loop with one softmax per S tile and one head per wave (ties). Remaining cost:
  per-load scalar address math (~17 SALU per V^T load) and loop-carried accumulator copies (~150 v_mov per block); a divergent base is
  rejected by the fragment-load lowering (`fragment_memory.dynamic_stride`).
- **Prefill chunk with the stack:** 4096 vs 8192 vs 2048: 16.5k vs 16.4k vs 16.3k (1k), 18.1k vs 18.1k vs 17.6k (2k), 17.2k vs 16.8k vs 17.1k (8k).

## KV-shared E2B/E4B/Bolt pruning

`prefill.prune_shared` opts shared-KV Gemma4 models into the kit's `prune_shared_rows` pass. Only `@llm_advance` changes: after the first shared layer and any required DFlash feature captures, a new token-info buffer marks every non-final live row of each span as padding, and attention lists are rebuilt from it. KV owners, verification and drafting stay unchanged. Epochs below 64 rows copy the metadata unchanged. `PRUNE_SHARED=0` builds the unpruned A/B variant.

The pass requires the SDK 0.2+ `command.def` spelling and fails if the expected advance prologue or first shared-layer marker disappears. A pass anchored to the old `command.program.def` spelling silently disabled the optimization after migration: keep a generated-program assertion, not just a patch-application check.

DFlash is an additional consumer of non-output rows: Bolt captures target features after layers 5/11/17/23/35. Pruning at the first shared layer (24) corrupts the later tap's non-final rows even though verification can preserve target text. The pass therefore starts after the last actual `g_dfl_tap` capture (layer 36 for Bolt), or skips pruning when the final layer is tapped. Assistant catch-up consumes only the final hidden row per span, so its pruning boundary stays at the first shared layer. Check feature consumers before calling rows unused. The llama.cpp Gemma4 graph guards `prune_shared` with `!cparams.embeddings_layer_inp[il]` across shared layers (`src/models/gemma4.cpp`).

## Pruning scope and preset

- Default scope enables only Bolt, at chunk 2048, pruning after its layer 35 feature capture. Prefill 1k-32k: Strix +6.78..16.98 %, R9700 +15.22..18.53 %. Weakest rows stay within their bands (Strix decode2k -2.12 %, R9700 decode32k -2.62 %, streams4 at worst -0.20 %). Saved texts match 3/3, native text (130997/131072) and uncached image (131007/131072) requests complete on both GPUs. Isolated draft-acceptance flags on single replicas (Strix decode2k -5.37 %, R9700 decode32k -4.30 %) did not repeat across replicas; the throughput promotion tool does not adjudicate acceptance (full gates, strict outputs and preserved feature rows do). Do not rerun merely to erase flags.
- Bolt SDK 0.2.0 fixed preset: chat, context 131072, prefill 2048, rows 4, depth 3. Fixed pool positions equal context; a legacy `cap_pool` field does not constrain this SDK. Native backing 30,912,544,768 B total INCLUDES 7,516,192,768 B workspace (workspace is a subset of storage, not additional; runtime/device/pool.h:94-108), with zero exhausted/over-budget counters (post-request observations, not peaks).
- E4B stays out of the default scope: one of five strict concurrent-output trials diverged on Strix (the later diagnostic passed, but candidate and ungated programs were byte-identical, so it identified no fix). Keep its canonical 1024-token chunk and 31 GB nightly budget until strict consistency is resolved.
- E2B stays out too: R9700 strict same-job comparisons fail on both base and candidate, and an ungated assistant candidate still fails all five trials with the same prompt 0/token 6 divergence (removing the occupancy gate is not a fix). Keep its canonical 1024-token chunk, R9700 4096-token execution override and 16 GB nightly budget.
- E2B/E4B pruning is experimental opt-in only: `PRUNE_SHARED=1` with `--prefill 2048`.
