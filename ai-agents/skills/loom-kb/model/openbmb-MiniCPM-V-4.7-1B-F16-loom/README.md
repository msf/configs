# Model: openbmb-MiniCPM-V-4.7-1B-F16-loom

MiniCPM-V 4.7 1B in F16 (qwen35 hybrid, 24 layers: 18 gated delta-net + 6 full attention, hidden 1024, head_dim 256, 8 / 2 heads,
untied F16 head of 248094 rows = 0.51 GB of the 1.5 GB a decode step reads; vision tower). Text-model settings on Strix Halo
(`scope.json`, each rule with its DevLab evidence):

- **Prefill chunk 4096** (`exec.prefill_capacity`, strix-halo; fleet `build.prefill`) with `memory.workspace_scratch_x` 2: at
  1024 rows the small GEMMs (k/v 16 workgroups, o/down/ssm_out 32) under-fill 40 CUs; 4096 gave +31..45 %. build.py's one-copy
  scratch estimate left native-context admission short at 4096 (x2 passes). 8192 is refused at native-context admission at any
  budget tried (15, 17 GB).
- **F16 GEMM weights staged natively** (`prefill.gemm.f16_native`): the F16 helper path (64-row tile kernel, 32-value f32 round trip)
  becomes the 128/256-row kernels; plus the Qwen3.8 prefill fusions, all of which needed F16-weight forms of their rewrites
  (`gdn_o16`, `f16o_fuse` on the `scf.if %gemm`-only row scale).
- **Chunked GDN prefill in group mode** (`hybrid.gdn.chunk11_group` with chunk11 / fuse / gate / CN16 / kbo / skip_long): the model has
  both GDN recurrence forms; group mode lets the fused 16-token-chunk kernel replace conv + norms + recurrence + gate on 64+-token spans.
- **256-row GEMM order per output width** (`prefill.gemm.m256_order`): the wide projections (qkv 6144, gate+up 3584, q+gate 4096,
  z 2048) in groups of 3 output tiles walking every row tile; the 1024/512-wide ones keep output tiles fastest (groups of 3 cost
  them ~10 % at the 4096 chunk). Prefill +2..9 % at 4096, +7..13 % at 2048; gate+up 29.8 -> 35.9 TFLOP/s.
- **Second prefill rule pair** (hrx-loom 0.3.0: prefill 1k/2k/8k/16k/32k +10.7/+10.9/+9.9/+9.2/+6.6 %):
  - `prefill.gemm.m256_f16o_mm`: the f16-output swiglu fusion had silently not applied here (F16 row scale under `scf.if %mm` with no
    else branch), so every layer kept the f32 FFN activation and its row-scale pass.
  - `prefill.last_layer_rows`: the last layer computes only the span-output rows (the DSpark taps sit before it).
  - GDN chunk option `xpf` (`hybrid.gdn.chunk11_opt` kbo,xpf): 16 head workgroups make the chunk kernel latency-bound; the next chunk's
    qkv rows in flight cut it 11 %. CN 32 loses ~6 % (no occupancy to win back with 16 heads); the fa/fb split (`prefill.gdn.fused11`) loses.
  - `prefill.gdn.ab_wmma` with F16 alpha/beta (`g_gemm_ab_f16w`, one staging slot for 32 stacked rows).
  - `prefill.gemm.cat2`: GDN qkv|z and attention k|v as one 256-row launch each (8192 wide: `m256_order` 8192:s3).
  - Still short at 1k/2k (13.5k / 15.6k vs the 19.1k / 18.65k achievable targets; 8k/16k/32k meet theirs): the 1k epoch has 5 row
    tiles per GEMM (GEMMs 42.9 vs 36.6 us/token at 16k), the GDN chunk is ~10 us/token at every length, and ~8 ms per request is head,
    sampling and dispatch outside the kernels.
- **Wave-row head** (`decode.head.wave_rows` 8, `_u` 2): 8 waves per 128-row chunk read the head at 230 GB/s (188 GB/s without it).
- **Decode attention 8 keys per block** (`decode.attn.unroll`): decode_32k +3.4 %.
- **Decode rule** (decode +3.7 %, decode_2k +0.9 %, decode_32k +6.2 %, c4 +1.5 %):
  - K/V-once split body at head_dim 256 without drafting (`decode.attn.kv_once.d256_nodraft`, 4 keys per block): before it only
    drafting packages got that body, which is why `decode.attn.kv_once.block_keys` / `from_keys` changed nothing here.
  - Row-concatenated matvecs (`decode.mv.cat`): GDN qkv|z|alpha|beta and attention q|k|v in one launch each; the 16-row alpha / beta
    grids stop being latency-bound.
  - GDN decode fusion (`decode.gdn.fuse`): q / k norms inside the recurrence, one-token conv history written by the conv.
  - Decode-only rope q|gate (`decode.attn.rope_qg`): combines with `prefill.fuse.qg_split`, which `prefill.attn.rope_qg` does not.
  - Combine unrolled 4 splits per iteration (`decode.attn.combine_unroll`): 64 serial split loads per head halved in time.

Measured and rejected: 16-key flash2s tiles at head_dim 256 (tie), 32 keys per decode block (-7 %), two softmax chains (tie),
1-token matvec workgroup target 2048 (-8 % decode) or 8192 (same program); next-block KV offset / row prefetch with the 4-key K/V-once
body (-3.7 % decode_32k), a 128-split cap (-1.5 %), the K/V-once body from 512..2048 keys (tie). 256-row F16 GEMM designs: 32-K LDS stages / three workgroups per WGP (-14..-23 %), a 64-K rewrite with clamped next-step loads
(-2..-5 %), 64-column store tiles (-6..-22 %), the tile stored through LDS (-1..-4 %: the f32 store is not the limit), LDS double
buffering (-3..-5 %), activations straight into A fragments (-6..-9 %), 128-row tiles on the narrow widths (tie / -4 % at 1k),
rows fastest (-4..-6 % at 8k-32k at the 4096 chunk).

Decode stop reasons (DevLab profiles): the matvecs and head read 1.50 GB per token at ~224 GB/s (the
~228 GB/s measured ceiling), the GDN recurrence moves its 36 MB f32 state at ~226 GB/s, and decode_32k's split attention reads the
403 MB KV at ~217 GB/s (310 us/launch); what remains is ~0.5 ms/token of 2-9 us norm / conv / rope / combine kernels.

Where the time goes (DevLab profiles): decode 7.49 ms/token device time = 4.57 matvecs (~220 GB/s,
1.0 GB) + 2.21 head + 0.71 small kernels; pf8k 0.070 ms/token at the 4096 chunk = 0.038 GEMMs (~26 TFLOP/s) + 0.011 GDN chunk +
0.009 flash attention + 0.006 producers (the FFN activation's row scale was 0.003 before `m256_f16o` applied).

With all of the above, full port on DevLab Strix Halo 85 W at the 4096 chunk (llama.cpp b1397 in the same job):
decode 137.3 (97.6), decode_2k 134.5 (94.7), decode_32k 110.2 (86.3), prefill 1k/2k/8k/16k/32k 13436/15648/15383/13230/10439
(7524/8005/8098/6257/4590), 4 streams 472.5 (255.8) tok/s; gates PASS (golden 24 prompts max gap 0.09, consistency, agent, sampling,
native-context admission 262066 tokens); kernel tests 66/66.
