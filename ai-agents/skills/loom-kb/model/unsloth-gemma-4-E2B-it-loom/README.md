# Model: unsloth-gemma-4-E2B-it-loom

## Programs: the Strix Halo optimization stack

The rule without a `when` turns on the gemma-4-E2B opt-in passes measured on Strix Halo (DevLab). Each is a registered choice (`choices.py`);
the passes live in `loom-port-llm/reference/gemma4-example/e2b_opt.py` (gemma4 kit) and `starter/draft/gen_assist.py` (assistant head).

- Decode: wave-coalesced Q8 activation quant + dead-launch pruning, no dead post-FFN norm, packed and unrolled f32 PLE matvecs,
  fused q/k/v and PLE-gate matvecs, d256 sliding attention on one-wave 8-key splits (GD_SHORT2), head_dim-512 multi-token span
  sharing, WMMA flash-decode split from 4096 keys (gfx11 only) and a parallel-load combine.
- Assistant (drafting): fused chunked argmax head over a load-time Q5_0 copy of the Q8_0 head (+5 % decode vs Q8), fused norm + quant.
- Prefill: KV-shared layers run on the gathered span-tail rows only, split-dims flash2s for the head_dim-256 sliding layers, f16-output
  m256 swiglu GEMM, producer fusions writing the next GEMM's f16 rows + scales (attention o, layer-end norm, post-add, PLE gate).
  `prefill.fuse.post_norm_noh` is true here, overriding the gemma4 family rule that keeps it off for E2B/E4B.

Measured (Strix Halo, this stack vs the published card): decode 148.9 -> 172.6 tok/s, decode_32k 103.2 -> 130.8, prefill 1k 4178 ->
12.8k, 32k 2766 -> 8.3k; gates:dev PASS, ktest 200/200. Not shipped (experiment switches): NORM_Q8_FUSE (slower), ASSIST_HEAD_Q4
(acceptance loss), GD_SHORT / GD_SHORT_FUSE (GD_SHORT2 replaces them), the tuning knobs at their defaults.

**Dual target:** the package is one dual-target build, so every key except `decode.attn.gd512_wmma` and `prefill.gemm.m256_g32` /
`m256_a32` (gfx11 kernels only, the gfx12 twins unchanged) also changes the R9700 programs. They were measured on Strix Halo; the R9700
needs its own no-regression A/B before republishing.

## Serving settings
- Strix Halo (default preset): prefill_capacity 2048 (prefill 1k +13/+7 %, 16k +2/+3 %, 32k +4/+5 %, decode tie).
- Radeon AI PRO R9700: prefill_capacity 4096 (migrated from the R9700 fit table); resolved per device by `resolve.py`, written into
  the `<first>-r9700` preset of model.json by `make_info.py build --fit`.
