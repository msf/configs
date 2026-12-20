# Strix Halo: roofline calibration

## Roofline calibration (achieved efficiency per class)

Ceilings are from `roofline.py --device strix-halo` (228 GB/s measured, 59 TFLOP/s spec). The default compute ceiling is the measured 85 W sustained rate (43.8 TFLOP/s, `--power 85w`; `--power spec` = 59): the prefill fractions below are of the 59 TFLOP/s ceiling (x 1.35 for @ 85 W). Achieved numbers are end-to-end and client-side, from tuned Loom ports. `EFF` in `roofline.py` is the best (or a representative) value per class. Add one row per finished optimization campaign, including ones that missed their target. Card values come from DevLab `devlab-perf` jobs with the active wait (`amdgpu://?completion_spin_ns=4294967295`), which match or beat these rows.

| Model (arch, quant) | Metric | Ceiling | Loom achieved | Eff | llama.cpp ROCm | Note |
|---|---|---|---|---|---|---|
| Nemotron-3.5-Bolt-E4B (gemma4 dense, Q4_K_M) | decode | 68.1 | 61.1 | 0.90 | 52.7 | adaptive matvec rows, fused QKV, paired-row geglu |
| 〃 | decode @1k | 66.8 | 59.2 | 0.89 | 50.6 | |
| 〃 | decode @2k | 66.2 | 57.9 | 0.87 | 48.7 | |
| 〃 | prefill 1k | 7146 | 1830 | 0.26 | 1593 | head_dim 256/512: no flash2, simple split attention |
| 〃 | prefill 2k | 7094 | 1801 | 0.25 | 1678 | |
| 〃 | c4 steady | 255 | 165 | 0.65 | 157 | |
| Bolt-E4B, adaptive rows only | decode | 68.1 | 60.0 | 0.88 | 52.7 (b1355) | fused QKV / paired-row not applied |
| 〃 | prefill 1k / 2k | 7146 / 7094 | 2201 / 2339 | 0.31 / 0.33 | 1593 / 1678 | new flash prefill kernel for head_dim 256/512 |
| 〃 | c4 steady | 255 | 169 | 0.66 | 157 | |
| LFM2.5-24B-A2B (lfm2moe hybrid: 30 short-conv + 10 attention layers, MoE 64×4, Q4_K_M) | decode | 140 | 100.4 | 0.72 | 97.3 (b1355) | MoE decode below 0.78 |
| 〃 | prefill 1k / 2k | 13208 / 12970 | 2677 / 2744 | 0.20 / 0.21 | 2140 / 2213 | prefill chunk 4096: every chunk reads all 64 experts |
| 〃 | c4 steady | 204 | 185.7 | 0.91 | 158.9 | |
| Qwen2.5-0.5B-Instruct (qwen2 dense, Q4_K_M/Q5_0) | decode | 551 (target 377 with per-layer floor) | 289 | 0.52 | 288 (b1355) | small model: per-layer launch cost dominates |
| 〃 | prefill 1k / 2k / 16k | 77769 / 73596 / – | 17571 / 18571 / 11920 | 0.23 / 0.25 / 0.28 | 13851 / 13890 / 8202 | |
| Flint (MoE 256×6, int4 q4_1) | decode | 130 | 99–104 | 0.78 | 62 | expert gather bound |
| 〃 | decode @32k | 82.7 | 63 | 0.76 | 48 | |
| 〃 | prefill 2k | 11946 | ~2650 | 0.22 | 1509 | |
| 〃 | prefill 32k | 7041 | 1976 | 0.28 | 1047 | |
| 〃 | c4 steady | 244 | 181 | 0.74 | 152 | |
| Muse-Glimmer-30B (dense, Q5_K_M) | decode | – | 13.1 | – | 12.4 | |
| 〃 | prefill 2k / 32k | – | ~430 / 420 | – | 355 / 359 | |
| Qwen3-0.6B (dense, Q8_0; starter, no tuning) | decode / decode @2k | – | 252 / 179 | – | 253 / 193 | per-layer launch and attention cost dominate at 2k |
| 〃 | prefill 2k | – | 13.0k | – | 10.5k | |
| 〃 | c4 steady | – | 690 | – | 578 | |

Observations:
- Dense decode reaches about 0.9 of the bandwidth roofline. The last 10 % is the
  per-layer small kernels plus attention.
- Prefill end to end was ~0.25–0.33 of WMMA peak in these ports, even though the GEMMs alone reach ~0.5.
  Attention, norms and dispatch made up the rest. Those ports ran the norms, row scales and
  attention as separate passes over DRAM; a target above ~0.3 comes from the GEMMs (LDS double-buffering,
  dequant into fragments) and from fusing those passes into the GEMM prologue/epilogue (later cards
  did: `device/rdna3/prefill.md`, `facet/hybrid-gdn/prefill.md` epilogue fusions).
- Targets for a new architecture are an out-of-sample prediction from these rows. Record the result here.
