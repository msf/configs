# Family gemma4: decode

## Nemotron-3.5-Bolt-E4B drafting: BF16 drafter converted to Q8_0 at load, Q4_0 proposal head

The BF16 DFlash drafter (NVIDIA's file, which the card references) is converted to Q8_0 at load and the proposals read a Q4_0
head copy (weight policies, `prep_weights.py`). DevLab Strix Halo, Bolt-E4B Q4_K_M, perf.py means of 4 runs, c4 median of 3,
depth 3, llama.cpp b1368 with the same BF16 drafter at n-max 7:

| | decode | @2k | @32k | prefill 1k / 2k / 8k / 32k | c4 |
|---|---|---|---|---|---|
| Loom, Q8_0 drafter + Q4_0 head | **98.0** | **81.4** | **63.6** | 2310 / 2430 / 2073 / 1017 | **223.9** |
| Loom, BF16 drafter as published | 82.6 | 70.6 | 53.4 | 2289 / 2416 / 2078 / 1013 | 189.5 |
| llama.cpp, DFlash n-max 7 | 79.9 | 60.4 | 37.7 | 1407 / 1400 / 1625 / 782 | 186.6 |

- Per step on the essay: BF16 drafter 25.1 ms and 2.09 tokens; Q8_0 drafter 23.5 ms (same tokens); plus Q4_0 head 22.1 ms and
  2.16 tokens. The BF16 drafter costs ~9 % of drafted single-stream speed against Q8_0 (twice the bytes per proposal on the
  f32-activation 4-token matvec); a requantized copy cannot be referenced by a published card.
- Depth 3 is the package setting: same short decode as depth 7 on perf.py's essay, better with KV in use and with 4 streams
  (verifying 4 x 8 tokens takes the GEMM). With the BF16 drafter, 4 drafting streams trailed no drafting (c4 197 vs 211: a 4 ms model
  step leaves little to win at 39 % acceptance).
- Comparing with llama.cpp: llama-server turns thinking on by default, the package follows the template's default (off), so
  pass the same `enable_thinking` to both (perf.py `--thinking`; text_match.py shows the same text up to near-ties). llama.cpp's
  decode is bimodal across runs on DevLab (~97 on the first request of a fresh server, 73-81 after): compare means of several
  runs. With llama.cpp at its best n-max (3), one runner each: thinking off 97.6 vs 61.4 tok/s (n-max 7: 50.1), @32k 63.4 vs 49.6,
  c4 219 vs 165; thinking on 113.1 vs 83.5 (n-max 7: 82.5), @32k 72.9 vs 51.9, c4 270 vs 198.
- Tried (Bolt, DevLab, no gain): depth 7 (93-94 tok/s short, but @2k 62-70 vs 81: 8-token verification costs ~4.5 ms more per step
  than 4 for +0.4 accepted tokens); fewer rows per workgroup for the 8/16-token int8 matvecs on small outputs (MV_WG8 128-1024:
  flat to -5 %); the drafter's own widths in the R picker (flat); a Q4_0 drafter trunk (+0.5 %); proposals of 5+ tokens on the
  BF16 WMMA GEMM instead of the 4-token matvec (depth 7 146.3 -> 137.2 tok/s: 64-row padded tiles for 8 tokens); SiLU instead of
  the kit's GELU in the drafter FFN (145.0 vs 145.7).
