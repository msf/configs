# LFM2 MoE hybrid (arch `lfm2moe`) port: worked example

The kernel side of a port of `LiquidAI/LFM2.5-24B-A2B-GGUF` (Q4_K_M). LFM2.5 mixes **short-conv layers**
(gated causal conv, kernel 3, recurrent state in the runtime's recurrent slots) with GQA attention
(head_dim 64) every few layers, and a **top-4-of-64 MoE** FFN.

Make a kit with `../apply_example.sh lfm2moe W/kit`.

| File | What it adds over the starter |
|---|---|
| `gen_sconv.py` | Short-conv layers (in-proj -> B*x gate -> causal conv over the conv state -> C* gate -> out-proj), reusing the recurrent-slot protocol of `gen_gdn.py` (read the fork position's slot, publish the final state; the slot sizing is in the starter's `build.py`) |
| `gen_moe_lfm.py` | Router + top-k (sigmoid scores, normalized; the whole wave picks the top-k: decode +3.9 %), per-expert decode matvecs (`MOE_R` rows per workgroup: 8 won), and a grouped 64x64 WMMA prefill GEMM over tokens bucketed by expert, output tiles fastest (`MOE_N_FASTEST`: prefill +24-30 %) |
| `starter.patch` | `gen_llm.py`: wiring (layer kinds from the GGUF: `shortconv_layers`, attention layers), `GEMM_MIN_TOKENS` (head_dim 64 is in the starter now). `inspect_gguf.py`, `make_kernel_tests.py`: config extraction for `lfm2moe`, kernel tests for the short-conv and MoE chains (13/13) |
| `cfg.json` | the reviewed config without the tensor table |

LFM3 (`lfm3`) uses this kit too; the family notes: `kb.py route --arch lfm2moe` and `--arch lfm3`.
