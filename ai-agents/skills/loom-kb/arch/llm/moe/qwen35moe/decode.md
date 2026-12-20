# Family qwen35moe: decode

## Drafted decode attention at 32k (D7 scope rule)

`scope.json` sets `decode.attn.kv_once.d256 = false` for drafted models (`ATTN_GQA_D256=0`). With 2 KV heads and head_dim 256 the K/V-once decode body
(`g_attention_split`, 252 VGPRs) ran decode_32k at 0.74-0.78x of the loom-fun package on Strix (Qwen3.5-35B-A3B, Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Sage-A1.5);
undrafted qwen35moe (Ornith-1.0-35B, MiniCPM-V-4.7) never had the body and are unchanged. The rule restores the loom-fun kernel (byte-identical `g_attention_split`).
The key is per_target: gfx11 and gfx12 may differ (a twin `g_attention_split_rdna4`, emitted only where they do). Without a model rule both targets follow it. DevLab A/B of the rule: Strix decode_32k vs loom-fun 0.98-1.04,
R9700 decode_32k vs the previous staging package 1.22-1.41, every other row within its band.

Exception `model/ggml-org-Qwen3.6-35B-A3B-loom` (devices rdna4): the K/V-once body stays on gfx12. D7 gained R9700 decode_32k +20..23 % on it but cost decode_2k 0.930 / 0.895 (band 0.04); the gfx12 programs equal the staging package before D7 (their card numbers stay valid). The gfx11 kernel keeps the rule.

hrx-loom 0.3.0: that gfx12 body (8 query heads per KV head, head_dim 256: q and acc of 8 heads plus 8 keys of K and V, 256 VGPRs) spills inside its
key loop: 325 scratch loads/stores per key block vs 82 on 0.2.0 (the 0.3.0 AMDGPU allocator's spill repair), `g_attention_split_rdna4` 397 -> 1230 us,
R9700 decode_32k 120 -> 82 tok/s. The model rule sets `decode.attn.kv_once.block_keys = 4` on rdna4 (per_target, `ATTN_GQA_U__RDNA4`): no scratch on
either SDK. G = 6 or fewer (Qwen3.6-27B, Qwen3.8-27B) compiles spill-free at 8 keys on both SDKs. Check a G x head_dim-256 body's loop for scratch
(`loom-compile --root=<kernel> --target=amdgpu:gfx1201`, then llvm-objdump) after an SDK uplift.
