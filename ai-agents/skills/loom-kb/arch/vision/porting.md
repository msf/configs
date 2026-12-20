# Vision encoders (mmproj + projector families)

A GGUF LLM whose repo ships a vision projector (`mmproj-*.gguf`) gets image input from `port.sh` with no
hand-work when the projector family has an encoder plan in `starter/vision/`:

| `clip.projector_type` | Models (checked) | Encoder | Text side |
|---|---|---|---|
| `gemma4v` | Gemma-4-E2B, NVIDIA-Nemotron-3.5-Bolt-E4B | 16 x 768 ViT, RMSNorm, QK/V norm, 2-D NeoX RoPE (theta 100), x/y position tables, gated GELU, sandwich norms, clamped linears; 3x3 average pool, RMSNorm, linear | rows unscaled (no sqrt(H)), per-layer embedding of token 0 |
| `qwen3vl_merger` | Qwen3-VL, Qwen3.5 / Qwen3.6 / Qwen3.8 | ViT with fused QKV + biases, LayerNorm, vision M-RoPE, interpolated (align-corners) position grid, 2x2 merge MLP; DeepStack (Qwen3-VL): a merger per `is_deepstack_layers` layer, each projection in its slice of a wide feature row | M-RoPE: image token (t, h, w) = (p, p+row, p+col); text after an image continues at p + max(rows, cols); DeepStack: slice k+1 is added to image inputs' residual after trunk layer k (`g_deepstack`) |
| `qwen2.5vl_merger` | Qwen2.5-VL | the same Qwen-VL path, from the projector's tensors and metadata: separate q/k/v, RMSNorm, no position grid, gated SiLU FFN (`clip.use_silu`), window attention (8x8 patches, full every `n_wa_pattern`-th layer) | M-RoPE as above, with the text model's non-interleaved sections (`qwen2vl`) |
| `muse-glimmer` | Muse-Glimmer-30B | 50 x 1536 ViT, pre/post LayerNorm, 2-D RoPE (1-indexed, adjacent pairs), 32x32-window attention in 3 of 4 layers, pixel shuffle, 3-layer erf-GELU adapter | rows go through the model's embedding RMSNorm like token rows |
| `granite4_vision` | Granite Vision 5.0 4B | llava-next anyres: an overview tile + a grid of 384-px tiles (`image_grid_pinpoints`, PAD_CEIL canvas, unpadded grid + a newline row per grid row); 27 x 1152 SigLIP per tile (no RoPE, no pre/post norm); one WindowQFormer block per `feature_layer` (2x2 mean or strided pick by `spatial_offsets`, 4x4 query windows over 8x8 key windows, self + cross attention, erf FFN, eps 1e-12), each in its slice of the row | no begin marker, "\n" after the rows; token rows x `embedding_scale`, image rows unscaled; slice k is added to image rows before layer il where `granite.deepstack_mapping[il] = k` (`deepstack_map`, `g_deepstack`) |
| `minicpmv4_7` | 16x projector (`clip.minicpmv.n_merge`-style `scale_factor` 4); the 4x file stops (`add_vision` exit 3) | llava-uhd: an overview plus up to `max_slice_nums` slices (align 56, half-even rounding, bicubic, no padding), stacked vertically in one image; 27 x 1152 SigLIP with learned 70 x 70 bucketed positions; layers 0..`insert_layer_id` full attention, then a ViT merger (2x2 window attention, 2x2 concat -> LN -> tanh-GELU MLP, + mean of the 4) and the rest at a quarter of the tokens; post-LN, 2x2 concat -> LN -> erf-GELU MLP to the text width. Token order "block4" per tile (two-level 2x2 Z order), so both merges are row reshapes and the windows are 4-token segments | `<image_id>N</image_id><image>` before the canvas (N = the image's 0-based index in the prompt); separator rows from `v.tok_embd_sep` (`</image>`, `<slice>`, `</slice>`, `\n`) inserted by the encoder; canvas M-RoPE (`cfg.vision.mrope = "canvas"`, section order zyxt, interleaved): a tile's rows (base, base+h, base+w), the overview stretched onto the canvas with half-even rounding, a separator at (p, p, p, p); each tile and separator advances 1 |

What happens (all generated, nothing per model):
- `port.sh` stage **2b** (`vision/add_vision.py`) picks the projector (F16 > BF16 > F32 > Q8_0), writes
  `cfg["vision"]` (and `cfg["mrope"]` for Qwen-VL); `VISION=0` skips it, `MMPROJ=file` chooses one.
- `build.py` adds the image component: `program/vision_{prepare,control,stages,encoder}.loom`, the
  `vision` parameter scope (the mmproj) and `components.image` in `model.json`. Text-only builds are
  byte-identical to builds without this code.
- Odd encoder geometry is generated, not hand-fixed: attention reads head rows in 32-wide chunks, or 8-wide when
  the head size is not a multiple of 32 (the Qwen3.8-27B projector: 16 heads x 72). A linear the 64-aligned WMMA
  GEMM cannot tile takes `gen_vision.gemm_edge` when K is a multiple of 16 (the same 64x64 WMMA tile with a zero-staged
  K tail, clamped weight rows past N and a masked last column tile: the 1152 x 4304 SigLIP FFN of Qwen3.5/3.6/3.8,
  Ornith, Sage and Granite Vision, Qwen2.5-VL's FFN up), else the scalar `gemm_any` (Qwen2.5-VL's K = 3420 down).
- Encoder speed levers (each has a switch, `=0` restores the base kernel; DevLab Strix Halo, granite4_vision 640x480 = 5 tiles x 576
  patches): `gemm_edge` (VISION_GEMM_EDGE) FFN 6.6 + 16-22 ms -> 1.4 + 1.8 ms per layer; the patch embedding as im2col + WMMA GEMM
  when 3 P^2 % 64 == 0 and the weight is single (VISION_PATCH_GEMM) 64 -> 0.22 ms; one row scale per input shared by its q / k / v
  projections (VISION_SCALE_REUSE); granite4_vision's 576-patch tile attention on WMMA (`attention_seg_wmma`, VISION_ATTN_WMMA) 3.1 ->
  1.2 ms per layer. Whole Granite encoder 1.06-1.5 s -> 0.20 s; image TTFT shapes / chart / photo 1248 / 1907 / 1932 ms -> 488 / 653 /
  648 ms before the WMMA attention (llama.cpp ROCm b1393: 654 / 955 / 963 ms). The same kernel in full mode (`qseg = 0`: one
  runtime-sized segment, masked key tail, fused-qkv offsets) takes the non-windowed layers of the other families: a 3072-token Qwen3.5
  layer 285 -> 5.5 ms. These are choices: `vision.patch_gemm` and `vision.scale_reuse` on for facet/vision; `vision.gemm.edge` and
  `vision.attn.wmma` only for the families whose llama.cpp vision gate passed with them (granite, qwen35, gemma4; facet/vision
  scope.json). A new family turns them on after its vision gate passes with them: f16 operands can tip a near-tie into a real
  divergence. All four on vs off, image TTFT shapes / chart / photo: Qwen3.5-9B 918 / 1481 / 8970 -> 405 / 500 / 1122 ms,
  Qwen2.5-VL-7B 1151 / 2080 / 8062 -> 724 / 1348 / 3195, gemma-4-E4B 466 / 779 / 6641 -> 134 / 156 / 330. Not on for qwen2vl:
  Qwen2.5-VL-7B's vision gate fails its text image (a whitespace-run token outside llama.cpp's top 5) with either WMMA lever alone.
  Not on for muse-glimmer: with f16 attention its encoder missed vtest's 0.25 / 2 % level (activations to |78|).
- Speculative decoding stays on for image models: `spec_check.py` adds image questions when `/v1/models` lists
  image input (M-RoPE positions flow through the verify and draft stages), so port.sh and the `spec` gate check it.
- Stage 5 runs `vision/tests/run_tests.sh`: every encoder kernel vs NumPy, then the whole encoder on the
  real weights vs `vision/ref_vit.py` (per-row cosine >= 0.999). Stage 6 asks about a test image.
- `loom-benchmark/scripts/gates.sh` adds the **vision** gate (`vision_golden.py`): same request to
  llama-server `--mmproj` and Loom on six images (shapes+text, chart, document, photo-like, tall, wide).
  Prompt token counts must be equal (resize rule, token limits, markers, chat rendering), replies must
  match token by token up to a near-tie.

## Contents

- How it works
- Adding a projector family
- Image TTFT roofline
- Pitfalls that cost time

## How it works

```
chat request ──► control.loom (text)                       image component (vision_*.loom)
  image part      vision_content: size rule -> rows N        prepare_request: tag = processed size
                  renders BEGIN + sentinel + END             prepare_batch: device header + plan
                  plan record {rows N, metadata [w, h]}      vision_encode (one stage per size):
  prepare_input   text segments encoded, sentinel ->           resize (Pillow, as llama.cpp) -> normalize
                  N placeholder ids (0), span per image        -> patch embed -> ViT -> merge -> projector
  encode_epoch    media epochs: 8-word input records         rows -> host copies them into the epoch packet
                  [token, feature offset, ...(t, h, w)]
  device (llm)    g_embed: a live record with a feature offset copies its row instead of the embedding
```

- **Geometry**: `vision/preprocess.py` is llama.cpp's mtmd rule per family (align = patch x merge, min/max
  tokens, half-even rounding for Qwen, Glimmer's nearest-aspect grid); `gen_chat_vision.geometry()` is the
  same rule in the control program (it decides N before any pixels are decoded), and `vision_control.loom`
  re-checks it. Resize is Pillow's separable fixed-point filter (bicubic a=-0.5, Lanczos-3) computed on the
  device; F32 coefficients put about 0.2% of pixels 1 off (no visible effect, prompt tokens unchanged).
- **Like llama.cpp's stb_image**: EXIF orientation is ignored and alpha is dropped (not composited).
- **Chat**: llama-server joins text parts with "\n" and none next to an image, then expands each image to
  `img_begin` + embeddings + `img_end` (`add_vision.MARKERS`, from `tools/mtmd/mtmd.cpp`). Kits whose chat
  program renders the whole conversation in `chat_begin` (gemma4, atem) switch image requests to the
  generic per-message renderer (the host only accepts image markers inside `chat_message` fragments);
  `add_vision.END_STATES` maps the generic `chat_end` state to the kit's output parser state.
- **Device records**: with media, the host's packet holds one 8-word record per input followed by the
  feature rows; metadata word 2 = 1 tells the kernels. Padding inputs of the epoch shape read stale
  records: features are taken only for live inputs (`g_token_info`). Without media nothing changes.
- **M-RoPE** (Qwen-VL): the host's per-row *source position* is the rotary position. Text advances it by 1
  per input, an image row only when it extends its grid frontier, so an image occupies max(rows, cols)
  positions. `encode_epoch` writes (t, h, w) into media records and a per-span offset (source - KV
  position) after the plan; `publish_epoch` reports the new source position; the attention RoPE kernel
  picks t/h/w per frequency pair (`cfg.mrope.sections`, interleaved for Qwen3-VL). Every other rotary use
  of a position follows it: qwen4exp's QSA indexer query (`qsa_qprep`) and pooled keys (rotated at the
  block's first member's (t, h, w), which `qsa_index_k` stores in that member's free pooled slot, so a
  block that straddles epochs or mixes image and text still finds it). A card config with only
  `vision.mrope` (no top-level `mrope`) gets it from `gen_qwen4exp.generic()`; without it every image
  token rotates at its KV position and the first reply token already diverges.

## Adding a projector family

`add_vision.py` exits 3 (`unsupported projector family`) and the port stays text-only. To add one :

1. **Read llama.cpp, not papers.** `tools/mtmd/models/<family>.cpp` (the graph), `clip.cpp` (hparams per
   `PROJECTOR_TYPE_*`: `n_merge`, resize algorithm, `set_limit_image_tokens`, rope theta, `ffn_op`, which
   tensors are optional, host-side inputs in `set_input`), `mtmd.cpp` (`img_beg`/`img_end`, the preprocessor
   class, `mtmd_decode_use_mrope` / `use_non_causal`), and the text model's `src/models/<arch>.cpp` (is the
   embedding scaled or normed for raw embeddings? `build_inp_embd` scales only token rows).
2. **NumPy reference** in `vision/ref_vit.py` (one function, the graph op by op), checked against
   `llama-mtmd-debug -m MODEL --mmproj MMPROJ -p encode -n SIZE --image rainbow`: it prints every named
   tensor's sum and edges. `vision/trace_compare.py MMPROJ LOG rainbow SIZE name...` compares sums layer by
   layer and names the first wrong op. Use a size that exercises every path (Glimmer: > 32 patches a side
   for the windows; an interpolated position grid). Deep encoders drift in the last layers where
   activations reach 1e5 (llama.cpp rounds there too): judge by per-row cosine, not elementwise.
3. **Preprocessing**: a `preprocess.FAMILY` entry (merge, token limits, filter, rounding) or a custom size
   rule (Glimmer), mirrored in `gen_chat_vision.geometry()`.
4. **Kernels**: compose `gen_vision.py` blocks (norms: ln/rmsw/rms; GEMM via the starter's row-scaled F16
   WMMA with F16/BF16/F32 weights; patch embedding with raster or 2x2-block token order; x/y tables or
   bilinear position grids; three 2-D RoPE layouts; full or windowed attention; avgpool / pixel shuffle).
   A new op gets a kernel in `gen_vision.py` and a case in `vision/tests/` against NumPy.
5. **Plan**: a family branch in `encoder.build()` (and `config()` for its constants), then
   `python vision/test_encoder.py MMPROJ H W` (whole encoder on the real weights vs the reference).
6. **Text side**: `add_vision.MARKERS[family]`; positions (normal, or M-RoPE: `MROPE_FAMILIES`); raw-row
   scaling rules in `gen_llm.py` (`FEATURE_PICK`, `EMBED_PRE`). Not supported yet: bidirectional
   attention over image tokens (llama.cpp `use_non_causal`: Gemma 3, Gemma 4 above E4B), several images
   in one encoder run, video, audio.
7. **Gate**: `gates.sh` (vision gate) or `vision_golden.py record` with `MMPROJ=` llama-server, then
   `compare`. Equal prompt tokens first; a mismatch is the size rule, the markers or the chat rendering.

## Image TTFT roofline

`skills/loom-roofline/vision_roofline.py MMPROJ --text GGUF --cfg cfg.json [--measured image_ttft.json]` prints the
floor of one image request's TTFT per vision-gate image:
- the plan (overview + slices, patches and LLM rows per tile);
- per stage, max(FLOPs / f16 WMMA rate, weight bytes / bandwidth): patch embed, ViT GEMMs, tile attention, merger,
  projector, and the text prefill of the prompt plus the first token's head;
- with `--measured`, each case's median and its % of the floor.

It is a standalone tool: the card's roofline section has no image row (it is shared by every card). It models
minicpmv4_7 only; other families stop with a message and need their stages added.

MiniCPM-V-4.7-1B F16 on Strix Halo at 85 W: shapes 41.6 ms (encoder 35.0, compute bound, 1.53 TFLOP), chart 38.4,
photo 61.9. Measured on hrx-loom 0.3.0 (median of 7): the base build 143 / 141 / 233 ms (27-29 % of
the floor); with the fused encoder (vision.fuse + vision.gemm.m128) 123 / 121 / 190 ms (32-34 %). What is left: the encoder at ~77 ms vs a 35 ms floor
(SigLIP MLP GEMMs ~28 TFLOP/s on 128-row tiles, ~22 on the 64-row T/4 layers; tile attention ~8 TFLOP/s, flat over 16 / 32 /
64 keys per block), the text prefill of the prompt ~36 ms (256-row tiles; the 64 x 64 tiles lose 10 ms), host ~7 ms.

BF16-native encoder (choice vision.bf16, `gen_vbf16.py`; minicpmv4_7 with gelu_tanh on top of vision.fuse). The projector
weights are BF16, so activations go to BF16 too and feed `v_wmma_f32_16x16x16_bf16` directly. That removes the row-scale
pass and the f16 conversion.
- LayerNorm stores BF16 rows.
- One q|k|v GEMM stacks three weights (`scf.select` on the buffers) into f16 rows, with q scaled.
- A transposed-form tile flash attention (S^T = K Q^T and O^T += V^T P^T in registers) reads the f16 q|k|v rows and
  writes BF16 rows.
- The FFN's GELU output is BF16. The down GEMM reads K = 4352 with weights KW = 4304 wide.
- The merger's downsample MLP uses the same GEMM.

Tiles are set by vision.bf16.bm and attention by vision.bf16.fa.

Result on hrx-loom 0.3.0 (the model node's resolution): 100 / 98 / 148 ms, 42 / 39 / 42 % of the floor;
encoder 57 / 50 / 84 ms. The gfx12 twins pass the kernel cases and the encoder test on the R9700 (34 / 33 / 55 ms there,
from 42 / 40 / 68).

What is left:
- The encoder is at 62-64 % of its floor. BF16 GEMMs run at 30-33 TFLOP/s on 256-row tiles and 20-31 on the T/4 rows.
  Flash attention runs at 18 TFLOP/s on T rows and 9 on T/4.
- 43 / 48 / 64 ms per request is not the encoder (text prefill of the prompt, first head, host). Even an encoder at its
  floor would leave shapes at about 78 ms, 53 % of the floor.

Pitfall: when the weight row is narrower than K (KW < K), clamp each 16-value half to KW - 16. A 32-value load clamped to
KW - 32 shifts the last real columns.
Profile an image request with `profile_requests.py --scenario img|img_chart|img_photo`; the vision kernel
families are in `profile_families.json`.

## Pitfalls that cost time

- **Every stage binds the same parameters.** A size-specialized encoder stage that drops a launch (dead
  branch folded away) fails with "checkpoint domains differ from the shared layout". The image
  component's errors are in `/v1/status` (`data[].loom.parameters.image.error`), not in the log.
- **`gpu.event_wait` DATA_LOSS on the second image request** was a feature offset read from a stale
  record of a padding input: only live inputs carry features.
- **`F16` matches `BF16`**: pick projector files by whole token.
- **Massive activations**: Glimmer's last layer reaches 5e6; F16 activations need the row-scaled GEMM.
- Run llama.cpp and Loom one at a time; `vision_golden.py` records twice (llama.cpp flips near-ties).
- **minicpmv4_7 (llava-uhd)**:
  - The repo ships `mmproj-model-f16.gguf` (16x) and `mmproj-model-f16-4x.gguf`. The Hub lists the 4x file first,
    so `add_vision.pick` takes the shortest name of a precision. The 4x merger stops the encoder plan (`scale_factor`
    2), and the port stays text-only.
  - Count the prompt with llama-server's `/tokenize` on a rendered request, not from the rows. Each image adds
    `<image_id>N</image_id><image>` (4 tokens) before its canvas, and N is the image's index in the whole prompt
    (`@vision_image_tag`).
  - Canvas positions are not Qwen's grid frontier. Every tile and every separator advances the position by 1. A
    tile's rows sit at (base, base+h, base+w) with base = the tile's position - 1. The overview's h / w are stretched
    to the slice canvas (`round_half_even(linspace(0, canvas-1, n))`).
  - llama.cpp's causal mask is t first, then (h, w) row-major within one t (`is_2d_gt`). A tile's rows share one t,
    so this is raster order within the tile, which is the order the encoder writes them. It equals Loom's KV-order
    mask exactly: the stretched overview coordinates never repeat (the canvas is never smaller than the overview
    grid; 0 repeats over 2646 sizes from 64 to 2048 px).
  - One encoder run covers the overview and all slices, stacked vertically, each tile in "block4" order. Attention
    is segmented by runtime tile sizes (`tov`, `tsl`). The ViT merger's 2x2 windows are 4-row segments. Both
    2x2 merges are row reshapes. The separator rows (`v.tok_embd_sep`) are written by the last kernel
    (`mcv_assemble`).
  - K = 3 x 14^2 = 588 is no multiple of 64. `vision.patch_gemm` pads K to 640: im2col plus a zero-padded f16 copy
    of the f32 patch weight, then the WMMA GEMM.
  - Speed, DevLab Strix Halo, MiniCPM-V 4.7 1B:
    - Whole encoder at 640x480 (an overview plus 2 slices, 3248 patches): 98 ms with all four levers on. Each lever
      off alone: `gemm.edge` 454 ms, `attn.wmma` 378, `patch_gemm` 161, `scale_reuse` 99 (noise). All four off: 747 ms.
    - Image TTFT, shapes / chart / photo: 157 / 148 / 235 ms. llama.cpp ROCm b1397 on the same runner:
      209 / 198 / 293 ms.
    - The encoder is about 95 ms of a shapes request, mostly GEMM: FFN 38, q/k/v/o 19, tile attention 13, row scales 10.
  - With `vision.attn.wmma` off, loom-serve's compile of the scalar tile attention (`mcv_attention`) stops in
    hrx-loom 0.2.0's backend scheduler (BACKEND/044, a cycle through SCC; ROCm/hrx-system#3615). Image requests then
    return 503. loom-test and loom-compile build the same kernel, and it passes there. Keep the WMMA tile attention on
    for this family (it is also the fast path); the scalar kernel's compile failure is an SDK 0.2.0 fact, so re-check it on a newer SDK before treating it as permanent.
