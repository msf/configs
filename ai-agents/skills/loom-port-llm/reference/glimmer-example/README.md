# Muse-Glimmer (arch `muse-glimmer`) port: worked example

A port of `unsloth/Muse-Glimmer-30B-GGUF` (UD-Q5_K_M, 30B dense). Make a
kit with `../apply_example.sh glimmer W/kit`. The kernels need no changes: `norm` (interleaved) RoPE,
weightless embedding norm, NoPE on global layers (i % 4 == 3) and SWA elsewhere, and the logit softcap
in the sampling logits are starter features driven by the config.

| File | Adds |
|---|---|
| `chat/atem.loom`, `chat/atem_rodata.json` | the ATEM channel format (`<|start|>assistant to=self<|message|>...` reasoning, `to=user` answers, tool headers `to=functions.NAME`) on `starter/templates/control_channels.loom` (shared with harmony: `output_next`, `parse_tools`, helpers; the kit's `@ch_header_state` maps a header to a state and its calls become XML for the generic parser; a zero-length span must not change state). `build.py` splices `chat/<call_format>.loom` over the generic chat functions |
| `starter.patch` | `chat_probe.py`: the ATEM model (`simulate()` verified against the Jinja template, `raw_from_chat()` / `raw_alternatives()` for the benchmark); `make_kernel_tests.py`: mixed-format matvec tests |
| reviewed config | the published package's `llm_config.json` ([loom-fun/ggml-org-Muse-Glimmer-30B-loom](https://huggingface.co/loom-fun/ggml-org-Muse-Glimmer-30B-loom) (Q4_K_M), category A, pinned in `../examples.json`; merged by `apply_example.sh glimmer KIT CFG`) |

Its `make_kernel_tests.py` reads the kernels to test from `KTEST_LLM` (default `pkg/program/llm.loom`):
for a variant package, set it and the same env switches (`MV_WG4=...`) the variant was built with, or
the cases silently test the old build.

The model sometimes writes `<|eom|>` before the `to=user` header: `chat_probe.raw_alternatives()` lists
both raw texts and `agent_golden.py` compares the closer one. The sampling gate's seed-variety check is
skipped when the prompt is near-deterministic for the model (it is for this one).

Cost note: llama.cpp decodes this model at ~9 tok/s, so the gates are slow.
