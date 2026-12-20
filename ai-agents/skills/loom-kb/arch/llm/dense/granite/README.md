# Family: granite

GGUF arch `granite` (Granite 3.x dense, the Granite Vision 5.0 text model): llama-style `norm` RoPE pairing at head_dim 64,
SwiGLU, tied embeddings, plus four multipliers llama.cpp applies in `src/models/granite.cpp` (`inspect_gguf.py` reads them):

  - `embedding_scale` (cfg `embed_scale`): token rows times the factor (12). With `granite.deepstack_mapping` (Granite Vision) only
    token rows are scaled, image feature rows are not (llama-graph.cpp `scale_tok_only`; gen_llm's vision `is_feat` select).
  - `residual_scale` (cfg `residual_scale`, 0.22): the attention and FFN branch outputs are scaled before the residual add;
    `g_post_add_norm` (and the kernels derived from it) carries it. Not combinable with `resid_epi` or `decode.verify.fuse`.
  - `attention.scale` (cfg `q_scale` = scale * sqrt(head_dim), 0.125): queries are stored scaled, so every attention kernel keeps
    its 1/sqrt(head_dim) constant.
  - `logit_scale` (cfg `logit_divisor`, 10): the output logits are DIVIDED by it (sampler candidates and the exported logits row).

`granite.deepstack_mapping` (cfg `deepstack_mapping`, layer il > 0 adds feature slice mapping[il]) is recorded for the image plan.
Chat: the template prints the content slot's own `\n` before `<tool_call>` even when the content is empty (cfg chat `call_lead`).
5 query heads per KV head (40/8): flash prefill stages K/V for the power of two below it.
