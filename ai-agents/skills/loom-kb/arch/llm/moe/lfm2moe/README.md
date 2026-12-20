# Family: lfm2moe

GGUF arch values: lfm2moe.
Kit example: `skills/loom-port-llm/reference/lfm2moe-example/` (kit docs stay there; model-family knowledge lives here).

## Chat side and the routing race (from the lfm2moe kit README)

The chat side is in the starter: `chat_probe.py` derives LFM2's template (`{% generation %}` tags, a
JSON-list tools block, pythonic tool calls `<|tool_call_start|>[f(a='x')]<|tool_call_end|>`), and
`control.loom` parses those calls.

Built from this example vs llama.cpp b1361: decode +7 %, prefill 1k/2k/32k +8/+27/+55 %, 4 streams +18 % (prefill chunk 2048);
full gates pass (max gap 0.63, agent loop 6/6, consistency 3/3).

Routing must keep the top-k weights in registers: a global write + workgroup barrier + re-read races
through the per-WGP cache when neighbouring tokens' workgroups share a cache line (seen as run-to-run different prefill output). Test: one >= 64-token prompt sent alone 4 times must
give identical greedy text.
