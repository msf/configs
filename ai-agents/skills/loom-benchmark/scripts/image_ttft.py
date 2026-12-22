#!/usr/bin/env python3
"""Image time-to-first-token: client-side TTFT of a chat request with one image (encode + image prefill + first token),
on Loom or llama.cpp (llama-server --mmproj, its OpenAI chat endpoint), for the built-in vision gate images.

usage: image_ttft.py URL MODEL[,MODEL...] [--rounds 5] [--cases shapes,chart,photo] [--label NAME] [--json OUT]
  Several models (one loom-serve hosting each A/B package) are measured interleaved (A B B A ...) per round. Every request
  changes one pixel of the image (a fresh nonce colour), so no engine reuses an encoded image or its prefix cache, and asks
  for max_tokens 1 with greedy sampling. Prints per model and case the median TTFT in ms (and the spread), the prompt tokens,
  and IMAGE_TTFT {...} (JSON; --json writes the same object)."""
import argparse, base64, io, json, os, random, statistics, sys, time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision_golden import builtin_images  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("models", help="comma list of model ids ('' = the server's only model, llama.cpp)")
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--cases", default="shapes,chart,photo")
ap.add_argument("--label", default="")
ap.add_argument("--json", default="")
ap.add_argument("--timeout", type=float, default=600)
a = ap.parse_args()
IMGS = builtin_images()
models = a.models.split(",")


def one(model, case):
    im, question = IMGS[case]
    im = im.copy(); im.putpixel((0, 0), (random.randrange(256), random.randrange(256), random.randrange(256)))
    buf = io.BytesIO(); im.save(buf, format="PNG")
    durl = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": durl}}, {"type": "text", "text": question}]}],
            "max_tokens": 1, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    if model:
        body["model"] = model
    t0 = time.perf_counter(); first = None; pt = 0
    with requests.post(a.url + "/v1/chat/completions", json=body, stream=True, timeout=a.timeout) as r:
        if r.status_code != 200:
            raise SystemExit(f"HTTP {r.status_code}: {r.text[:300]}")
        for line in r.iter_lines():
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                pt = d["usage"].get("prompt_tokens", 0)
            for ch in d.get("choices", []):
                dl = ch.get("delta", {})
                if first is None and ((dl.get("content") or "") + (dl.get("reasoning_content") or "")):
                    first = time.perf_counter()
    end = time.perf_counter()
    return 1000 * ((first or end) - t0), pt


cases = a.cases.split(",")
for m in models:   # warm-up: weights, compiled programs, the encoder's first use
    one(m, cases[0])
res = {m: {c: [] for c in cases} for m in models}
ptok = {}
for r in range(a.rounds):
    order = models if r % 2 == 0 else models[::-1]
    for c in cases:
        for m in order:
            ms, pt = one(m, c); res[m][c].append(ms); ptok[c] = pt
    print(f"round {r + 1}: " + "  ".join(f"{m or 'server'}/{c} {res[m][c][-1]:.0f}" for m in models for c in cases), flush=True)
out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": a.label, "rounds": a.rounds, "prompt_tokens": ptok, "ttft_ms": {}}
for m in models:
    out["ttft_ms"][m or "server"] = {c: {"median": round(statistics.median(v), 1), "min": round(min(v), 1), "max": round(max(v), 1)} for c, v in res[m].items()}
    print(f"{m or 'server'}: " + "  ".join(f"{c} {statistics.median(v):.0f} ms ({min(v):.0f}-{max(v):.0f}, {ptok[c]} prompt tokens)" for c, v in res[m].items()))
print("IMAGE_TTFT " + json.dumps(out))
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
