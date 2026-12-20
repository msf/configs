#!/usr/bin/env python3
"""Image-input roofline: the hardware floor of an image request's time to first token (TTFT) on a Loom device, per image.

usage: vision_roofline.py MMPROJ.gguf [--text MODEL.gguf [--cfg cfg.json]] [--images shapes,chart,photo | --size WxH ...]
                          [--device strix-halo] [--power 85w] [--prompt-tokens CASE=N ...] [--measured image_ttft.json
                          [--model ID]] [--json OUT]

A request with one image runs, on the device: the vision encoder over every tile of the image (one pass), the projector,
then the text model's prefill of the prompt (the image rows + the text tokens) and the head of its last row. Per stage the
floor is max(FLOPs / the device's dense f16 WMMA rate at the power mode, weight bytes / the streaming bandwidth); the image
TTFT floor is the sum. Activations are not counted (a fully fused encoder keeps them in cache or registers), and neither
is host work (image decode, HTTP, tokenization): the measured TTFT minus the device busy time shows that part.

Encoder FLOPs (2 per multiply-add):
  - patch embedding: 2 T (3 P^2) E;
  - a ViT layer over T tokens in tiles of n_i tokens: 2 T (4 E^2 + 2 E FF) for q/k/v/o and the MLP, plus attention
    4 E sum(n_i^2) (Q K^T and P V over each tile's own tokens);
  - family stages (minicpmv4_7: the in-ViT merger after layer insert_layer_id: q/k/v/o over T, 2x2-window attention,
    the 2x2 downsample MLP over T/4 rows 4E -> DS -> E, the later layers at T/4 tokens; the projector's 2x2 MLP over T/16
    rows 4E -> 4E -> text width).
Weight bytes: every encoder tensor once per image (the position table: the rows the image uses).
Text prefill: roofline.py's per-token prefill FLOPs (2 per matmul param + causal attention at the prompt length) and the
model's weight bytes read once (the head included: its last row decides the first token).

--measured: an image_ttft.py JSON (IMAGE_TTFT); prints each case's measured median and its % of the floor, and takes the
prompt token counts from it. Families with a model here: minicpmv4_7 (llava-uhd slices). Others stop with a message."""
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "loom-port-llm", "starter", "vision"))
import roofline as R  # noqa: E402

# The vision gate's images (loom-benchmark vision_golden.builtin_images), source width x height
CASES = {"shapes": (640, 480), "chart": (800, 500), "text": (900, 600), "photo": (1024, 768), "tall": (300, 1200), "wide": (1600, 260)}
TEXT_TOKENS = 32   # text tokens of an image_ttft.py request beside the image rows (chat template, image tag, question), when not measured


def encoder_config(mmproj):
    import encoder
    return encoder.config(mmproj)


def tiles_of(c, w, h):
    """[(tile w, tile h) in pixels]: the overview, then the slices (minicpmv4_7: preprocess.mcv_plan)."""
    import preprocess as PP
    if c["family"] != "minicpmv4_7":
        raise SystemExit(f"vision_roofline: projector family {c['family']} has no TTFT model yet (minicpmv4_7 only); "
                         "add its tiling and stages here")
    pl = PP.mcv_plan(w, h, c["tile"], c["align"], c["max_slices"])
    (ow, oh), (gx, gy), (sw, sh) = pl["ov"], pl["grid"], pl["slice"]
    return [(ow, oh)] + [(sw, sh)] * (gx * gy), PP.mcv_rows(pl, c["align"])


def tbytes(c, *names):
    return sum(c["tensors"][n]["bytes"] for n in names if n in c["tensors"])


def layer_bytes(c, i):
    return sum(t["bytes"] for n, t in c["tensors"].items() if n.startswith(f"v.blk.{i}."))


def encoder_stages(c, tiles):
    """[(stage, flops, weight bytes)] of one image's encoder pass (minicpmv4_7)."""
    E, FF, P, L = c["E"], c["ffn"], c["patch"], c["layers"]
    n = [(w // P) * (h // P) for w, h in tiles]; T = sum(n)
    lin = 2 * (4 * E * E + 2 * E * FF)
    attn = lambda toks: 4 * E * sum(t * t for t in toks)
    ins = c["ins"]; T1 = T // 4; M = T // 16
    ds = c["ds_ffn"]; up = c["tensors"]["mm.up.weight"]["shape"][1]
    pos_row = c["tensors"]["v.position_embd.weight"]["bytes"] / c["tensors"]["v.position_embd.weight"]["shape"][1]
    st = [("patch embed + positions", 2 * T * 3 * P * P * E, tbytes(c, "v.patch_embd.weight", "v.patch_embd.bias") + T * pos_row)]
    pre = range(ins + 1); post = range(ins + 1, L)
    st.append((f"ViT layers 0-{ins}: q/k/v/o + MLP GEMMs ({T} tokens)", len(pre) * T * lin, sum(layer_bytes(c, i) for i in pre)))
    st.append((f"ViT layers 0-{ins}: tile attention ({', '.join(map(str, n))})", len(pre) * attn(n), 0))
    mw = [k for k in c["tensors"] if k.startswith("v.vit_merger.")]
    st.append(("ViT merger: q/k/v/o, 2x2 window attention, downsample MLP", T * 2 * 4 * E * E + 4 * E * 4 * T + 2 * T1 * (4 * E * ds + ds * E),
               tbytes(c, *mw)))
    n1 = [t // 4 for t in n]
    st.append((f"ViT layers {ins + 1}-{L - 1}: GEMMs ({T1} tokens)", len(post) * T1 * lin, sum(layer_bytes(c, i) for i in post)))
    st.append((f"ViT layers {ins + 1}-{L - 1}: tile attention ({', '.join(map(str, n1))})", len(post) * attn(n1), 0))
    pw = [k for k in c["tensors"] if k.startswith("mm.") or k.startswith("v.post_ln") or k == "v.tok_embd_sep"]
    st.append((f"projector ({M} rows)", 2 * M * (4 * E * up + up * c["out"]), tbytes(c, *pw)))
    return st, T


def prefill_stage(m, P):
    """(flops, bytes) of the text prefill of P prompt tokens and the first token's head row."""
    fpt = 2 * (m["params"] - m["head_params"] - m.get("shared_params", 0)) + R.attn_flops_per_token(m["geo"], P)
    return P * fpt + 2 * m["head_params"], m["wb"]


def image_floor(c, w, h, F, BW, text=None, prompt_tokens=None):
    """The floor of one image: dict(tiles, patches per tile, rows (tokens into the LLM), stages [{stage, gflop, mb, ms}],
    encoder_ms, prefill_ms, ttft_ms)."""
    tiles, rows = tiles_of(c, w, h)
    stages, T = encoder_stages(c, tiles)
    out = []
    for name, fl, by in stages:
        out.append(dict(stage=name, gflop=round(fl / 1e9, 2), mb=round(by / 1e6, 1), ms=round(1e3 * max(fl / F, by / BW), 3),
                        bound="compute" if fl / F >= by / BW else "bandwidth"))
    enc = sum(s["ms"] for s in out)
    res = dict(size=[w, h], tiles=[list(t) for t in tiles], slices=len(tiles) - 1, patches=[(tw // c["patch"]) * (th // c["patch"]) for tw, th in tiles],
               tokens_per_tile=[(tw // c["align"]) * (th // c["align"]) for tw, th in tiles], rows=rows,
               encoder_gflop=round(sum(s["gflop"] for s in out), 1), encoder_mb=round(sum(s["mb"] for s in out), 1), encoder_ms=round(enc, 2))
    if text is not None:
        P = prompt_tokens or rows + TEXT_TOKENS
        fl, by = prefill_stage(text, P)
        pf = 1e3 * max(fl / F, by / BW)
        out.append(dict(stage=f"text prefill ({P} prompt tokens) + first-token head", gflop=round(fl / 1e9, 2), mb=round(by / 1e6, 1),
                        ms=round(pf, 3), bound="compute" if fl / F >= by / BW else "bandwidth"))
        res.update(prompt_tokens=P, prefill_ms=round(pf, 2))
    res["stages"] = out
    res["ttft_ms"] = round(sum(s["ms"] for s in out), 2)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mmproj")
    ap.add_argument("--text", help="the text model's GGUF (adds the image prefill)")
    ap.add_argument("--cfg", help="the port's cfg.json / llm_config.json (roofline.py geometry)")
    ap.add_argument("--images", default="shapes,chart,photo", help="vision-gate cases: " + ",".join(CASES))
    ap.add_argument("--size", action="append", default=[], help="WxH of another source image (repeatable)")
    ap.add_argument("--device", default=R.DEVICE_KEY); ap.add_argument("--power", default=None)
    ap.add_argument("--prompt-tokens", action="append", default=[], help="CASE=N: the request's prompt tokens (image rows + text)")
    ap.add_argument("--measured", help="image_ttft.py --json output: measured medians and prompt tokens")
    ap.add_argument("--model", default=None, help="with --measured: the model id (default: the first)")
    ap.add_argument("--json")
    a = ap.parse_args()
    comp = R.compute_ceiling(a.device, a.power); F, BW = comp["flops"], R.DEVICES[a.device]["bw"]
    c = encoder_config(a.mmproj)
    text = R.model_shape(a.text, json.load(open(a.cfg)) if a.cfg else None) if a.text else None
    meas = json.load(open(a.measured)) if a.measured else None
    ptok = {k: int(v) for k, v in (p.split("=") for p in a.prompt_tokens)}
    if meas:
        ptok = {**{k: v for k, v in meas.get("prompt_tokens", {}).items() if v}, **ptok}
        mm = meas["ttft_ms"][a.model or next(iter(meas["ttft_ms"]))]
    cases = [(k, CASES[k]) for k in a.images.split(",") if k] + [(s, tuple(map(int, s.split("x")))) for s in a.size]
    out = {"device": R.DEVICES[a.device]["name"], "power_mode": comp["label"], "flops": F, "bandwidth": BW,
           "mmproj": os.path.basename(a.mmproj), "family": c["family"], "text": a.text and os.path.basename(a.text), "images": {}}
    print(f"# image TTFT floor: {out['device']}, {F / 1e12:.1f} TFLOP/s @ {comp['label']}, {BW / 1e9:.0f} GB/s; {c['family']} {out['mmproj']}")
    for name, (w, h) in cases:
        r = image_floor(c, w, h, F, BW, text, ptok.get(name))
        if meas and name in mm:
            r["measured_ms"] = mm[name]["median"]; r["pct_of_floor"] = round(100 * r["ttft_ms"] / r["measured_ms"], 1)
        out["images"][name] = r
        print(f"\n## {name} {w}x{h}: {r['slices']} slices + overview, patches/tile {r['patches']}, tokens/tile {r['tokens_per_tile']}, "
              f"{r['rows']} image rows" + (f", {r['prompt_tokens']} prompt tokens" if "prompt_tokens" in r else ""))
        print("| stage | GFLOP | weight MB | floor ms | bound |\n|---|---|---|---|---|")
        for s in r["stages"]:
            print(f"| {s['stage']} | {s['gflop']} | {s['mb']} | {s['ms']:.2f} | {s['bound']} |")
        print(f"| **encoder** | {r['encoder_gflop']} | {r['encoder_mb']} | {r['encoder_ms']:.2f} | |")
        print(f"| **image TTFT floor** | | | **{r['ttft_ms']:.1f}** | |")
        if "measured_ms" in r:
            print(f"measured {r['measured_ms']} ms: {r['pct_of_floor']} % of the floor")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
