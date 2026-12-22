#!/usr/bin/env python3
"""Refresh the qwen4exp templates from a hrx-loom-library checkout (the Flash-Next package they were translated from).

usage: refresh.py LIBRARY_CHECKOUT [OUT_DIR]      (OUT_DIR default: template/ next to this file)

The package lives in model/Qwen/Qwen3.8-Flash-Next and pulls shared files from the repo-level program/, motif/ and kernel/
trees; the templates must stand alone, so package files keep their path below program/ and shared files go below
program/shared/. Only the source-form programs ("source", "vision-source") are kept: the bytecode "archive" programs
need the library's Bazel build. Our own edits to the templates (optimizations) are commits on top: re-apply them after a
refresh (git diff of template/ between the refresh commit and HEAD), then update SOURCE.json.
"""
import json
import os
import shutil
import sys

PKG = "model/Qwen/Qwen3.8-Flash-Next"


def main(src, out):
    with open(os.path.join(src, PKG, "model.json"), encoding="utf-8") as f:
        m = json.load(f)
    copied = {}

    def dest(path):
        if path.startswith(PKG + "/program/"):
            return "program/" + path[len(PKG) + 9:]
        return "program/shared/" + path

    def cp(s):
        d = dest(s)
        os.makedirs(os.path.dirname(os.path.join(out, d)), exist_ok=True)
        shutil.copyfile(os.path.join(src, s), os.path.join(out, d))
        copied[d] = s
        return d

    def conv(x):
        if isinstance(x, str):
            return cp(x)
        y = dict(x)
        y["path"] = cp(x["path"])
        if "data" in x:
            y["data"] = [cp(d) for d in x["data"]]
        return y

    shutil.rmtree(os.path.join(out, "program"), ignore_errors=True)
    progs = {}
    for name in ("source", "vision-source"):
        p = m["programs"][name]
        progs[name] = {"directory": "program", "origin": "./", "inputs": [conv(i) for i in p["inputs"]],
                       "libraries": [conv(lib) for lib in p["libraries"]]}
    m["programs"] = progs
    for v in m["variants"].values():
        for s in v["services"].values():
            s["programs"] = [p for p in s["programs"] if p in progs]
    with open(os.path.join(out, "model.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
    print(len(copied), "files")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "template"))
