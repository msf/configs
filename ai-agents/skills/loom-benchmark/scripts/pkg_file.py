#!/usr/bin/env python3
"""usage: pkg_file.py CONFIG KEY   (KEY: gguf, vision.mmproj, weights.files.0, ...)

Prints the file CONFIG (a package's llm_config.json, or a cfg.json) names at KEY, as a path: a bare name (build.py writes
file names only) is the package's parameter/<name> when that file is there (formats.local_config). Prints nothing when the
key is absent."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "loom-port-llm", "starter"))
from formats import local_config  # noqa: E402

v = local_config(json.load(open(sys.argv[1])), sys.argv[1])
for k in sys.argv[2].split("."):
    v = v[int(k)] if isinstance(v, list) and k.isdigit() and int(k) < len(v) else (v.get(k) if isinstance(v, dict) else None)
print(v if isinstance(v, str) else "")
