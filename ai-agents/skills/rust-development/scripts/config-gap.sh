#!/usr/bin/env bash
# Report gaps between a Rust crate/workspace and the rust-development baseline,
# or emit valid rustc/clippy CLI flags for diff checks on repos without `[lints]`.
# Read-only.
# Usage:
#   config-gap.sh [repo-dir]        # inspect Cargo.toml, clippy.toml, and factory files
#   config-gap.sh --clippy-flags    # print `-D <rustc>` and `-D clippy::<lint>` flags
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
lints_baseline="$here/../references/cargo-lints.toml"
clippy_baseline="$here/../references/clippy-baseline.toml"

if [ "${1:-}" = "--clippy-flags" ]; then
  uv run --quiet python - "$lints_baseline" <<'PY'
import sys, tomllib

with open(sys.argv[1], "rb") as f:
    base = tomllib.load(f)

lints = base.get("lints", {})
flags = []

def level_of(val):
    return val.get("level") if isinstance(val, dict) else val

# Use -D (not -F) for CLI diff checks so existing crate-level #[allow(...)]
# attributes in untouched files do not abort compilation before reporting diff findings.
for name, val in (lints.get("rust") or {}).items():
    lvl = level_of(val)
    if lvl in ("forbid", "deny"):
        flags.extend(["-D", name])

for name, val in (lints.get("clippy") or {}).items():
    if name in ("all", "pedantic", "cargo"):
        continue
    lvl = level_of(val)
    if lvl in ("forbid", "deny"):
        flags.extend(["-D", f"clippy::{name}"])

print(" ".join(flags))
PY
  exit 0
fi

repo="${1:-.}"
cargo_toml="$repo/Cargo.toml"
if [ ! -f "$cargo_toml" ]; then
  echo "no Cargo.toml in $repo" >&2
  exit 2
fi

uv run --quiet python - "$lints_baseline" "$clippy_baseline" "$repo" <<'PY'
import os, re, sys, tomllib

RANK = {"allow": 0, "warn": 1, "deny": 2, "forbid": 3}

def level_of(val):
    return val.get("level") if isinstance(val, dict) else val

with open(sys.argv[1], "rb") as f:
    base_lints = tomllib.load(f).get("lints", {})
with open(sys.argv[2], "rb") as f:
    base_clippy_cfg = tomllib.load(f)

repo = sys.argv[3]
with open(os.path.join(repo, "Cargo.toml"), "rb") as f:
    manifest = tomllib.load(f)

ws_lints = (manifest.get("workspace") or {}).get("lints")
pkg_lints = manifest.get("lints")
if isinstance(ws_lints, dict):
    repo_lints = ws_lints
    lint_source = "[workspace.lints]"
elif isinstance(pkg_lints, dict) and not pkg_lints.get("workspace"):
    repo_lints = pkg_lints
    lint_source = "[lints]"
else:
    repo_lints = None
    lint_source = None

print(f"repo: {os.path.abspath(repo)}")

# Factory hygiene inventory (incremental CI/CD opportunities)
missing_files = []
for label, candidates in [
    ("rust-toolchain.toml", ["rust-toolchain.toml", "rust-toolchain"]),
    ("clippy.toml", ["clippy.toml", ".clippy.toml"]),
    ("rustfmt.toml", ["rustfmt.toml", ".rustfmt.toml"]),
    ("deny.toml", ["deny.toml"]),
    (".config/nextest.toml", [".config/nextest.toml"]),
    ("Makefile", ["Makefile", "GNUmakefile", "justfile"]),
]:
    if not any(os.path.exists(os.path.join(repo, c)) for c in candidates):
        missing_files.append(label)

makefile_gaps = []
for mf in ("Makefile", "GNUmakefile"):
    mf_path = os.path.join(repo, mf)
    if os.path.isfile(mf_path):
        with open(mf_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        targets = set(re.findall(r"^([A-Za-z0-9_.-]+)\s*:", text, re.MULTILINE))
        for needed in ("lint", "test", "check"):
            if needed not in targets and not (needed == "check" and "ci" in targets):
                makefile_gaps.append(needed)
        break

print(f"missing factory files: {' '.join(missing_files) if missing_files else '-'}")
if makefile_gaps:
    print(f"Makefile present but missing targets: {' '.join(makefile_gaps)}")

if repo_lints is None:
    print("no [lints] or [workspace.lints] table in Cargo.toml: adopt baseline from references/cargo-lints.toml")
    sys.exit(2)

print(f"lints table: {lint_source}")

gaps = 0
for section in ("rust", "clippy"):
    base_sec = base_lints.get(section) or {}
    repo_sec = repo_lints.get(section) or {}
    missing = []
    weaker = []
    for name, bval in base_sec.items():
        blvl = level_of(bval)
        if blvl == "allow":
            continue
        if name not in repo_sec:
            missing.append(f"{name}({blvl})")
        else:
            rlvl = level_of(repo_sec[name])
            if RANK.get(rlvl, -1) < RANK.get(blvl, -1):
                weaker.append(f"{name}({rlvl}<{blvl})")
    print(f"missing {section} lints ({len(missing)}): {' '.join(missing) or '-'}")
    if weaker:
        print(f"weaker {section} lints ({len(weaker)}): {' '.join(weaker)}")
    gaps += len(missing) + len(weaker)

clippy_cfg_path = None
for cand in ("clippy.toml", ".clippy.toml"):
    p = os.path.join(repo, cand)
    if os.path.isfile(p):
        clippy_cfg_path = p
        break

if clippy_cfg_path is None:
    print("clippy.toml: missing (no P10 thresholds or disallowed-* denylists)")
    gaps += 1
else:
    with open(clippy_cfg_path, "rb") as f:
        repo_clippy_cfg = tomllib.load(f)
    thresh_gaps = []
    for key in (
        "too-many-lines-threshold",
        "cognitive-complexity-threshold",
        "excessive-nesting-threshold",
        "too-many-arguments-threshold",
    ):
        bval = base_clippy_cfg[key]
        if key not in repo_clippy_cfg:
            thresh_gaps.append(f"{key}(missing, baseline={bval})")
        elif repo_clippy_cfg[key] > bval:
            thresh_gaps.append(f"{key}({repo_clippy_cfg[key]}>{bval})")
    if thresh_gaps:
        print(f"clippy.toml threshold gaps: {' '.join(thresh_gaps)}")
        gaps += len(thresh_gaps)
    has_disallowed = any(
        k in repo_clippy_cfg for k in ("disallowed-methods", "disallowed-types", "disallowed-macros")
    )
    if not has_disallowed:
        print("clippy.toml note: no disallowed-methods/types/macros configured")

sys.exit(1 if gaps > 0 else 0)
PY
