"""npy_diff.py: stage-by-stage comparison of two dumps of the same intermediates (no GPU).

Rungs 2-3 of the kernel debugging ladder (loom-kb topic/kernel-debug.md). Give it two .npy files, or two directories
(matched by file name: e.g. loom_interp --dump-dir runs of the old and the new kernel, f32 against --promote f64, or GPU
check.file.write.npy output against the interpreter's). Per pair it prints: max abs diff, median and max relative diff,
max distance in units in the last place (floats), number of elements not bitwise equal, the first one, and for integer
arrays (int8 codes) how many codes moved and by how much. Pairs print in file-name order, so name dumps by stage
(01_x.npy, 02_codes.npy, ...) and the first stage that moves is the first line that is not `equal`.

usage: python npy_diff.py A B [--rtol 0] [--atol 0]   (exit 1 if any pair differs beyond the tolerances)
"""
import argparse
import os
import sys

import numpy as np


def _ordered(a):
    """Float bit patterns mapped to integers in value order (-0 and +0 both map to 0)."""
    it = {2: np.int16, 4: np.int32, 8: np.int64}[a.dtype.itemsize]
    i = a.view(it).astype(np.int64)
    mag = i & np.int64(np.iinfo(it).max)
    return np.where(i < 0, -mag, mag)


def ulps(a, b):
    """Distance in units in the last place between same-dtype float arrays (as float64: exact below 2**53)."""
    return np.abs(_ordered(a).astype(np.float64) - _ordered(b).astype(np.float64))


def compare(a, b, atol=0.0, rtol=0.0):
    """dict of difference statistics for two arrays of one shape (b is the reference)."""
    out = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.shape != b.shape:
        return dict(out, error=f"shape {a.shape} vs {b.shape}")
    if a.dtype != b.dtype:   # compare values, not bits
        out["dtype"] = f"{a.dtype} vs {b.dtype}"
        a, b = a.astype(np.float64), b.astype(np.float64)
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    neq = a.view(np.uint8).reshape(a.size, -1) != b.view(np.uint8).reshape(b.size, -1) if a.size else np.zeros((0, 1), bool)
    nbits = int(neq.any(-1).sum()) if a.size else 0
    out["not_bitwise_equal"] = nbits
    if nbits:
        out["first"] = int(np.argmax(neq.any(-1)))
    af, bf = a.astype(np.float64).reshape(-1), b.astype(np.float64).reshape(-1)
    both_nan = np.isnan(af) & np.isnan(bf)
    with np.errstate(over="ignore", invalid="ignore"):
        d = np.where(both_nan | (af == bf), 0.0, np.abs(af - bf))   # inf == inf is no difference
        rel = d / np.maximum(np.abs(bf), np.finfo(np.float64).tiny)
    real = ~np.isnan(rel)
    out["max_abs"] = float(d[real].max()) if real.any() else 0.0
    out["median_rel"] = float(np.median(rel[real])) if real.any() else 0.0
    out["max_rel"] = float(rel[real].max()) if real.any() else 0.0
    out["nan_mismatch"] = int((np.isnan(af) != np.isnan(bf)).sum())
    if np.issubdtype(a.dtype, np.floating) and a.dtype.itemsize in (2, 4, 8) and a.size and "vs" not in out["dtype"]:
        out["max_ulps"] = int(ulps(a.reshape(-1), b.reshape(-1)).max())
    if np.issubdtype(a.dtype, np.integer):
        moved = af != bf
        out["codes_moved"] = int(moved.sum())
        out["max_code_step"] = int(d.max()) if d.size else 0
    with np.errstate(invalid="ignore"):
        ok = (af == bf) | both_nan | (np.isfinite(af) & np.isfinite(bf) & (d <= atol + rtol * np.abs(bf)))
    out["within_tol"] = bool(np.all(ok) and out["nan_mismatch"] == 0)
    return out


def fmt(name, s):
    if "error" in s:
        return f"{name}: ERROR {s['error']}"
    if not s["not_bitwise_equal"]:
        return f"{name}: equal ({s['dtype']} {s['shape']})"
    parts = [f"{s['not_bitwise_equal']} elements differ (first flat index {s['first']})", f"max_abs {s['max_abs']:.3g}",
             f"median_rel {s['median_rel']:.3g}", f"max_rel {s['max_rel']:.3g}"]
    if "max_ulps" in s:
        parts.append(f"max_ulps {s['max_ulps']}")
    if "codes_moved" in s:
        parts.append(f"codes moved {s['codes_moved']} (max step {s['max_code_step']})")
    if s["nan_mismatch"]:
        parts.append(f"NaN mismatch {s['nan_mismatch']}")
    return f"{name}: " + ", ".join(parts) + ("" if s["within_tol"] else "  BEYOND TOL")


def pairs(a, b):
    """(name, path a, path b) for files in both; and the names only one side has."""
    if os.path.isdir(a):
        na = {n for n in os.listdir(a) if n.endswith(".npy")}
        nb = {n for n in os.listdir(b) if n.endswith(".npy")} if os.path.isdir(b) else set()
        return [(n, os.path.join(a, n), os.path.join(b, n)) for n in sorted(na & nb)], sorted(na ^ nb)
    return [(os.path.basename(a), a, b)], []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--atol", type=float, default=0.0)
    ap.add_argument("--rtol", type=float, default=0.0)
    a = ap.parse_args(argv)
    ps, only = pairs(a.a, a.b)
    for n in only:
        print(f"{n}: only in {a.a if os.path.exists(os.path.join(a.a, n)) else a.b}")
    if not ps:
        print("no matching .npy files")
        return 1
    bad = 0
    for name, pa, pb in ps:
        s = compare(np.load(pa), np.load(pb), a.atol, a.rtol)
        bad += not s.get("within_tol", False)
        print(fmt(name, s))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
