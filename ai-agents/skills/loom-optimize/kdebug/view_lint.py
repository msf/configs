"""view_lint.py: static checks of a program's kernels (no GPU, seconds): record layouts and cross-lane global data.

Rung 1 of the kernel debugging ladder (loom-kb topic/kernel-debug.md). A command program passes one buffer to many
kernels and each kernel declares its own `buffer.view` of it. The compiler checks each kernel alone, so a kernel that
reads [tokens]x2 records from a buffer its producer writes as [tokens]x4 records compiles, runs, and reads the wrong
rows (that bug was found the slow way, by an in-model A/B with dead rows).

The lint maps every kernel.launch argument of every command program to the kernel's parameter and collects the
record views each kernel takes of it: zero-offset views whose leading dim is dynamic ([%n]x...) and that have at least
one more dim (1-d views are flat and carry no record structure). A view is a writer if a store or atomic goes through
it. It reports every reader whose record size (bytes per leading index) matches no writer of that buffer in the same
command program. Buffers no kernel in the program writes are checked reader against reader with --strict.
Not seen: views taken inside func.def helpers, and buffers reached through an alias (a view or offset of another
buffer passed as the argument); a clean lint is not a proof for those.

Second rule (BARRIER): a kernel that stores to a global buffer (a launch parameter or buffer.alloca<global>), then crosses
a kernel.barrier<workgroup>, then reads the same buffer at an address another lane may have written. Which memory each
barrier orders: loom-kb topic sdk, "barrier memory spaces". Ordered (not reported): a kernel.barrier<global> between
them, or a release buffer.fence before some workgroup barrier and an acquire fence after it; a workgroup of at most one
subgroup (constant workgroup_size <= 32: lanes of one wave); a write and a read that are both atomics; a load through
the same view with the same index expression as the store when one index is an affine function of the workitem id
(a + k * id; not a division, remainder, min / max or a lane id within a subgroup). Loop bodies are walked twice (a store
late in one iteration, a load early in the next); func.call bodies are always followed (barriers and fences in helpers
count). Uniform addresses (lane 0 publishes, all lanes read) are reported: that is the pattern. Lanes of one subgroup in
a larger workgroup cannot be told apart statically and are reported; settle such a finding with loom_interp.py, which
models the same barrier semantics and subgroups.

usage: python view_lint.py PROGRAM.loom [--strict] [--all] [--no-barrier]   (exit 1 on a finding)
"""
import argparse
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loom_ir as LI  # noqa: E402  (stdlib only)

_ES = {"f32": 4, "f16": 2, "bf16": 2, "f64": 8, "i8": 1, "i16": 2, "i32": 4, "i64": 8, "u8": 1, "u32": 4}
_STORES = ("view.store", "vector.store", "view.atomic.rmw", "vector.fragment.store")


def record_bytes(dims, et):
    if len(dims) < 2 or not dims[0].startswith("%") or et not in _ES:
        return None
    n = _ES[et]
    for d in dims[1:]:
        if not d.isdigit():
            return None
        n *= int(d)
    return n


def kernel_views(kop):
    """(params, {param: [(record bytes, view text, line, is_write)]}) for a kernel's zero-offset record views."""
    params = [p.split(":")[0].strip() for p in LI.split_top(re.match(r"\}\s*launch\((.*)\)\s*\{", kop.headers[1]).group(1))]
    zeros, views, written = set(), {}, set()

    def walk(ops):
        for o in ops:
            if o.name == "index.constant" and o.res and re.match(r"0\s*:\s*offset", o.rest.strip()):
                zeros.add(o.res[0])
            elif o.name == "buffer.view" and o.res:
                m = re.match(r"(%\S+)\[(\S+)\]\s*:\s*buffer\s*->\s*(view<.*>)\s*$", o.rest)
                if m and m.group(1) in params:
                    try:
                        dims, et = LI.split_view_type(m.group(3))
                    except LI.Unsupported:
                        dims = None
                    if dims is not None:
                        views[o.res[0]] = (m.group(1), m.group(2), dims, et, m.group(3), o.line)
            elif o.name in _STORES:
                m = re.search(r",\s*(%[\w.$-]+)\[", o.rest)
                if m:
                    written.add(m.group(1))
            for r in o.regions:
                walk(r)
    if len(kop.regions) > 1:
        walk(kop.regions[1])
    out = defaultdict(list)
    for name, (param, off, dims, et, text, line) in views.items():
        rb = record_bytes(dims, et)
        if off in zeros and rb is not None:
            out[param].append((rb, text, line, name in written))
    return params, out


def lint(text):
    mod = LI.Module(text)
    kinfo = {n: kernel_views(k) for n, k in mod.kernels.items() if len(k.regions) > 1}
    uses = defaultdict(list)   # (command, buffer) -> [(record bytes, kernel, view, line, is_write)]
    for cname, op in mod.commands.items():

        def walk(ops):
            for o in ops:
                if o.name == "kernel.launch":
                    m = re.match(r"@([\w.$-]+)\[(.*?)\]\((.*?)\)", o.rest)
                    if m and m.group(1) in kinfo:
                        params, views = kinfo[m.group(1)]
                        for arg, p in zip(LI.split_top(m.group(3)), params):
                            for rb, v, line, w in views.get(p, []):
                                uses[(cname, arg)].append((rb, m.group(1), v, line, w))
                for r in o.regions:
                    walk(r)
        walk(op.regions[0] if op.regions else [])
    return uses


def findings(uses, strict=False):
    """[(command, buffer, message lines)] for readers whose record size matches no writer."""
    out, seen = [], set()
    for (cmd, buf), us in sorted(uses.items()):
        wsizes = {u[0] for u in us if u[4]}
        if wsizes:
            bad = [u for u in us if not u[4] and u[0] not in wsizes]
            ref = [u for u in us if u[4]]
        elif strict:
            sizes = defaultdict(list)
            for u in us:
                sizes[u[0]].append(u)
            if len(sizes) < 2:
                continue
            major = max(sizes, key=lambda s: len(sizes[s]))
            bad = [u for u in us if u[0] != major]
            ref = sizes[major]
        else:
            continue
        if not bad:
            continue
        key = (buf, tuple(sorted({(u[0], u[1]) for u in bad})))
        if key in seen:
            continue
        seen.add(key)
        lines = [f"MISMATCH {buf} (command @{cmd}): read as {sorted({u[0] for u in bad})} B records, "
                 f"{'written' if wsizes else 'read by most kernels'} as {sorted({u[0] for u in ref})} B records"]
        for rb, k, v, line, w in sorted(set(bad))[:6]:
            lines.append(f"  reader  {rb:>7} B  @{k}  {v}  (line {line})")
        for rb, k, v, line, w in sorted(set(ref))[:4]:
            lines.append(f"  {'writer' if w else 'reader'}  {rb:>7} B  @{k}  {v}  (line {line})")
        out.append((cmd, buf, lines))
    return out


_GACCESS = re.compile(r"^(view|vector)\.(load|store|atomic\.[a-z_]+|fragment\.load|fragment\.store|gather|scatter)$")
_FENCE_REL = ("release", "acq_rel", "seq_cst")
_FENCE_ACQ = ("acquire", "acq_rel", "seq_cst")


def _canon(v, defs, depth=0):
    """A value's index expression as a tuple: assumes and casts see through, workitem ids and constants are leaves,
    anything else (loads, loop variables, arguments) is its own name."""
    v = v.strip()
    if not v.startswith("%"):
        return ("c", v)
    d = defs.get(v)
    if d is None or depth > 40:
        return ("v", v)
    name, attr, rest = d
    if name == "index.assume":
        return _canon(rest.split()[0].rstrip(","), defs, depth + 1)
    if name == "index.constant":
        return ("c", rest.split(":")[0].strip())
    if name == "kernel.workitem.id":
        return ("tid", name, attr)
    if name.startswith("index.") and name != "index.cast":
        ops = re.findall(r"%[\w.$-]+", rest.split(":")[0].split("[")[0])
        return (name, attr) + tuple(_canon(o, defs, depth + 1) for o in ops)
    return ("v", v)


def _has_tid(c):
    return isinstance(c, tuple) and (c[0] == "tid" or any(_has_tid(x) for x in c[1:] if isinstance(x, tuple)))


def _affine_tid(c):
    """c is a + k * workitem id (k a nonzero constant, a free of the id): one lane per address. Divisions, remainders,
    min / max and lane ids within a subgroup map several lanes to one address and do not count."""
    if c[0] == "tid":
        return True
    name, ops = c[0], [x for x in c[2:]] if len(c) > 2 else []
    if name in ("index.add", "index.sub") and len(ops) == 2:
        a, b = ops
        return (_affine_tid(a) and not _has_tid(b)) or (_affine_tid(b) and not _has_tid(a))
    if name in ("index.mul", "index.scale") and len(ops) == 2:
        a, b = ops
        return ((_affine_tid(a) and b[0] == "c" and b[1] != "0") or (_affine_tid(b) and a[0] == "c" and a[1] != "0"))
    if name == "index.madd" and len(ops) == 3:
        return _affine_tid(("index.mul", "", ops[0], ops[1])) and not _has_tid(ops[2])
    return False


SUBGROUP = 32


def _wg_lanes(k):
    """Constant lanes per workgroup from kernel.launch.config (a large number when not constant)."""
    consts, n = {}, None
    for o in LI.walk(k.regions[0] if k.regions else []):
        if o.name == "index.constant" and o.res:
            m = re.match(r"(\d+)\s*:", o.rest.strip())
            if m:
                consts[o.res[0]] = int(m.group(1))
        if o.name == "kernel.launch.config":
            m = re.search(r"workgroup_size\(([^)]*)\)", o.rest)
            if m:
                n = 1
                for d in LI.split_top(m.group(1)):
                    n *= consts.get(d.strip(), 1 << 20)
    return n if n is not None else 1 << 20


def barrier_lint(text):
    """[(kernel, buffer, message lines)]: global data stored by one lane, then a kernel.barrier<workgroup>, then read by
    a lane that may be another one, with neither a kernel.barrier<global> nor a release/acquire fence pair between."""
    mod = LI.Module(text)
    funcs = getattr(mod, "funcs", {})
    out = []
    for kname, k in mod.kernels.items():
        if len(k.regions) < 2:
            continue
        params = [p.split(":") for p in LI.split_top(re.match(r"\}\s*launch\((.*)\)\s*\{", k.headers[1]).group(1))]
        defs, views = {}, {}
        root = {p[0].strip(): p[0].strip() for p in params if len(p) > 1 and p[1].strip() == "buffer"}
        ev = []   # (kind, buf, view, idx canon, op family, line, atomic)
        if _wg_lanes(k) <= SUBGROUP:
            continue

        def walk(ops, root, depth):
            for o in ops:
                for r in o.res:
                    defs[r] = (o.name, o.attr, o.rest)
                if o.name == "buffer.alloca" and o.attr == "global" and o.res:
                    root[o.res[0]] = o.res[0]
                elif o.name in ("buffer.view", "buffer.subspan", "buffer.slice") and o.res:
                    m = re.match(r"(%[\w.$-]+)(\[[^\]]*\])?", o.rest)
                    if m and m.group(1) in root:
                        root[o.res[0]] = root[m.group(1)]
                        views[o.res[0]] = (root[m.group(1)], o.rest)
                elif o.name == "kernel.barrier" and "scope(subgroup)" not in o.rest:
                    ev.append(("B", o.attr, None, None, None, o.line, False))
                elif o.name == "buffer.fence":
                    m = re.search(r"ordering\((\w+)\)", o.rest)
                    ev.append(("F", m.group(1) if m else "", None, None, None, o.line, False))
                elif _GACCESS.match(o.name):
                    m = None
                    for m in re.finditer(r"(%[\w.$-]+)\[([^\]]*)\]", o.rest):
                        if m.group(1) in root:
                            break
                    else:
                        m = None
                    if m:
                        vw = m.group(1)
                        idx = tuple(_canon(x, defs) for x in LI.split_top(m.group(2)))
                        fam = "frag" if "fragment" in o.name else "plain"
                        st = "store" in o.name or "scatter" in o.name
                        atom = "atomic" in o.name
                        at = atom and not o.name.endswith("atomic.load")
                        key = (views[vw][1] if vw in views else vw)
                        if st or at:
                            ev.append(("W", root[vw], key, idx, fam, o.line, atom))
                        if not st:
                            ev.append(("R", root[vw], key, idx, fam, o.line, atom))
                elif o.name == "func.call" and depth < 4:
                    m = re.match(r"@([\w.$-]+)\((.*?)\)", o.rest)
                    if m and m.group(1) in funcs:
                        f = funcs[m.group(1)]
                        fm = re.search(r"\((.*?)\)", f.headers[0]) if f.headers else None
                        fps = [p.split(":")[0].strip() for p in LI.split_top(fm.group(1))] if fm else []
                        sub = {fp: root[a.strip()] for fp, a in zip(fps, LI.split_top(m.group(2))) if a.strip() in root}
                        if f.regions:   # always: a helper with no buffer argument can still hold a barrier or fence
                            walk(f.regions[0], sub, depth + 1)
                    continue
                loop = o.name in ("scf.for", "scf.while")
                for r in o.regions:
                    walk(r, root, depth)
                    if loop:
                        walk(r, root, depth)
        walk(k.regions[1], dict(root), 0)
        found = {}
        for i, (kind, buf, view, idx, fam, line, atom) in enumerate(ev):
            if kind != "W":
                continue
            wg_bar, rel_seen, rel_bar = None, False, False
            for j in range(i + 1, len(ev)):
                kj, bj, vj, ij, fj, lj, aj = ev[j]
                if kj == "B":
                    if bj == "global":
                        break
                    wg_bar = wg_bar or lj
                    rel_bar = rel_bar or rel_seen   # this barrier has a release fence after the store before it
                    continue
                if kj == "F":
                    if bj in _FENCE_ACQ and rel_bar:
                        break
                    rel_seen = rel_seen or bj in _FENCE_REL
                    continue
                if kj == "R" and bj == buf and wg_bar is not None and not (atom and aj):
                    own = (vj, ij, fj) == (view, idx, fam) and any(_affine_tid(c) for c in idx)
                    if not own:
                        found.setdefault((buf,), (line, wg_bar, lj))
                        break
        for (buf,), (ls, lb, lr) in found.items():
            out.append((kname, buf, [f"BARRIER @{kname}: {buf} stored (line {ls}), kernel.barrier<workgroup> (line {lb}), "
                                     f"read by another lane (line {lr}): the barrier does not order global memory"]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("program")
    ap.add_argument("--strict", action="store_true", help="also compare readers of buffers no kernel in the program writes")
    ap.add_argument("--all", action="store_true", help="list every checked buffer")
    ap.add_argument("--no-barrier", action="store_true", help="skip the cross-lane global data / workgroup barrier rule")
    a = ap.parse_args(argv)
    text = open(a.program).read()
    uses = lint(text)
    fs = findings(uses, a.strict)
    if not a.no_barrier:
        fs += barrier_lint(text)
    for _, _, lines in fs:
        print("\n".join(lines))
    if a.all:
        for (cmd, buf), us in sorted(uses.items()):
            print(f"checked {buf} (@{cmd}): {sorted({u[0] for u in us})} B, {len(us)} views")
    print(f"{len(fs)} finding(s) over {len(uses)} buffer uses with record views")
    return 1 if fs else 0


if __name__ == "__main__":
    sys.exit(main())
