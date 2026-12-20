"""Kernel cases of choice prefill.gemm.xpad (gen_xpad.py): every case that launches a kernel with a `<kernel>_xp` copy in the
package gets a `<case>_xp` twin that launches the copies on the same data with padded rows: the padded arguments' rows grow
by the pad, the pad of an input holds NaN (a read of it poisons the result), the pad of an output a sentinel the expected
value keeps (a write to it fails). The case's expectations are unchanged otherwise. One `<case>_xp_negcontrol` launches the
original kernels on the padded data (they read the pad: must FAIL)."""
import os
import re
import numpy as np

SENTINEL = -7.0


def _xp_map(lib):
    """{kernel: (positions, pad)} from gen_xpad's markers."""
    return {m.group(1): (tuple(int(x) for x in m.group(2).split(",")), int(m.group(3)))
            for m in re.finditer(r"^// gen_xpad (\w+)_xp = \1, rows of launch arguments ([\d,]+) padded by (\d+) values$", lib or "", re.M)}


def _args(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += (ch in "([<") - (ch in ")]>")
        if ch == "," and depth == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    return out + ([cur.strip()] if cur.strip() else [])


_LAUNCH = re.compile(r"^(\s*)kernel\.launch @(\w+)\[([^\]]*)\]\((.*)\) : \[([^\]]*)\]\((.*)\)$")


def _xp_case(case, xp, out, neg=False):
    """The _xp (or _xp_negcontrol) twin of `case`, or None when it does not apply."""
    lines = case.split("\n")
    pads, launches = {}, []
    for i, l in enumerate(lines):
        m = _LAUNCH.match(l)
        if not m:
            continue
        args, tys = _args(m.group(4)), _args(m.group(6))
        launches.append((i, m.group(2), args, tys))
        if m.group(2) in xp:
            pos, p = xp[m.group(2)]
            for j in pos:
                if not tys[j].startswith("tensor<") or not tys[j].endswith("xf16>"):
                    return None
                pads[args[j]] = (tys[j], p)
    if not pads:
        return None
    outs = set(re.findall(r"actual\((%\w+)\)", case))
    ren = {}   # an input (read from a file) that other launches take unpadded: the xp launches take a padded copy, %<name>_xpc
    for i, k, args, tys in launches:   # every launch that takes a padded output must take it padded
        for j, a in enumerate(args):
            if a in pads and (k not in xp or j not in xp[k][0]):
                d = [l for l in lines if re.match(r"\s*%s = check\.file\.read\.npy " % re.escape(a), l)]
                if a in outs or len(d) != 1:
                    return None
                ren[a] = a + "_xpc"
    h = next(i for i, l in enumerate(lines) if l.startswith("check.case public @"))
    name = re.match(r"check\.case public @(\w+) \{", lines[h]).group(1)
    sfx = "_xp_negcontrol" if neg else "_xp"
    new_ty = {}
    for v, (ty, p) in pads.items():
        dims = ty[len("tensor<"):-1].split("x")
        rows, inner = int(dims[0]), int(np.prod([int(d) for d in dims[1:-1]]))
        new_ty[v] = f"tensor<{rows}x{inner + p}xf16>"
        d = [i for i, l in enumerate(lines) if re.match(r"\s*%s = check\." % re.escape(v), l)]
        if len(d) != 1:
            return None
        l = lines[d[0]]
        if v in ren:   # a padded copy beside the original
            lines.insert(d[0] + 1, l)
            d = [d[0] + 1]
        mf = re.search(r'check\.file\.read\.npy path\("([^"]+)\.npy"\)', l)
        mg = re.search(r"check\.generate\.fill value\(([^)]+)\)", l)
        if mf:
            a = np.load(os.path.join(out, mf.group(1) + ".npy")).astype(np.float16).reshape(rows, inner)
        elif mg:
            a = np.full((rows, inner), float(mg.group(1)), np.float16)
        else:
            return None
        fill = SENTINEL if v in outs else np.nan
        fn = f"{name}_xp_{v[1:]}"
        np.save(os.path.join(out, fn + ".npy"), np.concatenate([a, np.full((rows, p), fill, np.float16)], 1))
        lines[d[0]] = f'{l[:len(l) - len(l.lstrip())]}{ren.get(v, v)} = check.file.read.npy path("{fn}.npy") : {new_ty[v]}'
        if v in outs:   # the expected value keeps the sentinel pad
            for i, x in enumerate(lines):
                me = re.search(r"actual\(%s\) expected\((%%\w+)\)" % re.escape(v), x)
                if not me:
                    continue
                e = me.group(1)
                de = [j for j, y in enumerate(lines) if re.match(r'\s*%s = check\.file\.read\.npy path\("([^"]+)\.npy"\)' % re.escape(e), y)]
                if len(de) != 1:
                    return None
                ef = re.search(r'path\("([^"]+)\.npy"\)', lines[de[0]]).group(1)
                ea = np.load(os.path.join(out, ef + ".npy")).astype(np.float16).reshape(rows, inner)
                efn = f"{name}_xp_{e[1:]}"
                np.save(os.path.join(out, efn + ".npy"), np.concatenate([ea, np.full((rows, p), SENTINEL, np.float16)], 1))
                y = lines[de[0]]
                lines[de[0]] = f'{y[:len(y) - len(y.lstrip())]}{e} = check.file.read.npy path("{efn}.npy") : {new_ty[v]}'
                lines[i] = re.sub(r" : [^:]*$", lambda m_: " : " + ", ".join([new_ty[v]] * m_.group(0).count("tensor<")), x)
    for i, l in enumerate(lines):   # (indices moved by the inserted copies: scan again)
        m = _LAUNCH.match(l)
        if not m or m.group(2) not in xp:
            continue
        k, args, tys = m.group(2), _args(m.group(4)), _args(m.group(6))
        pos = xp[k][0]
        tys = [new_ty[a] if j in pos and a in new_ty else t for j, (a, t) in enumerate(zip(args, tys))]
        args = [ren.get(a, a) if j in pos else a for j, a in enumerate(args)]
        kn = k if neg else k + "_xp"
        lines[i] = f"{m.group(1)}kernel.launch @{kn}[{m.group(3)}]({', '.join(args)}) : [{m.group(5)}]({', '.join(tys)})"
    lines[h] = lines[h].replace(f"@{name} {{", f"@{name}{sfx} {{", 1)
    return "\n".join(lines)


def kernel_cases(cases, out, lib):
    xp = _xp_map(lib)
    if not xp:
        return cases
    new, neg = [], False
    for c in cases:
        head = re.search(r"^check\.case public @(\w+)", c, re.M)
        if not head or "negcontrol" in head.group(1) or c.count("check.case public @") != 1:
            continue
        x = _xp_case(c, xp, out)
        if x:
            new.append(x)
            if not neg:
                n = _xp_case(c, xp, out, neg=True)
                if n:
                    new.append(n); neg = True
    print("xpad kernel cases:", len(new))
    return cases + new
