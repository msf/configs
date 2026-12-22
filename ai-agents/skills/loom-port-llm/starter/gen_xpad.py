"""Choice prefill.gemm.xpad (GEMM_XPAD=pad): in whole 256-row epochs the f16 activation buffers the m256 GEMMs read
(%h16, %o16, %f16 of @llm_advance) get rows `pad` values longer than their width.

Why: their natural row strides are 1/4/8 KiB, powers of two, so a GEMM's 256-row tile of one K block falls on the same
DRAM channels / L2 sets. A 64-value pad made the m256 GEMMs 9-14 % faster at the serving shapes (kernel A/B, exact).

How (a program + kernel rewrite, the last pass before the context-cap lift):
  - the three buffers' per-row allocation grows by 2 * pad bytes (every epoch; a few hundred KiB at 4096 rows);
  - every launch that passes one of them inside a `scf.if %huge` then-branch launches `<kernel>_xp`; one outside it
    (kernels shared with the other epochs: router GEMM, ws128 gate/up, norm-gate, row scale) becomes
    `scf.if %huge { <kernel>_xp } else { <kernel> }`;
  - `<kernel>_xp` is the kernel with the padded parameter's view widened by `pad` values per row (its second dimension
    grows by pad / inner extent; the pad is never read or written), and an f16 GEMM output's row stride (%n) grows by pad.
Numerics are unchanged (same values, same order)."""
import os
import re

BUFS = {"%h16": "%half_row", "%o16": "%half_wide", "%f16": "%half_ffn"}


def pad():
    v = os.environ.get("GEMM_XPAD", "0").strip().lower()
    return 0 if v in ("", "0", "false", "no", "off") else int(v)


def _kernel_span(text, name):
    m = re.search(r'^kernel\.def export\("%s"\) @%s\(' % (name, name), text, re.M)
    assert m, f"xpad: kernel {name} not found"
    return m.start(), text.index("kernel.return\n}\n", m.start()) + len("kernel.return\n}\n")


def _split_args(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _launch_args(line):
    m = re.search(r"kernel\.launch @(\w+)\[[^\]]*\]\(", line)
    i, depth = m.end(), 1
    j = i
    while depth:
        depth += {"(": 1, ")": -1}.get(line[j], 0)
        j += 1
    return m.group(1), _split_args(line[i:j - 1])


def _params(ktext):
    m = re.search(r"^\} launch\((.*)\) \{$", ktext, re.M)
    return [a.split(":")[0].strip() for a in _split_args(m.group(1))]


def xp_kernel(ktext, name, padded, p):
    """`name`_xp: the views of the parameters `padded` widened by p values per row."""
    t = ktext.replace(f'export("{name}") @{name}(', f'export("{name}_xp") @{name}_xp(', 1)
    lines = t.split("\n")
    n_new = 0
    for P in padded:
        decls = [i for i, l in enumerate(lines) if re.search(r"= buffer\.view %s\[" % re.escape(P), l)]
        assert decls, f"xpad {name}: no view of {P}"
        for i in decls:
            l = lines[i]
            m = re.match(r"(\s*)(%\w+) = buffer\.view " + re.escape(P) + r"\[(%\w+)\] : buffer -> view<([^,>]+)(, %\w+)?>$", l)
            assert m, f"xpad {name}: view of {P}: {l.strip()}"
            ind, V, origin, ty, lay = m.groups()
            if lay:   # an f16 output tile (gen_gemm f16out_m256): rows %n apart -> %n + p
                assert lay == ", %y_layout" and origin == "%tile_offset", f"xpad {name}: {l.strip()}"
                k_lay = [j for j, x in enumerate(lines) if x.strip() == "%y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>"]
                k_first = [j for j, x in enumerate(lines) if x.strip() == "%tile_first = index.madd %row_origin, %n, %out_origin : index"]
                assert len(k_lay) == 1 and len(k_first) == 1, f"xpad {name}: f16 output stride"
                lines[k_lay[0]] = lines[k_lay[0]].replace("[%n, %c1]", "[%n_xs, %c1]")
                lines[k_first[0]] = lines[k_first[0]].replace("%n, %out_origin", "%n_xs, %out_origin")
                k0 = min(k_lay[0], k_first[0])
                ind0 = re.match(r"\s*", lines[k0]).group(0)
                lines[k0:k0] = [f"{ind0}%xs_cn = index.constant {p} : index", f"{ind0}%n_xs = index.add %n, %xs_cn : index"]
                n_new += 1
                continue
            dims = ty.split("x")
            assert dims[-1] == "f16" and dims[0].startswith("[%") and len(dims) >= 3, f"xpad {name}: view type {ty}"
            inner = 1
            for d in dims[2:-1]:
                assert d.isdigit(), f"xpad {name}: view {ty} of {P} has a symbolic inner extent (unsupported)"
                inner *= int(d)
            assert p % inner == 0, f"xpad {name}: pad {p} not a multiple of the inner extent {inner}"
            add = p // inner
            pre = []
            if dims[1].startswith("[%"):
                v = dims[1][1:-1]
                nv = f"{v}_xs{n_new}"
                pre = [f"{ind}%xs_c{n_new} = index.constant {add} : index", f"{ind}{nv} = index.add {v}, %xs_c{n_new} : index"]
                d1 = f"[{nv}]"
            else:
                d1 = str(int(dims[1]) + add)
            new_ty = "x".join([dims[0], d1] + dims[2:])
            old_s, new_s = f"view<{ty}>", f"view<{new_ty}>"
            for j, x in enumerate(lines):
                if re.search(r"%s\b" % re.escape(V), x) and old_s in x:
                    lines[j] = x.replace(old_s, new_s)
            assert not any(re.search(r"%s\b" % re.escape(V), x) and old_s in x for x in lines)
            lines[i:i] = pre
            n_new += 1
        uses = [x for x in lines if re.search(r"%s\b" % re.escape(P), x) and "buffer.view" not in x and not x.startswith("} launch(")]
        assert not uses, f"xpad {name}: {P} used outside its views: {uses[:2]}"
    return "\n".join(lines)


_CMP = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "uge": lambda a, b: a >= b, "ugt": lambda a, b: a > b,
        "ule": lambda a, b: a <= b, "ult": lambda a, b: a < b}
_BIN = {"index.add": lambda a, b: a + b, "index.sub": lambda a, b: a - b, "index.mul": lambda a, b: a * b,
        "index.div": lambda a, b: a // b, "index.rem": lambda a, b: a % b, "scalar.andi": lambda a, b: a and b,
        "scalar.ori": lambda a, b: a or b}


def _huge_values(body):
    """{ssa: bool} of the conditions with the same value at every whole-256-row epoch size (t = 256, 512, 4096)."""
    envs = [{} for _ in range(3)]
    for l in body:
        m = re.match(r"\s*(%\w+) = ([\w.]+)(?: ([^:]*))?:", l)
        if not m:
            continue
        r, op, a = m.group(1), m.group(2), (m.group(3) or "").strip()
        for env, t in zip(envs, (256, 512, 4096)):
            v = None
            try:
                if op == "config.get" and a == "@llm.tokens":
                    v = t
                elif op == "index.constant":
                    v = int(a.split()[0])
                elif op == "index.cmp":
                    pr, x, y = [s.strip() for s in a.split(",")]
                    v = _CMP[pr](env[x], env[y])
                elif op in _BIN:
                    x, y = [s.strip() for s in a.split(",")]
                    v = _BIN[op](env[x], env[y])
                elif op == "scf.select":
                    c, x, y = [s.strip() for s in a.split(",")]
                    v = env[x] if env[c] else env[y]
            except (KeyError, ValueError, TypeError, ZeroDivisionError):
                v = None
            if v is not None:
                env[r] = v
    return {k: bool(v) for k, v in envs[0].items() if all(k in e and bool(e[k]) == bool(v) for e in envs[1:])}


def rewrite(text, p, cmd="@llm_advance"):
    """(text, launches rewritten, kernels copied)."""
    a = text.index(f"command.def public {cmd}(")
    e = text.index("\n}\n", a) + 3
    body = text[a:e].split("\n")
    for i, l in enumerate(body):   # 1. per-row allocation
        for b, c in BUFS.items():
            m = re.match(r"(\s*)" + re.escape(c) + r" = index\.constant (\d+) : offset$", l)
            if m:
                body[i] = f"{m.group(1)}{c} = index.constant {int(m.group(2)) + 2 * p} : offset"
    known = _huge_values(body)
    assert known.get("%huge") is True, "xpad: %huge not found"
    stack, out, kernels, n = [], [], {}, 0
    for l in body:   # 2. launches
        s = l.strip()
        if s == "} else {":
            if stack:
                stack[-1] = (stack[-1][0], "else")
            out.append(l); continue
        if s == "}":
            if stack:
                stack.pop()
            out.append(l); continue
        if s.endswith("{") and not s.startswith("command.def"):
            m = re.match(r"scf\.if (%\w+) \{$", s)
            stack.append((m.group(1) if m else None, "then"))
            out.append(l); continue
        if s.startswith("kernel.launch @"):
            k, args = _launch_args(s)
            pos = tuple(i for i, x in enumerate(args) if x in BUFS)
            dead = any(c in known and known[c] != (br == "then") for c, br in stack)
            if pos and not dead:
                assert kernels.setdefault(k, pos) == pos, f"xpad: {k} launched with different padded arguments"
                xl = l.replace(f"@{k}[", f"@{k}_xp[", 1)
                if ("%huge", "then") in stack:
                    out.append(xl)
                else:
                    ind = l[:len(l) - len(l.lstrip())]
                    out += [f"{ind}scf.if %huge {{", "  " + xl, f"{ind}}} else {{", "  " + l, f"{ind}}}"]
                n += 1
                continue
        out.append(l)
    text = text[:a] + "\n".join(out) + text[e:]
    copies = []
    for k, pos in sorted(kernels.items()):   # 3. kernel copies
        ka, ke = _kernel_span(text, k)
        kt = text[ka:ke]
        params = _params(kt)
        copies.append(f"// gen_xpad {k}_xp = {k}, rows of launch arguments {','.join(map(str, pos))} padded by {p} values\n"
                      + xp_kernel(kt, k, [params[i] for i in pos], p))
    first = text.index("command.def ")
    text = text[:first] + "\n".join(copies) + "\n" + text[first:]
    return text, n, sorted(kernels)
