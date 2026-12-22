"""loom_ir.py: a small parser for Loom IR text as the starter's generators emit it (one op per line, regions in braces).
Stdlib only; shared by the kernel debugging tools (loom_interp.py, view_lint.py; loom-kb topic/kernel-debug.md)."""
import re


class Unsupported(Exception):
    pass


class KernelFault(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------- parsing
class Op:
    __slots__ = ("res", "name", "attr", "rest", "regions", "line", "headers", "end")

    def __init__(self, res, name, attr, rest, line):
        self.res, self.name, self.attr, self.rest, self.line = res, name, attr, rest, line
        self.regions, self.headers, self.end = [], [], line

    def __repr__(self):
        return f"Op({self.name} line {self.line})"


_OP_RE = re.compile(r"^(?:(%[\w.$-]+(?:\s*,\s*%[\w.$-]+)*)\s*=\s*)?([a-z_][\w]*(?:\.[a-z_][\w]*)+)(<[^>]*>)?\s*(.*)$")


def _strip_comment(s):
    i = s.find("//")
    return s if i < 0 else s[:i]


def parse_ops(lines, i, n):
    """Parse statements until a closing brace line; returns (ops, index of the closing line)."""
    ops = []
    while i < n:
        ln, raw = lines[i]
        raw = _strip_comment(raw).strip()
        if not raw:
            i += 1
            continue
        if raw.startswith("}"):
            return ops, i
        m = _OP_RE.match(raw)
        if not m:
            m = re.match(r"^()()()(.*)$", raw)
        res = [r.strip() for r in m.group(1).split(",")] if m.group(1) else []
        op = Op(res, m.group(2) or "?", (m.group(3) or "")[1:-1], m.group(4), ln)
        i += 1
        if raw.endswith("{"):
            op.headers.append(raw)
            while True:
                body, j = parse_ops(lines, i, n)
                op.regions.append(body)
                close = _strip_comment(lines[j][1]).strip()
                i = j + 1
                op.end = lines[j][0]
                if close.endswith("{") and close != "}":
                    op.headers.append(close)
                    continue
                break
        ops.append(op)
    return ops, i


def logical_lines(text):
    """[(first source line, statement text)]: statements whose parentheses span lines are joined."""
    logical, cur, depth = [], None, 0
    for n, raw in enumerate(text.splitlines(), 1):
        t = _strip_comment(raw).rstrip()
        cur = (n, t) if cur is None else (cur[0], cur[1] + " " + t.strip())
        depth += t.count("(") - t.count(")")
        if depth <= 0:
            if re.fullmatch(r"\}(\s*\})+", cur[1].strip()):   # `}  }`: one closing statement per brace
                logical += [(cur[0], "}")] * cur[1].count("}")
            else:
                logical.append(cur)
            cur, depth = None, 0
    if cur is not None:
        logical.append(cur)
    return logical


def parse_text(text):
    """Top-level ops of a module text."""
    logical = logical_lines(text)
    return parse_ops(logical + [(0, "}")], 0, len(logical) + 1)[0]


def walk(ops):
    """Every op of a region tree, outer first."""
    for o in ops:
        yield o
        for r in o.regions:
            yield from walk(r)


class Module:
    """kernel.def, func.def, check.case and command.def ops of a module, by symbol."""

    def __init__(self, text):
        self.top = parse_text(text)
        self.kernels, self.funcs, self.cases, self.commands = {}, {}, {}, {}
        for op in self.top:
            sym = re.search(r"@([\w.$-]+)", op.rest)
            if op.name == "kernel.def":
                self.kernels[sym.group(1)] = op
            elif op.name == "func.def":
                self.funcs[sym.group(1)] = op
            elif op.name == "check.case":
                self.cases[sym.group(1)] = op
            elif op.name == "command.def":
                self.commands[sym.group(1)] = op


def split_top(s, sep=","):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        if ch == sep and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def split_view_type(t):
    """'view<[%tokens]x8256xf16>' -> (['%tokens', '8256'], 'f16')."""
    m = re.match(r"view<(.*)>$", t.strip())
    if not m:
        raise Unsupported(f"view type {t}")
    body = m.group(1)
    if "," in body:
        raise Unsupported(f"strided/encoded view type {t}")
    parts, cur, depth = [], "", 0
    for ch in body:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "x" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip("[]") for p in parts[:-1]], parts[-1]
