"""ROPE_QG (choice prefill.attn.rope_qg): the q|gate split folded into the norm + RoPE kernel (gated attention with a fused q|gate
projection, the qwen35 family).

g_split_qgate copied [query | gate] rows of the projection into q and gate; g_qk_rope_store then read q again, normalised and rotated it.
g_qk_rope_store_qg reads the query heads straight from the projection (qg[token, head, 0, dim]), stores the rotated query to q and copies
the gate half (qg[token, head, 1, dim]) to gate: the same values, one kernel and one pass over q less. The kernel text is the plain
kernel's with four edits, so every other behaviour (norm, partial RoPE, MRoPE, paged KV store) is the plain kernel's. The trunk layers'
launches pair a g_split_qgate (the else branch of `scf.if %c`) with the following g_qk_rope_store, which becomes
`scf.if %c { g_qk_rope_store } else { g_qk_rope_store_qg }`; the MTP layer's launches (%mtp_layer) keep the plain pair.
"""
import re

SPLIT = "kernel.launch @g_split_qgate[%t](%t, %qg, %q, %gate) : [index](index, buffer, buffer, buffer)"


def _kernel(text):
    a = text.index('kernel.def export("g_qk_rope_store") @g_qk_rope_store(')
    b = text.index("kernel.return\n}\n", a) + len("kernel.return\n}\n")
    return a, b


def _else_cond(out, ind):
    """The condition %c of the `scf.if %c { ... } else {` whose else branch holds the line about to be appended at indent ind + 2;
    None when that line sits in a then branch (folding there would run the qg kernel in exactly the epochs that did not split)."""
    else_ = re.compile(r"^ {%d}\} else \{$" % ind)
    if_ = re.compile(r"^ {%d}scf\.if (%%\w+) \{$" % ind)
    in_else = False
    for o in reversed(out):
        if not in_else:
            if if_.match(o):
                return None   # reached the opener first: a then branch
            in_else = bool(else_.match(o))
        elif m := if_.match(o):
            return m.group(1)
    return None


def fuse(text):
    a, b = _kernel(text)
    k = text[a:b]
    k = k.replace('export("g_qk_rope_store") @g_qk_rope_store(', 'export("g_qk_rope_store_qg") @g_qk_rope_store_qg(', 1)
    assert k.count("%pool_arg: index, %q: buffer, %k: buffer") == 1
    k = k.replace("%pool_arg: index, %q: buffer, %k: buffer", "%pool_arg: index, %qg: buffer, %q: buffer, %gate: buffer, %k: buffer", 1)
    m = re.search(r"^  %q_view = buffer\.view %q\[%zero\] : buffer -> view<\[%tokens\]x(\d+)x(\d+)xf32>\n", k, flags=re.M)
    QH, D = m.group(1), m.group(2)
    k = k.replace(m.group(0), f"  %qg_view = buffer.view %qg[%zero] : buffer -> view<[%tokens]x{QH}x2x{D}xf32>\n"
                              f"  %gate_view = buffer.view %gate[%zero] : buffer -> view<[%tokens]x{QH}x{D}xf32>\n" + m.group(0), 1)
    k, n_ld = re.subn(r"view\.load %q_view\[%token, (%\w+), (%\w+)\] : view<\[%tokens\]x" + QH + "x" + D + r"xf32> -> f32",
                      rf"view.load %qg_view[%token, \1, 0, \2] : view<[%tokens]x{QH}x2x{D}xf32> -> f32", k)
    k, n_st = re.subn(r"^( *)view\.store (%r\d+), %q_view\[%token, (%\w+), (%\w+)\] : f32, view<\[%tokens\]x" + QH + "x" + D + r"xf32>\n",
                      lambda s: (s.group(0) + f"{s.group(1)}{s.group(2)}_gate = view.load %qg_view[%token, {s.group(3)}, 1, {s.group(4)}] : view<[%tokens]x{QH}x2x{D}xf32> -> f32\n"
                                 f"{s.group(1)}view.store {s.group(2)}_gate, %gate_view[%token, {s.group(3)}, {s.group(4)}] : f32, view<[%tokens]x{QH}x{D}xf32>\n"), k, flags=re.M)
    assert n_ld > 0 and n_ld == n_st, (n_ld, n_st)
    text = text[:b] + "\n" + k + text[b:]
    lines, out, held, n = text.split("\n"), [], None, 0
    for ln in lines:
        if ln.strip() == SPLIT:
            # a split in the else branch of `scf.if %c { <the GEMM epochs' split> } else { ... }`: only those epochs fold;
            # an unconditional one (every epoch's q|gate is in qg): all of them
            ind = len(ln) - len(ln.lstrip())
            cond = "" if ind == 2 else _else_cond(out, ind - 2)
            held = (ln, cond)
            continue
        if held is not None and "kernel.launch @g_qk_rope_store[" in ln:
            if held[1] is not None and re.search(r"@g_qk_rope_store\[%t\]\(%t, %layer_\d+, %rope_\d+, %context, %pool, %q, ", ln):
                qg = ln.replace("@g_qk_rope_store[", "@g_qk_rope_store_qg[", 1).replace("%context, %pool, %q, ", "%context, %pool, %qg, %q, %gate, ", 1)
                qg = qg.replace("index, index, i32, index, index, buffer, buffer, buffer,", "index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer,", 1)
                # the other epochs keep the plain launch: their q / gate come from the GEMM-epoch split or a GEMM epilogue
                # (QG_SPLIT's whole 256-row epochs store q and gate, not qg)
                i = ln[:len(ln) - len(ln.lstrip())]
                ln = f"{i}scf.if {held[1]} {{\n  {ln}\n{i}}} else {{\n  {qg}\n{i}}}" if held[1] else qg
                n += 1
                held = None
            else:
                out.append(held[0])
                held = None
        out.append(ln)
    assert held is None
    return "\n".join(out), n
