"""Paged V^T KV arenas: programs whose KV store writes every 16-position page of V transposed.

This kit stores V position-major (a position's KV heads x head_dim values, like K). The published SDK 0.3.0 Strix program of
unsloth-Qwen3.5-35B-A3B-loom comes from an optimization kit outside this repository: its g_qk_rope_store(_qg) writes each
page's V as V^T (`view<KVHxDx16xf16>`: head, dim, position in the page) for its decode split-K and flash kernels, but its
16-split prefill fallback g16_attention_split_listed (the decode and verify tokens that share an epoch of 64 or more
tokens with a prefill) still reads V position-major, so those tokens attend over scrambled values.

  vt_pages.py PROGRAM.loom [OUT.loom]     report (and with OUT, write) the program with that kernel reading V^T

is_vt(text): the program stores V^T pages. fix_listed(text): the program with every position-major V read of the listed
split kernel replaced by the same values from the V^T page (one 16-key page per loop iteration: 8 dims x 16 keys per
lane, loaded once per page); unchanged when the program does not store V^T or the kernel already reads it.
"""
import re
import sys

STORE = re.compile(r"%v_cache = buffer\.view %arena\[%v_offset\] : buffer -> view<(\d+)x(\d+)x16xf16>")
LISTED = "g16_attention_split_listed"


def is_vt(text):
    """(KV heads, head_dim) of the V^T page a program's KV store writes, or None (position-major V)."""
    m = STORE.search(text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _kernel_span(text, name):
    a = re.search(rf'(?m)^kernel\.def\b[^\n]*export\("{re.escape(name)}"\)', text)
    if not a:
        return None
    b = re.search(r"(?m)^  kernel\.return\n\}\n", text[a.start():])
    return a.start(), a.start() + b.end()


def fix_listed(text):
    """TEXT with the listed split kernel's V loads taken from the V^T pages; TEXT itself when nothing needs it."""
    vt = is_vt(text)
    span = _kernel_span(text, LISTED)
    if not vt or not span:
        return text
    kvh, d = vt
    k = text[span[0]:span[1]]
    lanes = 32
    per = d // lanes                                    # dims a lane holds (view<KVHx32xPER>)
    pm = f"view<{kvh}x{lanes}x{per}xf16>"
    loads = list(re.finditer(
        rf"(?m)^(?P<ind> +)%vo(?P<i>\d+) = index\.add %ko(?P=i), %plane_stride : offset\n"
        rf" +%vc(?P=i) = buffer\.view %arena\[%vo(?P=i)\] : buffer -> {re.escape(pm)}\n"
        rf" +%vh(?P=i) = vector\.load %vc(?P=i)\[%kv_head, %lane, %c0\] : {re.escape(pm)} -> vector<{per}xf16>\n", k))
    if not loads:
        return text                                     # no position-major V read left
    keys = sorted(int(m.group("i")) for m in loads)
    step = re.search(r"%cU = index\.constant (\d+) : index", k)
    head = re.search(r"(?m)^(?P<ind> +)%kb_off = func\.call @g_kv_offset\(%origins, %row, %j, [^\n]*\n", k)
    assert step and int(step.group(1)) == 16 and keys == list(range(16)) and head, \
        "the listed kernel reads one 16-key page per iteration from a page-aligned %j"
    assert all(re.search(rf"%c{i}u = index\.constant {i} : index", k) for i in range(16)) and per <= 16
    ind = head.group("ind")
    vtt = f"view<{kvh}x{d}x16xf16>"
    pre = (f"{ind}// V^T page of keys j .. j + 15 (the store's layout): dims lane*{per} .. +{per - 1} of every key, one load per dim\n"
           f"{ind}%vtl_base = index.add %kb_off, %plane_stride : offset\n"
           f"{ind}%vtl_page = buffer.view %arena[%vtl_base] : buffer -> {vtt}\n"
           f"{ind}%vtl_d0v = index.mul %lane, %c{per}u : index\n")
    for e in range(per):
        src = "%vtl_d0v" if e == 0 else f"%vtl_d{e}a"
        if e:
            pre += f"{ind}%vtl_d{e}a = index.add %vtl_d0v, %c{e}u : index\n"
        pre += (f"{ind}%vtl_d{e} = index.assume {src} [range({src}, 0, {d - 1})] : index\n"
                f"{ind}%vtl_r{e} = vector.load %vtl_page[%kv_head, %vtl_d{e}, %c0] : {vtt} -> vector<16xf16>\n")
    k = k[:head.end()] + pre + k[head.end():]

    def sub(m):
        i, ind2 = int(m.group("i")), m.group("ind")
        xs = [f"%vtl_x{i}_{e}" for e in range(per)]
        out = "".join(f"{ind2}{x} = vector.extract %vtl_r{e}[%c{i}u] : vector<16xf16> -> f16\n" for e, x in enumerate(xs))
        return out + f"{ind2}%vh{i} = vector.from_elements {', '.join(xs)} : vector<{per}xf16>\n"
    k = re.sub(
        rf"(?m)^(?P<ind> +)%vo(?P<i>\d+) = index\.add %ko(?P=i), %plane_stride : offset\n"
        rf" +%vc(?P=i) = buffer\.view %arena\[%vo(?P=i)\] : buffer -> {re.escape(pm)}\n"
        rf" +%vh(?P=i) = vector\.load %vc(?P=i)\[%kv_head, %lane, %c0\] : {re.escape(pm)} -> vector<{per}xf16>\n", sub, k)
    return text[:span[0]] + k + text[span[1]:]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = open(sys.argv[1], encoding="utf-8").read()
    new = fix_listed(src)
    print(f"V^T pages: {is_vt(src)}; {LISTED}: {'patched' if new != src else 'unchanged'}")
    if len(sys.argv) > 2:
        open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(new)
