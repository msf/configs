"""Decode-front rewrites of the gated delta-net layers with one fused attn_qkv_gate projection (program text post-passes).

GDN_DEC_QZ (choice decode.gdn.qz_store): in matvec epochs (the `else` of the projection's `scf.if %mm`) the qkv | gate matvec stores
its first C output rows into %gq and the rest into %gz itself (g_mv_*_qz: g_store_row_qz picks the buffer per row), and the matching
`else` of the g_split_qkv_gate block launches nothing. Same values (a store target, no arithmetic).

GDN_AB_CONC (choice decode.gdn.ab_concurrent): the projection (with its split block), the alpha matvec and the beta matvec of a layer
run in one `command.concurrent` region, each in its own `command.serial`: the two small f32 matvecs overlap the projection instead of
queueing behind it. Same values (independent launches: they read %h / %h16q and write disjoint buffers).
"""
import os
import re


def _on(v):
    return v.strip().lower() not in ("", "0", "false", "no", "off")


def qz_on():
    return _on(os.environ.get("GDN_DEC_QZ", "0"))


def conc_on():
    return _on(os.environ.get("GDN_AB_CONC", "0"))


def _block(lines, i):
    """lines[i] opens a statement block (`... {`): (end index of its closing `}`, index of its depth-1 `} else {` or None)."""
    depth, els = 1, None
    for j in range(i + 1, len(lines)):
        s = lines[j].strip()
        if s == "}":
            depth -= 1
            if depth == 0:
                return j, els
        elif s.startswith("} else {"):
            if depth == 1 and els is None:
                els = j
        elif s.endswith("{"):
            depth += 1
    raise AssertionError(f"unclosed block at line {i}: {lines[i]}")


def _statements(lines, a, b):
    """Top-level statements of lines[a:b] as (start, end) inclusive line spans (blocks whole, other lines alone)."""
    out, i = [], a
    while i < b:
        if lines[i].rstrip().endswith("{") and lines[i].startswith("  ") and not lines[i].startswith("   "):
            e, _ = _block(lines, i)
            out.append((i, e))
            i = e + 1
        else:
            out.append((i, i))
            i += 1
    return out


_MV = re.compile(r"kernel\.launch @(?P<k>g_mv_\w+)\[%nCZ, %t\]\(%nCZ, %t, %zero_i32, (?P<x>%\w+), (?P<w>%wqkvz_\d+), %gqz\) : "
                 r"\[index, index\]\(index, index, i32, buffer, (?P<wt>view<\d+xi8>), buffer\)")


def _layers(lines, a, b):
    """Per GDN layer in lines[a:b]: (qkv, split, alpha, beta) statement spans."""
    st = _statements(lines, a, b)
    found = []
    for n, (s, e) in enumerate(st):
        txt = "\n".join(lines[s:e + 1])
        if s != e and "%wqkvz_" in txt and "%gqz)" in txt and "g_split_qkv_gate" not in txt:
            sp, al, be = st[n + 1], st[n + 2], st[n + 3]
            t_sp = "\n".join(lines[sp[0]:sp[1] + 1])
            t_al = "\n".join(lines[al[0]:al[1] + 1])
            t_be = "\n".join(lines[be[0]:be[1] + 1])
            assert "g_split_qkv_gate" in t_sp and "%walpha_" in t_al and "%wbeta_" in t_be, (lines[s], lines[sp[0]], lines[al[0]], lines[be[0]])
            assert lines[s].strip() == "scf.if %mm {" and lines[sp[0]].strip() == "scf.if %mm {", (lines[s], lines[sp[0]])
            found.append(((s, e), sp, al, be))
    return found


def _commands(lines):
    starts = [i for i, ln in enumerate(lines) if ln.startswith("command.def ")]
    for k, a in enumerate(starts):
        b = next((j for j in range(a + 1, len(lines)) if lines[j] == "}"), len(lines))
        yield a + 1, b


def rewrite(text):
    """Apply the enabled rewrites. Returns (text, layers, qz kernels made)."""
    text = conv_fuse_programs(text)
    if not (qz_on() or conc_on()):
        return text, 0, []
    lines = text.split("\n")
    edits = []   # (start, end, new lines)
    used = set()
    n = 0
    for a, b in _commands(lines):
        for (qs, qe), (ss, se), (as_, ae), (bs, be) in _layers(lines, a, b):
            n += 1
            qkv, split = lines[qs:qe + 1], lines[ss:se + 1]
            if qz_on():
                _, qel = _block(lines, qs)
                for j in range(qel - qs + 1, len(qkv)):
                    m = _MV.search(qkv[j])
                    if m:
                        used.add(m.group("k"))
                        qkv[j] = qkv[j][:m.start()] + (f"kernel.launch @{m.group('k')}_qz[%nCZ, %t](%nCZ, %t, %zero_i32, {m.group('x')}, "
                                                       f"{m.group('w')}, %gq, %gz) : [index, index](index, index, i32, buffer, {m.group('wt')}, buffer, buffer)") + qkv[j][m.end():]
                assert all("%gqz)" not in ln for ln in qkv[qel - qs:]), "decode.gdn.qz_store: a matvec-epoch launch still writes %gqz"
                _, sel = _block(lines, ss)
                assert sel is not None, "decode.gdn.qz_store: the split block has no matvec-epoch branch"
                split = split[:sel - ss + 1] + [split[-1]]
            if conc_on():
                body = qkv + split
                new = ["  command.concurrent {", "  command.serial {"] + body + ["  }", "  command.serial {"] + lines[as_:ae + 1] + \
                      ["  }", "  command.serial {"] + lines[bs:be + 1] + ["  }", "  }"]
                assert ss == qe + 1 and as_ == se + 1 and bs == ae + 1
                edits.append((qs, be, new))
            else:
                edits.append((qs, se, qkv + split))
    for s, e, new in sorted(edits, reverse=True):
        lines[s:e + 1] = new
    text = "\n".join(lines)
    if used:
        text = _add_qz_kernels(text, sorted(used))
    return text, n, sorted(used)


STORE_QZ = """func.def inline @g_store_row_qz(%y: buffer, %y2: buffer, %tokens: index, %token: index, %row: index, %value: f32) {
  %zero = index.constant 0 : offset
  %qz_c = index.constant {C} : index
  %bounded_token = index.assume %token [lt(%token, %tokens)] : index
  %is_z = index.cmp uge, %row, %qz_c : index
  scf.if %is_z {
    %z_raw = index.sub %row, %qz_c : index
    %z_row = index.assume %z_raw [range(%z_raw, 0, {Zm})] : index
    %z_view = buffer.view %y2[%zero] : buffer -> view<[%tokens]x{Z}xf32>
    view.store %value, %z_view[%bounded_token, %z_row] : f32, view<[%tokens]x{Z}xf32>
  } else {
    %q_row = index.assume %row [range(%row, 0, {Cm})] : index
    %q_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{C}xf32>
    view.store %value, %q_view[%bounded_token, %q_row] : f32, view<[%tokens]x{C}xf32>
  }
  func.return
}
"""


def _add_qz_kernels(text, names):
    m = re.search(r"%q_v = buffer\.view %gq\[%zero\] : buffer -> view<\[%tokens\]x(\d+)xf32>\n *%z_v = buffer\.view %gz\[%zero\] : buffer -> view<\[%tokens\]x(\d+)xf32>", text)
    assert m, "decode.gdn.qz_store: g_split_qkv_gate's widths not found"
    C, Z = int(m.group(1)), int(m.group(2))
    defs = [STORE_QZ.replace("{Cm}", str(C - 1)).replace("{Zm}", str(Z - 1)).replace("{C}", str(C)).replace("{Z}", str(Z))]
    for k in names:
        km = re.search(r'(?ms)^kernel\.def export\("%s"\) .*?(?=^(?:kernel\.def|func\.def|command\.def|template\.|global\.)|\Z)' % re.escape(k), text)
        assert km, k
        src = km.group(0)
        new = src.replace(f'export("{k}") @{k}(', f'export("{k}_qz") @{k}_qz(')
        assert new.count("%y: buffer) {") == 1, k
        new = new.replace("%y: buffer) {", "%y: buffer, %y2: buffer) {")
        call = re.compile(r"func\.call @g_store_row\(%y, %tokens, %n, (%\w+), (%\w+), (%\w+), %accumulate\) : \(buffer, index, index, index, index, f32, i32\)")
        assert len(call.findall(new)) >= 1 and "@g_store_row(" not in call.sub("", new), k
        new = call.sub(r"func.call @g_store_row_qz(%y, %y2, %tokens, \1, \2, \3) : (buffer, buffer, index, index, index, f32)", new)
        defs.append(new.rstrip("\n") + "\n")
    first = text.index("command.def ")
    first = text.rfind("\n", 0, first) + 1
    return text[:first] + "\n".join(defs) + "\n" + text[first:]


_REC = re.compile(r"^  kernel\.launch @(?P<k>g_gdn_recurrence(?:_rec)?)\[%spans\]\(%t, %spans, (?P<l>%layer_\d+), %metadata, %origins, %arena, %gs, %ginv, "
                  r"(?P<rest>[^)]*)\) : \[index\]\((?P<ty>[^)]*)\)$")
_CONVW = re.compile(r"@g_gdn_conv(?:_bank)?\[%t\]\(%t, %spans, (%layer_\d+), %metadata, %info, %origins, %arena, %gq, (%conv_\d+), %gs(?:, (%\w+), (%\w+))?\) : "
                    r"\[index\]\(index, index, index, buffer, buffer, buffer, buffer, buffer, (view<\d+xf32>), buffer")


def conv_fuse_programs(text):
    """decode.gdn.conv_fuse (gen_gdn.conv_fuse): in every program, each short-span recurrence launch reading %gs together with the conv
    (+ commit, + GEMM-epoch norms) before it becomes `scf.if %cvf { <recurrence>_cv ; commit } else { <the old statements> }`,
    %cvf = (t <= CV_LMAX)."""
    from gen_gdn import CV_LMAX
    if 'export("g_gdn_recurrence_cv")' not in text and 'export("g_gdn_recurrence_rec_cv")' not in text:
        return text
    lines = text.split("\n")
    edits, defs, n = [], [], 0
    for a, b in _commands(lines):
        st = _statements(lines, a, b)
        hit = False
        for i, (s, e) in enumerate(st):
            m = _REC.match(lines[s]) if s == e else None
            if not m or f'export("{m.group("k")}_cv")' not in text:
                continue
            j = i - 1
            while j >= 0 and not _CONVW.search("\n".join(lines[st[j][0]:st[j][1] + 1])):
                j -= 1
            assert j >= i - 3, ("decode.gdn.conv_fuse: no conv before", lines[s])
            seq = st[j:i + 1]
            ctext = "\n".join(lines[seq[0][0]:seq[0][1] + 1])
            cm = [c for c in _CONVW.finditer(ctext)]
            assert cm and all(c.group(1) == m.group("l") for c in cm), lines[s]
            c = cm[-1]   # the matvec-epoch conv (the else branch of a GEMM-epoch block)
            commits = [lines[x[0]] for x in seq[1:-1] if x[0] == x[1] and "@g_gdn_conv_commit[" in lines[x[0]]]
            assert len(commits) == 1, lines[s]
            ty = m.group("ty").split(", ")
            assert ty[6] == "buffer" and len(ty) >= 13, ty
            ty = ty[:6] + ["buffer", c.group(5)] + ty[7:]
            extra, extra_t = "", ""
            if m.group("k").endswith("_rec"):
                assert c.group(3), lines[s]
                extra, extra_t = f", {c.group(3)}, {c.group(4)}", ", buffer, buffer"
            fused = (f"    kernel.launch @{m.group('k')}_cv[%spans](%t, %spans, {m.group('l')}, %metadata, %origins, %arena, %gq, {c.group(2)}, %ginv, "
                     f"{m.group('rest')}{extra}) : [index]({', '.join(ty)}{extra_t})")
            old = lines[seq[0][0]:seq[-1][1] + 1]
            new = ["  scf.if %cvf {", fused, "  " + commits[0], "  } else {"] + ["  " + l for l in old] + ["  }"]
            edits.append((seq[0][0], seq[-1][1], new))
            hit = True
            n += 1
        if hit:
            g = next((k for k in range(a, b) if lines[k].startswith("  %gemm = ")), None)
            assert g is not None, lines[a - 1][:80]
            defs.append((g, [f"  %cvf_lim = index.constant {CV_LMAX} : index", "  %cvf = index.cmp ule, %t, %cvf_lim : index"]))
    for s, e, new in sorted(edits + [(g, g - 1, d) for g, d in defs], key=lambda x: x[0], reverse=True):
        if e < s:   # insertion after line s
            lines[s + 1:s + 1] = new
        else:
            lines[s:e + 1] = new
    print("gdn conv-fused recurrence launches:", n)
    return "\n".join(lines)
