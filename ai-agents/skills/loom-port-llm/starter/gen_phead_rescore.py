"""draft.propose.rescore (PROPOSE_RESCORE=C, default 0 = off): MTP proposals from a Q4_0 screen plus an exact Q6_K re-score.

With PROPOSE_HEAD_ROWS=N over a Q6_K head, each proposal round reads N rows of the head in one format. PROPOSE_HEAD=q6_k keeps
them Q6_K (exact against the target's head, 1680 B per 2048-wide row); the Q4_0 copy (PROPOSE_HEAD=q4_0, 1152 B per row) is
31 % fewer bytes but its re-rounded argmax differs from the Q6_K one often enough to cost acceptance. With PROPOSE_RESCORE=C
(and PROPOSE_HEAD=q4_0) a round reads the Q4_0 copy as a screen and re-scores only its best rows in Q6_K:

1. g_head_mv*_q8_p40 (unchanged): per 128-row chunk the Q4_0 (max, argmax) partial.
2. g_head_pick_p: per span the C chunks with the largest screen maxima (ties to the lower chunk).
3. g_head_mv_q8_pq6g: grid (spans, C x S); workgroup (span, c, s) recomputes rows [s R, s R + R) (R = 128 / S) of chunk c from
   the target's own Q6_K head (`output.weight` of the model root, subset rows mapped back to head rows) with the arithmetic of
   g_head_mv_q8_pq6, and writes their (max, lowest argmax) partial.
4. g_head_select_pg: g_head_select_p over the C x S re-scored partials (largest value, ties to the lower row, row -> token id).

The C chunks hold the C best screen rows, so whenever the Q6_K argmax is among them the proposal is the PROPOSE_HEAD=q6_k
proposal, bit for bit (same row arithmetic, same tie rule). Proposals only steer verification: the output never changes.
Device memory: the Q4_0 copy replaces the Q6_K copy (N = 65536 + 276 rows: 75.8 MB instead of 110.6 MB).
"""
import os
import re

S_SPLIT = 8   # sub-chunks per re-scored chunk: 16 rows per workgroup keeps the few re-score workgroups short


def rescore_chunks():
    """C, the number of screened chunks re-scored per span (0: off)."""
    return int(os.environ.get("PROPOSE_RESCORE", "0") or 0)


def pick_kernel(chunks, C):
    rounds = []
    for c in range(C):
        rounds.append(f"""  %lb{c}_a = scalar.cmpf ogt, %v1_{c}, %v0_{c} : f32
  %lv{c}_a = scf.select %lb{c}_a, %v1_{c}, %v0_{c} : f32
  %li{c}_a = scf.select %lb{c}_a, %i1_32, %i0_32 : i32
  %lb{c}_b = scalar.cmpf ogt, %v2_{c}, %lv{c}_a : f32
  %lv{c} = scf.select %lb{c}_b, %v2_{c}, %lv{c}_a : f32
  %li{c} = scf.select %lb{c}_b, %i2_32, %li{c}_a : i32
  %best{c} = kernel.workgroup.reduce<maxnumf> %lv{c} : f32
  %isb{c} = scalar.cmpf oeq, %lv{c}, %best{c} : f32
  %cnd{c} = scf.select %isb{c}, %li{c}, %big : i32
  %win{c} = kernel.workgroup.reduce<minsi> %cnd{c} : i32
  scf.if %first {{
    view.store %win{c}, %cview[%span, {c}] : i32, view<[%spans]x{C}xi32>
  }}
  %t0_{c} = scalar.cmpi eq, %i0_32, %win{c} : i32
  %v0_{c + 1} = scf.select %t0_{c}, %neg_inf, %v0_{c} : f32
  %t1_{c} = scalar.cmpi eq, %i1_32, %win{c} : i32
  %v1_{c + 1} = scf.select %t1_{c}, %neg_inf, %v1_{c} : f32
  %t2_{c} = scalar.cmpi eq, %i2_32, %win{c} : i32
  %v2_{c + 1} = scf.select %t2_{c}, %neg_inf, %v2_{c} : f32""")
    rounds = "\n".join(rounds)
    last = chunks - 1
    return f"""
// draft.propose.rescore (gen_phead_rescore.py): per span the {C} chunks of the Q4_0 screen with the largest maxima, ties to the
// lower chunk (three chunks per lane, {C} workgroup max / min-index reductions).
kernel.def export("g_head_pick_p") @g_head_pick_p(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%spans_arg: index, %metadata: buffer, %partials: buffer, %cand: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c256i = index.constant 256 : index
  %c512i = index.constant 512 : index
  %clast = index.constant {last} : index
  %neg_inf = scalar.constant -3.0e38 : f32
  %big = scalar.constant 2147483647 : i32
  %first = index.cmp eq, %lane, %c0 : index
  %pview = buffer.view %partials[%zero] : buffer -> view<[%spans]x{chunks}x2xi32>
  %cview = buffer.view %cand[%zero] : buffer -> view<[%spans]x{C}xi32>
  %i1_raw = index.add %lane, %c256i : index
  %i2_raw = index.add %lane, %c512i : index
  %ok1 = index.cmp ule, %i1_raw, %clast : index
  %ok2 = index.cmp ule, %i2_raw, %clast : index
  %i0b = index.min %lane, %clast : index
  %i1c = index.min %i1_raw, %clast : index
  %i2c = index.min %i2_raw, %clast : index
  %i0 = index.assume %i0b [range(%i0b, 0, {last})] : index
  %i1 = index.assume %i1c [range(%i1c, 0, {last})] : index
  %i2 = index.assume %i2c [range(%i2c, 0, {last})] : index
  %i0_32 = index.cast %i0 : index to i32
  %i1_32 = index.cast %i1 : index to i32
  %i2_32 = index.cast %i2 : index to i32
  %b0 = view.load %pview[%span, %i0, %c0] : view<[%spans]x{chunks}x2xi32> -> i32
  %b1 = view.load %pview[%span, %i1, %c0] : view<[%spans]x{chunks}x2xi32> -> i32
  %b2 = view.load %pview[%span, %i2, %c0] : view<[%spans]x{chunks}x2xi32> -> i32
  %f0 = scalar.bitcast %b0 : i32 to f32
  %f1 = scalar.bitcast %b1 : i32 to f32
  %f2 = scalar.bitcast %b2 : i32 to f32
  %ok0 = index.cmp ule, %lane, %clast : index
  %v0_0 = scf.select %ok0, %f0, %neg_inf : f32
  %v1_0 = scf.select %ok1, %f1, %neg_inf : f32
  %v2_0 = scf.select %ok2, %f2, %neg_inf : f32
{rounds}
  kernel.return
}}
"""


def gathered(pq6, C, S, rows, split, shift):
    """g_head_mv_q8_pq6g from the generated g_head_mv_q8_pq6 (one span per workgroup): workgroup y = c S + s re-scores rows
    [s R, s R + R) of chunk cand[span][c] from the full Q6_K head; partials [spans] x (C S) x 2; no logit row."""
    R = 128 // S
    t = pq6.replace('export("g_head_mv_q8_pq6") @g_head_mv_q8_pq6', 'export("g_head_mv_q8_pq6g") @g_head_mv_q8_pq6g')
    m = re.search(r"%chunks = index\.constant (\d+) : index", t)
    chunks = int(m.group(1))
    reps = [
        (f"%chunks = index.constant {chunks} : index", f"%chunks = index.constant {C * S} : index"),
        ("%partials: buffer, %logits: buffer) {", "%cand: buffer, %partials: buffer) {"),
        (f"  %chunk_id = kernel.workgroup.id<y> : index\n  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {chunks - 1})] : index\n"
         "  %sgroup = kernel.workgroup.id<x> : index\n",
         f"""  %gy_id = kernel.workgroup.id<y> : index
  %gy = index.assume %gy_id [range(%gy_id, 0, {C * S - 1})] : index
  %sgroup = kernel.workgroup.id<x> : index
  %rs_zero = index.constant 0 : offset
  %rs_S = index.constant {S} : index
  %gc_raw = index.div %gy, %rs_S : index
  %gc = index.assume %gc_raw [range(%gc_raw, 0, {C - 1})] : index
  %gs = index.rem %gy, %rs_S : index
  %rs_sg = index.assume %sgroup [lt(%sgroup, %spans)] : index
  %cand_view = buffer.view %cand[%rs_zero] : buffer -> view<[%spans]x{C}xi32>
  %ch32 = view.load %cand_view[%rs_sg, %gc] : view<[%spans]x{C}xi32> -> i32
  %rs_c0 = scalar.constant 0 : i32
  %rs_cl = scalar.constant {chunks - 1} : i32
  %ch_lo = scalar.maxsi %ch32, %rs_c0 : i32
  %ch_hi = scalar.minsi %ch_lo, %rs_cl : i32
  %ch_b = scalar.assume %ch_hi [range(%ch_hi, 0, {chunks - 1})] : i32
  %chunk = index.cast %ch_b : i32 to index
"""),
        ("  %first_row = index.mul %chunk, %rows : index\n",
         f"  %first_row0 = index.mul %chunk, %rows : index\n  %rs_R = index.constant {R} : index\n"
         "  %rs_off = index.mul %gs, %rs_R : index\n  %first_row = index.add %first_row0, %rs_off : index\n"),
        ("  %rbk = index.constant 128 : index\n", f"  %rbk = index.constant {R} : index\n"),
        ("    %ro = index.scale %row_c, %row_bytes : index, offset -> offset\n",
         f"""    %rs_split = index.constant {split} : index
    %rs_shift = index.constant {shift} : index
    %rs_tail = index.cmp uge, %row_c, %rs_split : index
    %rs_moved = index.add %row_c, %rs_shift : index
    %row_m = scf.select %rs_tail, %rs_moved, %row_c : index
    %ro = index.scale %row_m, %row_bytes : index, offset -> offset
"""),
        (f"view<[%spans]x{chunks}x2xi32>", f"view<[%spans]x{C * S}x2xi32>"),
        ("[%ss, %chunk, %c0]", "[%ss, %gy, %c0]"),
        ("[%ss, %chunk, %c1]", "[%ss, %gy, %c1]"),
    ]
    for a, b in reps:
        assert a in t, f"gathered: {a[:60]!r} not in g_head_mv_q8_pq6"
        t = t.replace(a, b)
    # no logit row: drop the view and its store
    t, n1 = re.subn(r"  %logit_view = buffer\.view %logits\[%zero\] : buffer -> view<\[%spans\]x\d+xf32>\n", "", t)
    t, n2 = re.subn(r"      %lrow = index\.assume [^\n]*\n      %stored = [^\n]*\n      view\.store %stored, %logit_view[^\n]*\n", "", t)
    assert n1 == 1 and n2 == 1, (n1, n2)
    return t


def select_pg(select_p, chunks, CS):
    t = select_p.replace('export("g_head_select_p") @g_head_select_p', 'export("g_head_select_pg") @g_head_select_pg')
    for a, b in ((f"%chunks = index.constant {chunks} : index", f"%chunks = index.constant {CS} : index"),
                 (f"view<[%spans]x{chunks}x2xi32>", f"view<[%spans]x{CS}x2xi32>"),
                 (f"range(%c, 0, {chunks - 1})", f"range(%c, 0, {CS - 1})")):
        assert a in t, a
        t = t.replace(a, b)
    return t


def _kernel(text, name):
    m = re.search(r'(?ms)^kernel\.def export\("%s"\) .*?^  kernel\.return\n\}\n' % name, text)
    assert m, name
    return m.group(0)


def rewrite(program, kernels_text, pq6_text, C, rows, split, shift, head_bytes):
    """The MTP propose program: pick + re-score after the Q4_0 screen, g_head_select_pg instead of g_head_select_p. Returns
    (program, extra kernel text)."""
    S = S_SPLIT
    m = re.search(r"command\.def public @llm_mtp_propose\(\).*?\n\}\n", program, re.S)
    assert m, "PROPOSE_RESCORE: no MTP propose program"
    p = m.group(0)
    sel = re.search(r"(?m)^(\s*)kernel\.launch @g_head_select_p\[(%\w+)\]\((%\w+), (%\w+), (%\w+), (%\w+), (%\w+)\) : [^\n]*\n", p)
    assert sel and p.count("@g_head_select_p[") == 1, "PROPOSE_RESCORE: one g_head_select_p launch expected"
    ind, sp, a_sp, meta, part, logits, out = sel.groups()
    hq = re.search(r"kernel\.launch @g_head_mv_q8_p40\[%\w+\]\(%\w+, (%\w+), %\w+, (%\w+), ", p)
    assert hq, "PROPOSE_RESCORE: the proposals' head is not the Q4_0 copy (PROPOSE_HEAD=q4_0)"
    toks, hbuf = hq.groups()
    new = (f"{ind}%rs_cb = index.constant {4 * C} : offset\n"
           f"{ind}%rs_cs = index.scale {sp}, %rs_cb : index, offset -> offset\n"
           f"{ind}%rs_cand = buffer.alloca<global> align(256) %rs_cs : buffer\n"
           f"{ind}%rs_pb = index.constant {8 * C * S} : offset\n"
           f"{ind}%rs_ps = index.scale {sp}, %rs_pb : index, offset -> offset\n"
           f"{ind}%rs_part = buffer.alloca<global> align(256) %rs_ps : buffer\n"
           f"{ind}kernel.launch @g_head_pick_p[{sp}]({a_sp}, {meta}, {part}, %rs_cand) : [index](index, buffer, buffer, buffer)\n"
           f"{ind}kernel.launch @g_head_mv_q8_pq6g[{sp}]({a_sp}, {toks}, {meta}, {hbuf}, %rs_full, %rs_cand, %rs_part) : "
           f"[index](index, index, buffer, buffer, view<{head_bytes}xi8>, buffer, buffer)\n"
           f"{ind}kernel.launch @g_head_select_pg[{sp}]({a_sp}, {meta}, %rs_part, {logits}, {out}) : [index](index, buffer, buffer, buffer, buffer)\n")
    p2 = p[:sel.start()] + new + p[sel.end():]
    hp = re.search(r'(?m)^(\s*)%head = command\.parameter %w_phead, "([^"]+)" : view<\d+xi8>\n', p2)
    assert hp, "PROPOSE_RESCORE: no proposal-head parameter"
    p2 = p2[:hp.end()] + f'{hp.group(1)}%rs_full = command.parameter %w_rsh, "{hp.group(2)}" : view<{head_bytes}xi8>\n' + p2[hp.end():]
    assert p2.count("%w_phead: buffer, ") == 1, "PROPOSE_RESCORE: the propose program's head-copy root"
    p2 = p2.replace("%w_phead: buffer, ", "%w_phead: buffer, %w_rsh: buffer, ", 1)   # build_draft.root_sources: the head's own root
    program = program[:m.start()] + p2 + program[m.end():]
    chunks = (rows + 127) // 128
    extra = pick_kernel(chunks, C) + "\n" + gathered(_kernel(pq6_text, "g_head_mv_q8_pq6"), C, S, rows, split, shift) + "\n" \
        + select_pg(_kernel(kernels_text, "g_head_select_p"), chunks, C * S)
    return program, extra
