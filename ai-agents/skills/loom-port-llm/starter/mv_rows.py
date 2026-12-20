"""Rows per workgroup (R) of the decode matrix-vector kernels, shared by gen_llm.py (which emits the
variants) and make_kernel_tests.py (which must test the variant the model launches: a disagreement
silently SKIPs the case in run_kernel_tests.sh).

Catalog lever: halve R while the grid is under-filled. Env: MV_ADAPT=0 (always R=16), MV_WG1 / MV_WG_LONG
(1-token workgroup targets; K >= 8192 uses MV_WG_LONG), MV_WG4 (a separate 4-token target).
The 1- and 4-token variants of a projection use the same R unless MV_WG4 is set: R changes the summation
order, so different R makes a request's output depend on whether it was decoded alone or batched
(consistency.py fails). MV_WG4 opts into that anyway (more c4 throughput: record it in the report).
"""
import os
import re

ADAPT = os.environ.get("MV_ADAPT", "1") not in ("", "0")
WG1 = int(os.environ.get("MV_WG1", "4096")); WG4 = int(os.environ.get("MV_WG4", "128"))
WG_LONG = int(os.environ.get("MV_WG_LONG", "640"))
SAME_R = "MV_WG4" not in os.environ


def pick_r(n, K, TG):
    if not ADAPT or n is None:
        return 16
    if SAME_R:
        TG = 1
    target = (WG_LONG if K >= 8192 else WG1) if TG == 1 else WG4
    R = 16
    while R > 1 and n // R < target and n % (R // 2) == 0:
        R //= 2
    return R


def iq_r(n, K, TG, sw=False):
    """Rows per workgroup of the int8-activation (ACT_Q8) matvecs. A row's arithmetic does not depend on R (explicit
    ops, explicit butterfly), so R is free per variant without changing any result:
    - 8+ tokens: 16 rows (fewer activation reloads; Qwen3.8-27B 17408x5120 t16: 395 -> 368 us).
    - 16 tokens, gate/up (swiglu) or K >= 8192: 32 rows. Each workgroup loads its 16 tokens' int8 activations for the
      whole K once; 32 rows halve that per weight row. Muse-Glimmer t16 (interleaved): gate/up 6656x19968 -5.5 %
      (with BFLY_PERM), down 19968x6656 -3.7 %; K = 4096 / 6656 single-weight projections measured flat or +4 %.
      MV_Q8_R32=0 turns it off.
    - Pair kernels (sw == 2: attention q + gate, k + v in one launch): 16 rows, halved (down to 4) while fewer than
      32 row groups would remain. Muse-Glimmer t16 (interleaved, vs two single launches): q + gate 6656x4096
      R16 -9 % (R32 -1 %), k + v 6656x256 R8 -36 % (R16 -16 %, R32 +52 %)."""
    R = pick_r(n, K, TG)
    if TG >= 8 and n and n % 16 == 0 and os.environ.get("MV_Q8_R16", "1") == "1":
        R = 16
    if sw == 2 and n:
        R = 16
        while R > 4 and n // R < 32 and n % (R // 2) == 0:
            R //= 2
        return R
    waves = (K // 32 + 31) // 32
    lds = waves * 32 * TG * (2 if sw else 1) * 4   # the workgroup's F32 partials (waves x R x TG per weight)
    if (TG >= 16 and n and n % 32 == 0 and (sw or K >= 8192) and K // 32 <= 1024 and lds <= 48 * 1024
            and os.environ.get("MV_Q8_R32", "1") == "1"):
        R = 32
    # MV_Q8_MANY_WG=N (choice decode.mv.many_wg, default 0 = off): an 8+-token int8 matvec halves R while it would launch
    # fewer than N workgroups, down to 4 rows at K >= 8192 (each workgroup reloads the tokens' K-long activations) and 1
    # below. The 8/16-row verify launches of small projections (the shared expert's 512 rows, the hyper-connection mixers'
    # 256) otherwise run 8-32 workgroups on 40 CUs. Same results (R is free, see above). Qwen4-35B-A3B 16-row verify:
    # shared gate/up 512x2048 R32 55.0 -> R2 16.8 us, hyper-connection 256x8192 R32 38.9 -> R4 18.6 (R1 22.8).
    # MV_Q8_SHORT_K_R=R (choice decode.mv.q8_short_k_rows, default 0 = off): 4-token int8 matvecs over short rows (K <= 256,
    # the hyper-connection up projections) take R rows per workgroup. Same results (R is free, see above). Qwen4-35B-A3B
    # 8192x256 t4, cold weights, Strix Halo 123 W: R2 15.0-15.4 us, R4 14.6-14.8, R8 12.8-13.3, R16 14.6-14.8.
    short = int(os.environ.get("MV_Q8_SHORT_K_R", "0") or 0)
    if short and TG == 4 and K <= 256 and n and n % short == 0 and sw != 2:
        R = short
    many = int(os.environ.get("MV_Q8_MANY_WG", "0") or 0)
    if many and TG >= 8 and n and sw != 2:
        floor = 4 if K >= 8192 else 1
        while R > floor and n // R < many and n % (R // 2) == 0:
            R //= 2
    return R


def flash2_deep_from(cfg):
    """First key position at which gen_flash2.py's prefill attention runs two 16-token tiles per workgroup (pairs of
    uniform tiles of one row) for 2 < G < 16 query heads per KV head at head_dim <= 128 (one tile by default there);
    0 = never. Shared with make_kernel_tests.py (which tests both kernels the program launches). Each staged K/V tile
    then serves twice the queries: deep prefill is bandwidth-bound on the KV cache (Qwen3-4B, G = 4, a 131k prompt:
    2152 s with one tile, 530 s with two; 64k: 320 vs 136 s; 32k: 41 vs 38 s), while shallower tiles keep one (16k:
    11.3 vs 11.9 s; two lost 3-16 % at 1k-32k prompts at G = 3 / 4). Dispatch vs one tile, needle TTFT: G = 5 at 36k
    92 vs 150 s, G = 7 at 32k / 64k 141 / 413 vs 213 / 1111 s, G = 8 at 64k 138 vs 183 s.
    The depth follows head_dim, not G or the KV head count: at head_dim 128 two tiles win at 32k wherever measured
    (Llama-3.2-3B G = 3 +3 %, Qwen3-4B G = 4 +7 %, Qwen2.5-1.5B G = 6 with 2 KV heads +3 %), while at head_dim 64
    (Qwen2.5-0.5B, G = 7, 2 KV heads) two tiles from 16384 lost 10 % of 32k prefill (7.4k vs 8.2k tok/s) and from
    32768 lost nothing: a key row is half the bytes, so the bandwidth-bound crossover is twice as deep.
    FLASH2_TS_DEPTH overrides (0: off); FLASH2_TS forces one kernel."""
    v = os.environ.get("FLASH2_TS_DEPTH")
    if v:
        return int(v)
    G = cfg["heads"] // cfg["kv_heads"]
    deep = cfg["head_dim"] <= 128 and 2 < G < 16 and not cfg.get("attn_sinks") and not os.environ.get("FLASH2_TS")
    return (16384 if cfg["head_dim"] == 128 else 32768) if deep else 0


# ---- MV_CAT (choice decode.mv.cat): row-concatenated matvec launches
# a layer's decode matrix-vector launches that read the same input with the same kernel (the gated
# delta-net in_proj qkv | z | alpha | beta, attention q | k | v) become ONE launch of a row-concatenated twin of that kernel.
#
# The twin (`<kernel>_c<n0>_<n1>_...`) has one weight and one output buffer per projection; workgroup row group g runs projection p's
# rows when g lies in p's range, with the original kernel's body (same loads, same reduction order, same row rounding), so every
# output value is bit-identical to the separate launches. Only the 1-token (`_r<R>`) and the 2..63-token (`_t4_r<R>`) launches are
# merged; GEMM epochs keep their launches. A merged launch sits at the first member's place: the members only read the layer input.

CAT_LAUNCH = re.compile(r"^(?P<ind> *)kernel\.launch @(?P<k>g_mv_\w+?_(?:t4_)?r\d+)\[(?P<n>%\w+), %t\]\((?P=n), %t, %zero_i32, "
                        r"(?P<x>%\w+), (?P<w>%\w+), (?P<y>%\w+)\) : \[index, index\]\(index, index, i32, buffer, "
                        r"(?P<wt>view<\d+xi8>), buffer\)$", re.M)


def _cat_consts(cmd):
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^ *(%\w+) = index\.constant (\d+) : index$", cmd, re.M)}


def _cat_kernel_text(text, name):
    a = text.index(f'kernel.def export("{name}") @{name}(')
    b = text.index("  kernel.return\n}\n", a) + len("  kernel.return\n}\n")
    return text[a:b]


def cat_kernel(base, name, ns):
    """The row-concatenated twin of kernel text `base` (one weight %w and one output %y) for projections of ns rows."""
    head_end = base.index("} launch(")
    head = base[:head_end].replace(f'"{base.split(chr(34))[1]}"', f'"{name}"', 1)
    head = re.sub(r"@\w+\(%n: index", f"@{name}(%n: index", head, count=1)
    sig_end = base.index(") {\n", head_end) + len(") {\n")
    sig = base[head_end:sig_end]
    assert sig.endswith("%x: buffer, %w: buffer, %y: buffer) {\n"), sig
    k = len(ns)
    sig = sig.replace("%w: buffer, %y: buffer", ", ".join(f"%w{i}: buffer" for i in range(k)) + ", " + ", ".join(f"%y{i}: buffer" for i in range(k)))
    body = base[sig_end:base.rindex("  kernel.return\n}\n")]
    R = int(re.search(r"^  %rows_per = index\.constant (\d+) : index$", body, re.M).group(1))
    assert all(n % R == 0 for n in ns), (name, ns, R)
    lines = body.split("\n")
    keep = [l for l in lines if l.startswith("  %tokens = index.assume ")]
    rest = [l for l in lines if not (l.startswith("  %n = index.assume %n_arg") or l.startswith("  %tokens = index.assume ")
                                     or l.startswith("  %group_id = kernel.workgroup.id<y>"))]
    assert len(keep) == 1 and len(rest) == len(lines) - 3, name
    rest = "\n".join(rest)
    out = [keep[0], "  %cat_gid = kernel.workgroup.id<y> : index"]
    off, depth = 0, 0
    for i, n in enumerate(ns):
        g = n // R
        sub = re.sub(r"%w\b", f"%w{i}", re.sub(r"%y\b", f"%y{i}", rest))
        pre = (f"  %n = index.constant {n} : index\n  %cat_off{i} = index.constant {off} : index\n"
               f"  %cat_rel{i} = index.sub %cat_gid, %cat_off{i} : index\n"
               f"  %group_id = index.assume %cat_rel{i} [range(%cat_rel{i}, 0, {g - 1})] : index\n")
        if i < k - 1:
            out.append(f"  %cat_end{i} = index.constant {off + g} : index\n  %cat_in{i} = index.cmp ult, %cat_gid, %cat_end{i} : index\n"
                       f"  scf.if %cat_in{i} {{\n{pre}{sub}\n  }} else {{")
            depth += 1
        else:
            out.append(pre + sub)
        off += g
    out.append("  }" * depth)
    return head + sig + "\n".join(out) + "\n  kernel.return\n}\n"


def _branch_path(text, pos):
    """The enclosing scf.if branches of position POS in TEXT (a layer block): ((condition, "then" | "else"), ...)."""
    stack = []
    for line in text[:pos].split("\n"):
        t = line.strip()
        if t == "} else {":
            if stack:
                stack[-1] = (stack[-1][0], "else")
        elif t.startswith("}"):
            if stack:
                stack.pop()
        elif t.endswith("{"):
            m = re.match(r"(?:%\S+ = )?scf\.if (%\w+)", t)
            stack.append((m.group(1) if m else t.split()[0], "then"))
    return tuple(stack)


INF = 1 << 30


def _t_range(path, mm_from):
    """(lo, hi, other branches) of the epoch token counts %t a launch under PATH runs for: %single, %mm, %gemm and %big
    are thresholds on %t; any other branch must match exactly."""
    lo, hi, rest = 1, INF, []
    th = {"%single": (1, 2), "%mm": (mm_from, None), "%gemm": (64, None), "%big": (128, None)}
    for cond, br in path:
        if cond == "%single":
            lo, hi = (max(lo, 1), min(hi, 1)) if br == "then" else (max(lo, 2), hi)
        elif cond in th and th[cond][0]:
            t0 = th[cond][0]
            lo, hi = (max(lo, t0), hi) if br == "then" else (lo, min(hi, t0 - 1))
        else:
            rest.append((cond, br))
    return lo, hi, tuple(rest)


def cat_fuse(text):
    """Merge the same-input matvec launches of every layer; returns (text, merged launch count)."""
    a = text.index("command.def ")
    a = text.rfind("\n", 0, a) + 1
    kernels, progs = text[:a], text[a:]
    made, merged = {}, 0
    out = []
    for cmd in re.split(r"(?=^command\.def )", progs, flags=re.M):
        consts = _cat_consts(cmd)
        mmd = re.search(r"^ *%mm = index\.cmp uge, %t, (%\w+) : index$", cmd, re.M)
        mm_from = consts.get(mmd.group(1)) if mmd else None
        chunks = re.split(r"(?=^  // ---- layer )", cmd, flags=re.M)
        for ci, ch in enumerate(chunks):
            if not ch.startswith("  // ---- layer "):
                # Only inside one layer's block: outside it (a command's preamble, a DSpark/DFlash drafter command without layer
                # markers) same-input launches can belong to different layers whose input is rewritten in between.
                continue
            groups = {}
            for m in CAT_LAUNCH.finditer(ch):
                prev = ch[:m.start()].rstrip("\n").rsplit("\n", 1)[-1].strip()
                t4 = "_t4_" in m.group("k")
                if prev != ("} else {" if t4 else "scf.if %single {") or m.group("n") not in consts:
                    continue
                # Launches merge by the epoch token counts they run for (_t_range): a launch whose range is wider than the first one's
                # (a 2-63-token alpha / beta matvec under `!single & !gemm` next to the qkv one of `!mm & !single`, 2-4 tokens)
                # keeps its own launch for the rest of its range; merging it outright left 5-63-token epochs without alpha / beta
                # (and the stage's parameter set different from the other shapes': "stage parameter counts differ").
                lo, hi, rest = _t_range(_branch_path(ch, m.start()), mm_from or INF)
                groups.setdefault((m.group("k"), m.group("x"), rest), []).append((m, lo, hi))
            edits = []
            for (kname, x, _), cands in groups.items():
                (_, alo, ahi), ms, rests = cands[0], [cands[0][0]], []
                for m, lo, hi in cands[1:]:
                    if (lo, hi) == (alo, ahi):
                        ms.append(m)
                    elif lo <= alo and ahi <= hi and (lo == alo or hi == ahi):   # the rest of its range is one interval
                        ms.append(m)
                        rests.append((m, (ahi + 1, ">=") if lo == alo else (alo - 1, "<=")))
                if len(ms) < 2:
                    continue
                ns = [consts[m.group("n")] for m in ms]
                cname = f"{kname}_c" + "_".join(map(str, ns))
                if cname not in made:
                    made[cname] = cat_kernel(_cat_kernel_text(kernels, kname), cname, ns)
                tot = sum(ns)
                ind = ms[0].group("ind")
                ws = ", ".join(m.group("w") for m in ms)
                ys = ", ".join(m.group("y") for m in ms)
                wts = ", ".join(m.group("wt") for m in ms)
                yts = ", ".join("buffer" for _ in ms)
                line = (f"{ind}%ncat_{ci}_{len(edits)} = index.constant {tot} : index\n"
                        f"{ind}kernel.launch @{cname}[%ncat_{ci}_{len(edits)}, %t](%ncat_{ci}_{len(edits)}, %t, %zero_i32, {x}, {ws}, {ys}) : "
                        f"[index, index](index, index, i32, buffer, {wts}, {yts})")
                edits.append((ms[0].start(), ms[0].end(), line))
                rest_of = {id(m): r for m, r in rests}
                for m in ms[1:]:
                    if id(m) not in rest_of:
                        edits.append((m.start(), m.end() + 1, None))
                        continue
                    bound, op = rest_of[id(m)]
                    g, mi = f"%catr_{ci}_{len(edits)}", m.group("ind")
                    edits.append((m.start(), m.end(), f"{mi}{g}_b = index.constant {bound} : index\n"
                                  f"{mi}{g} = index.cmp {'uge' if op == '>=' else 'ule'}, %t, {g}_b : index\n"
                                  f"{mi}scf.if {g} {{\n{mi}  {m.group(0).strip()}\n{mi}}}"))
                merged += len(ms) - 1
            for s, e, line in sorted(edits, reverse=True):
                ch = ch[:s] + (line if line is not None else "") + ch[e:]
            chunks[ci] = ch
        out.append("".join(chunks))
    kernels += "".join("\n" + made[c] for c in sorted(made))
    return kernels + "".join(out), merged
