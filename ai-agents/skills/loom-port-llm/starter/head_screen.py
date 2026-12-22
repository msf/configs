"""decode.head.screen (HEAD_SCREEN=1): the exact greedy argmax of an F16 head through a Q8_0 screen.

The head of a 1B F16 model is a third of a decode step's bytes (248094 x 1024 F16, 0.51 GB). A greedy span only needs the row
with the largest logit, so the head runs in three launches instead of one:

1. g_head_scr / g_head_scr_t4 (the g_head_mv / g_head_mv_t4 grid): every row of a load-time Q8_0 copy of the head
   (`output.weight#s`, prepared by the main weight policy, 0.27 GB) gives an approximation a(r) of the row's logit and a
   rigorous bound b(r) >= |a(r) - e(r)| on the distance to the exact logit e(r) the F16 kernel computes: per 32-value block,
   |w - q d16| <= 0.625 d16 + 2^-17 (round to nearest of q = round(w / d), d = amax / 127 rounded to F16, normal or
   subnormal), plus both kernels' f32 accumulation (<= 2^-13 of sum |w x| <= 127 d16 |x|_1 each), so
   b(r) = sum over blocks of (0.66 d16 + 1e-5) * |x_block|_1. The kernel stores a + b (an upper bound) in the logit row and
   the chunk's largest a - b (a lower bound) in its partial.
2. g_head_thr: per span, T = the largest lower bound over all chunks: some row's exact logit is >= T, so the exact maximum is.
3. g_head_ref (grid spans x groups of 16 chunks): every row whose upper bound reaches T is recomputed exactly from the F16
   row with the F16 kernel's own arithmetic (lane dot, subgroup sum, + 0), and a chunk holding such rows gets their exact
   (max, lowest row) as its partial. Every other chunk keeps its screen partial, a lower bound below T (each of its rows'
   upper bounds is), so below the exact maximum. Rows tied at the maximum all reach T, so g_head_select picks the same
   row as the F16 kernel: the output is unchanged, token for token. (A screened span's logit row keeps the upper bounds:
   only sampled, penalized and exported spans read logits, and those are full.)

Spans that need the whole logit row run the F16 rows in the screen kernel exactly as before and are left alone by the other
two: sampled (temperature > 0), penalized (flags bit 5: g_penalize changes logits) and logit export (top_k bit 30).
Typical bound ~0.75 logits on this head, so the refinement reads a handful of rows."""
import re

SCREEN_KEY_SUFFIX = "#s"
NEG = "-3.0e38"


def _span(j, full_flag):
    """Liveness, token row and mode of span j of the workgroup's group (head_mv_whole's per-span prologue + the mode)."""
    return f"""  %sj{j} = index.constant {j} : index
  %span{j}_raw = index.add %span0, %sj{j} : index
  %in_s{j} = index.cmp ult, %span{j}_raw, %spans : index
  %in_c{j} = index.cmp ult, %span{j}_raw, %count : index
  %in{j} = scalar.andi %in_s{j}, %in_c{j} : i1
  %live{j}, %token{j}, %full{j} = scf.if %in{j} -> (i1, index, i1) {{
    %sp = index.assume %span{j}_raw [lt(%span{j}_raw, %spans)] : index
    %flags = view.load %packets[%sp, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    %length32 = view.load %packets[%sp, 0] : view<[%spans]x9xi32> -> i32
    %input32 = view.load %packets[%sp, 4] : view<[%spans]x9xi32> -> i32
    %last32 = scalar.addi %input32, %length32 : i32
    %tok32 = scalar.subi %last32, %c1_i32 : i32
    %tok_low = scalar.maxsi %tok32, %c0_i32 : i32
    %tok_bound = scalar.assume %tok_low [range(%tok_low, 0, 8191)] : i32
    %tok_value = index.cast %tok_bound : i32 to index
    %one_l = index.constant 1 : index
    %tokens_last = index.sub %tokens, %one_l : index
    %tok_safe = index.min %tok_value, %tokens_last : index
    %temperature_bits = view.load %packets[%sp, 2] : view<[%spans]x9xi32> -> i32
    %temperature = scalar.bitcast %temperature_bits : i32 to f32
    %greedy = scalar.cmpf ole, %temperature, %zero_f : f32
    %true_s = scalar.constant true : i1
    %sampled = scalar.xori %greedy, %true_s : i1
    %c32_i32 = scalar.constant 32 : i32
    %penalty_bits = scalar.andi %flags, %c32_i32 : i32
    %penalized = scalar.cmpi ne, %penalty_bits, %c0_i32 : i32
    %top_k = view.load %packets[%sp, 7] : view<[%spans]x9xi32> -> i32
    %export_flag = scalar.constant {full_flag} : i32
    %export_bits = scalar.andi %top_k, %export_flag : i32
    %exported = scalar.cmpi ne, %export_bits, %c0_i32 : i32
    %f0 = scalar.ori %sampled, %penalized : i1
    %f1 = scalar.ori %f0, %exported : i1
    scf.yield %selected, %tok_safe, %f1 : i1, index, i1
  }} else {{
    scf.yield %false, %c0, %false : i1, index, i1
  }}
  %use{j} = scalar.andi %live{j}, %ok : i1
  %x{j} = scf.if %use{j} -> (vector<32xf32>) {{
    %tk = index.assume %token{j} [lt(%token{j}, %tokens)] : index
    %v = vector.load %x_view[%tk, %g, %c0] : view<[%tokens]x{{G}}x32xf32> -> vector<32xf32>
    scf.yield %v : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
"""


def _prologue(name, TG, V, H, CHUNKS, NW, extra_args, grid_y):
    G = H // 32
    return f"""
kernel.def export("{name}") @{name}(%spans: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {32 * NW} : index
  %chunks = index.constant {CHUNKS} : index
  %tg = index.constant {TG} : index
  %tg_less = index.constant {TG - 1} : index
  %padded = index.add %spans, %tg_less : index
  %span_groups = index.div %padded, %tg : index
  kernel.launch.config workgroups(%span_groups, %chunks, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%spans_arg: index, %tokens_arg: index, %metadata: buffer, %h: buffer, %w: buffer, {extra_args}%partials: buffer, %logits: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %chunk_id = kernel.workgroup.id<y> : index
  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {CHUNKS - 1})] : index
  %sgroup = kernel.workgroup.id<x> : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {32 * NW - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {NW - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %tgc = index.constant {TG} : index
  %rows = index.constant 128 : index
  %groups = index.constant {G} : index
  %vocab = index.constant {V} : index
  %row_bytes = index.constant {2 * H} : offset
  %block_bytes = index.constant 64 : offset
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %false = scalar.constant false : i1
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
  %x_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{G}x32xf32>
  %span0 = index.mul %sgroup, %tgc : index
  %ok = index.cmp ult, %lane, %groups : index
  %g_last = index.constant {G - 1} : index
  %g_c = index.min %lane, %g_last : index
  %g = index.assume %g_c [range(%g_c, 0, {G - 1})] : index
  %ba = index.scale %g, %block_bytes : index, offset -> offset
  %first_row = index.mul %chunk, %rows : index
  %neg_inf = scalar.constant {NEG} : f32
  %last_row = index.constant {V - 1} : index
  %lane_first = index.cmp eq, %lane, %c0 : index
  %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CHUNKS}x2xi32>
  %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CHUNKS * 128}xf32>
  %nwc = index.constant {NW} : index
"""


def _merge(j, TG, NW, CHUNKS, span):
    """The waves' (value, row) pairs of span slot j -> the chunk's partial (ties: the lower row), head_wave_body's merge."""
    return f"""  %writer{j} = index.cmp eq, %workitem, %sj{j} : index
  %store{j} = scalar.andi %writer{j}, %live{j} : i1
  scf.if %store{j} {{
    %best, %best_id = scf.for %ww = [%c0 to %nwc step %c1](%cv = %neg_inf : f32, %ci = %c0_i32 : i32) -> (f32, i32) {{
      %bw = index.assume %ww [range(%ww, 0, {NW - 1})] : index
      %v = view.load %pwv[%bw, {j}] : view<{NW}x{TG}xf32> -> f32
      %i = view.load %pwi[%bw, {j}] : view<{NW}x{TG}xi32> -> i32
      %gt = scalar.cmpf ogt, %v, %cv : f32
      %eq = scalar.cmpf oeq, %v, %cv : f32
      %lo = scalar.cmpi slt, %i, %ci : i32
      %tie = scalar.andi %eq, %lo : i1
      %take = scalar.ori %gt, %tie : i1
      %nv = scf.select %take, %v, %cv : f32
      %ni = scf.select %take, %i, %ci : i32
      scf.yield %nv, %ni : f32, i32
    }}
    %ss = index.assume {span} [lt({span}, %spans)] : index
    %bits_value = scalar.bitcast %best : f32 to i32
    view.store %bits_value, %partial_view[%ss, %chunk, %c0] : i32, view<[%spans]x{CHUNKS}x2xi32>
    view.store %best_id, %partial_view[%ss, %chunk, %c1] : i32, view<[%spans]x{CHUNKS}x2xi32>
  }}
"""


def screen(TG, V, H, CHUNKS, NW=8, U=2, full_flag=1 << 30):
    """g_head_scr (TG 1) / g_head_scr_t4: full spans take the F16 rows (the old kernel's arithmetic), screened spans the Q8_0
    copy's approximation with its bound: logit row = a + b, partial = the chunk's largest a - b."""
    name = "g_head_scr" + (f"_t{TG}" if TG > 1 else "")
    G = H // 32
    qrow = H // 32 * 34
    RPW = 128 // NW
    U = max(1, min(U, RPW))
    while RPW % U:
        U -= 1
    NB = RPW // U
    t = [_prologue(name, TG, V, H, CHUNKS, NW, "%ws: buffer, ", None)]
    t.append(f"""  %q_row_bytes = index.constant {qrow} : offset
  %q_block_bytes = index.constant 34 : offset
  %q_two = index.constant 2 : offset
  %qba = index.scale %g, %q_block_bytes : index, offset -> offset
  %bound_k = scalar.constant 0.66 : f32
  %bound_e = scalar.constant 1.0e-5 : f32
""")
    for j in range(TG):
        t.append(_span(j, full_flag).replace("{G}", str(G)))
        t.append(f"""  %ax{j} = vector.absf %x{j} : vector<32xf32>
  %n1_{j} = vector.reduce<addf> %ax{j}, %zero_f : vector<32xf32>, f32
  %bk{j} = scalar.mulf %n1_{j}, %bound_k : f32
  %be{j} = scalar.mulf %n1_{j}, %bound_e : f32
  %fl{j} = scalar.andi %live{j}, %full{j} : i1
  %notfull{j} = scalar.xori %full{j}, %true_c : i1
  %sc{j} = scalar.andi %live{j}, %notfull{j} : i1
""".replace("%true_c", "%true_k"))
    t.insert(2, "  %true_k = scalar.constant true : i1\n")
    any_full = "%false"
    any_scr = "%false"
    for j in range(TG):
        t.append(f"  %af{j} = scalar.ori {any_full}, %fl{j} : i1\n  %as{j} = scalar.ori {any_scr}, %sc{j} : i1\n")
        any_full, any_scr = f"%af{j}", f"%as{j}"
    for j in range(TG):
        t.append(f"  %bf{j} = scf.select {any_full}, %zero_f, %be{j} : f32\n  %bE{j} = kernel.subgroup.reduce<addf> %bf{j} : f32\n")
    t.append(f"""  %ub = index.constant {U} : index
  %nb = index.constant {NB} : index
  %pw_bytes = index.constant {NW * TG * 8} : offset
  %pwb = buffer.alloca<workgroup> align(16) %pw_bytes : buffer
  %pwv = buffer.view %pwb[%zero] : buffer -> view<{NW}x{TG}xf32>
  %pw_ioff = index.constant {NW * TG * 4} : offset
  %pwi = buffer.view %pwb[%pw_ioff] : buffer -> view<{NW}x{TG}xi32>
""")
    carried = ", ".join(f"%bv{j} = %neg_inf : f32, %bi{j} = %c0_i32 : i32" for j in range(TG))
    ctypes = ", ".join("f32, i32" for _ in range(TG))
    outs = ", ".join(f"%wb{j}, %wi{j}" for j in range(TG))
    t.append(f"""  {outs} = scf.for %b = [%c0 to %nb step %c1]({carried}) -> ({ctypes}) {{
    %bu = index.mul %b, %ub : index""")
    for u in range(U):
        t.append(f"""    %iu{u}_c = index.constant {u} : index
    %iu{u} = index.add %bu, %iu{u}_c : index
    %rw{u}_m = index.mul %iu{u}, %nwc : index
    %rw{u} = index.add %rw{u}_m, %wave : index
    %row{u} = index.add %first_row, %rw{u} : index
    %inv{u} = index.cmp ult, %row{u}, %vocab : index
    %ld{u} = scalar.andi %inv{u}, %ok : i1
    %rc{u} = index.min %row{u}, %last_row : index
    %ro{u} = index.scale %rc{u}, %row_bytes : index, offset -> offset
    %o{u} = index.add %ro{u}, %ba : offset
    %qro{u} = index.scale %rc{u}, %q_row_bytes : index, offset -> offset
    %qo{u} = index.add %qro{u}, %qba : offset
    %wv{u}, %dq{u} = scf.if %ld{u} -> (vector<32xf32>, f32) {{
      %wr, %dr = scf.if {any_full} -> (vector<32xf32>, f32) {{
        %v = func.call @g_f16_values(%w, %o{u}, %g) : (buffer, offset, index) -> (vector<32xf32>)
        scf.yield %v, %zero_f : vector<32xf32>, f32
      }} else {{
        %scale_view = buffer.view %ws[%qo{u}] : buffer -> view<1xf16>
        %code_origin = index.add %qo{u}, %q_two : offset
        %code_view = buffer.view %ws[%code_origin] : buffer -> view<32xi8>
        %scale_half = view.load %scale_view[0] : view<1xf16> -> f16
        %scale = scalar.extf %scale_half : f16 to f32
        %codes = vector.load %code_view[0] : view<32xi8> -> vector<32xi8>
        %values = vector.sitofp %codes : vector<32xi8> to vector<32xf32>
        %scales = vector.splat %scale : vector<32xf32>
        %scaled = vector.mulf %values, %scales : vector<32xf32>
        scf.yield %scaled, %scale : vector<32xf32>, f32
      }}
      scf.yield %wr, %dr : vector<32xf32>, f32
    }} else {{
      scf.yield %zero32, %zero_f : vector<32xf32>, f32
    }}
    %r32_{u} = index.cast %row{u} : index to i32
    %lr{u} = index.assume %row{u} [range(%row{u}, 0, {CHUNKS * 128 - 1})] : index""")
    cur = {j: (f"%bv{j}", f"%bi{j}") for j in range(TG)}
    for u in range(U):
        for j in range(TG):
            bv, bi = cur[j]
            t.append(f"""    %pa{u}_{j} = vector.dotf<reassoc|contract> %wv{u}, %x{j}, %zero_f : vector<32xf32>, vector<32xf32>, f32
    %ps{u}_{j} = kernel.subgroup.reduce<addf> %pa{u}_{j} : f32
    %tt{u}_{j} = scalar.addf %zero_f, %ps{u}_{j} : f32
    %lm{u}_{j} = scalar.mulf %dq{u}, %bk{j} : f32
    %bd{u}_{j} = kernel.subgroup.reduce<addf> %lm{u}_{j} : f32
    %bs{u}_{j} = scalar.addf %bd{u}_{j}, %bE{j} : f32
    %hi{u}_{j} = scalar.addf %tt{u}_{j}, %bs{u}_{j} : f32
    %lo{u}_{j} = scalar.subf %tt{u}_{j}, %bs{u}_{j} : f32
    %st{u}_{j} = scf.select %full{j}, %tt{u}_{j}, %hi{u}_{j} : f32
    %key{u}_{j} = scf.select %full{j}, %tt{u}_{j}, %lo{u}_{j} : f32
    %lst{u}_{j} = scalar.andi %lane_first, %live{j} : i1
    scf.if %lst{u}_{j} {{
      %ls = index.assume %span{j}_raw [lt(%span{j}_raw, %spans)] : index
      %stored = scf.select %inv{u}, %st{u}_{j}, %neg_inf : f32
      view.store %stored, %logit_view[%ls, %lr{u}] : f32, view<[%spans]x{CHUNKS * 128}xf32>
    }}
    %gt{u}_{j} = scalar.cmpf ogt, %key{u}_{j}, {bv} : f32
    %bt{u}_{j} = scalar.andi %gt{u}_{j}, %inv{u} : i1
    %nv{u}_{j} = scf.select %bt{u}_{j}, %key{u}_{j}, {bv} : f32
    %ni{u}_{j} = scf.select %bt{u}_{j}, %r32_{u}, {bi} : i32""")
            cur[j] = (f"%nv{u}_{j}", f"%ni{u}_{j}")
    t.append("    scf.yield " + ", ".join(f"{cur[j][0]}, {cur[j][1]}" for j in range(TG)) + " : " + ctypes + "\n  }")
    for j in range(TG):
        t.append(f"""  scf.if %lane_first {{
    view.store %wb{j}, %pwv[%wave, {j}] : f32, view<{NW}x{TG}xf32>
    view.store %wi{j}, %pwi[%wave, {j}] : i32, view<{NW}x{TG}xi32>
  }}""")
    t.append("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    for j in range(TG):
        t.append(_merge(j, TG, NW, CHUNKS, f"%span{j}_raw"))
    t.append("  kernel.return\n}\n")
    return "\n".join(t)


def threshold(CHUNKS, full_flag=1 << 30):
    """g_head_thr[spans]: per span, the largest lower bound over its chunk partials (only screened spans read it)."""
    return f"""
kernel.def export("g_head_thr") @g_head_thr(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%spans_arg: index, %metadata: buffer, %partials: buffer, %thr: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c256 = index.constant 256 : index
  %chunks = index.constant {CHUNKS} : index
  %neg_inf = scalar.constant {NEG} : f32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %live_span = index.cmp ult, %span, %count : index
  scf.if %live_span {{
    %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CHUNKS}x2xi32>
    %bv = scf.for %c = [%lane to %chunks step %c256](%v = %neg_inf : f32) -> (f32) {{
      %bc = index.assume %c [range(%c, 0, {CHUNKS - 1})] : index
      %bits = view.load %partial_view[%span, %bc, %c0] : view<[%spans]x{CHUNKS}x2xi32> -> i32
      %value = scalar.bitcast %bits : i32 to f32
      %gt = scalar.cmpf ogt, %value, %v : f32
      %nv = scf.select %gt, %value, %v : f32
      scf.yield %nv : f32
    }}
    %best = kernel.workgroup.reduce<maxnumf> %bv : f32
    %first = index.cmp eq, %lane, %c0 : index
    scf.if %first {{
      %tv = buffer.view %thr[%zero] : buffer -> view<[%spans]xf32>
      view.store %best, %tv[%span] : f32, view<[%spans]xf32>
    }}
  }}
  kernel.return
}}
"""


def refine(V, H, CHUNKS, NW=8, full_flag=1 << 30, CG=16):
    """g_head_ref[spans] (grid spans x chunk groups of CG chunks): for a screened span, rows whose upper bound reaches the span's
    threshold get the exact F16 logit (the F16 kernel's lane dot, subgroup sum, + 0) and a chunk holding any of them gets the
    exact (max, lowest row) as its partial. Every other chunk keeps the screen's partial (its largest lower bound, below every
    row's upper bound in it, so below T and below the exact maximum): g_head_select still picks the exact argmax."""
    G = H // 32
    RPW = 128 // NW
    NG = (CHUNKS + CG - 1) // CG
    pro = _prologue("g_head_ref", 1, V, H, CHUNKS, NW, "%thr: buffer, ", None)
    pro = pro.replace(f"  %chunks = index.constant {CHUNKS} : index\n  %tg = ", f"  %chunks = index.constant {NG} : index\n  %tg = ", 1)
    pro = pro.replace(f"  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {CHUNKS - 1})] : index\n",
                      f"  %cgroup = index.assume %chunk_id [range(%chunk_id, 0, {NG - 1})] : index\n", 1)
    pro = pro.replace("  %first_row = index.mul %chunk, %rows : index\n", "", 1)
    assert "%cgroup" in pro and "%first_row" not in pro and f"%chunks = index.constant {NG}" in pro
    t = [pro]
    t.append(_span(0, full_flag).replace("{G}", str(G)))
    t.append(f"""  %true_k = scalar.constant true : i1
  %notfull0 = scalar.xori %full0, %true_k : i1
  %sc0 = scalar.andi %live0, %notfull0 : i1
  %pos_inf = scalar.constant 3.0e38 : f32
  %threshold = scf.if %sc0 -> (f32) {{
    %ts = index.assume %span0_raw [lt(%span0_raw, %spans)] : index
    %tv = buffer.view %thr[%zero] : buffer -> view<[%spans]xf32>
    %tl = view.load %tv[%ts] : view<[%spans]xf32> -> f32
    scf.yield %tl : f32
  }} else {{
    scf.yield %pos_inf : f32
  }}
  %pw_bytes = index.constant {NW * 8} : offset
  %pwb = buffer.alloca<workgroup> align(16) %pw_bytes : buffer
  %pwv = buffer.view %pwb[%zero] : buffer -> view<{NW}x1xf32>
  %pw_ioff = index.constant {NW * 4} : offset
  %pwi = buffer.view %pwb[%pw_ioff] : buffer -> view<{NW}x1xi32>
  %cgc = index.constant {CG} : index
  %c_first = index.mul %cgroup, %cgc : index
  %all_chunks = index.constant {CHUNKS} : index
  %chunk_last = index.constant {CHUNKS - 1} : index
  %rpw = index.constant {RPW} : index
  %writer = index.cmp eq, %workitem, %c0 : index
  scf.for %ci = [%c0 to %cgc step %c1] {{
    %chunk0 = index.add %c_first, %ci : index
    %chunk_in = index.cmp ult, %chunk0, %all_chunks : index
    %chunk_c = index.min %chunk0, %chunk_last : index
    %chunk = index.assume %chunk_c [range(%chunk_c, 0, {CHUNKS - 1})] : index
    %first_row = index.mul %chunk, %rows : index
    %wb0, %wi0 = scf.for %k = [%c0 to %rpw step %c1](%bv = %neg_inf : f32, %bi = %c0_i32 : i32) -> (f32, i32) {{
      %rw_m = index.mul %k, %nwc : index
      %rw = index.add %rw_m, %wave : index
      %row = index.add %first_row, %rw : index
      %inv0 = index.cmp ult, %row, %vocab : index
      %inv = scalar.andi %inv0, %chunk_in : i1
      %rc = index.min %row, %last_row : index
      %lr = index.assume %row [range(%row, 0, {CHUNKS * 128 - 1})] : index
      %ts2 = index.assume %span0_raw [lt(%span0_raw, %spans)] : index
      %upper = scf.if %inv -> (f32) {{
        %u = view.load %logit_view[%ts2, %lr] : view<[%spans]x{CHUNKS * 128}xf32> -> f32
        scf.yield %u : f32
      }} else {{
        scf.yield %neg_inf : f32
      }}
      %cand = scalar.cmpf oge, %upper, %threshold : f32
      %value = scf.if %cand -> (f32) {{
        %ro = index.scale %rc, %row_bytes : index, offset -> offset
        %o = index.add %ro, %ba : offset
        %wv = scf.if %ok -> (vector<32xf32>) {{
          %v = func.call @g_f16_values(%w, %o, %g) : (buffer, offset, index) -> (vector<32xf32>)
          scf.yield %v : vector<32xf32>
        }} else {{
          scf.yield %zero32 : vector<32xf32>
        }}
        %pa = vector.dotf<reassoc|contract> %wv, %x0, %zero_f : vector<32xf32>, vector<32xf32>, f32
        %ps = kernel.subgroup.reduce<addf> %pa : f32
        %tt = scalar.addf %zero_f, %ps : f32
        scf.yield %tt : f32
      }} else {{
        scf.yield %neg_inf : f32
      }}
      %r32 = index.cast %row : index to i32
      %gt = scalar.cmpf ogt, %value, %bv : f32
      %better = scalar.andi %gt, %cand : i1
      %nv = scf.select %better, %value, %bv : f32
      %ni = scf.select %better, %r32, %bi : i32
      scf.yield %nv, %ni : f32, i32
    }}
    scf.if %lane_first {{
      view.store %wb0, %pwv[%wave, 0] : f32, view<{NW}x1xf32>
      view.store %wi0, %pwi[%wave, 0] : i32, view<{NW}x1xi32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.if %writer {{
      %best, %best_id, %any = scf.for %ww = [%c0 to %nwc step %c1](%cv = %neg_inf : f32, %ci2 = %c0_i32 : i32, %ca = %false : i1) -> (f32, i32, i1) {{
        %bw = index.assume %ww [range(%ww, 0, {NW - 1})] : index
        %v = view.load %pwv[%bw, 0] : view<{NW}x1xf32> -> f32
        %i = view.load %pwi[%bw, 0] : view<{NW}x1xi32> -> i32
        %has = scalar.cmpf ogt, %v, %neg_inf : f32
        %gt = scalar.cmpf ogt, %v, %cv : f32
        %eq = scalar.cmpf oeq, %v, %cv : f32
        %lo = scalar.cmpi slt, %i, %ci2 : i32
        %tie = scalar.andi %eq, %lo : i1
        %take = scalar.ori %gt, %tie : i1
        %take_h = scalar.andi %take, %has : i1
        %nv = scf.select %take_h, %v, %cv : f32
        %ni = scf.select %take_h, %i, %ci2 : i32
        %na = scalar.ori %ca, %has : i1
        scf.yield %nv, %ni, %na : f32, i32, i1
      }}
      %put = scalar.andi %any, %sc0 : i1
      scf.if %put {{
        %ss = index.assume %span0_raw [lt(%span0_raw, %spans)] : index
        %bits_value = scalar.bitcast %best : f32 to i32
        view.store %bits_value, %partial_view[%ss, %chunk, %c0] : i32, view<[%spans]x{CHUNKS}x2xi32>
        view.store %best_id, %partial_view[%ss, %chunk, %c1] : i32, view<[%spans]x{CHUNKS}x2xi32>
      }}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  }}
  kernel.return
}}
""")
    return "\n".join(t)


def kernels(V, H, CHUNKS, NW=8, U=2):
    return screen(1, V, H, CHUNKS, NW, U) + screen(4, V, H, CHUNKS, NW, 1) + threshold(CHUNKS) + refine(V, H, CHUNKS, NW)


LAUNCH = re.compile(r"^(?P<i> *)scf\.if (?P<c>%\w+) \{\n"
                    r" *kernel\.launch @g_head_mv\[(?P<n>%\w+)\]\((?P=n), (?P<t>%\w+), (?P<m>%\w+), (?P<h>%\w+), (?P<w>%\w+), (?P<p>%\w+), (?P<l>%\w+)\) : \[index\]\(index, index, buffer, buffer, view<(?P<hs>\d+)xi8>, buffer, buffer\)\n"
                    r" *\} else \{\n"
                    r" *kernel\.launch @g_head_mv_t4\[(?P=n)\]\((?P=n), (?P=t), (?P=m), (?P=h), (?P=w), (?P=p), (?P=l)\) : [^\n]*\n"
                    r" *\}\n", re.M)


def rewrite(text, head_key, qsize):
    """Every command program's F16 head dispatch (`scf.if one { g_head_mv } else { g_head_mv_t4 }` over the parameter
    `head_key` of %weights) -> screen + threshold + refine, reading the Q8_0 copy `head_key#s` (qsize bytes). Heads over other
    parameters (the proposals' Q4_0 copy) are left alone. Returns (text, number of dispatches rewritten)."""
    parts = text.split("\ncommand.def")
    n = 0
    for b, blk in enumerate(parts[1:], 1):
        body_end = blk.find("\n}\n")
        body = blk[:body_end]
        m0 = re.search(r'^( *)(%\w+) = command\.parameter %weights, "' + re.escape(head_key) + r'" : view<(\d+)xi8>\n', body, re.M)
        if not m0:
            continue
        hv = m0.group(2)
        k = [0]

        def sub(m):
            if m.group("w") != hv:
                return m.group(0)
            k[0] += 1
            s = f"_hs{k[0]}"
            i, nn, t_, mm, h, w, p, l, hs = (m.group(x) for x in ("i", "n", "t", "m", "h", "w", "p", "l", "hs"))
            ws = f"%head_s{s}"
            sig = f"[index](index, index, buffer, buffer, view<{hs}xi8>, view<{qsize}xi8>, buffer, buffer)"
            return (f'{i}{ws} = command.parameter %weights, "{head_key}{SCREEN_KEY_SUFFIX}" : view<{qsize}xi8>\n'
                    f"{i}scf.if {m.group('c')} {{\n"
                    f"{i}  kernel.launch @g_head_scr[{nn}]({nn}, {t_}, {mm}, {h}, {w}, {ws}, {p}, {l}) : {sig}\n"
                    f"{i}}} else {{\n"
                    f"{i}  kernel.launch @g_head_scr_t4[{nn}]({nn}, {t_}, {mm}, {h}, {w}, {ws}, {p}, {l}) : {sig}\n"
                    f"{i}}}\n"
                    f"{i}%thr_bytes{s} = index.constant 32768 : offset\n"
                    f"{i}%thr{s} = buffer.alloca<global> align(256) %thr_bytes{s} : buffer\n"
                    f"{i}kernel.launch @g_head_thr[{nn}]({nn}, {mm}, {p}, %thr{s}) : [index](index, buffer, buffer, buffer)\n"
                    f"{i}kernel.launch @g_head_ref[{nn}]({nn}, {t_}, {mm}, {h}, {w}, %thr{s}, {p}, {l}) : "
                    f"[index](index, index, buffer, buffer, view<{hs}xi8>, buffer, buffer, buffer)\n")
        body2 = LAUNCH.sub(sub, body)
        n += k[0]
        parts[b] = body2 + blk[body_end:]
    return "\ncommand.def".join(parts), n
