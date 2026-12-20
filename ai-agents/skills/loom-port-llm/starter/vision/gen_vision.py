"""Generates the Loom kernels of a ViT image encoder (GGUF mmproj) for loom-serve image components.
All activations are F32, row-major [rows, width]. Templates use $NAME placeholders (no f-string braces)."""
import math, re

def T(s, **kw):
    for k in sorted(kw, key=len, reverse=True):
        s = s.replace("$" + k, str(kw[k]))
    assert "$" not in s.replace("$$", ""), [l for l in s.splitlines() if "$" in l][:3]
    return s

MAXROWS = 65536   # rows (tokens x heads) a kernel accepts

# ---- row norms: LayerNorm (w, b), RMSNorm (w), RMSNorm (no weight); width W = 32 * G, G <= 256 ----
def norm(W, mode, eps, tag=""):
    """tag: a name suffix for a second epsilon of the same width and mode (granite4_vision QFormer: 1e-12)."""
    assert W % 32 == 0 and W // 32 <= 256
    G = W // 32
    name = f"v_norm_{mode}_{W}{tag}"
    ln = mode == "ln"
    wargs = {"ln": ", %w: buffer, %b: buffer", "rmsw": ", %w: buffer", "rms": ""}[mode]
    src = '''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %x: buffer$WARGS, %y: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %groups = index.constant $G : index
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %count = scalar.constant $W.0 : f32
  %active = index.cmp ult, %lane, %groups : index
  %x_view = buffer.view %x[%zero] : buffer -> view<[%rows]x$Gx32xf32>
  %xv = scf.if %active -> (vector<32xf32>) {
    %bl = index.assume %lane [range(%lane, 0, $GM1)] : index
    %a = vector.load %x_view[%row, %bl, %c0] : view<[%rows]x$Gx32xf32> -> vector<32xf32>
    scf.yield %a : vector<32xf32>
  } else {
    scf.yield %zero32 : vector<32xf32>
  }
$CENTER
  %sq = vector.mulf %xc, %xc : vector<32xf32>
  %local = vector.reduce<addf> %sq, %zero_f : vector<32xf32>, f32
  %sum = kernel.workgroup.reduce<addf> %local : f32
  %mean = scalar.divf %sum, %count : f32
  %eps = scalar.constant $EPS : f32
  %stable = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %stable : f32
  %invs = vector.splat %inv : vector<32xf32>
  scf.if %active {
    %bl = index.assume %lane [range(%lane, 0, $GM1)] : index
    %xn = vector.mulf %xc, %invs : vector<32xf32>
$APPLY
    %y_view = buffer.view %y[%zero] : buffer -> view<[%rows]x$Gx32xf32>
    vector.store %r, %y_view[%row, %bl, %c0] : vector<32xf32>, view<[%rows]x$Gx32xf32>
  }
  kernel.return
}
'''
    center = ('''  %xlocal = vector.reduce<addf> %xv, %zero_f : vector<32xf32>, f32
  %xsum = kernel.workgroup.reduce<addf> %xlocal : f32
  %xmean = scalar.divf %xsum, %count : f32
  %xmeans = vector.splat %xmean : vector<32xf32>
  %xd = vector.subf %xv, %xmeans : vector<32xf32>
  %xc = scf.select %active, %xd, %zero32 : vector<32xf32>''' if ln else "  %xc = vector.addf %xv, %zero32 : vector<32xf32>")
    apply = {"ln": '''    %w_view = buffer.view %w[%zero] : buffer -> view<$Gx32xf32>
    %b_view = buffer.view %b[%zero] : buffer -> view<$Gx32xf32>
    %wv = vector.load %w_view[%bl, %c0] : view<$Gx32xf32> -> vector<32xf32>
    %bv = vector.load %b_view[%bl, %c0] : view<$Gx32xf32> -> vector<32xf32>
    %xw = vector.mulf %xn, %wv : vector<32xf32>
    %r = vector.addf %xw, %bv : vector<32xf32>''',
             "rmsw": '''    %w_view = buffer.view %w[%zero] : buffer -> view<$Gx32xf32>
    %wv = vector.load %w_view[%bl, %c0] : view<$Gx32xf32> -> vector<32xf32>
    %r = vector.mulf %xn, %wv : vector<32xf32>''',
             "rms": "    %r = vector.addf %xn, %zero32 : vector<32xf32>"}[mode]
    return name, T(src.replace("$CENTER", center).replace("$APPLY", apply), NAME=name, WARGS=wargs, G=G, GM1=G - 1, W=W,
                   EPS=repr(float(eps)), MAXROWS=MAXROWS)

# ---- elementwise over n = rows * width (flat), 256 threads x 4 values ----
EW_OPS = {
    # name: (extra args, body producing %r from %a [, %b])
    "add":       (", %b: buffer", "%r = scalar.addf %a, %bv : f32", True),          # y = x + b (same shape)
    "gelu_tanh": ("", "GELU_TANH", False),
    "gelu_erf":  ("", "GELU_ERF", False),
    "gate_gelu_tanh": (", %b: buffer", "GATE", True),                                # y = gelu_tanh(x) * b
    "gate_silu": (", %b: buffer", "GATE_SILU", True),                                # y = silu(x) * b
}
SILU_GATE = '''    %na = scalar.negf %a : f32
    %ea = scalar.expf<afn> %na : f32
    %one = scalar.constant 1.0 : f32
    %den = scalar.addf %ea, %one : f32
    %g = scalar.divf %a, %den : f32
    %r = scalar.mulf %g, %bv : f32'''
GELU_TANH = '''    %x3 = scalar.mulf %a, %a : f32
    %x3b = scalar.mulf %x3, %a : f32
    %k1 = scalar.constant 0.044715 : f32
    %inner0 = scalar.mulf %x3b, %k1 : f32
    %inner1 = scalar.addf %inner0, %a : f32
    %k2 = scalar.constant 1.5957691216057308 : f32
    %z = scalar.mulf %inner1, %k2 : f32
    %nz = scalar.negf %z : f32
    %ez = scalar.expf<afn> %nz : f32
    %one = scalar.constant 1.0 : f32
    %den = scalar.addf %ez, %one : f32
    %r = scalar.divf %a, %den : f32'''
# erf via Abramowitz-Stegun 7.1.26 is too coarse; use erf(x) = sign * (1 - t*exp(-x^2 + poly(t))) (Numerical Recipes erfc, 1.2e-7)
GELU_ERF = '''    %one = scalar.constant 1.0 : f32
    %half = scalar.constant 0.5 : f32
    %rs2 = scalar.constant 0.7071067811865476 : f32
    %u = scalar.mulf %a, %rs2 : f32
    %au = scalar.absf %u : f32
    %hz = scalar.mulf %au, %half : f32
    %tden = scalar.addf %hz, %one : f32
    %t = scalar.divf %one, %tden : f32
    %p9 = scalar.constant 0.17087277 : f32
    %p8 = scalar.constant -0.82215223 : f32
    %p7 = scalar.constant 1.48851587 : f32
    %p6 = scalar.constant -1.13520398 : f32
    %p5 = scalar.constant 0.27886807 : f32
    %p4 = scalar.constant -0.18628806 : f32
    %p3 = scalar.constant 0.09678418 : f32
    %p2 = scalar.constant 0.37409196 : f32
    %p1 = scalar.constant 1.00002368 : f32
    %p0 = scalar.constant -1.26551223 : f32
    %q8 = scalar.fmaf %t, %p9, %p8 : f32
    %q7 = scalar.fmaf %t, %q8, %p7 : f32
    %q6 = scalar.fmaf %t, %q7, %p6 : f32
    %q5 = scalar.fmaf %t, %q6, %p5 : f32
    %q4 = scalar.fmaf %t, %q5, %p4 : f32
    %q3 = scalar.fmaf %t, %q4, %p3 : f32
    %q2 = scalar.fmaf %t, %q3, %p2 : f32
    %q1 = scalar.fmaf %t, %q2, %p1 : f32
    %q0 = scalar.fmaf %t, %q1, %p0 : f32
    %u2 = scalar.mulf %au, %au : f32
    %e0 = scalar.subf %q0, %u2 : f32
    %e1 = scalar.expf<afn> %e0 : f32
    %erfc = scalar.mulf %t, %e1 : f32
    %erfa = scalar.subf %one, %erfc : f32
    %zf_e = scalar.constant 0.0 : f32
    %neg = scalar.cmpf olt, %u, %zf_e : f32
    %erfn = scalar.negf %erfa : f32
    %erf = scf.select %neg, %erfn, %erfa : f32
    %onep = scalar.addf %erf, %one : f32
    %hx = scalar.mulf %a, %half : f32
    %r = scalar.mulf %hx, %onep : f32'''

def ew(op):
    extra, body, has_b = EW_OPS[op]
    name = f"v_ew_{op}"
    if body == "GELU_TANH": body = GELU_TANH
    elif body == "GELU_ERF": body = GELU_ERF
    elif body == "GATE_SILU": body = SILU_GATE
    elif body == "GATE": body = GELU_TANH.replace("%r = scalar.divf %a, %den : f32", "%g = scalar.divf %a, %den : f32") + "\n    %r = scalar.mulf %g, %bv : f32"
    else: body = "    " + body
    src = '''kernel.def export("$NAME") @$NAME(%n: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c255 = index.constant 255 : index
  %n_up = index.add %n, %c255 : index
  %groups = index.div %n_up, %c256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%n_arg: index, %x: buffer$EXTRA, %y: buffer) {
  %n = index.assume %n_arg [range(%n_arg, 1, 268435456)] : index
  %c256 = index.constant 256 : index
  %gid = kernel.workgroup.id<x> : index
  %lid = kernel.workitem.id<x> : index
  %i = index.madd %gid, %c256, %lid : index
  %live = index.cmp ult, %i, %n : index
  scf.if %live {
    %bi = index.assume %i [lt(%i, %n)] : index
    %zero = index.constant 0 : offset
    %xv = buffer.view %x[%zero] : buffer -> view<[%n]xf32>
    %a = view.load %xv[%bi] : view<[%n]xf32> -> f32
$LOADB
$BODY
    %yv = buffer.view %y[%zero] : buffer -> view<[%n]xf32>
    view.store %r, %yv[%bi] : f32, view<[%n]xf32>
  }
  kernel.return
}
'''
    loadb = '''    %bview = buffer.view %b[%zero] : buffer -> view<[%n]xf32>
    %bv = view.load %bview[%bi] : view<[%n]xf32> -> f32''' if has_b else ""
    return name, T(src.replace("$BODY", body).replace("$LOADB", loadb), NAME=name, EXTRA=extra)

# ---- bias (per column) + optional activation + optional clamp: y[r, c] = act(x[r, c] + b[c]) ----
def bias_act(N, act):
    name = f"v_bias_{act}_{N}"
    body = {"none": "    %r = scalar.addf %a, %zf : f32", "gelu_tanh": GELU_TANH, "gelu_erf": GELU_ERF}[act]
    src = '''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cols = index.constant $N : index
  %cg = index.constant $CG : index
  kernel.launch.config workgroups(%rows, %cg, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %x: buffer, %bias: buffer, %y: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %c256 = index.constant 256 : index
  %cols = index.constant $N : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %cg = kernel.workgroup.id<y> : index
  %lid = kernel.workitem.id<x> : index
  %c = index.madd %cg, %c256, %lid : index
  %live = index.cmp ult, %c, %cols : index
  scf.if %live {
    %bc = index.assume %c [lt(%c, %cols)] : index
    %zero = index.constant 0 : offset
    %zf = scalar.constant 0.0 : f32
    %xv = buffer.view %x[%zero] : buffer -> view<[%rows]x$Nxf32>
    %bv = buffer.view %bias[%zero] : buffer -> view<$Nxf32>
    %x0 = view.load %xv[%row, %bc] : view<[%rows]x$Nxf32> -> f32
    %b0 = view.load %bv[%bc] : view<$Nxf32> -> f32
    %a = scalar.addf %x0, %b0 : f32
$BODY
    %yv = buffer.view %y[%zero] : buffer -> view<[%rows]x$Nxf32>
    view.store %r, %yv[%row, %bc] : f32, view<[%rows]x$Nxf32>
  }
  kernel.return
}
'''
    return name, T(src.replace("$BODY", body), NAME=name, N=N, MAXROWS=MAXROWS, CG=(N + 255) // 256)

# ---- linear layers: row-scaled F16 activations x WMMA GEMM (the starter's gen_gemm, rows padded to 64) ----
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.dirname(_HERE))          # the starter (or kit) directory: gen_gemm.py
import gen_gemm as _gg                                # noqa: E402
import gen_gemm_rdna4 as _rdna4                       # noqa: E402  gfx12 twins of the WMMA kernels (LOOM_RDNA4=0: none)

# Projector weights are F16 / BF16 / F32: add those formats to gen_gemm's F16 staging.
_DEQ = {
    "f16": ("""
      %{o}_two_b = index.constant 2 : offset
      %{o}_col_bytes = index.scale %w_col, %{o}_two_b : index, offset -> offset
      %{o}_origin = index.add %w_row_origin, %{o}_col_bytes : offset
      %{o}_view = buffer.view %{w}[%{o}_origin] : buffer -> view<16xf16>
      %{o} = vector.load %{o}_view[0] : view<16xf16> -> vector<16xf16>""", 64),
    "bf16": ("""
      %{o}_two_b = index.constant 2 : offset
      %{o}_col_bytes = index.scale %w_col, %{o}_two_b : index, offset -> offset
      %{o}_origin = index.add %w_row_origin, %{o}_col_bytes : offset
      %{o}_view = buffer.view %{w}[%{o}_origin] : buffer -> view<16xbf16>
      %{o}_raw = vector.load %{o}_view[0] : view<16xbf16> -> vector<16xbf16>
      %{o}_wide = vector.extf %{o}_raw : vector<16xbf16> to vector<16xf32>
      %{o} = vector.fptrunc %{o}_wide : vector<16xf32> to vector<16xf16>""", 64),
    "f32": ("""
      %{o}_four_b = index.constant 4 : offset
      %{o}_col_bytes = index.scale %w_col, %{o}_four_b : index, offset -> offset
      %{o}_origin = index.add %w_row_origin, %{o}_col_bytes : offset
      %{o}_view = buffer.view %{w}[%{o}_origin] : buffer -> view<16xf32>
      %{o}_wide = vector.load %{o}_view[0] : view<16xf32> -> vector<16xf32>
      %{o} = vector.fptrunc %{o}_wide : vector<16xf32> to vector<16xf16>""", 128),
}
for _f, (_code, _bytes) in _DEQ.items():
    _gg.FMT.setdefault(_f, dict(block_bytes=_bytes, block_values=32))
_base_dequant16 = _gg.dequant16
def _dequant16(fmt, w, view_name, out):
    if fmt in _DEQ:
        return _DEQ[fmt][0].replace("{o}", out).replace("{w}", w)
    return _base_dequant16(fmt, w, view_name, out)
_gg.dequant16 = _dequant16

def gemm_any(fmt, K, N):
    """Y[rows, N] = inverse_scale[row] * X16[rows, K] . W[N, K]^T for shapes the WMMA GEMM cannot tile
    (K or N not a multiple of 64; Qwen3-VL/Qwen3.8 encoder FFN: 1152 x 4304). A workgroup computes 16 rows x 64
    columns (one lane per column, 16 row accumulators), reading 8 f16 values of a weight row per step and reusing
    them for the 16 rows; the encoder runs once per image, so this only has to be reasonable, not peak."""
    VK = 8 if K % 8 == 0 else 4   # values per load step (Qwen2.5-VL encoder FFN: K = 3420)
    assert fmt in ("f16", "bf16") and K % VK == 0, (fmt, K)
    name = f"v_gemm_any_{fmt}_{K}x{N}"
    R = 16
    accs = ", ".join(f"%a{r} = %zf : f32" for r in range(R))
    types = ", ".join(["f32"] * R)
    L = [T('''kernel.def export("$NAME") @$NAME(%rows: index, %n: index) {
  %c1 = index.constant 1 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %rp = index.add %rows, %c15 : index
  %row_tiles = index.div %rp, %c16 : index
  %ncst = index.constant $N : index
  %np = index.add %ncst, %c63 : index
  %col_tiles = index.div %np, %c64 : index
  kernel.launch.config workgroups(%row_tiles, %col_tiles, %c1) workgroup_size(%c64, %c1, %c1) : index
} launch(%rows_arg: index, %k_arg: index, %n_arg: index, %x: buffer, %scales: buffer, %w: buffer, %y: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c64 = index.constant 64 : index
  %ck = index.constant $K : index
  %cn = index.constant $N : index
  %zf = scalar.constant 0.0 : f32
  %rt_id = kernel.workgroup.id<x> : index
  %ct_id = kernel.workgroup.id<y> : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 63)] : index
  %col0 = index.mul %ct_id, %c64 : index
  %col = index.add %col0, %lane : index
  %col_live = index.cmp ult, %col, %cn : index
  %nlast = index.constant $NM1 : index
  %colc = index.min %col, %nlast : index
  %wcol = index.assume %colc [range(%colc, 0, $NM1)] : index
  %row0 = index.mul %rt_id, %c16 : index
  %x_view = buffer.view %x[%zero] : buffer -> view<[%rows]x$Kxf16>
  %w_view = buffer.view %w[%zero] : buffer -> view<$Nx$Kx$FMT>
  %s_view = buffer.view %scales[%zero] : buffer -> view<[%rows]x2xf32>
  %rlast = index.sub %rows, %c1 : index''', NAME=name, N=N, K=K, NM1=N - 1, MAXROWS=MAXROWS, FMT=fmt)]
    L.append(f"  {', '.join(f'%r{r}' for r in range(R))} = scf.for %kk = [%c0 to %ck step %c8]({accs}) -> ({types}) {{")
    L.append(T('''    %bk = index.assume %kk [range(%kk, 0, $KM8), multiple_of(%kk, 8)] : index
    %wh = vector.load %w_view[%wcol, %bk] : view<$Nx$Kx$FMT> -> vector<8x$FMT>
    %wv = vector.extf %wh : vector<8x$FMT> to vector<8xf32>''', KM8=K - VK, N=N, K=K, FMT=fmt))
    for r in range(R):
        L.append(T('''    %ri$r = index.constant $r : index
    %rr$r = index.add %row0, %ri$r : index
    %rc$r = index.min %rr$r, %rlast : index
    %rb$r = index.assume %rc$r [lt(%rc$r, %rows)] : index
    %xh$r = vector.load %x_view[%rb$r, %bk] : view<[%rows]x$Kxf16> -> vector<8xf16>
    %xv$r = vector.extf %xh$r : vector<8xf16> to vector<8xf32>
    %d$r = vector.dotf<reassoc|contract> %wv, %xv$r, %zf : vector<8xf32>, vector<8xf32>, f32
    %n$r = scalar.addf %a$r, %d$r : f32''', r=r, K=K))
    L.append(f"    scf.yield {', '.join(f'%n{r}' for r in range(R))} : {types}\n  }}")
    L.append("  %y_view = buffer.view %y[%zero] : buffer -> view<[%rows]x" + str(N) + "xf32>")
    for r in range(R):
        L.append(T('''  %ro$r = index.constant $r : index
  %orow$r = index.add %row0, %ro$r : index
  %olive$r = index.cmp ult, %orow$r, %rows : index
  %ok$r = scalar.andi %olive$r, %col_live : i1
  scf.if %ok$r {
    %ob$r = index.assume %orow$r [lt(%orow$r, %rows)] : index
    %inv$r = view.load %s_view[%ob$r, %c1] : view<[%rows]x2xf32> -> f32
    %val$r = scalar.mulf %r$r, %inv$r : f32
    view.store %val$r, %y_view[%ob$r, %wcol] : f32, view<[%rows]x$Nxf32>
  }''', r=r, N=N))
    L.append("  kernel.return\n}\n")
    src = "\n".join(L)
    if VK == 4:
        src = (src.replace("%c8 = index.constant 8 : index", "%c8 = index.constant 4 : index").replace("multiple_of(%kk, 8)", "multiple_of(%kk, 4)")
               .replace("vector<8x", "vector<4x"))
    return name, src


def _sub1(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)

def gemm_edge(fmt, K, N):
    """The WMMA GEMM (gen_gemm's 64x64 tile, rows a multiple of 64) for K a multiple of 16 and any N: the last K step stages
    zeros past K (x and w), weight rows past N are clamped to row N-1 (their columns are never stored), and the last column
    tile goes through workgroup memory with a per-column mask. Same launch signature as gemm / gemm_any. SigLIP / Qwen-VL
    encoder FFN 1152 x 4304 and 4304 x 1152: 6.5 + 22.9 ms per layer on gemm_any (5 tiles, DevLab kbench 46552067589)."""
    assert K % 16 == 0 and fmt in _DEQ, (fmt, K)
    base = f"{_gg.PREFIX}_gemm_{fmt}_store"; name = f"v_gemm_edge_{fmt}_{K}x{N}"
    NP = -(-N // 64) * 64; KS = -(-K // 64)
    s = _gg.gemm(fmt, "store").replace(base, name)
    s = s.replace("range(%rows_arg, 64, 8192)", f"range(%rows_arg, 64, {MAXROWS})")
    s = re.sub(r"%k = index.assume %k_arg \[[^\]]*\] : index", f"%k = index.constant {K} : index", s)
    s = re.sub(r"%n = index.assume %n_arg \[[^\]]*\] : index", f"%n = index.constant {NP} : index\n  %nreal = index.constant {N} : index\n  %nlast = index.constant {N - 1} : index", s)
    s = _sub1(s, "  %out_tiles = index.div %n, %c64 : index", f"  %out_tiles = index.constant {NP // 64} : index")
    # row stride in bytes: K values of the format (gen_gemm's blocks of 32 assume K % 32 == 0)
    vb = {"f16": 2, "bf16": 2, "f32": 4}[fmt]
    s = re.sub(r"  %blocks = index.div %k, %c\d+ : index\n  %row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset",
               f"  %row_bytes = index.constant {K * vb} : offset", s)
    assert f"%row_bytes = index.constant {K * vb}" in s
    s = _sub1(s, "%y_layout = encoding.layout.strided [%n, %c1]", "%y_layout = encoding.layout.strided [%nreal, %c1]")
    s = _sub1(s, "%tile_first = index.madd %row_origin, %n, %out_origin", "%tile_first = index.madd %row_origin, %nreal, %out_origin")
    s = _sub1(s, "  %bounded_w_out_row = index.assume %w_out_row [lt(%w_out_row, %n)] : index",
              "  %w_out_clamped = index.min %w_out_row, %nlast : index\n  %bounded_w_out_row = index.assume %w_out_clamped [lt(%w_out_clamped, %nreal)] : index")
    s = _sub1(s, "  %k_steps = index.div %k, %c64 : index", f"  %k_steps = index.constant {KS} : index")
    if K % 64:   # the last step: 16-value chunks at or past K stage zeros
        i0 = s.index("    %x_half = vector.load %x_view")
        i1 = s.index("    vector.store %deq0, %w_stage_view")
        body = s[i0:i1]
        body = body.replace("    vector.store %x_half, %x_stage_view[%stage_row, %stage_col] : vector<16xf16>, view<64x72xf16>\n", "")
        body = body.replace("    %w_col = index.add %k_origin, %stage_col : index\n", "")
        xl, wl = body.split("\n", 1)   # the x load (one line), then the weight dequant
        ind = lambda t: "\n".join("  " + l if l.strip() else l for l in t.split("\n"))
        z = "      %z16{0} = vector.splatf 0.0 : vector<16xf16>\n      scf.yield %z16{0} : vector<16xf16>\n"
        # two single-result ifs (the gfx12 twin pass rejects a "vector<16xf16>, vector<16xf16>" type pair)
        new = ("    %w_col = index.add %k_origin, %stage_col : index\n"
               "    %k_live = index.cmp ult, %x_col, %k : index\n"
               "    %x_half = scf.if %k_live -> (vector<16xf16>) {\n" + ind(xl.replace("%x_half = ", "%x_half_l = ")) + "\n"
               "      scf.yield %x_half_l : vector<16xf16>\n    } else {\n" + z.format("x") + "    }\n"
               "    %deq0 = scf.if %k_live -> (vector<16xf16>) {\n" + ind(wl.replace("%deq0 = ", "%deq0_l = ")) +
               "      scf.yield %deq0_l : vector<16xf16>\n    } else {\n" + z.format("w") + "    }\n"
               "    vector.store %x_half, %x_stage_view[%stage_row, %stage_col] : vector<16xf16>, view<64x72xf16>\n")
        s = s[:i0] + new + s[i1:]
    if N % 64:   # the last column tile: through workgroup memory, columns < N only
        st = ('''  vector.fragment.store<result> %a0, %y_view[%bounded_wave_row, %bounded_wave_out] shape [%c16, %c16] : vector<8xf32>, view<64x64xf32, %y_layout>
  vector.fragment.store<result> %a1, %y_view[%bounded_wave_row, %wave_out1] shape [%c16, %c16] : vector<8xf32>, view<64x64xf32, %y_layout>
''')
        s = _sub1(s, st, f'''  %tile_end = index.add %out_origin, %c64 : index
  %full_tile = index.cmp ule, %tile_end, %nreal : index
  scf.if %full_tile {{
{st}  }} else {{
    %pt_bytes = index.constant 16384 : offset
    %pt = buffer.alloca<workgroup> align(16) %pt_bytes : buffer
    %pt_view = buffer.view %pt[%origin] : buffer -> view<64x64xf32>
    vector.fragment.store<result> %a0, %pt_view[%bounded_wave_row, %bounded_wave_out] shape [%c16, %c16] : vector<8xf32>, view<64x64xf32>
    vector.fragment.store<result> %a1, %pt_view[%bounded_wave_row, %wave_out1] shape [%c16, %c16] : vector<8xf32>, view<64x64xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %yg = buffer.view %y[%origin] : buffer -> view<[%rows]x{N}xf32>
    %prow = index.add %row_origin, %stage_row : index
    %bprow = index.assume %prow [lt(%prow, %rows)] : index
    scf.for %j = [%c0 to %c16 step %c1] {{
      %pc = index.add %stage_col, %j : index
      %bpc = index.assume %pc [range(%pc, 0, 63)] : index
      %gc = index.add %out_origin, %bpc : index
      %glive = index.cmp ult, %gc, %nreal : index
      scf.if %glive {{
        %bgc = index.assume %gc [lt(%gc, %nreal)] : index
        %pv = view.load %pt_view[%stage_row, %bpc] : view<64x64xf32> -> f32
        view.store %pv, %yg[%bprow, %bgc] : f32, view<[%rows]x{N}xf32>
      }}
    }}
  }}
''')
    return name, _rdna4.with_twins(s)

def gemm_tile(fmt, K, N, rows_tile):
    """gen_gemm's 128-row (128 x 128 tiles) or 256-row (256 x 128 tiles) WMMA GEMM on a projector weight: rows a multiple
    of rows_tile, N of 128, K of 64 (timing candidates for the encoder's 64x64-tile gemm)."""
    assert K % 64 == 0 and N % 128 == 0 and rows_tile in (128, 256)
    t = (_gg.gemm_big256 if rows_tile == 256 else _gg.gemm_big)(fmt, "store")
    base = f"{_gg.PREFIX}_gemm_{fmt}_store_m{rows_tile}"; name = f"v_gemm_{fmt}_store_m{rows_tile}_{K}x{N}"
    t = t.replace(base, name).replace(f"range(%rows_arg, {rows_tile}, 8192)", f"range(%rows_arg, {rows_tile}, {MAXROWS})")
    return name, t   # gfx11 only (a timing candidate; gen_gemm emits these kernels' gfx12 twins its own way)

def gemm(fmt, K, N, mode="store"):
    """Shape-specialized GEMM: Y[rows, N] (+)= X16[rows, K] . W[N, K]^T; rows a multiple of 64.
    Shapes the 64-aligned WMMA tiles cannot cover (K or N not a multiple of 64): gemm_edge when K is a multiple of 16
    and VISION_GEMM_EDGE=1 (choice vision.gemm.edge), else gemm_any (same launch signature)."""
    if (K % 64 or N % 64) and mode == "store":
        if K % 16 == 0 and fmt in _DEQ and _os.environ.get("VISION_GEMM_EDGE", "0") == "1":
            return gemm_edge(fmt, K, N)
        return gemm_any(fmt, K, N)
    assert K % 64 == 0 and N % 64 == 0, (K, N)
    base = f"{_gg.PREFIX}_gemm_{fmt}_{mode}"; name = f"v_gemm_{fmt}_{mode}_{K}x{N}"
    s = _gg.gemm(fmt, mode).replace(base, name)
    s = s.replace("range(%rows_arg, 64, 8192)", f"range(%rows_arg, 64, {MAXROWS})")
    s = re.sub(r"%k = index.assume %k_arg \[[^\]]*\] : index", f"%k = index.constant {K} : index", s)
    s = re.sub(r"%n = index.assume %n_arg \[[^\]]*\] : index", f"%n = index.constant {N} : index", s)
    # the config region computes tiles from %n: make it constant too
    s = s.replace("  %out_tiles = index.div %n, %c64 : index", f"  %n_const = index.constant {N} : index\n  %out_tiles = index.div %n_const, %c64 : index", 1)
    return name, _rdna4.with_twins(s)

def row_scale(K=8):
    """Row-scaled F16 copy of rows K wide (K a multiple of 8; else a variant for multiples of 4)."""
    m = 8 if K % 8 == 0 else 4
    name = "v_row_scale_f16" + ("" if m == 8 else "_k4")
    src = ROW_SCALE.replace("g_row_scale_f16", name).replace("[range(%k_arg, 256, 65536), multiple_of(%k_arg, 256)]", f"[range(%k_arg, {m}, 65536), multiple_of(%k_arg, {m})]")
    return name, src

ROW_SCALE = open(_os.path.join(_HERE, "row_scale.loom")).read()

def row_scale_vec(K):
    """row_scale's row-scaled F16 copy of rows K wide (K a multiple of 8), 8 contiguous values per thread and step instead of
    one: the same max |x|, scale and per-element rounding (choice vision.fuse)."""
    assert K % 8 == 0
    name = f"v_row_scale_f16_v8_{K}"
    s = ROW_SCALE.replace("g_row_scale_f16", name)
    s = _sub1(s, "%k = index.assume %k_arg [range(%k_arg, 256, 65536), multiple_of(%k_arg, 256)] : index", f"%k = index.constant {K} : index")
    s = _sub1(s, "  %c256 = index.constant 256 : index\n  %zero_f", "  %c256 = index.constant 256 : index\n  %c8 = index.constant 8 : index\n"
              "  %c2048 = index.constant 2048 : index\n  %lane8 = index.mul %lane, %c8 : index\n  %zero_f")
    s = _sub1(s, """  %local = scf.for %c = [%lane to %k step %c256](%m = %zero_f : f32) -> (f32) {
    %bc = index.assume %c [lt(%c, %k)] : index
    %v = view.load %x_view[%row, %bc] : view<[%rows]x[%k]xf32> -> f32
    %a = scalar.absf %v : f32
    %n = scalar.maxnumf %m, %a : f32
    scf.yield %n : f32
  }""", """  %local = scf.for %c = [%lane8 to %k step %c2048](%m = %zero_f : f32) -> (f32) {
    %bc = index.assume %c [lt(%c, %k), multiple_of(%c, 8)] : index
    %v = vector.load %x_view[%row, %bc] : view<[%rows]x[%k]xf32> -> vector<8xf32>
    %a = vector.absf %v : vector<8xf32>
    %n = vector.reduce<maxnumf> %a, %m : vector<8xf32>, f32
    scf.yield %n : f32
  }""")
    s = _sub1(s, """  scf.for %c = [%lane to %k step %c256] {
    %bc = index.assume %c [lt(%c, %k)] : index
    %v = view.load %x_view[%row, %bc] : view<[%rows]x[%k]xf32> -> f32
    %sv = scalar.mulf %v, %scale : f32
    %hv = scalar.fptrunc %sv : f32 to f16
    view.store %hv, %h_view[%row, %bc] : f16, view<[%rows]x[%k]xf16>
  }""", """  %scale8 = vector.splat %scale : vector<8xf32>
  scf.for %c = [%lane8 to %k step %c2048] {
    %bc = index.assume %c [lt(%c, %k), multiple_of(%c, 8)] : index
    %v = vector.load %x_view[%row, %bc] : view<[%rows]x[%k]xf32> -> vector<8xf32>
    %sv = vector.mulf %v, %scale8 : vector<8xf32>
    %hv = vector.fptrunc %sv : vector<8xf32> to vector<8xf16>
    vector.store %hv, %h_view[%row, %bc] : vector<8xf16>, view<[%rows]x[%k]xf16>
  }""")
    return name, s

# ---- fused encoder linears (choice vision.fuse): the bias, the activation and the residual add in the GEMM's epilogue ----
EPI = ("bias", "bias_gelu_tanh", "bias_gelu_erf", "bias_acc")

def _vec_act(act, a, r, n=8):
    """Vector lines computing {r} = act({a}) on vector<n x f32>, op for op GELU_TANH / GELU_ERF (bias_act's scalar body),
    so a fused epilogue rounds each element as the bias_act kernel it replaces."""
    V = f"vector<{n}xf32>"
    if act == "gelu_tanh":
        return f'''  {r}_x3 = vector.mulf {a}, {a} : {V}
  {r}_x3b = vector.mulf {r}_x3, {a} : {V}
  {r}_k1 = vector.splatf 0.044715 : {V}
  {r}_i0 = vector.mulf {r}_x3b, {r}_k1 : {V}
  {r}_i1 = vector.addf {r}_i0, {a} : {V}
  {r}_k2 = vector.splatf 1.5957691216057308 : {V}
  {r}_z = vector.mulf {r}_i1, {r}_k2 : {V}
  {r}_nz = vector.negf {r}_z : {V}
  {r}_ez = vector.expf<afn> {r}_nz : {V}
  {r}_one = vector.splatf 1.0 : {V}
  {r}_den = vector.addf {r}_ez, {r}_one : {V}
  {r} = vector.divf {a}, {r}_den : {V}
'''
    assert act == "gelu_erf", act
    L = [f"  {r}_one = vector.splatf 1.0 : {V}", f"  {r}_half = vector.splatf 0.5 : {V}", f"  {r}_rs2 = vector.splatf 0.7071067811865476 : {V}",
         f"  {r}_u = vector.mulf {a}, {r}_rs2 : {V}", f"  {r}_au = vector.absf {r}_u : {V}", f"  {r}_hz = vector.mulf {r}_au, {r}_half : {V}",
         f"  {r}_tden = vector.addf {r}_hz, {r}_one : {V}", f"  {r}_t = vector.divf {r}_one, {r}_tden : {V}"]
    P = {9: 0.17087277, 8: -0.82215223, 7: 1.48851587, 6: -1.13520398, 5: 0.27886807, 4: -0.18628806, 3: 0.09678418,
         2: 0.37409196, 1: 1.00002368, 0: -1.26551223}
    for i in range(9, -1, -1):
        L.append(f"  {r}_p{i} = vector.splatf {P[i]} : {V}")
    prev = f"{r}_p9"
    for i in range(8, -1, -1):
        L.append(f"  {r}_q{i} = vector.fmaf {r}_t, {prev}, {r}_p{i} : {V}"); prev = f"{r}_q{i}"
    L += [f"  {r}_u2 = vector.mulf {r}_au, {r}_au : {V}", f"  {r}_e0 = vector.subf {r}_q0, {r}_u2 : {V}", f"  {r}_e1 = vector.expf<afn> {r}_e0 : {V}",
          f"  {r}_erfc = vector.mulf {r}_t, {r}_e1 : {V}", f"  {r}_erfa = vector.subf {r}_one, {r}_erfc : {V}", f"  {r}_zf = vector.splatf 0.0 : {V}",
          f"  {r}_neg = vector.cmpf olt, {r}_u, {r}_zf : {V} -> vector<{n}xi1>", f"  {r}_erfn = vector.negf {r}_erfa : {V}",
          f"  {r}_erf = vector.select {r}_neg, {r}_erfn, {r}_erfa : {V}",
          f"  {r}_onep = vector.addf {r}_erf, {r}_one : {V}", f"  {r}_hx = vector.mulf {a}, {r}_half : {V}", f"  {r} = vector.mulf {r}_hx, {r}_onep : {V}"]
    return "\n".join(L) + "\n"

def _bias_stage(TN, N, frs):
    """Lines staging bias[out_origin .. +TN] (0 past N) in every row of a 16 x TN workgroup tile (before the epilogue's
    barrier), and the lines reading result fragments [(name, column)] of it (after the barrier)."""
    per = 16 * TN // 256
    s = f'''  %bt_bytes = index.constant {16 * TN * 4} : offset
  %bt = buffer.alloca<workgroup> align(16) %bt_bytes : buffer
  %bt_view = buffer.view %bt[%origin] : buffer -> view<16x{TN}xf32>
  %bt_per = index.constant {per} : index
  %bt_lanes = index.constant {TN // per} : index
  %bt_row = index.div %workitem, %bt_lanes : index
  %bt_q = index.rem %workitem, %bt_lanes : index
  %bt_col = index.mul %bt_q, %bt_per : index
  %bt_g = index.add %out_origin, %bt_col : index
  %bt_nreal = index.constant {N} : index
  %bt_live = index.cmp ult, %bt_g, %bt_nreal : index
  %bt_v = scf.if %bt_live -> (vector<{per}xf32>) {{
    %bt_gb = index.assume %bt_g [lt(%bt_g, %bt_nreal)] : index
    %bt_src = buffer.view %bias[%origin] : buffer -> view<{N}xf32>
    %bt_ld = vector.load %bt_src[%bt_gb] : view<{N}xf32> -> vector<{per}xf32>
    scf.yield %bt_ld : vector<{per}xf32>
  }} else {{
    %bt_z = vector.splatf 0.0 : vector<{per}xf32>
    scf.yield %bt_z : vector<{per}xf32>
  }}
  %bt_rb = index.assume %bt_row [range(%bt_row, 0, 15)] : index
  vector.store %bt_v, %bt_view[%bt_rb, %bt_col] : vector<{per}xf32>, view<16x{TN}xf32>
'''
    after = "".join(f"  {f} = vector.fragment.load<result> %bt_view[%c0, {col}] shape [%c16, %c16] : view<16x{TN}xf32> -> vector<8xf32>\n"
                    for f, col in frs)
    return s, after

def gemm_epi(fmt, K, N, epi, rows_tile=64, KW=None, NP=None, TN=128):
    """Y = act(X16[rows, K] . W[N, KW]^T * row inverse scale + bias) (epi bias / bias_gelu_tanh / bias_gelu_erf), or
    Y += X16 . W^T * row inverse scale + bias (bias_acc: the residual add), with the bias, activation and add in the WMMA
    GEMM's epilogue: one launch instead of GEMM + bias_act (+ ew add), each element rounded as by those kernels.
    rows_tile 64: gen_gemm.gemm's 64 x 64 tile; 128: gen_gemm.gemm_big's 128 x TN tile with register prefetch.
    Edges without gemm_edge's per-step masks: an output width N < NP (NP a multiple of the tile) stages zero weight rows
    and a zero bias past N, so Y's columns N..NP are exactly 0 (also after GELU) and Y (row stride NP) is the next GEMM's
    K-padded input; KW < K (KW a multiple of 16) clamps weight columns to KW - 16 against activation columns that are 0.
    Launch (rows, K, NP, x16, scales, w, bias, y) over (rows, NP)."""
    assert epi in EPI and fmt in _DEQ and rows_tile in (64, 128)
    KW = KW or K; NP = NP or N
    tn = 64 if rows_tile == 64 else TN
    assert K % 64 == 0 and KW % 16 == 0 and KW <= K and N <= NP and NP % tn == 0, (K, KW, N, NP, tn)
    mode = "acc" if epi == "bias_acc" else "store"
    act = {"bias_gelu_tanh": "gelu_tanh", "bias_gelu_erf": "gelu_erf"}.get(epi)
    name = (f"v_gemm_{fmt}_{epi}_m{rows_tile}" + (f"t{tn}" if rows_tile == 128 and tn != 128 else "") + f"_{KW}x{N}"
            + (f"_k{K}" if K != KW else "") + (f"_n{NP}" if NP != N else ""))
    vb = {"f16": 2, "bf16": 2, "f32": 4}[fmt]
    if rows_tile == 64:
        s = _gg.gemm(fmt, mode).replace(f"{_gg.PREFIX}_gemm_{fmt}_{mode}", name)
        s = _sub1(s, "range(%rows_arg, 64, 8192)", f"range(%rows_arg, 64, {MAXROWS})")
    else:
        s = _gg.gemm_big(fmt, mode, tn=tn).replace(f"{_gg.PREFIX}_gemm_{fmt}_{mode}_m128", name)
        s = _sub1(s, "range(%rows_arg, 128, 8192)", f"range(%rows_arg, 128, {MAXROWS})")
    s, nk = re.subn(r"%k = index.assume %k_arg \[[^\]]*\] : index", f"%k = index.constant {K} : index", s); assert nk == 1
    s, nn = re.subn(r"%n = index.assume %n_arg \[[^\]]*\] : index", f"%n = index.constant {NP} : index", s); assert nn == 1
    s = _sub1(s, "  %blocks = index.div %k, %c32 : index\n  %row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset\n",
              f"  %row_bytes = index.constant {KW * vb} : offset\n")
    s = _sub1(s, "%w: buffer, %y: buffer) {", "%w: buffer, %bias: buffer, %y: buffer) {")
    if N < NP:   # weight rows past N: a clamped address, zeros staged
        z = f"  %w_nlast = index.constant {N - 1} : index\n  %w_nreal = index.constant {N} : index\n  %w_zero16 = vector.splatf 0.0 : vector<16xf16>\n"
        if rows_tile == 64:
            s = _sub1(s, "  %bounded_w_out_row = index.assume %w_out_row [lt(%w_out_row, %n)] : index\n",
                      z + "  %w_row_live = index.cmp ult, %w_out_row, %w_nreal : index\n  %w_out_cl = index.min %w_out_row, %w_nlast : index\n"
                      "  %bounded_w_out_row = index.assume %w_out_cl [lt(%w_out_cl, %n)] : index\n")
        else:
            s = _sub1(s, "  %w_out_row = index.assume %w_out_row_value [lt(%w_out_row_value, %n)] : index\n",
                      z + "  %w_row_live = index.cmp ult, %w_out_row_value, %w_nreal : index\n  %w_out_cl = index.min %w_out_row_value, %w_nlast : index\n"
                      "  %w_out_row = index.assume %w_out_cl [lt(%w_out_cl, %n)] : index\n")
        s, nz = re.subn(r"    vector\.store (%(?:deq|dq)\w+), %w_stage_view",
                        lambda m: f"    {m.group(1)}_z = scf.select %w_row_live, {m.group(1)}, %w_zero16 : vector<16xf16>\n    vector.store {m.group(1)}_z, %w_stage_view", s)
        assert nz >= 1
    if KW < K:   # weight columns past KW: clamped (the activation's columns there are 0)
        s = _sub1(s, "  %origin = index.constant 0 : offset\n", f"  %origin = index.constant 0 : offset\n  %kw_last16 = index.constant {KW - 16} : index\n")
        if rows_tile == 64:
            s = _sub1(s, "    %w_col = index.add %k_origin, %stage_col : index\n",
                      "    %w_col_raw = index.add %k_origin, %stage_col : index\n    %w_col = index.min %w_col_raw, %kw_last16 : index\n")
        else:
            s, nc = re.subn(r"(%wcol_\d+_\d+\w*) = index\.add (\S+), (\S+) : index",
                            lambda m: f"{m.group(1)}_raw = index.add {m.group(2)}, {m.group(3)} : index\n    {m.group(1)} = index.min {m.group(1)}_raw, %kw_last16 : index", s)
            assert nc >= 3
    bar = "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    def ep(src, dst):   # dst = act(src + bias fragment): lines
        return (_vec_act(act, src + "_b", dst) if act else f"  {dst} = vector.addf {src}_b, %zero8 : vector<8xf32>\n")
    if rows_tile == 64:
        pre, post = _bias_stage(64, N, [("%bf0", "%bounded_wave_out"), ("%bf1", "%wave_out1")])
        s = _sub1(s, bar + "  %inv_frag = vector.fragment.load<result>", pre + bar + post + "  %inv_frag = vector.fragment.load<result>")
        tail = "".join(f"  %a{i}_b = vector.addf %a{i}, %bf{i} : vector<8xf32>\n" + ep(f"%a{i}", f"%a{i}_e") for i in range(2))
        s = _sub1(s, "  %a1 = vector.mulf %a1_raw, %inv_frag : vector<8xf32>\n", "  %a1 = vector.mulf %a1_raw, %inv_frag : vector<8xf32>\n" + tail)
        if mode == "store":
            for i in range(2):
                s = _sub1(s, f"vector.fragment.store<result> %a{i}, %y_view", f"vector.fragment.store<result> %a{i}_e, %y_view")
        else:
            for i in range(2):
                s, na = re.subn(rf"(%\w+) = vector\.addf (%\w+), %a{i} : vector<8xf32>", rf"\1 = vector.addf \2, %a{i}_e : vector<8xf32>", s)
                assert na == 1, (i, na)
    else:
        cfr = tn // 2 // 16
        cols = "".join(f"  %bc{c}_c = index.constant {c * 16} : index\n  %bc{c} = index.add %wave_col, %bc{c}_c : index\n" for c in range(cfr))
        pre, post = _bias_stage(tn, N, [(f"%bf{c}", f"%bc{c}") for c in range(cfr)])
        s = _sub1(s, bar + "  %inv0 = vector.fragment.load<result>", pre + bar + cols + post + "  %inv0 = vector.fragment.load<result>")
        for r in range(2):
            for c in range(cfr):
                line = f"  %v{r}{c}_s = vector.mulf %o0r{r}c{c}, %inv{r} : vector<8xf32>\n"
                s = _sub1(s, line, line + f"  %v{r}{c}_s_b = vector.addf %v{r}{c}_s, %bf{c} : vector<8xf32>\n" + ep(f"%v{r}{c}_s", f"%v{r}{c}_e"))
                s, nv = re.subn(rf"  %v{r}{c} = vector\.addf (%\w+), %v{r}{c}_s : vector<8xf32>", rf"  %v{r}{c} = vector.addf \1, %v{r}{c}_e : vector<8xf32>", s)
                if mode == "store":
                    s, nv = re.subn(rf"  %v{r}{c} = vector\.addf %v{r}{c}_s, %zero8 : vector<8xf32>", rf"  %v{r}{c} = vector.addf %v{r}{c}_e, %zero8 : vector<8xf32>", s)
                assert nv == 1, (r, c, mode)
    return name, _rdna4.with_twins(s)

def norm_scale(W, eps):
    """LayerNorm (w, b) of each row straight into the row-scaled F16 GEMM operand: norm()'s values, then row_scale's
    power-of-two scale from the row's max |value|, op for op, so x16 and the scales equal norm + row_scale's (choice
    vision.fuse). Launch (rows, x, w, b, scales, x16) over the GEMM's padded rows."""
    _, src = norm(W, "ln", eps)
    G = W // 32
    name = f"v_norm_ln_scale_{W}"
    src = src.replace(f"v_norm_ln_{W}", name)
    src = _sub1(src, "%b: buffer, %y: buffer) {", "%b: buffer, %scales: buffer, %x16: buffer) {")
    i = src.index("  scf.if %active {\n"); j = src.index("  kernel.return")
    new = f'''  %r_all = scf.if %active -> (vector<32xf32>) {{
    %bl = index.assume %lane [range(%lane, 0, {G - 1})] : index
    %xn = vector.mulf %xc, %invs : vector<32xf32>
    %w_view = buffer.view %w[%zero] : buffer -> view<{G}x32xf32>
    %b_view = buffer.view %b[%zero] : buffer -> view<{G}x32xf32>
    %wv = vector.load %w_view[%bl, %c0] : view<{G}x32xf32> -> vector<32xf32>
    %bv = vector.load %b_view[%bl, %c0] : view<{G}x32xf32> -> vector<32xf32>
    %xw = vector.mulf %xn, %wv : vector<32xf32>
    %r = vector.addf %xw, %bv : vector<32xf32>
    scf.yield %r : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
  %r_abs = vector.absf %r_all : vector<32xf32>
  %m_local = vector.reduce<maxnumf> %r_abs, %zero_f : vector<32xf32>, f32
  %maximum = kernel.workgroup.reduce<maxnumf> %m_local : f32
  %bits = scalar.bitcast %maximum : f32 to i32
  %c23 = scalar.constant 23 : i32
  %c255 = scalar.constant 255 : i32
  %shifted = scalar.shrui %bits, %c23 : i32
  %biased = scalar.andi %shifted, %c255 : i32
  %c127 = scalar.constant 127 : i32
  %c13 = scalar.constant 13 : i32
  %c0_i32 = scalar.constant 0 : i32
  %c100 = scalar.constant 100 : i32
  %unbiased = scalar.subi %biased, %c127 : i32
  %raw_e = scalar.subi %unbiased, %c13 : i32
  %positive = scalar.maxsi %raw_e, %c0_i32 : i32
  %e = scalar.minsi %positive, %c100 : i32
  %scale_exp = scalar.subi %c127, %e : i32
  %inverse_exp = scalar.addi %c127, %e : i32
  %scale_bits = scalar.shli %scale_exp, %c23 : i32
  %inverse_bits = scalar.shli %inverse_exp, %c23 : i32
  %scale = scalar.bitcast %scale_bits : i32 to f32
  %inverse = scalar.bitcast %inverse_bits : i32 to f32
  scf.if %active {{
    %bl2 = index.assume %lane [range(%lane, 0, {G - 1})] : index
    %scales_v = vector.splat %scale : vector<32xf32>
    %rs = vector.mulf %r_all, %scales_v : vector<32xf32>
    %rh = vector.fptrunc %rs : vector<32xf32> to vector<32xf16>
    %h_view = buffer.view %x16[%zero] : buffer -> view<[%rows]x{G}x32xf16>
    vector.store %rh, %h_view[%row, %bl2, %c0] : vector<32xf16>, view<[%rows]x{G}x32xf16>
  }}
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    %c1s = index.constant 1 : index
    %s_view = buffer.view %scales[%zero] : buffer -> view<[%rows]x2xf32>
    view.store %scale, %s_view[%row, %c0] : f32, view<[%rows]x2xf32>
    view.store %inverse, %s_view[%row, %c1s] : f32, view<[%rows]x2xf32>
  }}
'''
    return name, src[:i] + new + src[j:]

# ---- token order: token t -> patch (py, px) on a grid gw patches wide ----
def order_code(order, t="%t", gw="%gw"):
    """Loom lines defining %py, %px (index) for token t."""
    if order == "raster":
        return f'''  %py = index.div {t}, {gw} : index
  %px = index.rem {t}, {gw} : index'''
    if order == "block2":   # 2x2 merge blocks contiguous: t = ((ty * gw/2 + tx) * 2 + dy) * 2 + dx
        return f'''  %c2o = index.constant 2 : index
  %c4o = index.constant 4 : index
  %bw0 = index.div {gw}, %c2o : index
  %bw1 = index.max %bw0, %c1 : index
  %bw = index.assume %bw1 [range(%bw1, 1, 4096)] : index
  %blk = index.div {t}, %c4o : index
  %sub = index.rem {t}, %c4o : index
  %ty = index.div %blk, %bw : index
  %tx = index.rem %blk, %bw : index
  %dy = index.div %sub, %c2o : index
  %dx = index.rem %sub, %c2o : index
  %py = index.madd %ty, %c2o, %dy : index
  %px = index.madd %tx, %c2o, %dx : index'''
    raise ValueError(order)

def _wload(fmt, view, idx, out):
    """scalar weight load as f32 from a typed view."""
    if fmt == "f32":
        return f"    {out} = view.load {view}[{idx}] : view<[%wn]xf32> -> f32"
    return f'''    {out}_h = view.load {view}[{idx}] : view<[%wn]x{fmt}> -> {fmt}
    {out} = scalar.extf {out}_h : {fmt} to f32'''

# ---- patch embedding: y[t, e] = sum_k w[e, k] * patch_t[k] (+ w2) (+ b); k = (c, ky, kx) ----
def patch_embed(P, E, fmt, order, dual=False, bias=False, layout="gguf"):
    """layout "hf3d": one weight tensor [E, 3, 2, P, P] holding both temporal taps (a checkpoint's conv3d weight); the sum of the
    two taps is applied to the patch (a still image repeats its frame), i.e. dual with no second tensor."""
    K = 3 * P * P; KP = (K + 255) // 256 * 256
    hf3d = layout == "hf3d"
    assert not hf3d or dual, "hf3d is the two-tap kernel"
    name = f"v_patch_{P}_{E}_{fmt}_{order}" + ("_dual" if dual else "") + ("_hf3d" if hf3d else "") + ("_bias" if bias else "")
    wargs = ", %w: buffer" + (", %w2: buffer" if dual and not hf3d else "") + (", %b: buffer" if bias else "")
    lines = [T('''kernel.def export("$NAME") @$NAME(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %gw_arg: index, %img_w_arg: index, %pix: buffer$WARGS, %y: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %gw = index.assume %gw_arg [range(%gw_arg, 1, 1024)] : index
  %img_w = index.assume %img_w_arg [range(%img_w_arg, 1, 16384)] : index
  %t_id = kernel.workgroup.id<x> : index
  %t = index.assume %t_id [lt(%t_id, %tokens)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c3 = index.constant 3 : index
  %c256 = index.constant 256 : index
  %cP = index.constant $P : index
  %cPP = index.constant $PP : index
  %cK = index.constant $K : index
  %cKP = index.constant $KP : index
  %cE = index.constant $E : index
  %zf = scalar.constant 0.0 : f32''', NAME=name, WARGS=wargs, MAXROWS=MAXROWS, P=P, PP=P * P, K=K, KP=KP, E=E),
             order_code(order),
             T('''  %stage_bytes = index.constant $KB : offset
  %stage = buffer.alloca<workgroup> align(16) %stage_bytes : buffer
  %sv = buffer.view %stage[%zero] : buffer -> view<$KPxf32>
  %rows_px = index.mul %tokens, %c1 : index
  %pix_n = index.constant 268435456 : index
  %pv = buffer.view %pix[%zero] : buffer -> view<[%pix_n]xf32>
  %y0 = index.mul %py, %cP : index
  %x0 = index.mul %px, %cP : index
  scf.for %i = [%lane to %cKP step %c256] {
    %bi = index.assume %i [lt(%i, %cKP)] : index
    %inside = index.cmp ult, %i, %cK : index
    %v = scf.if %inside -> (f32) {
      %ch = index.div %i, %cPP : index
      %r = index.rem %i, %cPP : index
      %ky = index.div %r, %cP : index
      %kx = index.rem %r, %cP : index
      %yy = index.add %y0, %ky : index
      %xx = index.add %x0, %kx : index
      %rowpix = index.mul %yy, %img_w : index
      %pixel = index.add %rowpix, %xx : index
      %el = index.madd %pixel, %c3, %ch : index
      %bel = index.assume %el [lt(%el, %pix_n)] : index
      %pval = view.load %pv[%bel] : view<[%pix_n]xf32> -> f32
      scf.yield %pval : f32
    } else {
      scf.yield %zf : f32
    }
    view.store %v, %sv[%bi] : f32, view<$KPxf32>
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %wn = index.constant $WN : index
  %wv = buffer.view %w[%zero] : buffer -> view<[%wn]x$WT>''', KB=KP * 4, KP=KP, WN=E * K, WT=fmt)]
    if hf3d:   # the file holds [E, 3, 2, P, P]: tap t of weight (e, c, r) is at ((e * 3 + c) * 2 + t) * PP + r
        lines.append(T("  %wn2 = index.constant $WN2 : index\n  %wvh = buffer.view %w[%zero] : buffer -> view<[%wn2]x$WT>\n  %cK2 = index.constant $K2 : index",
                       WN2=2 * E * K, WT=fmt, K2=2 * K))
    elif dual:
        lines.append(T("  %wv2 = buffer.view %w2[%zero] : buffer -> view<[%wn]x$WT>", WT=fmt))
    lines.append(T('''  %yv = buffer.view %y[%zero] : buffer -> view<[%tokens]x$Exf32>
  scf.for %e = [%lane to %cE step %c256] {
    %be = index.assume %e [lt(%e, %cE)] : index
    %wrow = index.mul %be, %''' + ("cK2" if hf3d else "cK") + ''' : index
    %acc = scf.for %k = [%c0 to %cK step %c1](%a = %zf : f32) -> (f32) {
      %bk = index.assume %k [lt(%k, %cKP)] : index
      %xk = view.load %sv[%bk] : view<$KPxf32> -> f32
      %wi = index.add %wrow, %k : index''', E=E, KP=KP))
    if hf3d:
        lines.append(T('''      %wch = index.div %k, %cPP : index
      %wch_off = index.mul %wch, %cPP : index
      %wi0 = index.add %wi, %wch_off : index
      %wi1 = index.add %wi0, %cPP : index
      %bwi0 = index.assume %wi0 [lt(%wi0, %wn2)] : index
      %bwi1 = index.assume %wi1 [lt(%wi1, %wn2)] : index'''))
        lines.append(_wload(fmt, "%wvh", "%bwi0", "%wk").replace("[%wn]", "[%wn2]"))
        lines.append(_wload(fmt, "%wvh", "%bwi1", "%wk2").replace("[%wn]", "[%wn2]"))
        lines.append("    %wks = scalar.addf %wk, %wk2 : f32")
    else:
        lines.append("      %bwi = index.assume %wi [lt(%wi, %wn)] : index")
        lines.append(_wload(fmt, "%wv", "%bwi", "%wk"))
        if dual:
            lines.append(_wload(fmt, "%wv2", "%bwi", "%wk2"))
            lines.append("    %wks = scalar.addf %wk, %wk2 : f32")
        else:
            lines.append("    %wks = scalar.addf %wk, %zf : f32")
    lines.append('''      %na = scalar.fmaf %wks, %xk, %a : f32
      scf.yield %na : f32
    }''')
    if bias:
        lines.append(T('''    %bview = buffer.view %b[%zero] : buffer -> view<$Exf32>
    %bb = view.load %bview[%be] : view<$Exf32> -> f32
    %out = scalar.addf %acc, %bb : f32''', E=E))
    else:
        lines.append("    %out = scalar.addf %acc, %zf : f32")
    lines.append(T('''    view.store %out, %yv[%t, %be] : f32, view<[%tokens]x$Exf32>
  }
  kernel.return
}
''', E=E))
    return name, "\n".join(lines)

def patch_im2col(P, order):
    """The patch embedding as a GEMM operand: x16[t, k] = f16 pixel k = (c, ky, kx) of patch t (the weight's [E, 3, P, P]
    order), scales[t] = (1, 1); rows t >= T (up to the padded Tp the grid covers) are zero with scales (0, 0). The WMMA GEMM
    (gemm, K = 3 P^2) then replaces patch_embed's scalar dot loop (granite4_vision, 5 tiles: 52 ms on patch_embed)."""
    K = 3 * P * P
    name = f"v_im2col_{P}_{order}"
    return name, T('''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %tokens_arg: index, %gw_arg: index, %img_w_arg: index, %pix: buffer, %x16: buffer, %scales: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %gw = index.assume %gw_arg [range(%gw_arg, 1, 1024)] : index
  %img_w = index.assume %img_w_arg [range(%img_w_arg, 1, 16384)] : index
  %r_id = kernel.workgroup.id<x> : index
  %r = index.assume %r_id [lt(%r_id, %rows)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c3 = index.constant 3 : index
  %c256 = index.constant 256 : index
  %cP = index.constant $P : index
  %cPP = index.constant $PP : index
  %cK = index.constant $K : index
  %zf = scalar.constant 0.0 : f32
  %one = scalar.constant 1.0 : f32
  %live = index.cmp ult, %r, %tokens : index
  %tlast = index.sub %tokens, %c1 : index
  %tc = index.min %r, %tlast : index
  %t = index.assume %tc [lt(%tc, %tokens)] : index
$ORDER
  %pix_n = index.constant 268435456 : index
  %pv = buffer.view %pix[%zero] : buffer -> view<[%pix_n]xf32>
  %xv = buffer.view %x16[%zero] : buffer -> view<[%rows]x$Kxf16>
  %y0 = index.mul %py, %cP : index
  %x0 = index.mul %px, %cP : index
  scf.for %i = [%lane to %cK step %c256] {
    %bi = index.assume %i [lt(%i, %cK)] : index
    %v = scf.if %live -> (f32) {
      %ch = index.div %bi, %cPP : index
      %rr = index.rem %bi, %cPP : index
      %ky = index.div %rr, %cP : index
      %kx = index.rem %rr, %cP : index
      %yy = index.add %y0, %ky : index
      %xx = index.add %x0, %kx : index
      %rowpix = index.mul %yy, %img_w : index
      %pixel = index.add %rowpix, %xx : index
      %el = index.madd %pixel, %c3, %ch : index
      %bel = index.assume %el [lt(%el, %pix_n)] : index
      %pval = view.load %pv[%bel] : view<[%pix_n]xf32> -> f32
      scf.yield %pval : f32
    } else {
      scf.yield %zf : f32
    }
    %h = scalar.fptrunc %v : f32 to f16
    view.store %h, %xv[%r, %bi] : f16, view<[%rows]x$Kxf16>
  }
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {
    %s = scf.select %live, %one, %zf : f32
    %sv = buffer.view %scales[%zero] : buffer -> view<[%rows]x2xf32>
    view.store %s, %sv[%r, %c0] : f32, view<[%rows]x2xf32>
    view.store %s, %sv[%r, %c1] : f32, view<[%rows]x2xf32>
  }
  kernel.return
}
''', NAME=name, MAXROWS=MAXROWS, P=P, PP=P * P, K=K, ORDER=order_code(order))

# ---- pixel normalization: f32 [n] = (u8 / 255 - mean[c]) / std[c] * gain + shift (per family) ----
def pixels(mean, std, scale2=False):
    """input: RGB u8 [n*3] (i8 bytes); output f32 [n*3]. scale2: x*2-1 (gemma4v does it in the graph)."""
    name = "v_pixels_" + "_".join(f"{m:g}" for m in mean).replace(".", "p") + ("_x2m1" if scale2 else "")
    a = [1.0 / 255.0 / s for s in std]; b = [-m / s for m, s in zip(mean, std)]
    if scale2: a = [2 * v for v in a]; b = [2 * v - 1 for v in b]
    src = T('''kernel.def export("$NAME") @$NAME(%n: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c255 = index.constant 255 : index
  %n_up = index.add %n, %c255 : index
  %groups = index.div %n_up, %c256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%n_arg: index, %src: buffer, %y: buffer) {
  %n = index.assume %n_arg [range(%n_arg, 1, 268435456)] : index
  %c256 = index.constant 256 : index
  %c3 = index.constant 3 : index
  %gid = kernel.workgroup.id<x> : index
  %lid = kernel.workitem.id<x> : index
  %i = index.madd %gid, %c256, %lid : index
  %live = index.cmp ult, %i, %n : index
  scf.if %live {
    %bi = index.assume %i [lt(%i, %n)] : index
    %zero = index.constant 0 : offset
    %sv = buffer.view %src[%zero] : buffer -> view<[%n]xi8>
    %raw = view.load %sv[%bi] : view<[%n]xi8> -> i8
    %u = scalar.extui %raw : i8 to i32
    %f = scalar.uitofp %u : i32 to f32
    %ch = index.rem %bi, %c3 : index
    %c0 = index.constant 0 : index
    %c1 = index.constant 1 : index
    %is0 = index.cmp eq, %ch, %c0 : index
    %is1 = index.cmp eq, %ch, %c1 : index
    %a0 = scalar.constant $A0 : f32
    %a1 = scalar.constant $A1 : f32
    %a2 = scalar.constant $A2 : f32
    %b0 = scalar.constant $B0 : f32
    %b1 = scalar.constant $B1 : f32
    %b2 = scalar.constant $B2 : f32
    %a12 = scf.select %is1, %a1, %a2 : f32
    %a = scf.select %is0, %a0, %a12 : f32
    %b12 = scf.select %is1, %b1, %b2 : f32
    %b = scf.select %is0, %b0, %b12 : f32
    %r = scalar.fmaf %f, %a, %b : f32
    %yv = buffer.view %y[%zero] : buffer -> view<[%n]xf32>
    view.store %r, %yv[%bi] : f32, view<[%n]xf32>
  }
  kernel.return
}
''', NAME=name, A0=repr(a[0]), A1=repr(a[1]), A2=repr(a[2]), B0=repr(b[0]), B1=repr(b[1]), B2=repr(b[2]))
    return name, src

# ---- learned position embeddings ----
def pos_xy(E, npos):
    """gemma4v: y[t] += tab[0][px] + tab[1][py] (tab [2][npos][E]); raster order."""
    name = f"v_pos_xy_{E}"
    return name, T('''kernel.def export("$NAME") @$NAME(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %gw_arg: index, %tab: buffer, %y: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %gw = index.assume %gw_arg [range(%gw_arg, 1, $NPOS)] : index
  %t_id = kernel.workgroup.id<x> : index
  %t = index.assume %t_id [lt(%t_id, %tokens)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cE = index.constant $E : index
  %cmax = index.constant $NPOSM1 : index
$ORDER
  %bpx0 = index.min %px, %cmax : index
  %bpx = index.assume %bpx0 [range(%bpx0, 0, $NPOSM1)] : index
  %bpy0 = index.min %py, %cmax : index
  %bpy = index.assume %bpy0 [range(%bpy0, 0, $NPOSM1)] : index
  %tv = buffer.view %tab[%zero] : buffer -> view<2x$NPOSx$Exf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%tokens]x$Exf32>
  scf.for %e = [%lane to %cE step %c256] {
    %be = index.assume %e [lt(%e, %cE)] : index
    %a = view.load %yv[%t, %be] : view<[%tokens]x$Exf32> -> f32
    %ex = view.load %tv[%c0, %bpx, %be] : view<2x$NPOSx$Exf32> -> f32
    %ey = view.load %tv[%c1, %bpy, %be] : view<2x$NPOSx$Exf32> -> f32
    %s1 = scalar.addf %a, %ex : f32
    %s2 = scalar.addf %s1, %ey : f32
    view.store %s2, %yv[%t, %be] : f32, view<[%tokens]x$Exf32>
  }
  kernel.return
}
''', NAME=name, E=E, NPOS=npos, NPOSM1=npos - 1, MAXROWS=MAXROWS, ORDER=order_code("raster"))

def pos_interp(E, n, order, align_corners):
    """y[t] += bilinear(grid n x n of E, at the patch's (py, px) of a gh x gw grid)."""
    name = f"v_pos_interp_{E}_{n}_{order}_" + ("ac" if align_corners else "hp")
    if align_corners:   # src = i * (n-1)/(o-1)  (o == 1 -> 0)
        coord = lambda v, o: f'''  %{v}_of_i = index.cast %{v} : index to i32
  %{v}_of = scalar.sitofp %{v}_of_i : i32 to f32
  %{o}_m1 = index.sub %{o}, %c1 : index
  %{o}_m1f_i = index.cast %{o}_m1 : index to i32
  %{o}_m1f = scalar.sitofp %{o}_m1f_i : i32 to f32
  %{o}_den = scalar.maxnumf %{o}_m1f, %onef : f32
  %{v}_s0 = scalar.mulf %{v}_of, %nm1f : f32
  %{v}_s = scalar.divf %{v}_s0, %{o}_den : f32'''
    else:               # src = clamp((i + 0.5) * n / o - 0.5, 0, n - 1)
        coord = lambda v, o: f'''  %{v}_of_i = index.cast %{v} : index to i32
  %{v}_of = scalar.sitofp %{v}_of_i : i32 to f32
  %{o}_f_i = index.cast %{o} : index to i32
  %{o}_f = scalar.sitofp %{o}_f_i : i32 to f32
  %{v}_h = scalar.addf %{v}_of, %halff : f32
  %{v}_r = scalar.mulf %{v}_h, %nf : f32
  %{v}_q = scalar.divf %{v}_r, %{o}_f : f32
  %{v}_m = scalar.subf %{v}_q, %halff : f32
  %{v}_c = scalar.maxnumf %{v}_m, %zf : f32
  %{v}_s = scalar.minnumf %{v}_c, %nm1f : f32'''
    def split(v):
        return f'''  %{v}_fl = scalar.floorf %{v}_s : f32
  %{v}_fr = scalar.subf %{v}_s, %{v}_fl : f32
  %{v}_i0r = scalar.fptosi %{v}_fl : f32 to i32
  %{v}_i0c = scalar.maxsi %{v}_i0r, %c0i : i32
  %{v}_i0d = scalar.minsi %{v}_i0c, %nm1i : i32
  %{v}_i0a = scalar.assume %{v}_i0d [range(%{v}_i0d, 0, {n - 1})] : i32
  %{v}_i0 = index.cast %{v}_i0a : i32 to index
  %{v}_i1r = index.add %{v}_i0, %c1 : index
  %{v}_i1m = index.min %{v}_i1r, %nm1 : index
  %{v}_i1 = index.assume %{v}_i1m [range(%{v}_i1m, 0, {n - 1})] : index'''
    body = T('''kernel.def export("$NAME") @$NAME(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %gw_arg: index, %gh_arg: index, %tab: buffer, %y: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %gw = index.assume %gw_arg [range(%gw_arg, 1, 1024)] : index
  %gh = index.assume %gh_arg [range(%gh_arg, 1, 1024)] : index
  %t_id = kernel.workgroup.id<x> : index
  %t = index.assume %t_id [lt(%t_id, %tokens)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cE = index.constant $E : index
  %nm1 = index.constant $NM1 : index
  %c0i = scalar.constant 0 : i32
  %nm1i = scalar.constant $NM1 : i32
  %zf = scalar.constant 0.0 : f32
  %onef = scalar.constant 1.0 : f32
  %halff = scalar.constant 0.5 : f32
  %nf = scalar.constant $N.0 : f32
  %nm1f = scalar.constant $NM1.0 : f32
$ORDER
''', NAME=name, E=E, NM1=n - 1, N=n, MAXROWS=MAXROWS, ORDER=order_code(order))
    body += "\n".join([coord("py", "gh"), coord("px", "gw"), split("py"), split("px")]) + "\n"
    body += T('''  %fy1 = scalar.addf %py_fr, %zf : f32
  %fy0 = scalar.subf %onef, %py_fr : f32
  %fx1 = scalar.addf %px_fr, %zf : f32
  %fx0 = scalar.subf %onef, %px_fr : f32
  %tv = buffer.view %tab[%zero] : buffer -> view<$Nx$Nx$Exf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%tokens]x$Exf32>
  scf.for %e = [%lane to %cE step %c256] {
    %be = index.assume %e [lt(%e, %cE)] : index
    %v00 = view.load %tv[%py_i0, %px_i0, %be] : view<$Nx$Nx$Exf32> -> f32
    %v01 = view.load %tv[%py_i0, %px_i1, %be] : view<$Nx$Nx$Exf32> -> f32
    %v10 = view.load %tv[%py_i1, %px_i0, %be] : view<$Nx$Nx$Exf32> -> f32
    %v11 = view.load %tv[%py_i1, %px_i1, %be] : view<$Nx$Nx$Exf32> -> f32
    %r0a = scalar.mulf %v00, %fx0 : f32
    %r0 = scalar.fmaf %v01, %fx1, %r0a : f32
    %r1a = scalar.mulf %v10, %fx0 : f32
    %r1 = scalar.fmaf %v11, %fx1, %r1a : f32
    %ra = scalar.mulf %r0, %fy0 : f32
    %r = scalar.fmaf %r1, %fy1, %ra : f32
    %a = view.load %yv[%t, %be] : view<[%tokens]x$Exf32> -> f32
    %s = scalar.addf %a, %r : f32
    view.store %s, %yv[%t, %be] : f32, view<[%tokens]x$Exf32>
  }
  kernel.return
}
''', E=E, N=n)
    return name, body

# ---- 2-D rotary embeddings, in place on rows [tokens, S] at column offset O (NH heads of D) ----
ROPE_MODES = {
    # mode: (theta, function(j, D) -> (lo, hi, axis 'x'|'y', exponent index i, n_dims for the exponent), position offset)
    "gemma_halves": (100.0, 0),     # neox pairs within each half; x on the first half, y on the second
    "qwen_vision": (10000.0, 0),    # pairs (j, j + D/2); y for j < D/4, x after
    "normal_halves": (10000.0, 1),  # adjacent pairs within each half; x+1 / y+1 (1-indexed)
}
def rope_pairs(mode, D):
    half, q = D // 2, D // 4; out = []
    for j in range(D // 2):
        if mode == "gemma_halves":
            jj = j % q; base = 0 if j < q else half
            out.append((base + jj, base + jj + q, "x" if j < q else "y", jj, half))
        elif mode == "qwen_vision":
            jj = j if j < q else j - q
            out.append((j, j + half, "y" if j < q else "x", jj, half))
        elif mode == "normal_halves":
            jj = j % q; base = 0 if j < q else half
            out.append((base + 2 * jj, base + 2 * jj + 1, "x" if j < q else "y", jj, half))
    return out

ROPE_PAIR = {   # pair j -> %lo_i, %hi_i (index), %isy (i1), %jj (frequency index)
    "gemma_halves": """    %isy = index.cmp uge, %j, %cq : index
    %jj = index.rem %j, %cq : index
    %c0p = index.constant 0 : index
    %base = scf.select %isy, %chalf, %c0p : index
    %lo_i = index.add %base, %jj : index
    %hi_i = index.add %lo_i, %cq : index""",
    "qwen_vision": """    %isx = index.cmp uge, %j, %cq : index
    %true = scalar.constant true : i1
    %isy = scalar.xori %isx, %true : i1
    %jj = index.rem %j, %cq : index
    %lo_i = index.add %j, %c0 : index
    %hi_i = index.add %j, %chalf : index""",
    "normal_halves": """    %isy = index.cmp uge, %j, %cq : index
    %jj = index.rem %j, %cq : index
    %c0p = index.constant 0 : index
    %c2p = index.constant 2 : index
    %base = scf.select %isy, %chalf, %c0p : index
    %lo_i = index.madd %jj, %c2p, %base : index
    %hi_i = index.add %lo_i, %c1 : index""",
}

def rope(mode, D, NH, S, O, order):
    theta, off = ROPE_MODES[mode]; pairs = rope_pairs(mode, D); NP = len(pairs)
    name = f"v_rope_{mode}_{D}x{NH}_s{S}_o{O}_{order}"
    src = T('''kernel.def export("$NAME") @$NAME(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %gw_arg: index, %x: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %gw = index.assume %gw_arg [range(%gw_arg, 1, 4096)] : index
  %t_id = kernel.workgroup.id<x> : index
  %t = index.assume %t_id [lt(%t_id, %tokens)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cNP = index.constant $NP : index
  %cWORK = index.constant $WORK : index
  %cD = index.constant $D : index
  %cO = index.constant $O : index
$ORDER
  %pxi = index.cast %px : index to i32
  %pyi = index.cast %py : index to i32
  %offi = scalar.constant $OFF : i32
  %pxo = scalar.addi %pxi, %offi : i32
  %pyo = scalar.addi %pyi, %offi : i32
  %pxf = scalar.sitofp %pxo : i32 to f32
  %pyf = scalar.sitofp %pyo : i32 to f32
  %two_pi = scalar.constant 6.283185307179586 : f32
  %inv_two_pi = scalar.constant 0.15915494309189535 : f32
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x$Sxf32>
  %cq = index.constant $Q : index
  %chalf = index.constant $HALF : index
  %lnth = scalar.constant $LNTH : f32
  %halff = scalar.constant $HALF.0 : f32
  scf.for %w = [%lane to %cWORK step %c256] {
    %h = index.div %w, %cNP : index
    %j0 = index.rem %w, %cNP : index
    %j = index.assume %j0 [range(%j0, 0, $NPM1)] : index
$PAIR
    %ii = index.cast %jj : index to i32
    %if0 = scalar.sitofp %ii : i32 to f32
    %if1 = scalar.mulf %if0, %lnth : f32
    %if2 = scalar.divf %if1, %halff : f32
    %if3 = scalar.negf %if2 : f32
    %invf = scalar.expf<afn> %if3 : f32
    %pos = scf.select %isy, %pyf, %pxf : f32
    %ang0 = scalar.mulf %pos, %invf : f32
    %tr = scalar.mulf %ang0, %inv_two_pi : f32
    %trf = scalar.floorf %tr : f32
    %wrap = scalar.mulf %trf, %two_pi : f32
    %ang = scalar.subf %ang0, %wrap : f32
    %cs = scalar.cosf<afn> %ang : f32
    %sn = scalar.sinf<afn> %ang : f32
    %hcol = index.madd %h, %cD, %cO : index
    %clo0 = index.add %hcol, %lo_i : index
    %chi0 = index.add %hcol, %hi_i : index
    %clo = index.assume %clo0 [lt(%clo0, $S)] : index
    %chi = index.assume %chi0 [lt(%chi0, $S)] : index
    %a = view.load %xv[%t, %clo] : view<[%tokens]x$Sxf32> -> f32
    %b = view.load %xv[%t, %chi] : view<[%tokens]x$Sxf32> -> f32
    %acs = scalar.mulf %a, %cs : f32
    %bsn = scalar.mulf %b, %sn : f32
    %ra = scalar.subf %acs, %bsn : f32
    %asn = scalar.mulf %a, %sn : f32
    %rb = scalar.fmaf %b, %cs, %asn : f32
    view.store %ra, %xv[%t, %clo] : f32, view<[%tokens]x$Sxf32>
    view.store %rb, %xv[%t, %chi] : f32, view<[%tokens]x$Sxf32>
  }
  kernel.return
}
''', NAME=name, NP=NP, NPM1=NP - 1, WORK=NP * NH, D=D, DM1=D - 1, O=O, S=S, OFF=off, MAXROWS=MAXROWS, ORDER=order_code(order),
            Q=D // 4, HALF=D // 2, LNTH=repr(2.0 * math.log(theta)), PAIR=ROPE_PAIR[mode])
    return name, src

# ---- attention: one 32-lane wave per (query, head); online softmax over all (or same-window) keys ----
def attention(D, NH, S, OQ, OK, OV, scale, window=0, order="raster", qseg=0, kseg=0):
    """o[t, h*D:(h+1)*D] = softmax(q_t . k_j * scale) v_j over keys j (window > 0: same window x window patch block).
    qseg > 0: block-diagonal attention, query t sees keys [s * kseg, (s + 1) * kseg) of segment s = t // qseg (granite4_vision:
    per-tile ViT attention, the QFormer windows); the k/v buffers hold (tokens / qseg) * kseg rows."""
    # q/k/v rows are read in VW-wide chunks: 32 when the head size allows, else 8 (Qwen3-VL/Qwen3.8 encoders: D = 72)
    VW = 32 if D % 32 == 0 else 8
    assert D % VW == 0, f"vision head_dim {D} must be a multiple of 8"
    G = D // VW
    name = f"v_attn_{D}x{NH}_s{S}_{OQ}_{OK}_{OV}" + (f"_w{window}" if window else "") + ("_" + order if window else "") + (f"_seg{qseg}x{kseg}" if qseg else "")
    L = [T('''kernel.def export("$NAME") @$NAME(%tokens: index) {
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %heads = index.constant $NH : index
  kernel.launch.config workgroups(%tokens, %heads, %c1) workgroup_size(%c32, %c1, %c1) : index
} launch(%tokens_arg: index, %gw_arg: index, %q: buffer, %k: buffer, %v: buffer, %o: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %gw = index.assume %gw_arg [range(%gw_arg, 1, 4096)] : index
  %t_id = kernel.workgroup.id<x> : index
  %t = index.assume %t_id [lt(%t_id, %tokens)] : index
  %h_id = kernel.workgroup.id<y> : index
  %h = index.assume %h_id [range(%h_id, 0, $NHM1)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %cD = index.constant $D : index
  %zf = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %scale = scalar.constant $SCALE : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %qv = buffer.view %q[%zero] : buffer -> view<[%tokens]x$Sxf32>
  %kv = buffer.view %k[%zero] : buffer -> view<[%tokens]x$Sxf32>
  %vv = buffer.view %v[%zero] : buffer -> view<[%tokens]x$Sxf32>
  %qcol = index.madd %h, %cD, %cOQ : index
  %kcol = index.madd %h, %cD, %cOK : index
  %vcol = index.madd %h, %cD, %cOV : index''', NAME=name, NH=NH, NHM1=NH - 1, MAXROWS=MAXROWS, D=D, S=S, SCALE=repr(float(scale)))]
    L.insert(1, "")
    L[0] = L[0].replace("  %qcol = index.madd", T("  %cOQ = index.constant $OQ : index\n  %cOK = index.constant $OK : index\n  %cOV = index.constant $OV : index\n", OQ=OQ, OK=OK, OV=OV) + "  %qcol = index.madd", 1)
    for g in range(G):
        L.append(T('''  %qc$g0 = index.constant $GO : index
  %qc$g1 = index.add %qcol, %qc$g0 : index
  %qc$g = index.assume %qc$g1 [range(%qc$g1, 0, $SM32)] : index
  %qr$g = vector.load %qv[%t, %qc$g] : view<[%tokens]x$Sxf32> -> vector<32xf32>
  %scv$g = vector.splat %scale : vector<32xf32>
  %q$g = vector.mulf %qr$g, %scv$g : vector<32xf32>''', g=g, GO=VW * g, SM32=S - VW, S=S))
    if window:
        L.append(order_code(order, t="%t") .replace("%py", "%qy").replace("%px", "%qx").replace("%c2o", "%c2q").replace("%c4o", "%c4q").replace("%bw", "%bwq").replace("%blk", "%blkq").replace("%sub", "%subq").replace("%ty", "%tyq").replace("%tx", "%txq").replace("%dy", "%dyq").replace("%dx", "%dxq"))
        L.append(T('''  %cwin = index.constant $WIN : index
  %qwy = index.div %qy, %cwin : index
  %qwx = index.div %qx, %cwin : index''', WIN=window))
    carried = ", ".join([f"%acc{g}_c = %zero32 : vector<32xf32>" for g in range(G)])
    ctypes = ", ".join(["vector<32xf32>"] * G)
    L.append(f'''  %m_l, %l_l, {", ".join(f"%acc{g}_l" for g in range(G))} = scf.for %j = [%lane to %tokens step %c32](%m_c = %neg_big : f32, %l_c = %zf : f32, {carried}) -> (f32, f32, {ctypes}) {{
    %bj = index.assume %j [lt(%j, %tokens)] : index''')
    if window:
        L.append(order_code(order, t="%bj").replace("%py", "%ky").replace("%px", "%kx").replace("%c2o", "%c2k").replace("%c4o", "%c4k").replace("%bw", "%bwk").replace("%blk", "%blkk").replace("%sub", "%subk").replace("%ty", "%tyk").replace("%tx", "%txk").replace("%dy", "%dyk").replace("%dx", "%dxk"))
        L.append('''    %kwy = index.div %ky, %cwin : index
    %kwx = index.div %kx, %cwin : index
    %same_y = index.cmp eq, %kwy, %qwy : index
    %same_x = index.cmp eq, %kwx, %qwx : index
    %allowed = scalar.andi %same_y, %same_x : i1''')
    else:
        L.append("    %allowed = index.cmp ult, %bj, %tokens : index")
    res = ", ".join(["f32", "f32"] + ["vector<32xf32>"] * G)
    L.append(f"    %m_n, %l_n, {', '.join(f'%acc{g}_n' for g in range(G))} = scf.if %allowed -> ({res}) {{")
    for g in range(G):
        L.append(T('''      %kc$g0 = index.constant $GO : index
      %kc$g1 = index.add %kcol, %kc$g0 : index
      %kc$g = index.assume %kc$g1 [range(%kc$g1, 0, $SM32)] : index
      %kr$g = vector.load %kv[%bj, %kc$g] : view<[%tokens]x$Sxf32> -> vector<32xf32>
      %vc$g1 = index.add %vcol, %kc$g0 : index
      %vc$g = index.assume %vc$g1 [range(%vc$g1, 0, $SM32)] : index
      %vr$g = vector.load %vv[%bj, %vc$g] : view<[%tokens]x$Sxf32> -> vector<32xf32>
      %pd$g = vector.mulf %q$g, %kr$g : vector<32xf32>
      %ps$g = vector.reduce<addf> %pd$g, %zf : vector<32xf32>, f32''', g=g, GO=VW * g, SM32=S - VW, S=S))
    ssum = "%ps0"
    for g in range(1, G):
        L.append(f"      %ss{g} = scalar.addf {ssum}, %ps{g} : f32"); ssum = f"%ss{g}"
    L.append(f'''      %s = scalar.addf {ssum}, %zf : f32
      %mx = scalar.maxnumf %m_c, %s : f32
      %dm = scalar.subf %m_c, %mx : f32
      %corr = scalar.expf<afn> %dm : f32
      %ds = scalar.subf %s, %mx : f32
      %p = scalar.expf<afn> %ds : f32
      %lc = scalar.mulf %l_c, %corr : f32
      %ln = scalar.addf %lc, %p : f32
      %corrv = vector.splat %corr : vector<32xf32>
      %pv = vector.splat %p : vector<32xf32>''')
    for g in range(G):
        L.append(f'''      %ac{g} = vector.mulf %acc{g}_c, %corrv : vector<32xf32>
      %an{g} = vector.fmaf %vr{g}, %pv, %ac{g} : vector<32xf32>''')
    L.append(f"      scf.yield %mx, %ln, {', '.join(f'%an{g}' for g in range(G))} : {res}\n    }} else {{")
    L.append(f"      scf.yield %m_c, %l_c, {', '.join(f'%acc{g}_c' for g in range(G))} : {res}\n    }}")
    L.append(f"    scf.yield %m_n, %l_n, {', '.join(f'%acc{g}_n' for g in range(G))} : {res}\n  }}")
    L.append(T('''  %mg = kernel.subgroup.reduce<maxnumf> %m_l : f32
  %dml = scalar.subf %m_l, %mg : f32
  %cl = scalar.expf<afn> %dml : f32
  %lw = scalar.mulf %l_l, %cl : f32
  %lg = kernel.subgroup.reduce<addf> %lw : f32
  %one = scalar.constant 1.0 : f32
  %invl = scalar.divf %one, %lg : f32
  %clv = vector.splat %cl : vector<32xf32>
  %stage_bytes = index.constant $SB : offset
  %stage = buffer.alloca<workgroup> align(16) %stage_bytes : buffer
  %st = buffer.view %stage[%zero] : buffer -> view<32x$Dxf32>''', SB=32 * D * 4, D=D))
    for g in range(G):
        L.append(T('''  %aw$g = vector.mulf %acc$g_l, %clv : vector<32xf32>
  %sc$g = index.constant $GO : index
  vector.store %aw$g, %st[%lane, %sc$g] : vector<32xf32>, view<32x$Dxf32>''', g=g, GO=VW * g, D=D))
    L.append(T('''  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %ov = buffer.view %o[%zero] : buffer -> view<[%tokens]x$Exf32>
  %ocol0 = index.mul %h, %cD : index
  scf.for %col = [%lane to %cD step %c32] {
    %bcol = index.assume %col [lt(%col, %cD)] : index
    %tot = scf.for %r = [%c0 to %c32 step %c1](%a = %zf : f32) -> (f32) {
      %br = index.assume %r [range(%r, 0, 31)] : index
      %x = view.load %st[%br, %bcol] : view<32x$Dxf32> -> f32
      %na = scalar.addf %a, %x : f32
      scf.yield %na : f32
    }
    %res = scalar.mulf %tot, %invl : f32
    %oc0 = index.add %ocol0, %bcol : index
    %oc = index.assume %oc0 [lt(%oc0, $E)] : index
    view.store %res, %ov[%t, %oc] : f32, view<[%tokens]x$Exf32>
  }
  kernel.return
}
''', D=D, E=D * NH))
    src = "\n".join(L)
    if qseg:
        kt = f"view<[%tokens]x{S}xf32>"; kn = f"view<[%kvn]x{S}xf32>"
        for a, b in ((f"%kv = buffer.view %k[%zero] : buffer -> {kt}", f"%kv = buffer.view %k[%zero] : buffer -> {kn}"),
                     (f"%vv = buffer.view %v[%zero] : buffer -> {kt}", f"%vv = buffer.view %v[%zero] : buffer -> {kn}"),
                     ("  %qv = buffer.view %q[%zero]", f"""  %cqs = index.constant {qseg} : index
  %cks = index.constant {kseg} : index
  %seg = index.div %t, %cqs : index
  %kbeg = index.mul %seg, %cks : index
  %qs_m1 = index.constant {qseg - 1} : index
  %nseg0 = index.add %tokens, %qs_m1 : index
  %nseg = index.div %nseg0, %cqs : index
  %kvn0 = index.mul %nseg, %cks : index
  %kvn = index.assume %kvn0 [range(%kvn0, 1, {MAXROWS * 8})] : index
  %qv = buffer.view %q[%zero]"""),
                     ("[%lane to %tokens step %c32]", "[%lane to %cks step %c32]"),
                     ("    %bj = index.assume %j [lt(%j, %tokens)] : index", "    %jk = index.add %kbeg, %j : index\n    %bj = index.assume %jk [lt(%jk, %kvn)] : index"),
                     ("    %allowed = index.cmp ult, %bj, %tokens : index", "    %allowed = index.cmp ult, %bj, %kvn : index")):
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        src = re.sub(r"(vector\.load %[kv]v\[%bj, %[kv]c\d+\] : )view<\[%tokens\]x", r"\1view<[%kvn]x", src)
    return name, src.replace("vector<32xf32>", f"vector<{VW}xf32>")

# ---- merges ----
def avgpool(E, k, scale):
    """gemma4v: raster [gh, gw, E] -> [(gh/k)*(gw/k), E], mean over k x k, times scale."""
    name = f"v_avgpool{k}_{E}"
    return name, T('''kernel.def export("$NAME") @$NAME(%out_tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%out_tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%out_tokens_arg: index, %gw_arg: index, %tokens_arg: index, %x: buffer, %y: buffer) {
  %out_tokens = index.assume %out_tokens_arg [range(%out_tokens_arg, 1, $MAXROWS)] : index
  %gw = index.assume %gw_arg [range(%gw_arg, $K, 4096)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %o_id = kernel.workgroup.id<x> : index
  %o = index.assume %o_id [lt(%o_id, %out_tokens)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %ck = index.constant $K : index
  %cE = index.constant $E : index
  %zf = scalar.constant 0.0 : f32
  %scale = scalar.constant $SCALE : f32
  %ow0 = index.div %gw, %ck : index
  %ow = index.assume %ow0 [range(%ow0, 1, 4096)] : index
  %oy = index.div %o, %ow : index
  %ox = index.rem %o, %ow : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x$Exf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%out_tokens]x$Exf32>
  scf.for %e = [%lane to %cE step %c256] {
    %be = index.assume %e [lt(%e, %cE)] : index
    %sum = scf.for %i = [%c0 to %cKK step %c1](%a = %zf : f32) -> (f32) {
      %dy = index.div %i, %ck : index
      %dx = index.rem %i, %ck : index
      %yy = index.madd %oy, %ck, %dy : index
      %xx = index.madd %ox, %ck, %dx : index
      %src = index.madd %yy, %gw, %xx : index
      %bs = index.assume %src [lt(%src, %tokens)] : index
      %val = view.load %xv[%bs, %be] : view<[%tokens]x$Exf32> -> f32
      %na = scalar.addf %a, %val : f32
      scf.yield %na : f32
    }
    %r = scalar.mulf %sum, %scale : f32
    view.store %r, %yv[%o, %be] : f32, view<[%out_tokens]x$Exf32>
  }
  kernel.return
}
''', NAME=name, E=E, K=k, SCALE=repr(float(scale) / (k * k)), MAXROWS=MAXROWS).replace("%cKK", "%ckk").replace("  %ck = index.constant", f"  %ckk = index.constant {k * k} : index\n  %ck = index.constant", 1)

def shuffle(E, m):
    """muse-glimmer pixel shuffle: raster [gh, gw, E] -> [(gh/m)*(gw/m), E*m*m], out[o][c*m*m + s] = x[(oy*m+ry, ox*m+rx)][c]."""
    name = f"v_shuffle{m}_{E}"; MM = m * m
    return name, T('''kernel.def export("$NAME") @$NAME(%out_tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%out_tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%out_tokens_arg: index, %gw_arg: index, %tokens_arg: index, %x: buffer, %y: buffer) {
  %out_tokens = index.assume %out_tokens_arg [range(%out_tokens_arg, 1, $MAXROWS)] : index
  %gw = index.assume %gw_arg [range(%gw_arg, $M, 4096)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %o_id = kernel.workgroup.id<x> : index
  %o = index.assume %o_id [lt(%o_id, %out_tokens)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %cm = index.constant $M : index
  %cmm = index.constant $MM : index
  %cEO = index.constant $EO : index
  %ow0 = index.div %gw, %cm : index
  %ow = index.assume %ow0 [range(%ow0, 1, 4096)] : index
  %oy = index.div %o, %ow : index
  %ox = index.rem %o, %ow : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x$Exf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%out_tokens]x$EOxf32>
  scf.for %f = [%lane to %cEO step %c256] {
    %bf = index.assume %f [lt(%f, %cEO)] : index
    %c = index.div %bf, %cmm : index
    %bc = index.assume %c [lt(%c, $E)] : index
    %s = index.rem %bf, %cmm : index
    %ry = index.div %s, %cm : index
    %rx = index.rem %s, %cm : index
    %yy = index.madd %oy, %cm, %ry : index
    %xx = index.madd %ox, %cm, %rx : index
    %src = index.madd %yy, %gw, %xx : index
    %bs = index.assume %src [lt(%src, %tokens)] : index
    %val = view.load %xv[%bs, %bc] : view<[%tokens]x$Exf32> -> f32
    view.store %val, %yv[%o, %bf] : f32, view<[%out_tokens]x$EOxf32>
  }
  kernel.return
}
''', NAME=name, E=E, M=m, MM=MM, EO=E * MM, MAXROWS=MAXROWS)

def attention_seg_wmma(D, NH, S, scale, qseg, kseg, KB=32, OQ=0, OK=0, OV=0):
    """attention_seg_lds (non-causal block-diagonal attention, segments of qseg queries over kseg keys) on the WMMA pipe:
    a workgroup of 4 waves takes 64 queries of one segment and one head (16 per wave). Q (scaled, f16, head dims padded to
    DP = 16 * ceil(D / 16) with zeros) stays in 16x16 A fragments; per block of KB keys the workgroup stages K (f16, rows =
    keys) and V^T (f16, rows = head dims) in workgroup memory, each wave computes its 16 x KB scores with WMMA, lanes 0-15
    run the online softmax of one query row each (P in f16, the rescale factor broadcast through a 16 x 16 tile read back as
    a result fragment), and O += P V^T with WMMA. Same launch ABI as attention_seg_lds; qseg % 64 == 0, kseg % KB == 0.
    granite4_vision SigLIP tiles (D 72, 16 heads, 576 x 576): 2.6 ms per layer on attention_seg_lds (5 tiles).
    qseg = kseg = 0: full attention over all tokens (keys past the last token masked); OQ / OK / OV: column offsets of q, k
    and v in rows S wide (a fused qkv buffer), as gen_vision.attention. The output is D * NH wide."""
    full = qseg == 0
    assert (full and kseg == 0) or (qseg % 64 == 0 and kseg % KB == 0), (qseg, kseg)
    assert KB % 16 == 0 and D % 8 == 0
    E = D * NH; assert max(OQ, OK, OV) + E <= S
    DP = -(-D // 16) * 16; ND = DP // 16; NK = KB // 16; QW = DP + 8; KW = KB + 8
    name = f"v_attn_{D}x{NH}_s{S}_" + (f"{OQ}_{OK}_{OV}_" if (OQ, OK, OV) != (0, 0, 0) else "") + ("full" if full else f"seg{qseg}x{kseg}") + f"_wmma{KB}"
    qseg, kseg = (qseg, kseg) if not full else (64, KB)   # placeholders for the template (unused in full mode)
    L = [T('''kernel.def export("$NAME") @$NAME(%tokens: index) {
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %c63 = index.constant 63 : index
  %t_up = index.add %tokens, %c63 : index
  %blocks = index.div %t_up, %c64 : index
  %heads = index.constant $NH : index
  %c128 = index.constant 128 : index
  kernel.launch.config workgroups(%blocks, %heads, %c1) workgroup_size(%c128, %c1, %c1) : index
} launch(%tokens_arg: index, %gw_arg: index, %q: buffer, %k: buffer, %v: buffer, %o: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %blk = kernel.workgroup.id<x> : index
  %h_id = kernel.workgroup.id<y> : index
  %h = index.assume %h_id [range(%h_id, 0, $NHM1)] : index
  %wid = kernel.workitem.id<x> : index
  %workitem = index.assume %wid [range(%wid, 0, 127)] : index
  %subgroup = kernel.subgroup.id : index
  %wave = index.assume %subgroup [range(%subgroup, 0, 3)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %cD = index.constant $D : index
  %cDP = index.constant $DP : index
  %cqs = index.constant $QSEG : index
  %cks = index.constant $KSEG : index
  %ckb = index.constant $KB : index
  %zf = scalar.constant 0.0 : f32
  %one = scalar.constant 1.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %scale = scalar.constant $SCALE : f32
  %lane_row = index.rem %lane, %c16 : index
  %wave_row = index.mul %wave, %c16 : index
  %qbase = index.mul %blk, %c64 : index
$KEYS
  %tlast = index.sub %tokens, %c1 : index
  %hcol = index.mul %h, %cD : index
  %oq = index.constant $OQ : index
  %ok = index.constant $OK : index
  %ovo = index.constant $OV : index
  %qcol = index.add %hcol, %oq : index
  %kcol = index.add %hcol, %ok : index
  %vcol = index.add %hcol, %ovo : index
  %qv = buffer.view %q[%zero] : buffer -> view<[%tokens]x$Sxf32>
  %kv = buffer.view %k[%zero] : buffer -> view<[%kvn]x$Sxf32>
  %vv = buffer.view %v[%zero] : buffer -> view<[%kvn]x$Sxf32>
  %qs_bytes = index.constant $QSB : offset
  %qs_b = buffer.alloca<workgroup> align(16) %qs_bytes : buffer
  %q_stage_view = buffer.view %qs_b[%zero] : buffer -> view<64x$QWxf16>
  %ks_bytes = index.constant $KSB : offset
  %ks_b = buffer.alloca<workgroup> align(16) %ks_bytes : buffer
  %k_stage_view = buffer.view %ks_b[%zero] : buffer -> view<$KBx$QWxf16>
  %vs_bytes = index.constant $VSB : offset
  %vs_b = buffer.alloca<workgroup> align(16) %vs_bytes : buffer
  %v_stage_view = buffer.view %vs_b[%zero] : buffer -> view<$DPx$KWxf16>
  %ss_bytes = index.constant $SSB : offset
  %ss_b = buffer.alloca<workgroup> align(16) %ss_bytes : buffer
  %s_view = buffer.view %ss_b[%zero] : buffer -> view<64x$KBxf32>
  %ps_bytes = index.constant $PSB : offset
  %ps_b = buffer.alloca<workgroup> align(16) %ps_bytes : buffer
  %p_view = buffer.view %ps_b[%zero] : buffer -> view<64x$KWxf16>
  %as_bytes = index.constant 4096 : offset
  %as_b = buffer.alloca<workgroup> align(16) %as_bytes : buffer
  %a_view = buffer.view %as_b[%zero] : buffer -> view<64x16xf32>
  // Q: 64 rows x DP (scaled, f16, zero past D and past the last token); thread t: row t/2, 8-wide chunks of its half
  %qrow_l = index.div %workitem, %c2 : index
  %qhalf = index.rem %workitem, %c2 : index
  %qrow_g = index.add %qbase, %qrow_l : index
  %qlive = index.cmp ult, %qrow_g, %tokens : index
  %qrc = index.min %qrow_g, %tlast : index
  %qr = index.assume %qrc [lt(%qrc, %tokens)] : index
  %scv = vector.splat %scale : vector<8xf32>
  %z8 = vector.splatf 0.0 : vector<8xf32>
  %z8h = vector.splatf 0.0 : vector<8xf16>''', NAME=name, NH=NH, NHM1=NH - 1, MAXROWS=MAXROWS, D=D, DP=DP, QSEG=qseg, QSEGM1=qseg - 1,
             KSEG=kseg, KB=KB, SCALE=repr(float(scale)), KVMAX=MAXROWS * 8, S=S, QW=QW, KW=KW, QSB=64 * QW * 2, KSB=KB * QW * 2,
             VSB=DP * KW * 2, SSB=64 * KB * 4, PSB=64 * KW * 2, OQ=OQ, OK=OK, OV=OV,
             KEYS=('''  %kbeg = index.constant 0 : index
  %kvn = index.add %tokens, %c0 : index
  %kb_m1 = index.constant $KBM1 : index
  %kend0 = index.add %tokens, %kb_m1 : index
  %kend1 = index.div %kend0, %ckb : index
  %kend = index.mul %kend1, %ckb : index
  %kvn32 = index.cast %tokens : index to i32'''.replace("$KBM1", str(KB - 1)) if full else T('''  %seg = index.div %qbase, %cqs : index
  %kbeg = index.mul %seg, %cks : index
  %qs_m1 = index.constant $QSEGM1 : index
  %nseg0 = index.add %tokens, %qs_m1 : index
  %nseg = index.div %nseg0, %cqs : index
  %kvn0 = index.mul %nseg, %cks : index
  %kvn = index.assume %kvn0 [range(%kvn0, 1, $KVMAX)] : index
  %kend = index.add %cks, %c0 : index''', QSEGM1=qseg - 1, KVMAX=MAXROWS * 8)))]
    # Q staging: the row's DP/8 chunks split between the two threads of the row
    for g in range(DP // 8):
        own = g % 2
        c = 8 * g
        load = (f'''    %qc{g} = index.constant {c} : index
    %qca{g} = index.add %qcol, %qc{g} : index
    %qcb{g} = index.assume %qca{g} [range(%qca{g}, 0, {S - 8})] : index
    %qx{g} = vector.load %qv[%qr, %qcb{g}] : view<[%tokens]x{S}xf32> -> vector<8xf32>
    %qy{g} = vector.mulf %qx{g}, %scv : vector<8xf32>
    %qz{g} = scf.select %qlive, %qy{g}, %z8 : vector<8xf32>
    %qh{g} = vector.fptrunc %qz{g} : vector<8xf32> to vector<8xf16>''' if c < D else f"    %qh{g} = vector.addf %z8h, %z8h : vector<8xf16>")
        L.append(f'''  %qsel{g} = index.constant {own} : index
  %qmine{g} = index.cmp eq, %qhalf, %qsel{g} : index
  scf.if %qmine{g} {{
{load}
    %qd{g} = index.constant {c} : index
    vector.store %qh{g}, %q_stage_view[%qrow_l, %qd{g}] : vector<8xf16>, view<64x{QW}xf16>
  }}''')
    L.append("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    for d in range(ND):
        L.append(f'''  %fd{d} = index.constant {16 * d} : index
  %qf{d} = vector.fragment.load<lhs> %q_stage_view[%wave_row, %fd{d}] shape [%c16, %c16] : view<64x{QW}xf16> -> vector<16xf16>''')
    L.append('''  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %srow = index.add %wave_row, %lane_row : index
  %soft = index.cmp ult, %lane, %c16 : index''')
    oacc = [f"%o{d}" for d in range(ND)]
    otypes = ", ".join(["vector<8xf32>"] * ND)
    L.append(f'''  %m_f, %l_f, {", ".join(a + "_f" for a in oacc)} = scf.for %kc = [%c0 to %kend step %ckb](%m_c = %neg_big : f32, %l_c = %zf : f32, {", ".join(a + "_c = %init : vector<8xf32>" for a in oacc)}) -> (f32, f32, {otypes}) {{
    // stage K (rows = keys, DP wide) and V^T (rows = head dims, KB wide): thread t takes key t % KB, 8-wide chunks
    %kr0 = index.add %kbeg, %kc : index''')
    nchunk = DP // 8; per = KB * nchunk
    L.append(f'''    %cper = index.constant {per} : index
    scf.for %i = [%workitem to %cper step %c128] {{
      %bi = index.assume %i [lt(%i, %cper)] : index
      %key = index.rem %bi, %ckb : index
      %bkey = index.assume %key [lt(%key, %ckb)] : index
      %chunk = index.div %bi, %ckb : index
      %col0 = index.mul %chunk, %c8 : index
      %col = index.assume %col0 [range(%col0, 0, {DP - 8})] : index
      %sr1 = index.add %kr0, %bkey : index
      %klive = index.cmp ult, %sr1, %kvn : index
      %kvl = index.sub %kvn, %c1 : index
      %src = index.min %sr1, %kvl : index
      %sr = index.assume %src [lt(%src, %kvn)] : index
      %cin = index.cmp ult, %col, %cD : index
      %inside = scalar.andi %cin, %klive : i1
      %kx, %vx = scf.if %inside -> (vector<8xf32>, vector<8xf32>) {{
        %bc = index.assume %col [range(%col, 0, {D - 8})] : index
        %sc0 = index.add %kcol, %bc : index
        %scl = index.assume %sc0 [range(%sc0, 0, {S - 8})] : index
        %sv0 = index.add %vcol, %bc : index
        %svl = index.assume %sv0 [range(%sv0, 0, {S - 8})] : index
        %kx0 = vector.load %kv[%sr, %scl] : view<[%kvn]x{S}xf32> -> vector<8xf32>
        %vx0 = vector.load %vv[%sr, %svl] : view<[%kvn]x{S}xf32> -> vector<8xf32>
        scf.yield %kx0, %vx0 : vector<8xf32>, vector<8xf32>
      }} else {{
        scf.yield %z8, %z8 : vector<8xf32>, vector<8xf32>
      }}
      %kh = vector.fptrunc %kx : vector<8xf32> to vector<8xf16>
      vector.store %kh, %k_stage_view[%bkey, %col] : vector<8xf16>, view<{KB}x{QW}xf16>''')
    L.append("      %vxh = vector.fptrunc %vx : vector<8xf32> to vector<8xf16>")
    for e in range(8):
        L.append(f'''      %vr{e}a = index.constant {e} : index
      %vh{e} = vector.extract %vxh[%vr{e}a] : vector<8xf16> -> f16
      %vr{e} = index.add %col, %vr{e}a : index
      %bvr{e} = index.assume %vr{e} [range(%vr{e}, 0, {DP - 1})] : index
      view.store %vh{e}, %v_stage_view[%bvr{e}, %bkey] : f16, view<{DP}x{KW}xf16>''')
    L.append("    }\n    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    # scores: 16 x KB per wave
    for n in range(NK):
        cur = "%init"
        for d in range(ND):
            L.append(f'''    %kb{n}_{d}_r = index.constant {16 * n} : index
    %kb{n}_{d}_row = index.add %kb{n}_{d}_r, %lane_row : index
    %rk{n}{d} = vector.load %k_stage_view[%kb{n}_{d}_row, %fd{d}] : view<{KB}x{QW}xf16> -> vector<16xf16>
    %rhk{n}{d} = vector.fragment<rhs> %rk{n}{d} shape [%c16, %c16] : vector<16xf16>
    %sa{n}_{d} = vector.mma %qf{d}, %rhk{n}{d}, {cur} : vector<16xf16>, vector<16xf16>, vector<8xf32>''')
            cur = f"%sa{n}_{d}"
        L.append(f'''    %sc{n} = index.constant {16 * n} : index
    vector.fragment.store<result> {cur}, %s_view[%wave_row, %sc{n}] shape [%c16, %c16] : vector<8xf32>, view<64x{KB}xf32>''')
    L.append("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    # online softmax: lane r < 16 owns query row wave_row + r
    nv = KB // 8
    if full:
        L.append('''    %one_i32 = scalar.constant 1 : i32
    %kvn_v = vector.splat %kvn32 : vector<8xi32>
    %neg_v = vector.splat %neg_big : vector<8xf32>''')
    L.append(f'''    %m_n, %l_n = scf.if %soft -> (f32, f32) {{''')
    for j in range(nv):
        L.append(f'''      %sj{j}c = index.constant {8 * j} : index
      %sv{j}r = vector.load %s_view[%srow, %sj{j}c] : view<64x{KB}xf32> -> vector<8xf32>''' + (f'''
      %kp{j}a = index.add %kc, %sj{j}c : index
      %kp{j} = index.cast %kp{j}a : index to i32
      %kio{j} = vector.iota %kp{j} step %one_i32 : vector<8xi32>
      %kok{j} = vector.cmpi slt, %kio{j}, %kvn_v : vector<8xi32> -> vector<8xi1>
      %sv{j} = vector.select %kok{j}, %sv{j}r, %neg_v : vector<8xf32>''' if full else f"\n      %sv{j} = vector.addf %sv{j}r, %z8 : vector<8xf32>") + f'''
      %mx{j} = vector.reduce<maxnumf> %sv{j}, %neg_big : vector<8xf32>, f32''')
    mprev = "%m_c"
    for j in range(nv):
        L.append(f"      %mm{j} = scalar.maxnumf {mprev}, %mx{j} : f32"); mprev = f"%mm{j}"
    L.append(f'''      %dm = scalar.subf %m_c, {mprev} : f32
      %alpha = scalar.expf<afn> %dm : f32
      %mv = vector.splat {mprev} : vector<8xf32>''')
    lprev = None
    for j in range(nv):
        L.append(f'''      %sh{j} = vector.subf %sv{j}, %mv : vector<8xf32>
      %pe{j} = vector.expf<afn> %sh{j} : vector<8xf32>
      %ps{j} = vector.reduce<addf> %pe{j}, %zf : vector<8xf32>, f32
      %ph{j} = vector.fptrunc %pe{j} : vector<8xf32> to vector<8xf16>
      vector.store %ph{j}, %p_view[%srow, %sj{j}c] : vector<8xf16>, view<64x{KW}xf16>''')
        L.append(f"      %ls{j} = scalar.addf {lprev or '%zf'}, %ps{j} : f32"); lprev = f"%ls{j}"
    L.append(f'''      %lsc = scalar.mulf %l_c, %alpha : f32
      %lnew = scalar.addf %lsc, {lprev} : f32
      %al16 = vector.splat %alpha : vector<16xf32>
      vector.store %al16, %a_view[%srow, %c0] : vector<16xf32>, view<64x16xf32>
      scf.yield {mprev}, %lnew : f32, f32
    }} else {{
      scf.yield %m_c, %l_c : f32, f32
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %alf = vector.fragment.load<result> %a_view[%wave_row, %c0] shape [%c16, %c16] : view<64x16xf32> -> vector<8xf32>''')
    for n in range(NK):
        L.append(f'''    %pk{n} = index.constant {16 * n} : index
    %pf{n} = vector.fragment.load<lhs> %p_view[%wave_row, %pk{n}] shape [%c16, %c16] : view<64x{KW}xf16> -> vector<16xf16>''')
    outs = []
    for d in range(ND):
        L.append(f"    %os{d} = vector.mulf %o{d}_c, %alf : vector<8xf32>")
        cur = f"%os{d}"
        for n in range(NK):
            L.append(f'''    %vt{d}_{n}_r = index.constant {16 * d} : index
    %vt{d}_{n}_row = index.add %vt{d}_{n}_r, %lane_row : index
    %rv{d}{n} = vector.load %v_stage_view[%vt{d}_{n}_row, %pk{n}] : view<{DP}x{KW}xf16> -> vector<16xf16>
    %rhv{d}{n} = vector.fragment<rhs> %rv{d}{n} shape [%c16, %c16] : vector<16xf16>
    %oa{d}_{n} = vector.mma %pf{n}, %rhv{d}{n}, {cur} : vector<16xf16>, vector<16xf16>, vector<8xf32>''')
            cur = f"%oa{d}_{n}"
        outs.append(cur)
    L.append(f'''    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield %m_n, %l_n, {", ".join(outs)} : f32, f32, {otypes}
  }}
  // 1 / l per row, then each 16 x 16 output tile through the wave's rows of the factor tile, columns < D, rows < tokens
  scf.if %soft {{
    %invl = scalar.divf %one, %l_f : f32
    %inv16 = vector.splat %invl : vector<16xf32>
    vector.store %inv16, %a_view[%srow, %c0] : vector<16xf32>, view<64x16xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %invf = vector.fragment.load<result> %a_view[%wave_row, %c0] shape [%c16, %c16] : view<64x16xf32> -> vector<8xf32>
  %ov = buffer.view %o[%zero] : buffer -> view<[%tokens]x{E}xf32>
  %orow_l = index.div %lane, %c2 : index
  %ohalf = index.rem %lane, %c2 : index
  %ocol = index.mul %ohalf, %c8 : index
  %orow_w = index.add %wave_row, %orow_l : index
  %orow_g = index.add %qbase, %orow_w : index
  %olive = index.cmp ult, %orow_g, %tokens : index''')
    for d in range(ND):
        L.append(f'''  %of{d} = vector.mulf %o{d}_f, %invf : vector<8xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  vector.fragment.store<result> %of{d}, %a_view[%wave_row, %c0] shape [%c16, %c16] : vector<8xf32>, view<64x16xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %oc{d}a = index.constant {16 * d} : index
  %oc{d} = index.add %oc{d}a, %ocol : index
  %ocl{d} = index.cmp ult, %oc{d}, %cD : index
  %ok{d} = scalar.andi %olive, %ocl{d} : i1
  scf.if %ok{d} {{
    %ox{d} = vector.load %a_view[%orow_w, %ocol] : view<64x16xf32> -> vector<8xf32>
    %obr{d} = index.assume %orow_g [lt(%orow_g, %tokens)] : index
    %ogc{d}a = index.add %hcol, %oc{d} : index
    %ogc{d} = index.assume %ogc{d}a [range(%ogc{d}a, 0, {E - 8})] : index
    vector.store %ox{d}, %ov[%obr{d}, %ogc{d}] : vector<8xf32>, view<[%tokens]x{E}xf32>
  }}''')
    L.append("  kernel.return\n}\n")
    src = "\n".join(l for l in L if l)
    return name, _rdna4.with_twins(src)

def attention_seg_lds(D, NH, S, scale, qseg, kseg, QB=64, KB=32):
    """attention(..., qseg, kseg) for long segments (granite4_vision: 576-patch tiles): a workgroup of QB lanes takes QB
    queries of one segment and one head (a query per lane), and the segment's keys and values pass through workgroup
    memory KB at a time, so every K/V row is read once per QB queries instead of once per query. Same launch ABI;
    qseg must be a multiple of QB and kseg of KB. Head rows are read in 8-wide chunks (any D multiple of 8)."""
    assert D % 8 == 0 and qseg % QB == 0 and kseg % KB == 0
    G = D // 8; NV = KB * G
    name = f"v_attn_{D}x{NH}_s{S}_seg{qseg}x{kseg}_lds{QB}x{KB}"
    L = [T('''kernel.def export("$NAME") @$NAME(%tokens: index) {
  %c1 = index.constant 1 : index
  %cqb = index.constant $QB : index
  %cqm = index.constant $QBM1 : index
  %t_up = index.add %tokens, %cqm : index
  %blocks = index.div %t_up, %cqb : index
  %heads = index.constant $NH : index
  kernel.launch.config workgroups(%blocks, %heads, %c1) workgroup_size(%cqb, %c1, %c1) : index
} launch(%tokens_arg: index, %gw_arg: index, %q: buffer, %k: buffer, %v: buffer, %o: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %blk = kernel.workgroup.id<x> : index
  %h_id = kernel.workgroup.id<y> : index
  %h = index.assume %h_id [range(%h_id, 0, $NHM1)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, $QBM1)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cqb = index.constant $QB : index
  %ckb = index.constant $KB : index
  %cG = index.constant $G : index
  %c8 = index.constant 8 : index
  %cD = index.constant $D : index
  %cqs = index.constant $QSEG : index
  %cks = index.constant $KSEG : index
  %cnv = index.constant $NV : index
  %zf = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %scale = scalar.constant $SCALE : f32
  %scv = vector.splat %scale : vector<8xf32>
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %qbase = index.mul %blk, %cqb : index
  %t0 = index.add %qbase, %lane : index
  %live = index.cmp ult, %t0, %tokens : index
  %t1 = scf.select %live, %t0, %c0 : index
  %t = index.assume %t1 [lt(%t1, %tokens)] : index
  %seg = index.div %qbase, %cqs : index
  %kbeg = index.mul %seg, %cks : index
  %qs_m1 = index.constant $QSEGM1 : index
  %nseg0 = index.add %tokens, %qs_m1 : index
  %nseg = index.div %nseg0, %cqs : index
  %kvn0 = index.mul %nseg, %cks : index
  %kvn = index.assume %kvn0 [range(%kvn0, 1, $KVMAX)] : index
  %hcol = index.mul %h, %cD : index
  %qv = buffer.view %q[%zero] : buffer -> view<[%tokens]x$Sxf32>
  %kv = buffer.view %k[%zero] : buffer -> view<[%kvn]x$Sxf32>
  %vv = buffer.view %v[%zero] : buffer -> view<[%kvn]x$Sxf32>
  %ks_bytes = index.constant $TB : offset
  %kst_b = buffer.alloca<workgroup> align(16) %ks_bytes : buffer
  %vst_b = buffer.alloca<workgroup> align(16) %ks_bytes : buffer
  %kst = buffer.view %kst_b[%zero] : buffer -> view<$KBx$Dxf32>
  %vst = buffer.view %vst_b[%zero] : buffer -> view<$KBx$Dxf32>''', NAME=name, QB=QB, QBM1=QB - 1, NH=NH, NHM1=NH - 1, MAXROWS=MAXROWS, KB=KB, G=G, D=D,
           QSEG=qseg, QSEGM1=qseg - 1, KSEG=kseg, NV=NV, SCALE=repr(float(scale)), KVMAX=MAXROWS * 8, S=S, TB=KB * D * 4)]
    for g in range(G):
        L.append(f'''  %qc{g}r = index.constant {8 * g} : index
  %qc{g}a = index.add %hcol, %qc{g}r : index
  %qc{g} = index.assume %qc{g}a [range(%qc{g}a, 0, {S - 8})] : index
  %qr{g} = vector.load %qv[%t, %qc{g}] : view<[%tokens]x{S}xf32> -> vector<8xf32>
  %q{g} = vector.mulf %qr{g}, %scv : vector<8xf32>''')
    accs = [f"%acc{g}" for g in range(G)]; vt = ", ".join(["vector<8xf32>"] * G)
    res = "f32, f32, " + vt
    L.append(f'''  %m_l, %l_l, {", ".join(a + "_o" for a in accs)} = scf.for %kc = [%c0 to %cks step %ckb](%m_c = %neg_big : f32, %l_c = %zf : f32, {", ".join(a + "_c = %zero8 : vector<8xf32>" for a in accs)}) -> ({res}) {{
    scf.for %i = [%lane to %cnv step %cqb] {{
      %bi = index.assume %i [lt(%i, %cnv)] : index
      %row = index.div %bi, %cG : index
      %brow = index.assume %row [lt(%row, %ckb)] : index
      %gg = index.rem %bi, %cG : index
      %col0 = index.mul %gg, %c8 : index
      %col = index.assume %col0 [range(%col0, 0, {D - 8})] : index
      %sr0 = index.add %kbeg, %kc : index
      %sr1 = index.add %sr0, %brow : index
      %sr = index.assume %sr1 [lt(%sr1, %kvn)] : index
      %sc0 = index.add %hcol, %col : index
      %scl = index.assume %sc0 [range(%sc0, 0, {S - 8})] : index
      %kx = vector.load %kv[%sr, %scl] : view<[%kvn]x{S}xf32> -> vector<8xf32>
      %vx = vector.load %vv[%sr, %scl] : view<[%kvn]x{S}xf32> -> vector<8xf32>
      vector.store %kx, %kst[%brow, %col] : vector<8xf32>, view<{KB}x{D}xf32>
      vector.store %vx, %vst[%brow, %col] : vector<8xf32>, view<{KB}x{D}xf32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %m_n, %l_n, {", ".join(a + "_n" for a in accs)} = scf.for %j = [%c0 to %ckb step %c1](%m_i = %m_c : f32, %l_i = %l_c : f32, {", ".join(a + "_i = " + a + "_c : vector<8xf32>" for a in accs)}) -> ({res}) {{
      %bj = index.assume %j [lt(%j, %ckb)] : index''')
    for g in range(G):
        L.append(f'''      %kcol{g} = index.constant {8 * g} : index
      %kr{g} = vector.load %kst[%bj, %kcol{g}] : view<{KB}x{D}xf32> -> vector<8xf32>
      %pd{g} = vector.mulf %q{g}, %kr{g} : vector<8xf32>
      %ps{g} = vector.reduce<addf> %pd{g}, %zf : vector<8xf32>, f32''')
    ssum = "%ps0"
    for g in range(1, G):
        L.append(f"      %ss{g} = scalar.addf {ssum}, %ps{g} : f32"); ssum = f"%ss{g}"
    L.append(f'''      %s = scalar.addf {ssum}, %zf : f32
      %mx = scalar.maxnumf %m_i, %s : f32
      %dm = scalar.subf %m_i, %mx : f32
      %corr = scalar.expf<afn> %dm : f32
      %ds = scalar.subf %s, %mx : f32
      %p = scalar.expf<afn> %ds : f32
      %lc = scalar.mulf %l_i, %corr : f32
      %ln = scalar.addf %lc, %p : f32
      %corrv = vector.splat %corr : vector<8xf32>
      %pv = vector.splat %p : vector<8xf32>''')
    for g in range(G):
        L.append(f'''      %vr{g} = vector.load %vst[%bj, %kcol{g}] : view<{KB}x{D}xf32> -> vector<8xf32>
      %ac{g} = vector.mulf %acc{g}_i, %corrv : vector<8xf32>
      %an{g} = vector.fmaf %vr{g}, %pv, %ac{g} : vector<8xf32>''')
    L.append(f'''      scf.yield %mx, %ln, {", ".join(f"%an{g}" for g in range(G))} : {res}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield %m_n, %l_n, {", ".join(a + "_n" for a in accs)} : {res}
  }}
  %one = scalar.constant 1.0 : f32
  %invl = scalar.divf %one, %l_l : f32
  %invv = vector.splat %invl : vector<8xf32>
  %ov = buffer.view %o[%zero] : buffer -> view<[%tokens]x{D * NH}xf32>
  scf.if %live {{''')
    for g in range(G):
        L.append(f'''    %oc{g}a = index.add %hcol, %qc{g}r : index
    %oc{g} = index.assume %oc{g}a [range(%oc{g}a, 0, {D * NH - 8})] : index
    %res{g} = vector.mulf %acc{g}_o, %invv : vector<8xf32>
    vector.store %res{g}, %ov[%t, %oc{g}] : vector<8xf32>, view<[%tokens]x{D * NH}xf32>''')
    L.append("  }\n  kernel.return\n}\n")
    return name, "\n".join(L)

def place_cols(N, NT, off):
    """y[r, off + c] = x[r, c] for x [rows, N] and y [rows, NT]: one projection into its slice of a wider output row
    (Qwen3-VL DeepStack: the main projection followed by one per deepstack layer)."""
    assert off + N <= NT
    name = f"v_place_{N}_{NT}_{off}"
    return name, T('''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %x: buffer, %y: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %cN = index.constant $N : index
  %coff = index.constant $OFF : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%rows]x$Nxf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%rows]x$NTxf32>
  scf.for %c = [%lane to %cN step %c256] {
    %bc = index.assume %c [lt(%c, %cN)] : index
    %val = view.load %xv[%row, %bc] : view<[%rows]x$Nxf32> -> f32
    %d = index.add %bc, %coff : index
    %bd = index.assume %d [lt(%d, $NT)] : index
    view.store %val, %yv[%row, %bd] : f32, view<[%rows]x$NTxf32>
  }
  kernel.return
}
''', NAME=name, N=N, NT=NT, OFF=off, MAXROWS=MAXROWS)

# ---- clamp with bounds from 1-element parameter tensors (Gemma4ClippableLinear) ----
def clamp():
    name = "v_clamp"
    return name, '''kernel.def export("v_clamp") @v_clamp(%n: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c255 = index.constant 255 : index
  %n_up = index.add %n, %c255 : index
  %groups = index.div %n_up, %c256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%n_arg: index, %x: buffer, %lo: buffer, %hi: buffer, %y: buffer) {
  %n = index.assume %n_arg [range(%n_arg, 1, 268435456)] : index
  %c256 = index.constant 256 : index
  %c0 = index.constant 0 : index
  %gid = kernel.workgroup.id<x> : index
  %lid = kernel.workitem.id<x> : index
  %i = index.madd %gid, %c256, %lid : index
  %live = index.cmp ult, %i, %n : index
  scf.if %live {
    %bi = index.assume %i [lt(%i, %n)] : index
    %zero = index.constant 0 : offset
    %lov = buffer.view %lo[%zero] : buffer -> view<1xf32>
    %hiv = buffer.view %hi[%zero] : buffer -> view<1xf32>
    %l = view.load %lov[%c0] : view<1xf32> -> f32
    %h = view.load %hiv[%c0] : view<1xf32> -> f32
    %xv = buffer.view %x[%zero] : buffer -> view<[%n]xf32>
    %a = view.load %xv[%bi] : view<[%n]xf32> -> f32
    %b = scalar.maxnumf %a, %l : f32
    %r = scalar.minnumf %b, %h : f32
    %yv = buffer.view %y[%zero] : buffer -> view<[%n]xf32>
    view.store %r, %yv[%bi] : f32, view<[%n]xf32>
  }
  kernel.return
}
'''

# ---- Pillow-compatible separable resample (llama.cpp mtmd img_tool::resize_pillow), u8 -> u8 ----
FILTERS = {"bilinear": 1.0, "bicubic": 2.0, "lanczos": 3.0}
def _filter_code(filt, x, out):
    if filt == "bilinear":
        return f'''      {out}_a = scalar.absf {x} : f32
      {out}_b = scalar.subf %onef, {out}_a : f32
      {out} = scalar.maxnumf {out}_b, %zf : f32'''
    if filt == "bicubic":   # a = -0.5
        return f'''      {out}_x = scalar.absf {x} : f32
      {out}_lt1 = scalar.cmpf olt, {out}_x, %onef : f32
      {out}_lt2 = scalar.cmpf olt, {out}_x, %twof : f32
      {out}_p1a = scalar.mulf {out}_x, %c1p5 : f32
      {out}_p1b = scalar.subf {out}_p1a, %c2p5 : f32
      {out}_p1c = scalar.mulf {out}_p1b, {out}_x : f32
      {out}_p1d = scalar.mulf {out}_p1c, {out}_x : f32
      {out}_p1 = scalar.addf {out}_p1d, %onef : f32
      {out}_p2a = scalar.subf {out}_x, %fivef : f32
      {out}_p2b = scalar.mulf {out}_p2a, {out}_x : f32
      {out}_p2c = scalar.addf {out}_p2b, %eightf : f32
      {out}_p2d = scalar.mulf {out}_p2c, {out}_x : f32
      {out}_p2e = scalar.subf {out}_p2d, %fourf : f32
      {out}_p2 = scalar.mulf {out}_p2e, %mhalf : f32
      {out}_q = scf.select {out}_lt2, {out}_p2, %zf : f32
      {out} = scf.select {out}_lt1, {out}_p1, {out}_q : f32'''
    if filt == "lanczos":   # sinc(x) sinc(x/3) on [-3, 3)
        return f'''      {out}_in0 = scalar.cmpf oge, {x}, %m3f : f32
      {out}_in1 = scalar.cmpf olt, {x}, %threef : f32
      {out}_in = scalar.andi {out}_in0, {out}_in1 : i1
      {out}_px = scalar.mulf {x}, %pif : f32
      {out}_px3 = scalar.divf {out}_px, %threef : f32
      {out}_s1 = scalar.sinf<afn> {out}_px : f32
      {out}_s3 = scalar.sinf<afn> {out}_px3 : f32
      {out}_num = scalar.mulf {out}_s1, {out}_s3 : f32
      {out}_den0 = scalar.mulf {out}_px, {out}_px3 : f32
      {out}_tiny = scalar.cmpf olt, {out}_den0, %tinyf : f32
      {out}_den1 = scalar.absf {out}_den0 : f32
      {out}_den = scalar.maxnumf {out}_den1, %tinyf : f32
      {out}_q = scalar.divf {out}_num, {out}_den : f32
      {out}_v = scf.select {out}_tiny, %onef, {out}_q : f32
      {out} = scf.select {out}_in, {out}_v, %zf : f32'''
    raise ValueError(filt)

def resize_pass(filt, axis, cin):
    """axis 'h': [rows, in_w, cin] u8 -> [rows, out_w, 3]; axis 'v': [in_h, cols, 3] -> [out_h, cols, 3]. One thread per output pixel."""
    sup = FILTERS[filt]; name = f"v_resize_{filt}_{axis}{cin}"
    if axis == "h":
        idx_in = "%src_idx = index.madd %row, %in_n, %xi : index\n      %el0 = index.mul %src_idx, %ccin : index"
        idx_out = "%dst_idx = index.madd %row, %out_n, %o : index"
    else:
        idx_in = "%src_idx = index.madd %xi, %cols, %col : index\n      %el0 = index.mul %src_idx, %ccin : index"
        idx_out = "%dst_idx = index.madd %o, %cols, %col : index"
    other = "%row" if axis == "h" else "%col"
    src = T('''kernel.def export("$NAME") @$NAME(%count: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c255 = index.constant 255 : index
  %n_up = index.add %count, %c255 : index
  %groups = index.div %n_up, %c256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%count_arg: index, %in_n_arg: index, %out_n_arg: index, %other_arg: index, %src: buffer, %dst: buffer) {
  %count = index.assume %count_arg [range(%count_arg, 1, 268435456)] : index
  %in_n = index.assume %in_n_arg [range(%in_n_arg, 1, 65536)] : index
  %out_n = index.assume %out_n_arg [range(%out_n_arg, 1, 65536)] : index
  %other = index.assume %other_arg [range(%other_arg, 1, 65536)] : index
  %cols = index.add %other, %c0x : index
  %c256 = index.constant 256 : index
  %gid = kernel.workgroup.id<x> : index
  %lid = kernel.workitem.id<x> : index
  %i = index.madd %gid, %c256, %lid : index
  %live = index.cmp ult, %i, %count : index
  scf.if %live {
    %zero = index.constant 0 : offset
    %c0 = index.constant 0 : index
    %c1 = index.constant 1 : index
    %c3 = index.constant 3 : index
    %ccin = index.constant $CIN : index
    %zf = scalar.constant 0.0 : f32
    %onef = scalar.constant 1.0 : f32
    %halff = scalar.constant 0.5 : f32
    %twof = scalar.constant 2.0 : f32
    %threef = scalar.constant 3.0 : f32
    %m3f = scalar.constant -3.0 : f32
    %fourf = scalar.constant 4.0 : f32
    %fivef = scalar.constant 5.0 : f32
    %eightf = scalar.constant 8.0 : f32
    %c1p5 = scalar.constant 1.5 : f32
    %c2p5 = scalar.constant 2.5 : f32
    %mhalf = scalar.constant -0.5 : f32
    %pif = scalar.constant 3.141592653589793 : f32
    %tinyf = scalar.constant 1.0e-12 : f32
    %fxp = scalar.constant 4194304.0 : f32
    %o = index.rem %i, %out_n : index
    $OTHERV = index.div %i, %out_n : index
    %in_i = index.cast %in_n : index to i32
    %out_i = index.cast %out_n : index to i32
    %in_f = scalar.sitofp %in_i : i32 to f32
    %out_f = scalar.sitofp %out_i : i32 to f32
    %scale = scalar.divf %in_f, %out_f : f32
    %fs = scalar.maxnumf %scale, %onef : f32
    %supc = scalar.constant $SUP : f32
    %support = scalar.mulf %supc, %fs : f32
    %ss = scalar.divf %onef, %fs : f32
    %oi = index.cast %o : index to i32
    %of = scalar.sitofp %oi : i32 to f32
    %oh = scalar.addf %of, %halff : f32
    %center = scalar.mulf %oh, %scale : f32
    %lo0 = scalar.subf %center, %support : f32
    %lo1 = scalar.addf %lo0, %halff : f32
    %lo2 = scalar.fptosi %lo1 : f32 to i32
    %zi = scalar.constant 0 : i32
    %lo3 = scalar.maxsi %lo2, %zi : i32
    %hi0 = scalar.addf %center, %support : f32
    %hi1 = scalar.addf %hi0, %halff : f32
    %hi2 = scalar.fptosi %hi1 : f32 to i32
    %hi3 = scalar.minsi %hi2, %in_i : i32
    %lo4 = scalar.assume %lo3 [range(%lo3, 0, 65536)] : i32
    %hi4 = scalar.assume %hi3 [range(%hi3, 0, 65536)] : i32
    %xlo = index.cast %lo4 : i32 to index
    %xhi = index.cast %hi4 : i32 to index
    %ww = scf.for %xi = [%xlo to %xhi step %c1](%acc = %zf : f32) -> (f32) {
      %xii = index.cast %xi : index to i32
      %xf = scalar.sitofp %xii : i32 to f32
      %d0 = scalar.subf %xf, %center : f32
      %d1 = scalar.addf %d0, %halff : f32
      %d = scalar.mulf %d1, %ss : f32
$FILTER_W
      %na = scalar.addf %acc, %wv : f32
      scf.yield %na : f32
    }
    %wnz = scalar.cmpf one, %ww, %zf : f32
    %wdiv = scf.select %wnz, %ww, %onef : f32
    %srcn = index.constant 268435456 : index
    %sv = buffer.view %src[%zero] : buffer -> view<[%srcn]xi8>
    %bias = scalar.constant 2097152 : i32
    %s0, %s1, %s2 = scf.for %xi = [%xlo to %xhi step %c1](%a0 = %bias : i32, %a1 = %bias : i32, %a2 = %bias : i32) -> (i32, i32, i32) {
      %xii = index.cast %xi : index to i32
      %xf = scalar.sitofp %xii : i32 to f32
      %d0 = scalar.subf %xf, %center : f32
      %d1 = scalar.addf %d0, %halff : f32
      %d = scalar.mulf %d1, %ss : f32
$FILTER_W
      %wn = scalar.divf %wv, %wdiv : f32
      %wfx = scalar.mulf %wn, %fxp : f32
      %neg = scalar.cmpf olt, %wn, %zf : f32
      %rnd = scf.select %neg, %mhalf, %halff : f32
      %wr = scalar.addf %wfx, %rnd : f32
      %wi = scalar.fptosi %wr : f32 to i32
      $IDXIN
      %el = index.assume %el0 [lt(%el0, %srcn)] : index
      %el1r = index.add %el0, %c1 : index
      %el1 = index.assume %el1r [lt(%el1r, %srcn)] : index
      %el2r = index.add %el1r, %c1 : index
      %el2 = index.assume %el2r [lt(%el2r, %srcn)] : index
      %p0r = view.load %sv[%el] : view<[%srcn]xi8> -> i8
      %p1r = view.load %sv[%el1] : view<[%srcn]xi8> -> i8
      %p2r = view.load %sv[%el2] : view<[%srcn]xi8> -> i8
      %p0 = scalar.extui %p0r : i8 to i32
      %p1 = scalar.extui %p1r : i8 to i32
      %p2 = scalar.extui %p2r : i8 to i32
      %m0 = scalar.muli %p0, %wi : i32
      %m1 = scalar.muli %p1, %wi : i32
      %m2 = scalar.muli %p2, %wi : i32
      %n0 = scalar.addi %a0, %m0 : i32
      %n1 = scalar.addi %a1, %m1 : i32
      %n2 = scalar.addi %a2, %m2 : i32
      scf.yield %n0, %n1, %n2 : i32, i32, i32
    }
    %sh = scalar.constant 22 : i32
    %c255i = scalar.constant 255 : i32
    $IDXOUT
    %dstn = index.constant 268435456 : index
    %dv = buffer.view %dst[%zero] : buffer -> view<[%dstn]xi8>
    %de0 = index.mul %dst_idx, %c3 : index
$STORES
  }
  kernel.return
}
''', NAME=name, CIN=cin, SUP=repr(sup), OTHERV=other, IDXIN=idx_in, IDXOUT=idx_out,
       FILTER_W=_filter_code(filt, "%d", "%wv"),
       STORES="\n".join(f'''    %q{c}a = scalar.shrsi %s{c}, %sh : i32
    %q{c}b = scalar.maxsi %q{c}a, %zi : i32
    %q{c}c = scalar.minsi %q{c}b, %c255i : i32
    %q{c} = scalar.trunci %q{c}c : i32 to i8
    %dc{c}r = index.add %de0, %c{['0', '1', '1'][c]}x{c} : index
    %dc{c} = index.assume %dc{c}r [lt(%dc{c}r, %dstn)] : index
    view.store %q{c}, %dv[%dc{c}] : i8, view<[%dstn]xi8>''' for c in range(3)))
    src = src.replace("%c1x1", "%c1").replace("%c0x0", "%c0").replace("%c1x2", "%c2x")
    src = src.replace("    %de0 = index.mul %dst_idx, %c3 : index", "    %de0 = index.mul %dst_idx, %c3 : index\n    %c2x = index.constant 2 : index")
    src = src.replace("  %cols = index.add %other, %c0x : index\n", "")
    if axis == "v":
        src = src.replace("$OTHERV", "")
        src = src.replace("    %col = index.div %i, %out_n : index", "    %o_v = index.div %i, %other : index\n    %col = index.rem %i, %other : index").replace("    %o = index.rem %i, %out_n : index\n", "")
        src = src.replace("%oi = index.cast %o : index to i32", "%oi = index.cast %o_v : index to i32").replace("%dst_idx = index.madd %o, %cols, %col : index", "%dst_idx = index.madd %o_v, %other, %col : index").replace("%src_idx = index.madd %xi, %cols, %col : index", "%src_idx = index.madd %xi, %other, %col : index")
    return name, src

def copy():
    """y[i] = x[i] for n f32 values."""
    return "v_copy", '''kernel.def export("v_copy") @v_copy(%n: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c255 = index.constant 255 : index
  %n_up = index.add %n, %c255 : index
  %groups = index.div %n_up, %c256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%n_arg: index, %x: buffer, %y: buffer) {
  %n = index.assume %n_arg [range(%n_arg, 1, 268435456)] : index
  %c256 = index.constant 256 : index
  %gid = kernel.workgroup.id<x> : index
  %lid = kernel.workitem.id<x> : index
  %i = index.madd %gid, %c256, %lid : index
  %live = index.cmp ult, %i, %n : index
  scf.if %live {
    %bi = index.assume %i [lt(%i, %n)] : index
    %zero = index.constant 0 : offset
    %xv = buffer.view %x[%zero] : buffer -> view<[%n]xf32>
    %a = view.load %xv[%bi] : view<[%n]xf32> -> f32
    %yv = buffer.view %y[%zero] : buffer -> view<[%n]xf32>
    view.store %a, %yv[%bi] : f32, view<[%n]xf32>
  }
  kernel.return
}
'''

# ---- granite4_vision (llava-next anyres tiles + WindowQFormer projector) ----
def pos_tile(E, n):
    """y[t] += tab[t % n]: one learned position table per tile of n patches (tiles stacked along the token axis)."""
    name = f"v_pos_tile_{E}_{n}"
    return name, T('''kernel.def export("$NAME") @$NAME(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, %tab: buffer, %y: buffer) {
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
  %t_id = kernel.workgroup.id<x> : index
  %t = index.assume %t_id [lt(%t_id, %tokens)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %cE = index.constant $E : index
  %cn = index.constant $N : index
  %p0 = index.rem %t, %cn : index
  %p = index.assume %p0 [lt(%p0, %cn)] : index
  %tv = buffer.view %tab[%zero] : buffer -> view<$Nx$Exf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%tokens]x$Exf32>
  scf.for %e = [%lane to %cE step %c256] {
    %be = index.assume %e [lt(%e, %cE)] : index
    %a = view.load %yv[%t, %be] : view<[%tokens]x$Exf32> -> f32
    %b = view.load %tv[%p, %be] : view<$Nx$Exf32> -> f32
    %s = scalar.addf %a, %b : f32
    view.store %s, %yv[%t, %be] : f32, view<[%tokens]x$Exf32>
  }
  kernel.return
}
''', NAME=name, E=E, N=n, MAXROWS=MAXROWS)

def qf_gather(E, side, win, mode):
    """Rows of side x side raster grids (one per tile) -> window order of the grid after a 2x downsample, plus a per-position
    table: y[(tile, w, p)] = sample(x, tile, y, x) + tab[p], window w of win x win positions p. mode "copy" (no downsample:
    the QFormer's keys, tab = img_pos), "avg" (2x2 mean, ggml_pool_2d) or "pickK" (the strided 2x pick at offset K:
    dy = K >> 1 & 1, dx = K & 1) for its queries (tab = query)."""
    f = 1 if mode == "copy" else 2; s2 = side // f; assert s2 % win == 0
    name = f"v_qf_gather_{E}_{side}_{win}_{mode}"
    if mode == "copy":
        sample = '''      %src = index.madd %yy, %cside, %xx : index
      %srcb = index.add %base, %src : index
      %bs = index.assume %srcb [lt(%srcb, %xn)] : index
      %val = view.load %xv[%bs, %be] : view<[%xn]x$Exf32> -> f32'''
    elif mode == "avg":   # ggml_pool_2d AVG: sum in (ky, kx) order, then divided by the kernel area
        sample = "\n".join(f'''      %sy{d} = index.madd %yy, %c2, %cd{d // 2} : index
      %sx{d} = index.madd %xx, %c2, %cd{d % 2} : index
      %sr{d} = index.madd %sy{d}, %cside, %sx{d} : index
      %sb{d}r = index.add %base, %sr{d} : index
      %sb{d} = index.assume %sb{d}r [lt(%sb{d}r, %xn)] : index
      %v{d} = view.load %xv[%sb{d}, %be] : view<[%xn]x$Exf32> -> f32''' for d in range(4)) + '''
      %s01 = scalar.addf %v0, %v1 : f32
      %s012 = scalar.addf %s01, %v2 : f32
      %s0123 = scalar.addf %s012, %v3 : f32
      %four = scalar.constant 4.0 : f32
      %val = scalar.divf %s0123, %four : f32'''
    else:
        k = int(mode[4:])
        sample = f'''      %sy = index.madd %yy, %c2, %cd{(k >> 1) & 1} : index
      %sx = index.madd %xx, %c2, %cd{k & 1} : index
      %sr = index.madd %sy, %cside, %sx : index
      %sbr = index.add %base, %sr : index
      %bs = index.assume %sbr [lt(%sbr, %xn)] : index
      %val = view.load %xv[%bs, %be] : view<[%xn]x$Exf32> -> f32'''
    return name, T('''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %x: buffer, %tab: buffer, %y: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %r_id = kernel.workgroup.id<x> : index
  %r = index.assume %r_id [lt(%r_id, %rows)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c2 = index.constant 2 : index
  %cd0 = index.constant 0 : index
  %cd1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cE = index.constant $E : index
  %cside = index.constant $SIDE : index
  %cper = index.constant $PER : index
  %carea = index.constant $AREA : index
  %cww = index.constant $WW : index
  %cwin = index.constant $WIN : index
  %cnw = index.constant $NW : index
  %tiles = index.div %rows, %cper : index
  %xn0 = index.mul %tiles, %carea : index
  %xn = index.assume %xn0 [range(%xn0, 1, $XMAX)] : index
  %tile = index.div %r, %cper : index
  %idx = index.rem %r, %cper : index
  %w = index.div %idx, %cww : index
  %p0 = index.rem %idx, %cww : index
  %p = index.assume %p0 [lt(%p0, %cww)] : index
  %wy = index.div %w, %cnw : index
  %wx = index.rem %w, %cnw : index
  %py = index.div %p, %cwin : index
  %px = index.rem %p, %cwin : index
  %yy = index.madd %wy, %cwin, %py : index
  %xx = index.madd %wx, %cwin, %px : index
  %base = index.mul %tile, %carea : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%xn]x$Exf32>
  %tv = buffer.view %tab[%zero] : buffer -> view<$WWx$Exf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%rows]x$Exf32>
  scf.for %e = [%lane to %cE step %c256] {
    %be = index.assume %e [lt(%e, %cE)] : index
$SAMPLE
    %b = view.load %tv[%p, %be] : view<$WWx$Exf32> -> f32
    %s = scalar.addf %val, %b : f32
    view.store %s, %yv[%r, %be] : f32, view<[%rows]x$Exf32>
  }
  kernel.return
}
'''.replace("$SAMPLE", sample.replace("      ", "    ")), NAME=name, E=E, SIDE=side, PER=s2 * s2, AREA=side * side, WW=win * win, WIN=win,
             NW=s2 // win, XMAX=MAXROWS * 8, MAXROWS=MAXROWS)

def place_perm(N, NT, off, side, win):
    """y[raster(r), off + c] = x[r, c]: rows in window order (tile, window, position) of side x side grids back to raster
    order, into columns [off, off + N) of the NT-wide output rows (granite4_vision: each QFormer block's slice)."""
    assert off + N <= NT and side % win == 0
    name = f"v_place_perm_{N}_{NT}_{off}_{side}_{win}"
    return name, T('''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %x: buffer, %y: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %r_id = kernel.workgroup.id<x> : index
  %r = index.assume %r_id [lt(%r_id, %rows)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %cN = index.constant $N : index
  %coff = index.constant $OFF : index
  %carea = index.constant $AREA : index
  %cside = index.constant $SIDE : index
  %cww = index.constant $WW : index
  %cwin = index.constant $WIN : index
  %cnw = index.constant $NW : index
  %tile = index.div %r, %carea : index
  %idx = index.rem %r, %carea : index
  %w = index.div %idx, %cww : index
  %p = index.rem %idx, %cww : index
  %wy = index.div %w, %cnw : index
  %wx = index.rem %w, %cnw : index
  %py = index.div %p, %cwin : index
  %px = index.rem %p, %cwin : index
  %yy = index.madd %wy, %cwin, %py : index
  %xx = index.madd %wx, %cwin, %px : index
  %ras = index.madd %yy, %cside, %xx : index
  %base = index.mul %tile, %carea : index
  %d0 = index.add %base, %ras : index
  %d = index.assume %d0 [lt(%d0, %rows)] : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%rows]x$Nxf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%rows]x$NTxf32>
  scf.for %c = [%lane to %cN step %c256] {
    %bc = index.assume %c [lt(%c, %cN)] : index
    %val = view.load %xv[%r, %bc] : view<[%rows]x$Nxf32> -> f32
    %dc0 = index.add %bc, %coff : index
    %dc = index.assume %dc0 [lt(%dc0, $NT)] : index
    view.store %val, %yv[%d, %dc] : f32, view<[%rows]x$NTxf32>
  }
  kernel.return
}
''', NAME=name, N=N, NT=NT, OFF=off, AREA=side * side, SIDE=side, WW=win * win, WIN=win, NW=side // win, MAXROWS=MAXROWS)

def tile_stack(S):
    """Stacked u8 RGB tiles [tiles * S, S, 3]: tile 0 = the overview (S x S), tile 1 + ty * gx + tx = that S x S block of the
    padded grid canvas, whose centred (cw x ch) content at (offx, offy) is the resized image and black elsewhere."""
    name = f"v_tile_stack_{S}"
    return name, T('''kernel.def export("$NAME") @$NAME(%n: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c255 = index.constant 255 : index
  %n_up = index.add %n, %c255 : index
  %groups = index.div %n_up, %c256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%n_arg: index, %gx_arg: index, %cw_arg: index, %ch_arg: index, %offx_arg: index, %offy_arg: index, %ov: buffer, %rf: buffer, %pix: buffer) {
  %n = index.assume %n_arg [range(%n_arg, 1, 268435456)] : index
  %gx = index.assume %gx_arg [range(%gx_arg, 1, 1024)] : index
  %cw = index.assume %cw_arg [range(%cw_arg, 1, 65536)] : index
  %ch = index.assume %ch_arg [range(%ch_arg, 1, 65536)] : index
  %offx = index.assume %offx_arg [range(%offx_arg, 0, 65536)] : index
  %offy = index.assume %offy_arg [range(%offy_arg, 0, 65536)] : index
  %c256 = index.constant 256 : index
  %gid = kernel.workgroup.id<x> : index
  %lid = kernel.workitem.id<x> : index
  %i = index.madd %gid, %c256, %lid : index
  %live = index.cmp ult, %i, %n : index
  scf.if %live {
    %bi = index.assume %i [lt(%i, %n)] : index
    %zero = index.constant 0 : offset
    %c0 = index.constant 0 : index
    %c1i = index.constant 1 : index
    %c3 = index.constant 3 : index
    %cS = index.constant $S : index
    %big = index.constant 268435456 : index
    %px = index.div %bi, %c3 : index
    %cc = index.rem %bi, %c3 : index
    %yy = index.div %px, %cS : index
    %xx = index.rem %px, %cS : index
    %tile = index.div %yy, %cS : index
    %py = index.rem %yy, %cS : index
    %z8 = scalar.constant 0 : i8
    %is_ov = index.cmp eq, %tile, %c0 : index
    %v = scf.if %is_ov -> (i8) {
      %o0 = index.madd %py, %cS, %xx : index
      %o1 = index.madd %o0, %c3, %cc : index
      %ob = index.assume %o1 [lt(%o1, %big)] : index
      %ovv = buffer.view %ov[%zero] : buffer -> view<[%big]xi8>
      %a = view.load %ovv[%ob] : view<[%big]xi8> -> i8
      scf.yield %a : i8
    } else {
      %k = index.sub %tile, %c1i : index
      %ty = index.div %k, %gx : index
      %tx = index.rem %k, %gx : index
      %cy = index.madd %ty, %cS, %py : index
      %cx = index.madd %tx, %cS, %xx : index
      %y_lo = index.cmp uge, %cy, %offy : index
      %x_lo = index.cmp uge, %cx, %offx : index
      %ylim = index.add %offy, %ch : index
      %xlim = index.add %offx, %cw : index
      %y_hi = index.cmp ult, %cy, %ylim : index
      %x_hi = index.cmp ult, %cx, %xlim : index
      %in_y = scalar.andi %y_lo, %y_hi : i1
      %in_x = scalar.andi %x_lo, %x_hi : i1
      %inside = scalar.andi %in_y, %in_x : i1
      %b = scf.if %inside -> (i8) {
        %ry = index.sub %cy, %offy : index
        %rx = index.sub %cx, %offx : index
        %r0 = index.madd %ry, %cw, %rx : index
        %r1 = index.madd %r0, %c3, %cc : index
        %rb = index.assume %r1 [lt(%r1, %big)] : index
        %rfv = buffer.view %rf[%zero] : buffer -> view<[%big]xi8>
        %c = view.load %rfv[%rb] : view<[%big]xi8> -> i8
        scf.yield %c : i8
      } else {
        scf.yield %z8 : i8
      }
      scf.yield %b : i8
    }
    %pv = buffer.view %pix[%zero] : buffer -> view<[%n]xi8>
    view.store %v, %pv[%bi] : i8, view<[%n]xi8>
  }
  kernel.return
}
''', NAME=name, S=S)

def anyres_assemble(C, NL, OS):
    """The image's rows from per-tile rows (OS x OS each, raster): the overview's OS^2 rows, then rows y < uh of the
    unpadded tile grid (grid token (x + ox, y + oy) of the gx-wide grid), each followed by the newline row: the NL-wide
    image_newline repeated across the C-wide row (llama.cpp build_anyres_assembly)."""
    name = f"v_anyres_{C}_{NL}_{OS}"
    return name, T('''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %gx_arg: index, %uw_arg: index, %ox_arg: index, %oy_arg: index, %src: buffer, %nl: buffer, %dst: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %gx = index.assume %gx_arg [range(%gx_arg, 1, 1024)] : index
  %uw = index.assume %uw_arg [range(%uw_arg, 1, 16384)] : index
  %ox = index.assume %ox_arg [range(%ox_arg, 0, 16384)] : index
  %oy = index.assume %oy_arg [range(%oy_arg, 0, 16384)] : index
  %r_id = kernel.workgroup.id<x> : index
  %r = index.assume %r_id [lt(%r_id, %rows)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cC = index.constant $C : index
  %cNL = index.constant $NL : index
  %cos = index.constant $OS : index
  %cov = index.constant $OV : index
  %srcn = index.constant $MAXROWS : index
  %is_ov = index.cmp ult, %r, %cov : index
  %rr0 = index.sub %r, %cov : index
  %rr1 = scf.select %is_ov, %c0, %rr0 : index
  %rr = index.assume %rr1 [range(%rr1, 0, $MAXROWS)] : index
  %up1 = index.add %uw, %c1 : index
  %gy0 = index.div %rr, %up1 : index
  %gx0 = index.rem %rr, %up1 : index
  %nl_col = index.cmp eq, %gx0, %uw : index
  %not_ov = index.cmp uge, %r, %cov : index
  %is_nl = scalar.andi %not_ov, %nl_col : i1
  %Y = index.add %gy0, %oy : index
  %X = index.add %gx0, %ox : index
  %ty = index.div %Y, %cos : index
  %tx = index.div %X, %cos : index
  %iy = index.rem %Y, %cos : index
  %ix = index.rem %X, %cos : index
  %t0 = index.madd %ty, %gx, %tx : index
  %tile = index.add %t0, %c1 : index
  %in0 = index.madd %iy, %cos, %ix : index
  %grid_row = index.madd %tile, %cov, %in0 : index
  %srow0 = scf.select %is_ov, %r, %grid_row : index
  %srow1 = scf.select %is_nl, %c0, %srow0 : index
  %srow = index.assume %srow1 [range(%srow1, 0, $MAXROWSM1)] : index
  %sv = buffer.view %src[%zero] : buffer -> view<[%srcn]x$Cxf32>
  %nv = buffer.view %nl[%zero] : buffer -> view<$NLxf32>
  %dv = buffer.view %dst[%zero] : buffer -> view<[%rows]x$Cxf32>
  scf.for %c = [%lane to %cC step %c256] {
    %bc = index.assume %c [lt(%c, %cC)] : index
    %val = scf.if %is_nl -> (f32) {
      %nc0 = index.rem %bc, %cNL : index
      %nc = index.assume %nc0 [lt(%nc0, %cNL)] : index
      %a = view.load %nv[%nc] : view<$NLxf32> -> f32
      scf.yield %a : f32
    } else {
      %b = view.load %sv[%srow, %bc] : view<[%srcn]x$Cxf32> -> f32
      scf.yield %b : f32
    }
    view.store %val, %dv[%r, %bc] : f32, view<[%rows]x$Cxf32>
  }
  kernel.return
}
''', NAME=name, C=C, NL=NL, OS=OS, OV=OS * OS, MAXROWS=MAXROWS, MAXROWSM1=MAXROWS - 1)

# ---- minicpmv4_7 (MiniCPM-V 4.7): tiles of two sizes stacked along the token axis ----
# The image is an overview tile (oph x opw patches) and ns slice tiles (sph x spw each); tokens are tile by tile (the
# overview first) and, inside a tile, in "block4" order: 4x4 patch blocks in raster order, each as 2x2 sub-blocks of 2x2
# patches (both Z order). Both 2x2 merges (the ViT merger's and the final one) are then reshapes of 4 consecutive rows,
# and the ViT merger's 2x2 windows are 4 consecutive rows. Pixels: the tiles stacked top to bottom in one image
# img_w = max(tile widths) wide, each left-aligned (the overview at patch row 0, slice k at row oph + k * sph).
MCV_GEO = "%tov_arg: index, %opw_arg: index, %oph_arg: index, %tsl_arg: index, %spw_arg: index, %sph_arg: index"

def mcv_geo_code():
    return T('''  %tov = index.assume %tov_arg [range(%tov_arg, 16, $MAXROWS)] : index
  %opw = index.assume %opw_arg [range(%opw_arg, 4, 4096)] : index
  %oph = index.assume %oph_arg [range(%oph_arg, 4, 4096)] : index
  %tsl0 = index.max %tsl_arg, %c1 : index
  %tsl = index.assume %tsl0 [range(%tsl0, 1, $MAXROWS)] : index
  %spw0 = index.max %spw_arg, %c1 : index
  %spw = index.assume %spw0 [range(%spw0, 1, 4096)] : index
  %sph = index.assume %sph_arg [range(%sph_arg, 0, 4096)] : index''', MAXROWS=MAXROWS)

def mcv_order_code(t="%t"):
    """Loom lines defining %py, %px (patch coordinates in the stacked image), %tr, %tc (inside the tile) and %tph, %tpw
    (the tile's patch grid) for token t (mcv_geo_code first)."""
    return f'''  %mo_c2 = index.constant 2 : index
  %mo_c4 = index.constant 4 : index
  %mo_c16 = index.constant 16 : index
  %mo_ov = index.cmp ult, {t}, %tov : index
  %mo_tt = index.max {t}, %tov : index
  %mo_l1_raw = index.sub %mo_tt, %tov : index
  %mo_l1 = index.assume %mo_l1_raw [range(%mo_l1_raw, 0, 65535)] : index
  %mo_k = index.div %mo_l1, %tsl : index
  %mo_l2 = index.rem %mo_l1, %tsl : index
  %mo_loc0 = scf.select %mo_ov, {t}, %mo_l2 : index
  %mo_loc = index.assume %mo_loc0 [range(%mo_loc0, 0, 65535)] : index
  %tpw = scf.select %mo_ov, %opw, %spw : index
  %tph = scf.select %mo_ov, %oph, %sph : index
  %mo_r0s = index.madd %mo_k, %sph, %oph : index
  %mo_r0 = scf.select %mo_ov, %c0, %mo_r0s : index
  %mo_bw0 = index.div %tpw, %mo_c4 : index
  %mo_bw1 = index.max %mo_bw0, %c1 : index
  %mo_bw = index.assume %mo_bw1 [range(%mo_bw1, 1, 1024)] : index
  %mo_b = index.div %mo_loc, %mo_c16 : index
  %mo_sub = index.rem %mo_loc, %mo_c16 : index
  %mo_br = index.div %mo_b, %mo_bw : index
  %mo_bc = index.rem %mo_b, %mo_bw : index
  %mo_s1 = index.div %mo_sub, %mo_c4 : index
  %mo_s0 = index.rem %mo_sub, %mo_c4 : index
  %mo_s1r = index.div %mo_s1, %mo_c2 : index
  %mo_s1c = index.rem %mo_s1, %mo_c2 : index
  %mo_s0r = index.div %mo_s0, %mo_c2 : index
  %mo_s0c = index.rem %mo_s0, %mo_c2 : index
  %mo_rr = index.madd %mo_s1r, %mo_c2, %mo_s0r : index
  %mo_cc = index.madd %mo_s1c, %mo_c2, %mo_s0c : index
  %mo_tr = index.madd %mo_br, %mo_c4, %mo_rr : index
  %mo_tc = index.madd %mo_bc, %mo_c4, %mo_cc : index
  %tr = index.assume %mo_tr [range(%mo_tr, 0, 4095)] : index
  %tc = index.assume %mo_tc [range(%mo_tc, 0, 4095)] : index
  %mo_py = index.add %mo_r0, %tr : index
  %py = index.assume %mo_py [range(%mo_py, 0, 65535)] : index
  %px = index.add %tc, %c0 : index'''

_RASTER_ORDER = "  %py = index.div %t, %gw : index\n  %px = index.rem %t, %gw : index"

def _mcv_geo_abi(src, name, old_name):
    """A patch kernel's (tokens, gw, ...) ABI -> (tokens, tile geometry, ...) and the raster order -> mcv order."""
    src = src.replace(old_name, name)
    for a, b in (("%gw_arg: index, ", MCV_GEO + ", "), ("  %gw = index.assume %gw_arg [range(%gw_arg, 1, 1024)] : index\n", ""),
                 (_RASTER_ORDER, "  %c1_g = index.constant 1 : index\n" + mcv_geo_code().replace("%c1", "%c1_g") + "\n" + mcv_order_code())):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    return src

def mcv_patch_embed(P, E, fmt, bias=True):
    """patch_embed (scalar dot products) on the stacked tiles, tokens in mcv order."""
    old, src = patch_embed(P, E, fmt, "raster", bias=bias)
    name = old.replace("v_patch_", "v_mcv_patch_")
    return name, _mcv_geo_abi(src, name, old)

def mcv_pos(E, side=70):
    """y[t] += tab[(side * r) / ph * side + (side * c) / pw]: SigLIP's bucketed learned positions (llama.cpp: floor(70 i / ph))
    for the token's (r, c) in its tile's ph x pw patch grid."""
    name = f"v_mcv_pos_{E}_{side}"
    return name, T('''kernel.def export("$NAME") @$NAME(%tokens: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%tokens_arg: index, $GEO, %tab: buffer, %y: buffer) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, $MAXROWS)] : index
$GEOCODE
  %t_id = kernel.workgroup.id<x> : index
  %t = index.assume %t_id [lt(%t_id, %tokens)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %cE = index.constant $E : index
  %cside = index.constant $SIDE : index
  %cn = index.constant $N : index
$ORDER
  %ph1 = index.max %tph, %c1 : index
  %pw1 = index.max %tpw, %c1 : index
  %sr = index.mul %tr, %cside : index
  %sc = index.mul %tc, %cside : index
  %br = index.div %sr, %ph1 : index
  %bc = index.div %sc, %pw1 : index
  %p0 = index.madd %br, %cside, %bc : index
  %cn1 = index.constant $NM1 : index
  %p1 = index.min %p0, %cn1 : index
  %p = index.assume %p1 [range(%p1, 0, $NM1)] : index
  %tv = buffer.view %tab[%zero] : buffer -> view<$Nx$Exf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%tokens]x$Exf32>
  scf.for %e = [%lane to %cE step %c256] {
    %be = index.assume %e [lt(%e, %cE)] : index
    %a = view.load %yv[%t, %be] : view<[%tokens]x$Exf32> -> f32
    %b = view.load %tv[%p, %be] : view<$Nx$Exf32> -> f32
    %s = scalar.addf %a, %b : f32
    view.store %s, %yv[%t, %be] : f32, view<[%tokens]x$Exf32>
  }
  kernel.return
}
''', NAME=name, E=E, SIDE=side, N=side * side, NM1=side * side - 1, MAXROWS=MAXROWS, GEO=MCV_GEO, GEOCODE=mcv_geo_code(), ORDER=mcv_order_code())

def mcv_attention(D, NH, S, scale):
    """attention (scalar) with block-diagonal tiles of two runtime sizes: token t < tov sees keys [0, tov), a later token
    the keys of its tsl-token slice [tov + s tsl, tov + (s + 1) tsl). Launch (tokens, tov, tsl, q, k, v, o)."""
    old, src = attention(D, NH, S, 0, 0, 0, scale)
    name = old.replace("v_attn_", "v_mcv_attn_")
    src = src.replace(old, name)
    for a, b in (("launch(%tokens_arg: index, %gw_arg: index, ", "launch(%tokens_arg: index, %tov_arg: index, %tsl_arg: index, "),
                 ("  %gw = index.assume %gw_arg [range(%gw_arg, 1, 4096)] : index\n", ""),
                 ("  %qv = buffer.view %q[%zero]", '''  %tov = index.assume %tov_arg [range(%tov_arg, 1, $MAXROWS)] : index
  %tsl0 = index.max %tsl_arg, %c1 : index
  %tsl = index.assume %tsl0 [range(%tsl0, 1, $MAXROWS)] : index
  %t_ov = index.cmp ult, %t, %tov : index
  %t_tt = index.max %t, %tov : index
  %t_l1_raw = index.sub %t_tt, %tov : index
  %t_l1 = index.assume %t_l1_raw [range(%t_l1_raw, 0, 65535)] : index
  %t_s = index.div %t_l1, %tsl : index
  %kbeg_s = index.madd %t_s, %tsl, %tov : index
  %kbeg = scf.select %t_ov, %c0, %kbeg_s : index
  %klen = scf.select %t_ov, %tov, %tsl : index
  %qv = buffer.view %q[%zero]'''.replace("$MAXROWS", str(MAXROWS))),
                 ("[%lane to %tokens step %c32]", "[%lane to %klen step %c32]"),
                 ("    %bj = index.assume %j [lt(%j, %tokens)] : index", "    %jk = index.add %kbeg, %j : index\n    %jc = index.min %jk, %tokens : index\n    %bj = index.assume %jc [lt(%jc, %tokens)] : index")):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    return name, src

def mcv_attention_wmma(D, NH, S, scale, KB=32):
    """attention_seg_wmma's full mode over the tiles (mcv_attention's segments): workgroups take 64 queries of one tile
    (ceil(tov / 64) blocks for the overview, ceil(tsl / 64) per slice), keys past the tile's end are masked.
    Grid [tokens, tov, tsl]; launch (tokens, tov, tsl, q, k, v, o)."""
    old, src = attention_seg_wmma(D, NH, S, scale, 0, 0, KB=KB)
    name = old.replace("v_attn_", "v_mcv_attn_")
    src = src.replace(old, name)
    # (the header of every kernel in src: the gfx12 twin <name>_rdna4 too)
    for a, b in (('''(%tokens: index) {
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %c63 = index.constant 63 : index
  %t_up = index.add %tokens, %c63 : index
  %blocks = index.div %t_up, %c64 : index''', f'''(%tokens: index, %tov: index, %tsl: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %c63 = index.constant 63 : index
  %ov_up = index.add %tov, %c63 : index
  %ov_blocks = index.div %ov_up, %c64 : index
  %tsl1 = index.max %tsl, %c1 : index
  %sl_up = index.add %tsl1, %c63 : index
  %sl_blocks = index.div %sl_up, %c64 : index
  %rest_tt = index.max %tokens, %tov : index
  %rest_raw = index.sub %rest_tt, %tov : index
  %rest = index.assume %rest_raw [range(%rest_raw, 0, 65535)] : index
  %nsl = index.div %rest, %tsl1 : index
  %slb = index.mul %nsl, %sl_blocks : index
  %blocks = index.add %ov_blocks, %slb : index'''),
                 ("launch(%tokens_arg: index, %gw_arg: index, ", "launch(%tokens_arg: index, %tov_arg: index, %tsl_arg: index, "),
                 ("  %qbase = index.mul %blk, %c64 : index\n", f'''  %tov = index.assume %tov_arg [range(%tov_arg, 1, {MAXROWS})] : index
  %tsl0 = index.max %tsl_arg, %c1 : index
  %tsl = index.assume %tsl0 [range(%tsl0, 1, {MAXROWS})] : index
  %c63b = index.constant 63 : index
  %ovb0 = index.add %tov, %c63b : index
  %ovb = index.div %ovb0, %c64 : index
  %slb0 = index.add %tsl, %c63b : index
  %slb = index.div %slb0, %c64 : index
  %b_ov = index.cmp ult, %blk, %ovb : index
  %b_tt = index.max %blk, %ovb : index
  %b2_raw = index.sub %b_tt, %ovb : index
  %b2 = index.assume %b2_raw [range(%b2_raw, 0, 65535)] : index
  %b_s = index.div %b2, %slb : index
  %b_q = index.rem %b2, %slb : index
  %qblk = scf.select %b_ov, %blk, %b_q : index
  %qloc = index.mul %qblk, %c64 : index
  %segs = index.madd %b_s, %tsl, %tov : index
  %segbeg = scf.select %b_ov, %c0, %segs : index
  %seglen = scf.select %b_ov, %tov, %tsl : index
  %qbase = index.add %segbeg, %qloc : index
'''),
                 ('''  %kbeg = index.constant 0 : index
  %kvn = index.add %tokens, %c0 : index''', '''  %kbeg = index.add %segbeg, %c0 : index
  %kvn = index.add %tokens, %c0 : index'''),
                 ("  %kend0 = index.add %tokens, %kb_m1 : index", "  %kend0 = index.add %seglen, %kb_m1 : index"),
                 ("  %kvn32 = index.cast %tokens : index to i32", "  %kvn32 = index.cast %seglen : index to i32"),
                 ("  %qlive = index.cmp ult, %qrow_g, %tokens : index", "  %qrow_s = index.add %qloc, %qrow_l : index\n  %qlive = index.cmp ult, %qrow_s, %seglen : index"),
                 ("      %klive = index.cmp ult, %sr1, %kvn : index", "      %krel = index.add %kc, %bkey : index\n      %klive = index.cmp ult, %krel, %seglen : index"),
                 ("  %olive = index.cmp ult, %orow_g, %tokens : index", "  %orow_s = index.add %qloc, %orow_w : index\n  %olive = index.cmp ult, %orow_s, %seglen : index")):
        assert src.count(a) >= 1, a
        src = src.replace(a, b)
    return name, src

def mcv_im2col(P, KP):
    """patch_im2col on the stacked tiles in mcv order, K = 3 P^2 zero-padded to KP (a multiple of 64: the WMMA GEMM's K
    step; MiniCPM-V's 588 -> 640). Launch (rows, tokens, tile geometry, img_w, pix, x16, scales)."""
    K = 3 * P * P
    old, src = patch_im2col(P, "raster")
    name = f"v_mcv_im2col_{P}_{KP}"
    src = _mcv_geo_abi(src, name, old)
    for a, b in ((f"x{K}xf16>", f"x{KP}xf16>"),
                 ("  %tc = index.min %r, %tlast : index\n  %t = index.assume %tc [lt(%tc, %tokens)] : index",   # %tc: the order's
                  "  %t_c = index.min %r, %tlast : index\n  %t = index.assume %t_c [lt(%t_c, %tokens)] : index"),
                 ('''  scf.for %i = [%lane to %cK step %c256] {
    %bi = index.assume %i [lt(%i, %cK)] : index
    %v = scf.if %live -> (f32) {''', f'''  %cKP = index.constant {KP} : index
  scf.for %i = [%lane to %cKP step %c256] {{
    %bi = index.assume %i [lt(%i, %cKP)] : index
    %inside = index.cmp ult, %bi, %cK : index
    %use = scalar.andi %live, %inside : i1
    %v = scf.if %use -> (f32) {{''')):
        assert src.count(a) >= 1, a
        src = src.replace(a, b)
    return name, src

def mcv_pad_weight(E, K, KP):
    """wp[e, k] = f16(w[e, k]) for k < K, else 0: the f32 patch weight [E, K] as the f16 [E, KP] GEMM weight (one launch
    per encode; 1152 x 640 values)."""
    name = f"v_mcv_padw_{E}_{K}_{KP}"
    return name, T('''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %w: buffer, %wp: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $E)] : index
  %e_id = kernel.workgroup.id<x> : index
  %e = index.assume %e_id [lt(%e_id, %rows)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %cK = index.constant $K : index
  %cKP = index.constant $KP : index
  %zf = scalar.constant 0.0 : f32
  %wv = buffer.view %w[%zero] : buffer -> view<$Ex$Kxf32>
  %pv = buffer.view %wp[%zero] : buffer -> view<$Ex$KPxf16>
  scf.for %k = [%lane to %cKP step %c256] {
    %bk = index.assume %k [lt(%k, %cKP)] : index
    %inside = index.cmp ult, %bk, %cK : index
    %v = scf.if %inside -> (f32) {
      %kk = index.assume %bk [lt(%bk, %cK)] : index
      %a = view.load %wv[%e, %kk] : view<$Ex$Kxf32> -> f32
      scf.yield %a : f32
    } else {
      scf.yield %zf : f32
    }
    %h = scalar.fptrunc %v : f32 to f16
    view.store %h, %pv[%e, %bk] : f16, view<$Ex$KPxf16>
  }
  kernel.return
}
''', NAME=name, E=E, K=K, KP=KP)

def mcv_mean4_add(E):
    """y[r] += 0.25 * (((x[4r] + x[4r+1]) + x[4r+2]) + x[4r+3]) (the ViT merger's mean residual; x [4 rows, E] per y row)."""
    name = f"v_mcv_mean4_add_{E}"
    return name, T('''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %x: buffer, %y: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %cE = index.constant $E : index
  %c4E = index.constant $E4 : index
  %quarter = scalar.constant 0.25 : f32
  %xv = buffer.view %x[%zero] : buffer -> view<[%rows]x$E4xf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%rows]x$Exf32>
  scf.for %e = [%lane to %cE step %c256] {
    %be = index.assume %e [lt(%e, %cE)] : index
    %e1a = index.add %be, %cE : index
    %e1 = index.assume %e1a [lt(%e1a, %c4E)] : index
    %e2a = index.add %e1, %cE : index
    %e2 = index.assume %e2a [lt(%e2a, %c4E)] : index
    %e3a = index.add %e2, %cE : index
    %e3 = index.assume %e3a [lt(%e3a, %c4E)] : index
    %a0 = view.load %xv[%row, %be] : view<[%rows]x$E4xf32> -> f32
    %a1 = view.load %xv[%row, %e1] : view<[%rows]x$E4xf32> -> f32
    %a2 = view.load %xv[%row, %e2] : view<[%rows]x$E4xf32> -> f32
    %a3 = view.load %xv[%row, %e3] : view<[%rows]x$E4xf32> -> f32
    %s1 = scalar.addf %a0, %a1 : f32
    %s2 = scalar.addf %s1, %a2 : f32
    %s3 = scalar.addf %s2, %a3 : f32
    %m = scalar.mulf %s3, %quarter : f32
    %y0 = view.load %yv[%row, %be] : view<[%rows]x$Exf32> -> f32
    %r = scalar.addf %y0, %m : f32
    view.store %r, %yv[%row, %be] : f32, view<[%rows]x$Exf32>
  }
  kernel.return
}
''', NAME=name, E=E, E4=4 * E, MAXROWS=MAXROWS)

def mcv_stack():
    """The stacked u8 tile image [oh + ns * sh, img_w, 3]: rows < oh hold the overview (ow wide), then slice k (row major
    over the gx-wide grid) = that sw x sh block of the refined image [gy * sh, gx * sw]; pixels right of a tile are 0."""
    name = "v_mcv_stack"
    return name, '''kernel.def export("v_mcv_stack") @v_mcv_stack(%n: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c255 = index.constant 255 : index
  %n_up = index.add %n, %c255 : index
  %groups = index.div %n_up, %c256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%n_arg: index, %img_w_arg: index, %ow_arg: index, %oh_arg: index, %sw_arg: index, %sh_arg: index, %gx_arg: index, %ov: buffer, %rf: buffer, %pix: buffer) {
  %n = index.assume %n_arg [range(%n_arg, 1, 268435456)] : index
  %img_w = index.assume %img_w_arg [range(%img_w_arg, 1, 65536)] : index
  %ow = index.assume %ow_arg [range(%ow_arg, 1, 65536)] : index
  %oh = index.assume %oh_arg [range(%oh_arg, 1, 65536)] : index
  %c1i = index.constant 1 : index
  %sw0 = index.max %sw_arg, %c1i : index
  %sw = index.assume %sw0 [range(%sw0, 1, 65536)] : index
  %sh0 = index.max %sh_arg, %c1i : index
  %sh = index.assume %sh0 [range(%sh0, 1, 65536)] : index
  %gx0 = index.max %gx_arg, %c1i : index
  %gx = index.assume %gx0 [range(%gx0, 1, 1024)] : index
  %c256 = index.constant 256 : index
  %gid = kernel.workgroup.id<x> : index
  %lid = kernel.workitem.id<x> : index
  %i = index.madd %gid, %c256, %lid : index
  %live = index.cmp ult, %i, %n : index
  scf.if %live {
    %bi = index.assume %i [lt(%i, %n)] : index
    %zero = index.constant 0 : offset
    %c3 = index.constant 3 : index
    %big = index.constant 268435456 : index
    %p = index.div %bi, %c3 : index
    %cc = index.rem %bi, %c3 : index
    %yy = index.div %p, %img_w : index
    %xx = index.rem %p, %img_w : index
    %z8 = scalar.constant 0 : i8
    %is_ov = index.cmp ult, %yy, %oh : index
    %v = scf.if %is_ov -> (i8) {
      %in = index.cmp ult, %xx, %ow : index
      %a = scf.if %in -> (i8) {
        %o0 = index.madd %yy, %ow, %xx : index
        %o1 = index.madd %o0, %c3, %cc : index
        %ob = index.assume %o1 [lt(%o1, %big)] : index
        %ovv = buffer.view %ov[%zero] : buffer -> view<[%big]xi8>
        %a0 = view.load %ovv[%ob] : view<[%big]xi8> -> i8
        scf.yield %a0 : i8
      } else {
        scf.yield %z8 : i8
      }
      scf.yield %a : i8
    } else {
      %in = index.cmp ult, %xx, %sw : index
      %b = scf.if %in -> (i8) {
        %yy_tt = index.max %yy, %oh : index
        %ys_raw = index.sub %yy_tt, %oh : index
        %ys = index.assume %ys_raw [range(%ys_raw, 0, 65535)] : index
        %k = index.div %ys, %sh : index
        %ry = index.rem %ys, %sh : index
        %ty = index.div %k, %gx : index
        %tx = index.rem %k, %gx : index
        %cy = index.madd %ty, %sh, %ry : index
        %cx = index.madd %tx, %sw, %xx : index
        %rw = index.mul %gx, %sw : index
        %r0 = index.madd %cy, %rw, %cx : index
        %r1 = index.madd %r0, %c3, %cc : index
        %rb = index.assume %r1 [lt(%r1, %big)] : index
        %rfv = buffer.view %rf[%zero] : buffer -> view<[%big]xi8>
        %b0 = view.load %rfv[%rb] : view<[%big]xi8> -> i8
        scf.yield %b0 : i8
      } else {
        scf.yield %z8 : i8
      }
      scf.yield %b : i8
    }
    %pv = buffer.view %pix[%zero] : buffer -> view<[%n]xi8>
    view.store %v, %pv[%bi] : i8, view<[%n]xi8>
  }
  kernel.return
}
'''

def mcv_assemble(C):
    """The image's rows: the overview's mov rows, its separators (</image>, then <slice> when there are slices), then per
    slice (row major, gx wide) its msl rows and </slice><slice>, </slice>\\n<slice> at a row end, </slice> after the last
    (llama.cpp add_canvas_chunk / mtmd_suffix_rows). src: tile rows [mov + ns msl, C]; sep: v.tok_embd_sep [4, C] =
    </image>, <slice>, </slice>, \\n."""
    name = f"v_mcv_assemble_{C}"
    return name, T('''kernel.def export("$NAME") @$NAME(%rows: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%rows_arg: index, %mov_arg: index, %msl_arg: index, %gx_arg: index, %ns_arg: index, %src: buffer, %sep: buffer, %dst: buffer) {
  %rows = index.assume %rows_arg [range(%rows_arg, 1, $MAXROWS)] : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %mov = index.assume %mov_arg [range(%mov_arg, 1, $MAXROWS)] : index
  %msl0 = index.max %msl_arg, %c1 : index
  %msl = index.assume %msl0 [range(%msl0, 1, $MAXROWS)] : index
  %gx0 = index.max %gx_arg, %c1 : index
  %gx = index.assume %gx0 [range(%gx0, 1, 1024)] : index
  %ns = index.assume %ns_arg [range(%ns_arg, 0, 1024)] : index
  %r_id = kernel.workgroup.id<x> : index
  %r = index.assume %r_id [lt(%r_id, %rows)] : index
  %lid = kernel.workitem.id<x> : index
  %lane = index.assume %lid [range(%lid, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %cC = index.constant $C : index
  %srcn = index.constant $MAXROWS : index
  %has_sl = index.cmp ugt, %ns, %c0 : index
  %sov = scf.select %has_sl, %c2, %c1 : index
  // overview: rows [0, mov), then sov separators (rows 0, 1 of sep)
  %in_ov = index.cmp ult, %r, %mov : index
  %r_tt = index.max %r, %mov : index
  %r2_raw = index.sub %r_tt, %mov : index
  %r2 = index.assume %r2_raw [range(%r2_raw, 0, 65535)] : index
  %in_ovs = index.cmp ult, %r2, %sov : index
  // slices: row y of the grid has gx * (msl + 2) + 1 rows (the last row 2 fewer)
  %r2_tt = index.max %r2, %sov : index
  %r3_raw = index.sub %r2_tt, %sov : index
  %r3 = index.assume %r3_raw [range(%r3_raw, 0, 65535)] : index
  %m2 = index.add %msl, %c2 : index
  %rowsz0 = index.mul %gx, %m2 : index
  %rowsz1 = index.add %rowsz0, %c1 : index
  %rowsz = index.assume %rowsz1 [range(%rowsz1, 1, 65535)] : index
  %y = index.div %r3, %rowsz : index
  %off = index.rem %r3, %rowsz : index
  %x0 = index.div %off, %m2 : index
  %gxm1 = index.sub %gx, %c1 : index
  %x = index.min %x0, %gxm1 : index
  %xm2 = index.mul %x, %m2 : index
  %off_tt = index.max %off, %xm2 : index
  %within_raw = index.sub %off_tt, %xm2 : index
  %within = index.assume %within_raw [range(%within_raw, 0, 65535)] : index
  %tile_row = index.cmp ult, %within, %msl : index
  %w_tt = index.max %within, %msl : index
  %j_raw = index.sub %w_tt, %msl : index
  %j = index.assume %j_raw [range(%j_raw, 0, 65535)] : index
  %k = index.madd %y, %gx, %x : index
  %srow_k = index.madd %k, %msl, %mov : index
  %srow_sl = index.add %srow_k, %within : index
  // separator id after a slice: j = 0 -> </slice> (2); j = 1 -> <slice> (1) mid row, \\n (3) at a row end; j = 2 -> <slice>
  %row_end = index.cmp eq, %x, %gxm1 : index
  %is_j1 = index.cmp eq, %j, %c1 : index
  %is_j0 = index.cmp eq, %j, %c0 : index
  %j1id = scf.select %row_end, %c3, %c1 : index
  %jid0 = scf.select %is_j1, %j1id, %c1 : index
  %jid = scf.select %is_j0, %c2, %jid0 : index
  // a separator: the overview's (sid = r2) or a slice's (sid = jid); else a tile row (the overview's r or a slice's)
  %sid0 = scf.select %in_ovs, %r2, %jid : index
  %true = scalar.constant true : i1
  %not_ov = scalar.xori %in_ov, %true : i1
  %sl_sep = scalar.xori %tile_row, %true : i1
  %sep_any = scalar.ori %in_ovs, %sl_sep : i1
  %use_sep = scalar.andi %not_ov, %sep_any : i1
  %srow0 = scf.select %tile_row, %srow_sl, %c0 : index
  %srow1 = scf.select %in_ov, %r, %srow0 : index
  %srow = index.assume %srow1 [range(%srow1, 0, $MAXROWSM1)] : index
  %sid1 = index.min %sid0, %c3 : index
  %sid = index.assume %sid1 [range(%sid1, 0, 3)] : index
  %sv = buffer.view %src[%zero] : buffer -> view<[%srcn]x$Cxf32>
  %pv = buffer.view %sep[%zero] : buffer -> view<4x$Cxf32>
  %dv = buffer.view %dst[%zero] : buffer -> view<[%rows]x$Cxf32>
  scf.for %c = [%lane to %cC step %c256] {
    %bc = index.assume %c [lt(%c, %cC)] : index
    %val = scf.if %use_sep -> (f32) {
      %a = view.load %pv[%sid, %bc] : view<4x$Cxf32> -> f32
      scf.yield %a : f32
    } else {
      %b = view.load %sv[%srow, %bc] : view<[%srcn]x$Cxf32> -> f32
      scf.yield %b : f32
    }
    view.store %val, %dv[%r, %bc] : f32, view<[%rows]x$Cxf32>
  }
  kernel.return
}
''', NAME=name, C=C, MAXROWS=MAXROWS, MAXROWSM1=MAXROWS - 1)
