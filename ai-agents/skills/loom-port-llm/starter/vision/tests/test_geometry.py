"""The control program's image geometry (gen_chat_vision, run by loom-test's VM: no GPU) vs preprocess.py (llama.cpp's rule):
granite4_vision anyres (canvas, content, unpadded grid, rows) on image sizes around every candidate's aspect ratio."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gen_chat_vision as GCV, preprocess as PP, vk_common as V

d = os.environ.get("VISION_TEST_DIR", os.path.join(__import__("tempfile").gettempdir(), "loom_vision_tests")); os.makedirs(d, exist_ok=True)
# Granite Vision 5.0 (clip.vision.image_grid_pinpoints): 384-pixel tiles, up to 10 per image
PIN = [384, 384, 768, 384, 1152, 384, 1536, 384, 1920, 384, 2304, 384, 2688, 384, 3072, 384, 3456, 384, 3840, 384, 384, 768, 768, 768,
       1152, 768, 1536, 768, 1920, 768, 384, 1152, 768, 1152, 1152, 1152, 384, 1536, 768, 1536, 384, 1920, 768, 1920, 384, 2304, 384, 2688,
       384, 3072, 384, 3456, 384, 3840]
PIN = list(zip(PIN[::2], PIN[1::2]))
rng = np.random.default_rng(3)
sizes = [(640, 480), (800, 500), (900, 600), (1024, 768), (300, 1200), (1600, 260), (384, 384), (1, 1), (4096, 4096), (4096, 1), (1, 4096),
         (768, 576), (383, 385), (1152, 768), (37, 2000)] + [tuple(int(v) for v in rng.integers(1, 4097, 2)) for _ in range(40)]
for cw, ch in PIN[:12]:   # near each candidate's aspect ratio (the selection's ties)
    sizes += [(cw // 3, ch // 3), (cw // 3 + 1, ch // 3), (cw * 2 // 5, ch * 2 // 5 + 1)]
src = GCV.geometry_anyres(PIN, 384, 12)
names = ["r_w", "r_h", "r_rows", "r_cw", "r_ch", "r_uw", "r_uh"]
lines = []
for i, (w, h) in enumerate(sizes):
    g = PP.anyres_geometry(w, h, PIN, 384, 12)
    want = [g["canvas"][0], g["canvas"][1], g["rows"], g["content"][0], g["content"][1], g["unpad"][0], g["unpad"][1]]
    lines.append(f"check.case public @geo_{i}_{w}x{h} {{\n  %w = check.literal value({w}) : i32\n  %h = check.literal value({h}) : i32\n"
                 f"  {', '.join('%' + n for n in names)} = func.call @vision_geometry(%w, %h) : (i32, i32) -> ({', '.join(['i32'] * 7)})\n"
                 + "".join(f"  %x_{n} = check.literal value({v}) : i32\n  check.expect.equal actual(%{n}) expected(%x_{n}) : i32\n" for n, v in zip(names, want))
                 + "  check.return\n}\n")
open(os.path.join(d, "geometry.loom"), "w").write(src + "\n" + "".join(lines))
import json, subprocess
r = subprocess.run([os.path.join(V.BIN, "loom-test"), "geometry.loom"], cwd=d, capture_output=True, text=True)
try:
    res = json.loads(r.stdout)
except ValueError:
    print("COMPILE FAIL", (r.stderr + r.stdout)[-3000:]); sys.exit(1)
bad = [s for s in res["samples"] if not s["passed"]]
for s in bad[:10]:
    print("FAIL", s["case"], str(s["expectations"].get("failures"))[:300])
print(("PASS" if not bad and len(res["samples"]) == len(sizes) else "FAIL") + f" t_geometry_granite4_vision ({len(res['samples'])}/{len(sizes)} sizes)")

# minicpmv4_7 llava-uhd slices (overview, grid, slice, rows) on random sizes, every grid's aspect and the 448^2 area edge
msz = [(448, 448), (449, 448), (640, 480), (1920, 1080), (4000, 3000), (100, 1000), (1, 1), (4096, 4096), (4096, 1), (1, 4096), (896, 448),
       (457, 440), (333, 777), (3000, 400), (64, 64)] + [tuple(int(v) for v in rng.integers(1, 4097, 2)) for _ in range(200)] \
      + [tuple(int(v) for v in rng.integers(1, 1200, 2)) for _ in range(100)]
for gx in range(1, 10):
    for gy in range(1, 10):
        if gx * gy <= 10:
            msz += [(gx * 448 + 3, gy * 448 - 5), (gx * 300, gy * 300), (gx * 520 + 1, gy * 520)]
mnames = ["m_ow", "m_oh", "m_rows", "m_gx", "m_gy", "m_sw", "m_sh"]
lines = []
for i, (w, h) in enumerate(msz):
    pl = PP.mcv_plan(w, h)
    want = [*pl["ov"], PP.mcv_rows(pl), *pl["grid"], *pl["slice"]]
    lines.append(f"check.case public @mcv_{i}_{w}x{h} {{\n  %w = check.literal value({w}) : i32\n  %h = check.literal value({h}) : i32\n"
                 f"  {', '.join('%' + n for n in mnames)} = func.call @vision_geometry(%w, %h) : (i32, i32) -> ({', '.join(['i32'] * 7)})\n"
                 + "".join(f"  %x_{n} = check.literal value({v}) : i32\n  check.expect.equal actual(%{n}) expected(%x_{n}) : i32\n" for n, v in zip(mnames, want))
                 + "  check.return\n}\n")
open(os.path.join(d, "geometry_mcv.loom"), "w").write(GCV.geometry_minicpm(448, 56, 9) + "\n" + "".join(lines))
r = subprocess.run([os.path.join(V.BIN, "loom-test"), "geometry_mcv.loom"], cwd=d, capture_output=True, text=True)
try:
    res = json.loads(r.stdout)
except ValueError:
    print("COMPILE FAIL", (r.stderr + r.stdout)[-3000:]); sys.exit(1)
bad2 = [s for s in res["samples"] if not s["passed"]]
for s in bad2[:10]:
    print("FAIL", s["case"], str(s["expectations"].get("failures"))[:300])
print(("PASS" if not bad2 and len(res["samples"]) == len(msz) else "FAIL") + f" t_geometry_minicpmv4_7 ({len(res['samples'])}/{len(msz)} sizes)")

# minicpmv4_7 canvas positions (build_vision.canvas_row: tile row?, h, w, positions before the row, its advance) vs
# preprocess.mcv_positions (llama.cpp mtmd_canvas_decoder_pos), and the <image_id>N</image_id><image> tag
import build_vision as BV
wrap = '''func.def @t_row(%ow: i32, %oh: i32, %gx: i32, %gy: i32, %sw: i32, %sh: i32, %fi: i32) -> (i32, i32, i32, i32, i32) {
  %origin = index.constant 0 : offset
  %n = index.constant 32 : offset
  %b = buffer.alloca<private> align(4) %n : buffer
  %v = buffer.view %b[%origin] : buffer -> view<8xi32>
  view.store %ow, %v[2] : i32, view<8xi32>
  view.store %oh, %v[3] : i32, view<8xi32>
  view.store %gx, %v[4] : i32, view<8xi32>
  view.store %gy, %v[5] : i32, view<8xi32>
  view.store %sw, %v[6] : i32, view<8xi32>
  view.store %sh, %v[7] : i32, view<8xi32>
  %mo = scalar.constant 8 : i32
  %tile, %h, %w, %pre, %adv = func.call @vision_canvas_row(%b, %mo, %fi) : (buffer, i32, i32) -> (i1, i32, i32, i32, i32)
  %t32 = scalar.extui %tile : i1 to i32
  func.return %t32, %h, %w, %pre, %adv : i32, i32, i32, i32, i32
}
func.def @t_tag(%i: index) -> (i64, i32, i32) {
  %origin = index.constant 0 : offset
  %b = func.call @vision_image_tag(%i) : (index) -> (buffer)
  %len = buffer.length %b
  %len64 = index.cast %len : offset to i64
  %ten = index.constant 10 : offset
  %v = buffer.view %b[%ten] : buffer -> view<2xi8>
  %d0 = view.load %v[0] : view<2xi8> -> i8
  %d1 = view.load %v[1] : view<2xi8> -> i8
  %e0 = scalar.extui %d0 : i8 to i32
  %e1 = scalar.extui %d1 : i8 to i32
  func.return %len64, %e0, %e1 : i64, i32, i32
}
'''
lines = []; ncase = 0; pos0 = 37
for w, h in [(448, 448), (640, 480), (1920, 1080), (4000, 3000), (100, 1000), (3000, 400), (300, 200), (1000, 1000), (896, 448), (512, 2048)]:
    pl = PP.mcv_plan(w, h); pos, npos = PP.mcv_positions(pl, pos0)
    (ow, oh), (gx, gy), (sw, sh) = pl["ov"], pl["grid"], pl["slice"]
    pre = 0; want = []
    for fi, (t, y, x, z, sep) in enumerate(pos):

        first = sep or fi == 0 or pos[fi - 1][4] or pos[fi - 1][0] != t
        adv = 1 if (sep or first) else 0
        assert (pos0 + pre == t) if sep else (pos0 + pre - (0 if first else 1) == t), (w, h, fi)   # the positions the records rebuild
        want.append((0 if sep else 1, 0 if sep else y - z, 0 if sep else x - z, pre, adv)); pre += adv
    assert pre == npos
    for fi, wv in enumerate(want):
        if fi % 7 and fi not in (len(want) - 1, len(want) - 2):   # every 7th row, plus the last two
            continue
        ncase += 1
        lines.append(f"check.case public @cv_{w}x{h}_{fi} {{\n" + "".join(f"  %a{j} = check.literal value({v}) : i32\n" for j, v in enumerate([ow, oh, gx, gy, sw, sh, fi]))
                     + "  %r0, %r1, %r2, %r3, %r4 = func.call @t_row(%a0, %a1, %a2, %a3, %a4, %a5, %a6) : (i32, i32, i32, i32, i32, i32, i32) -> (i32, i32, i32, i32, i32)\n"
                     + "".join(f"  %x{j} = check.literal value({v}) : i32\n  check.expect.equal actual(%r{j}) expected(%x{j}) : i32\n" for j, v in enumerate(wv))
                     + "  check.return\n}\n")
for i in (0, 7, 42, 1234):
    ncase += 1; s = f"<image_id>{i}</image_id><image>"
    lines.append(f"check.case public @tag_{i} {{\n  %i = check.literal value({i}) : index\n  %l, %d0, %d1 = func.call @t_tag(%i) : (index) -> (i64, i32, i32)\n"
                 f"  %xl = check.literal value({len(s)}) : i64\n  check.expect.equal actual(%l) expected(%xl) : i64\n"
                 f"  %x0 = check.literal value({ord(s[10])}) : i32\n  check.expect.equal actual(%d0) expected(%x0) : i32\n"
                 f"  %x1 = check.literal value({ord(s[11])}) : i32\n  check.expect.equal actual(%d1) expected(%x1) : i32\n  check.return\n}}\n")
open(os.path.join(d, "canvas_mcv.loom"), "w").write(BV.canvas_row(56) + GCV.image_tag(("<image_id>", "</image_id><image>")) + wrap + "".join(lines))
r = subprocess.run([os.path.join(V.BIN, "loom-test"), "canvas_mcv.loom"], cwd=d, capture_output=True, text=True)
try:
    res = json.loads(r.stdout)
except ValueError:
    print("COMPILE FAIL", (r.stderr + r.stdout)[-3000:]); sys.exit(1)
bad3 = [s for s in res["samples"] if not s["passed"]]
for s in bad3[:10]:
    print("FAIL", s["case"], str(s["expectations"].get("failures"))[:300])
print(("PASS" if not bad3 and len(res["samples"]) == ncase else "FAIL") + f" t_canvas_minicpmv4_7 ({len(res['samples'])}/{ncase} rows and tags)")
sys.exit(1 if bad or bad2 or bad3 else 0)
