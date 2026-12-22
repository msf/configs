"""QSA (quick sparse attention, llama.cpp qwen4exp) for the generic generator's paged-KV attention layers.

llama.cpp src/models/qwen4exp.cpp (build_qsa_sel, build_attn_qsa) and src/llama-memory-hybrid-idx.cpp (set_input_kpool):
  * an indexer cache keeps, per cell, the raw indexer key k = x . Wk (index_k_proj, F16 in the cache) and, in the row of a
    block's LAST member, the block's pooled key: the mean of the block's KP (compress ratio, 4) raw keys (summed in member
    order, then x 1/KP), RMSNorm (index_k_norm), RoPE at the block's FIRST member's position, F16;
  * the indexer query q = RMSNorm_per_head(x . Wq) (index_q_norm), RoPE at the token's position (IH heads x ID dims);
  * a token at rank r (its position: one sequence per row, positions from 0) sees the blocks that end at or before it,
    nv = (r + 1) // KP of them, scored  sum_h ReLU(q_h . k_b) / sqrt(ID)  (the lightning indexer with every head weight
    1/sqrt(ID)); the top TOPB = top_k / KP blocks plus the open tail ((r + 1) % KP cells: r, r - 1, ...) are attended
    with ordinary softmax attention (scale 1/sqrt(head_dim)), sigmoid output gate as the dense path;
  * nv <= TOPB (r < NSEL = KP * TOPB + KP - 1, 2051 at top_k 2048) keeps every block: QSA is the dense attention there.

This module is a no-op below NSEL: the generic dense kernels attend every token at r < NSEL (unchanged, bit-identical),
and qsa_plan hands them an info copy (qsa_info) in which the tokens at r >= NSEL are not live; those are attended here.
Ties at the TOPB-th score are broken by the lower block index (llama.cpp's ggml_top_k leaves tie order unspecified: CPU
partial_sort, GPU argsort; a block of exactly equal score is the only place the selections can differ).

Kernels (F32 math and F16 caches unless noted; the two WMMA kernels have a gfx12 twin K_rdna4, which dual_target.py picks):
  qsa_plan            per pass: qsa_info, the sparse token lists (all / short-run split-K / long-run whole), the aligned
                      16-token tiles of a row at consecutive sparse positions (their tokens leave the split / whole lists)
  qsa_index_k         raw indexer keys of every live token into the indexer cache (BF16 Wk, F32 activations; at most GT
                      rows: one output column per wave, else 32 x 32 tiles)
  qsa_index_pool      pooled keys of the blocks this pass completes (token with (r + 1) % KP == 0)
  qsa_index_q         indexer queries of the sparse tokens (BF16 Wq, same two paths), listed
  qsa_qprep           their per-head norm and RoPE, in place
  qsa_score_chunk     untiled tokens of a small pass (<= CAPD: decode, verify): scores on a (token, chunk of blocks) grid
  qsa_topk            untiled tokens: the scores (fused when the pass has more than CAPD of them), exact top-TOPB (radix
                      select on the score bits, earliest ties), the selected block indices in ascending order; persistent
  qsa_select_tiles    tiles: the same selection per token, scores on WMMA (F16 queries x the F16 pooled keys), recomputed
                      in each radix pass
  qsa_union           tiles: the ascending union of the 16 tokens' blocks (and tails) with per-token masks
  qsa_attend_tiles    tiles: gen_flash2s.py's whole-tile WMMA flash kernel walking the union (masked per token)
  qsa_attend_split    untiled short runs (decode, verify; < 9 consecutive positions of one row in the pass, gen_llm's rule):
                      split-K (S splits of the TOPB + 1 units: TOPB blocks + the tail) into partials
  qsa_attend_combine  the splits, gate
  qsa_attend_whole    untiled long-run tokens (a prefill run's unaligned ends): one workgroup per (token, KV head)
A token's attention path depends only on its own run, so drafted == undrafted (both decode-run) stays bit-identical.

Arena: the indexer rows live in extra planes of the paged-KV arena, two QSA layers per plane (pool x POS_BYTES each):
row (qsa slot j, session row, position) = kv_offset(row, position, plane = IPLANE0 + j // 2) + (j % 2) * IROW, holding
raw F16[ID] then pooled F16[ID] (IROW = 4 * ID bytes = 512 at ID 128; 2 * IROW <= POS_BYTES).

M-RoPE (cfg "mrope", image input: llama.cpp's IMRoPE applies to the indexer too): qsa_qprep rotates a query at its token's
(t, h, w) and qsa_index_pool a pooled key at its first member's (llama.cpp set_input_kpool new_pool_pos), each rotary pair at
its section's axis. qsa_index_k stores the (t, h, w) of every token that opens a block in the first three i32 of that token's
own pooled slot (unused: a block's pooled key lives in its last member's row), so a block that closes in a later epoch, or
mixes image and text tokens, rotates at the right position. The kernels then take the epoch metadata and input records
(%meta, %ids); without cfg "mrope" the generated text is unchanged.
"""
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = 16      # split-K splits of qsa_attend_split (every short-run token: fixed, so its result never depends on the pass)
MAX_T = 8192     # tokens of a pass (gen_llm's %tokens bound)
from formats import kernel_context, lift_context_cap, rope_inv_freq_f32  # noqa: E402
MAX_CTX = kernel_context()   # choice context.kernel_max (default 262144)
_on = lambda v: v.strip().lower() not in ("", "0", "false", "no", "off", "none")
# choice qsa.cache.compact: the indexer cache in compact planes (Geo.compact; see COMPACT CACHE below)
COMPACT = _on(os.environ.get("QSA_COMPACT_CACHE", "0"))
# choice qsa.select.split: tiled selection as a sharded score kernel plus a histogram select kernel (gfx12 only, index_launches)
SPLIT = _on(os.environ.get("QSA_SPLIT_SELECT", "0"))
# choice qsa.attend.pack (gfx11 program sets; 16 = off): qsa_union / qsa_attend_tiles per PACK-token subtile of a 16-token tile, the
# PACK tokens x all G query heads of a KV head packed in the WMMA columns of one workgroup (column c: token c % PACK, head
# c // PACK of the wave's head slot), over the union of the PACK tokens' blocks (adjacent tokens' selections overlap: a 4-token
# union is ~1.7 x one selection where a 16-token union is ~3.4 x); K / V are staged once per KV head (the base kernel stages
# them once per query-head group). Choice qsa.attend.kt: keys per key tile of the packed kernel (0: gen_flash2s.py's 32).
# Only a gfx11-only program set (LOOM_RDNA4 off: no gfx12 twins) packs; a set with twins keeps 16.
_G11 = os.environ.get("LOOM_RDNA4", "1").strip().lower() in ("", "0", "false", "no", "off")
PACK = int(os.environ.get("QSA_ATTEND_PACK", "16") or 16) if _G11 else 16
PACK_KT = int(os.environ.get("QSA_ATTEND_KT", "0") or 0)
assert PACK in (2, 4, 8, 16), PACK
SPLIT_COHORT = 8      # tiles per split launch pair: 8 x 16 score rows of context / KP i32 fit the qsa_scores scratch (GSEL rows)
SPLIT_SHARD = 4096    # positions per score workgroup of qsa_score_tiles_split_rdna4 (16 rounds of 64 blocks at KP 4)
# choice qsa.decode.chunk_listed: qsa_score_chunk's grid x = min(sparse tokens, CAPD) read from qsa_counts (indirect dispatch) instead
# of CAPD: a pass with no sparse token (every decode / verify below NSEL) launches no workgroup instead of CAPD x context / 4096 empty ones
CHUNK_LISTED = _on(os.environ.get("QSA_CHUNK_LISTED", "0"))
# choice qsa.decode.gemv_unroll: qsa_index_k / qsa_index_q's GEMV path (at most GT rows) issues U column-chunks' loads before their
# FMAs (same per-lane FMA order and reduction: bit-identical); 1 = one chunk per loop trip (64 dependent load rounds at hidden 2048)
GEMV_U = int(os.environ.get("QSA_GEMV_U", "1") or 1)
# gfx11 program sets (no rdna4 twins) with qsa.select.split: the same pair as gfx11 kernels qsa_score_tiles_split /
# qsa_select_scored_tiles; choice qsa.select.split_cohort sizes their cohorts (1024-position score shards served a different
# greedy text on a 15k-token prompt though the kernel cases matched: the shard stays SPLIT_SHARD)
SPLIT_COHORT11 = int(os.environ.get("QSA_SPLIT_COHORT", "0") or 0) or SPLIT_COHORT
SPLIT_SHARD11 = SPLIT_SHARD
assert 16 * SPLIT_COHORT11 <= 256, SPLIT_COHORT11
# choice qsa.sync.global_barrier: qsa_topk and qsa_union pass data between their waves through global memory (topk's scratch
# score row, union's zeroed mask row + atomics), but kernel.barrier<workgroup> orders LDS only: its barrier waits for no global
# store and the loads after it are not coherence-scoped (gfx11 and gfx12), so a wave's zero store can land after another wave's
# atomic OR (run-to-run different tile unions in long prefill). On: their barriers are kernel.barrier<global>
GLOBAL_BARRIER = _on(os.environ.get("QSA_GLOBAL_BARRIER", "0"))
_gb = (lambda t: t.replace("kernel.barrier<workgroup> scope(workgroup)", "kernel.barrier<global> scope(workgroup)")) if GLOBAL_BARRIER \
    else (lambda t: t)


def _split11():
    """qsa.select.split on a gfx11-only program set: the gfx11 split kernels (the gfx12 pair otherwise)."""
    return os.environ.get("LOOM_RDNA4", "1").strip().lower() in ("", "0", "false", "no", "off")


class Geo:
    """The QSA geometry of a model: cfg (inspect_gguf.py llm_config.json) with gen_qwen4exp.generic()'s cfg['qsa'] block
    ({compress_ratios, heads, key_length, top_k}), else the GGUF metadata keys in cfg['arch_meta'] or keyword overrides."""

    def __init__(self, cfg, **kw):
        meta = dict(cfg.get("arch_meta") or {})
        q = cfg.get("qsa") or {}
        if q:
            meta.update({"attention.indexer.head_count": q["heads"], "attention.indexer.key_length": q["key_length"],
                         "attention.indexer.top_k": q["top_k"]})
            kw.setdefault("kpool", q["compress_ratios"][0])
            assert len(q["compress_ratios"]) == 1, q
        g = lambda k, d=None: kw.get(k, meta.get(k, d))
        self.H = cfg["hidden"]
        self.QH, self.KVH, self.D = cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
        self.G = self.QH // self.KVH
        self.IH = int(g("attention.indexer.head_count", 4))
        self.ID = int(g("attention.indexer.key_length", 128))
        topk = int(g("attention.indexer.top_k", 2048))
        ratios = [int(r) for r in g("attention.compress_ratios", []) or []]
        kp = sorted({r for r in ratios if r})
        self.KP = kp[0] if kp else int(kw.get("kpool", 4))
        assert len(kp) <= 1, f"QSA layers must share one compress ratio, got {kp}"
        assert self.KP > 1 and topk % self.KP == 0
        self.TOPB = topk // self.KP
        self.NSEL = self.KP * self.TOPB + self.KP - 1        # first position whose visible blocks exceed TOPB
        self.layers = [i for i, r in enumerate(ratios) if r]
        self.RD = int(cfg.get("rope_dims") or self.D)
        self.LAYERS = int(cfg.get("layers") or 64)
        self.THETA = float(cfg["rope_theta"])
        self.MROPE = kw.get("mrope", cfg.get("mrope"))   # {"sections", "interleaved"}: image tokens rotate at (t, h, w)
        self.EPS = float(cfg["rms_eps"])
        self.SCALE = float(cfg.get("attn_scale") or 0) or self.D ** -0.5
        self.POS_BYTES = self.KVH * self.D * 2
        self.IROW = 4 * self.ID                              # raw F16[ID] | pooled F16[ID]
        assert 2 * self.IROW <= self.POS_BYTES, "two QSA layers per indexer plane"
        # compact cache (choice qsa.cache.compact): KP positions per group of KP - 1 raw keys, the pooled key and the opener's
        # (t, h, w) (16 bytes); the target's KV planes and the drafter's come first in their arenas
        self.GROUP = 2 * self.ID * self.KP + 16
        self.QPOS = self.GROUP // self.KP                    # bytes per position of a compact plane
        self.KV_PLANES = 2 * int(cfg["kv_layers"]) if cfg.get("kv_layers") else None   # the compact cache needs it (cache_funcs)
        self.DRAFT_KV_PLANES = 2 * len((cfg.get("mtp") or {}).get("layers") or [])
        assert self.D % 32 == 0 and self.ID % 32 == 0 and self.H % 32 == 0
        assert self.RD % 2 == 0 and self.RD // 2 <= 32 and self.RD <= self.ID, "indexer RoPE: one rotary pair per lane"
        assert self.KP <= 4 and 16 % self.KP == 0, "a block lies in one 16-position page"
        assert (self.IH * self.ID) % 32 == 0 and self.ID % 32 == 0
        self.DL = self.D // 32                               # attention dims per lane
        self.IDL = self.ID // 32                             # indexer dims per lane
        self.NU = self.TOPB + 1                              # attention units: TOPB blocks + the tail
        self.UK = 16 // self.KP * self.KP                    # keys per attention iteration (4 units of KP keys)
        self.UPI = 16 // self.KP                             # units per iteration

    def inv_freq(self):
        """llama.cpp's RoPE frequencies as f32 (ggml-cuda rope: pos * powf(powf(base, -2/n_dims), i)), host-independent:
        each power in f64, rounded once to f32 (formats.rope_inv_freq_f32; numpy's f32 power differs by 1 ulp between hosts)."""
        return [np.float32(x) for x in rope_inv_freq_f32(self.THETA, self.RD)]


# ---------------------------------------------------------------------------------------------------------------------
# helpers


def f(x):
    """An f32 literal that round-trips."""
    return repr(float(np.float32(x)))


def kv_offset_func(geo, name="qsa_kv_offset"):
    """gen_llm.py's paged-KV offset function at this model's bytes per position, renamed."""
    src = open(os.path.join(HERE, "gen_llm.py")).read()
    i = src.index("func.def inline @g_kv_offset(")
    j = src.index("\n}\n", i) + 3
    t = src[i:j]
    import re
    t = re.sub(r"%position_bytes = index.constant \d+ : offset", f"%position_bytes = index.constant {geo.POS_BYTES} : offset", t)
    t = lift_context_cap(t).replace("@g_kv_offset(", f"@{name}(")   # gen_llm.py's text bounds positions at 262144: at this kernel's cap
    if not COMPACT:
        return t
    # compact cache: the page-map lookup as its own function (the indexer addresses slots, not plane bytes), then the KV offset
    lines = t.split("\n")
    keep = ("%position_bytes", "%plane_slot", "%bytes", "func.return")
    slot = [lines[0].replace(f"@{name}(", "@qsa_physical_slot(").replace(", %plane: index, %pool: index) -> (offset)", ") -> (index)")]
    slot += [l for l in lines[1:-2] if l.strip() and not l.strip().startswith(keep)] + ["  func.return %slot : index", "}", ""]
    kv = [lines[0], "  %slot = func.call @qsa_physical_slot(%origins, %row, %position, %blocks) : (buffer, index, index, index) -> (index)"]
    kv += [l for l in lines[1:] if l.strip().startswith(keep)] + ["}", ""]
    assert "%slot = index.add %page_base, %within : index" in slot[-4] and len(kv) == 8, t
    return "\n".join(slot) + "\n" + "\n".join(kv) + "\n" + cache_funcs(geo)


def cache_funcs(geo):
    """COMPACT CACHE (choice qsa.cache.compact). QSA layer j's indexer rows live in compact plane j after the arena's KV planes
    (the target's KV_PLANES, or the drafter's DRAFT_KV_PLANES in its own arena): pool x QPOS bytes, the physical slot s in
    group s // KP (GROUP bytes: raw F16[ID] of the block's first KP - 1 members, its pooled F16[ID], the opener's (t, h, w) as
    i32). The block's last raw key is only needed when the block closes, in the same pass: qsa_index_k hands it to
    qsa_index_pool through the pass's query scratch (qsa_qraw, written by qsa_index_q after both). Planes are addressed by the
    plane / half pair of the two-layers-per-plane layout (qsa_iplane0 + j // 2, j % 2), so the launches do not change."""
    KP, ID = geo.KP, geo.ID
    assert geo.KV_PLANES, "the compact cache places its planes after the target's KV planes: cfg kv_layers"
    assert geo.KV_PLANES > geo.DRAFT_KV_PLANES, "the target's KV planes tell its arena from the drafter's"
    return f"""func.def inline @qsa_cache_base(%plane: index, %half: index, %pool: index) -> (offset) {{
  %target_planes = index.constant {geo.KV_PLANES} : index
  %draft_planes = index.constant {geo.DRAFT_KV_PLANES} : index
  %target = index.cmp uge, %plane, %target_planes : index
  %kv_planes = scf.select %target, %target_planes, %draft_planes : index
  %kv_position_bytes = index.constant {geo.POS_BYTES} : offset
  %kv_slots = index.mul %kv_planes, %pool : index
  %kv_bytes = index.scale %kv_slots, %kv_position_bytes : index, offset -> offset
  %planes_per_pair = index.constant 2 : index
  %pair = index.sub %plane, %kv_planes : index
  %layer = index.madd %pair, %planes_per_pair, %half : index
  %layer_slots = index.mul %layer, %pool : index
  %qsa_position_bytes = index.constant {geo.QPOS} : offset
  %layer_bytes = index.scale %layer_slots, %qsa_position_bytes : index, offset -> offset
  %base = index.add %kv_bytes, %layer_bytes : offset
  func.return %base : offset
}}

// {KP} positions share {KP - 1} raw keys, one pooled key, and the opener's M-RoPE coordinates.
func.def inline @qsa_cache_group(%base: offset, %slot: index) -> (offset) {{
  %group_size = index.constant {KP} : index
  %group_stride = index.constant {geo.GROUP} : offset
  %group = index.div %slot, %group_size : index
  %relative = index.scale %group, %group_stride : index, offset -> offset
  %address = index.add %base, %relative : offset
  func.return %address : offset
}}

func.def inline @qsa_pooled_key(%group: offset) -> (offset) {{
  %pooled_at = index.constant {(KP - 1) * 2 * ID} : offset
  %address = index.add %group, %pooled_at : offset
  func.return %address : offset
}}

func.def inline @qsa_opener_position(%group: offset) -> (offset) {{
  %opener_at = index.constant {KP * 2 * ID} : offset
  %address = index.add %group, %opener_at : offset
  func.return %address : offset
}}
"""


def run_func():
    """Whether TOKEN belongs to a run of at least 9 tokens (one row, consecutive positions, live) of the pass, looking 8
    back and 8 forward (gen_llm.py g_run_qualifies): decode and verify runs are shorter, prefill runs longer."""
    sides = []
    for side, op in (("l", "sub"), ("r", "add")):
        room = "%room = index.cmp ule, %k, %btoken : index" if side == "l" else \
            "%far = index.add %btoken, %k : index\n    %room = index.cmp ult, %far, %tokens : index"
        sides.append(f"""  %alive_{side}, %n_{side} = scf.for %k = [%c1 to %c9 step %c1](%alive = %is_live0 : i1, %n = %c0_i32 : i32) -> (i1, i32) {{
    {room}
    %other = index.{op} %btoken, %k : index
    %at_value = scf.select %room, %other, %btoken : index
    %at = index.assume %at_value [lt(%at_value, %tokens)] : index
    %row = view.load %info_view[%at, %c0] : view<[%tokens]x4xi32> -> i32
    %pos = view.load %info_view[%at, %c1] : view<[%tokens]x4xi32> -> i32
    %live = view.load %info_view[%at, %c2] : view<[%tokens]x4xi32> -> i32
    %k32 = index.cast %k : index to i32
    %want = scalar.{op}i %pos0, %k32 : i32
    %same_row = scalar.cmpi eq, %row, %row0 : i32
    %at_pos = scalar.cmpi eq, %pos, %want : i32
    %is_live = scalar.cmpi ne, %live, %c0_i32 : i32
    %a = scalar.andi %same_row, %at_pos : i1
    %b = scalar.andi %a, %is_live : i1
    %c = scalar.andi %b, %room : i1
    %next_alive = scalar.andi %alive, %c : i1
    %step = scf.select %next_alive, %c1_i32, %c0_i32 : i32
    %n_next = scalar.addi %n, %step : i32
    scf.yield %next_alive, %n_next : i1, i32
  }}""")
    return f"""// Whether TOKEN belongs to a run of at least 9 live tokens of one row at consecutive positions in the pass (8 back, 8
// forward, gen_llm.py g_run_qualifies): prefill spans; decode and verify spans (draft depth <= 7) are shorter.
func.def inline @qsa_run_long(%info: buffer, %tokens: index, %token: index) -> (i1) {{
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c9 = index.constant 9 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c8_i32 = scalar.constant 8 : i32
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %btoken = index.assume %token [lt(%token, %tokens)] : index
  %row0 = view.load %info_view[%btoken, %c0] : view<[%tokens]x4xi32> -> i32
  %pos0 = view.load %info_view[%btoken, %c1] : view<[%tokens]x4xi32> -> i32
  %live0 = view.load %info_view[%btoken, %c2] : view<[%tokens]x4xi32> -> i32
  %is_live0 = scalar.cmpi ne, %live0, %c0_i32 : i32
{chr(10).join(sides)}
  %both = scalar.addi %n_l, %n_r : i32
  %long = scalar.cmpi sge, %both, %c8_i32 : i32
  func.return %long : i1
}}
"""


def rope_code(geo, pos_f, ind, pfx):
    """cos/sin of this lane's rotary pair (frequency index = lane, lanes < RD/2) at f32 position POS_F: angle =
    pos * inv_freq[lane] in f32 (llama.cpp's product), reduced by 2 pi with an FMA pair (accurate to ~1e-7 at 262k),
    then cos/sin<afn>. Lanes >= RD/2 get (1, 0). Defines %{pfx}cos, %{pfx}sin."""
    inv = geo.inv_freq()
    t = [f"{ind}%{pfx}iv0 = scalar.constant {f(inv[0])} : f32"]
    for i in range(1, len(inv)):
        t.append(f"{ind}%{pfx}is{i} = index.cmp eq, %lane, %c{i}_l : index\n"
                 f"{ind}%{pfx}ic{i} = scalar.constant {f(inv[i])} : f32\n"
                 f"{ind}%{pfx}iv{i} = scf.select %{pfx}is{i}, %{pfx}ic{i}, %{pfx}iv{i - 1} : f32")
    n = len(inv) - 1
    t.append(f"""{ind}%{pfx}ang = scalar.mulf {pos_f}, %{pfx}iv{n} : f32
{ind}%{pfx}turns = scalar.mulf %{pfx}ang, %inv_two_pi : f32
{ind}%{pfx}turns_h = scalar.addf %{pfx}turns, %half : f32
{ind}%{pfx}ti = scalar.fptosi %{pfx}turns_h : f32 to i32
{ind}%{pfx}tf = scalar.sitofp %{pfx}ti : i32 to f32
{ind}%{pfx}ntf = scalar.negf %{pfx}tf : f32
{ind}%{pfx}red_a = scalar.fmaf %{pfx}ntf, %two_pi_hi, %{pfx}ang : f32
{ind}%{pfx}red = scalar.fmaf %{pfx}ntf, %two_pi_lo, %{pfx}red_a : f32
{ind}%{pfx}cr = scalar.cosf<afn> %{pfx}red : f32
{ind}%{pfx}sr = scalar.sinf<afn> %{pfx}red : f32
{ind}%{pfx}rot = index.cmp ult, %lane, %c_rd2 : index
{ind}%{pfx}cos = scf.select %{pfx}rot, %{pfx}cr, %one_f : f32
{ind}%{pfx}sin = scf.select %{pfx}rot, %{pfx}sr, %zero_f : f32""")
    return "\n".join(t)


def rope_consts(geo, ind="  "):
    two_pi = np.float32(2 * math.pi)
    lo = np.float32(2 * math.pi - float(two_pi))
    return "\n".join([f"{ind}%c{i}_l = index.constant {i} : index" for i in range(1, geo.RD // 2)] + [
        f"{ind}%c_rd2 = index.constant {geo.RD // 2} : index",
        f"{ind}%inv_two_pi = scalar.constant {f(1 / (2 * math.pi))} : f32",
        f"{ind}%two_pi_hi = scalar.constant {f(two_pi)} : f32",
        f"{ind}%two_pi_lo = scalar.constant {f(lo)} : f32",
        f"{ind}%half = scalar.constant 0.5 : f32",
        f"{ind}%one_f = scalar.constant 1.0 : f32",
        f"{ind}%zero_f = scalar.constant 0.0 : f32"])


def mrope_thw(tok, pos_low, ind, p):
    """M-RoPE (geo.MROPE): the (t, h, w) rotary positions (i32 %{p}t32, %{p}h32, %{p}w32) of token TOK at KV position
    POS_LOW (i32, >= 0), as gen_llm.py's mrope_positions(): media epochs (metadata word 2) carry them in input-record words
    4..6 of %ids; ordinary epochs use the KV position plus the span's source-position offset (the table after the plan in
    %meta). Needs %meta, %ids, %info_view, %tokens, %zero, %c4, %c0_i32."""
    return f"""{ind}%{p}meta = buffer.view %meta[%zero] : buffer -> view<4xi32>
{ind}%{p}count32 = view.load %{p}meta[0] : view<4xi32> -> i32
{ind}%{p}flag = view.load %{p}meta[2] : view<4xi32> -> i32
{ind}%{p}mixed = scalar.cmpi ne, %{p}flag, %c0_i32 : i32
{ind}%{p}span32 = view.load %info_view[{tok}, 3] : view<[%tokens]x4xi32> -> i32
{ind}%{p}cb = scalar.assume %{p}count32 [range(%{p}count32, 1, 8192)] : i32
{ind}%{p}count = index.cast %{p}cb : i32 to index
{ind}%{p}sl = scalar.maxsi %{p}span32, %c0_i32 : i32
{ind}%{p}one = scalar.constant 1 : i32
{ind}%{p}last = scalar.subi %{p}cb, %{p}one : i32
{ind}%{p}sc = scalar.minsi %{p}sl, %{p}last : i32
{ind}%{p}sb = scalar.assume %{p}sc [range(%{p}sc, 0, 8191)] : i32
{ind}%{p}span0 = index.cast %{p}sb : i32 to index
{ind}%{p}span = index.assume %{p}span0 [lt(%{p}span0, %{p}count)] : index
{ind}%{p}c36 = index.constant 36 : offset
{ind}%{p}c16 = index.constant 16 : offset
{ind}%{p}plan = index.scale %{p}count, %{p}c36 : index, offset -> offset
{ind}%{p}table = index.add %{p}c16, %{p}plan : offset
{ind}%{p}tv = buffer.view %meta[%{p}table] : buffer -> view<[%{p}count]xi32>
{ind}%{p}delta = view.load %{p}tv[%{p}span] : view<[%{p}count]xi32> -> i32
{ind}%{p}linear = scalar.addi {pos_low}, %{p}delta : i32
{ind}%{p}t32, %{p}h32, %{p}w32 = scf.if %{p}mixed -> (i32, i32, i32) {{
{ind}  %{p}c8 = index.constant 8 : index
{ind}  %{p}n = index.mul %tokens, %{p}c8 : index
{ind}  %{p}rec = buffer.view %ids[%zero] : buffer -> view<[%{p}n]xi32>
{ind}  %{p}base = index.mul {tok}, %{p}c8 : index
{ind}  %{p}e4 = index.add %{p}base, %c4 : index
{ind}  %{p}c5 = index.constant 5 : index
{ind}  %{p}c6 = index.constant 6 : index
{ind}  %{p}e5 = index.add %{p}base, %{p}c5 : index
{ind}  %{p}e6 = index.add %{p}base, %{p}c6 : index
{ind}  %{p}b4 = index.assume %{p}e4 [lt(%{p}e4, %{p}n)] : index
{ind}  %{p}b5 = index.assume %{p}e5 [lt(%{p}e5, %{p}n)] : index
{ind}  %{p}b6 = index.assume %{p}e6 [lt(%{p}e6, %{p}n)] : index
{ind}  %{p}pt = view.load %{p}rec[%{p}b4] : view<[%{p}n]xi32> -> i32
{ind}  %{p}ph = view.load %{p}rec[%{p}b5] : view<[%{p}n]xi32> -> i32
{ind}  %{p}pw = view.load %{p}rec[%{p}b6] : view<[%{p}n]xi32> -> i32
{ind}  scf.yield %{p}pt, %{p}ph, %{p}pw : i32, i32, i32
{ind}}} else {{
{ind}  scf.yield %{p}linear, %{p}linear, %{p}linear : i32, i32, i32
{ind}}}"""


def mrope_lane(geo, t, h, w, ind, p):
    """The f32 rotary position of this lane's frequency pair (%lane = pair index) under M-RoPE: llama.cpp's (i)mrope sections
    (interleaved, qwen3vl: h if i % 3 == 1 and i < 3 s1, w if i % 3 == 2 and i < 3 s2, else t; contiguous, qwen2vl: t | h | w),
    from the f32 SSAs T, H, W. Defines and returns %{p}pos."""
    s0, s1, s2 = geo.MROPE["sections"][:3]
    t_ = [f"{ind}%{p}ns = index.constant {sum(geo.MROPE['sections'])} : index",
          f"{ind}%{p}sec = index.rem %lane, %{p}ns : index"]
    if geo.MROPE.get("interleaved", True):
        t_.append(f"""{ind}%{p}m3c = index.constant 3 : index
{ind}%{p}m3 = index.rem %{p}sec, %{p}m3c : index
{ind}%{p}one = index.constant 1 : index
{ind}%{p}two = index.constant 2 : index
{ind}%{p}lh = index.constant {3 * s1} : index
{ind}%{p}lw = index.constant {3 * s2} : index
{ind}%{p}ish0 = index.cmp eq, %{p}m3, %{p}one : index
{ind}%{p}ish1 = index.cmp ult, %{p}sec, %{p}lh : index
{ind}%{p}ish = scalar.andi %{p}ish0, %{p}ish1 : i1
{ind}%{p}isw0 = index.cmp eq, %{p}m3, %{p}two : index
{ind}%{p}isw1 = index.cmp ult, %{p}sec, %{p}lw : index
{ind}%{p}isw = scalar.andi %{p}isw0, %{p}isw1 : i1""")
    else:
        t_.append(f"""{ind}%{p}lt = index.constant {s0} : index
{ind}%{p}lh = index.constant {s0 + s1} : index
{ind}%{p}lw = index.constant {s0 + s1 + s2} : index
{ind}%{p}ish0 = index.cmp uge, %{p}sec, %{p}lt : index
{ind}%{p}ish1 = index.cmp ult, %{p}sec, %{p}lh : index
{ind}%{p}ish = scalar.andi %{p}ish0, %{p}ish1 : i1
{ind}%{p}isw0 = index.cmp uge, %{p}sec, %{p}lh : index
{ind}%{p}isw1 = index.cmp ult, %{p}sec, %{p}lw : index
{ind}%{p}isw = scalar.andi %{p}isw0, %{p}isw1 : i1""")
    t_.append(f"""{ind}%{p}pw = scf.select %{p}isw, {w}, {t} : f32
{ind}%{p}pos = scf.select %{p}ish, {h}, %{p}pw : f32""")
    return "\n".join(t_), f"%{p}pos"


def head(name, word, grid, args, listed):
    """Kernel header: LISTED reads the workgroup count from word WORD of the counts buffer (indirect dispatch); the _kt
    test copy takes it as a scalar. GRID(count) -> (lines, wx, wy, wz, lanes)."""
    lines, wx, wy, wz, lanes = grid("%count")
    if listed:
        pre = f"""kernel.def export("{name}") @{name}(%count_buffer: buffer) {{
  %origin_c = index.constant 0 : offset
  %counts_c = buffer.view %count_buffer[%origin_c] : buffer -> view<4xi32>
  %word = view.load %counts_c[{word}] : view<4xi32> -> i32
  %bounded = scalar.assume %word [range(%word, 0, {MAX_T})] : i32
  %count = index.cast %bounded : i32 to index"""
    else:
        pre = f"""kernel.def export("{name}_kt") @{name}_kt(%count_arg: index) {{
  %count = index.assume %count_arg [range(%count_arg, 0, {MAX_T})] : index"""
    return f"""{pre}
  %c1 = index.constant 1 : index
  %clanes = index.constant {lanes} : index
{lines}
  kernel.launch.config workgroups({wx}, {wy}, {wz}) workgroup_size(%clanes, %c1, %c1) : index
}} launch({args}) {{"""


def common(ind="  "):
    return f"""{ind}%zero = index.constant 0 : offset
{ind}%c0 = index.constant 0 : index
{ind}%c1 = index.constant 1 : index
{ind}%c2 = index.constant 2 : index
{ind}%c3 = index.constant 3 : index
{ind}%c4 = index.constant 4 : index
{ind}%c15 = index.constant 15 : index
{ind}%c16 = index.constant 16 : index
{ind}%c0_i32 = scalar.constant 0 : i32
{ind}%c1_i32 = scalar.constant 1 : i32"""


def bounds(ind="  "):
    return f"""{ind}%tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{ind}%context = index.assume %context_arg [range(%context_arg, 16, {MAX_CTX})] : index
{ind}%pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
{ind}%padded_ctx = index.add %context, %c15 : index
{ind}%blocks = index.div %padded_ctx, %c16 : index"""


# ---------------------------------------------------------------------------------------------------------------------
# kernels


def k_plan(geo):
    return f"""// QSA pass plan: qsa_info = info with the tokens at position >= {geo.NSEL} not live (the dense kernels attend the rest,
// unchanged), and those tokens in lists[0] (all), lists[1] (short runs: split-K), lists[2] (long runs: whole), counts
// [all, split, whole, tiles]. Tiles: the aligned 16-token groups (token indices 16 k .. 16 k + 15) of one row at consecutive
// positions, all sparse, listed as [count, first token, ...] for qsa_union / qsa_attend_tiles; their tokens leave the
// whole list. List order is arbitrary (atomics); every result is per token, so order never changes a value.
kernel.def export("qsa_plan") @qsa_plan(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %qinfo: buffer, %lists: buffer, %counts: buffer, %tiles: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
{common()}
  %c256 = index.constant 256 : index
  %nsel = scalar.constant {geo.NSEL} : i32
  %lds_bytes = index.constant {16 + 4 * (MAX_T // 16)} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %ctr = buffer.view %lds[%zero] : buffer -> view<4xi32>
  %tq_off = index.constant 16 : offset
  %tq = buffer.view %lds[%tq_off] : buffer -> view<{MAX_T // 16}xi32>
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    view.store %c0_i32, %ctr[%c0] : i32, view<4xi32>
    view.store %c0_i32, %ctr[%c1] : i32, view<4xi32>
    view.store %c0_i32, %ctr[%c2] : i32, view<4xi32>
    view.store %c0_i32, %ctr[%c3] : i32, view<4xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %tiles_view = buffer.view %tiles[%zero] : buffer -> view<[%tokens]xi32>
  %ntile = index.div %tokens, %c16 : index
  %true_c = scalar.constant true : i1
  scf.for %k = [%lane to %ntile step %c256] {{
    %kb = index.assume %k [range(%k, 0, {MAX_T // 16 - 1}), lt(%k, %ntile)] : index
    %t0 = index.mul %kb, %c16 : index
    %tt0 = index.assume %t0 [lt(%t0, %tokens)] : index
    %trow0 = view.load %info_view[%tt0, %c0] : view<[%tokens]x4xi32> -> i32
    %tpos0 = view.load %info_view[%tt0, %c1] : view<[%tokens]x4xi32> -> i32
    %tok = scf.for %i = [%c0 to %c16 step %c1](%a = %true_c : i1) -> (i1) {{
      %ti_v = index.add %t0, %i : index
      %ti = index.assume %ti_v [lt(%ti_v, %tokens)] : index
      %r = view.load %info_view[%ti, %c0] : view<[%tokens]x4xi32> -> i32
      %p = view.load %info_view[%ti, %c1] : view<[%tokens]x4xi32> -> i32
      %lv = view.load %info_view[%ti, %c2] : view<[%tokens]x4xi32> -> i32
      %i32 = index.cast %i : index to i32
      %want = scalar.addi %tpos0, %i32 : i32
      %c_live = scalar.cmpi ne, %lv, %c0_i32 : i32
      %c_far = scalar.cmpi sge, %p, %nsel : i32
      %c_row = scalar.cmpi eq, %r, %trow0 : i32
      %c_pos = scalar.cmpi eq, %p, %want : i32
      %a1 = scalar.andi %a, %c_live : i1
      %a2 = scalar.andi %a1, %c_far : i1
      %a3 = scalar.andi %a2, %c_row : i1
      %a4 = scalar.andi %a3, %c_pos : i1
      scf.yield %a4 : i1
    }}
    %tok_flag = scf.select %tok, %c1_i32, %c0_i32 : i32
    view.store %tok_flag, %tq[%kb] : i32, view<{MAX_T // 16}xi32>
    scf.if %tok {{
      %tslot32 = view.atomic.rmw<addi> %c1_i32, %ctr[%c3] {{ordering = relaxed, scope = workgroup}} : i32, view<4xi32> -> i32
      %tslot_b = scalar.assume %tslot32 [range(%tslot32, 0, {MAX_T // 16 - 1})] : i32
      %tslot_i = index.cast %tslot_b : i32 to index
      %tslot_v = index.add %tslot_i, %c1 : index
      %tslot = index.assume %tslot_v [lt(%tslot_v, %tokens)] : index
      %t0_32 = index.cast %t0 : index to i32
      view.store %t0_32, %tiles_view[%tslot] : i32, view<[%tokens]xi32>
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %qinfo_view = buffer.view %qinfo[%zero] : buffer -> view<[%tokens]x4xi32>
  %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
  scf.for %t = [%lane to %tokens step %c256] {{
    %token = index.assume %t [lt(%t, %tokens)] : index
    %row32 = view.load %info_view[%token, %c0] : view<[%tokens]x4xi32> -> i32
    %pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
    %live32 = view.load %info_view[%token, %c2] : view<[%tokens]x4xi32> -> i32
    %w3 = view.load %info_view[%token, %c3] : view<[%tokens]x4xi32> -> i32
    %is_live = scalar.cmpi ne, %live32, %c0_i32 : i32
    %far = scalar.cmpi sge, %pos32, %nsel : i32
    %sparse = scalar.andi %is_live, %far : i1
    %dense_live = scf.select %sparse, %c0_i32, %live32 : i32
    view.store %row32, %qinfo_view[%token, %c0] : i32, view<[%tokens]x4xi32>
    view.store %pos32, %qinfo_view[%token, %c1] : i32, view<[%tokens]x4xi32>
    view.store %dense_live, %qinfo_view[%token, %c2] : i32, view<[%tokens]x4xi32>
    view.store %w3, %qinfo_view[%token, %c3] : i32, view<[%tokens]x4xi32>
    scf.if %sparse {{
      %token32 = index.cast %token : index to i32
      %slot32 = view.atomic.rmw<addi> %c1_i32, %ctr[%c0] {{ordering = relaxed, scope = workgroup}} : i32, view<4xi32> -> i32
      %slot_b = scalar.assume %slot32 [range(%slot32, 0, {MAX_T - 1})] : i32
      %slot_i = index.cast %slot_b : i32 to index
      %slot = index.assume %slot_i [lt(%slot_i, %tokens)] : index
      view.store %token32, %list_view[%c0, %slot] : i32, view<3x[%tokens]xi32>
      %long = func.call @qsa_run_long(%info, %tokens, %token) : (buffer, index, index) -> (i1)
      %which = scf.select %long, %c2, %c1 : index
      %tk = index.div %token, %c16 : index
      %tk_in = index.cmp ult, %tk, %ntile : index
      %tk_c_v = scf.select %tk_in, %tk, %c0 : index
      %tk_c = index.assume %tk_c_v [range(%tk_c_v, 0, {MAX_T // 16 - 1})] : index
      %tqv = view.load %tq[%tk_c] : view<{MAX_T // 16}xi32> -> i32
      %tq_set = scalar.cmpi ne, %tqv, %c0_i32 : i32
      %tiled = scalar.andi %tk_in, %tq_set : i1
      %untiled = scalar.xori %tiled, %true_c : i1
      scf.if %untiled {{
        %slot2_32 = view.atomic.rmw<addi> %c1_i32, %ctr[%which] {{ordering = relaxed, scope = workgroup}} : i32, view<4xi32> -> i32
        %slot2_b = scalar.assume %slot2_32 [range(%slot2_32, 0, {MAX_T - 1})] : i32
        %slot2_i = index.cast %slot2_b : i32 to index
        %slot2 = index.assume %slot2_i [lt(%slot2_i, %tokens)] : index
        view.store %token32, %list_view[%which, %slot2] : i32, view<3x[%tokens]xi32>
      }}
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %first {{
    %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
    %n0 = view.load %ctr[%c0] : view<4xi32> -> i32
    %n1 = view.load %ctr[%c1] : view<4xi32> -> i32
    %n2 = view.load %ctr[%c2] : view<4xi32> -> i32
    view.store %n0, %counts_view[%c0] : i32, view<4xi32>
    view.store %n1, %counts_view[%c1] : i32, view<4xi32>
    view.store %n2, %counts_view[%c2] : i32, view<4xi32>
    %n3 = view.load %ctr[%c3] : view<4xi32> -> i32
    view.store %n3, %counts_view[%c3] : i32, view<4xi32>
    view.store %n3, %tiles_view[%c0] : i32, view<[%tokens]xi32>
  }}
  kernel.return
}}
"""


GT = 8   # index_k / index_q: at most GT rows (decode, MTP verify) take the GEMV path
# choice qsa.proj.tile64: index_k / index_q's tiled path in 64-token x 64-column tiles, 4 x 4 outputs per lane from two
# 16-byte LDS reads per k (the 32 x 32 path: 2 x 2 from four 4-byte reads); every output's FMA chain over k is unchanged
# (same operands, same order): bit-identical results
PROJ64 = _on(os.environ.get("QSA_PROJ_TILE64", "0")) and _G11   # gfx11 program sets (measured there)


def proj64(geo, kind, N, H, small_rows, gemv_text):
    """k_proj's tiled path with 64 x 64 tiles (choice qsa.proj.tile64): lane (16 x 16 grid) owns tokens 4 (lane / 16) .. + 3 and
    columns 4 (lane % 16) .. + 3; per 32-wide k step the 64 tokens' x and the 64 columns' W (BF16 -> F32) are staged k-major in
    LDS ([k][64 + 4]), so a lane reads its 4 x and 4 w values as two vector<4> loads; acc = fma(x, w, acc) over k in order."""
    NC = N // 64
    KS = 68
    q = kind == "q"
    rows = "%n_rows" if q else "%tokens"

    def tok(e, p, ind):
        s = f"""{ind}%{p}_slot_v = index.madd %tt_id, %c64p, {e} : index
{ind}%{p}_ok = index.cmp ult, %{p}_slot_v, {rows} : index
{ind}%{p}_slot_c = scf.select %{p}_ok, %{p}_slot_v, %c0 : index
{ind}%{p}_slot = index.assume %{p}_slot_c [lt(%{p}_slot_c, %tokens)] : index"""
        if q:
            s += f"""
{ind}%{p}_tok32 = view.load %list_view[%c0, %{p}_slot] : view<3x[%tokens]xi32> -> i32
{ind}%{p}_tok_b = scalar.assume %{p}_tok32 [range(%{p}_tok32, 0, {MAX_T - 1})] : i32
{ind}%{p}_tok_i = index.cast %{p}_tok_b : i32 to index
{ind}%{p}_tok_c = scf.select %{p}_ok, %{p}_tok_i, %c0 : index
{ind}%{p}_tok = index.assume %{p}_tok_c [lt(%{p}_tok_c, %tokens)] : index"""
        else:
            s += f"\n{ind}%{p}_tok = index.assume %{p}_slot [lt(%{p}_slot, %tokens)] : index"
        return s
    out = [f"""  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %w_view = buffer.view %w[%zero] : buffer -> view<{N}x{H}xbf16>
{gemv_text}
  %big_rows = index.cmp ugt, {small_rows}, %gt_b : index
  %nct_c = index.constant {NC} : index
  %ct_in = index.cmp ult, %ct_id, %nct_c : index
  %big = scalar.andi %big_rows, %ct_in : i1
  scf.if %big {{
  %ct = index.assume %ct_id [range(%ct_id, 0, {NC - 1})] : index
  %c64p = index.constant 64 : index
  %c4p = index.constant 4 : index
  %lds_bytes = index.constant {2 * 32 * KS * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %xs = buffer.view %lds[%zero] : buffer -> view<32x{KS}xf32>
  %ws_off = index.constant {32 * KS * 4} : offset
  %ws = buffer.view %lds[%ws_off] : buffer -> view<32x{KS}xf32>
  %ld_kk = index.rem %lane, %c32 : index
  %ld_r = index.div %lane, %c32 : index
  %p_t4 = index.mul %lt, %c4p : index
  %p_c4 = index.mul %lc, %c4p : index
  %ck = index.constant {H} : index"""]
    loads = []
    for i in range(8):
        loads.append(f"""    %e{i}_c = index.constant {8 * i} : index
    %e{i} = index.add %ld_r, %e{i}_c : index
{tok(f"%e{i}", f"x{i}", "    ")}
    %kx{i} = index.add %k0, %ld_kk : index
    %xv{i}_raw = view.load %x_view[%x{i}_tok, %kx{i}] : view<[%tokens]x{H}xf32> -> f32
    %xv{i} = scf.select %x{i}_ok, %xv{i}_raw, %zero_f : f32
    view.store %xv{i}, %xs[%ld_kk, %e{i}] : f32, view<32x{KS}xf32>
    %wn{i} = index.madd %ct, %c64p, %e{i} : index
    %wn{i}_b = index.assume %wn{i} [range(%wn{i}, 0, {N - 1})] : index
    %wb{i} = view.load %w_view[%wn{i}_b, %kx{i}] : view<{N}x{H}xbf16> -> bf16
    %wf{i} = scalar.extf %wb{i} : bf16 to f32
    view.store %wf{i}, %ws[%ld_kk, %e{i}] : f32, view<32x{KS}xf32>""")
    acc = [f"%s{i}{j}" for i in range(4) for j in range(4)]
    res = [f"%a{i}{j}" for i in range(4) for j in range(4)]
    pp = [f"%p{i}{j}" for i in range(4) for j in range(4)]
    rr = [f"%r{i}{j}" for i in range(4) for j in range(4)]
    f16 = ", ".join(["f32"] * 16)
    fm = []
    for i in range(4):
        fm.append(f"      %xa{i} = vector.extract %xv[%c{i}e] : vector<4xf32> -> f32")
    for j in range(4):
        fm.append(f"      %wa{j} = vector.extract %wv[%c{j}e] : vector<4xf32> -> f32")
    for i in range(4):
        for j in range(4):
            fm.append(f"      %q{i}{j} = scalar.fmaf %xa{i}, %wa{j}, %p{i}{j} : f32")
    out.append(f"""  %c0e = index.constant 0 : index
  %c1e = index.constant 1 : index
  %c2e = index.constant 2 : index
  %c3e = index.constant 3 : index
  {", ".join(res)} = scf.for %k0 = [%c0 to %ck step %c32]({", ".join(f"{a} = %zero_f : f32" for a in acc)}) -> ({f16}) {{
{chr(10).join(loads)}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    {", ".join(rr)} = scf.for %kk = [%c0 to %c32 step %c1]({", ".join(f"{p} = {a} : f32" for p, a in zip(pp, acc))}) -> ({f16}) {{
      %xv = vector.load %xs[%kk, %p_t4] : view<32x{KS}xf32> -> vector<4xf32>
      %wv = vector.load %ws[%kk, %p_c4] : view<32x{KS}xf32> -> vector<4xf32>
{chr(10).join(fm)}
      scf.yield {", ".join(f"%q{i}{j}" for i in range(4) for j in range(4))} : {f16}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield {", ".join(rr)} : {f16}
  }}
  %col0 = index.madd %ct, %c64p, %p_c4 : index""")
    for j in range(1, 4):
        out.append(f"  %cj{j} = index.constant {j} : index\n  %col{j} = index.add %col0, %cj{j} : index")
    for i in range(4):
        out.append(f"  %ti{i} = index.constant {i} : index\n  %te{i} = index.add %p_t4, %ti{i} : index")
        if kind == "k":
            out.append(f"""{tok(f"%te{i}", f"o{i}", "  ")}
  %o{i}_live32 = view.load %info_view[%o{i}_tok, %c2] : view<[%tokens]x4xi32> -> i32
  %o{i}_live = scalar.cmpi ne, %o{i}_live32, %c0_i32 : i32
  %o{i}_store = scalar.andi %o{i}_ok, %o{i}_live : i1
  scf.if %o{i}_store {{
    %o{i}_row32 = view.load %info_view[%o{i}_tok, %c0] : view<[%tokens]x4xi32> -> i32
    %o{i}_pos32 = view.load %info_view[%o{i}_tok, %c1] : view<[%tokens]x4xi32> -> i32
    %o{i}_row_b = scalar.assume %o{i}_row32 [range(%o{i}_row32, 0, 2147483646)] : i32
    %o{i}_row = index.cast %o{i}_row_b : i32 to index
    %o{i}_pos_b = scalar.assume %o{i}_pos32 [range(%o{i}_pos32, 0, {MAX_CTX - 1})] : i32
    %o{i}_pos = index.cast %o{i}_pos_b : i32 to index
{raw_key_store(geo, f"o{i}", "    ", [f"%o{i}_h{j} = scalar.fptrunc %a{i}{j} : f32 to f16" for j in range(4)],
               [(f"%o{i}_h{j}", f"%col{j}") for j in range(4)])}
  }}""")
        else:
            out.append(f"""{tok(f"%te{i}", f"o{i}", "  ")}
  scf.if %o{i}_ok {{
    %o{i}_q = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{N}xf32>""" + "".join(f"""
    view.store %a{i}{j}, %o{i}_q[%o{i}_tok, %col{j}] : f32, view<[%tokens]x{N}xf32>""" for j in range(4)) + """
  }""")
    return "\n".join(out)


def _proj32(geo, kind, N, NCT, H, t, gemv, token_of, small_rows):
    """k_proj's tiled path: 32-token x 32-column tiles (lane: tokens lt, lt + 16; columns lc, lc + 16)."""
    t.append(f"""  %lds_bytes = index.constant {2 * 32 * 33 * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %xs = buffer.view %lds[%zero] : buffer -> view<32x33xf32>
  %ws_off = index.constant {32 * 33 * 4} : offset
  %ws = buffer.view %lds[%ws_off] : buffer -> view<32x33xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %w_view = buffer.view %w[%zero] : buffer -> view<{N}x{H}xbf16>
  %ld_kk = index.rem %lane, %c32 : index
  %ld_r = index.div %lane, %c32 : index
  %lt2 = index.add %lt, %c16 : index
  %lc2 = index.add %lc, %c16 : index""")
    loads = []
    for i in range(4):
        loads.append(f"""    %e{i}_c = index.constant {8 * i} : index
    %e{i} = index.add %ld_r, %e{i}_c : index
{token_of(f"%e{i}", f"x{i}")}
    %kx{i} = index.add %k0, %ld_kk : index
    %xv{i}_raw = view.load %x_view[%x{i}_tok, %kx{i}] : view<[%tokens]x{H}xf32> -> f32
    %xv{i} = scf.select %x{i}_ok, %xv{i}_raw, %zero_f : f32
    view.store %xv{i}, %xs[%e{i}, %ld_kk] : f32, view<32x33xf32>
    %wn{i} = index.madd %ct, %c32, %e{i} : index
    %wn{i}_b = index.assume %wn{i} [range(%wn{i}, 0, {N - 1})] : index
    %wb{i} = view.load %w_view[%wn{i}_b, %kx{i}] : view<{N}x{H}xbf16> -> bf16
    %wf{i} = scalar.extf %wb{i} : bf16 to f32
    view.store %wf{i}, %ws[%e{i}, %ld_kk] : f32, view<32x33xf32>""")
    t.append(f"""{gemv()}
  %big_rows = index.cmp ugt, {small_rows}, %gt_b : index
  %nct_c = index.constant {NCT} : index
  %ct_in = index.cmp ult, %ct_id, %nct_c : index
  %big = scalar.andi %big_rows, %ct_in : i1
  scf.if %big {{
  %ct = index.assume %ct_id [range(%ct_id, 0, {NCT - 1})] : index
  %ck = index.constant {H} : index
  %a00, %a01, %a10, %a11 = scf.for %k0 = [%c0 to %ck step %c32](%s00 = %zero_f : f32, %s01 = %zero_f : f32, %s10 = %zero_f : f32, %s11 = %zero_f : f32) -> (f32, f32, f32, f32) {{
{chr(10).join(loads)}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %r00, %r01, %r10, %r11 = scf.for %kk = [%c0 to %c32 step %c1](%p00 = %s00 : f32, %p01 = %s01 : f32, %p10 = %s10 : f32, %p11 = %s11 : f32) -> (f32, f32, f32, f32) {{
      %xa = view.load %xs[%lt, %kk] : view<32x33xf32> -> f32
      %xb = view.load %xs[%lt2, %kk] : view<32x33xf32> -> f32
      %wa = view.load %ws[%lc, %kk] : view<32x33xf32> -> f32
      %wb = view.load %ws[%lc2, %kk] : view<32x33xf32> -> f32
      %q00 = scalar.fmaf %xa, %wa, %p00 : f32
      %q01 = scalar.fmaf %xa, %wb, %p01 : f32
      %q10 = scalar.fmaf %xb, %wa, %p10 : f32
      %q11 = scalar.fmaf %xb, %wb, %p11 : f32
      scf.yield %q00, %q01, %q10, %q11 : f32, f32, f32, f32
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield %r00, %r01, %r10, %r11 : f32, f32, f32, f32
  }}
  %col_a = index.madd %ct, %c32, %lc : index
  %col_b = index.add %col_a, %c16 : index""")
    for ti, (te, vals) in enumerate((("%lt", ("%a00", "%a01")), ("%lt2", ("%a10", "%a11")))):
        if kind == "k":
            t.append(f"""{token_of(te, f"o{ti}", "  ")}
  %o{ti}_live32 = view.load %info_view[%o{ti}_tok, %c2] : view<[%tokens]x4xi32> -> i32
  %o{ti}_live = scalar.cmpi ne, %o{ti}_live32, %c0_i32 : i32
  %o{ti}_store = scalar.andi %o{ti}_ok, %o{ti}_live : i1
  scf.if %o{ti}_store {{
    %o{ti}_row32 = view.load %info_view[%o{ti}_tok, %c0] : view<[%tokens]x4xi32> -> i32
    %o{ti}_pos32 = view.load %info_view[%o{ti}_tok, %c1] : view<[%tokens]x4xi32> -> i32
    %o{ti}_row_b = scalar.assume %o{ti}_row32 [range(%o{ti}_row32, 0, 2147483646)] : i32
    %o{ti}_row = index.cast %o{ti}_row_b : i32 to index
    %o{ti}_pos_b = scalar.assume %o{ti}_pos32 [range(%o{ti}_pos32, 0, {MAX_CTX - 1})] : i32
    %o{ti}_pos = index.cast %o{ti}_pos_b : i32 to index
{raw_key_store(geo, f"o{ti}", "    ", [f"%o{ti}_ha = scalar.fptrunc {vals[0]} : f32 to f16", f"%o{ti}_hb = scalar.fptrunc {vals[1]} : f32 to f16"],
               [(f"%o{ti}_ha", "%col_a"), (f"%o{ti}_hb", "%col_b")])}
  }}""")
        else:
            t.append(f"""{token_of(te, f"o{ti}", "  ")}
  scf.if %o{ti}_ok {{
    %o{ti}_q = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{N}xf32>
    view.store {vals[0]}, %o{ti}_q[%o{ti}_tok, %col_a] : f32, view<[%tokens]x{N}xf32>
    view.store {vals[1]}, %o{ti}_q[%o{ti}_tok, %col_b] : f32, view<[%tokens]x{N}xf32>
  }}""")


def k_proj(geo, kind, listed):
    """x [T, H] f32 . W^T (BF16 [N, H]) in 32-token x 32-column tiles (lane: tokens lt, lt + 16; columns lc, lc + 16).
    kind 'k': every token (grid over %tokens), N = ID, live tokens' F16 results into the indexer cache's raw slot.
    kind 'q': the sparse tokens of lists[0] (indirect), N = IH * ID, F32 rows qraw[token]."""
    N = geo.ID if kind == "k" else geo.IH * geo.ID
    H = geo.H
    NCT = N // 32
    name = "qsa_index_k" if kind == "k" else "qsa_index_q"

    def grid_gemv(rows):
        return f"""  %gt = index.constant {GT} : index
  %gng = index.constant {N // 8} : index
  %gsmall = index.cmp ule, {rows}, %gt : index
  %gzero = index.constant 0 : index
  %gnone = index.cmp eq, {rows}, %gzero : index
  %gone = scf.select %gnone, %gzero, %c1 : index
  %gx = scf.select %gsmall, %gng, %cnt : index
  %gy = scf.select %gsmall, %gone, %tt : index"""   # no rows (index_q with no sparse token: every decode below NSEL): no workgroups
    if kind == "k":
        TW = 64 if PROJ64 else 32
        hdr = f"""kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c31 = index.constant {TW - 1} : index
  %c32 = index.constant {TW} : index
  %cnt = index.constant {N // TW} : index
  %clanes = index.constant 256 : index
  %tt_a = index.add %tokens, %c31 : index
  %tt = index.div %tt_a, %c32 : index
{grid_gemv("%tokens")}
  kernel.launch.config workgroups(%gx, %gy, %c1) workgroup_size(%clanes, %c1, %c1) : index
}} launch(%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, %x: buffer, %w: buffer, %info: buffer, %origins: buffer, %arena: buffer{MR_ARGS if geo.MROPE else ""}{CK_ARG if COMPACT else ""}) {{"""
        rows = "%tokens"
    else:
        def grid(c):
            TW = 64 if PROJ64 else 32
            return (f"  %c31 = index.constant {TW - 1} : index\n  %c32 = index.constant {TW} : index\n  %cnt = index.constant {N // TW} : index\n"
                    f"  %tt_a = index.add {c}, %c31 : index\n  %tt = index.div %tt_a, %c32 : index\n{grid_gemv(c)}", "%gx", "%gy", "%c1", 256)
        hdr = head(name, 0, grid, "%tokens_arg: index, %counts: buffer, %lists: buffer, %x: buffer, %w: buffer, %qraw: buffer", listed)
        rows = "%n_rows"
    t = [hdr, f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{common()}
  %c32 = index.constant 32 : index
  %c33 = index.constant 33 : index
  %c256 = index.constant 256 : index
  %zero_f = scalar.constant 0.0 : f32
  %ct_id = kernel.workgroup.id<x> : index
  %ctg = index.assume %ct_id [range(%ct_id, 0, {N // 8 - 1})] : index
  %tt_id = kernel.workgroup.id<y> : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %lt = index.div %lane, %c16 : index
  %lc = index.rem %lane, %c16 : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>""" if kind == "k" else f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{common()}
  %c32 = index.constant 32 : index
  %c33 = index.constant 33 : index
  %c256 = index.constant 256 : index
  %zero_f = scalar.constant 0.0 : f32
  %ct_id = kernel.workgroup.id<x> : index
  %ctg = index.assume %ct_id [range(%ct_id, 0, {N // 8 - 1})] : index
  %tt_id = kernel.workgroup.id<y> : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %lt = index.div %lane, %c16 : index
  %lc = index.rem %lane, %c16 : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c0] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_rows = index.min %n_i, %tokens : index
  %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>"""]
    # the token (x row) of tile slot e, valid flag
    def token_of(e, pfx, ind="    "):
        s = f"""{ind}%{pfx}_slot_v = index.madd %tt_id, %c32, {e} : index
{ind}%{pfx}_ok = index.cmp ult, %{pfx}_slot_v, {rows} : index
{ind}%{pfx}_slot_c = scf.select %{pfx}_ok, %{pfx}_slot_v, %c0 : index
{ind}%{pfx}_slot = index.assume %{pfx}_slot_c [lt(%{pfx}_slot_c, %tokens)] : index"""
        if kind == "q":
            s += f"""
{ind}%{pfx}_tok32 = view.load %list_view[%c0, %{pfx}_slot] : view<3x[%tokens]xi32> -> i32
{ind}%{pfx}_tok_b = scalar.assume %{pfx}_tok32 [range(%{pfx}_tok32, 0, {MAX_T - 1})] : i32
{ind}%{pfx}_tok_i = index.cast %{pfx}_tok_b : i32 to index
{ind}%{pfx}_tok_c = scf.select %{pfx}_ok, %{pfx}_tok_i, %c0 : index
{ind}%{pfx}_tok = index.assume %{pfx}_tok_c [lt(%{pfx}_tok_c, %tokens)] : index"""
        else:
            s += f"\n{ind}%{pfx}_tok = index.assume %{pfx}_slot [lt(%{pfx}_slot, %tokens)] : index"
        return s
    small_rows = "%tokens" if kind == "k" else "%n_i"

    def gemv():
        g = [f"""  %gt_b = index.constant {GT} : index
  %small = index.cmp ule, {small_rows}, %gt_b : index
  scf.if %small {{
    %gw_id = kernel.subgroup.id : index
    %gw = index.assume %gw_id [range(%gw_id, 0, 7)] : index
    %gl_id = kernel.subgroup.lane.id : index
    %gl = index.assume %gl_id [range(%gl_id, 0, 31)] : index
    %c8g = index.constant 8 : index
    %gn_v = index.madd %ctg, %c8g, %gw : index
    %gn = index.assume %gn_v [range(%gn_v, 0, {N - 1})] : index
    %gck = index.constant {H} : index"""]
        for e in range(GT):
            g.append(f"    %ge{e} = index.constant {e} : index\n{token_of(f'%ge{e}', f'g{e}')}")
        inits = ", ".join(f"%gs{e} = %zero_f : f32" for e in range(GT))
        f32s = ", ".join(["f32"] * GT)
        U = GEMV_U
        assert U >= 1 and H % (32 * U) == 0, ("QSA_GEMV_U", U, H)
        if U == 1:
            g.append(f"""    {", ".join(f"%ga{e}" for e in range(GT))} = scf.for %gk = [%c0 to %gck step %c32]({inits}) -> ({f32s}) {{
      %gh = index.add %gk, %gl : index
      %gwb = view.load %w_view[%gn, %gh] : view<{N}x{H}xbf16> -> bf16
      %gwf = scalar.extf %gwb : bf16 to f32""")
            for e in range(GT):
                g.append(f"""      %gx{e} = view.load %x_view[%g{e}_tok, %gh] : view<[%tokens]x{H}xf32> -> f32
      %gq{e} = scalar.fmaf %gx{e}, %gwf, %gs{e} : f32""")
        else:   # U chunks per trip: every load first, then the FMAs in chunk order (each lane's FMA chain unchanged)
            g.append(f"""    %gstep = index.constant {32 * U} : index
    {", ".join(f"%ga{e}" for e in range(GT))} = scf.for %gk = [%c0 to %gck step %gstep]({inits}) -> ({f32s}) {{""")
            for u in range(U):
                g.append(f"""      %gh{u}_o = index.constant {32 * u} : index
      %gh{u}_k = index.add %gk, %gh{u}_o : index
      %gh{u} = index.add %gh{u}_k, %gl : index
      %gwb{u} = view.load %w_view[%gn, %gh{u}] : view<{N}x{H}xbf16> -> bf16""")
                for e in range(GT):
                    g.append(f"      %gx{e}_{u} = view.load %x_view[%g{e}_tok, %gh{u}] : view<[%tokens]x{H}xf32> -> f32")
            for u in range(U):
                g.append(f"      %gwf{u} = scalar.extf %gwb{u} : bf16 to f32")
                for e in range(GT):
                    prev = f"%gs{e}" if u == 0 else f"%gq{e}_{u - 1}"
                    g.append(f"      %gq{e}_{u} = scalar.fmaf %gx{e}_{u}, %gwf{u}, {prev} : f32")
            g.append(f"""      scf.yield {", ".join(f"%gq{e}_{U - 1}" for e in range(GT))} : {f32s}
    }}""")
        if U == 1:
            g.append(f"""      scf.yield {", ".join(f"%gq{e}" for e in range(GT))} : {f32s}
    }}""")
        g.append("    %glead = index.cmp eq, %gl, %c0 : index")
        for e in range(GT):
            g.append(f"    %gr{e} = kernel.subgroup.reduce<addf> %ga{e} : f32")
            if kind == "k":
                g.append(f"""    %g{e}_live32 = view.load %info_view[%g{e}_tok, %c2] : view<[%tokens]x4xi32> -> i32
    %g{e}_live = scalar.cmpi ne, %g{e}_live32, %c0_i32 : i32
    %g{e}_okl = scalar.andi %g{e}_ok, %g{e}_live : i1
    %g{e}_st = scalar.andi %g{e}_okl, %glead : i1
    scf.if %g{e}_st {{
      %g{e}_row32 = view.load %info_view[%g{e}_tok, %c0] : view<[%tokens]x4xi32> -> i32
      %g{e}_pos32 = view.load %info_view[%g{e}_tok, %c1] : view<[%tokens]x4xi32> -> i32
      %g{e}_row_b = scalar.assume %g{e}_row32 [range(%g{e}_row32, 0, 2147483646)] : i32
      %g{e}_row = index.cast %g{e}_row_b : i32 to index
      %g{e}_pos_b = scalar.assume %g{e}_pos32 [range(%g{e}_pos32, 0, {MAX_CTX - 1})] : i32
      %g{e}_pos = index.cast %g{e}_pos_b : i32 to index
{raw_key_store(geo, f"g{e}", "      ", [f"%g{e}_h = scalar.fptrunc %gr{e} : f32 to f16"], [(f"%g{e}_h", "%gn")])}
    }}""")
            else:
                g.append(f"""    %g{e}_st = scalar.andi %g{e}_ok, %glead : i1
    scf.if %g{e}_st {{
      %g{e}_q = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{N}xf32>
      view.store %gr{e}, %g{e}_q[%g{e}_tok, %gn] : f32, view<[%tokens]x{N}xf32>
    }}""")
        g.append("  }")
        return "\n".join(g)
    if PROJ64:
        t.append(proj64(geo, kind, N, H, small_rows, gemv()))
    else:
        _proj32(geo, kind, N, NCT, H, t, gemv, token_of, small_rows)
    t.append("  }\n" + (first_positions(geo, 64 if PROJ64 else 32) if kind == "k" and geo.MROPE else "") + "  kernel.return\n}\n")
    out = "\n".join(t)
    if kind == "k":
        out = out.replace("  %info_view = buffer.view", f"""  %context = index.assume %context_arg [range(%context_arg, 16, {MAX_CTX})] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %padded_ctx = index.add %context, %c15 : index
  %blocks = index.div %padded_ctx, %c16 : index
{compact_consts(geo) if COMPACT else f"  %irow = index.constant {geo.IROW} : offset"}
  %info_view = buffer.view""", 1)
    return out


def raw_key_store(geo, p, ind, conv, vals):
    """qsa_index_k: store token P's raw indexer key (F16 values VALS = [(value, column)] after the fptrunc lines CONV) in its
    cache row; with the compact cache (choice qsa.cache.compact) a block's closing member goes to the pass's closing-key
    scratch (%epoch_keys, row = token) instead, the others to their slot of the block's group."""
    ID = geo.ID
    if not COMPACT:
        lines = [f"%{p}_base = func.call @qsa_kv_offset(%origins, %{p}_row, %{p}_pos, %blocks, %iplane, %pool) : (buffer, index, index, index, index, index) -> (offset)",
                 f"%{p}_half = index.scale %ihalf, %irow : index, offset -> offset",
                 f"%{p}_off = index.add %{p}_base, %{p}_half : offset",
                 f"%{p}_raw = buffer.view %arena[%{p}_off] : buffer -> view<{ID}xf16>"] + conv + \
                [f"view.store {v}, %{p}_raw[{c}] : f16, view<{ID}xf16>" for v, c in vals]
    else:
        lines = conv + [f"%{p}_phase = index.rem %{p}_pos, %c{geo.KP} : index",
                        f"%{p}_closes = index.cmp eq, %{p}_phase, %c{geo.KP - 1} : index",
                        f"scf.if %{p}_closes {{"] + \
                [f"  view.store {v}, %epoch_keys[%{p}_tok, {c}] : f16, view<[%tokens]x{ID}xf16>" for v, c in vals] + [
                 "} else {",
                 f"  %{p}_slot = func.call @qsa_physical_slot(%origins, %{p}_row, %{p}_pos, %blocks) : (buffer, index, index, index) -> (index)",
                 f"  %{p}_group = func.call @qsa_cache_group(%index_base, %{p}_slot) : (offset, index) -> (offset)",
                 f"  %{p}_member = index.scale %{p}_phase, %raw_key_bytes : index, offset -> offset",
                 f"  %{p}_off = index.add %{p}_group, %{p}_member : offset",
                 f"  %{p}_raw = buffer.view %arena[%{p}_off] : buffer -> view<{ID}xf16>"] + \
                [f"  view.store {v}, %{p}_raw[{c}] : f16, view<{ID}xf16>" for v, c in vals] + ["}"]
    return "\n".join(ind + l for l in lines)


CK_ARG = ", %closing_keys: buffer"   # compact cache: qsa_index_k / qsa_index_pool's closing-key scratch (the pass's %qsa_qraw)


MR_ARGS = ", %meta: buffer, %ids: buffer"   # M-RoPE kernels: the epoch metadata and the input records (gen_llm's %metadata, %tokens)


def compact_consts(geo):
    """qsa_index_k's compact-cache constants: this layer's plane base, a raw key's bytes and the closing-key scratch."""
    return (f"  %index_base = func.call @qsa_cache_base(%iplane, %ihalf, %pool) : (index, index, index) -> (offset)\n"
            f"  %raw_key_bytes = index.constant {2 * geo.ID} : offset\n"
            f"  %epoch_keys = buffer.view %closing_keys[%zero] : buffer -> view<[%tokens]x{geo.ID}xf16>")


FP_PLANES = """      %fp_base = func.call @qsa_kv_offset(%origins, %fp_row, %fp_position, %blocks, %iplane, %pool) : (buffer, index, index, index, index, index) -> (offset)
      %fp_half = index.scale %ihalf, %irow : index, offset -> offset
      %fp_pooled = index.constant {} : offset
      %fp_off_a = index.add %fp_base, %fp_half : offset
      %fp_off = index.add %fp_off_a, %fp_pooled : offset
"""
FP_COMPACT = """      %fp_slot = func.call @qsa_physical_slot(%origins, %fp_row, %fp_position, %blocks) : (buffer, index, index, index) -> (index)
      %fp_group = func.call @qsa_cache_group(%index_base, %fp_slot) : (offset, index) -> (offset)
      %fp_off = func.call @qsa_opener_position(%fp_group) : (offset) -> (offset)
"""


def first_positions(geo, tw=32):
    """M-RoPE, end of qsa_index_k: the (t, h, w) of every live token that opens a block (position % KP == 0) as three i32 at the
    start of its own row's pooled slot (a block's pooled key lives in its last member's row: the first member's slot is free),
    where qsa_index_pool reads them when the block closes (in this pass or a later one). Lanes 0..TW-1 of the x = 0 workgroups:
    token TW y + lane (TW: the tiled path's tokens per workgroup row, 64 with qsa.proj.tile64; the GEMV grid's one row of
    workgroups covers its at most GT tokens either way)."""
    if tw == 32:
        head = """  %fp_wg0 = index.cmp eq, %ct_id, %c0 : index
  %fp_lane = index.cmp ult, %lane, %c32 : index
  %fp_tv = index.madd %tt_id, %c32, %lane : index
"""
    else:
        head = f"""  %fp_wg0 = index.cmp eq, %ct_id, %c0 : index
  %fp_ctw = index.constant {tw} : index
  %fp_lane = index.cmp ult, %lane, %fp_ctw : index
  %fp_tv = index.madd %tt_id, %fp_ctw, %lane : index
"""
    return head + f"""  %fp_tin = index.cmp ult, %fp_tv, %tokens : index
  %fp_a = scalar.andi %fp_wg0, %fp_lane : i1
  %fp_in = scalar.andi %fp_a, %fp_tin : i1
  scf.if %fp_in {{
    %fp_tok = index.assume %fp_tv [lt(%fp_tv, %tokens)] : index
    %fp_live32 = view.load %info_view[%fp_tok, %c2] : view<[%tokens]x4xi32> -> i32
    %fp_live = scalar.cmpi ne, %fp_live32, %c0_i32 : i32
    %fp_pos32 = view.load %info_view[%fp_tok, %c1] : view<[%tokens]x4xi32> -> i32
    %fp_pos_low = scalar.maxsi %fp_pos32, %c0_i32 : i32
    %fp_pos_b = scalar.assume %fp_pos_low [range(%fp_pos_low, 0, {MAX_CTX - 1})] : i32
    %fp_position = index.cast %fp_pos_b : i32 to index
    %fp_ckp = index.constant {geo.KP} : index
    %fp_phase = index.rem %fp_position, %fp_ckp : index
    %fp_opens = index.cmp eq, %fp_phase, %c0 : index
    %fp_go = scalar.andi %fp_live, %fp_opens : i1
    scf.if %fp_go {{
{mrope_thw("%fp_tok", "%fp_pos_low", "      ", "fm_")}
      %fp_row32 = view.load %info_view[%fp_tok, %c0] : view<[%tokens]x4xi32> -> i32
      %fp_row_b = scalar.assume %fp_row32 [range(%fp_row32, 0, 2147483646)] : i32
      %fp_row = index.cast %fp_row_b : i32 to index
{FP_COMPACT if COMPACT else FP_PLANES.format(2 * geo.ID)}      %fp_view = buffer.view %arena[%fp_off] : buffer -> view<4xi32>
      view.store %fm_t32, %fp_view[0] : i32, view<4xi32>
      view.store %fm_h32, %fp_view[1] : i32, view<4xi32>
      view.store %fm_w32, %fp_view[2] : i32, view<4xi32>
    }}
  }}
"""


def k_pool(geo):
    """Pooled keys of the blocks this pass completes: one wave per token (8 per workgroup); a token whose position closes
    a block (pos % KP == KP - 1) reads the block's KP raw F16 keys from the cache, sums them in member order, x 1/KP,
    RMSNorm (index_k_norm), RoPE at the block's first position, F16 into its own row's pooled slot."""
    ID, IDL, KP = geo.ID, geo.IDL, geo.KP
    dims = [f"%d{j}" for j in range(IDL)]
    t = [f"""// Pooled indexer keys of the blocks this pass completes (llama.cpp build_qsa_sel: mean of the members' raw keys,
// RMSNorm, RoPE at the first member's position; stored in the last member's row).
kernel.def export("qsa_index_pool") @qsa_index_pool(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c7 = index.constant 7 : index
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %tw_a = index.add %tokens, %c7 : index
  %tw = index.div %tw_a, %c8 : index
  kernel.launch.config workgroups(%tw, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, %k_norm: buffer, %info: buffer, %origins: buffer, %arena: buffer{MR_ARGS if geo.MROPE else ""}{CK_ARG if COMPACT else ""}) {{
{common()}
{bounds()}
  %c8 = index.constant 8 : index
  %ckp = index.constant {KP} : index
  %ckp1 = index.constant {KP - 1} : index
{"  %index_base = func.call @qsa_cache_base(%iplane, %ihalf, %pool) : (index, index, index) -> (offset)" if COMPACT else
 f"  %irow = index.constant {geo.IROW} : offset{chr(10)}  %pooled_at = index.constant {2 * ID} : offset"}
  %wg = kernel.workgroup.id<x> : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
{rope_consts(geo)}
  %t_v = index.madd %wg, %c8, %wave : index
  %t_ok = index.cmp ult, %t_v, %tokens : index
  %t_c = scf.select %t_ok, %t_v, %c0 : index
  %token = index.assume %t_c [lt(%t_c, %tokens)] : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %row32 = view.load %info_view[%token, %c0] : view<[%tokens]x4xi32> -> i32
  %pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
  %live32 = view.load %info_view[%token, %c2] : view<[%tokens]x4xi32> -> i32
  %is_live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %pos_low = scalar.maxsi %pos32, %c0_i32 : i32
  %pos_b = scalar.assume %pos_low [range(%pos_low, 0, {MAX_CTX - 1})] : i32
  %position = index.cast %pos_b : i32 to index
  %phase = index.rem %position, %ckp : index
  %closes = index.cmp eq, %phase, %ckp1 : index
  %a = scalar.andi %t_ok, %is_live : i1
  %go = scalar.andi %a, %closes : i1
  scf.if %go {{
    %row_b = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_b : i32 to index
    %first_v = index.sub %position, %ckp1 : index
    %first = index.assume %first_v [range(%first_v, 0, {MAX_CTX - 1})] : index
""" + ("""    %slot = func.call @qsa_physical_slot(%origins, %row, %first, %blocks) : (buffer, index, index, index) -> (index)
    %group = func.call @qsa_cache_group(%index_base, %slot) : (offset, index) -> (offset)""" if COMPACT else
       """    %half_off = index.scale %ihalf, %irow : index, offset -> offset""")]
    for j in range(IDL):
        t.append(f"    %d{j}c = index.constant {32 * j} : index\n    %d{j} = index.add %lane, %d{j}c : index" if j else "    %d0 = index.add %lane, %c0 : index")
    for m in range(KP):
        src, ty = f"%mv{m}[{{}}]", f"view<{ID}xf16>"
        if not COMPACT:
            t.append(f"""    %mp{m}c = index.constant {m} : index
    %mp{m} = index.add %first, %mp{m}c : index
    %mb{m} = func.call @qsa_kv_offset(%origins, %row, %mp{m}, %blocks, %iplane, %pool) : (buffer, index, index, index, index, index) -> (offset)
    %mo{m} = index.add %mb{m}, %half_off : offset
    %mv{m} = buffer.view %arena[%mo{m}] : buffer -> view<{ID}xf16>""")
        elif m == 0:   # compact: the group's first members, then the closing member from this pass's closing-key scratch
            t.append(f"    %mv0 = buffer.view %arena[%group] : buffer -> view<{ID}xf16>")
        elif m < KP - 1:
            t.append(f"""    %member{m}_bytes = index.constant {2 * ID * m} : offset
    %mo{m} = index.add %group, %member{m}_bytes : offset
    %mv{m} = buffer.view %arena[%mo{m}] : buffer -> view<{ID}xf16>""")
        else:
            t.append(f"    %epoch_keys = buffer.view %closing_keys[%zero] : buffer -> view<[%tokens]x{ID}xf16>")
            src, ty = "%epoch_keys[%token, {}]", f"view<[%tokens]x{ID}xf16>"
        for j in range(IDL):
            t.append(f"""    %r{m}_{j}h = view.load {src.format(dims[j])} : {ty} -> f16
    %r{m}_{j} = scalar.extf %r{m}_{j}h : f16 to f32""")
    kn = f"    %kn_view = buffer.view %k_norm[%zero] : buffer -> view<{ID}xf32>\n    %inv_kp = scalar.constant {f(1.0 / KP)} : f32"
    t.append(kn)
    for j in range(IDL):
        acc = f"%r0_{j}"
        for m in range(1, KP):
            t.append(f"    %s{m}_{j} = scalar.addf {acc}, %r{m}_{j} : f32")
            acc = f"%s{m}_{j}"
        t.append(f"    %p{j} = scalar.mulf {acc}, %inv_kp : f32")
    t.append("    %q0 = scalar.mulf %p0, %p0 : f32")
    for j in range(1, IDL):
        t.append(f"    %q{j} = scalar.fmaf %p{j}, %p{j}, %q{j - 1} : f32")
    t.append(f"""    %ss = kernel.subgroup.reduce<addf> %q{IDL - 1} : f32
    %n_dims = scalar.constant {float(ID)!r} : f32
    %eps = scalar.constant {geo.EPS!r} : f32
    %mean = scalar.divf %ss, %n_dims : f32
    %stable = scalar.addf %mean, %eps : f32
    %inverse = scalar.rsqrtf %stable : f32""")
    for j in range(IDL):
        t.append(f"""    %w{j} = view.load %kn_view[{dims[j]}] : view<{ID}xf32> -> f32
    %n{j}a = scalar.mulf %p{j}, %inverse : f32
    %n{j} = scalar.mulf %n{j}a, %w{j} : f32""")
    if geo.MROPE:   # the first member's (t, h, w), stored by qsa_index_k (first_positions)
        mr, kpos = mrope_lane(geo, "%fp_tf", "%fp_hf", "%fp_wf", "    ", "kl_")
        t.append(("    %fp_off = func.call @qsa_opener_position(%group) : (offset) -> (offset)\n" if COMPACT else
                  f"    %fp_pooled = index.constant {2 * ID} : offset\n    %fp_off = index.add %mo0, %fp_pooled : offset\n") + f"""    %fp_view = buffer.view %arena[%fp_off] : buffer -> view<4xi32>
    %fp_t = view.load %fp_view[0] : view<4xi32> -> i32
    %fp_h = view.load %fp_view[1] : view<4xi32> -> i32
    %fp_w = view.load %fp_view[2] : view<4xi32> -> i32
    %fp_tf = scalar.sitofp %fp_t : i32 to f32
    %fp_hf = scalar.sitofp %fp_h : i32 to f32
    %fp_wf = scalar.sitofp %fp_w : i32 to f32
{mr}
{rope_code(geo, kpos, "    ", "k")}""")
    else:
        t.append(f"""    %first32 = index.cast %first : index to i32
    %first_f = scalar.sitofp %first32 : i32 to f32
{rope_code(geo, "%first_f", "    ", "k")}""")
    t.append(rotate(geo, "n", "r", "%kcos", "%ksin", "    "))
    t.append(("    %po = func.call @qsa_pooled_key(%group) : (offset) -> (offset)\n" if COMPACT else
              """    %pb = func.call @qsa_kv_offset(%origins, %row, %position, %blocks, %iplane, %pool) : (buffer, index, index, index, index, index) -> (offset)
    %po_a = index.add %pb, %half_off : offset
    %po = index.add %po_a, %pooled_at : offset
""") + f"""    %pv = buffer.view %arena[%po] : buffer -> view<{ID}xf16>""")
    for j in range(IDL):
        t.append(f"""    %h{j} = scalar.fptrunc %r{j} : f32 to f16
    view.store %h{j}, %pv[{dims[j]}] : f16, view<{ID}xf16>""")
    t.append("  }\n  kernel.return\n}\n")
    return "\n".join(t)


def rotate(geo, src, dst, cos, sin, ind):
    """NeoX rotation of a lane's dims lane + 32 j (j < IDL): the pair (j = 0, j = RD/64 ...) for RD <= 64: dims lane and
    lane + RD/2 are rotated when lane < RD/2 (RD = 64: j = 0 with j = 1); the rest pass through."""
    assert geo.RD == 64, "indexer RoPE implemented for 64 rotary dims (pairs lane, lane + 32)"
    IDL = geo.ID // 32
    t = [f"""{ind}%{dst}c0 = scalar.mulf %{src}0, {cos} : f32
{ind}%{dst}s1 = scalar.mulf %{src}1, {sin} : f32
{ind}%{dst}0 = scalar.subf %{dst}c0, %{dst}s1 : f32
{ind}%{dst}c1 = scalar.mulf %{src}1, {cos} : f32
{ind}%{dst}s0 = scalar.mulf %{src}0, {sin} : f32
{ind}%{dst}1 = scalar.addf %{dst}c1, %{dst}s0 : f32"""]
    for j in range(2, IDL):
        t.append(f"{ind}%{dst}{j} = scalar.addf %{src}{j}, %zero_f : f32")
    return "\n".join(t)


def allreduce(vals, p, outs, ind):
    """Wave sums of the lane-partials VALS in every lane (gen_llm.py allreduce: recursive halving, then the all-gather)."""
    t, T, steps = [], len(vals), []
    for d in (16, 8, 4, 2, 1):
        if T > 1:
            h = T // 2
            nv = []
            for i in range(h):
                q = f"%{p}{d}_{i}"
                t.append(f"""{ind}{q}s = scf.select %ab{d}, {vals[i]}, {vals[i + h]} : f32
{ind}{q}k = scf.select %ab{d}, {vals[i + h]}, {vals[i]} : f32
{ind}{q}r, {q}u = kernel.subgroup.shuffle<xor> {q}s, %ad{d}, %aw32 : f32, i32, i32
{ind}{q} = scalar.addf {q}k, {q}r : f32""")
                nv.append(q)
            vals, T = nv, h
            steps.append(d)
        else:
            q = f"%{p}{d}p"
            t.append(f"""{ind}{q}r, {q}u = kernel.subgroup.shuffle<xor> {vals[0]}, %ad{d}, %aw32 : f32, i32, i32
{ind}{q} = scalar.addf {vals[0]}, {q}r : f32""")
            vals = [q]
    for d in reversed(steps):
        lo, hi = [], []
        for i, v in enumerate(vals):
            q = f"%{p}g{d}_{i}"
            t.append(f"""{ind}{q}r, {q}u = kernel.subgroup.shuffle<xor> {v}, %ad{d}, %aw32 : f32, i32, i32
{ind}{q}l = scf.select %ab{d}, {q}r, {v} : f32
{ind}{q}h = scf.select %ab{d}, {v}, {q}r : f32""")
            lo.append(f"{q}l"); hi.append(f"{q}h")
        vals = lo + hi
    for o, v in zip(outs, vals):
        t.append(f"{ind}{o} = scalar.addf {v}, %zero_f : f32")
    return "\n".join(t)


def bfly_consts(ind="  "):
    t = []
    for d in (16, 8, 4, 2, 1):
        t.append(f"""{ind}%ad{d} = scalar.constant {d} : i32
{ind}%adi{d} = index.constant {d} : index
{ind}%aq{d} = index.div %lane, %adi{d} : index
{ind}%arm{d} = index.rem %aq{d}, %c2 : index
{ind}%ab{d} = index.cmp ne, %arm{d}, %c0 : index""")
    t.append(f"{ind}%aw32 = scalar.constant 32 : i32")
    return "\n".join(t)


def k_attend(geo, split, listed):
    """Attention of a sparse token over its selected blocks and the tail. Workgroup (listed token, KV head, split); wave w
    = query head kv * G + w, lane l = dims DL l .. DL l + DL - 1. Units: TOPB blocks (sel[token], ascending), then the
    tail ((pos + 1) % KP keys from KP * nv). Each iteration takes UPI units (16 keys), one page lookup per unit."""
    QH, KVH, G, D, DL, KP = geo.QH, geo.KVH, geo.G, geo.D, geo.DL, geo.KP
    S = SPLITS if split else 1
    U, UPI = geo.UK, geo.UPI
    NU, TOPB = geo.NU, geo.TOPB
    PER = -(-NU // S)
    name = "qsa_attend_split" if split else "qsa_attend_whole"
    word = 1 if split else 2

    def grid(c):
        return (f"  %ckvh = index.constant {KVH} : index\n  %cS = index.constant {S} : index", c, "%ckvh", "%cS", 32 * G)
    outs = "%part_acc: buffer, %part_ml: buffer" if split else "%gate: buffer, %out: buffer"
    t = [head(name, word, grid, "%tokens_arg: index, %context_arg: index, %pool_arg: index, %layer_arg: index, %counts: buffer, "
              f"%lists: buffer, %sel: buffer, %q: buffer, %info: buffer, %origins: buffer, %arena: buffer, {outs}", listed)]
    t.append(f"""{common()}
{bounds()}
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 255)] : index
  %ckp = index.constant {KP} : index
  %ckp1 = index.constant {KP - 1} : index
  %ctopb = index.constant {TOPB} : index
  %ctopb1 = index.constant {TOPB - 1} : index
  %cnu = index.constant {NU} : index
  %cper = index.constant {PER} : index
  %cupi = index.constant {UPI} : index
  %cg = index.constant {G} : index
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c{word}] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_list = index.min %n_i, %tokens : index
  %slot_id = kernel.workgroup.id<x> : index
  %slot = index.assume %slot_id [lt(%slot_id, %tokens)] : index
  %kv_id = kernel.workgroup.id<y> : index
  %kv_head = index.assume %kv_id [range(%kv_id, 0, {KVH - 1})] : index
  %split_id = kernel.workgroup.id<z> : index
  %split = index.assume %split_id [range(%split_id, 0, {S - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {G - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
{bfly_consts()}
  %head_v = index.madd %kv_head, %cg, %wave : index
  %head = index.assume %head_v [range(%head_v, 0, {QH - 1})] : index
  %in_list = index.cmp ult, %slot, %n_list : index
  scf.if %in_list {{
    %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
    %tok32 = view.load %list_view[%c{word}, %slot] : view<3x[%tokens]xi32> -> i32
    %tok_b = scalar.assume %tok32 [range(%tok32, 0, {MAX_T - 1})] : i32
    %tok_i = index.cast %tok_b : i32 to index
    %token = index.assume %tok_i [lt(%tok_i, %tokens)] : index
    %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
    %row32 = view.load %info_view[%token, %c0] : view<[%tokens]x4xi32> -> i32
    %pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
    %row_b = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_b : i32 to index
    %pos_b = scalar.assume %pos32 [range(%pos32, {geo.NSEL}, {MAX_CTX - 1})] : i32
    %position = index.cast %pos_b : i32 to index
    %end = index.add %position, %c1 : index
    %nv = index.div %end, %ckp : index
    %ntail = index.rem %end, %ckp : index
    %tail_full = index.mul %nv, %ckp : index
    %tail_empty = index.cmp eq, %ntail, %c0 : index
    %tail_back = index.sub %tail_full, %ckp : index
    %tail_base = scf.select %tail_empty, %tail_back, %tail_full : index
    %k_plane = index.mul %layer, %c2 : index
    %pos_bytes_v = index.constant {geo.POS_BYTES} : offset
    %plane_stride = index.scale %pool, %pos_bytes_v : index, offset -> offset
    %u0_v = index.mul %split, %cper : index
    %u0 = index.min %u0_v, %cnu : index
    %u1_v = index.add %u0, %cper : index
    %u1 = index.min %u1_v, %cnu : index
    %sel_view = buffer.view %sel[%zero] : buffer -> view<[%tokens]x{TOPB}xi32>
    %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    %q_raw = vector.load %q_view[%token, %head, %lane, %c0] : view<[%tokens]x{QH}x32x{DL}xf32> -> vector<{DL}xf32>
    %scale = scalar.constant {f(geo.SCALE)} : f32
    %scale_v = vector.splat %scale : vector<{DL}xf32>
    %qv = vector.mulf %q_raw, %scale_v : vector<{DL}xf32>
    %zero_v = vector.splat %zero_f : vector<{DL}xf32>
    %m_final, %l_final, %acc_final = scf.for %u = [%u0 to %u1 step %cupi](%m = %neg_big : f32, %l = %zero_f : f32, %acc = %zero_v : vector<{DL}xf32>) -> (f32, f32, vector<{DL}xf32>) {{""")
    for i in range(UPI):
        t.append(f"""      %ui{i}c = index.constant {i} : index
      %ui{i} = index.add %u, %ui{i}c : index
      %uv{i} = index.cmp ult, %ui{i}, %u1 : index
      %uc{i} = scf.select %uv{i}, %ui{i}, %u : index
      %ut{i} = index.cmp eq, %uc{i}, %ctopb : index
      %us{i}_v = index.min %uc{i}, %ctopb1 : index
      %us{i} = index.assume %us{i}_v [range(%us{i}_v, 0, {TOPB - 1})] : index
      %blk{i}_32 = view.load %sel_view[%token, %us{i}] : view<[%tokens]x{TOPB}xi32> -> i32
      %blk{i}_b = scalar.assume %blk{i}_32 [range(%blk{i}_32, 0, {MAX_CTX // KP - 1})] : i32
      %blk{i} = index.cast %blk{i}_b : i32 to index
      %bbase{i} = index.mul %blk{i}, %ckp : index
      %base{i} = scf.select %ut{i}, %tail_base, %bbase{i} : index
      %nk_u{i} = scf.select %ut{i}, %ntail, %ckp : index
      %nk{i} = scf.select %uv{i}, %nk_u{i}, %c0 : index
      %kb{i} = func.call @qsa_kv_offset(%origins, %row, %base{i}, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)""")
        for k in range(KP):
            j = i * KP + k
            t.append(f"""      %kc{j}c = index.constant {k} : index
      %ok{j} = index.cmp ult, %kc{j}c, %nk{i} : index
      %kd{j} = index.constant {k * geo.POS_BYTES} : offset
      %ko{j} = index.add %kb{i}, %kd{j} : offset
      %kcv{j} = buffer.view %arena[%ko{j}] : buffer -> view<{KVH}x32x{DL}xf16>
      %kh{j} = vector.load %kcv{j}[%kv_head, %lane, %c0] : view<{KVH}x32x{DL}xf16> -> vector<{DL}xf16>
      %kf{j} = vector.extf %kh{j} : vector<{DL}xf16> to vector<{DL}xf32>
      %vo{j} = index.add %ko{j}, %plane_stride : offset
      %vcv{j} = buffer.view %arena[%vo{j}] : buffer -> view<{KVH}x32x{DL}xf16>
      %vh{j} = vector.load %vcv{j}[%kv_head, %lane, %c0] : view<{KVH}x32x{DL}xf16> -> vector<{DL}xf16>
      %vf{j} = vector.extf %vh{j} : vector<{DL}xf16> to vector<{DL}xf32>
      %v{j} = scf.select %ok{j}, %vf{j}, %zero_v : vector<{DL}xf32>
      %prod{j} = vector.mulf %qv, %kf{j} : vector<{DL}xf32>
      %part{j} = vector.reduce<addf> %prod{j}, %zero_f : vector<{DL}xf32>, f32""")
    t.append(allreduce([f"%part{j}" for j in range(U)], "ar", [f"%sr{j}" for j in range(U)], "      "))
    mx = "%m"
    for j in range(U):
        t.append(f"""      %s{j} = scf.select %ok{j}, %sr{j}, %neg_big : f32
      %mx{j} = scalar.maxnumf {mx}, %s{j} : f32""")
        mx = f"%mx{j}"
    t.append(f"""      %alpha_d = scalar.subf %m, {mx} : f32
      %alpha = scalar.expf<afn> %alpha_d : f32
      %l_s = scalar.mulf %l, %alpha : f32
      %alpha_v = vector.splat %alpha : vector<{DL}xf32>
      %acc_s = vector.mulf %acc, %alpha_v : vector<{DL}xf32>""")
    la, aa = "%l_s", "%acc_s"
    for j in range(U):
        t.append(f"""      %d{j} = scalar.subf %s{j}, {mx} : f32
      %pe{j} = scalar.expf<afn> %d{j} : f32
      %p{j} = scf.select %ok{j}, %pe{j}, %zero_f : f32
      %la{j} = scalar.addf {la}, %p{j} : f32
      %pv{j} = vector.splat %p{j} : vector<{DL}xf32>
      %aa{j} = vector.fmaf %pv{j}, %v{j}, {aa} : vector<{DL}xf32>""")
        la, aa = f"%la{j}", f"%aa{j}"
    t.append(f"""      scf.yield {mx}, {la}, {aa} : f32, f32, vector<{DL}xf32>
    }}""")
    if split:
        t.append(f"""    %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x32x{DL}xf32>
    vector.store %acc_final, %acc_view[%token, %head, %split, %lane, %c0] : vector<{DL}xf32>, view<[%tokens]x{QH}x{S}x32x{DL}xf32>
    %first = index.cmp eq, %lane, %c0 : index
    scf.if %first {{
      %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
      view.store %m_final, %ml_view[%token, %head, %split, %c0] : f32, view<[%tokens]x{QH}x{S}x2xf32>
      view.store %l_final, %ml_view[%token, %head, %split, %c1] : f32, view<[%tokens]x{QH}x{S}x2xf32>
    }}""")
    else:
        t.append(f"""    %one = scalar.constant 1.0 : f32
    %inv = scalar.divf %one, %l_final : f32
    %inv_v = vector.splat %inv : vector<{DL}xf32>
    %attended = vector.mulf %acc_final, %inv_v : vector<{DL}xf32>
    %gate_view = buffer.view %gate[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    %g = vector.load %gate_view[%token, %head, %lane, %c0] : view<[%tokens]x{QH}x32x{DL}xf32> -> vector<{DL}xf32>
    %sig = vector.logisticf<afn> %g : vector<{DL}xf32>
    %result = vector.mulf %attended, %sig : vector<{DL}xf32>
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    vector.store %result, %out_view[%token, %head, %lane, %c0] : vector<{DL}xf32>, view<[%tokens]x{QH}x32x{DL}xf32>""")
    t.append("  }\n  kernel.return\n}\n")
    return "\n".join(t)


def k_combine(geo, listed):
    QH, DL, S = geo.QH, geo.DL, SPLITS

    def grid(c):
        return (f"  %cqh = index.constant {QH} : index", c, "%cqh", "%c1", 32)
    t = [head("qsa_attend_combine", 1, grid, "%tokens_arg: index, %counts: buffer, %lists: buffer, %part_acc: buffer, "
              "%part_ml: buffer, %gate: buffer, %out: buffer", listed)]
    t.append(f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{common()}
  %cS = index.constant {S} : index
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %zero_v = vector.splat %zero_f : vector<{DL}xf32>
  %slot_id = kernel.workgroup.id<x> : index
  %slot = index.assume %slot_id [lt(%slot_id, %tokens)] : index
  %head_id = kernel.workgroup.id<y> : index
  %head = index.assume %head_id [range(%head_id, 0, {QH - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c1] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_list = index.min %n_i, %tokens : index
  %in_list = index.cmp ult, %slot, %n_list : index
  scf.if %in_list {{
    %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
    %tok32 = view.load %list_view[%c1, %slot] : view<3x[%tokens]xi32> -> i32
    %tok_b = scalar.assume %tok32 [range(%tok32, 0, {MAX_T - 1})] : i32
    %tok_i = index.cast %tok_b : i32 to index
    %token = index.assume %tok_i [lt(%tok_i, %tokens)] : index
    %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
    %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x32x{DL}xf32>
    %maximum = scf.for %s = [%c0 to %cS step %c1](%mx = %neg_big : f32) -> (f32) {{
      %bs = index.assume %s [range(%s, 0, {S - 1})] : index
      %ms = view.load %ml_view[%token, %head, %bs, %c0] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %next = scalar.maxnumf %mx, %ms : f32
      scf.yield %next : f32
    }}
    %den, %total = scf.for %s = [%c0 to %cS step %c1](%d = %zero_f : f32, %acc = %zero_v : vector<{DL}xf32>) -> (f32, vector<{DL}xf32>) {{
      %bs = index.assume %s [range(%s, 0, {S - 1})] : index
      %ms = view.load %ml_view[%token, %head, %bs, %c0] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %ls = view.load %ml_view[%token, %head, %bs, %c1] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %shift = scalar.subf %ms, %maximum : f32
      %w = scalar.expf<afn> %shift : f32
      %wl = scalar.mulf %w, %ls : f32
      %d_next = scalar.addf %d, %wl : f32
      %part = vector.load %acc_view[%token, %head, %bs, %lane, %c0] : view<[%tokens]x{QH}x{S}x32x{DL}xf32> -> vector<{DL}xf32>
      %w_v = vector.splat %w : vector<{DL}xf32>
      %acc_next = vector.fmaf %w_v, %part, %acc : vector<{DL}xf32>
      scf.yield %d_next, %acc_next : f32, vector<{DL}xf32>
    }}
    %one = scalar.constant 1.0 : f32
    %inv = scalar.divf %one, %den : f32
    %inv_v = vector.splat %inv : vector<{DL}xf32>
    %attended = vector.mulf %total, %inv_v : vector<{DL}xf32>
    %gate_view = buffer.view %gate[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    %g = vector.load %gate_view[%token, %head, %lane, %c0] : view<[%tokens]x{QH}x32x{DL}xf32> -> vector<{DL}xf32>
    %sig = vector.logisticf<afn> %g : vector<{DL}xf32>
    %result = vector.mulf %attended, %sig : vector<{DL}xf32>
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    vector.store %result, %out_view[%token, %head, %lane, %c0] : vector<{DL}xf32>, view<[%tokens]x{QH}x32x{DL}xf32>
  }}
  kernel.return
}}
""")
    return "\n".join(t)


GSEL = 256      # persistent workgroups (and scratch rows) of qsa_topk / qsa_union
CAPD = 64       # passes with at most this many sparse tokens score on a (token, chunk) grid (qsa_score_chunk), others in qsa_topk
CHB = 1024      # blocks per qsa_score_chunk workgroup (256 lanes x one 16-position page)


def ustride(geo):
    """i32 words per (sub)tile of the union list: [count, pad, (block, token mask) x (PACK TOPB + PACK)]."""
    return 2 + 2 * (PACK * geo.TOPB + PACK)


def map_code(ind="  "):
    """The page map of %row (gen_llm.py g_kv_offset's record layout): %map_view, view<[%blocks]xi32>."""
    return f"""{ind}%mrec_stride = index.constant 40 : offset
{ind}%mrow_b = index.assume %row [range(%row, 0, 2147483646)] : index
{ind}%mrec_off = index.scale %mrow_b, %mrec_stride : index, offset -> offset
{ind}%mrec = buffer.view %origins[%mrec_off] : buffer -> view<5xi64>
{ind}%map64 = view.load %mrec[4] : view<5xi64> -> i64
{ind}%map64_b = scalar.assume %map64 [range(%map64, 0, 9223372036854775807)] : i64
{ind}%map_origin = index.cast %map64_b : i64 to offset
{ind}%map_view = buffer.view %origins[%map_origin] : buffer -> view<[%blocks]xi32>"""


def score_page(geo, pg, ind):
    """Scores of the KP-blocks of page PG (16 positions: 16 / KP blocks) below %nv into %sc_view[%srow, b]: the pooled keys (last
    member's row, %ibase plane offset, %half_off + %pooled_at) against the queries in %qs. One map lookup per page."""
    ID, IH, KP = geo.ID, geo.IH, geo.KP
    NCH = ID // 8
    BPP = 16 // KP
    t = [f"""{ind}%pg_first = index.mul {pg}, %cbpp : index
{ind}%pg_live = index.cmp ult, %pg_first, %nv : index
{ind}scf.if %pg_live {{
{ind}  %pgb = index.assume {pg} [lt({pg}, %blocks)] : index
{ind}  %phys32 = view.load %map_view[%pgb] : view<[%blocks]xi32> -> i32
{ind}  %phys_b = scalar.assume %phys32 [range(%phys32, 0, 134217727)] : i32
{ind}  %phys = index.cast %phys_b : i32 to index
{ind}  %pslot0 = {"index.mul %phys, %c16" if COMPACT else "index.madd %phys, %c16, %ibase"} : index"""]
    for j in range(BPP):
        t.append(f"""{ind}  %bj{j}c = index.constant {j} : index
{ind}  %bj{j} = index.add %pg_first, %bj{j}c : index
{ind}  %bok{j} = index.cmp ult, %bj{j}, %nv : index
{ind}  scf.if %bok{j} {{
{ind}    %bb = index.assume %bj{j} [lt(%bj{j}, %nv)] : index
{ind}    %wc{j} = index.constant {j * KP + KP - 1} : index
{ind}    %ps = index.add %pslot0, %wc{j} : index
{ind}    %pbytes = {"func.call @qsa_cache_group(%index_base, %ps) : (offset, index) -> (offset)" if COMPACT else "index.scale %ps, %posb : index, offset -> offset"}
{ind}    %ko = {"func.call @qsa_pooled_key(%pbytes) : (offset) -> (offset)" if COMPACT else "index.add %pbytes, %key_at : offset"}
{ind}    %kv = buffer.view %arena[%ko] : buffer -> view<{NCH}x8xf16>""")
        for h in range(IH):
            t.append(f"{ind}    %acc{h}_0 = vector.splat %zero_f : vector<8xf32>")
        for c in range(NCH):
            t.append(f"""{ind}    %kh{c} = vector.load %kv[%c{c}_k, %c0] : view<{NCH}x8xf16> -> vector<8xf16>
{ind}    %kf{c} = vector.extf %kh{c} : vector<8xf16> to vector<8xf32>""")
            for h in range(IH):
                t.append(f"""{ind}    %qc{h}_{c} = vector.load %qs[%c{h}_h, %c{8 * c}_d] : view<{IH}x{ID}xf32> -> vector<8xf32>
{ind}    %acc{h}_{c + 1} = vector.fmaf %qc{h}_{c}, %kf{c}, %acc{h}_{c} : vector<8xf32>""")
        sc = "%zero_f"
        for h in range(IH):
            t.append(f"""{ind}    %dot{h} = vector.reduce<addf> %acc{h}_{NCH}, %zero_f : vector<8xf32>, f32
{ind}    %pos{h} = scalar.cmpf ogt, %dot{h}, %zero_f : f32
{ind}    %relu{h} = scf.select %pos{h}, %dot{h}, %zero_f : f32
{ind}    %wr{h} = scalar.mulf %relu{h}, %w_head : f32
{ind}    %sc{h} = scalar.addf {sc}, %wr{h} : f32""")
            sc = f"%sc{h}"
        t.append(f"""{ind}    %bits = scalar.bitcast {sc} : f32 to i32
{ind}    view.store %bits, %sc_view[%srow, %bb] : i32, view<{GSEL}x[%nb_max]xi32>
{ind}  }}""")
    t.append(f"{ind}}}")
    return "\n".join(t)


def score_consts(geo, ind="  "):
    ID, IH = geo.ID, geo.IH
    NCH = ID // 8
    return "\n".join([f"{ind}%c{c}_k = index.constant {c} : index" for c in range(NCH)] +
                     [f"{ind}%c{h}_h = index.constant {h} : index" for h in range(IH)] +
                     [f"{ind}%c{8 * c}_d = index.constant {8 * c} : index" for c in range(1, NCH)] + [
        f"{ind}%c0_d = index.constant 0 : index",
        f"{ind}%cbpp = index.constant {16 // geo.KP} : index",
        f"{ind}%cbpp1 = index.constant {16 // geo.KP - 1} : index",
        f"{ind}%true_c = scalar.constant true : i1",
        f"{ind}%w_head = scalar.constant {f(1.0 / math.sqrt(ID))} : f32"] + ([
        f"{ind}%index_base = func.call @qsa_cache_base(%iplane, %ihalf, %pool) : (index, index, index) -> (offset)"] if COMPACT else [
        f"{ind}%irow = index.constant {geo.IROW} : offset",
        f"{ind}%pooled_at = index.constant {2 * ID} : offset",
        f"{ind}%half_off = index.scale %ihalf, %irow : index, offset -> offset",
        f"{ind}%key_at = index.add %half_off, %pooled_at : offset",
        f"{ind}%posb = index.constant {geo.POS_BYTES} : offset",
        f"{ind}%ibase = index.mul %iplane, %pool : index"]) + [
        f"{ind}%ckp = index.constant {geo.KP} : index",
        f"{ind}%nb_ctx = index.div %context, %ckp : index",
        f"{ind}%nb_max = index.add %nb_ctx, %c1 : index"])


def token_of(word, ind="    "):
    """%token (and %row, %pos_b, %position, %nv) of list WORD's entry %slot (bounded)."""
    return f"""{ind}%tok32 = view.load %list_view[%c{word}, %slot] : view<3x[%tokens]xi32> -> i32
{ind}%tok_b = scalar.assume %tok32 [range(%tok32, 0, {MAX_T - 1})] : i32
{ind}%tok_i = index.cast %tok_b : i32 to index
{ind}%token = index.assume %tok_i [lt(%tok_i, %tokens)] : index
{ind}%row32 = view.load %info_view[%token, %c0] : view<[%tokens]x4xi32> -> i32
{ind}%pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
{ind}%row_b = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
{ind}%row = index.cast %row_b : i32 to index
{ind}%pos_b = scalar.assume %pos32 [range(%pos32, 0, {MAX_CTX - 1})] : i32
{ind}%position = index.cast %pos_b : i32 to index
{ind}%end = index.add %position, %c1 : index
{ind}%nv_v = index.div %end, %ckp : index
{ind}%nv = index.assume %nv_v [range(%nv_v, 0, {MAX_CTX // 4}), lt(%nv_v, %nb_max)] : index"""


def q_to_lds(geo, ind):
    """The prepared query of %token (qraw, normed + roped by qsa_qprep) into %qs: lane tid copies 8 floats."""
    IH, ID = geo.IH, geo.ID
    n = IH * ID // 8
    return f"""{ind}%qcopy = index.cmp ult, %tid, %cqv : index
{ind}scf.if %qcopy {{
{ind}  %qrow = index.div %tid, %cqr : index
{ind}  %qrow_b = index.assume %qrow [range(%qrow, 0, {IH - 1})] : index
{ind}  %qcol8 = index.rem %tid, %cqr : index
{ind}  %qcol = index.mul %qcol8, %c8 : index
{ind}  %qv = vector.load %qraw_view[%token, %qrow_b, %qcol] : view<[%tokens]x{IH}x{ID}xf32> -> vector<8xf32>
{ind}  vector.store %qv, %qs[%qrow_b, %qcol] : vector<8xf32>, view<{IH}x{ID}xf32>
{ind}}}"""


def k_qprep(geo, listed):
    """The sparse tokens' indexer queries normed per head (index_q_norm) and RoPE'd at their positions, in place in qraw."""
    IH, ID, IDL = geo.IH, geo.ID, geo.IDL

    def grid(c):
        return ("", c, "%c1", "%c1", 32 * IH)
    t = [head("qsa_qprep", 0, grid, "%tokens_arg: index, %counts: buffer, %lists: buffer, %info: buffer, %q_norm: buffer, %qraw: buffer"
              + (MR_ARGS if geo.MROPE else ""), listed)]
    t.append(f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{common()}
{rope_consts(geo)}
  %slot_id = kernel.workgroup.id<x> : index
  %slot = index.assume %slot_id [lt(%slot_id, %tokens)] : index
  %wave_id = kernel.subgroup.id : index
  %qh = index.assume %wave_id [range(%wave_id, 0, {IH - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c0] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_all = index.min %n_i, %tokens : index
  %in_list = index.cmp ult, %slot, %n_all : index
  scf.if %in_list {{
    %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
    %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
    %tok32 = view.load %list_view[%c0, %slot] : view<3x[%tokens]xi32> -> i32
    %tok_b = scalar.assume %tok32 [range(%tok32, 0, {MAX_T - 1})] : i32
    %tok_i = index.cast %tok_b : i32 to index
    %token = index.assume %tok_i [lt(%tok_i, %tokens)] : index
    %pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
    %pos_f = scalar.sitofp %pos32 : i32 to f32
    %qraw_view = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{IH}x{ID}xf32>
    %qn_view = buffer.view %q_norm[%zero] : buffer -> view<{ID}xf32>""")
    for j in range(IDL):
        t.append(f"""    %qd{j}c = index.constant {32 * j} : index
    %qd{j} = index.add %lane, %qd{j}c : index
    %qx{j} = view.load %qraw_view[%token, %qh, %qd{j}] : view<[%tokens]x{IH}x{ID}xf32> -> f32""")
    t.append("    %qq0 = scalar.mulf %qx0, %qx0 : f32")
    for j in range(1, IDL):
        t.append(f"    %qq{j} = scalar.fmaf %qx{j}, %qx{j}, %qq{j - 1} : f32")
    t.append(f"""    %qss = kernel.subgroup.reduce<addf> %qq{IDL - 1} : f32
    %q_dims = scalar.constant {float(ID)!r} : f32
    %q_eps = scalar.constant {geo.EPS!r} : f32
    %qmean = scalar.divf %qss, %q_dims : f32
    %qstable = scalar.addf %qmean, %q_eps : f32
    %qinv = scalar.rsqrtf %qstable : f32""")
    for j in range(IDL):
        t.append(f"""    %qw{j} = view.load %qn_view[%qd{j}] : view<{ID}xf32> -> f32
    %qn{j}a = scalar.mulf %qx{j}, %qinv : f32
    %qn{j} = scalar.mulf %qn{j}a, %qw{j} : f32""")
    if geo.MROPE:   # the token's own (t, h, w)
        mr, qpos = mrope_lane(geo, "%qm_tf", "%qm_hf", "%qm_wf", "    ", "ql_")
        t.append(f"""    %qm_pos_low = scalar.maxsi %pos32, %c0_i32 : i32
{mrope_thw("%token", "%qm_pos_low", "    ", "qm_")}
    %qm_tf = scalar.sitofp %qm_t32 : i32 to f32
    %qm_hf = scalar.sitofp %qm_h32 : i32 to f32
    %qm_wf = scalar.sitofp %qm_w32 : i32 to f32
{mr}""")
        t.append(rope_code(geo, qpos, "    ", "q"))
    else:
        t.append(rope_code(geo, "%pos_f", "    ", "q"))
    t.append(rotate(geo, "qn", "qr", "%qcos", "%qsin", "    "))
    for j in range(IDL):
        t.append(f"    view.store %qr{j}, %qraw_view[%token, %qh, %qd{j}] : f32, view<[%tokens]x{IH}x{ID}xf32>")
    t.append("  }\n  kernel.return\n}\n")
    return "\n".join(t)


def k_score_chunk(geo):
    """Small passes (at most CAPD sparse tokens: decode, verify): scores on a (list slot, chunk of CHB blocks) grid into scratch
    row = slot, so a few tokens still spread over the GPU. Passes with more tokens leave it to qsa_topk (same per-block
    arithmetic: the scores, hence the selections, are identical either way)."""
    IH, ID = geo.IH, geo.ID
    if CHUNK_LISTED:   # grid x = min(qsa_counts word 0 (every sparse token: the untiled ones are among them), CAPD); y as below
        hdr = f"""kernel.def export("qsa_score_chunk") @qsa_score_chunk(%count_buffer: buffer, %context_h: index) {{
  %origin_c = index.constant 0 : offset
  %counts_c = buffer.view %count_buffer[%origin_c] : buffer -> view<4xi32>
  %word = view.load %counts_c[0] : view<4xi32> -> i32
  %bounded = scalar.assume %word [range(%word, 0, {MAX_T})] : i32
  %count = index.cast %bounded : i32 to index
  %c1 = index.constant 1 : index
  %ccap_n = index.constant {CAPD} : index
  %ccap = index.min %count, %ccap_n : index
"""
    else:
        hdr = f"""kernel.def export("qsa_score_chunk") @qsa_score_chunk(%context_h: index) {{
  %c1 = index.constant 1 : index
  %ccap = index.constant {CAPD} : index
"""
    return hdr + f"""  %cchb = index.constant {CHB * geo.KP} : index
  %cchb1 = index.constant {CHB * geo.KP - 1} : index
  %c256 = index.constant 256 : index
  %ch_a = index.add %context_h, %cchb1 : index
  %chunks = index.div %ch_a, %cchb : index
  kernel.launch.config workgroups(%ccap, %chunks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, %counts: buffer, %lists: buffer,
          %qraw: buffer, %info: buffer, %origins: buffer, %arena: buffer, %scores: buffer) {{
{common()}
{bounds()}
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %cqv = index.constant {IH * ID // 8} : index
  %cqr = index.constant {ID // 8} : index
  %zero_f = scalar.constant 0.0 : f32
{score_consts(geo)}
  %slot_id = kernel.workgroup.id<x> : index
  %slot = index.assume %slot_id [range(%slot_id, 0, {CAPD - 1}), lt(%slot_id, %tokens)] : index
  %chunk = kernel.workgroup.id<y> : index
  %tid_id = kernel.workitem.id<x> : index
  %tid = index.assume %tid_id [range(%tid_id, 0, 255)] : index
{untiled_counts()}
  %ccap = index.constant {CAPD} : index
  %small = index.cmp ule, %n_all, %ccap : index
  %in_list = index.cmp ult, %slot, %n_all : index
  %go = scalar.andi %small, %in_list : i1
  %lds_bytes = index.constant {IH * ID * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %qs = buffer.view %lds[%zero] : buffer -> view<{IH}x{ID}xf32>
  %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %qraw_view = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{IH}x{ID}xf32>
  %sc_view = buffer.view %scores[%zero] : buffer -> view<{GSEL}x[%nb_max]xi32>
  %srow = index.assume %slot [range(%slot, 0, {CAPD - 1})] : index
  scf.if %go {{
{token_un()}
{q_to_lds(geo, "    ")}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %go {{
{token_un()}
{map_code("    ")}
    %cpg = index.constant {CHB // (16 // geo.KP)} : index
    %pg = index.madd %chunk, %cpg, %tid : index
{score_page(geo, "%pg", "    ")}
  }}
  kernel.return
}}
"""


def k_topk(geo, listed):
    """Per sparse token (persistent: workgroup g takes list slots g, g + G, ...): in large passes the scores of every visible
    block (pages strided over the lanes) into scratch row g, else the row qsa_score_chunk wrote (row = slot); then the
    TOPB-th largest score bits T by a 4 x 8-bit radix select (coalesced passes over the row) and the selected block
    indices in ascending order (rounds of 256 blocks, wave prefix scans): scores > T, and the earliest blocks equal to T."""
    IH, ID, TOPB = geo.IH, geo.ID, geo.TOPB

    def grid(c):
        return (f"  %cg = index.constant {GSEL} : index\n  %gw = index.min {c}, %cg : index", "%gw", "%c1", "%c1", 256)
    t = [head("qsa_topk", 0, grid, "%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, "
              "%counts: buffer, %lists: buffer, %qraw: buffer, %info: buffer, %origins: buffer, %arena: buffer, %scores: buffer, "
              "%sel: buffer", listed)]
    t.append(f"""{common()}
{bounds()}
  %c8 = index.constant 8 : index
  %c31 = index.constant 31 : index
  %c32 = index.constant 32 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %cqv = index.constant {IH * ID // 8} : index
  %cqr = index.constant {ID // 8} : index
  %cgsel = index.constant {GSEL} : index
  %ccap = index.constant {CAPD} : index
  %c255_i32 = scalar.constant 255 : i32
  %topb_i32 = scalar.constant {TOPB} : i32
  %zero_f = scalar.constant 0.0 : f32
{score_consts(geo)}
  %wg_id = kernel.workgroup.id<x> : index
  %wg = index.assume %wg_id [range(%wg_id, 0, {GSEL - 1})] : index
  %tid_id = kernel.workitem.id<x> : index
  %tid = index.assume %tid_id [range(%tid_id, 0, 255)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
{untiled_counts()}
  %small = index.cmp ule, %n_all, %ccap : index
  %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %qraw_view = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{IH}x{ID}xf32>
  %sel_view = buffer.view %sel[%zero] : buffer -> view<[%tokens]x{TOPB}xi32>
  %sc_view = buffer.view %scores[%zero] : buffer -> view<{GSEL}x[%nb_max]xi32>
  // LDS: q [IH x ID] f32 | histogram [256] | control [8] | lane bin sums [32] | wave totals [2 x 8]
  %lds_bytes = index.constant {IH * ID * 4 + 1024 + 32 + 128 + 64} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %qs = buffer.view %lds[%zero] : buffer -> view<{IH}x{ID}xf32>
  %hist_off = index.constant {IH * ID * 4} : offset
  %hist = buffer.view %lds[%hist_off] : buffer -> view<256xi32>
  %ctl_off = index.constant {IH * ID * 4 + 1024} : offset
  %ctl = buffer.view %lds[%ctl_off] : buffer -> view<8xi32>
  %cnt_off = index.constant {IH * ID * 4 + 1024 + 32} : offset
  %cnt = buffer.view %lds[%cnt_off] : buffer -> view<32xi32>
  %wt_off = index.constant {IH * ID * 4 + 1024 + 32 + 128} : offset
  %wtot = buffer.view %lds[%wt_off] : buffer -> view<2x8xi32>
  %first_lane = index.cmp eq, %tid, %c0 : index
  %fused = scalar.xori %small, %true_c : i1
  scf.for %slot_v = [%wg to %n_all step %cgsel] {{
    %slot = index.assume %slot_v [lt(%slot_v, %tokens)] : index
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{token_un()}
    %srow_v = scf.select %small, %slot, %wg : index
    %srow = index.assume %srow_v [range(%srow_v, 0, {GSEL - 1})] : index
    scf.if %fused {{
{q_to_lds(geo, "      ")}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.if %fused {{
{map_code("      ")}
      %np_a = index.add %nv, %cbpp1 : index
      %np = index.div %np_a, %cbpp : index
      scf.for %pg = [%tid to %np step %c256] {{
{score_page(geo, "%pg", "        ")}
      }}
    }}
    scf.if %first_lane {{
      view.store %c0_i32, %ctl[%c0] : i32, view<8xi32>
      view.store %c0_i32, %ctl[%c1] : i32, view<8xi32>
      view.store %topb_i32, %ctl[%c2] : i32, view<8xi32>
    }}""")
    for shift in (24, 16, 8, 0):
        t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    view.store %c0_i32, %hist[%tid] : i32, view<256xi32>
    %pf{shift} = view.load %ctl[%c0] : view<8xi32> -> i32
    %mk{shift} = view.load %ctl[%c1] : view<8xi32> -> i32
    %kr{shift} = view.load %ctl[%c2] : view<8xi32> -> i32
    %sh{shift} = scalar.constant {shift} : i32
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.for %b = [%tid to %nv step %c256] {{
      %bb = index.assume %b [lt(%b, %nv)] : index
      %v = view.load %sc_view[%srow, %bb] : view<{GSEL}x[%nb_max]xi32> -> i32
      %vm = scalar.andi %v, %mk{shift} : i32
      %match = scalar.cmpi eq, %vm, %pf{shift} : i32
      scf.if %match {{
        %vs = scalar.shrui %v, %sh{shift} : i32
        %dg = scalar.andi %vs, %c255_i32 : i32
        %dgi = index.cast %dg : i32 to index
        %dgb = index.assume %dgi [range(%dgi, 0, 255)] : index
        %old = view.atomic.rmw<addi> %c1_i32, %hist[%dgb] {{ordering = relaxed, scope = workgroup}} : i32, view<256xi32> -> i32
      }}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %w0_{shift} = index.cmp eq, %wave, %c0 : index
    scf.if %w0_{shift} {{
      %lb = index.mul %lane, %c8 : index
      %own = scf.for %i = [%c0 to %c8 step %c1](%a = %c0_i32 : i32) -> (i32) {{
        %bin_v = index.add %lb, %i : index
        %bin = index.assume %bin_v [range(%bin_v, 0, 255)] : index
        %h = view.load %hist[%bin] : view<256xi32> -> i32
        %a2 = scalar.addi %a, %h : i32
        scf.yield %a2 : i32
      }}
      %upto = kernel.subgroup.scan<addi> %own {{mode = inclusive, direction = reverse}} : i32
      %above = scalar.subi %upto, %own : i32
      %lo_ok = scalar.cmpi slt, %above, %kr{shift} : i32
      %hi_ok = scalar.cmpi sge, %upto, %kr{shift} : i32
      %mine = scalar.andi %lo_ok, %hi_ok : i1
      scf.if %mine {{
        %c7 = index.constant 7 : index
        %fd, %fc, %ff = scf.for %i = [%c0 to %c8 step %c1](%d = %c0_i32 : i32, %cum = %above : i32, %found = %c0_i32 : i32) -> (i32, i32, i32) {{
          %bi = index.sub %c7, %i : index
          %bin_v = index.add %lb, %bi : index
          %bin = index.assume %bin_v [range(%bin_v, 0, 255)] : index
          %h = view.load %hist[%bin] : view<256xi32> -> i32
          %cum2 = scalar.addi %cum, %h : i32
          %reach = scalar.cmpi sge, %cum2, %kr{shift} : i32
          %not_yet = scalar.cmpi eq, %found, %c0_i32 : i32
          %take = scalar.andi %reach, %not_yet : i1
          %bin32 = index.cast %bin : index to i32
          %d2 = scf.select %take, %bin32, %d : i32
          %cumk = scf.select %take, %cum, %cum2 : i32
          %cum3 = scf.select %not_yet, %cumk, %cum : i32
          %f2 = scf.select %take, %c1_i32, %found : i32
          scf.yield %d2, %cum3, %f2 : i32, i32, i32
        }}
        %dsh = scalar.shli %fd, %sh{shift} : i32
        %npf = scalar.ori %pf{shift}, %dsh : i32
        %msh = scalar.shli %c255_i32, %sh{shift} : i32
        %nmk = scalar.ori %mk{shift}, %msh : i32
        %nkr = scalar.subi %kr{shift}, %fc : i32
        view.store %npf, %ctl[%c0] : i32, view<8xi32>
        view.store %nmk, %ctl[%c1] : i32, view<8xi32>
        view.store %nkr, %ctl[%c2] : i32, view<8xi32>
      }}
    }}""")
    t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %thr = view.load %ctl[%c0] : view<8xi32> -> i32
    %keq = view.load %ctl[%c2] : view<8xi32> -> i32
    %rounds_a = index.add %nv, %c255 : index
    %rounds = index.div %rounds_a, %c256 : index
    %gb_f, %eb_f = scf.for %r = [%c0 to %rounds step %c1](%gb = %c0_i32 : i32, %eb = %c0_i32 : i32) -> (i32, i32) {{
      %b_v = index.madd %r, %c256, %tid : index
      %inb = index.cmp ult, %b_v, %nv : index
      %b_c = scf.select %inb, %b_v, %c0 : index
      %bb = index.assume %b_c [lt(%b_c, %nb_max)] : index
      %v = view.load %sc_view[%srow, %bb] : view<{GSEL}x[%nb_max]xi32> -> i32
      %gt0 = scalar.cmpi ugt, %v, %thr : i32
      %eq0 = scalar.cmpi eq, %v, %thr : i32
      %gt = scalar.andi %gt0, %inb : i1
      %eq = scalar.andi %eq0, %inb : i1
      %gi = scf.select %gt, %c1_i32, %c0_i32 : i32
      %ei = scf.select %eq, %c1_i32, %c0_i32 : i32
      %gs = kernel.subgroup.scan<addi> %gi {{mode = exclusive, direction = forward}} : i32
      %es = kernel.subgroup.scan<addi> %ei {{mode = exclusive, direction = forward}} : i32
      %gw = kernel.subgroup.reduce<addi> %gi : i32
      %ew = kernel.subgroup.reduce<addi> %ei : i32
      %lane0 = index.cmp eq, %lane, %c0 : index
      scf.if %lane0 {{
        view.store %gw, %wtot[%c0, %wave] : i32, view<2x8xi32>
        view.store %ew, %wtot[%c1, %wave] : i32, view<2x8xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %gp, %ep, %gt_all, %et_all = scf.for %j = [%c0 to %c8 step %c1](%g = %c0_i32 : i32, %e = %c0_i32 : i32, %ga = %c0_i32 : i32, %ea = %c0_i32 : i32) -> (i32, i32, i32, i32) {{
        %jb = index.assume %j [range(%j, 0, 7)] : index
        %gj = view.load %wtot[%c0, %jb] : view<2x8xi32> -> i32
        %ej = view.load %wtot[%c1, %jb] : view<2x8xi32> -> i32
        %below = index.cmp ult, %j, %wave : index
        %gadd = scf.select %below, %gj, %c0_i32 : i32
        %eadd = scf.select %below, %ej, %c0_i32 : i32
        %g2 = scalar.addi %g, %gadd : i32
        %e2 = scalar.addi %e, %eadd : i32
        %ga2 = scalar.addi %ga, %gj : i32
        %ea2 = scalar.addi %ea, %ej : i32
        scf.yield %g2, %e2, %ga2, %ea2 : i32, i32, i32, i32
      }}
      %g_w = scalar.addi %gb, %gp : i32
      %g_before = scalar.addi %g_w, %gs : i32
      %e_w = scalar.addi %eb, %ep : i32
      %e_before = scalar.addi %e_w, %es : i32
      %eq_keep = scalar.cmpi slt, %e_before, %keq : i32
      %eqk = scalar.andi %eq, %eq_keep : i1
      %take = scalar.ori %gt, %eqk : i1
      %e_cap = scalar.minsi %e_before, %keq : i32
      %at32 = scalar.addi %g_before, %e_cap : i32
      scf.if %take {{
        %at_b = scalar.assume %at32 [range(%at32, 0, {TOPB - 1})] : i32
        %at = index.cast %at_b : i32 to index
        %b32 = index.cast %bb : index to i32
        view.store %b32, %sel_view[%token, %at] : i32, view<[%tokens]x{TOPB}xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %gb2 = scalar.addi %gb, %gt_all : i32
      %eb2 = scalar.addi %eb, %et_all : i32
      scf.yield %gb2, %eb2 : i32, i32
    }}
  }}
  kernel.return
}}
""")
    return "\n".join(t)


STNW = 4        # waves of qsa_select_tiles (64 blocks x 16 tokens per round)


def token_un(ind="    "):
    """%token (and %row, %position, %nv) of untiled sparse entry %slot: list 1 (split) entries, then list 2 (whole)."""
    return f"""{ind}%un_first = index.cmp ult, %slot, %n_one : index
{ind}%un_w = scf.select %un_first, %c1, %c2 : index
{ind}%un_s2 = index.sub %slot, %n_one : index
{ind}%un_i_v = scf.select %un_first, %slot, %un_s2 : index
{ind}%un_i = index.assume %un_i_v [lt(%un_i_v, %tokens)] : index
{ind}%un_wb = index.assume %un_w [range(%un_w, 1, 2)] : index
""" + token_of(0, ind).replace("%list_view[%c0, %slot]", "%list_view[%un_wb, %un_i]")


def untiled_counts(ind="  "):
    """%n_all: the pass's untiled sparse tokens (split + whole lists: every sparse token outside qsa_plan's 16-token tiles);
    %n_one: those of the split list (slots below it)."""
    return f"""{ind}%counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
{ind}%n1_32 = view.load %counts_view[%c1] : view<4xi32> -> i32
{ind}%n2_32 = view.load %counts_view[%c2] : view<4xi32> -> i32
{ind}%n1_b = scalar.assume %n1_32 [range(%n1_32, 0, {MAX_T})] : i32
{ind}%n2_b = scalar.assume %n2_32 [range(%n2_32, 0, {MAX_T})] : i32
{ind}%n1_i = index.cast %n1_b : i32 to index
{ind}%n2_i = index.cast %n2_b : i32 to index
{ind}%n12 = index.add %n1_i, %n2_i : index
{ind}%n_all = index.min %n12, %tokens : index
{ind}%n_one = index.min %n1_i, %n_all : index"""


def k_select_tiles(geo, arch, listed, split=False):
    """Per listed 16-token tile (qsa_plan's tiles; one workgroup each): the TOPB selected blocks of each of its tokens,
    scored on WMMA: per round of 64 blocks, wave w stages the pooled keys of blocks 16 w .. 16 w + 15 in LDS and
    multiplies them (lhs, 16 blocks x 16 dims) with the 16 tokens' queries of each indexer head (rhs: F16 of qsa_qprep's
    F32 query), ReLU, x 1/sqrt(ID), the heads summed in order. Selection as qsa_topk (the TOPB-th largest score bits by a
    4 x 8-bit radix select, then scores above it and the earliest blocks equal to it, ascending), the scores recomputed in
    each of the 5 passes instead of stored. ARCH rdna3: the gfx11 kernel; rdna4: its gfx12 twin (_rdna4, target(@rdna4)).
    SPLIT (choice qsa.select.split, rdna4): qsa_score_tiles_split_rdna4 instead, the scoring alone: workgroup (x, y) scores
    tile %tile_begin + x's 16 tokens against the blocks of position shard y (SPLIT_SHARD positions) and stores the score bits
    in row 16 x + token of %scratch ([16 %tile_count][context / KP] i32); qsa_select_scored_tiles_rdna4 selects from them."""
    IH, ID, TOPB, KP = geo.IH, geo.ID, geo.TOPB, geo.KP
    r4 = arch == "rdna4"
    VW = 8 if r4 else 16
    KS = ID // 16
    KPAD = ID + 8
    NW = STNW
    R = 16 * NW                                    # blocks per round
    QW = IH * ID                                   # query width (f16 per token in LDS)
    off_q, off_k = 0, 16 * QW * 2
    off_s = off_k + R * KPAD * 2
    off_h = off_s + R * 16 * 4
    off_c = off_h + 16 * 256 * 4
    off_n = off_c + 16 * 4 * 4
    off_b = off_n + 8 * 16 * 2 * 4
    lds = off_b + 16 * 2 * 4
    name = "qsa_select_tiles"

    def grid(c):
        return ("", c, "%c1", "%c1", 32 * NW)
    t = [head(name, 3, grid, "%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, "
              "%counts: buffer, %tiles: buffer, %qraw: buffer, %info: buffer, %origins: buffer, %arena: buffer, %sel: buffer", listed)]
    if r4:
        n = name if listed else name + "_kt"
        t[0] = t[0].replace(f'kernel.def export("{n}") @{n}(', f'kernel.def target(@rdna4) export("{n}_rdna4") @{n}_rdna4(')
    if split:
        shard = SPLIT_SHARD if r4 else SPLIT_SHARD11
        assert listed and 32 * NW == 128 and R == 64 and shard % (R * KP) == 0
        sn = "qsa_score_tiles_split_rdna4" if r4 else "qsa_score_tiles_split"
        t[0] = (f"""kernel.def {"target(@rdna4) " if r4 else ""}export("{sn}") @{sn}(%tile_count: index, %context: index) {{
  %one = index.constant 1 : index
  %threads = index.constant {32 * NW} : index
  %shard_tokens = index.constant {shard} : index
  %bias = index.constant {shard - 1} : index
  %padded = index.add %context, %bias : index
  %shards = index.div %padded, %shard_tokens : index
  kernel.launch.config workgroups(%tile_count, %shards, %one) workgroup_size(%threads, %one, %one) : index
}} launch(""" + t[0].split("launch(", 1)[1].replace("%sel: buffer)", "%scratch: buffer, %tile_begin: index, %tile_count: index)"))
    t.append(f"""{common()}
{bounds()}
  %c8 = index.constant 8 : index
  %c32 = index.constant 32 : index
  %c64 = index.constant 64 : index
  %c128 = index.constant 128 : index
  %c255_i32 = scalar.constant 255 : i32
  %topb_i32 = scalar.constant {TOPB} : i32
  %zero_f = scalar.constant 0.0 : f32
{score_consts(geo)}
  %cround = index.constant {R} : index
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %whead_v = vector.splat %w_head : vector<8xf32>
  %zero_h8 = vector.splatf 0.0 : vector<8xf16>
  %wg_id = kernel.workgroup.id<x> : index
  %tid_id = kernel.workitem.id<x> : index
  %tid = index.assume %tid_id [range(%tid_id, 0, {32 * NW - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {NW - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %lane_col = index.rem %lane, %c16 : index
  %lane_half = index.div %lane, %c16 : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c3] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T // 16})] : i32
  %n_tiles = index.cast %n_b : i32 to index
  %nt_all = index.div %tokens, %c16 : index
  %n_lim = index.min %n_tiles, %nt_all : index
  %live = index.cmp ult, %wg_id, %n_lim : index
  %tiles_view = buffer.view %tiles[%zero] : buffer -> view<[%tokens]xi32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %qraw_view = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{QW}xf32>
  %sel_view = buffer.view %sel[%zero] : buffer -> view<[%tokens]x{TOPB}xi32>
  // LDS: queries F16 [16 tokens][{QW}] | staged keys F16 [{R}][{KPAD}] | scores [{R} blocks][16 tokens] | histograms [16][256]
  // | per token (prefix, mask, remaining k, visible blocks) | compaction counts [8 chunks][16][2] | running bases [16][2]
  %lds_bytes = index.constant {lds} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %q16 = buffer.view %lds[%zero] : buffer -> view<16x{QW}xf16>
  %k_off = index.constant {off_k} : offset
  %kst = buffer.view %lds[%k_off] : buffer -> view<{R}x{KPAD}xf16>
  %s_off = index.constant {off_s} : offset
  %sv = buffer.view %lds[%s_off] : buffer -> view<{R}x16xf32>
  %svi = buffer.view %lds[%s_off] : buffer -> view<{R}x16xi32>
  %h_off = index.constant {off_h} : offset
  %hist = buffer.view %lds[%h_off] : buffer -> view<16x256xi32>
  %c_off = index.constant {off_c} : offset
  %ctl = buffer.view %lds[%c_off] : buffer -> view<16x4xi32>
  %n_off = index.constant {off_n} : offset
  %cnt = buffer.view %lds[%n_off] : buffer -> view<8x16x2xi32>
  %b_off = index.constant {off_b} : offset
  %base = buffer.view %lds[%b_off] : buffer -> view<16x2xi32>
  scf.if %live {{
    %s = index.assume %wg_id [lt(%wg_id, %nt_all)] : index
    %es_v = index.add %s, %c1 : index
    %es = index.assume %es_v [lt(%es_v, %tokens)] : index
    %first32 = view.load %tiles_view[%es] : view<[%tokens]xi32> -> i32
    %first_b = scalar.assume %first32 [range(%first32, 0, {MAX_T - 16})] : i32
    %first_i = index.cast %first_b : i32 to index
    %first = index.assume %first_i [lt(%first_i, %tokens)] : index
    %row32 = view.load %info_view[%first, %c0] : view<[%tokens]x4xi32> -> i32
    %pos32 = view.load %info_view[%first, %c1] : view<[%tokens]x4xi32> -> i32
    %row_b = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_b : i32 to index
    %pos_b = scalar.assume %pos32 [range(%pos32, 0, {MAX_CTX - 16})] : i32
    %pos0 = index.cast %pos_b : i32 to index
{map_code("    ")}
    %pend = index.add %pos0, %c16 : index
    %nvmax_v = index.div %pend, %ckp : index
    %nvmax = index.assume %nvmax_v [range(%nvmax_v, 0, {MAX_CTX // KP}), lt(%nvmax_v, %nb_max)] : index
    %rounds_a = index.add %nvmax, %c{R - 1}_r : index
    %rounds = index.div %rounds_a, %cround : index
    // the 16 queries as F16 (lane: 8 floats per step)
    scf.for %qi = [%c0 to %c{16 * QW // 8 // (32 * NW)}_q step %c1] {{
      %qe_v = index.madd %qi, %c{32 * NW}_l, %tid : index
      %qe = index.assume %qe_v [range(%qe_v, 0, {16 * QW // 8 - 1})] : index
      %qt = index.div %qe, %c{QW // 8}_w : index
      %qd8 = index.rem %qe, %c{QW // 8}_w : index
      %qd = index.mul %qd8, %c8 : index
      %qtok_v = index.add %first, %qt : index
      %qtok = index.assume %qtok_v [lt(%qtok_v, %tokens)] : index
      %qf32 = vector.load %qraw_view[%qtok, %qd] : view<[%tokens]x{QW}xf32> -> vector<8xf32>
      %qf16 = vector.fptrunc %qf32 : vector<8xf32> to vector<8xf16>
      vector.store %qf16, %q16[%qt, %qd] : vector<8xf16>, view<16x{QW}xf16>
    }}
    %hz = vector.splat %c0_i32 : vector<8xi32>
    scf.for %hi = [%c0 to %c4 step %c1] {{
      %he_v = index.madd %hi, %c{32 * NW}_l, %tid : index
      %he = index.assume %he_v [range(%he_v, 0, 511)] : index
      %hr = index.div %he, %c32 : index
      %hc8 = index.rem %he, %c32 : index
      %hc = index.mul %hc8, %c8 : index
      vector.store %hz, %hist[%hr, %hc] : vector<8xi32>, view<16x256xi32>
    }}
    %ctl_lane = index.cmp ult, %tid, %c16 : index
    scf.if %ctl_lane {{
      %tt = index.assume %tid [range(%tid, 0, 15)] : index
      %tp = index.add %pos0, %tt : index
      %tp1 = index.add %tp, %c1 : index
      %tnv = index.div %tp1, %ckp : index
      %tnv32 = index.cast %tnv : index to i32
      view.store %c0_i32, %ctl[%tt, %c0] : i32, view<16x4xi32>
      view.store %c0_i32, %ctl[%tt, %c1] : i32, view<16x4xi32>
      view.store %topb_i32, %ctl[%tt, %c2] : i32, view<16x4xi32>
      view.store %tnv32, %ctl[%tt, %c3] : i32, view<16x4xi32>
      view.store %c0_i32, %base[%tt, %c0] : i32, view<16x2xi32>
      view.store %c0_i32, %base[%tt, %c1] : i32, view<16x2xi32>
    }}
    %my_row0 = index.mul %wave, %c16 : index
    %srow = index.div %lane, %c2 : index
    %shalf = index.rem %lane, %c2 : index
    %scol = index.mul %shalf, %c{ID // 2}_k2 : index
    %krow_v = index.add %my_row0, %srow : index
    %krow = index.assume %krow_v [range(%krow_v, 0, {R - 1})] : index
    %scol_bytes_i = index.mul %shalf, %c{ID}_kb : index
    %scol_bytes = index.scale %scol_bytes_i, %c1_o : index, offset -> offset""")
    if r4:
        t.append("""    %lane_h8_v = index.mul %lane_half, %c8 : index
    %lane_h8 = index.assume %lane_h8_v [range(%lane_h8_v, 0, 8)] : index""")

    def score_round(p):
        """Stage round %r's keys, multiply, store the scores in %sv (between two barriers)."""
        g = [f"""      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %b{p}_v = index.madd %r, %cround, %krow : index
      %bin{p} = index.cmp ult, %b{p}_v, %nvmax : index
      scf.if %bin{p} {{
        %b{p} = index.assume %b{p}_v [lt(%b{p}_v, %nvmax)] : index
        %pl{p}_a = index.mul %b{p}, %ckp : index
        %pl{p} = index.add %pl{p}_a, %c{KP - 1}_m : index
        %pg{p}_v = index.div %pl{p}, %c16 : index
        %pg{p} = index.assume %pg{p}_v [lt(%pg{p}_v, %blocks)] : index
        %wi{p} = index.rem %pl{p}, %c16 : index
        %ph{p}_32 = view.load %map_view[%pg{p}] : view<[%blocks]xi32> -> i32
        %ph{p}_b = scalar.assume %ph{p}_32 [range(%ph{p}_32, 0, 134217727)] : i32
        %ph{p} = index.cast %ph{p}_b : i32 to index
        %ps{p}_a = {"index.mul %ph" + str(p) + ", %c16" if COMPACT else "index.madd %ph" + str(p) + ", %c16, %ibase"} : index
        %ps{p} = index.add %ps{p}_a, %wi{p} : index
        %pb{p} = {"func.call @qsa_cache_group(%index_base, %ps" + str(p) + ") : (offset, index) -> (offset)" if COMPACT else "index.scale %ps" + str(p) + ", %posb : index, offset -> offset"}
        %ko{p}_a = {"func.call @qsa_pooled_key(%pb" + str(p) + ") : (offset) -> (offset)" if COMPACT else "index.add %pb" + str(p) + ", %key_at : offset"}
        %ko{p} = index.add %ko{p}_a, %scol_bytes : offset
        %kv{p} = buffer.view %arena[%ko{p}] : buffer -> view<{ID // 16}x8xf16>"""]
        for j in range(ID // 16):
            g.append(f"""        %kh{p}_{j} = vector.load %kv{p}[%c{j}_k, %c0] : view<{ID // 16}x8xf16> -> vector<8xf16>
        %kc{p}_{j} = index.add %scol, %c{8 * j}_d : index
        vector.store %kh{p}_{j}, %kst[%krow, %kc{p}_{j}] : vector<8xf16>, view<{R}x{KPAD}xf16>""")
        g.append(f"      }} else {{")
        for j in range(ID // 16):
            g.append(f"""        %kz{p}_{j} = index.add %scol, %c{8 * j}_d : index
        vector.store %zero_h8, %kst[%krow, %kz{p}_{j}] : vector<8xf16>, view<{R}x{KPAD}xf16>""")
        g.append(f"""      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")
        for h in range(IH):
            g.append(f"      %a{p}_{h}_0 = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>")
        for kk in range(KS):
            g.append(f"""      %kl{p}_{kk} = vector.fragment.load<lhs> %kst[%my_row0, %c{16 * kk}_d] shape [%c16, %c16] : view<{R}x{KPAD}xf16> -> vector<{VW}xf16>""")
            for h in range(IH):
                col = f"%c{h * ID + 16 * kk}_q"
                if r4:
                    g.append(f"""      %qc{p}_{h}_{kk} = index.add {col}, %lane_h8 : index
      %qv{p}_{h}_{kk} = vector.load %q16[%lane_col, %qc{p}_{h}_{kk}] : view<16x{QW}xf16> -> vector<8xf16>""")
                else:
                    g.append(f"""      %qv{p}_{h}_{kk} = vector.load %q16[%lane_col, {col}] : view<16x{QW}xf16> -> vector<16xf16>""")
                g.append(f"""      %qf{p}_{h}_{kk} = vector.fragment<rhs> %qv{p}_{h}_{kk} shape [%c16, %c16] : vector<{VW}xf16>
      %a{p}_{h}_{kk + 1} = vector.mma %kl{p}_{kk}, %qf{p}_{h}_{kk}, %a{p}_{h}_{kk} : vector<{VW}xf16>, vector<{VW}xf16>, vector<8xf32>""")
        tot = "%zero8"
        for h in range(IH):
            g.append(f"""      %pz{p}_{h} = vector.cmpf ogt, %a{p}_{h}_{KS}, %zero8 : vector<8xf32> -> vector<8xi1>
      %rl{p}_{h} = vector.select %pz{p}_{h}, %a{p}_{h}_{KS}, %zero8 : vector<8xf32>
      %wr{p}_{h} = vector.mulf %rl{p}_{h}, %whead_v : vector<8xf32>
      %tt{p}_{h} = vector.addf {tot}, %wr{p}_{h} : vector<8xf32>""")
            tot = f"%tt{p}_{h}"
        g.append(f"""      vector.fragment.store<result> {tot}, %sv[%my_row0, %c0] shape [%c16, %c16] : vector<8xf32>, view<{R}x16xf32>
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")
        return "\n".join(g)

    consts = [f"%c{R - 1}_r = index.constant {R - 1} : index", f"%c{16 * QW // 8 // (32 * NW)}_q = index.constant {16 * QW // 8 // (32 * NW)} : index",
              f"%c{32 * NW}_l = index.constant {32 * NW} : index", f"%c{QW // 8}_w = index.constant {QW // 8} : index",
              f"%c{ID // 2}_k2 = index.constant {ID // 2} : index", f"%c{ID}_kb = index.constant {ID} : index",
              "%c1_o = index.constant 1 : offset", f"%c{KP - 1}_m = index.constant {KP - 1} : index"]
    consts += [f"%c{c}_q = index.constant {c} : index" for c in sorted({h * ID + 16 * kk for h in range(IH) for kk in range(KS)})]
    consts += [f"%c{c}_d = index.constant {c} : index" for c in sorted({16 * kk for kk in range(KS)} | {8 * j for j in range(ID // 16)}) if c % 8 == 0 and c >= 8 * (ID // 8)]
    t[1] = t[1].replace("  %cround = index.constant", "".join(f"  {c}\n" for c in consts) + "  %cround = index.constant", 1)
    if split:
        return split_scores(t, score_round, R, NW, TOPB, KP, lds, off_h, shard)
    # the radix passes
    for p, shift in enumerate((24, 16, 8, 0)):
        t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %sh{p} = scalar.constant {shift} : i32
    scf.for %r = [%c0 to %rounds step %c1] {{
{score_round(p)}
      %hrr = index.div %tid, %c2 : index
      %hrb = index.assume %hrr [range(%hrr, 0, {R - 1})] : index
      %hc0 = index.mul %shalf, %c8 : index
      %hblk = index.madd %r, %cround, %hrb : index
      %hv{p} = vector.load %svi[%hrb, %hc0] : view<{R}x16xi32> -> vector<8xi32>""")
        for j in range(8):
            t.append(f"""      %hv{p}_{j} = vector.extract %hv{p}[%c{j}_k] : vector<8xi32> -> i32
      %ht{p}_{j}_v = index.add %hc0, %c{j}_k : index
      %ht{p}_{j} = index.assume %ht{p}_{j}_v [range(%ht{p}_{j}_v, 0, 15)] : index
      %hpf{p}_{j} = view.load %ctl[%ht{p}_{j}, %c0] : view<16x4xi32> -> i32
      %hmk{p}_{j} = view.load %ctl[%ht{p}_{j}, %c1] : view<16x4xi32> -> i32
      %hnv{p}_{j} = view.load %ctl[%ht{p}_{j}, %c3] : view<16x4xi32> -> i32
      %hnvi{p}_{j} = index.cast %hnv{p}_{j} : i32 to index
      %hok{p}_{j} = index.cmp ult, %hblk, %hnvi{p}_{j} : index
      %hm{p}_{j} = scalar.andi %hv{p}_{j}, %hmk{p}_{j} : i32
      %heq{p}_{j} = scalar.cmpi eq, %hm{p}_{j}, %hpf{p}_{j} : i32
      %hgo{p}_{j} = scalar.andi %hok{p}_{j}, %heq{p}_{j} : i1
      scf.if %hgo{p}_{j} {{
        %hs{p}_{j} = scalar.shrui %hv{p}_{j}, %sh{p} : i32
        %hd{p}_{j} = scalar.andi %hs{p}_{j}, %c255_i32 : i32
        %hdi{p}_{j} = index.cast %hd{p}_{j} : i32 to index
        %hdb{p}_{j} = index.assume %hdi{p}_{j} [range(%hdi{p}_{j}, 0, 255)] : index
        %hold{p}_{j} = view.atomic.rmw<addi> %c1_i32, %hist[%ht{p}_{j}, %hdb{p}_{j}] {{ordering = relaxed, scope = workgroup}} : i32, view<16x256xi32> -> i32
      }}""")
        t.append(f"""    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    // the digit of each token (wave w: tokens {16 // NW} w ..), then its histogram cleared
    scf.for %ti = [%c0 to %c{16 // NW}_t step %c1] {{
      %tk_v = index.madd %wave, %c{16 // NW}_t, %ti : index
      %tk = index.assume %tk_v [range(%tk_v, 0, 15)] : index
      %pf = view.load %ctl[%tk, %c0] : view<16x4xi32> -> i32
      %mk = view.load %ctl[%tk, %c1] : view<16x4xi32> -> i32
      %kr = view.load %ctl[%tk, %c2] : view<16x4xi32> -> i32
      %lb = index.mul %lane, %c8 : index
      %own = scf.for %i = [%c0 to %c8 step %c1](%a = %c0_i32 : i32) -> (i32) {{
        %bin_v = index.add %lb, %i : index
        %bin = index.assume %bin_v [range(%bin_v, 0, 255)] : index
        %h = view.load %hist[%tk, %bin] : view<16x256xi32> -> i32
        %a2 = scalar.addi %a, %h : i32
        scf.yield %a2 : i32
      }}
      %upto = kernel.subgroup.scan<addi> %own {{mode = inclusive, direction = reverse}} : i32
      %above = scalar.subi %upto, %own : i32
      %lo_ok = scalar.cmpi slt, %above, %kr : i32
      %hi_ok = scalar.cmpi sge, %upto, %kr : i32
      %mine = scalar.andi %lo_ok, %hi_ok : i1
      scf.if %mine {{
        %c7 = index.constant 7 : index
        %fd, %fc, %ff = scf.for %i = [%c0 to %c8 step %c1](%d = %c0_i32 : i32, %cum = %above : i32, %found = %c0_i32 : i32) -> (i32, i32, i32) {{
          %bi = index.sub %c7, %i : index
          %bin_v = index.add %lb, %bi : index
          %bin = index.assume %bin_v [range(%bin_v, 0, 255)] : index
          %h = view.load %hist[%tk, %bin] : view<16x256xi32> -> i32
          %cum2 = scalar.addi %cum, %h : i32
          %reach = scalar.cmpi sge, %cum2, %kr : i32
          %not_yet = scalar.cmpi eq, %found, %c0_i32 : i32
          %take = scalar.andi %reach, %not_yet : i1
          %bin32 = index.cast %bin : index to i32
          %d2 = scf.select %take, %bin32, %d : i32
          %cumk = scf.select %take, %cum, %cum2 : i32
          %cum3 = scf.select %not_yet, %cumk, %cum : i32
          %f2 = scf.select %take, %c1_i32, %found : i32
          scf.yield %d2, %cum3, %f2 : i32, i32, i32
        }}
        %dsh = scalar.shli %fd, %sh{p} : i32
        %npf = scalar.ori %pf, %dsh : i32
        %msh = scalar.shli %c255_i32, %sh{p} : i32
        %nmk = scalar.ori %mk, %msh : i32
        %nkr = scalar.subi %kr, %fc : i32
        view.store %npf, %ctl[%tk, %c0] : i32, view<16x4xi32>
        view.store %nmk, %ctl[%tk, %c1] : i32, view<16x4xi32>
        view.store %nkr, %ctl[%tk, %c2] : i32, view<16x4xi32>
      }}
      %hz8 = vector.splat %c0_i32 : vector<8xi32>
      vector.store %hz8, %hist[%tk, %lb] : vector<8xi32>, view<16x256xi32>
    }}""")
    t[1] = t[1].replace("  %cround = index.constant", f"  %c{16 // NW}_t = index.constant {16 // NW} : index\n  %cround = index.constant", 1)
    # compaction: rounds in block order; lane = (chunk of 8 blocks, token)
    t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %ctok = index.rem %tid, %c16 : index
    %ctk = index.assume %ctok [range(%ctok, 0, 15)] : index
    %chk_v = index.div %tid, %c16 : index
    %chk = index.assume %chk_v [range(%chk_v, 0, {R // 8 - 1})] : index
    %cr0 = index.mul %chk, %c8 : index
    %thr = view.load %ctl[%ctk, %c0] : view<16x4xi32> -> i32
    %keq = view.load %ctl[%ctk, %c2] : view<16x4xi32> -> i32
    %cnv32 = view.load %ctl[%ctk, %c3] : view<16x4xi32> -> i32
    %cnv = index.cast %cnv32 : i32 to index
    %stok_v = index.add %first, %ctk : index
    %stok = index.assume %stok_v [lt(%stok_v, %tokens)] : index
    scf.for %r = [%c0 to %rounds step %c1] {{
{score_round(4)}
      %blk0 = index.madd %r, %cround, %cr0 : index
      %gn, %en = scf.for %i = [%c0 to %c8 step %c1](%g = %c0_i32 : i32, %e = %c0_i32 : i32) -> (i32, i32) {{
        %rr_v = index.add %cr0, %i : index
        %rr = index.assume %rr_v [range(%rr_v, 0, {R - 1})] : index
        %v = view.load %svi[%rr, %ctk] : view<{R}x16xi32> -> i32
        %blk = index.add %blk0, %i : index
        %ok = index.cmp ult, %blk, %cnv : index
        %gt0 = scalar.cmpi ugt, %v, %thr : i32
        %eq0 = scalar.cmpi eq, %v, %thr : i32
        %gt = scalar.andi %gt0, %ok : i1
        %eq = scalar.andi %eq0, %ok : i1
        %gi = scf.select %gt, %c1_i32, %c0_i32 : i32
        %ei = scf.select %eq, %c1_i32, %c0_i32 : i32
        %g2 = scalar.addi %g, %gi : i32
        %e2 = scalar.addi %e, %ei : i32
        scf.yield %g2, %e2 : i32, i32
      }}
      view.store %gn, %cnt[%chk, %ctk, %c0] : i32, view<{R // 8}x16x2xi32>
      view.store %en, %cnt[%chk, %ctk, %c1] : i32, view<{R // 8}x16x2xi32>
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %bg = view.load %base[%ctk, %c0] : view<16x2xi32> -> i32
      %be = view.load %base[%ctk, %c1] : view<16x2xi32> -> i32
      %gp, %ep, %ga, %ea = scf.for %j = [%c0 to %c{R // 8}_n step %c1](%g = %bg : i32, %e = %be : i32, %gall = %bg : i32, %eall = %be : i32) -> (i32, i32, i32, i32) {{
        %jb = index.assume %j [range(%j, 0, {R // 8 - 1})] : index
        %gj = view.load %cnt[%jb, %ctk, %c0] : view<{R // 8}x16x2xi32> -> i32
        %ej = view.load %cnt[%jb, %ctk, %c1] : view<{R // 8}x16x2xi32> -> i32
        %below = index.cmp ult, %j, %chk : index
        %gadd = scf.select %below, %gj, %c0_i32 : i32
        %eadd = scf.select %below, %ej, %c0_i32 : i32
        %g2 = scalar.addi %g, %gadd : i32
        %e2 = scalar.addi %e, %eadd : i32
        %ga2 = scalar.addi %gall, %gj : i32
        %ea2 = scalar.addi %eall, %ej : i32
        scf.yield %g2, %e2, %ga2, %ea2 : i32, i32, i32, i32
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %last = index.cmp eq, %chk, %c{R // 8 - 1}_n1 : index
      scf.if %last {{
        view.store %ga, %base[%ctk, %c0] : i32, view<16x2xi32>
        view.store %ea, %base[%ctk, %c1] : i32, view<16x2xi32>
      }}
      %gw_f, %ew_f = scf.for %i = [%c0 to %c8 step %c1](%g = %gp : i32, %e = %ep : i32) -> (i32, i32) {{
        %rr_v = index.add %cr0, %i : index
        %rr = index.assume %rr_v [range(%rr_v, 0, {R - 1})] : index
        %v = view.load %svi[%rr, %ctk] : view<{R}x16xi32> -> i32
        %blk = index.add %blk0, %i : index
        %ok = index.cmp ult, %blk, %cnv : index
        %gt0 = scalar.cmpi ugt, %v, %thr : i32
        %eq0 = scalar.cmpi eq, %v, %thr : i32
        %gt = scalar.andi %gt0, %ok : i1
        %eq = scalar.andi %eq0, %ok : i1
        %eq_keep = scalar.cmpi slt, %e, %keq : i32
        %eqk = scalar.andi %eq, %eq_keep : i1
        %take = scalar.ori %gt, %eqk : i1
        %e_cap = scalar.minsi %e, %keq : i32
        %at32 = scalar.addi %g, %e_cap : i32
        scf.if %take {{
          %at_b = scalar.assume %at32 [range(%at32, 0, {TOPB - 1})] : i32
          %at = index.cast %at_b : i32 to index
          %b32 = index.cast %blk : index to i32
          view.store %b32, %sel_view[%stok, %at] : i32, view<[%tokens]x{TOPB}xi32>
        }}
        %gi = scf.select %gt, %c1_i32, %c0_i32 : i32
        %ei = scf.select %eq, %c1_i32, %c0_i32 : i32
        %g2 = scalar.addi %g, %gi : i32
        %e2 = scalar.addi %e, %ei : i32
        scf.yield %g2, %e2 : i32, i32
      }}
    }}
  }}
  kernel.return
}}
""")
    t[1] = t[1].replace("  %cround = index.constant", f"  %c{R // 8}_n = index.constant {R // 8} : index\n  %c{R // 8 - 1}_n1 = index.constant {R // 8 - 1} : index\n  %cround = index.constant", 1)
    return "\n".join(t)


def split_scores(t, score_round, R, NW, TOPB, KP, lds, off_lds, shard=SPLIT_SHARD):
    """k_select_tiles(split=True): the shared setup of T[1] cut to the scoring, then each of this shard's rounds stored."""
    s = t[1]

    def cut(old, new):
        nonlocal s
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    cut("  %wg_id = kernel.workgroup.id<x> : index\n", """  %local_tile_id = kernel.workgroup.id<x> : index
  %local_tile = index.assume %local_tile_id [lt(%local_tile_id, %tile_count)] : index
  %wg_id = index.add %tile_begin, %local_tile : index
  %shard = kernel.workgroup.id<y> : index
""")
    cut(f"  %sel_view = buffer.view %sel[%zero] : buffer -> view<[%tokens]x{TOPB}xi32>\n", """  %scratch_rows = index.mul %tile_count, %c16 : index
  %score_rows = buffer.view %scratch[%zero] : buffer -> view<[%scratch_rows]x[%nb_ctx]xi32>
""")
    cut(f"  %lds_bytes = index.constant {lds} : offset\n", f"  %lds_bytes = index.constant {off_lds} : offset\n")
    i = s.index("  %h_off = index.constant")
    j = s.index("\n", s.index("  %base = buffer.view %lds[%b_off]")) + 1
    s = s[:i] + s[j:]
    i = s.index("  // LDS: queries F16")
    j = s.index("\n", s.index("  // | per token (prefix, mask")) + 1
    s = s[:i] + s[i:j].split(" | histograms")[0] + "\n" + s[j:]
    cut("    // the 16 queries as F16 (lane: 8 floats per step)\n", f"""    // this workgroup's shard: rounds [{shard // (R * KP)} y, {shard // (R * KP)} (y + 1)) of the tile's
    %shard_rounds = index.constant {shard // (R * KP)} : index
    %round_begin = index.mul %shard, %shard_rounds : index
    %round_stop = index.add %round_begin, %shard_rounds : index
    %round_end = index.min %round_stop, %rounds : index
    %runnable = index.cmp ult, %round_begin, %round_end : index
    scf.if %runnable {{
    // the 16 queries as F16 (lane: 8 floats per step)
""")
    i = s.index("    %hz = vector.splat %c0_i32 : vector<8xi32>\n")
    j = s.index("    %my_row0 = index.mul %wave, %c16 : index\n")
    assert "%ctl_lane" in s[i:j]
    s = s[:i] + s[j:]
    t[1] = s
    t[1] = t[1].replace("  %cround = index.constant", f"  %c{16 // NW}_t = index.constant {16 // NW} : index\n  %cround = index.constant", 1)
    t[1] = t[1].replace("  %cround = index.constant", f"  %c{R // 8}_n = index.constant {R // 8} : index\n  %c{R // 8 - 1}_n1 = index.constant {R // 8 - 1} : index\n  %cround = index.constant", 1)
    t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.for %r = [%round_begin to %round_end step %c1] {{
{score_round(0)}
      %query_i = index.div %tid, %c8 : index
      %query = index.assume %query_i [range(%query_i, 0, 15)] : index
      %key_lane = index.rem %tid, %c8 : index
      %scratch_row_i = index.madd %local_tile, %c16, %query : index
      %scratch_row = index.assume %scratch_row_i [lt(%scratch_row_i, %scratch_rows)] : index
      scf.for %i = [%c0 to %c8 step %c1] {{
        %within_i = index.madd %i, %c8, %key_lane : index
        %within = index.assume %within_i [range(%within_i, 0, {R - 1})] : index
        %block_i = index.madd %r, %cround, %within : index
        %valid = index.cmp ult, %block_i, %nvmax : index
        scf.if %valid {{
          %block = index.assume %block_i [lt(%block_i, %nb_ctx)] : index
          %bits = view.load %svi[%within, %query] : view<{R}x16xi32> -> i32
          view.store %bits, %score_rows[%scratch_row, %block] : i32, view<[%scratch_rows]x[%nb_ctx]xi32>
        }}
      }}
    }}
    }}
  }}
  kernel.return
}}
""")
    return "\n".join(t)


def select_scored(geo, arch="rdna4"):
    """qsa_select_scored_tiles_rdna4 and its histogram functions (templates/qsa_select_scored.loom, choice qsa.select.split):
    one workgroup per token of the split cohort; the TOPB blocks of the row of %scores qsa_score_tiles_split_rdna4 wrote.
    ARCH rdna3: the gfx11 kernel qsa_select_scored_tiles (no target)."""
    t = open(os.path.join(HERE, "templates", "qsa_select_scored.loom"), encoding="utf-8").read()
    if arch == "rdna3":
        k = "qsa_select_scored_tiles_rdna4"
        t = t.replace(f'kernel.def target(@rdna4) export("{k}") @{k}(', 'kernel.def export("qsa_select_scored_tiles") @qsa_select_scored_tiles(')
        assert "target(@rdna4)" not in t
    for k, v in {"MAX_T": MAX_T, "NTILE": MAX_T // 16, "FIRST_MAX": MAX_T - 16, "MAX_CTX": MAX_CTX, "POS_MAX": MAX_CTX - 1,
                 "KP": geo.KP, "TOPB": geo.TOPB, "TOPB1": geo.TOPB - 1, "NBLK": MAX_CTX // geo.KP}.items():
        t = t.replace(f"@@{k}@@", str(v))
    assert "@@" not in t
    return t


def _k_union16(geo, listed):
    """Per listed 16-token tile (lists of qsa_plan's tiles buffer; persistent): the ascending union of its tokens' selected
    blocks and tail blocks, each with the mask of the tile tokens that attend it (bit i: token first + i; a tail block's
    keys are attended up to the token's own position): ulist[tile] = [U, 0, (block, mask) x U]. Scratch: row g of scores."""
    TOPB, KP = geo.TOPB, geo.KP
    US = ustride(geo)

    def grid(c):
        return (f"  %cg = index.constant {GSEL} : index\n  %gw = index.min {c}, %cg : index", "%gw", "%c1", "%c1", 256)
    t = [head("qsa_union", 3, grid, "%tokens_arg: index, %context_arg: index, %counts: buffer, %tiles: buffer, %info: buffer, "
              "%sel: buffer, %scores: buffer, %ulist: buffer", listed)]
    t.append(f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
  %context = index.assume %context_arg [range(%context_arg, 16, {MAX_CTX})] : index
{common()}
  %c8 = index.constant 8 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %cgsel = index.constant {GSEL} : index
  %ctopb = index.constant {TOPB} : index
  %ckp = index.constant {KP} : index
  %ckp_i32 = scalar.constant {KP} : i32
  %nb_ctx = index.div %context, %ckp : index
  %nb_max = index.add %nb_ctx, %c1 : index
  %wg_id = kernel.workgroup.id<x> : index
  %wg = index.assume %wg_id [range(%wg_id, 0, {GSEL - 1})] : index
  %tid_id = kernel.workitem.id<x> : index
  %tid = index.assume %tid_id [range(%tid_id, 0, 255)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c3] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T // 16})] : i32
  %n_tiles = index.cast %n_b : i32 to index
  %nt_all = index.div %tokens, %c16 : index
  %tiles_view = buffer.view %tiles[%zero] : buffer -> view<[%tokens]xi32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %sel_view = buffer.view %sel[%zero] : buffer -> view<[%tokens]x{TOPB}xi32>
  %sc_view = buffer.view %scores[%zero] : buffer -> view<{GSEL}x[%nb_max]xi32>
  %ul_view = buffer.view %ulist[%zero] : buffer -> view<[%nt_all]x{US}xi32>
  %lds_bytes = index.constant 64 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %wtot = buffer.view %lds[%zero] : buffer -> view<8xi32>
  %ti = index.div %tid, %c16 : index
  %tj = index.rem %tid, %c16 : index
  %ti32 = index.cast %ti : index to i32
  %bit = scalar.shli %c1_i32, %ti32 : i32
  %n_lim = index.min %n_tiles, %nt_all : index
  scf.for %s_v = [%wg to %n_lim step %cgsel] {{
    %s = index.assume %s_v [lt(%s_v, %nt_all)] : index
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %es_v = index.add %s, %c1 : index
    %es = index.assume %es_v [lt(%es_v, %tokens)] : index
    %first32 = view.load %tiles_view[%es] : view<[%tokens]xi32> -> i32
    %first_b = scalar.assume %first32 [range(%first32, 0, {MAX_T - 16})] : i32
    %first_i = index.cast %first_b : i32 to index
    %first = index.assume %first_i [lt(%first_i, %tokens)] : index
    %pos0_32 = view.load %info_view[%first, %c1] : view<[%tokens]x4xi32> -> i32
    %pos0_b = scalar.assume %pos0_32 [range(%pos0_32, 0, {MAX_CTX - 16})] : i32
    %pos0 = index.cast %pos0_b : i32 to index
    %pend = index.add %pos0, %c16 : index
    %nvl = index.div %pend, %ckp : index
    %nbu_v = index.add %nvl, %c1 : index
    %nbu = index.min %nbu_v, %nb_max : index
    scf.for %b = [%tid to %nbu step %c256] {{
      %bb = index.assume %b [lt(%b, %nb_max)] : index
      view.store %c0_i32, %sc_view[%wg, %bb] : i32, view<{GSEL}x[%nb_max]xi32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %tok_v = index.add %first, %ti : index
    %tok = index.assume %tok_v [lt(%tok_v, %tokens)] : index
    scf.for %e = [%tj to %ctopb step %c16] {{
      %eb = index.assume %e [lt(%e, %ctopb)] : index
      %blk32 = view.load %sel_view[%tok, %eb] : view<[%tokens]x{TOPB}xi32> -> i32
      %blk_b = scalar.assume %blk32 [range(%blk32, 0, {MAX_CTX // KP - 1})] : i32
      %blk_i = index.cast %blk_b : i32 to index
      %blk = index.assume %blk_i [lt(%blk_i, %nb_max)] : index
      %old = view.atomic.rmw<addi> %bit, %sc_view[%wg, %blk] {{ordering = relaxed, scope = workgroup}} : i32, view<{GSEL}x[%nb_max]xi32> -> i32
    }}
    %tj0 = index.cmp eq, %tj, %c0 : index
    scf.if %tj0 {{
      %ti_pos = index.add %pos0, %ti : index
      %ti_end = index.add %ti_pos, %c1 : index
      %tnv = index.div %ti_end, %ckp : index
      %tnt = index.rem %ti_end, %ckp : index
      %has_tail = index.cmp ne, %tnt, %c0 : index
      scf.if %has_tail {{
        %tb = index.assume %tnv [lt(%tnv, %nb_max)] : index
        %old2 = view.atomic.rmw<addi> %bit, %sc_view[%wg, %tb] {{ordering = relaxed, scope = workgroup}} : i32, view<{GSEL}x[%nb_max]xi32> -> i32
      }}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %rounds_a = index.add %nbu, %c255 : index
    %rounds = index.div %rounds_a, %c256 : index
    %u_f = scf.for %r = [%c0 to %rounds step %c1](%ub = %c0_i32 : i32) -> (i32) {{
      %b_v = index.madd %r, %c256, %tid : index
      %inb = index.cmp ult, %b_v, %nbu : index
      %b_c = scf.select %inb, %b_v, %c0 : index
      %bb = index.assume %b_c [lt(%b_c, %nb_max)] : index
      %m = view.load %sc_view[%wg, %bb] : view<{GSEL}x[%nb_max]xi32> -> i32
      %nz0 = scalar.cmpi ne, %m, %c0_i32 : i32
      %nz = scalar.andi %nz0, %inb : i1
      %ni = scf.select %nz, %c1_i32, %c0_i32 : i32
      %ns = kernel.subgroup.scan<addi> %ni {{mode = exclusive, direction = forward}} : i32
      %nw = kernel.subgroup.reduce<addi> %ni : i32
      %lane0 = index.cmp eq, %lane, %c0 : index
      scf.if %lane0 {{
        view.store %nw, %wtot[%wave] : i32, view<8xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %np, %na = scf.for %j = [%c0 to %c8 step %c1](%p = %c0_i32 : i32, %a = %c0_i32 : i32) -> (i32, i32) {{
        %jb = index.assume %j [range(%j, 0, 7)] : index
        %nj = view.load %wtot[%jb] : view<8xi32> -> i32
        %below = index.cmp ult, %j, %wave : index
        %padd = scf.select %below, %nj, %c0_i32 : i32
        %p2 = scalar.addi %p, %padd : i32
        %a2 = scalar.addi %a, %nj : i32
        scf.yield %p2, %a2 : i32, i32
      }}
      scf.if %nz {{
        %u_w = scalar.addi %ub, %np : i32
        %u32 = scalar.addi %u_w, %ns : i32
        %u_b = scalar.assume %u32 [range(%u32, 0, {16 * TOPB + 15})] : i32
        %u = index.cast %u_b : i32 to index
        %ue_v = index.madd %u, %c2, %c2 : index
        %ue = index.assume %ue_v [range(%ue_v, 2, {US - 2})] : index
        %ue1 = index.add %ue, %c1 : index
        %b32 = index.cast %bb : index to i32
        view.store %b32, %ul_view[%s, %ue] : i32, view<[%nt_all]x{US}xi32>
        view.store %m, %ul_view[%s, %ue1] : i32, view<[%nt_all]x{US}xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %ub2 = scalar.addi %ub, %na : i32
      scf.yield %ub2 : i32
    }}
    %t0 = index.cmp eq, %tid, %c0 : index
    scf.if %t0 {{
      view.store %u_f, %ul_view[%s, %c0] : i32, view<[%nt_all]x{US}xi32>
    }}
  }}
  kernel.return
}}
""")
    return "\n".join(t)


def k_union(geo, listed):
    """qsa_union (_k_union16); choice qsa.attend.pack < 16: per PACK-token subtile (subtile s = tokens first + (s % SUB) PACK ..
    of listed tile s // SUB; mask bit i: subtile token i), ulist rows [tokens / PACK]."""
    t = _k_union16(geo, listed)
    if PACK == 16:
        return t
    TOPB = geo.TOPB
    SUB, TS = 16 // PACK, 256 // PACK
    US = ustride(geo)

    def rep(a, b):
        nonlocal t
        assert t.count(a) == 1, a
        t = t.replace(a, b)
    rep("  %gw = index.min %count, %cg : index", f"  %csg = index.constant {SUB} : index\n  %cgs = index.mul %count, %csg : index\n"
        "  %gw = index.min %cgs, %cg : index")
    rep("  %nt_all = index.div %tokens, %c16 : index\n", f"""  %nt_all = index.div %tokens, %c16 : index
  %cpk = index.constant {PACK} : index
  %csub = index.constant {SUB} : index
  %cts = index.constant {TS} : index
  %ns_all = index.div %tokens, %cpk : index
""")
    t = t.replace("view<[%nt_all]x", "view<[%ns_all]x")
    rep("  %ti = index.div %tid, %c16 : index\n  %tj = index.rem %tid, %c16 : index", "  %ti = index.div %tid, %cts : index\n  %tj = index.rem %tid, %cts : index")
    rep("""  %n_lim = index.min %n_tiles, %nt_all : index
  scf.for %s_v = [%wg to %n_lim step %cgsel] {
    %s = index.assume %s_v [lt(%s_v, %nt_all)] : index
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %es_v = index.add %s, %c1 : index""", """  %n_lim_t = index.min %n_tiles, %nt_all : index
  %n_lim = index.mul %n_lim_t, %csub : index
  scf.for %s_v = [%wg to %n_lim step %cgsel] {
    %s = index.assume %s_v [lt(%s_v, %ns_all)] : index
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %st_v = index.div %s, %csub : index
    %ssub = index.rem %s, %csub : index
    %es_v = index.add %st_v, %c1 : index""")
    rep("""    %first_i = index.cast %first_b : i32 to index
""", """    %first_t = index.cast %first_b : i32 to index
    %first_i = index.madd %ssub, %cpk, %first_t : index
""")
    rep("    %pend = index.add %pos0, %c16 : index", "    %pend = index.add %pos0, %cpk : index")
    rep("    scf.for %e = [%tj to %ctopb step %c16] {", "    scf.for %e = [%tj to %ctopb step %cts] {")
    rep(f"[range(%u32, 0, {16 * TOPB + 15})]", f"[range(%u32, 0, {PACK * TOPB + PACK - 1})]")
    return t


def flash_tiles(geo, arch):
    """The dense whole-tile prefill flash kernel of gen_flash2s.py (arch 'rdna3': the gfx11 kernel; 'rdna4': its gfx12 twin),
    unpeeled, rewritten to walk a tile's union list (qsa_union) instead of every key up to the tile: key slot k of key tile
    kt is member k % KP of union entry kt * KT / KP + k / KP; a key is attended by query column c iff bit c of its block's
    mask is set and its position <= the query's (causal: only the tail block is partly ahead). Masked keys get probability
    0 (no masked V path needed: every staged key is a real cache row or zero)."""
    import json as _json
    import subprocess
    import sys as _sys
    import tempfile
    cfg = {"hidden": geo.H, "heads": geo.QH, "kv_heads": geo.KVH, "head_dim": geo.D, "layers": geo.LAYERS, "attn_gate": True}
    with tempfile.TemporaryDirectory() as d:
        cp, op = os.path.join(d, "cfg.json"), os.path.join(d, "flash.loom")
        _json.dump(cfg, open(cp, "w"))
        env = {k: v for k, v in os.environ.items() if not k.startswith("FLASH2_")}
        env.update(LLM_CONFIG=cp, FLASH2_OUT=op, FLASH2_PEEL="0", FLASH2_SCALE=repr(geo.SCALE))
        if arch == "rdna4":
            env["FLASH2_ARCH"] = "rdna4"
        else:
            env["LOOM_RDNA4"] = "0"
        if PACK < 16:   # choice qsa.attend.pack: G * PACK / 16 head slots of 16 columns per workgroup
            assert arch == "rdna3", "qsa.attend.pack: the gfx11 kernel only"
            assert (geo.G * PACK) % 16 == 0 and geo.D == 256, (geo.G, PACK, geo.D)
            env["FLASH2_NG256"] = str(16 // PACK)
            if PACK_KT:
                env["FLASH2_KT256"] = str(PACK_KT)
        subprocess.run([_sys.executable, os.path.join(HERE, "gen_flash2s.py")], check=True, env=env)
        t = lift_context_cap(open(op).read())   # gen_flash2s.py's text bounds positions at 262144: at this kernel's cap
    sfx = "_rdna4" if arch == "rdna4" else ""
    pre = "kernel.def target(@rdna4) " if arch == "rdna4" else "kernel.def "
    t = t[:t.index(f'{pre}export("g_attention_flash2_partial{sfx}")')]
    US = ustride(geo)
    KT = int(re.search(r"%ckt = index.constant (\d+) : index", t).group(1))
    BPT = KT // geo.KP

    def rep(a, b):
        nonlocal t
        assert t.count(a) == 1, (arch, a, t.count(a))
        t = t.replace(a, b)
    rep(f'export("g_attention_flash2{sfx}") @g_attention_flash2{sfx}(', f'export("qsa_attend_tiles{sfx}") @qsa_attend_tiles{sfx}(')
    rep("%tiles: buffer, %origins: buffer", "%tiles: buffer, %ulist: buffer, %origins: buffer")
    rep("  %key_tiles = index.div %key_tiles_round, %ckt : index\n", f"""  %ul_view = buffer.view %ulist[%origin] : buffer -> view<[%tile_count]x{US}xi32>
  %qsa_un32 = view.load %ul_view[%tile, %c0] : view<[%tile_count]x{US}xi32> -> i32
  %qsa_un_b = scalar.assume %qsa_un32 [range(%qsa_un32, 0, {PACK * geo.TOPB + PACK})] : i32
  %qsa_un = index.cast %qsa_un_b : i32 to index
  %c4q = index.constant {geo.KP} : index
  %c8q = index.constant {BPT} : index
  %c7q = index.constant {BPT - 1} : index
  %qsa_kt_r = index.add %qsa_un, %c7q : index
  %key_tiles = index.div %qsa_kt_r, %c8q : index
""")
    sv = re.search(r"  %s_view = buffer.view %s_tile\[%origin\] : buffer -> view<\d+x16xf32>\n", t).group(0)
    rep(sv, sv + f"""  %kpm_bytes = index.constant {2 * KT * 4} : offset
  %kpm_tile = buffer.alloca<workgroup> align(16) %kpm_bytes : buffer
  %kpm_view = buffer.view %kpm_tile[%origin] : buffer -> view<2x{KT}xi32>
""")
    rep("""      %key_pos = index.add %tile_first, %st_key : index
      %key_valid = index.cmp ule, %key_pos, %pos_last : index
""", f"""      %qsa_su = index.div %st_key, %c4q : index
      %qsa_u_v = index.madd %kt, %c8q, %qsa_su : index
      %qsa_u_in = index.cmp ult, %qsa_u_v, %qsa_un : index
      %qsa_u_c = scf.select %qsa_u_in, %qsa_u_v, %c0 : index
      %qsa_u = index.assume %qsa_u_c [range(%qsa_u_c, 0, {PACK * geo.TOPB + PACK - 1})] : index
      %qsa_ue_v = index.madd %qsa_u, %c2, %c2 : index
      %qsa_ue = index.assume %qsa_ue_v [range(%qsa_ue_v, 2, {US - 2})] : index
      %qsa_ue1 = index.add %qsa_ue, %c1 : index
      %qsa_ub32 = view.load %ul_view[%tile, %qsa_ue] : view<[%tile_count]x{US}xi32> -> i32
      %qsa_um32 = view.load %ul_view[%tile, %qsa_ue1] : view<[%tile_count]x{US}xi32> -> i32
      %qsa_ub_b = scalar.assume %qsa_ub32 [range(%qsa_ub32, 0, {MAX_CTX // geo.KP - 1})] : i32
      %qsa_ub = index.cast %qsa_ub_b : i32 to index
      %qsa_mem = index.rem %st_key, %c4q : index
      %key_pos = index.madd %qsa_ub, %c4q, %qsa_mem : index
      %qsa_le = index.cmp ule, %key_pos, %pos_last : index
      %key_valid = scalar.andi %qsa_u_in, %qsa_le : i1
      %qsa_seg0 = index.cmp eq, %st_seg_value, %c0 : index
      scf.if %qsa_seg0 {{
        %qsa_kp32 = index.cast %key_pos : index to i32
        %qsa_mk = scf.select %key_valid, %qsa_um32, %c0_i32 : i32
        view.store %qsa_kp32, %kpm_view[%c0, %st_key] : i32, view<2x{KT}xi32>
        view.store %qsa_mk, %kpm_view[%c1, %st_key] : i32, view<2x{KT}xi32>
      }}
""")
    m = re.search(r"\n(  %row_off = vector.iota [^\n]*\n)", t)
    consts = "".join(f"  %qe{e} = index.constant {e} : index\n" for e in range(8))
    rep(m.group(1), m.group(1) + f"""  %qsa_lc32 = index.cast %lane_col : index to i32
  %c1_i32q = scalar.constant 1 : i32
  %qsa_zero_v = vector.splat %c0_i32 : vector<8xi32>
{consts}""")
    for n in range(KT // 16):
        g = [f"    %qk{n}_kbo = vector.splat %kbo{n} : vector<8xi32>",
             f"    %qk{n}_ri = vector.addi %qk{n}_kbo, %row_off : vector<8xi32>"]
        for e in range(8):
            g.append(f"""    %qk{n}_r{e} = vector.extract %qk{n}_ri[%qe{e}] : vector<8xi32> -> i32
    %qk{n}_x{e}_i = index.cast %qk{n}_r{e} : i32 to index
    %qk{n}_x{e} = index.assume %qk{n}_x{e}_i [range(%qk{n}_x{e}_i, 0, {KT - 1})] : index
    %qk{n}_p{e} = view.load %kpm_view[%c0, %qk{n}_x{e}] : view<2x{KT}xi32> -> i32
    %qk{n}_m{e} = view.load %kpm_view[%c1, %qk{n}_x{e}] : view<2x{KT}xi32> -> i32
    %qk{n}_s{e} = scalar.shrui %qk{n}_m{e}, %qsa_lc32 : i32
    %qk{n}_b{e} = scalar.andi %qk{n}_s{e}, %c1_i32q : i32""")
        g.append(f"    %kpos{n} = vector.from_elements " + ", ".join(f"%qk{n}_p{e}" for e in range(8)) + " : vector<8xi32>")
        g.append(f"    %qk{n}_bits = vector.from_elements " + ", ".join(f"%qk{n}_b{e}" for e in range(8)) + " : vector<8xi32>")
        g.append(f"    %member{n} = vector.cmpi ne, %qk{n}_bits, %qsa_zero_v : vector<8xi32> -> vector<8xi1>")
        rep(f"    %kpos{n} = vector.addi %base{n}_v, %row_off : vector<8xi32>\n", "\n".join(g) + "\n")
        rep(f"    %valid{n} = vector.andi %causal{n}, %winok{n} : vector<8xi1>", f"    %valid{n} = vector.andi %causal{n}, %member{n} : vector<8xi1>")
        rep(f"    %need{n} = scalar.andi %nb_diag_live{n}, %nb_live{n} : i1", f"    %need{n} = scalar.constant false : i1")
    t = t.replace("@g_kv_offset(", "@qsa_kv_offset(")
    return pack_tiles(geo, t) if PACK < 16 else t


def pack_tiles(geo, t):
    """choice qsa.attend.pack: flash_tiles' gfx11 kernel T (generated with 16 / PACK query-head groups: GW = G PACK / 16 head slots)
    rewritten so that one workgroup covers PACK tokens x all G heads of its KV head: workgroup (subtile, KV head), subtile s =
    tokens first + (s % SUB) PACK .. of listed tile s // SUB; a slot's 16 WMMA columns are its HPS = 16 / PACK heads x PACK tokens
    (column c: token c % PACK, head slot * HPS + c // PACK); union list row s (qsa_union per subtile). The output is stored per
    element (a column's token and head do not form one strided layout)."""
    SUB, G, QH, D = 16 // PACK, geo.G, geo.QH, geo.D
    HPS = 16 // PACK
    US = ustride(geo)

    def rep(a, b, n=1):
        nonlocal t
        assert t.count(a) == n, (a, t.count(a))
        t = t.replace(a, b)
    ng = 16 // PACK
    rep(f"  %ckv = index.constant {geo.KVH * ng} : index\n", f"  %ckv = index.constant {geo.KVH} : index\n")
    rep("  %tiles = index.div %tokens, %c16 : index\n  kernel.launch.config workgroups(%tiles,",
        f"  %cpkh = index.constant {PACK} : index\n  %subs = index.div %tokens, %cpkh : index\n  kernel.launch.config workgroups(%subs,")
    rep("""  %tile_id = kernel.workgroup.id<x> : index
  %tile = index.assume %tile_id [lt(%tile_id, %tile_count)] : index
""", f"""  %cpk = index.constant {PACK} : index
  %csub = index.constant {SUB} : index
  %sub_count = index.div %tokens, %cpk : index
  %sub_id = kernel.workgroup.id<x> : index
  %sub = index.assume %sub_id [lt(%sub_id, %sub_count)] : index
  %tile_v = index.div %sub, %csub : index
  %tile = index.assume %tile_v [lt(%tile_v, %tile_count)] : index
  %sub_in = index.rem %sub, %csub : index
""")
    rep(f"  %cng = index.constant {ng} : index\n", "  %cng = index.constant 1 : index\n")
    rep("  %entry = index.cast %entry32 : i32 to index\n", "  %entry_t = index.cast %entry32 : i32 to index\n  %entry = index.madd %sub_in, %cpk, %entry_t : index\n")
    rep("  %pos_last = index.add %pos0, %c15 : index\n", f"  %cpk_less = index.constant {PACK - 1} : index\n  %pos_last = index.add %pos0, %cpk_less : index\n")
    t = t.replace("view<[%tile_count]x" + str(US) + "xi32>", "view<[%sub_count]x" + str(US) + "xi32>")
    rep("  %qsa_un32 = view.load %ul_view[%tile, %c0]", "  %qsa_un32 = view.load %ul_view[%sub, %c0]")
    rep("      %qsa_ub32 = view.load %ul_view[%tile, %qsa_ue]", "      %qsa_ub32 = view.load %ul_view[%sub, %qsa_ue]")
    rep("      %qsa_um32 = view.load %ul_view[%tile, %qsa_ue1]", "      %qsa_um32 = view.load %ul_view[%sub, %qsa_ue1]")
    m = re.search(r"  %cgw = index.constant \d+ : index\n  %head_first = index.madd %kv, %cg, %head_in_group : index\n"
                  r"  %head_value = index.madd %hgroup, %cgw, %head_first : index\n", t)
    assert m, "head lines"
    rep(m.group(0), f"""  %pk_t = index.rem %lane_col, %cpk : index
  %pk_hl = index.div %lane_col, %cpk : index
  %chps = index.constant {HPS} : index
  %pk_h0 = index.madd %head_in_group, %chps, %pk_hl : index
  %head_value = index.madd %kv, %cg, %pk_h0 : index
""")
    rep("  %q_token_value = index.add %first_token, %lane_col : index", "  %q_token_value = index.add %first_token, %pk_t : index")
    rep("  %query_pos = index.add %pos0, %lane_col : index", "  %query_pos = index.add %pos0, %pk_t : index")
    rep("  %qsa_lc32 = index.cast %lane_col : index to i32", "  %qsa_lc32 = index.cast %pk_t : index to i32")
    # epilogue: per-element stores (out[token, head * D + dim])
    i = t.index("  %cqd = index.constant ")
    j = t.index("  kernel.return", i)
    tail = t[j:]
    body = t[i:j]
    nf = len(re.findall(r"  %ou\d+ = vector.mulf", body))
    end = body.rstrip().rsplit("\n", 1)[1]   # the closing brace of scf.if %listed
    assert end.strip() == "}", end
    e = [f"""  %pk_tok = index.assume %q_token [lt(%q_token, %tokens)] : index
  %pk_out = buffer.view %out[%origin] : buffer -> view<[%tokens]x{QH * D}xf32>
  %pk_gate = buffer.view %gate[%origin] : buffer -> view<[%tokens]x{QH * D}xf32>
  %cdim = index.constant {D} : index
  %pk_hc = index.mul %head, %cdim : index
  %pk_hd = index.add %pk_hc, %dim_base : index
  %pk_c0 = index.add %pk_hd, %lane_half : index"""]
    for f in range(nf):
        e.append(f"  %ou{f} = vector.mulf %o{f}, %inv_v : vector<8xf32>")
        for k in range(8):
            e.append(f"""  %pk{f}_o{k} = index.constant {2 * k} : index
  %pk{f}_a{k} = index.add %qd{f}_o, %pk{f}_o{k} : index
  %pk{f}_cv{k} = index.add %pk_c0, %pk{f}_a{k} : index
  %pk{f}_c{k} = index.assume %pk{f}_cv{k} [range(%pk{f}_cv{k}, 0, {QH * D - 1})] : index
  %pk{f}_g{k} = view.load %pk_gate[%pk_tok, %pk{f}_c{k}] : view<[%tokens]x{QH * D}xf32> -> f32""")
        e.append(f"  %gf{f} = vector.from_elements " + ", ".join(f"%pk{f}_g{k}" for k in range(8)) + " : vector<8xf32>")
        e.append(f"""  %gs{f} = vector.logisticf<afn> %gf{f} : vector<8xf32>
  %of{f} = vector.mulf %ou{f}, %gs{f} : vector<8xf32>""")
        for k in range(8):
            e.append(f"""  %pk{f}_v{k} = vector.extract %of{f}[%e{k}] : vector<8xf32> -> f32
  view.store %pk{f}_v{k}, %pk_out[%pk_tok, %pk{f}_c{k}] : f32, view<[%tokens]x{QH * D}xf32>""")
    t = t[:i] + "\n".join(e) + "\n" + end + "\n" + tail
    return t


def kernels(geo, tests=False, archs=("rdna3", "rdna4")):
    """Every QSA kernel (and the helpers they call) as Loom text; TESTS adds the scalar-count _kt copies of the listed
    kernels (loom-test cannot root an indirect dispatch). ARCHS: the twins of qsa_attend_tiles to emit (rdna3: the gfx11
    kernel qsa_attend_tiles; rdna4: qsa_attend_tiles_rdna4, target(@rdna4))."""
    parts = [f"// QSA sparse attention (gen_qsa.py): indexer {geo.IH} x {geo.ID}, blocks of {geo.KP}, top {geo.TOPB} blocks + tail,\n"
             f"// dense below position {geo.NSEL}.\n",
             kv_offset_func(geo), run_func(), k_plan(geo), k_proj(geo, "k", True), k_pool(geo), k_score_chunk(geo),
             *[flash_tiles(geo, a) for a in archs]]
    for listed in ([True, False] if tests else [True]):
        parts += [k_proj(geo, "q", listed), k_qprep(geo, listed), _gb(k_topk(geo, listed)),
                  *[k_select_tiles(geo, a, listed) for a in archs],
                  *([k_select_tiles(geo, "rdna4", True, split=True), select_scored(geo)] if SPLIT and listed and "rdna4" in archs else []),
                  *([k_select_tiles(geo, "rdna3", True, split=True), select_scored(geo, "rdna3")]
                    if SPLIT and listed and tuple(archs) == ("rdna3",) else []),
                  _gb(k_union(geo, listed)),
                  k_attend(geo, True, listed), k_attend(geo, False, listed), k_combine(geo, listed)]
    return "\n".join(parts)


# ---------------------------------------------------------------------------------------------------------------------
# program side (the generic generator's attention layers call these)


def buffers(geo, tp="%tp", context="%context", ind="  "):
    """Per-program scratch of the QSA path, allocated like gen_llm.py's (sizes from the epoch's padded tokens TP and the
    served context). Returns the lines; the names are qsa_info, qsa_lists, qsa_counts, qsa_tiles, qsa_qraw, qsa_sel,
    qsa_scores, qsa_ulist. The split-K partials reuse the dense path's %pacc / %pml (>= TP x 256 KiB / 2 KiB; written
    after the dense combine)."""
    def per(name, n_bytes, count=tp):
        return [f"{ind}%{name}_b = index.constant {n_bytes} : offset",
                f"{ind}%{name}_size = index.scale {count}, %{name}_b : index, offset -> offset",
                f"{ind}%{name} = buffer.alloca<global> align(256) %{name}_size : buffer"]
    return "\n".join(
        per("qsa_info", 16) + per("qsa_lists", 12) +
        [f"{ind}%qsa_counts_size = index.constant 16 : offset",
         f"{ind}%qsa_counts = buffer.alloca<global> align(256) %qsa_counts_size : buffer"] +
        per("qsa_tiles", 4) + per("qsa_qraw", geo.IH * geo.ID * 4) + per("qsa_sel", geo.TOPB * 4) +
        # whole 16-token tiles, rounded up: a drafting program's epochs (a few tokens) still get one, and its maximum stays positive
        # (a zero-byte maximum fails registration: LOWERING/065 transient storage requires a finite positive byte-length maximum)
        [f"{ind}%qsa_c15 = index.constant 15 : index", f"{ind}%qsa_c16 = index.constant 16 : index",
         f"{ind}%qsa_tp15 = index.add {tp}, %qsa_c15 : index",
         f"{ind}%qsa_ntile = index.div %qsa_tp15, %qsa_c16 : index"] +
        ([f"{ind}%qsa_csub = index.constant {16 // PACK} : index", f"{ind}%qsa_nsub = index.mul %qsa_ntile, %qsa_csub : index"]
         if PACK < 16 else []) + per("qsa_ulist", ustride(geo) * 4, "%qsa_nsub" if PACK < 16 else "%qsa_ntile") +
        [f"{ind}%qsa_scores_b = index.constant {GSEL * 4 // geo.KP} : offset",
         f"{ind}%qsa_scores_pad = index.constant {GSEL * 4} : offset",
         f"{ind}%qsa_scores_raw = index.scale {context}, %qsa_scores_b : index, offset -> offset",
         f"{ind}%qsa_scores_size = index.add %qsa_scores_raw, %qsa_scores_pad : offset",   # GSEL rows of context / KP + 1 i32
         f"{ind}%qsa_scores = buffer.alloca<global> align(256) %qsa_scores_size : buffer",
         f"{ind}%qsa_nosliding = scalar.constant 0 : i32"])


def epoch_launch(t="%t", info="%info", ind="  "):
    """Once per pass, before the dense attention's work lists are built: qsa_info (pass it, not %info, to every dense
    attention kernel and work-list builder of a QSA layer), the sparse token lists and the WMMA tile list."""
    return (f"{ind}kernel.launch @qsa_plan[{t}]({t}, {info}, %qsa_info, %qsa_lists, %qsa_counts, %qsa_tiles) : "
            f"[index](index, buffer, buffer, buffer, buffer, buffer)")


def index_launches(geo, slot, x, wk, wq, kn, qn, t="%t", info="%info", ind="  ", types=("buffer",) * 4, keys_only=False):
    """A QSA layer's indexer (after its input X, F32 [T, hidden], exists; before its attention): raw keys of every live
    token, the blocks this pass completes, the sparse tokens' normed / RoPE'd queries and their selections. SLOT: the
    layer's QSA ordinal (0, 1, ... in layer order; the MTP block's layer gets its own). WK / WQ: index_k_proj /
    index_q_proj parameter views (BF16); KN / QN: index_k_norm / index_q_norm (F32 [ID]); TYPES: their launch types (wk, wq,
    kn, qn). KEYS_ONLY: the cache side alone (raw and pooled keys; a pass whose queries nothing reads, e.g. the MTP catch-up)."""
    twk, twq, tkn, tqn = types
    ip = f"%qsa_iplane_{slot}"
    ih = f"%qsa_ihalf_{slot}"
    mr, mrt = (", %metadata, %tokens", ", buffer, buffer") if geo.MROPE else ("", "")   # M-RoPE: the epoch metadata, input records
    sc = (f"({t}, %context, %pool, {ip}_abs, {ih}, %qsa_counts, %qsa_lists, %qsa_qraw, {info}, %origins, %arena, %qsa_scores")
    sct = "index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer"
    ck, ckt = (", %qsa_qraw", ", buffer") if COMPACT else ("", "")   # compact cache: the closing keys pass through the query scratch
    sel = [f"{ind}kernel.launch @qsa_select_tiles[%qsa_counts]({t}, %context, %pool, {ip}_abs, {ih}, %qsa_counts, %qsa_tiles, %qsa_qraw, "
           f"{info}, %origins, %arena, %qsa_sel) : [buffer](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, "
           f"buffer, buffer)"]
    if SPLIT:   # cohorts of SPLIT_COHORT tiles: their scores into %qsa_scores, then the selection from them
        n = _split_id()
        g11 = _split11()
        sfx, coh = ("", SPLIT_COHORT11) if g11 else ("_rdna4", SPLIT_COHORT)
        sel = [f"{ind}%split_c16_{n} = index.constant 16 : index",
               f"{ind}%split_tiles_{n} = index.div {t}, %split_c16_{n} : index",
               f"{ind}%split_cohort_{n} = index.constant {coh} : index",
               f"{ind}scf.for %split_begin_{n} = [%c0 to %split_tiles_{n} step %split_cohort_{n}] unroll {{",
               f"{ind}  %split_left_{n} = index.sub %split_tiles_{n}, %split_begin_{n} : index",
               f"{ind}  %split_n_{n} = index.min %split_cohort_{n}, %split_left_{n} : index",
               f"{ind}  kernel.launch @qsa_score_tiles_split{sfx}[%split_n_{n}, %context]({t}, %context, %pool, {ip}_abs, {ih}, %qsa_counts, "
               f"%qsa_tiles, %qsa_qraw, {info}, %origins, %arena, %qsa_scores, %split_begin_{n}, %split_n_{n}) : [index, index](index, index, "
               f"index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, index, index)",
               f"{ind}  kernel.launch @qsa_select_scored_tiles{sfx}[%split_n_{n}]({t}, %context, %qsa_counts, %qsa_tiles, {info}, %qsa_scores, "
               f"%qsa_sel, %split_begin_{n}) : [index](index, index, buffer, buffer, buffer, buffer, buffer, index)",
               f"{ind}}}"]
    return "\n".join([
        f"{ind}{ip} = index.constant {slot // 2} : index",
        f"{ind}{ih} = index.constant {slot % 2} : index",
        f"{ind}{ip}_abs = index.add %qsa_iplane0, {ip} : index",
        f"{ind}kernel.launch @qsa_index_k[{t}]({t}, %context, %pool, {ip}_abs, {ih}, {x}, {wk}, {info}, %origins, %arena{mr}{ck}) : "
        f"[index](index, index, index, index, index, buffer, {twk}, buffer, buffer, buffer{mrt}{ckt})",
        f"{ind}kernel.launch @qsa_index_pool[{t}]({t}, %context, %pool, {ip}_abs, {ih}, {kn}, {info}, %origins, %arena{mr}{ck}) : "
        f"[index](index, index, index, index, index, {tkn}, buffer, buffer, buffer{mrt}{ckt})",
    ] + ([] if keys_only else [
        f"{ind}kernel.launch @qsa_index_q[%qsa_counts]({t}, %qsa_counts, %qsa_lists, {x}, {wq}, %qsa_qraw) : "
        f"[buffer](index, buffer, buffer, buffer, {twq}, buffer)",
        f"{ind}kernel.launch @qsa_qprep[%qsa_counts]({t}, %qsa_counts, %qsa_lists, {info}, {qn}, %qsa_qraw{mr}) : "
        f"[buffer](index, buffer, buffer, buffer, {tqn}, buffer{mrt})",
        (f"{ind}kernel.launch @qsa_score_chunk[%qsa_counts, %context]{sc}) : [buffer, index]({sct})" if CHUNK_LISTED else
         f"{ind}kernel.launch @qsa_score_chunk[%context]{sc}) : [index]({sct})"),
        f"{ind}kernel.launch @qsa_topk[%qsa_counts]{sc}, %qsa_sel) : [buffer]({sct}, buffer)",
    ] + sel))


_SPLIT_IDS = [0]


def _split_id():
    """A program-wide suffix for one split-select loop's names (one per QSA layer launch, in emission order)."""
    _SPLIT_IDS[0] += 1
    return _SPLIT_IDS[0] - 1


def attend_launches(layer, q="%q", gate="%gate", o="%o", t="%t", info="%info", tiles_kernel="@qsa_attend_tiles", ind="  "):
    """A QSA layer's sparse attention (after the dense attention of the layer ran on qsa_info): the sparse tokens' gated
    output rows of O. LAYER: the KV plane pair index the dense kernels use (K plane = 2 LAYER). TILES_KERNEL: the
    program's dual-target symbol of qsa_attend_tiles / qsa_attend_tiles_rdna4 (gen_llm's template pair)."""
    sig = "[buffer](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
    n = layer.lstrip("%")
    return "\n".join([
        f"{ind}kernel.launch @qsa_attend_split[%qsa_counts]({t}, %context, %pool, {layer}, %qsa_counts, %qsa_lists, %qsa_sel, {q}, "
        f"{info}, %origins, %arena, %pacc, %pml) : {sig}",
        f"{ind}kernel.launch @qsa_attend_combine[%qsa_counts]({t}, %qsa_counts, %qsa_lists, %pacc, %pml, {gate}, {o}) : "
        f"[buffer](index, buffer, buffer, buffer, buffer, buffer, buffer)",
        f"{ind}kernel.launch @qsa_attend_whole[%qsa_counts]({t}, %context, %pool, {layer}, %qsa_counts, %qsa_lists, %qsa_sel, {q}, "
        f"{info}, %origins, %arena, {gate}, {o}) : {sig}",
        # tiles: whole 16-token tiles, so only a pass of 16+ tokens has any (the WMMA kernel's launch assumes it: a drafter's
        # one-token pass, whose %t is a constant, would fail its target check)
        f"{ind}%qsa_tc16_{n} = index.constant 16 : index",
        f"{ind}%qsa_tl_{n} = index.cmp uge, {t}, %qsa_tc16_{n} : index",
        f"{ind}scf.if %qsa_tl_{n} {{",
        f"{ind}  kernel.launch @qsa_union[%qsa_counts]({t}, %context, %qsa_counts, %qsa_tiles, {info}, %qsa_sel, %qsa_scores, "
        f"%qsa_ulist) : [buffer](index, index, buffer, buffer, buffer, buffer, buffer, buffer)",
        f"{ind}  kernel.launch {tiles_kernel}[{t}]({t}, {layer}, %qsa_nosliding, %context, %pool, {q}, {gate}, {info}, %qsa_tiles, "
        f"%qsa_ulist, %origins, %arena, {o}) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, "
        f"buffer, buffer, buffer)",
        f"{ind}}}",
    ])


def arena_planes(n_qsa):
    """Extra pool-wide planes of the arena for N_QSA QSA layers (two per plane)."""
    return (n_qsa + 1) // 2


if __name__ == "__main__":
    import json
    import sys
    cfg = json.load(open(sys.argv[1]))
    geo = Geo(cfg)
    sys.stdout.write(kernels(geo, tests="--tests" in sys.argv))   # both twins: the module needs @rdna3 / @rdna4 targets
