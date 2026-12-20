"""choice qsa.cache.compact (gen_qsa.py COMPACT CACHE): the storage program of a compact QSA indexer cache (build.py)."""


def compact_storage(text, kv_layers, pos_bytes, index_planes, qsa_pos, qsa_layers, mtp_layers):
    """The storage program of a compact QSA cache: the target's KV planes, then one compact plane per QSA layer (a second cache
    region: allocation 1 after the KV planes, page bytes 16 x QSA_POS); the drafter's KV planes and its compact plane (allocation 9).
    TEXT: the storage program build.py generated with INDEX_PLANES whole indexer planes (two QSA layers per plane) after the
    2 x KV_LAYERS KV planes of POS_BYTES; QSA_POS: compact bytes per position; QSA_LAYERS: compact planes; MTP_LAYERS: the MTP
    drafter's layer count (its KV planes plus one indexer plane), None without one."""
    nq = qsa_layers
    def sub(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    sub(text.split("\n", 1)[0] + "\n", f"// Target cache: {2 * kv_layers} KV planes (K and V per attention layer) of pool x {pos_bytes} bytes, then {nq} "
        f"compact QSA planes of pool x {qsa_pos} bytes.\n")
    sub(f"  %plane_count = scalar.constant {2 * kv_layers + index_planes} : i64\n", f"  %plane_count = scalar.constant {2 * kv_layers} : i64\n")
    sub("  %pool_bytes = scalar.muli %plane_bytes, %plane_count : i64\n", f"""  %target_kv_bytes = scalar.muli %plane_bytes, %plane_count : i64
  %qsa_position_bytes = scalar.constant {qsa_pos} : i64
  %qsa_plane_bytes = scalar.muli %pool, %qsa_position_bytes : i64
  %target_qsa_planes = scalar.constant {nq} : i64
  %target_qsa_bytes = scalar.muli %qsa_plane_bytes, %target_qsa_planes : i64
  %pool_bytes = scalar.addi %target_kv_bytes, %target_qsa_bytes : i64
""")
    region = lambda pfx, alloc, at, start, planes: f"""  %{pfx}_region_at = index.constant {at} : offset
  %{pfx}_region = buffer.view %geometry[%{pfx}_region_at] : buffer -> view<5xi64>
  view.store {alloc}, %{pfx}_region[0] : i64, view<5xi64>
  view.store {start}, %{pfx}_region[1] : i64, view<5xi64>
  view.store {planes}, %{pfx}_region[2] : i64, view<5xi64>
  view.store %qsa_plane_bytes, %{pfx}_region[3] : i64, view<5xi64>
  view.store %qsa_page_bytes, %{pfx}_region[4] : i64, view<5xi64>
"""
    target = f"  %qsa_page_bytes = scalar.constant {16 * qsa_pos} : i64\n" + region("target_qsa", "%c1_i64", 104, "%target_kv_bytes", "%target_qsa_planes")
    if "%geometry_two = index.constant 144 : offset" not in text:   # no drafter: one more region record
        sub("  %geometry_bytes = index.constant 104 : offset\n", "  %geometry_bytes = index.constant 144 : offset\n")
        sub("  view.store %block_bytes, %geometry_view[12] : i64, view<13xi64>\n",
            "  view.store %block_bytes, %geometry_view[12] : i64, view<13xi64>\n" + target)
        return text
    assert mtp_layers, "compact QSA planes with an MTP drafter only"
    sub("  %geometry_one = index.constant 104 : offset\n  %geometry_two = index.constant 144 : offset\n"
        "  %geometry_bytes = scf.select %on, %geometry_two, %geometry_one : offset\n",
        "  %geometry_target = index.constant 144 : offset\n  %geometry_draft = index.constant 224 : offset\n"
        "  %geometry_bytes = scf.select %on, %geometry_draft, %geometry_target : offset\n")
    sub("  // second cache region: the drafter's K/V planes (allocation 9), same page geometry\n",
        target + "  // the drafter's KV planes, then its compact QSA plane (allocation 9)\n")
    sub("    %region_at = index.constant 104 : offset\n", "    %region_at = index.constant 144 : offset\n")
    sub("    view.store %draft_block_bytes, %region[4] : i64, view<5xi64>\n", "    view.store %draft_block_bytes, %region[4] : i64, view<5xi64>\n"
        + "\n".join("  " + l if l else l for l in region("draft_qsa", "%c9_i64", 184, "%draft_kv_bytes", "%c1_i64").split("\n")))
    planes = 2 * mtp_layers
    sub(f"  %draft_planes = scalar.constant {planes + 1} : i64\n", f"  %draft_planes = scalar.constant {planes} : i64\n")
    sub("  %draft_bytes = scalar.muli %draft_plane_bytes, %draft_planes : i64\n",
        "  %draft_kv_bytes = scalar.muli %draft_plane_bytes, %draft_planes : i64\n  %draft_bytes = scalar.addi %draft_kv_bytes, %qsa_plane_bytes : i64\n")
    sub(f"draft K/V ({planes + 1} planes over the pool's\n  // page ids)", f"draft K/V ({planes} planes over the pool's\n  // page ids) and compact QSA plane")
    return text
