"""Experimental (PLE_STREAM=1): read Gemma-3n/4 per-layer-embedding rows from the checkpoint file each epoch
instead of binding the resident per_layer_token_embd table (hrx-loom >= 0.3: parameters.file +
experimental.hal.file read_indirect).

Per epoch the controller runs a small request stage (one 64-byte linear HAL file record per token slot: the
token's whole PLE row, every layer), reads those rows from the GGUF into a staging region of the residual
allocation, joins the read, then runs the unchanged target stage, whose g_ple_prep reads the staged row of its
token slot instead of the table row of its token id. The table is never bound, so it is never made resident.

Staging region: residual bytes [tp * R, tp * R + t * row) (R: the residual row bytes) where t is the stage's token count and
tp is t rounded up to 64 (the largest residual extent a stage uses); the residual allocation grows by
maximum * row + 64 * R. Request records live in a cached-host root declared at preparation
(u64 count at 0, records at 64). The controller moves to the explicit HAL ownership contract (ptr<@HalBuffer>),
which read_indirect requires; the text service stays at ABI version 1.

usage: ple_stream.py PACKAGE   (patches PACKAGE/program in place; build.py calls it when PLE_STREAM=1)
"""
import re
import sys
from pathlib import Path

# parameters.file, experimental.hal.file, prepare.host_storage, runner.fence/join and ptr<@HalBuffer>: hrx-loom >= 0.3.

# Control state: the generated header is [0, 2048) (its layout differs by drafter: gated verify, DFlash ...), then 32-byte
# sampling records per row. The header grows to HEADER bytes; [2048, HEADER) belongs to this transform only.
OLD_HEADER, HEADER = 2048, 2688
CONTROL_AT = 2048   # (checkpoint source, request root ordinal), i32 each
TABLE_AT = 2112     # [2112, 2624): request stage per packing shape, i32


def sub1(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"ple_stream: {what}: expected one match, found {n}")
    return text.replace(old, new)


def patch_llm(llm, hidden_bytes):
    m = re.search(r'kernel\.def export\("g_ple_prep"\) @g_ple_prep\(%tokens: index\) \{.*?\n  kernel\.return\n\}\n', llm, re.S)
    if not m:
        raise SystemExit("ple_stream: no g_ple_prep kernel (not a PLE model?)")
    prep = m.group(0)
    launch = re.search(r'\} launch\((.*?)\) \{\n', prep).group(1)
    vision = "%meta: buffer" in launch
    row = int(re.search(r'%row_bytes = index\.constant (\d+) : offset', prep).group(1))
    # the token id resolution (vision placeholders, clamping) is copied verbatim into the request kernel
    ids = prep[prep.index("  %ids_view = buffer.view"):prep.index("  %id = index.cast %bounded : i32 to index\n")]
    ids += "  %id = index.cast %bounded : i32 to index\n"
    stage_base = (f"  %pt_a = index.add %tokens, %c63s : index\n  %pt_b = index.div %pt_a, %c64s : index\n"
                  f"  %pt = index.mul %pt_b, %c64s : index\n  %hid_bytes = index.constant {hidden_bytes} : offset\n"
                  f"  %stage_base = index.scale %pt, %hid_bytes : index, offset -> offset\n")
    consts = "  %c63s = index.constant 63 : index\n  %c64s = index.constant 64 : index\n"
    new_prep = sub1(prep, "  %row_origin = index.scale %id, %row_bytes : index, offset -> offset\n",
                    consts + stage_base + "  %slot_origin = index.scale %token, %row_bytes : index, offset -> offset\n"
                    "  %row_origin = index.add %stage_base, %slot_origin : offset\n", "g_ple_prep row origin")
    meta_arg = ", %meta: buffer" if vision else ""
    req = f'''
kernel.def export("g_ple_req") @g_ple_req(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%tokens_arg: index, %ids: buffer{meta_arg}, %req: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
{consts}{ids}  %row_bytes = index.constant {row} : offset
{stage_base}  %file_off = index.scale %id, %row_bytes : index, offset -> offset
  %slot_off = index.scale %token, %row_bytes : index, offset -> offset
  %buf_off = index.add %stage_base, %slot_off : offset
  %w0 = index.cast %file_off : offset to i64
  %w1 = index.cast %buf_off : offset to i64
  %w2 = scalar.constant {row} : i64
  %lead = index.cmp eq, %lane, %c0 : index
  scf.if %lead {{
    %rec_at = index.constant 64 : offset
    %recs = buffer.view %req[%rec_at] : buffer -> view<[%tokens]x8xi64>
    view.store %w0, %recs[%token, 0] : i64, view<[%tokens]x8xi64>
    view.store %w1, %recs[%token, 1] : i64, view<[%tokens]x8xi64>
    view.store %w2, %recs[%token, 2] : i64, view<[%tokens]x8xi64>
    %first = index.cmp eq, %token, %c0 : index
    scf.if %first {{
      %count_view = buffer.view %req[%zero] : buffer -> view<1xi64>
      %count = index.cast %tokens : index to i64
      view.store %count, %count_view[0] : i64, view<1xi64>
    }}
  }}
  kernel.return
}}
'''
    llm = llm.replace(prep, new_prep + req)
    # the target stages: no table binding; g_ple_prep reads the residual's staging region
    tab = re.findall(r'  %ple_table = command\.parameter %weights, "per_layer_token_embd\.weight" : (view<\d+xi8>)\n', llm)
    if not tab:
        raise SystemExit("ple_stream: no per_layer_token_embd binding")
    vt = tab[0]
    llm = re.sub(r'  %ple_table = command\.parameter %weights, "per_layer_token_embd\.weight" : view<\d+xi8>\n', "", llm)
    # g_ple_prep reads the staged rows from the buffer the controller reads them into: the residual allocation, the command's
    # second launch binding (after %weights). Its name differs by drafter (%h with MTP, %features with DFlash, whose residual
    # rows also carry the tapped layers); a stage-local scratch of the same name would read garbage.
    old_tail = ", %pp, %ple_norm, %ple) : [index](index, buffer, buffer, " + vt
    plain_tail = ", %pp, %ple_norm, %ple) : [index](index, buffer, " + vt
    out, pos, n = [], 0, 0
    for m in re.finditer(r'^command\.def [^\n]*?@\w+\(\) launch\(([^)]*)\) \{\n', llm, re.M):
        end = llm.find("\ncommand.def ", m.end())
        end = len(llm) if end < 0 else end
        body = llm[m.end():end]
        if "%ple_table" not in body:
            continue
        params = [a.split(":")[0].strip() for a in m.group(1).split(",")]
        if len(params) < 2 or params[0] != "%weights":
            raise SystemExit(f"ple_stream: unexpected launch bindings {params[:3]} around g_ple_prep")
        res = params[1]
        k = body.count("%ple_table" + old_tail)
        body = body.replace("%ple_table" + old_tail, res + ", %pp, %ple_norm, %ple) : [index](index, buffer, buffer, buffer")
        if not vision:
            k += body.count("%ple_table" + plain_tail)
            body = body.replace("%ple_table" + plain_tail, res + ", %pp, %ple_norm, %ple) : [index](index, buffer, buffer")
        out += [llm[pos:m.end()], body]
        pos, n = end, n + k
    llm = "".join(out) + llm[pos:]
    if n < 1 or "%ple_table" in llm:
        raise SystemExit(f"ple_stream: g_ple_prep launches not rewritten ({n})")
    mid = ", %metadata" if vision else ""
    mty = ", buffer" if vision else ""
    llm += f'''
// PLE_STREAM: the epoch's file-read requests (one record per token slot), consumed by experimental.hal.file read_indirect.
command.def public target(@device) @llm_ple_requests() launch(%metadata: buffer, %tokens: buffer, %requests: buffer) {{
  %t = config.get @llm.tokens : index
  kernel.launch @g_ple_req[%t](%t, %tokens{mid}, %requests) : [index](index, buffer{mty}, buffer)
  command.return
}}
'''
    return llm, row


def patch_storage(storage, row):
    old = "  %residual_bytes = scalar.muli %maximum, %hidden_row : i64\n"
    new = (f"  %ple_row_bytes = scalar.constant {row} : i64\n  %ple_slack_rows = scalar.constant 64 : i64\n"
           "  %staged_row = scalar.addi %hidden_row, %ple_row_bytes : i64\n"
           "  %residual_main = scalar.muli %maximum, %staged_row : i64\n"
           "  %residual_slack = scalar.muli %ple_slack_rows, %hidden_row : i64\n"
           "  %residual_bytes = scalar.addi %residual_main, %residual_slack : i64\n")
    return sub1(storage, old, new, "residual size")


def patch_prepare(prep):
    prep = sub1(prep, 'func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)\n',
                'func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)\n\n'
                'func.decl import("prepare", "host_storage") @ple_declare_requests(%bytes: i64, %alignment: i64) -> (i32)\n\n'
                '// "llm_ple_requests"\nglobal.rodata.def @ple_root = bytes("' + b"llm_ple_requests".hex() + '")\n',
                "prepare imports")
    old = "  %smaller = scalar.cmpi ult, %maximum, %prefill : i64\n"
    new = f'''  // PLE_STREAM: one request stage per packing shape (its stage id in the table at TABLE_AT), the request root
  // (u64 count, then 64-byte records from byte 64), and the checkpoint source for parameters.file.
  %ple_root = global.load @ple_root : buffer
  %ple_table_at = index.constant {TABLE_AT} : offset
  %ple_stages = buffer.view %state[%ple_table_at] : buffer -> view<128xi32>
  scf.for %i = [%c0 to %count step %c1] {{
    %tokens = view.load %shape_view[%i, 0] : view<[%count]x2xi64> -> i64
    %tag = index.cast %i : index to i64
    %rstage = func.call @stage(%ple_root, %tag) : (buffer, i64) -> (i32)
    func.call @config_i64(%rstage, %tokens_key, %tokens) : (i32, buffer, i64)
    view.store %rstage, %ple_stages[%i] : i32, view<128xi32>
  }}
  %ple_record = scalar.constant 64 : i64
  %ple_records = scalar.muli %maximum, %ple_record : i64
  %ple_bytes = scalar.addi %ple_records, %ple_record : i64
  %ple_ordinal = func.call @ple_declare_requests(%ple_bytes, %ple_record) : (i64, i64) -> (i32)
  %ple_at = index.constant {CONTROL_AT} : offset
  %ple_view = buffer.view %state[%ple_at] : buffer -> view<2xi32>
  view.store %checkpoint, %ple_view[0] : i32, view<2xi32>
  view.store %ple_ordinal, %ple_view[1] : i32, view<2xi32>
'''
    prep = sub1(prep, f"  %control_bytes = index.constant {OLD_HEADER} : offset\n", f"  %control_bytes = index.constant {HEADER} : offset\n",
                "control header size")
    return sub1(prep, old, new + old, "prepare request stages")


DECLS = '''type.decl import("hal", "buffer") @HalBuffer

type.decl import("hal", "fence") @HalFence

type.decl import("hal", "file") @HalFile

'''


def explicit_hal(text):
    """The explicit ownership contract: serving and runner HAL arguments are borrowed ptr<@HalBuffer>."""
    return DECLS + text.replace("hal.buffer", "ptr<@HalBuffer>")


def patch_control(control):
    control = explicit_hal(control)
    for name in ("header", "sampling_header"):
        old = f"  %{name} = index.constant {OLD_HEADER} : offset\n"
        if old not in control:
            raise SystemExit(f"ple_stream: no %{name} = {OLD_HEADER} in control.loom")
        control = control.replace(old, f"  %{name} = index.constant {HEADER} : offset\n")
    control = sub1(control, 'func.decl import("runner") @execute_5(',
                   'func.decl import("runner") @execute_3(%stage: i32, %b0: ptr<@HalBuffer>, %b1: ptr<@HalBuffer>, %b2: ptr<@HalBuffer>) -> (i64)\n\n'
                   'func.decl import("runner", "fence") @ple_fence(%work: i64) -> (ref<@HalFence>)\n\n'
                   'func.decl import("runner", "join") @ple_join(%ready: ptr<@HalFence>)\n\n'
                   'func.decl import("storage", "buffer") @ple_request_storage(%ordinal: i32) -> (ref<@HalBuffer>)\n\n'
                   'func.decl import("parameters", "file") @ple_parameter_file(%source: i32, %key: buffer) -> (ref<@HalFile>, i64, i64)\n\n'
                   'func.decl import("experimental.hal.file", "read_indirect") @ple_read_indirect(%files: view<1xptr<@HalFile>> {access = read}, %file_windows: view<2xi64> {access = read}, %buffers: view<1xptr<@HalBuffer>> {access = read}, %buffer_windows: view<2xi64> {access = read}, %wait: ptr<@HalFence>, %records: ptr<@HalBuffer>, %records_offset: i64, %records_length: i64, %count: ptr<@HalBuffer>, %count_offset: i64) -> (ref<@HalFence>)\n\n'
                   'func.decl import("runner") @execute_5(', "control imports")
    m = re.search(r"func\.def public @epoch\(.*?\n  %target = scf\.if %verify -> \(i64\) \{\n", control, re.S)
    if not m:
        raise SystemExit("ple_stream: no @epoch target dispatch")
    anchor = "  %target = scf.if %verify -> (i64) {\n"
    read = f'''  // PLE_STREAM: request records for this epoch's token slots (after the proposal wrote the draft ids), then one
  // finite file read of every slot's PLE row into the residual staging region, joined before the target stage.
  %ple_at = index.constant {CONTROL_AT} : offset
  %ple_view = buffer.view %control_state[%ple_at] : buffer -> view<2xi32>
  %ple_source = view.load %ple_view[0] : view<2xi32> -> i32
  %ple_ordinal = view.load %ple_view[1] : view<2xi32> -> i32
  %ple_table_at = index.constant {TABLE_AT} : offset
  %ple_stages = buffer.view %control_state[%ple_table_at] : buffer -> view<128xi32>
  %ple_stage = view.load %ple_stages[@@SHAPE@@] : view<128xi32> -> i32
  %ple_requests = func.call @ple_request_storage(%ple_ordinal) : (i32) -> (ref<@HalBuffer>)
  %ple_req = ref.borrow %ple_requests : ref<@HalBuffer> -> ptr<@HalBuffer>
  %ple_work = func.call @execute_3(%ple_stage, %metadata, %tokens, %ple_req) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
  %ple_produced = func.call @ple_fence(%ple_work) : (i64) -> (ref<@HalFence>)
  %ple_wait = ref.borrow %ple_produced : ref<@HalFence> -> ptr<@HalFence>
  %ple_key = buffer.constant utf8("per_layer_token_embd.weight") : buffer
  %ple_file, %ple_file_offset, %ple_file_length = func.call @ple_parameter_file(%ple_source, %ple_key) : (i32, buffer) -> (ref<@HalFile>, i64, i64)
  %ple_file_ptr = ref.borrow %ple_file : ref<@HalFile> -> ptr<@HalFile>
  %ple_files = view.alloca<private> : view<1xptr<@HalFile>>
  %ple_file_windows = view.alloca<private> : view<2xi64>
  %ple_buffers = view.alloca<private> : view<1xptr<@HalBuffer>>
  %ple_buffer_windows = view.alloca<private> : view<2xi64>
  view.store %ple_file_ptr, %ple_files[0] : ptr<@HalFile>, view<1xptr<@HalFile>>
  view.store %ple_file_offset, %ple_file_windows[0] : i64, view<2xi64>
  view.store %ple_file_length, %ple_file_windows[1] : i64, view<2xi64>
  view.store %residual, %ple_buffers[0] : ptr<@HalBuffer>, view<1xptr<@HalBuffer>>
  %ple_c0 = scalar.constant 0 : i64
  %ple_rest = scalar.constant -1 : i64
  view.store %ple_c0, %ple_buffer_windows[0] : i64, view<2xi64>
  view.store %ple_rest, %ple_buffer_windows[1] : i64, view<2xi64>
  %ple_layout_at = index.constant 88 : offset
  %ple_layout = buffer.view %control_state[%ple_layout_at] : buffer -> view<5xi64>
  %ple_maximum = view.load %ple_layout[0] : view<5xi64> -> i64
  %ple_record = scalar.constant 64 : i64
  %ple_records_length = scalar.muli %ple_maximum, %ple_record : i64
  %ple_ready = func.call @ple_read_indirect(%ple_files, %ple_file_windows, %ple_buffers, %ple_buffer_windows, %ple_wait, %ple_req, %ple_record, %ple_records_length, %ple_req, %ple_c0) : (view<1xptr<@HalFile>>, view<2xi64>, view<1xptr<@HalBuffer>>, view<2xi64>, ptr<@HalFence>, ptr<@HalBuffer>, i64, i64, ptr<@HalBuffer>, i64) -> (ref<@HalFence>)
  ref.release %ple_produced : ref<@HalFence>
  ref.release %ple_file : ref<@HalFile>
  ref.release %ple_requests : ref<@HalBuffer>
  %ple_ready_ptr = ref.borrow %ple_ready : ref<@HalFence> -> ptr<@HalFence>
  func.call @ple_join(%ple_ready_ptr) : (ptr<@HalFence>)
  ref.release %ple_ready : ref<@HalFence>
'''
    # the shape whose target stage runs: a gated verify (occupancy gate) runs the anchors-only shape %eff_index
    read = read.replace("@@SHAPE@@", "%eff_index" if "  %eff_index = " in m.group(0) else "%shape_index")
    start = m.end() - len(anchor)
    return control[:start] + read + control[start:]


def kernel_cases(cfg, cases, out, ks="", llm_text=None):
    """make_kernel_tests.py: the @ple_prep case reads its rows from a staging buffer laid out as the streamed program's
    residual region (base tp * residual row bytes, one row per token slot), and a @ple_requests case checks g_ple_req's count and
    records against numpy."""
    import numpy as np
    i = next((k for k, c in enumerate(cases) if re.match(r"\s*check\.case public @ple_prep \{", c)), None)
    if i is None:
        return cases
    ids = np.load(f"{out}/p_ids{ks}.npy"); tab = np.load(f"{out}/p_tab{ks}.npy", mmap_mode="r").reshape(-1)
    t, row = len(ids), tab.size // cfg["vocab"]
    # the residual row stride the patched kernels use (hidden * 4, times the tapped layers with DFlash)
    m = re.search(r"%hid_bytes = index\.constant (\d+) : offset", llm_text or "")
    base = -(-t // 64) * 64 * (int(m.group(1)) if m else cfg["hidden"] * 4)
    stage = np.zeros(base + t * row, np.int8)
    for s, v in enumerate(ids.tolist()):   # Python ints: id * row passes 2**31 on Bolt's Q8_0 table (262143 * 11424)
        stage[base + s * row:base + (s + 1) * row] = tab[v * row:(v + 1) * row]
    np.save(f"{out}/p_stage{ks}.npy", stage)
    old_ty, new_ty = f"tensor<{tab.size}xi8>", f"tensor<{stage.size}xi8>"
    c = cases[i].replace(f'path("p_tab{ks}.npy") : {old_ty}', f'path("p_stage{ks}.npy") : {new_ty}')
    c = c.replace(f"tensor<{t}xi32>, tensor<4xi32>, {old_ty}", f"tensor<{t}xi32>, tensor<4xi32>, {new_ty}")
    c = c.replace(f"tensor<{t}xi32>, {old_ty}", f"tensor<{t}xi32>, {new_ty}")
    assert old_ty not in c and "p_stage" in c, "ple_stream: @ple_prep case not rewritten"
    cases[i] = c
    vis = "%meta" in c
    rec = np.zeros((1 + t) * 8, np.int64)
    rec[0] = t
    for s, v in enumerate(ids):
        rec[8 + 8 * s:8 + 8 * s + 3] = (int(v) * row, base + s * row, row)
    np.save(f"{out}/p_req{ks}.npy", rec.view(np.int8))
    n = rec.size * 8
    meta = "\n  %meta = check.generate.fill value(0) : tensor<4xi32>" if vis else ""
    cases.append(f"""check.case public @ple_requests {{
  %t = check.literal value({t}) : index
  %ids = check.file.read.npy path("p_ids{ks}.npy") : tensor<{t}xi32>{meta}
  %req = check.generate.fill value(0) : tensor<{n}xi8>
  %e = check.file.read.npy path("p_req{ks}.npy") : tensor<{n}xi8>
  kernel.launch @g_ple_req[%t](%t, %ids{", %meta" if vis else ""}, %req) : [index](index, tensor<{t}xi32>{", tensor<4xi32>" if vis else ""}, tensor<{n}xi8>)
  check.expect.equal actual(%req) expected(%e) : tensor<{n}xi8>
  check.return
}}
""")
    return cases


def main(pkg):
    """Patches every file in memory first, then writes them: a failed match leaves the package untouched."""
    p = Path(pkg) / "program"
    files = {n: (p / n).read_text() for n in ("llm.loom", "storage.loom", "prepare.loom", "control.loom")}
    hidden = int(re.search(r"%hidden_row = scalar\.constant (\d+) : i64", files["storage.loom"]).group(1))
    files["llm.loom"], row = patch_llm(files["llm.loom"], hidden)
    files["storage.loom"] = patch_storage(files["storage.loom"], row)
    files["prepare.loom"] = patch_prepare(files["prepare.loom"])
    files["control.loom"] = patch_control(files["control.loom"])
    for n in ("service.loom", "vision_control.loom"):
        if (p / n).exists():
            files[n] = explicit_hal((p / n).read_text())
    for n, text in files.items():
        (p / n).write_text(text)
    print(f"ple_stream: per_layer_token_embd rows ({row} B/token) read per epoch with parameters.file + read_indirect")

if __name__ == "__main__":
    main(sys.argv[1])
