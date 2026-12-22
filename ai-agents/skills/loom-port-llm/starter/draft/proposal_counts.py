"""Enable SDK 0.3 proposal accounting on generated single-packet speculative controllers.

build.py applies it to every drafted package pinned to 0.3+; loom-migrate/scripts/sdk030_proposal_counts.py to older packages."""
import argparse
import json
from pathlib import Path
import re


EMITTED = "    view.store %emitted, %out[%sb, 1] : i32, view<[%spans]x10xi32>"
# The last token slot is free for fewer than eight outputs. Eight outputs require
# all seven candidate positions, so the publisher can recover that count directly.
COUNT = """
    %c8_p9 = scalar.constant 8 : i32
    %lt8_p9 = scalar.cmpi ult, %emitted, %c8_p9 : i32
    scf.if %lt8_p9 {
      %nc_p9 = scf.if %spec -> (i32) {
        %lc_p9 = scalar.minui %length32, %credit32 : i32
        %gt1_p9 = scalar.cmpi ugt, %lc_p9, %c1_i32 : i32
        %sub_p9 = scalar.subi %lc_p9, %c1_i32 : i32
        %v_p9 = scf.select %gt1_p9, %sub_p9, %c0_i32 : i32
        scf.yield %v_p9 : i32
      } else {
        scf.yield %c0_i32 : i32
      }
      view.store %nc_p9, %out[%sb, 9] : i32, view<[%spans]x10xi32>
    }"""


DRAFT_KINDS = ("assist", "dflash", "mtp")


def wanted(draft, sdk, sdk_at_least):
    """build.py's gate: a drafted package (DRAFT_KINDS) on an SDK 0.3+ pin (sdk_pin.sdk_at_least)."""
    return bool(draft) and draft.get("kind") in DRAFT_KINDS and sdk_at_least(sdk, (0, 3))


def migrate(package):
    package = Path(package)
    cfg = json.loads((package / "llm_config.json").read_text(encoding="utf-8"))
    if (cfg.get("draft") or {}).get("kind") not in DRAFT_KINDS:
        return
    if cfg.get("family"):   # a family generator's templates (starter/<family>/) are written for their SDK pin: no generated controller to patch
        return
    apply(package / "program")


def apply(root):
    root = Path(root)
    llm, control, service = (root / name for name in ("llm.loom", "control.loom", "service.loom"))
    with_utf8 = {"encoding": "utf-8"}
    verifier, controller, roles = (p.read_text(**with_utf8) for p in (llm, control, service))
    publisher = Path(__file__).with_name("publish_epoch_pc.loom").read_text(**with_utf8).strip()
    pattern = r"func\.def public @(?:text|sequence)_publish_epoch_v1\([^\n]+\) \{\n[^\n]+\n  func.return\n\}"
    exports = re.findall(pattern, roles)
    if len(exports) != 2:
        raise ValueError("expected generated text and sequence ABI 1 publishers")
    if all("%proposal_counts: buffer" in role for role in exports):
        return
    if verifier.count(EMITTED) != 1 or "@g_spec_accept(" not in verifier or "@plain_publish_epoch(" not in controller:
        raise ValueError("unknown speculative result or publication layout")
    # A verifier may already write the count (a kit that took the verifier half of this change: Inkling-2-Mini t68);
    # then only the publisher is migrated.
    counted_verifier = verifier.count(EMITTED + COUNT) == 1 and verifier.count(COUNT) == 1
    declaration = re.search(r"^func\.decl @publish_epoch\([^\n]+\)$", roles, re.M)
    if not declaration or "@publish_epoch_pc(" in controller + roles or (COUNT in verifier and not counted_verifier):
        raise ValueError("unexpected or partially migrated publisher")
    counted_decl = declaration[0].replace("@publish_epoch(", "@publish_epoch_pc(")[:-1] + ", %proposal_counts: buffer)"
    roles = roles.replace(declaration[0], declaration[0] + "\n" + counted_decl)
    for role in exports:
        if role.count("%progress: buffer) {") != 1 or role.count("%progress) : (") != 1 or role.count("func.call @publish_epoch(") != 1:
            raise ValueError("unexpected ABI 1 publication signature")
        counted = role.replace("%progress: buffer) {", "%progress: buffer, %proposal_counts: buffer) {")
        counted = counted.replace("func.call @publish_epoch(", "func.call @publish_epoch_pc(")
        counted = counted.replace("%progress) : (", "%progress, %proposal_counts) : (").replace("buffer)\n  func.return", "buffer, buffer)\n  func.return")
        roles = roles.replace(role, counted)
    if not counted_verifier:
        llm.write_text(verifier.replace(EMITTED, EMITTED + COUNT), encoding="utf-8", newline="\n")
    control.write_text(controller.rstrip() + "\n\n" + publisher + "\n", encoding="utf-8", newline="\n")
    service.write_text(roles, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    migrate(parser.parse_args().package)
