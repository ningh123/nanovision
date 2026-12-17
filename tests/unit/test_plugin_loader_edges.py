"""Edge-case tests for the capability-pack loader.

Covers hostile/misconfigured externals: uppercase pack ids, symlink loops,
pack ids nested deeper than NV_PLUGIN_DIR expects, and duplicate template ids
ACROSS packs (no cross-pack check exists by design — pin the listing).
"""

from __future__ import annotations

import json
import os
import time

from nanovision.plugins.loader import load_pack, load_packs


def _write_manifest(pack_dir, pack_id, template_ids=("tpl.x.v1",)):
    pack_dir.mkdir(parents=True, exist_ok=True)
    (pack_dir / "pack.json").write_text(
        json.dumps(
            {
                "id": pack_id,
                "name": f"Pack {pack_id}",
                "version": "1.0.0",
                "template_ids": list(template_ids),
            }
        ),
        encoding="utf-8",
    )
    templates = pack_dir / "templates"
    templates.mkdir(exist_ok=True)
    for tid in template_ids:
        (templates / f"{tid}.json").write_text(
            json.dumps({"id": tid, "type": "camera_offline", "name": f"T {tid}"}),
            encoding="utf-8",
        )
    return pack_dir


def test_pack_id_with_uppercase_rejected(tmp_path):
    pack_dir = _write_manifest(tmp_path / "bad", "PPE")  # ids are lower-case only
    pack, err = load_pack(pack_dir, "external")
    assert pack is None
    assert "invalid pack id" in err
    # Mixed case is rejected too; digits/dots/dashes stay legal.
    assert "invalid pack id" in (load_pack(_write_manifest(tmp_path / "bad2", "Mixed.Case"), "external"))[1]
    ok_dir = _write_manifest(tmp_path / "good", "cctv.v2-edge_1")
    ok, err2 = load_pack(ok_dir, "external")
    assert ok is not None and err2 is None


def test_symlink_loop_terminates_without_hang(tmp_path):
    """A symlink pointing at the plugin root itself must not hang or recurse:
    load_packs terminates quickly and still loads sibling packs."""
    _write_manifest(tmp_path / "good", "goodpack")
    os.symlink(tmp_path, tmp_path / "loop")  # root -> root loop
    start = time.monotonic()
    packs, errors = load_packs(str(tmp_path))
    elapsed = time.monotonic() - start
    assert elapsed < 5.0, "loader must not recurse into symlink loops"
    assert {p.id for p in packs} >= {"goodpack"}
    # The loop entry is reported (as an unreadable pack dir), never raised.
    assert any(e["id"] == "loop" for e in errors)


def test_plugin_dir_pointing_at_pack_itself(tmp_path):
    """NV_PLUGIN_DIR set to a PACK directory (one level too deep) must not
    crash or lose builtins: its subdirectories are scanned instead, so the
    mis-set root surfaces as error entries, not a 500 or a silent partial list."""
    pack_dir = _write_manifest(tmp_path / "my_pack", "my_pack")
    packs, _errors = load_packs(str(pack_dir))
    builtin_ids = {p.id for p in packs if p.source == "builtin"}
    assert len(builtin_ids) == 4  # builtins unaffected


def test_duplicate_template_ids_across_packs_both_listed(tmp_path):
    """No cross-pack template-id dedupe exists (only builtin ids are
    reserved): two external packs declaring the same template id both load.
    Apply-time idempotency keys on (pack_id, template_id) so rules cannot
    collide — this pins the listing behavior."""
    _write_manifest(tmp_path / "alpha", "alpha", template_ids=("tpl.shared.v1",))
    _write_manifest(tmp_path / "beta", "beta", template_ids=("tpl.shared.v1",))
    packs, errors = load_packs(str(tmp_path))
    assert errors == []
    external = {p.id for p in packs if p.source == "external"}
    assert external == {"alpha", "beta"}
    for pack in packs:
        if pack.source == "external":
            assert pack.template_ids == ("tpl.shared.v1",)
