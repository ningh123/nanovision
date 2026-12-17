"""Capability-pack loading and validation.

A pack bundles model-stage config, rule templates and family requirements
into one installable unit:

    <pack_id>/
      pack.json          # manifest
      templates/*.json   # rule template documents (full documents)
      README.md

Built-in packs live in ``nanovision/plugins/builtin/<pack_id>/``; external
packs are scanned from ``settings.plugin_dir`` (``NV_PLUGIN_DIR``)
subdirectories with the same layout. Invalid packs never raise: the loader
returns them as error entries (``{"id", "path", "error"}``) so ``GET /packs``
can surface the problem and apply refuses by id.

``load_packs`` exposes packs as parsed data only — template registration into
the rules template store happens at apply time (lazy import in
``server/api_packs.py``), so this module never imports the rules package.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

BUILTIN_DIR = Path(__file__).parent / "builtin"

_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")

_REQUIRED_FIELDS = ("id", "name", "version", "template_ids")


@dataclass(frozen=True)
class Pack:
    """A parsed, validated capability pack (manifest + template documents)."""

    id: str
    name: str
    version: str
    description: str
    categories: tuple[str, ...]
    stages: tuple[dict, ...]
    labels: dict[str, list[str]]
    template_ids: tuple[str, ...]
    metrics: tuple[str, ...]
    requirements: dict[str, Any]
    templates: tuple[dict, ...]
    path: str
    source: str  # "builtin" | "external"
    needs_zone_by_template: dict[str, bool] = field(default_factory=dict)

    def manifest_dict(self) -> dict[str, Any]:
        """API-facing manifest (plus ``source``/``path``/``templates_count``)."""
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "categories": list(self.categories),
            "stages": [dict(s) for s in self.stages],
            "labels": {k: list(v) for k, v in self.labels.items()},
            "template_ids": list(self.template_ids),
            "metrics": list(self.metrics),
            "requirements": dict(self.requirements),
            "source": self.source,
            "path": self.path,
            "templates_count": len(self.templates),
        }


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    """Parse a JSON file; returns ``(data, None)`` or ``(None, error)``."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"cannot read {path.name}: {exc}"
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, f"{path.name} is not valid JSON: {exc}"


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _validate_stage(stage: Any, index: int) -> str | None:
    """Structural check of one manifest stage; returns an error message or None."""
    if not isinstance(stage, dict):
        return f"stages[{index}] must be an object"
    if not isinstance(stage.get("name"), str) or not stage["name"].strip():
        return f"stages[{index}].name must be a non-empty string"
    if not isinstance(stage.get("model"), str) or not stage["model"].strip():
        return f"stages[{index}].model must be a non-empty string"
    conf = stage.get("confidence")
    if conf is not None and (
        not isinstance(conf, (int, float)) or isinstance(conf, bool) or not 0.0 < float(conf) <= 1.0
    ):
        return f"stages[{index}].confidence must be a number in (0, 1]"
    classes = stage.get("classes")
    if classes is not None and not _is_str_list(classes):
        return f"stages[{index}].classes must be a list of strings"
    return None


def _validate_template_doc(doc: Any, filename: str) -> str | None:
    """Structural check of one template document (the rule-template shape)."""
    if not isinstance(doc, dict):
        return f"{filename}: template document must be an object"
    for key in ("id", "type", "name"):
        value = doc.get(key)
        if not isinstance(value, str) or not value.strip():
            return f"{filename}: template {key!r} must be a non-empty string"
    defaults = doc.get("defaults")
    if defaults is not None and not isinstance(defaults, dict):
        return f"{filename}: template 'defaults' must be an object"
    zones = doc.get("zones")
    if zones is not None and not isinstance(zones, list):
        return f"{filename}: template 'zones' must be a list"
    needs_zone = doc.get("needs_zone")
    if needs_zone is not None and not isinstance(needs_zone, bool):
        return f"{filename}: template 'needs_zone' must be a boolean"
    return None


def load_pack(
    dirpath: Path, source: str, reserved_template_ids: frozenset[str] | None = None
) -> tuple[Pack | None, str | None]:
    """Load and validate one pack directory.

    Returns ``(Pack, None)`` on success or ``(None, error_message)`` when the
    pack is invalid. ``reserved_template_ids`` are template ids already owned
    by built-in packs (external packs may not shadow them).
    """
    dirpath = Path(dirpath)
    if not dirpath.is_dir():
        return None, f"not a directory: {dirpath}"
    manifest, err = _read_json(dirpath / "pack.json")
    if err is not None:
        return None, err
    if not isinstance(manifest, dict):
        return None, "pack.json must be an object"

    errors: list[str] = []
    for key in _REQUIRED_FIELDS:
        if key not in manifest:
            errors.append(f"missing field: {key}")
    if errors:
        return None, "; ".join(errors)

    pack_id = manifest["id"]
    if not isinstance(pack_id, str) or not _PACK_ID_RE.match(pack_id):
        return None, f"invalid pack id: {pack_id!r}"
    if not isinstance(manifest["name"], str) or not manifest["name"].strip():
        return None, "name must be a non-empty string"
    if not isinstance(manifest["version"], str) or not manifest["version"].strip():
        return None, "version must be a non-empty string"
    template_ids = manifest["template_ids"]
    if not _is_str_list(template_ids):
        return None, "template_ids must be a list of strings"
    if len(set(template_ids)) != len(template_ids):
        errors.append("duplicate template_ids in manifest")
    if source == "external" and reserved_template_ids:
        shadow = sorted(reserved_template_ids & set(template_ids))
        if shadow:
            errors.append(f"template_ids reserved by builtin packs: {', '.join(shadow)}")

    categories = manifest.get("categories", [])
    if not _is_str_list(categories):
        errors.append("categories must be a list of strings")

    stages_raw = manifest.get("stages", [])
    if not isinstance(stages_raw, list):
        errors.append("stages must be a list")
        stages_raw = []
    stages: list[dict] = []
    stage_names: set[str] = set()
    for i, stage in enumerate(stages_raw):
        stage_err = _validate_stage(stage, i)
        if stage_err is not None:
            errors.append(stage_err)
            continue
        stage = dict(stage)
        name = stage["name"]
        if name in stage_names:
            errors.append(f"duplicate stage name: {name!r}")
        stage_names.add(name)
        stages.append(stage)

    labels = manifest.get("labels", {})
    if not isinstance(labels, dict) or not all(
        isinstance(k, str) and _is_str_list(v) for k, v in labels.items()
    ):
        errors.append("labels must be an object mapping stage names to string lists")
        labels = {}

    metrics = manifest.get("metrics", [])
    if not _is_str_list(metrics):
        errors.append("metrics must be a list of strings")

    requirements = manifest.get("requirements", {})
    if not isinstance(requirements, dict):
        errors.append("requirements must be an object")
        requirements = {}

    # -- template documents -------------------------------------------------
    templates: list[dict] = []
    needs_zone_by_template: dict[str, bool] = {}
    seen_doc_ids: set[str] = set()
    templates_dir = dirpath / "templates"
    if templates_dir.is_dir():
        for path in sorted(templates_dir.glob("*.json")):
            doc, doc_err = _read_json(path)
            if doc_err is not None:
                errors.append(doc_err)
                continue
            doc_err = _validate_template_doc(doc, path.name)
            if doc_err is not None:
                errors.append(doc_err)
                continue
            doc_id = doc["id"]
            if doc_id in seen_doc_ids:
                errors.append(f"duplicate template id in pack: {doc_id!r}")
            seen_doc_ids.add(doc_id)
            if doc_id not in template_ids:
                errors.append(
                    f"template file {path.name} declares {doc_id!r} "
                    f"which is not listed in template_ids"
                )
            if source == "external" and reserved_template_ids and doc_id in reserved_template_ids:
                errors.append(f"template id {doc_id!r} is reserved by builtin packs")
            templates.append(doc)
            needs_zone_by_template[doc_id] = bool(doc.get("needs_zone", not doc.get("zones")))
    elif template_ids:
        errors.append("template_ids declared but no templates/ directory found")

    missing = [tid for tid in template_ids if tid not in seen_doc_ids]
    if missing:
        errors.append(f"unknown template reference(s), no document found: {', '.join(missing)}")

    if errors:
        return None, "; ".join(errors)

    pack = Pack(
        id=pack_id,
        name=manifest["name"],
        version=manifest["version"],
        description=str(manifest.get("description", "")),
        categories=tuple(categories),
        stages=tuple(stages),
        labels={str(k): list(v) for k, v in labels.items()},
        template_ids=tuple(template_ids),
        metrics=tuple(metrics),
        requirements=dict(requirements),
        templates=tuple(templates),
        path=str(dirpath),
        source=source,
        needs_zone_by_template=needs_zone_by_template,
    )
    return pack, None


def _iter_pack_dirs(root: Path) -> list[Path]:
    """Pack candidate directories under ``root`` (skip hidden/pycache entries)."""
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def load_packs(plugin_dir: str | None = None) -> tuple[list[Pack], list[dict[str, str]]]:
    """Load builtin packs + external packs from ``plugin_dir``.

    Returns ``(packs, errors)``; ``errors`` entries are
    ``{"id": <dir or manifest id>, "path": ..., "error": ...}``. Invalid packs
    are reported, never raised.
    """
    packs: list[Pack] = []
    errors: list[dict[str, str]] = []

    for path in _iter_pack_dirs(BUILTIN_DIR):
        pack, err = load_pack(path, "builtin")
        if pack is None:
            errors.append({"id": path.name, "path": str(path), "error": err or "invalid pack"})
            log.error("builtin pack %s is invalid: %s", path.name, err)
        else:
            packs.append(pack)
    reserved = frozenset(tid for p in packs for tid in p.template_ids)

    if plugin_dir:
        ext_root = Path(plugin_dir)
        if not ext_root.is_dir():
            errors.append(
                {
                    "id": str(ext_root),
                    "path": str(ext_root),
                    "error": "NV_PLUGIN_DIR does not exist or is not a directory",
                }
            )
        else:
            for path in _iter_pack_dirs(ext_root):
                pack, err = load_pack(path, "external", reserved_template_ids=reserved)
                if pack is None:
                    errors.append(
                        {"id": path.name, "path": str(path), "error": err or "invalid pack"}
                    )
                    log.warning("external pack %s is invalid: %s", path, err)
                else:
                    packs.append(pack)
    return packs, errors


def get_pack(
    pack_id: str, plugin_dir: str | None = None
) -> tuple[Pack | None, list[dict[str, str]]]:
    """Find one pack by id (builtin first, then external). Returns (pack, errors)."""
    packs, errors = load_packs(plugin_dir)
    for pack in packs:
        if pack.id == pack_id:
            return pack, errors
    return None, errors
