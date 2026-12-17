"""Capability-pack endpoints: list + apply.

``GET /packs``  -> manifests (+ ``installed``/``template_ids``), invalid
external packs surfaced under ``errors`` (never a 500).

``POST /packs/{pack_id}/apply`` -> per camera: merge pack stages into
``camera.analysis.stages`` idempotently (custom ``custom:*`` stage models get
replaced by ``model_path`` when given; otherwise the camera carries a
``stage_pending_model`` warning), then create rules from the pack's template
documents. Re-apply is idempotent per (``pack_id``, ``template_id``,
``camera``): EXISTING rules are kept untouched (``status: "kept"``); only new
rules are created, ``armed`` as requested, ``needs_zone`` true when the
template has no zones. ``dry_run: true`` returns the would-be plan without
writes (planned rules report ``status: "would_create"``).

Rule creation happens through the rules store (lazy import so this module
never imports the rules package at module import time); a template whose rule
type is not registered in this build (e.g. a family from a pack that is not
installed) fails per-template with ``status: "error"`` instead of failing the request.
Camera PATCH revision conflicts propagate to the app-level handler (409
envelope) — deliberately not caught here.
"""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends

from nanovision.cameras.registry import RevisionConflict
from nanovision.config import Settings
from nanovision.plugins.loader import Pack, get_pack, load_packs

from .auth import require_auth
from .deps import AppState, api_error, app_state, require_component

log = logging.getLogger(__name__)


def _as_bool(value: Any, name: str) -> bool | None:
    """Coerce a body flag to bool (bools and 'true'/'false'/0/1); None = invalid."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        return value.strip().lower() in ("true", "1")
    return None


def _clean_camera_ids(value: Any) -> tuple[list[str], str | None]:
    """Validate + dedupe the camera_ids list; returns (ids, error)."""
    if not isinstance(value, list) or not value:
        return [], "camera_ids must be a non-empty list of camera ids"
    cleaned: list[str] = []
    for camera_id in value:
        if not isinstance(camera_id, str) or not camera_id.strip():
            return [], "every camera id must be a non-empty string"
        if camera_id not in cleaned:
            cleaned.append(camera_id)
    return cleaned, None


def _plan_stages(pack: Pack, model_path: str | None) -> list[dict]:
    """Pack stages with ``custom:*`` models resolved via ``model_path``."""
    planned: list[dict] = []
    for stage in pack.stages:
        stage = dict(stage)
        model = str(stage.get("model", ""))
        if model_path and model.startswith("custom:"):
            stage["model"] = model_path
        planned.append(stage)
    return planned


def _stage_warnings(pack: Pack, model_path: str | None) -> list[str]:
    """``stage_pending_model`` warnings for custom stages left unresolved.

    ``model_path`` resolves every ``custom:*`` stage in the pack; without it
    the stage stays pending weights and the UI must prompt for the file.
    """
    warnings: list[str] = []
    for stage in pack.stages:
        model = str(stage.get("model", ""))
        if model.startswith("custom:") and not model_path:
            warnings.append(
                f"stage_pending_model: stage '{stage.get('name')}' needs weights "
                f"({model}); pass model_path to point at the trained file"
            )
    return warnings


def _merged_stages(camera: Any, pack: Pack, model_path: str | None):
    """Idempotent merge of pack stages into the camera's stage list.

    Returns ``(ordered_stages, changed)``. Existing stages with the same
    ``name`` are replaced by the pack version; new stages are appended in
    pack order; unrelated stages are preserved.
    """
    planned = _plan_stages(pack, model_path)
    merged = {str(s.get("name")): s for s in planned}
    existing = list(camera.analysis.model_dump().get("stages") or [])
    ordered: list[dict] = []
    seen: set[str] = set()
    for stage in existing:
        name = str(stage.get("name"))
        if name in merged and name not in seen:
            ordered.append(merged[name])
            seen.add(name)
    for stage in planned:
        name = str(stage.get("name"))
        if name not in seen:
            ordered.append(stage)
            seen.add(name)
    changed = json.dumps(existing, sort_keys=True, default=str) != json.dumps(
        ordered, sort_keys=True, default=str
    )
    return ordered, changed


def _builtin_template(template_id: str) -> dict | None:
    """Fallback template document from the rules template registry (lazy import)."""
    try:
        from nanovision.rules.templates import template_by_id
    except Exception:
        return None
    try:
        return template_by_id(template_id)
    except Exception:
        return None


def _rule_payload(template: dict, camera_id: str, pack: Pack, armed: bool) -> dict:
    """Rule-create payload from a template document merged with its defaults.

    Pack-provided defaults win over the (optional) built-in template registry
    entry so external packs stay authoritative for their own templates.
    """
    defaults = dict(template.get("defaults") or {})
    builtin = _builtin_template(template["id"])
    if builtin:
        builtin_defaults = builtin.get("defaults") or {}
        merged = {**builtin_defaults, **defaults}
        defaults = merged
    return {
        "name": template.get("name") or template["id"],
        "type": template["type"],
        "camera_id": camera_id,
        "enabled": True,
        "armed": bool(armed),
        "severity": defaults.get("severity", "medium"),
        "objects": list(defaults.get("objects", [])),
        "confidence": defaults.get("confidence", 0.5),
        "min_duration_seconds": defaults.get("min_duration_seconds", 0.0),
        "cooldown_seconds": defaults.get("cooldown_seconds", 30.0),
        "zones": list(defaults.get("zones", template.get("zones", []))),
        "params": dict(defaults.get("params", {})),
        "resolve_mode": defaults.get("resolve_mode", "manual"),
        "escalation": list(defaults.get("escalation", [])),
        "pack_id": pack.id,
        "template_id": template["id"],
    }


def build_router(settings: Settings) -> APIRouter:
    """Build the /packs router with token auth applied router-wide."""
    router = APIRouter(
        prefix="/packs", tags=["packs"], dependencies=[Depends(require_auth(settings))]
    )

    @router.get("")
    async def list_packs(state: Annotated[AppState, Depends(app_state)]):
        """All capability packs (builtin + external) plus invalid-pack errors.

        -> ``{"items": [manifest + {"installed", "templates_count"}],
        "total": N, "errors": [{"id", "path", "error"}]}``. ``installed``
        reflects whether any rule with this ``pack_id`` exists.
        """
        packs, errors = load_packs(settings.plugin_dir)
        installed: set[str] = set()
        rule_store = getattr(state, "rule_store", None)
        if rule_store is not None:
            try:
                installed = {r.pack_id for r in rule_store.list() if getattr(r, "pack_id", None)}
            except Exception:
                log.exception("packs: rule_store.list failed; installed flags degrade to false")
        items = [pack.manifest_dict() | {"installed": pack.id in installed} for pack in packs]
        return {"items": items, "total": len(items), "errors": errors}

    @router.post("/{pack_id}/apply")
    async def apply_pack(
        pack_id: str,
        body: dict[str, Any],
        state: Annotated[AppState, Depends(app_state)],
    ):
        """Install a pack on cameras: stages + rules (idempotent, dry-run capable).

        Body: ``{"camera_ids": [...], "model_path"?: str, "armed": true,
        "dry_run": false}``.

        -> 200 ``{"pack_id", "dry_run", "results": [{"camera_id",
        "camera_updated", "warnings": [...], "rules": [{"id", "template_id",
        "status": created|kept|would_create|error, "needs_zone"}]}]}``
        """
        registry = getattr(state, "registry", None)
        rule_store = getattr(state, "rule_store", None)
        require_component(registry, "camera registry")
        require_component(rule_store, "rule store")

        camera_ids, err = _clean_camera_ids(body.get("camera_ids"))
        if err is not None:
            return api_error(400, "validation_failed", err)
        if len(camera_ids) > settings.max_cameras:
            return api_error(
                400,
                "validation_failed",
                f"camera_ids supports at most {settings.max_cameras} cameras per apply "
                f"(got {len(camera_ids)})",
            )
        armed = body.get("armed", True)
        armed = True if armed is None else armed
        armed_flag = _as_bool(armed, "armed")
        if armed_flag is None:
            return api_error(400, "validation_failed", "armed must be a boolean")
        dry_run = _as_bool(body.get("dry_run", False), "dry_run")
        if dry_run is None:
            return api_error(400, "validation_failed", "dry_run must be a boolean")
        model_path = body.get("model_path")
        if model_path is not None and (not isinstance(model_path, str) or not model_path.strip()):
            return api_error(400, "validation_failed", "model_path must be a non-empty string")
        model_path = model_path.strip() if model_path else None

        pack, _errors = get_pack(pack_id, settings.plugin_dir)
        if pack is None:
            return api_error(404, "not_found", f"pack {pack_id!r} not found")

        # Validate every camera first so a bad id aborts before any write.
        unknown = [cid for cid in camera_ids if not registry.exists(cid)]
        if unknown:
            return api_error(
                404,
                "unknown_camera",
                f"unknown camera id(s): {', '.join(unknown)}",
                details={"unknown_camera_ids": unknown},
            )

        # Camera model support for analysis.stages (lands with multi-stage
        # inference); until then stages are skipped with a warning, rules
        # still install.
        from nanovision.models import AnalysisConfig  # lazy import

        stages_supported = "stages" in AnalysisConfig.model_fields

        results: list[dict] = []
        for camera_id in camera_ids:
            camera = registry.get(camera_id)
            warnings: list[str] = _stage_warnings(pack, model_path)
            camera_updated = False
            if pack.stages and not stages_supported:
                warnings.append(
                    "stages_unavailable: this build does not persist analysis.stages yet; "
                    "stage configuration skipped, rules still installed"
                )
            elif pack.stages:
                try:
                    ordered, changed = _merged_stages(camera, pack, model_path)
                    if changed and not dry_run:
                        registry.update(camera_id, {"analysis": {"stages": ordered}})
                        camera_updated = True
                    elif changed and dry_run:
                        camera_updated = True  # would update
                except RevisionConflict:
                    # Optimistic-locking conflict: 409 envelope via the app handler.
                    raise
                except Exception:
                    log.exception("packs: stage merge failed for camera %s", camera_id)
                    warnings.append("stage_merge_failed: camera stages could not be updated")

            rules_out: list[dict] = []
            try:
                existing = rule_store.list(camera_id)
            except Exception:
                log.exception("packs: rule lookup failed for camera %s", camera_id)
                existing = []
            by_template = {
                r.template_id: r
                for r in existing
                if getattr(r, "pack_id", None) == pack.id and getattr(r, "template_id", None)
            }
            for template in pack.templates:
                template_id = template["id"]
                needs_zone = pack.needs_zone_by_template.get(template_id, not template.get("zones"))
                found = by_template.get(template_id)
                if found is not None:
                    rules_out.append(
                        {
                            "id": found.id,
                            "template_id": template_id,
                            "status": "kept",  # re-apply updates nothing on existing rules
                            "needs_zone": needs_zone,
                        }
                    )
                    continue
                if dry_run:
                    rules_out.append(
                        {
                            "id": None,
                            "template_id": template_id,
                            "status": "would_create",
                            "needs_zone": needs_zone,
                        }
                    )
                    continue
                payload = _rule_payload(template, camera_id, pack, armed_flag)
                try:
                    rule = rule_store.create(payload)
                    rules_out.append(
                        {
                            "id": rule.id,
                            "template_id": template_id,
                            "status": "created",
                            "needs_zone": needs_zone,
                        }
                    )
                except Exception as exc:  # noqa: BLE001 - per-template isolation:
                    # rule-family not registered in this build, zone
                    # requirements, transient storage errors — one bad template
                    # must never abort the remaining cameras.
                    log.info(
                        "packs: template %s not applied to %s: %s", template_id, camera_id, exc
                    )
                    rules_out.append(
                        {
                            "id": None,
                            "template_id": template_id,
                            "status": "error",
                            "error": str(exc),
                            "needs_zone": needs_zone,
                        }
                    )
            results.append(
                {
                    "camera_id": camera_id,
                    "camera_updated": camera_updated,
                    "warnings": warnings,
                    "rules": rules_out,
                }
            )
        return {"pack_id": pack.id, "dry_run": bool(dry_run), "results": results}

    return router
