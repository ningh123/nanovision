"""Rule endpoints: CRUD, arm, dry-run test, validate, templates (SPEC section 4)."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import JSONResponse

from nanovision.clock import iso, now_unix
from nanovision.config import Settings

from .auth import require_auth
from .deps import AppState, api_error, app_state, require_component, serialize_rule

log = logging.getLogger(__name__)


def _rule_validation_error(rule_store: Any, data: dict[str, Any], exc: Exception) -> JSONResponse:
    """Turn a RuleStore ValueError into a 400 with a ``rule.<issue>`` code."""
    issues: list[dict[str, Any]] = []
    validate = getattr(rule_store, "validate", None)
    if callable(validate):
        try:
            issues = list(validate(data) or [])
        except Exception:
            issues = []
    errors = [i for i in issues if str(i.get("severity", "error")).lower() != "warning"]
    code = "invalid_rule"
    if errors:
        code = str(errors[0].get("code") or code)
    if not code.startswith("rule."):
        code = f"rule.{code}"
    message = str(exc) or "rule validation failed"
    return api_error(400, code, message, details={"issues": issues})


def _notify_rule_change(
    state: AppState, camera_id: str | None, rule_id: str | None = None
) -> None:
    """Tell the analysis engine a rule changed for this camera.

    Also resets the engine's in-memory state for that rule (old latches,
    cooldown anchors and open-event slots must not survive a config edit).
    Create passes ``rule_id=None`` (nothing to reset yet).
    """
    if state.engine is None or not camera_id:
        return
    if rule_id is not None:
        reset_rule = getattr(state.engine, "reset_rule", None)
        if callable(reset_rule):
            try:
                reset_rule(rule_id)
            except Exception:
                log.exception("engine.reset_rule failed for rule %s", rule_id)
    hook = getattr(state.engine, "rule_changed", None)
    if hook is None:
        return
    try:
        hook(camera_id)
    except Exception:
        log.exception("engine.rule_changed failed for camera %s", camera_id)


def build_router(settings: Settings) -> APIRouter:
    """Build the rules router (CRUD + arm/test/validate/templates)."""
    router = APIRouter(tags=["rules"], dependencies=[Depends(require_auth(settings))])

    @router.get("/rules")
    async def list_rules(
        state: Annotated[AppState, Depends(app_state)],
        camera_id: Annotated[str | None, Query()] = None,
    ):
        require_component(state.rule_store, "rule store")
        rules = state.rule_store.list(camera_id)
        items = [serialize_rule(r) for r in rules]
        return {"items": items, "total": len(items)}

    @router.post("/rules", status_code=201)
    async def create_rule(body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        require_component(state.rule_store, "rule store")
        try:
            rule = state.rule_store.create(body)
        except ValueError as exc:
            return _rule_validation_error(state.rule_store, body, exc)
        _notify_rule_change(state, rule.camera_id, rule_id=rule.id)
        return serialize_rule(rule)

    @router.post("/rules/validate")
    async def validate_rule(body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        """Validate a rule draft without persisting it."""
        require_component(state.rule_store, "rule store")
        validate = getattr(state.rule_store, "validate", None)
        if not callable(validate):
            return api_error(503, "dependency_unavailable", "rule validation is not available")
        try:
            issues = list(validate(body) or [])
        except ValueError as exc:
            return api_error(400, "validation_failed", str(exc))
        errors = [i for i in issues if str(i.get("severity", "error")).lower() != "warning"]
        warnings = [i for i in issues if str(i.get("severity", "error")).lower() == "warning"]
        return {"valid": not errors, "errors": errors, "warnings": warnings}

    @router.get("/rule/templates")
    async def rule_templates(state: Annotated[AppState, Depends(app_state)]):
        """Built-in rule templates for the UI rule dialog."""
        try:
            from nanovision.rules.templates import RULE_TEMPLATES  # lazy import
        except ImportError:
            return api_error(503, "dependency_unavailable", "rule templates are not available")
        templates = list(RULE_TEMPLATES)
        return {"items": templates, "total": len(templates)}

    @router.get("/rule/families")
    async def rule_families(state: Annotated[AppState, Depends(app_state)]):
        """Registered rule family specs for the param-driven UI form.

        Declaration fields only (no ``factory``): zone requirements, metric
        keys and per-param validation bounds so clients can render + validate
        the rule form without hardcoding family knowledge.
        """
        try:
            from nanovision.rules.registry import register_builtin_families
            from nanovision.rules.registry import registry as family_registry  # lazy import
        except ImportError:
            return api_error(503, "dependency_unavailable", "rule family registry is not available")
        try:
            register_builtin_families()
        except Exception:
            log.exception("register_builtin_families failed for /rule/families")
            return api_error(
                503, "dependency_unavailable", "rule family registry failed to initialize"
            )
        families = [spec.to_api() for spec in family_registry.families()]
        return {"families": families, "total": len(families)}

    @router.get("/rules/{rule_id}")
    async def get_rule(rule_id: str, state: Annotated[AppState, Depends(app_state)]):
        require_component(state.rule_store, "rule store")
        rule = state.rule_store.get(rule_id)
        if rule is None:
            return api_error(404, "not_found", f"rule {rule_id!r} not found")
        payload = serialize_rule(rule)
        # Live runtime-blocked reason (e.g. label_rule whose stage the camera
        # does not run); present only when the engine observed a block.
        blocks = getattr(state.engine, "runtime_blocks", None)
        if isinstance(blocks, dict):
            block = blocks.get(rule_id)
            if block is not None:
                payload["runtime_blocked"] = block
        return payload

    @router.patch("/rules/{rule_id}")
    async def patch_rule(
        rule_id: str,
        request: Request,
        state: Annotated[AppState, Depends(app_state)],
    ):
        require_component(state.rule_store, "rule store")
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            return api_error(400, "validation_failed", "JSON object body required")
        body = dict(body)
        revision = body.pop("revision", None)
        if revision is None:
            if_match = request.headers.get("If-Match")
            if if_match:
                try:
                    revision = int(if_match.strip().strip('"'))
                except ValueError:
                    revision = None
        try:
            rule = state.rule_store.update(rule_id, body, revision)
        except ValueError as exc:
            return _rule_validation_error(state.rule_store, body, exc)
        _notify_rule_change(state, rule.camera_id, rule_id=rule.id)
        return serialize_rule(rule)

    @router.delete("/rules/{rule_id}", status_code=204)
    async def delete_rule(rule_id: str, state: Annotated[AppState, Depends(app_state)]):
        require_component(state.rule_store, "rule store")
        rule = state.rule_store.get(rule_id)
        if rule is None:
            return api_error(404, "not_found", f"rule {rule_id!r} not found")
        state.rule_store.delete(rule_id)
        _notify_rule_change(state, rule.camera_id, rule_id=rule_id)
        return Response(status_code=204)

    @router.post("/rules/{rule_id}/arm")
    async def arm_rule(rule_id: str, body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        require_component(state.rule_store, "rule store")
        armed = bool(body.get("armed", True))
        rule = state.rule_store.update(rule_id, {"armed": armed}, body.get("revision"))
        _notify_rule_change(state, rule.camera_id)
        return serialize_rule(rule)

    @router.post("/rules/{rule_id}/test")
    async def test_rule(rule_id: str, body: dict[str, Any], state: Annotated[AppState, Depends(app_state)]):
        """Dry-run a rule against live detections without persisting events."""
        require_component(state.rule_store, "rule store")
        rule = state.rule_store.get(rule_id)
        if rule is None:
            return api_error(404, "not_found", f"rule {rule_id!r} not found")
        camera = state.registry.get(rule.camera_id) if state.registry is not None else None
        if camera is None:
            return api_error(404, "not_found", f"camera {rule.camera_id!r} for this rule not found")
        try:
            duration = float(body.get("duration_seconds", 10.0))
        except (TypeError, ValueError):
            duration = 10.0
        duration = max(1.0, min(60.0, duration))
        try:
            from nanovision.rules.engine import RuleEngine  # lazy import
        except ImportError:
            return api_error(503, "dependency_unavailable", "rule engine module is not available")

        local_engine = RuleEngine()
        would_trigger = 0
        observations: list[dict[str, Any]] = []
        deadline = now_unix() + duration
        get_latest = getattr(state.engine, "latest_detections", None) if state.engine else None
        while now_unix() < deadline:
            await asyncio.sleep(0.5)
            tracks: list[Any] = []
            if get_latest is not None:
                try:
                    dframe = get_latest(rule.camera_id)
                    tracks = list(dframe.tracks) if dframe is not None else []
                except Exception:
                    log.exception("rule test: latest_detections failed")
            try:
                outcome = local_engine.tick(camera, [rule], tracks, now_unix(), camera_online=True)
                raised = len(getattr(outcome, "raised", []) or [])
            except Exception as exc:
                log.exception("rule test tick failed")
                return api_error(503, "dependency_unavailable", f"rule engine tick failed: {exc}")
            would_trigger += raised
            observations.append({"ts": iso(), "tracks": len(tracks), "raised": raised})
        summary = (
            f"rule would have triggered {would_trigger} time(s) "
            f"over {duration:.0f}s ({len(observations)} observations)"
        )
        return {
            "would_trigger": would_trigger,
            "duration_seconds": duration,
            "summary": summary,
            "observations": observations,
        }

    return router
