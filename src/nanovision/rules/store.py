"""Rule persistence and validation.

``RuleStore`` stores rules in the ``rules`` SQLite table (via the shared
:class:`~nanovision.db.Database`) and provides CRUD plus a rich ``validate()``
used by both the REST layer and the interactive rule editor. Validation
reports structured issues ``{"code", "message", "severity"}`` where codes are
stable identifiers like ``rule.zone_required``.

Family-driven validation: the family table, zone
requirements and param ranges are GENERATED from the
:data:`~nanovision.rules.registry.registry` specs instead of the legacy
hand-written tables. New v2 rule fields are validated here too:
``resolve_mode`` whitelist (``rule.resolve_mode_invalid``), escalation ladder
shape/range (``rule.escalation_invalid``) and pack/template provenance ids
(``rule.pack_id_invalid``).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from ..clock import now_unix
from ..db import Database
from ..models import Rule
from .registry import register_builtin_families, registry

register_builtin_families()

log = logging.getLogger(__name__)

__all__ = ["RULE_TYPES", "RuleStore", "RevisionConflict"]


class RevisionConflict(Exception):
    """Raised when an update carries a stale revision (optimistic locking)."""


# Back-compat alias: the registered family types (legacy imports of
# ``RULE_TYPES`` keep working; membership checks should prefer registry.types()).
RULE_TYPES = frozenset(registry.types())

DIRECTIONS = frozenset({"both", "a_to_b", "b_to_a"})
COUNT_MODES = frozenset({"per_track", "per_crossing"})
SEVERITIES = frozenset({"info", "low", "medium", "high", "critical"})
RESOLVE_MODES = frozenset({"auto", "manual"})

_MAX_ESCALATION_ENTRIES = 4  # mirrors models.Rule.escalation max_length
_MAX_ZONES = 16

_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
# pack/template provenance ids: lowercase identifiers. Dots are REQUIRED in
# practice (template ids are "tpl.<name>.v1"; builtin pack ids may be namespaced
# like "pack.health"), so the charclass includes "."; length is capped at 64.
# Anything else -> rule.pack_id_invalid.
_PACK_ID_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")

_SQL_COLUMNS = (
    "id, camera_id, name, type, enabled, armed, severity, objects_json, objects_match, "
    "confidence, min_duration_seconds, cooldown_seconds, cooldown_scope, merge_window_seconds, "
    "zones_json, schedule_json, params_json, actions_json, resolve_mode, escalation_json, "
    "pack_id, template_id, notes, revision, created_at, updated_at"
)


def _is_number(v: Any) -> bool:
    """True for real numbers (bool excluded)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_hhmm(v: Any) -> bool:
    """True for valid ``HH:MM`` strings (00:00 .. 23:59)."""
    return isinstance(v, str) and _HHMM_RE.match(v) is not None


def _is_date(v: Any) -> bool:
    """True for valid ``YYYY-MM-DD`` strings."""
    if not isinstance(v, str):
        return False
    try:
        datetime.strptime(v, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _rule_to_row(rule: Rule) -> tuple:
    """Serialize a Rule into the ``rules`` table column order."""
    return (
        rule.id,
        rule.camera_id,
        rule.name,
        rule.type,
        int(rule.enabled),
        int(rule.armed),
        rule.severity,
        Database.dumps(rule.objects),
        rule.objects_match,
        rule.confidence,
        rule.min_duration_seconds,
        rule.cooldown_seconds,
        rule.cooldown_scope,
        rule.merge_window_seconds,
        Database.dumps([z.model_dump() for z in rule.zones]),
        Database.dumps(rule.schedule.model_dump()) if rule.schedule is not None else None,
        Database.dumps(rule.params),
        Database.dumps([a.model_dump() for a in rule.actions]),
        rule.resolve_mode,
        Database.dumps([e.model_dump() for e in rule.escalation]),
        rule.pack_id,
        rule.template_id,
        rule.notes,
        rule.revision,
        rule.created_at,
        rule.updated_at,
    )


def _row_to_rule(row) -> Rule:
    """Deserialize one ``rules`` row into a validated Rule model."""
    return Rule(
        id=row["id"],
        camera_id=row["camera_id"],
        name=row["name"],
        type=row["type"],
        enabled=bool(row["enabled"]),
        armed=bool(row["armed"]),
        severity=row["severity"],
        objects=Database.loads(row["objects_json"], []),
        objects_match=row["objects_match"],
        confidence=row["confidence"],
        min_duration_seconds=row["min_duration_seconds"],
        cooldown_seconds=row["cooldown_seconds"],
        cooldown_scope=row["cooldown_scope"],
        merge_window_seconds=row["merge_window_seconds"],
        zones=Database.loads(row["zones_json"], []),
        schedule=Database.loads(row["schedule_json"], None),
        params=Database.loads(row["params_json"], {}),
        actions=Database.loads(row["actions_json"], []),
        resolve_mode=row["resolve_mode"],
        escalation=Database.loads(row["escalation_json"], []),
        pack_id=row["pack_id"],
        template_id=row["template_id"],
        notes=row["notes"],
        revision=row["revision"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _format_errors(errors: list[dict]) -> str:
    """Render validation errors as ``code: message; ...`` for exceptions."""
    return "; ".join(f"{e['code']}: {e['message']}" for e in errors)


class RuleStore:
    """CRUD + validation for rules, backed by SQLite."""

    def __init__(self, db: Database) -> None:
        self._db = db

    # ------------------------------------------------------------ queries

    def list(self, camera_id: str | None = None) -> list[Rule]:
        """List all rules, optionally filtered by camera (chronological)."""
        if camera_id is None:
            rows = self._db.query(f"SELECT {_SQL_COLUMNS} FROM rules ORDER BY created_at, id")
        else:
            rows = self._db.query(
                f"SELECT {_SQL_COLUMNS} FROM rules WHERE camera_id = ? ORDER BY created_at, id",
                (camera_id,),
            )
        return [_row_to_rule(r) for r in rows]

    def get(self, rule_id: str) -> Rule | None:
        """Return one rule or None."""
        row = self._db.query_one(f"SELECT {_SQL_COLUMNS} FROM rules WHERE id = ?", (rule_id,))
        return _row_to_rule(row) if row is not None else None

    def list_for_camera(self, camera_id: str) -> list[Rule]:
        """Enabled rules of a camera, in evaluation order (for the engine)."""
        rows = self._db.query(
            f"SELECT {_SQL_COLUMNS} FROM rules WHERE camera_id = ? AND enabled = 1 ORDER BY created_at, id",
            (camera_id,),
        )
        return [_row_to_rule(r) for r in rows]

    def count(self) -> int:
        """Total number of stored rules."""
        row = self._db.query_one("SELECT COUNT(*) AS n FROM rules")
        return int(row["n"]) if row is not None else 0

    # ------------------------------------------------------------- writes

    def create(self, data: dict, camera_exists: Callable[[str], bool] | None = None) -> Rule:
        """Validate and insert a new rule; ValueError on validation errors.

        ``camera_exists`` (when given) receives the camera id and must report
        whether the camera exists. The raised ValueError message embeds all
        error codes so API layers can surface them verbatim.
        """
        if not isinstance(data, dict):
            raise ValueError("rule payload must be an object")
        errors = [
            i
            for i in self.validate(data, partial=False, camera_exists=camera_exists)
            if i["severity"] == "error"
        ]
        if errors:
            raise ValueError("rule validation failed: " + _format_errors(errors))
        fields = {k: v for k, v in data.items() if k in Rule.model_fields}
        try:
            rule = Rule(**fields)
        except ValidationError as exc:
            raise ValueError("rule invalid: " + _format_validation_error(exc)) from exc
        self._db.execute(
            f"INSERT INTO rules ({_SQL_COLUMNS}) VALUES ({','.join('?' * 26)})",
            _rule_to_row(rule),
        )
        log.info("created rule %s (%s) for camera %s", rule.id, rule.type, rule.camera_id)
        return rule

    def update(
        self,
        rule_id: str,
        patch: dict,
        revision: int | None = None,
        camera_exists: Callable[[str], bool] | None = None,
    ) -> Rule:
        """Patch a rule; KeyError when missing, RevisionConflict when stale.

        The patch is merged onto the stored rule and the merged document is
        fully re-validated, so partial updates can never break family
        requirements. On success ``revision`` is incremented.
        """
        row = self._db.query_one(f"SELECT {_SQL_COLUMNS} FROM rules WHERE id = ?", (rule_id,))
        if row is None:
            raise KeyError(rule_id)
        current = _row_to_rule(row)
        if revision is not None and revision != current.revision:
            raise RevisionConflict(
                f"rule {rule_id} revision mismatch: expected {revision}, current {current.revision}"
            )
        if not isinstance(patch, dict):
            raise ValueError("rule patch must be an object")
        merged = current.model_dump()
        for key, value in patch.items():
            if key in ("id", "revision", "created_at"):
                continue  # server-managed fields
            if key in Rule.model_fields:
                merged[key] = value
        errors = [
            i
            for i in self.validate(merged, partial=False, camera_exists=camera_exists)
            if i["severity"] == "error"
        ]
        if errors:
            raise ValueError("rule validation failed: " + _format_errors(errors))
        merged["revision"] = current.revision + 1
        merged["updated_at"] = now_unix()
        try:
            updated = Rule(**merged)
        except ValidationError as exc:
            raise ValueError("rule invalid: " + _format_validation_error(exc)) from exc
        self._db.execute(
            """
            UPDATE rules SET
              camera_id=?, name=?, type=?, enabled=?, armed=?, severity=?, objects_json=?,
              objects_match=?, confidence=?, min_duration_seconds=?, cooldown_seconds=?,
              cooldown_scope=?, merge_window_seconds=?, zones_json=?, schedule_json=?,
              params_json=?, actions_json=?, resolve_mode=?, escalation_json=?,
              pack_id=?, template_id=?, notes=?, revision=?, updated_at=?
            WHERE id=?
            """,
            (
                updated.camera_id,
                updated.name,
                updated.type,
                int(updated.enabled),
                int(updated.armed),
                updated.severity,
                Database.dumps(updated.objects),
                updated.objects_match,
                updated.confidence,
                updated.min_duration_seconds,
                updated.cooldown_seconds,
                updated.cooldown_scope,
                updated.merge_window_seconds,
                Database.dumps([z.model_dump() for z in updated.zones]),
                Database.dumps(updated.schedule.model_dump())
                if updated.schedule is not None
                else None,
                Database.dumps(updated.params),
                Database.dumps([a.model_dump() for a in updated.actions]),
                updated.resolve_mode,
                Database.dumps([e.model_dump() for e in updated.escalation]),
                updated.pack_id,
                updated.template_id,
                updated.notes,
                updated.revision,
                updated.updated_at,
                updated.id,
            ),
        )
        log.info("updated rule %s (revision %d)", updated.id, updated.revision)
        return updated

    def delete(self, rule_id: str) -> None:
        """Delete a rule (idempotent)."""
        self._db.execute("DELETE FROM rules WHERE id = ?", (rule_id,))

    def delete_for_camera(self, camera_id: str) -> None:
        """Delete every rule belonging to ``camera_id``."""
        self._db.execute("DELETE FROM rules WHERE camera_id = ?", (camera_id,))

    # --------------------------------------------------------- validation

    def validate(
        self,
        data: dict,
        partial: bool = False,
        camera_exists: Callable[[str], bool] | None = None,
    ) -> list[dict]:
        """Validate a rule document; returns a list of structured issues.

        Each issue is ``{"code", "message", "severity"}`` with severity
        ``"error"`` or ``"warning"``. With ``partial=True`` only the provided
        fields are checked (used while a draft rule is being edited).
        """
        issues: list[dict] = []
        if not isinstance(data, dict):
            return [
                {
                    "code": "rule.params_invalid",
                    "message": "rule payload must be an object",
                    "severity": "error",
                }
            ]

        def add(code: str, message: str, severity: str = "error") -> None:
            """Append one structured issue to the result list."""
            issues.append({"code": code, "message": message, "severity": severity})

        def provided(key: str) -> bool:
            """True when ``key`` must be checked (full mode or present in patch)."""
            return not partial or key in data

        rtype = data.get("type")

        # -- identity ------------------------------------------------------
        if provided("name"):
            name = data.get("name")
            if not isinstance(name, str) or not 1 <= len(name) <= 120:
                add("rule.name_invalid", "name must be a string of 1..120 characters")
        if provided("type") and rtype not in RULE_TYPES:
            add("rule.type_unknown", f"unknown rule type {rtype!r}")
        if provided("camera_id"):
            cam = data.get("camera_id")
            if not isinstance(cam, str) or not cam:
                add("rule.camera_missing", "camera_id is required")
            elif camera_exists is not None and not camera_exists(cam):
                add("rule.camera_missing", f"camera {cam!r} does not exist")

        # -- scalar fields ---------------------------------------------------
        if "severity" in data and data["severity"] not in SEVERITIES:
            add("rule.severity_invalid", f"severity must be one of {sorted(SEVERITIES)}")
        if "objects" in data:
            objs = data["objects"]
            if not isinstance(objs, list) or not all(isinstance(o, str) for o in objs):
                add("rule.objects_invalid", "objects must be a list of class-name strings")
        if "objects_match" in data and data["objects_match"] not in ("any", "all"):
            add("rule.objects_invalid", "objects_match must be 'any' or 'all'")
        if "confidence" in data:
            c = data["confidence"]
            if not _is_number(c) or not 0.05 <= c <= 0.99:
                add("rule.confidence_invalid", "confidence must be a number between 0.05 and 0.99")
        if provided("min_duration_seconds"):
            d = data.get("min_duration_seconds", 0.0)
            if not _is_number(d) or not 0 <= d <= 86400:
                add(
                    "rule.duration_invalid",
                    "min_duration_seconds must be a number between 0 and 86400",
                )
            elif rtype in ("dwell", "absence") and d < 1:
                add("rule.duration_invalid", f"{rtype} rules require min_duration_seconds >= 1")
        if provided("cooldown_seconds"):
            cd = data.get("cooldown_seconds", 30.0)
            if not _is_number(cd) or not 0 <= cd <= 86400:
                add(
                    "rule.cooldown_invalid", "cooldown_seconds must be a number between 0 and 86400"
                )
        if "merge_window_seconds" in data:
            mw = data["merge_window_seconds"]
            if not _is_number(mw) or not 0 <= mw <= 3600:
                add(
                    "rule.cooldown_invalid",
                    "merge_window_seconds must be a number between 0 and 3600",
                )

        # -- v2 fields (resolve_mode / escalation / provenance ids) ----------
        if "resolve_mode" in data and data["resolve_mode"] not in RESOLVE_MODES:
            add("rule.resolve_mode_invalid", "resolve_mode must be 'auto' or 'manual'")
        if "escalation" in data:
            self._validate_escalation(data["escalation"], add)
        for field_name in ("pack_id", "template_id"):
            if field_name in data:
                value = data[field_name]
                if value is not None and (
                    not isinstance(value, str) or _PACK_ID_RE.match(value) is None
                ):
                    add(
                        "rule.pack_id_invalid",
                        f"{field_name} must match {_PACK_ID_RE.pattern} or be null",
                    )

        # -- zones -----------------------------------------------------------
        # Kinds of the STRUCTURALLY VALID zones (one entry per zone, so the
        # registry can count matches against ZoneSpec min/max counts).
        valid_zone_kinds: list[str] = []
        if "zones" in data:
            zones = data["zones"]
            if not isinstance(zones, list):
                add("rule.zone_invalid", "zones must be a list")
            else:
                if len(zones) > _MAX_ZONES:
                    add("rule.zone_limit", f"a rule supports at most {_MAX_ZONES} zones")
                for zone in zones:
                    kind = self._validate_zone(zone, add)
                    if kind is not None:
                        valid_zone_kinds.append(kind)

        # -- family zone requirements (registry-driven) ---------------------------
        spec = registry.get(rtype)
        if spec is not None and (not partial or "zones" in data):
            zones = data.get("zones")
            total = len(zones) if isinstance(zones, list) else 0
            issues.extend(spec.zones.issues(valid_zone_kinds, total))

        # -- schedule --------------------------------------------------------
        if "schedule" in data:
            self._validate_schedule(data["schedule"], add)

        # -- params (registry-generated) --------------------------------------------
        if "params" in data:
            params = data["params"]
            if not isinstance(params, dict):
                add("rule.params_invalid", "params must be an object")
            elif spec is not None:
                issues.extend(registry.param_issues(spec, params))

        return issues

    def _validate_zone(self, zone: Any, add) -> str | None:
        """Validate one zone dict; returns its kind when structurally valid."""
        if not isinstance(zone, dict):
            add("rule.zone_invalid", "each zone must be an object")
            return None
        name = zone.get("name")
        if not isinstance(name, str) or not 1 <= len(name) <= 80:
            add("rule.zone_invalid", "zone name must be a string of 1..80 characters")
        kind = zone.get("kind")
        if kind not in ("polygon", "rectangle", "line", "point"):
            add("rule.zone_invalid", f"unknown zone kind {kind!r}")
            return None
        direction = zone.get("direction")
        if direction is not None and direction not in DIRECTIONS:
            add("rule.direction_invalid", "zone direction must be 'both', 'a_to_b' or 'b_to_a'")
        points = zone.get("points", [])
        if not isinstance(points, list):
            add("rule.zone_invalid", "zone points must be a list")
            return None
        coords: list[tuple[float, float]] = []
        for p in points:
            if (
                not isinstance(p, dict)
                or not _is_number(p.get("x"))
                or not _is_number(p.get("y"))
                or not 0 <= p["x"] <= 1
                or not 0 <= p["y"] <= 1
            ):
                add("rule.zone_invalid", "zone points must be {x, y} objects with values in [0, 1]")
                return None
            coords.append((float(p["x"]), float(p["y"])))
        n = len(coords)
        if kind == "polygon" and not 3 <= n <= 64:
            add("rule.zone_invalid", "polygon zones need 3..64 points")
            return None
        if kind == "rectangle" and n != 2:
            add("rule.zone_invalid", "rectangle zones need exactly 2 points")
            return None
        if kind == "line":
            if n != 2:
                add("rule.zone_invalid", "line zones need exactly 2 points")
                return None
            if math.dist(coords[0], coords[1]) <= 1e-9:
                add("rule.zone_invalid", "line zone endpoints must be distinct")
                return None
        if kind == "point" and n != 1:
            add("rule.zone_invalid", "point zones need exactly 1 point")
            return None
        radius = zone.get("radius")
        if radius is not None and (not _is_number(radius) or not 0.001 <= radius <= 0.5):
            add("rule.zone_invalid", "radius must be a number between 0.001 and 0.5")
        width = zone.get("width")
        if width is not None and (not _is_number(width) or not 0.001 <= width <= 0.1):
            add("rule.zone_invalid", "width must be a number between 0.001 and 0.1")
        return kind

    def _validate_escalation(self, escalation: Any, add) -> None:
        """Escalation ladder shape/range check."""
        if not isinstance(escalation, list):
            add("rule.escalation_invalid", "escalation must be a list of ladder entries")
            return
        if len(escalation) > _MAX_ESCALATION_ENTRIES:
            add(
                "rule.escalation_invalid",
                f"escalation supports at most {_MAX_ESCALATION_ENTRIES} entries",
            )
        for entry in escalation:
            if not isinstance(entry, dict):
                add("rule.escalation_invalid", "each escalation entry must be an object")
                continue
            extra = sorted(set(entry) - {"after_seconds", "severity"})
            if extra:
                add(
                    "rule.escalation_invalid",
                    f"escalation entry has unknown keys: {', '.join(extra)}",
                )
            after = entry.get("after_seconds")
            if isinstance(after, bool) or not isinstance(after, int) or not 1 <= after <= 86400:
                add(
                    "rule.escalation_invalid",
                    "escalation after_seconds must be an integer of 1..86400",
                )
            if entry.get("severity") not in SEVERITIES:
                add(
                    "rule.escalation_invalid",
                    f"escalation severity must be one of {sorted(SEVERITIES)}",
                )

    def _validate_schedule(self, schedule: Any, add) -> None:
        """Validate the embedded schedule document (None = no schedule)."""
        if schedule is None:
            return
        if not isinstance(schedule, dict):
            add("rule.schedule_invalid", "schedule must be an object")
            return
        tz = schedule.get("timezone", "local")
        if not isinstance(tz, str) or not tz:
            add("rule.schedule_invalid", "schedule.timezone must be a string")
        elif tz != "local":
            try:
                ZoneInfo(tz)
            except Exception:
                add("rule.schedule_invalid", f"unknown timezone {tz!r}")
        days = schedule.get("days", [])
        if not isinstance(days, list) or not all(
            _is_number(d) and isinstance(d, int) and 1 <= d <= 7 for d in days
        ):
            add("rule.schedule_invalid", "schedule.days must be a list of ISO weekdays (1..7)")
        windows = schedule.get("windows", [])
        if not isinstance(windows, list):
            add("rule.schedule_invalid", "schedule.windows must be a list")
        else:
            for w in windows:
                if (
                    not isinstance(w, dict)
                    or not _is_hhmm(w.get("start"))
                    or not _is_hhmm(w.get("end"))
                ):
                    add("rule.schedule_invalid", "schedule windows need 'start'/'end' as 'HH:MM'")
        exceptions = schedule.get("exceptions", [])
        if not isinstance(exceptions, list):
            add("rule.schedule_invalid", "schedule.exceptions must be a list")
        else:
            for exc in exceptions:
                if not isinstance(exc, dict) or not _is_date(exc.get("date")):
                    add(
                        "rule.schedule_invalid", "schedule exceptions need a 'date' as 'YYYY-MM-DD'"
                    )
                    continue
                wins = exc.get("windows", [])
                bad = not isinstance(wins, list) or any(
                    not isinstance(w, dict)
                    or not _is_hhmm(w.get("start"))
                    or not _is_hhmm(w.get("end"))
                    for w in wins
                )
                if bad:
                    add(
                        "rule.schedule_invalid",
                        "schedule exception windows need 'start'/'end' as 'HH:MM'",
                    )


def _format_validation_error(exc: ValidationError) -> str:
    """Render a pydantic error compactly for exception messages."""
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ()))
        parts.append(f"{loc or 'rule'}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)
