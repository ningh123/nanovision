"""Rule family registry.

A *family* is one rule type (``intrusion``, ``counting``, ...). Every family
is described by a frozen :class:`FamilySpec` and registered in the
process-wide :data:`registry`:

- the **store** validates rule documents against the registry (family
  existence, zone requirements, param whitelist/ranges) — the hand-written
  ``RULE_TYPES`` / ``_ZONE_REQUIREMENTS`` / ``_FAMILY_PARAMS`` /
  ``_validate_param_ranges`` tables were replaced by this registry;
- the **engine** instantiates one *evaluator* per (camera, rule) via
  ``spec.factory`` and dispatches every tick to ``evaluator.evaluate(ctx)``
  (:class:`~nanovision.rules.engine.FamilyContext`);
- capability packs and external plugins may register additional
  families through the same API.

Validation is GENERATED from the spec: unknown param names produce
``rule.unknown_param``, out-of-range values ``rule.param_range``, wrong
enum/shape values ``rule.param_value`` and zone requirement violations keep
the legacy codes (``rule.zone_required`` / ``rule.zone_limit``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "FAMILY_CATEGORIES",
    "PARAM_KINDS",
    "ZONE_KINDS",
    "FamilySpec",
    "FamilyRegistry",
    "ParamSpec",
    "ZoneSpec",
    "registry",
    "register_builtin_families",
]

# Allowed family categories.
FAMILY_CATEGORIES = ("perimeter", "behavior", "capacity", "safety", "vehicle", "metric", "health")

# Zone geometry kinds (mirrors models.ZoneKind; kept as plain strings here so
# the registry does not depend on the model layer).
ZONE_KINDS = ("polygon", "rectangle", "line", "point")

# ParamSpec value kinds. ``seconds`` is a float >= 0; ``str_list`` is a list of
# short strings (needed for label lists such as ``require_labels``).
PARAM_KINDS = ("enum", "int", "float", "bool", "seconds", "str", "str_list")

_PACK_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")

_STR_LIST_MAX_ITEMS = 64
_STR_LIST_MAX_ITEM_LEN = 64


def _jsonify(value: Any) -> Any:
    """Coerce a spec value to a JSON-safe equivalent (tuples/sets -> lists).

    Declaration values are strings/numbers/bools/None or flat containers of
    them; sets are sorted for deterministic output and anything unexpected
    falls back to its ``str()`` form rather than raising.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_jsonify(v) for v in value]
        try:
            return sorted(items)
        except TypeError:  # mixed, non-orderable item types
            return sorted(items, key=repr)
    return str(value)


@dataclass(frozen=True)
class ParamSpec:
    """Declaration of one family parameter (validation is generated from it).

    kind semantics:

    - ``enum``: value must be one of ``choices``.
    - ``int``: integer (bool rejected); ``min``/``max`` inclusive.
    - ``float``/``seconds``: real number (bool rejected); ``min``/``max``
      inclusive unless ``exclusive_min``.
    - ``bool``: strict boolean.
    - ``str``: non-empty string (<= 120 chars).
    - ``str_list``: list of short non-empty strings (for
      label lists; bounded to keep rules small).

    ``default`` mirrors the evaluator's built-in fallback so templates and
    API docs can render sensible values; ``required=True`` means the rule
    document must provide a non-empty value (validation error otherwise).
    """

    kind: str
    default: Any = None
    min: float | None = None
    max: float | None = None
    exclusive_min: bool = False
    choices: tuple[Any, ...] | None = None
    title: str = ""
    help: str = ""
    required: bool = False

    def to_api(self) -> dict[str, Any]:
        """API JSON shape: declaration fields, JSON-safe values.

        ``key`` is added by :meth:`FamilySpec.to_api` (params are keyed by
        their dict position in the spec); ``choices`` becomes a list.
        """
        return {
            "kind": self.kind,
            "title": self.title,
            "help": self.help,
            "default": _jsonify(self.default),
            "required": bool(self.required),
            "min": self.min,
            "max": self.max,
            "exclusive_min": bool(self.exclusive_min),
            "choices": _jsonify(list(self.choices)) if self.choices is not None else None,
        }

    def issue(self, value: Any) -> dict[str, str] | None:
        """Validate one provided value; return a structured issue or None.

        ``None`` values are treated as "not provided" and skipped (the
        evaluator applies its default), except for ``required`` specs.
        """
        if value is None:
            if self.required:
                return {
                    "code": "rule.param_value",
                    "message": f"{self.title or 'parameter'} is required",
                    "severity": "error",
                }
            return None
        if self.kind == "enum":
            # Type-strict membership: ``8.0 in (8, 16)`` (and ``True in (1, 2)``)
            # would otherwise silently coerce a wrong JSON type into an int
            # enum (e.g. hotspot ``grid``) — the UI mirrors these codes with
            # real JS types, so the server must not be looser than the client.
            if self.choices is None or not any(
                type(value) is type(choice) and value == choice for choice in self.choices
            ):
                return {
                    "code": "rule.param_value",
                    "message": f"{self.title or 'parameter'} must be one of "
                    f"{[str(c) for c in self.choices or ()]}",
                    "severity": "error",
                }
            return None
        if self.kind == "bool":
            if not isinstance(value, bool):
                return {
                    "code": "rule.param_value",
                    "message": f"{self.title or 'parameter'} must be a boolean",
                    "severity": "error",
                }
            return None
        if self.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                return {
                    "code": "rule.param_value",
                    "message": f"{self.title or 'parameter'} must be an integer",
                    "severity": "error",
                }
        elif self.kind in ("float", "seconds"):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return {
                    "code": "rule.param_value",
                    "message": f"{self.title or 'parameter'} must be a number",
                    "severity": "error",
                }
            if self.kind == "seconds" and value < 0:
                return {
                    "code": "rule.param_range",
                    "message": f"{self.title or 'parameter'} must be >= 0 seconds",
                    "severity": "error",
                }
        elif self.kind == "str":
            if not isinstance(value, str) or not 1 <= len(value) <= 120:
                return {
                    "code": "rule.param_value",
                    "message": f"{self.title or 'parameter'} must be a string of 1..120 characters",
                    "severity": "error",
                }
        elif self.kind == "str_list":
            if not isinstance(value, list) or not all(
                isinstance(v, str) and 1 <= len(v) <= _STR_LIST_MAX_ITEM_LEN for v in value
            ):
                return {
                    "code": "rule.param_value",
                    "message": f"{self.title or 'parameter'} must be a list of short strings",
                    "severity": "error",
                }
            if len(value) > _STR_LIST_MAX_ITEMS:
                return {
                    "code": "rule.param_range",
                    "message": f"{self.title or 'parameter'} supports at most "
                    f"{_STR_LIST_MAX_ITEMS} entries",
                    "severity": "error",
                }
            if self.required and not value:
                return {
                    "code": "rule.param_value",
                    "message": f"{self.title or 'parameter'} requires at least one entry",
                    "severity": "error",
                }
        # numeric range checks (int/float/seconds)
        if self.kind in ("int", "float", "seconds"):
            if self.min is not None:
                if self.exclusive_min and value <= self.min:
                    return {
                        "code": "rule.param_range",
                        "message": f"{self.title or 'parameter'} must be > {self.min}",
                        "severity": "error",
                    }
                if not self.exclusive_min and value < self.min:
                    return {
                        "code": "rule.param_range",
                        "message": f"{self.title or 'parameter'} must be >= {self.min}",
                        "severity": "error",
                    }
            if self.max is not None and value > self.max:
                return {
                    "code": "rule.param_range",
                    "message": f"{self.title or 'parameter'} must be <= {self.max}",
                    "severity": "error",
                }
        return None


@dataclass(frozen=True)
class ZoneSpec:
    """Zone requirements of a family (validated by the registry/store).

    - ``kinds``: zone geometry kinds that *satisfy* the requirement. Zones of
      other kinds are tolerated (legacy behaviour: a family needs at least
      ``min_count`` zones of a matching kind, extra zones are ignored by the
      evaluator).
    - ``min_count``: minimum number of matching zones; ``0`` means the family
      works zone-less (``full_frame_when_empty`` families).
    - ``max_count``: family-level cap on matching zones (``None`` = capped
      only by the store-wide zone limit of 16).
    - ``optional``: zones are unnecessary (camera_offline); any zone present
      yields a ``rule.zone_required`` *warning* instead of an error.
    - ``full_frame_when_empty``: with zero zones the family watches the whole
      frame (zone_count / hotspot documentation flag).
    """

    kinds: frozenset[str] = frozenset({"polygon", "rectangle"})
    min_count: int = 1
    max_count: int | None = None
    optional: bool = False
    full_frame_when_empty: bool = False

    def issues(self, zone_kinds: list[str], total_zones: int) -> list[dict[str, str]]:
        """Requirement check against the kinds of the rule's zones."""
        matching = sum(1 for kind in zone_kinds if kind in self.kinds)
        if self.optional:
            if total_zones > 0:
                return [
                    {
                        "code": "rule.zone_required",
                        "message": "this family watches camera health and does not use zones",
                        "severity": "warning",
                    }
                ]
            return []
        if matching < self.min_count:
            kinds = " or ".join(sorted(self.kinds)) or "any"
            return [
                {
                    "code": "rule.zone_required",
                    "message": f"at least {self.min_count} {kinds} zone(s) are required",
                    "severity": "error",
                }
            ]
        if self.max_count is not None and matching > self.max_count:
            return [
                {
                    "code": "rule.zone_limit",
                    "message": f"at most {self.max_count} zone(s) of kind "
                    f"{' or '.join(sorted(self.kinds))} are supported",
                    "severity": "error",
                }
            ]
        return []


@dataclass(frozen=True)
class FamilySpec:
    """Immutable description of one rule family.

    ``factory`` is ``callable(Rule, FamilyContext) -> evaluator``; the engine
    calls it once per (camera, rule) binding and then invokes
    ``evaluator.evaluate(ctx)`` every tick. Evaluators keep their per-episode
    state on ``self`` (bindings are reset by ``reset_camera``/``reset_rule``).
    """

    type: str
    name: str
    category: str
    description: str
    zones: ZoneSpec = field(default_factory=ZoneSpec)
    params: dict[str, ParamSpec] = field(default_factory=dict)
    emits_events: bool = True  # False => metric-only family
    metric_keys: tuple[str, ...] = ()
    requires_labels: dict[str, tuple[str, ...]] | None = None
    factory: Any = None  # callable(Rule, FamilyContext) -> evaluator

    def to_api(self) -> dict[str, Any]:
        """API JSON shape for ``GET /rule/families``.

        Declaration fields only — ``factory`` is never serialized. Params keep
        declaration order (the UI renders one control per entry); ``zones``
        carries the ``optional`` flag alongside the declaration keys so clients
        can distinguish "zones unnecessary" (camera_offline) from
        "zone-less is fine" (``min_count=0`` / ``full_frame_when_empty``).
        """
        return {
            "id": self.type,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "emits_events": bool(self.emits_events),
            "metric_keys": list(self.metric_keys),
            "zones": {
                "kinds": sorted(self.zones.kinds),
                "min_count": int(self.zones.min_count),
                "max_count": self.zones.max_count,
                "optional": bool(self.zones.optional),
                "full_frame_when_empty": bool(self.zones.full_frame_when_empty),
            },
            "requires_labels": (
                {stage: list(labels) for stage, labels in self.requires_labels.items()}
                if self.requires_labels is not None
                else None
            ),
            "params": [{"key": key, **param.to_api()} for key, param in self.params.items()],
        }

    def validate_registration(self) -> list[str]:
        """Structural problems of this spec (used by ``FamilyRegistry.add``)."""
        problems: list[str] = []
        if not self.type or not _PACK_ID_RE.match(self.type):
            problems.append(f"family type {self.type!r} must match {_PACK_ID_RE.pattern}")
        if self.category not in FAMILY_CATEGORIES:
            problems.append(f"unknown category {self.category!r}")
        if not self.name:
            problems.append("name must be non-empty")
        if self.factory is None:
            problems.append("factory is required")
        for key, param in self.params.items():
            if param.kind not in PARAM_KINDS:
                problems.append(f"param {key!r} has unknown kind {param.kind!r}")
        bad_kinds = set(self.zones.kinds) - set(ZONE_KINDS)
        if bad_kinds:
            problems.append(f"zone kinds {sorted(bad_kinds)} are unknown")
        return problems


class FamilyRegistry:
    """Process-wide family registry (one instance in :data:`registry`)."""

    def __init__(self) -> None:
        self._families: dict[str, FamilySpec] = {}

    # ------------------------------------------------------------- registry
    def add(self, spec: FamilySpec) -> None:
        """Register a family spec; raises ValueError on duplicates/problems."""
        problems = spec.validate_registration()
        if spec.type in self._families:
            problems.append(f"family {spec.type!r} is already registered")
        if problems:
            raise ValueError("; ".join(problems))
        self._families[spec.type] = spec

    def get(self, family_type: str) -> FamilySpec | None:
        """Return the spec for ``family_type`` or None when unknown."""
        if not isinstance(family_type, str):
            return None
        return self._families.get(family_type)

    def has(self, family_type: str) -> bool:
        """True when ``family_type`` is registered."""
        return isinstance(family_type, str) and family_type in self._families

    def types(self) -> tuple[str, ...]:
        """All registered family types (sorted, deterministic)."""
        return tuple(sorted(self._families))

    def families(self) -> tuple[FamilySpec, ...]:
        """All registered specs sorted by type (deterministic)."""
        return tuple(self._families[t] for t in self.types())

    # ----------------------------------------------------------- templates
    def templates_for(self, family_type: str) -> list[dict]:
        """Built-in rule templates for one family (may be empty)."""
        from .templates import RULE_TEMPLATES

        return [tpl for tpl in RULE_TEMPLATES if tpl.get("type") == family_type]

    # ---------------------------------------------------------- validation
    def param_issues(self, spec: FamilySpec, params: Any) -> list[dict[str, str]]:
        """Generated param validation for one family (unknown keys + ranges)."""
        if not isinstance(params, dict):
            return []
        issues: list[dict[str, str]] = []
        unknown = sorted(set(params) - set(spec.params))
        for key in unknown:
            issues.append(
                {
                    "code": "rule.unknown_param",
                    "message": f"unknown param for {spec.type}: {key}",
                    "severity": "error",
                }
            )
        for key in sorted(set(params) & set(spec.params)):
            issue = spec.params[key].issue(params[key])
            if issue is not None:
                issues.append(issue)
        for key in sorted(set(spec.params) - set(params)):
            param = spec.params[key]
            if param.required:
                issue = param.issue(None)
                if issue is not None:
                    issues.append(issue)
        # Shared engine filter sanity (legacy behaviour kept): the bbox area
        # window is only meaningful when max_area exceeds min_area.
        min_area, max_area = params.get("min_area"), params.get("max_area")
        if (
            isinstance(min_area, (int, float))
            and not isinstance(min_area, bool)
            and isinstance(max_area, (int, float))
            and not isinstance(max_area, bool)
            and max_area <= min_area
        ):
            issues.append(
                {
                    "code": "rule.param_range",
                    "message": "max_area must be greater than min_area",
                    "severity": "error",
                }
            )
        return issues

    def zone_issues(
        self, spec: FamilySpec, zone_kinds: list[str], total_zones: int
    ) -> list[dict[str, str]]:
        """Generated zone requirement issues (legacy codes preserved)."""
        return spec.zones.issues(zone_kinds, total_zones)

    def validate_params(
        self,
        family_type: str,
        params: Any,
        zones: Any = None,
    ) -> list[dict[str, str]]:
        """Full registry-driven validation for params + zone requirements.

        ``zones`` may be zone dicts (API documents) or Zone models; unknown
        families return an empty list (the caller reports ``rule.type_unknown``).
        """
        spec = self.get(family_type)
        if spec is None:
            return []
        issues = self.param_issues(spec, params)
        if zones is not None:
            kinds: list[str] = []
            total = 0
            if isinstance(zones, list):
                total = len(zones)
                for zone in zones:
                    kind = (
                        zone.get("kind") if isinstance(zone, dict) else getattr(zone, "kind", None)
                    )
                    if isinstance(kind, str):
                        kinds.append(kind)
            issues.extend(self.zone_issues(spec, kinds, total))
        return issues


registry = FamilyRegistry()


def register_builtin_families() -> None:
    """Register all built-in families (idempotent; call once at import).

    Called from the engine and store import paths so any process touching
    rules sees the full family set.
    """
    if registry.has("intrusion"):
        return
    from .families import register_all

    register_all(registry)
