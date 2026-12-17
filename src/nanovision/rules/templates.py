"""Ready-made rule templates (pure data).

Each entry drives the "create rule from template" flow in the UI and the
``GET /rule/templates`` endpoint. ``defaults`` pre-fill the rule form and pass
:meth:`RuleStore.validate` unchanged; ``zone_hint`` is shown while the user
draws the zone on the live tile. Templates for the additional families also
carry a ``pack`` hint (capability pack id or None) and ``needs_zone``
(zone-less templates are created armed=false by the pack apply flow).
"""

from __future__ import annotations

RULE_TEMPLATES: list[dict] = [
    {
        "id": "tpl.intrusion.v1",
        "type": "intrusion",
        "name": "Intrusion zone",
        "category": "perimeter",
        "description": "Raises an alarm when an object stays inside a protected area for the "
        "configured time. Best for restricted zones such as fenced compounds or back rooms.",
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 2.0,
            "cooldown_seconds": 30.0,
            "severity": "high",
            "params": {"clear_after_seconds": 2.0},
        },
        "zone_hint": "Draw a polygon around the restricted area people must not enter.",
    },
    {
        "id": "tpl.line_crossing.v1",
        "type": "line_crossing",
        "name": "Line crossing",
        "category": "perimeter",
        "description": "Raises a transient alarm each time an object crosses a drawn tripwire "
        "line, optionally filtered by crossing direction.",
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 0.0,
            "severity": "medium",
            "params": {"count_mode": "per_track"},
        },
        "zone_hint": "Draw a line across the path to watch (e.g. along a fence line), then pick the allowed direction.",
    },
    {
        "id": "tpl.loitering.v1",
        "type": "loitering",
        "name": "Loitering",
        "category": "behavior",
        "description": "Detects objects that stay within an area unusually long while barely "
        "moving. Useful for ATMs, stairwells and parking garages at night.",
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 30.0,
            "cooldown_seconds": 30.0,
            "severity": "medium",
            "params": {"max_speed": 0.02, "clear_after_seconds": 5.0},
        },
        "zone_hint": "Draw a polygon covering the spot where people should not linger.",
    },
    {
        "id": "tpl.dwell.v1",
        "type": "dwell",
        "name": "Dwell",
        "category": "behavior",
        "description": "Raises an alarm when a specific object remains in an area longer than "
        "the configured time, once per object until it leaves.",
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 60.0,
            "cooldown_seconds": 60.0,
            "severity": "low",
            "params": {"trigger_once_per_track": True, "clear_after_seconds": 2.0},
        },
        "zone_hint": "Draw a polygon around the area of interest (e.g. a shelf or a counter).",
    },
    {
        "id": "tpl.region_entrance.v1",
        "type": "region_entrance",
        "name": "Region entrance",
        "category": "perimeter",
        "description": "Raises a transient alarm the moment an object enters the region from "
        "outside, for instant entry detection.",
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 0.0,
            "severity": "medium",
            "params": {"clear_after_seconds": 2.0},
        },
        "zone_hint": "Draw a polygon covering the entry area (e.g. a gate or a doorway).",
    },
    {
        "id": "tpl.region_exit.v1",
        "type": "region_exit",
        "name": "Region exit",
        "category": "perimeter",
        "description": "Raises a transient alarm when an object that stayed in the region "
        "leaves it, useful for tailgating and abandoned-object follow-up.",
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 0.0,
            "severity": "medium",
            "params": {"clear_after_seconds": 2.0},
        },
        "zone_hint": "Draw a polygon covering the area an object must leave to trigger.",
    },
    {
        "id": "tpl.crowd_density.v1",
        "type": "crowd_density",
        "name": "Crowd density",
        "category": "capacity",
        "description": "Raises an alarm when the number of objects inside an area reaches the "
        "configured count, e.g. queue overflow or occupancy limits.",
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 30.0,
            "severity": "medium",
            "params": {"count_threshold": 3, "clear_after_seconds": 10.0},
        },
        "zone_hint": "Draw a polygon covering the area with the occupancy limit.",
    },
    {
        "id": "tpl.absence.v1",
        "type": "absence",
        "name": "Absence",
        "category": "capacity",
        "description": "Raises an alarm when no expected object is detected inside an area "
        "for the configured time, e.g. an unattended stall or an empty post.",
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 60.0,
            "cooldown_seconds": 30.0,
            "severity": "medium",
            "params": {"clear_after_seconds": 5.0},
        },
        "zone_hint": "Draw a polygon around the spot where something (or someone) should be present.",
    },
    {
        "id": "tpl.camera_offline.v1",
        "type": "camera_offline",
        "name": "Camera offline",
        "category": "health",
        "description": "Raises a health alarm when the camera stops delivering frames for the "
        "configured time and clears it once the stream recovers.",
        "defaults": {
            "objects": [],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 30.0,
            "severity": "critical",
            "params": {"offline_seconds": 15.0},
        },
        "zone_hint": "No zones needed - this rule watches the camera health itself.",
    },
    # ------------------------------------------------- additional families
    # Classic templates above keep their ids and defaults; each template here
    # carries a pack hint and resolve_mode/escalation defaults consistent with
    # the resolve-mode contract.
    {
        "id": "tpl.presence.v1",
        "type": "presence",
        "name": "Presence",
        "category": "perimeter",
        "description": "Keeps an alarm open while any object is inside the area and "
        "auto-resolves once the area stays empty for the clear window.",
        "pack": None,
        "needs_zone": True,
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 30.0,
            "severity": "medium",
            "resolve_mode": "manual",
            "params": {"clear_after_seconds": 2.0},
        },
        "zone_hint": "Draw a polygon around the area that must stay occupied or guarded.",
    },
    {
        "id": "tpl.zone_count.v1",
        "type": "zone_count",
        "name": "Zone Count",
        "category": "metric",
        "description": "Live occupancy gauges for an area (or the whole frame): total "
        "count, per-class counts and the longest current dwell. Never raises alarms.",
        "pack": "footfall",
        "needs_zone": False,
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 0.0,
            "severity": "info",
            "params": {"per_class": True, "interval_seconds": 1.0},
        },
        "zone_hint": "Optional: draw the area to count; without a zone the full frame is counted.",
    },
    {
        "id": "tpl.counting.v1",
        "type": "counting",
        "name": "Footfall Counting",
        "category": "metric",
        "description": "Tripwire counting without alarms: per-direction in/out/net "
        "counters plus a rolling per-minute crossing rate.",
        "pack": "footfall",
        "needs_zone": True,
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 0.0,
            "severity": "info",
            "params": {"direction": "both", "interval_seconds": 1.0},
        },
        "zone_hint": "Draw a line across the walkway to count crossings (in = along the drawn direction).",
    },
    {
        "id": "tpl.object_left.v1",
        "type": "object_left",
        "name": "Object Left",
        "category": "safety",
        "description": "Unattended-object detection: a new object that enters the area "
        "and stays raises an alarm until it is gone. Objects already present at start "
        "are ignored.",
        "pack": None,
        "needs_zone": True,
        "defaults": {
            "objects": ["backpack", "suitcase", "handbag"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 30.0,
            "severity": "high",
            "resolve_mode": "manual",
            "params": {
                "min_duration_seconds": 10.0,
                "clear_after_seconds": 5.0,
                "ignore_existing_seconds": 60.0,
            },
        },
        "zone_hint": "Draw a polygon around the area where left objects must be reported.",
    },
    {
        "id": "tpl.object_removed.v1",
        "type": "object_removed",
        "name": "Object Removed",
        "category": "safety",
        "description": "Missing-object detection: an object baselined inside the area "
        "that disappears raises a critical alarm until it returns or the rearm "
        "timeout resolves the episode.",
        "pack": None,
        "needs_zone": True,
        "defaults": {
            "objects": [],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 0.0,
            "severity": "critical",
            "resolve_mode": "manual",
            "params": {
                "baseline_seconds": 30.0,
                "min_duration_seconds": 5.0,
                "rearm_seconds": 300.0,
            },
        },
        "zone_hint": "Draw a polygon around the object that must remain in place.",
    },
    {
        "id": "tpl.no_parking.v1",
        "type": "no_parking",
        "name": "No Parking",
        "category": "vehicle",
        "description": "Vehicle dwelling in the zone beyond the dwell time raises an "
        "alarm until it drives away; ideal for fire lanes and loading docks.",
        "pack": "parking",
        "needs_zone": True,
        "defaults": {
            "objects": ["car"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 30.0,
            "severity": "high",
            "resolve_mode": "auto",
            "params": {
                "objects": ["car"],
                "dwell_seconds": 60.0,
                "clear_after_seconds": 10.0,
            },
        },
        "zone_hint": "Draw a polygon covering the no-parking area (fire lane, hydrant, dock).",
    },
    {
        "id": "tpl.ppe_missing.v1",
        "type": "label_rule",
        "name": "PPE Missing (Helmet)",
        "category": "safety",
        "description": "Requires every person inside the area to carry a helmet label "
        "from the 'ppe' stage; escalates to critical when the violation persists.",
        "pack": "ppe",
        "needs_zone": False,
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 1.0,
            "cooldown_seconds": 30.0,
            "severity": "high",
            "resolve_mode": "auto",
            "escalation": [{"after_seconds": 30, "severity": "critical"}],
            "params": {
                "mode": "require",
                "require_labels": ["helmet"],
                "label_stage": "ppe",
                "clear_after_seconds": 3.0,
            },
        },
        "zone_hint": "Optional: draw the compliance area; without a zone every person is checked.",
    },
    {
        "id": "tpl.smoking.v1",
        "type": "label_rule",
        "name": "Smoking Detection",
        "category": "safety",
        "description": "Forbids cigarette or smoke labels (from the 'smoke' stage) on "
        "any object inside the area.",
        "pack": "smoking",
        "needs_zone": False,
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 1.0,
            "cooldown_seconds": 30.0,
            "severity": "high",
            "resolve_mode": "auto",
            "params": {
                "mode": "forbid",
                "require_labels": ["cigarette", "smoke"],
                "label_stage": "smoke",
                "clear_after_seconds": 3.0,
            },
        },
        "zone_hint": "Optional: draw the smoke-free area; without a zone it applies everywhere.",
    },
    {
        "id": "tpl.hotspot.v1",
        "type": "hotspot",
        "name": "Hotspot Heatmap",
        "category": "metric",
        "description": "Grid heatmap of where objects spend time: per-cell distinct-track "
        "counts over a sliding window plus the peak cell. Never raises alarms.",
        "pack": "footfall",
        "needs_zone": False,
        "defaults": {
            "objects": ["person"],
            "confidence": 0.5,
            "min_duration_seconds": 0.0,
            "cooldown_seconds": 0.0,
            "severity": "info",
            "params": {"grid": 8, "window_seconds": 600.0, "interval_seconds": 5.0},
        },
        "zone_hint": "Optional: draw the area to heatmap; without a zone the full frame is gridded.",
    },
]


def template_by_id(template_id: str) -> dict | None:
    """Return one template by id, or None."""
    for tpl in RULE_TEMPLATES:
        if tpl["id"] == template_id:
            return tpl
    return None
