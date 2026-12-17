# Rules Reference

Rules turn detections into alarms and metric samples. They are created/edited
via the REST API or the UI (drawn in the camera workspace Rules & Zones panel;
the global overview, templates and capability packs live in Settings → Rules
& Templates); they live in SQLite — there are no rule seed files. The engine
(`src/nanovision/rules/engine.py`) is pure and deterministic: identical inputs
(tracks, rules, clock) always produce identical outcomes, which makes it fully
unit-testable.

Rule types are described by a **family registry**
(`rules/registry.py`): one frozen `FamilySpec` per family (zones, params,
metric keys, evaluator factory). The store validates rule documents against
the registry and the engine dispatches every tick to a per-(camera, rule)
evaluator instance — see "Adding a family" below.

## Web UI

The camera workspace Rules & Zones panel, the Settings → Rules & Templates
overview and the shared rule form (`web/js/components/ruleForm.js`, mounted by
`components/modal.js`) are driven by `GET /rule/families`: the form
renders one control per `ParamSpec` (enum → select, `int`/`float`/`seconds` →
number input with the spec's min/max, `bool` → checkbox, `str` → text,
`str_list` → tag-list editor), pre-fills `default` values, marks `required`
params (e.g. `label_rule.require_labels` cannot be submitted empty), and
validates client-side with the same `rule.unknown_param` / `rule.param_value`
/ `rule.param_range` codes the registry generates before anything is sent.
If a save still fails, the server's `details.issues` list is rendered in the
form. When `/rule/families` is unavailable (older server / registry 503), the
UI falls back to a built-in mirror of the family table
(`web/js/components/paramFields.js`) and shows a "built-in families" badge.

Zone requirements come from the family's `zones` spec, not from per-type
flags: `camera_offline` uses no zones (the zones/objects sections are hidden);
`label_rule`, `zone_count` and `hotspot` accept zero zones (full frame is
watched when empty — a hint says so); `counting` and `line_crossing` require
at least one `line` zone; the remaining area families require at least one
`polygon`/`rectangle` zone. The form rejects drafts that violate the spec
(`rule.zone_required` / `rule.zone_limit`) before submit.

Creation paths:

- **New rule** in the camera workspace Rules & Zones panel (or the Settings
  global Rules overview) opens the form/template picker directly — pick a
  camera, and for zone families the embedded zone editor (the same
  `components/draw.js` used on the camera canvas) draws on the camera's
  snapshot inside the dialog.
- **Template "Use"** (Settings → Rules & Templates) opens the rule form
  pre-filled with the template's defaults (name, type, objects, confidence,
  severity, min duration / cooldown, params, resolve mode, escalation).
- **Template "Draw on camera"** chooses a camera and opens the camera
  workspace rules panel in draw mode:
  `#/camera/<id>?panel=rules&draw=1&template=<id>`. After drawing, "Save
  rule…" opens the same form with the drawn zones attached; when the hash
  carries a `template` param the form pre-fills from that template instead of
  guessing the type from zone shapes (the shape guess remains the fallback for
  template-less draws).

The form's **Actions editor** manages `Rule.actions` rows — `banner`,
`snapshot`, `webhook`, `log`. New rules start with a default banner row.
Webhook rows expose `url` (required, validated client-side), `headers`
(key/value rows, default `Content-Type: application/json`), an optional
HMAC-SHA256 `secret`, `timeout_seconds` (0.5–30) and `allow_private`
(server-flag gated).

In the Settings → Rules & Templates global overview, filter chips **All /
Alerts / Metrics** split rules by the family's `emits_events` flag;
metric-only rows lead with a `metric` badge and
show which metric keys they feed (never alarm copy). Rows carry badges for
schedule, actions, auto-resolve and pack/template provenance; clicking a row
expands a detail panel with zones, family params, schedule, actions and notes.

On the Alerts page (`#/alerts`), the event dialog's **Resolve** button calls
`POST /events/{id}/resolve` and is enabled only for `open` events (mirroring
the store's open-only transition; other states show an explanatory tooltip).
On the History tab, the **Export** control downloads `GET /events/export` as
JSONL or CSV using the server-expressible filters currently set (camera,
severity, state, time range — the client-side title search is not a server
filter).

## Coordinate system

All zone geometry uses **normalized** coordinates `x, y ∈ [0, 1]`, origin at
the top-left of the frame. Detection boxes are `(x1, y1, x2, y2)` normalized.
Rules therefore survive resolution/stream changes.

## Zone kinds

| Kind | `points` | Extras | Use |
| --- | --- | --- | --- |
| `polygon` | 3–64 points | — | restricted areas |
| `rectangle` | exactly 2 (opposite corners) | — | quick areas |
| `line` | exactly 2 (A → B) | `direction` (`both`/`a_to_b`/`b_to_a`), `width` tolerance band (default 0.01) | crossings |
| `point` | exactly 1 | `radius` (default 0.05) | post/proximity |

Reference points: area families use the bbox **bottom-center** (feet); line
crossing uses the bbox **center**.

## Rule fields

`name`, `type`, `camera_id`, `enabled`, `armed`, `severity`
(`info|low|medium|high|critical`), `objects` (class filter; empty = any),
`objects_match` (`any`/`all`), `confidence` (0.05–0.99),
`min_duration_seconds`, `cooldown_seconds`, `cooldown_scope`
(`rule|subject`), `merge_window_seconds`, `zones[]`, `schedule` (timezone +
weekdays + `HH:MM` windows, supports midnight crossing and date exceptions),
`params` (family-specific, registry-validated), `actions[]` (`banner`,
`snapshot`, `webhook`, `log`), `notes`, plus the v2 fields:

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `resolve_mode` | `auto` \| `manual` | `manual` | `auto`: the engine ends the event when the trigger condition clears, the event moves to the terminal `resolved` state. `manual`: the event stays open/acked until a human closes it. |
| `escalation` | list (max 4) | `[]` | Sustained-condition ladder. Each entry is `{"after_seconds": 1..86400, "severity": <severity>}` (unknown keys rejected). While a stateful event is open **and its condition still holds this tick**, the first due entry whose severity outranks the current one upgrades it — never a downgrade. The event's `severity` is persisted, `payload.escalated_to` records the new level, and an `event.updated` WS message is published. |
| `pack_id` | string \| null | null | Capability-pack provenance (set by the pack apply flow; read-only marker). |
| `template_id` | string \| null | null | Rule-template provenance (idempotency key for pack re-apply). |

Gating order per tick: enabled → armed → schedule active → object/confidence
filter → family evaluator → merge window (contributors) → open-event gate →
cooldown. Suppression only affects raising; ending open events is never
suppressed.

## Rule families

17 families are registered: 9 classic and 8 additional ones.
**Metric-only families** (`zone_count`, `counting`, `hotspot`) never
raise events; they emit metrics on every due tick (see "Metrics").

| Family | Category | Zones | Trigger | Clear | Params | Metrics |
| --- | --- | --- | --- | --- | --- | --- |
| `intrusion` | perimeter | ≥1 area | track inside ≥ `min_duration_seconds` (default 0) | zone empty `clear_after_seconds` (2) | `clear_after_seconds`, `min_area`, `max_area` | — |
| `line_crossing` | perimeter | ≥1 line | center segment crosses; direction gated per zone; per-track latch resets after 5 s out of band | transient (raised+ended) | `count_mode` (`per_track`/`per_crossing`), `direction`, `min_area`, `max_area` | — |
| `loitering` | behavior | ≥1 area | inside ≥ 30 s (default) with mean speed ≤ `max_speed` (0.02 n/s); sustained speeding clears the episode | leaves or speeds up 5 s | `max_speed`, `clear_after_seconds`, `min_area`, `max_area` | — |
| `dwell` | behavior | ≥1 area | presence reaches `min_duration_seconds` (≥1) | track absent 2 s | `trigger_once_per_track` (default true), `clear_after_seconds`, `min_area`, `max_area` | — |
| `region_entrance` | perimeter | ≥1 area | outside→inside transition (needs prior position) | transient | `clear_after_seconds` (whitelisted, unused), `min_area`, `max_area` | — |
| `region_exit` | perimeter | ≥1 area | inside→outside after ≥ `min_duration_seconds` inside | transient | `clear_after_seconds` (whitelisted, unused), `min_area`, `max_area` | — |
| `crowd_density` | capacity | ≥1 area | count inside ≥ `count_threshold` (default 3, ≥2) for `min_duration_seconds` | count below threshold `clear_after_seconds` (10) | `count_threshold`, `clear_after_seconds`, `min_area`, `max_area` | — |
| `absence` | capacity | ≥1 area/point | zero qualifying tracks for `min_duration_seconds` (default 60) | any track inside `clear_after_seconds` (5); otherwise stays open | `clear_after_seconds`, `min_area`, `max_area` | — |
| `camera_offline` | health | none (optional) | capture not producing frames ≥ `offline_seconds` (15); evaluated during outages via no-frame health ticks | stream back online 10 s | `offline_seconds`; event `kind=health` | — |
| `presence` | perimeter | 1–8 areas | any qualifying track inside ≥ `min_duration_seconds` (default 0) — one rule-level event | zone empty `clear_after_seconds` (2) → auto-resolve | `clear_after_seconds`, `min_area`, `max_area` | — |
| `zone_count` | metric | 0–8 areas (none = full frame) | never alarms; emits occupancy gauges per `interval_seconds` (1) | — | `per_class` (default true), `interval_seconds`, `min_area`, `max_area` | `zone.count`, `zone.count.<class>`, `zone.dwell_max` |
| `counting` | metric | 1–8 lines | never alarms; counts gated crossings like `line_crossing` | — | `direction`, `interval_seconds`, `min_area`, `max_area` | `counting.count_in`, `counting.count_out`, `counting.count_net` (counters), `counting.rate_per_min` (gauge, 60 s window) |
| `object_left` | safety | 1–4 areas | NEW track (first seen after the `ignore_existing_seconds` startup window, default 60) inside ≥ `min_duration_seconds` (default 10) | track absent `clear_after_seconds` (5); latched once per track until then | `min_duration_seconds`, `clear_after_seconds`, `ignore_existing_seconds`, `min_area`, `max_area` | — |
| `object_removed` | safety | 1–4 areas | track baselined inside during `baseline_seconds` (30) then absent ≥ `min_duration_seconds` (5); `started_at` = absence start | object returns, or open ≥ `rearm_seconds` (300); re-arm needs a fresh baseline window | `baseline_seconds`, `min_duration_seconds`, `rearm_seconds`, `min_area`, `max_area` | — |
| `no_parking` | vehicle | 1–8 areas | vehicle class (per `objects` param, default `car`) dwelling ≥ `dwell_seconds` (60) | vehicle gone `clear_after_seconds` (10); latched per track until then | `objects` (vehicle classes), `dwell_seconds`, `clear_after_seconds`, `min_area`, `max_area` | — |
| `label_rule` | safety | 0–8 areas (none = whole frame) | `require`: track inside carries NONE of `require_labels`; `forbid`: track carries ANY of them. Labels come from a detector stage (`label_stage`, default `ppe`); `min_duration_seconds` gates the raise | violation stops (label gained/lost) or track gone `clear_after_seconds` (3) | `mode` (`require`/`forbid`), `require_labels` (required), `label_stage`, `clear_after_seconds`, `min_area`, `max_area` | — |
| `hotspot` | metric | 0–1 area (none = full frame) | never alarms; per-cell distinct-track counts in a `grid`×`grid` (8 or 16) lattice over `window_seconds` (600) | — | `grid`, `window_seconds`, `interval_seconds` (5), `min_area`, `max_area` | `hotspot.cells` (list of grid² counts, row-major), `hotspot.peak` |

Shared semantics:

- `started_at` is always the **first qualifying observation**, even when
  `min_duration_seconds` delayed the raise (for `object_removed` it is the
  absence start, for `absence` the emptiness start).
- Transient families (line_crossing, region_entrance/exit) are raised and
  immediately ended (`payload.transient` marks them; the banner still shows
  until acknowledged).
- Line direction precedence: `params.direction` wins whenever explicitly set
  to a valid direction — including `both`, which disables gating; otherwise
  the zone's own `direction` applies.
- Merge window anchor: a new trigger merges into an open event while
  `now − last_accepted_contributor ≤ merge_window_seconds`; no-op merges do
  not move the anchor, so a steady crowd cannot extend the window forever.
- Per-track state is pruned after 30 minutes of silence (tracks holding an
  open event are exempt), cooldown anchors after 24 hours.

### Family details

- **presence** — a rule-level occupancy watchdog. Unlike `intrusion` there is
  no minimum-duration gate by default; the event opens as soon as a
  qualifying track is inside and escalates while occupancy holds.
- **zone_count** — gauges per interval: total count, `zone.count.<class>` for
  every present class when `per_class` is on, and `zone.dwell_max` (longest
  continuous in-zone stay among currently-inside tracks, 0.0 when empty).
- **counting** — tripwire counting without alarms. Line semantics are
  identical to `line_crossing` (bbox-center reference, band width, 5 s
  out-of-band latch reset, direction gate). Emissions are increments
  (`accumulate=True`); the sink sums them into running totals. The rate gauge
  counts crossings in the last 60 s.
- **object_left** — objects already present during the startup window are
  latched as scenery and never trigger; the window boundary is inclusive.
- **object_removed** — lifecycle per monitored track: baseline (first
  `baseline_seconds`) → armed (absence ≥ `min_duration_seconds` raises,
  confidence 0.0 like `absence`) → resolve (return, or `rearm_seconds`
  timeout) → re-arm (present for a full baseline window again).
- **no_parking** — per-vehicle dwell alarm, distinct from `intrusion` by
  vehicle class scope, dwell-based trigger and a `dwell` payload field.
- **label_rule** — compliance over an attached stage's labels
  (`track.labels[<label_stage>]`). When the configured stage is not
  configured on the camera the rule never triggers and reports
  `runtime_blocked: "stage_missing"` (surfaced by `GET /rules/{id}`).
- **hotspot** — a cell's value is the number of DISTINCT tracks seen in it
  within the window; sightings expire with the window. `hotspot.cells` is a
  list value (row-major); the metrics layer flattens it on the wire.

## Resolve modes and escalation

- `resolve_mode="manual"` (default): engine-ended events keep the usual
  open → acked → closed lifecycle (ended events carry `ended_at` and drop out
  of the open set).
- `resolve_mode="auto"`: when the engine ends the event because the trigger
  condition cleared, the event is moved to the terminal **`resolved`** state
  (`ended_at` backfilled, `closed_at` stamped). The batch endpoints
  (`POST /events/batch`, `POST /events/batch_by_filter`) perform the same
  `resolve` transition (open events only; acked/closed/resolved are
  untouched). Manual-mode events are never auto-resolved; the batch
  endpoints accept `resolve_only_if_auto: true` to skip them explicitly.
- Escalation only applies while the condition **still holds**: ladder entries
  are applied in ascending `after_seconds` order, the first due + outranking
  entry wins, severity never downgrades, and each upgrade publishes
  `event.updated` with `payload.escalated_to` set.

## Metrics

Families emit samples through the engine's metric sink
(`src/nanovision/metrics/`). Two key kinds:

- **Gauges** (`accumulate=False`): absolute values per emission
  (`zone.count`, `zone.count.<class>`, `zone.dwell_max`,
  `counting.rate_per_min`, `hotspot.cells`, `hotspot.peak`).
- **Counters** (`accumulate=True`): increments; the sink sums them into a
  running total that survives restarts (`counting.count_in/out/net`).

Storage: raw rows in the `metrics` table plus per-minute rollups in
`metrics_1m` (`vmin/vmax/vavg/vlast/n` per `(camera_id, key, minute)`).
Writes are rate-limited to `NV_METRICS_MAX_RATE` (default 20) samples per
camera/key-second; retention is configured at runtime with `PUT
/storage/rules` (`metrics_keep_days`, default 7; `metrics_max_mb` optional
size cap) and enforced by the storage cleanup worker. See docs/API.md for the
REST endpoints and the WS `metrics` message.

## Adding a family

Families live in `rules/families/*.py` and are registered in the
process-wide registry (`rules/registry.py`). To add one:

1. Write an evaluator class deriving `FamilyEvaluator`
   (`rules/families/common.py`) with `evaluate(ctx)`; keep per-episode state
   on `self` (bindings are rebuilt on camera/rule resets) and raise/end
   events only through `ctx.emit` / `ctx.end_event`. Use `ctx.metric(key,
   value, accumulate=...)` for metrics and `ctx.block("reason")` for
   environmental blocking (e.g. `stage_missing`).
2. Build a `FamilySpec(type=..., name=..., category=..., description=...,
   zones=ZoneSpec(...), params={...: ParamSpec(...)}, emits_events=True,
   metric_keys=(...), factory=YourEvaluator)` in the module's `_build_specs()`
   and add it to the module's `SPECS`.
   - `category` must be one of `perimeter|behavior|capacity|safety|vehicle|metric|health`.
   - `ZoneSpec(kinds, min_count, max_count, optional, full_frame_when_empty)`
     drives zone validation (`rule.zone_required` / `rule.zone_limit`).
   - `ParamSpec(kind=enum|int|float|bool|seconds|str|str_list, default, min,
     max, choices, required, title, help)` generates validation:
     unknown params → `rule.unknown_param`, bad values → `rule.param_value`,
     out-of-range → `rule.param_range`.
3. `register_all()` in `rules/families/__init__.py` picks the module up
   (registration happens on the engine/store import path and is idempotent).
4. Optionally add a template entry in `rules/templates.py`
   (`tpl.<family>.v1`).

External code (capability packs) may register additional families through
`nanovision.rules.registry.registry.add(spec)` — the same validation applies.

## Cooldown and merge

- `cooldown_scope=rule`: no new event from this rule for N seconds after a raise.
- `cooldown_scope=subject`: keyed per primary track instead.
- `merge_window_seconds > 0`: additional triggers within the window of an open
  event are appended as contributors (track ids) instead of new events.

## Schedule

```json
{
  "timezone": "Asia/Shanghai",
  "days": [1, 2, 3, 4, 5],
  "windows": [{"start": "08:00", "end": "18:00"}],
  "exceptions": [{"date": "2026-10-01", "windows": []}]
}
```

ISO weekdays (1=Mon), empty = all days; empty windows = always active;
`end ≤ start` crosses midnight (belongs to the start day); exceptions
override the whole day. A rule fires only when **armed AND schedule active**.

## Actions

| Action | Behavior |
| --- | --- |
| `banner` (default) | UI alarm banner on the camera's tile via WS |
| `snapshot` | evidence JPEG written to `data/snapshots/evidence/<event>.jpg` |
| `webhook` | POST `{schema_version, event, camera, rule}` JSON; optional `headers`, `secret` (HMAC-SHA256 `X-NV-Signature: sha256=…`), `timeout_seconds`; loopback/private targets refused unless `allow_private` |
| `log` | structured log line |

Every event always becomes an `event.created` WS message and an SQLite row;
actions run after persistence, one failure never affects others.

## Templates

`GET /api/v1/rule/templates` returns 18 built-in templates (one or more per
family) with defaults, a `zone_hint` for the drawing editor and, for the
additional families' templates, a `pack` hint and `needs_zone` flag used by
the pack apply flow. Classic ids: `tpl.intrusion.v1`, `tpl.line_crossing.v1`,
`tpl.loitering.v1`, `tpl.dwell.v1`, `tpl.region_entrance.v1`,
`tpl.region_exit.v1`, `tpl.crowd_density.v1`, `tpl.absence.v1`,
`tpl.camera_offline.v1`; additional ids: `tpl.presence.v1`,
`tpl.zone_count.v1`, `tpl.counting.v1`, `tpl.object_left.v1`,
`tpl.object_removed.v1`, `tpl.no_parking.v1`, `tpl.ppe_missing.v1`,
`tpl.smoking.v1`, `tpl.hotspot.v1`.

## Capability packs

A pack bundles model-stage config, rule templates and family requirements
into one installable unit (`src/nanovision/plugins/`):

```
<pack_id>/
  pack.json          # manifest
  templates/*.json   # rule template documents (full documents)
  README.md
```

Manifest (`pack.json`) fields: `id` (`^[a-z0-9][a-z0-9_.-]*$`), `name`,
`version`, `template_ids` (all four required), plus optional `description`,
`categories`, `stages` (camera analysis stages: `name`, `model`, `input`,
`classes`, `confidence`), `labels` (stage name → label vocabulary),
`metrics` (advertised metric keys), `requirements` (e.g.
`{"family_types": [...]}`). Every `template_ids` entry must have a matching
`templates/<id>.json` document (`id`/`type`/`name` required; optional
`defaults`, `zones`, `needs_zone`).

Built-in packs: `ppe` (helmet compliance, crop stage `ppe`),
`smoking` (cigarette/smoke, crop stage `smoke`), `parking` (no-parking +
gate counting), `footfall` (counting / zone occupancy / heatmap — metric
only, no extra model). External packs are scanned from `NV_PLUGIN_DIR`
subdirectories with the same layout; they may not shadow builtin template
ids. Invalid packs never break listing: they are surfaced in the `errors`
array of `GET /api/v1/packs`.

Authoring checklist:

1. Create the directory with a valid `pack.json` (id must be unique;
   template ids must not collide with builtin packs).
2. Write one JSON template document per rule the pack installs — same shape
   as `GET /rule/templates` entries (`defaults` pre-fill the rule form and
   pass rule validation unchanged; `needs_zone: true` marks templates whose
   rules require a drawn zone).
3. If the pack needs a second-stage model, declare it under `stages` with
   `"model": "custom:your_model.pt"` — apply replaces `custom:*` with the
   `model_path` from the request, or reports a `stage_pending_model`
   warning so the UI can prompt for the file.
4. Drop the directory into `NV_PLUGIN_DIR` and check `GET /api/v1/packs`;
   apply with `POST /api/v1/packs/{id}/apply` (idempotent — existing rules
   are `kept`, re-apply updates nothing).

Note: templates that require zones are installed with their zones empty; the
UI flags them (`needs_zone`) and they trigger only after a zone is drawn via
the rule editor.

## Validation

`RuleStore.validate` returns per-issue `{"code", "message", "severity"}`;
`create` refuses rules with errors. Notable codes: `rule.zone_required`
(family/zone mismatch), `rule.zone_limit` (family zone cap),
`rule.zone_invalid` (point counts, out-of-range), `rule.unknown_param` /
`rule.param_value` / `rule.param_range` (registry-generated param
validation), `rule.resolve_mode_invalid`, `rule.escalation_invalid`,
`rule.pack_id_invalid`, `rule.type_unknown`, `rule.schedule_invalid`,
`rule.camera_missing`. Templates (18) provide sane defaults via
`GET /api/v1/rule/templates`.

## API quick reference

```
GET/POST   /api/v1/rules            GET /api/v1/rule/templates
GET/PATCH/DELETE /api/v1/rules/{id}          POST /api/v1/rules/validate
POST /api/v1/rules/{id}/arm {"armed": true}
POST /api/v1/rules/{id}/test {"duration_seconds": 10}
GET        /api/v1/packs            POST /api/v1/packs/{id}/apply
GET        /api/v1/metrics/latest | /metrics/keys | /metrics/series
```
