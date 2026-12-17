# NanoVision REST + WebSocket API

> **Pinned by tests**: endpoints, shapes and status codes below are checked
> against the running implementation by the contract test suite
> (`tests/contract/`) and the API tests (`tests/api/`).

Base: `/api/v1`. JSON, snake_case. Timestamps RFC 3339 (`2026-12-14T02:39:20.123Z`).
Errors: `{"error": {"code", "message", "details"}}` — `400 validation_failed`,
`401 unauthorized`, `404 not_found`, `409 conflict`/`revision_mismatch`,
`501 unsupported_capability`, `502 upstream_error` (ONVIF probe/discovery
failures), `503 dependency_unavailable` (+ `reid_disabled`/`reid_no_detector`
for ReID degradation), `500 internal_error`.
Every response carries an `X-Request-Id` header.
List endpoints: `{"items": [...], "total": n}` (events and ReID tracks use
`{"items", "next_cursor"}` with keyset cursors).
Auth: when `NV_API_TOKEN` is set, send `Authorization: Bearer <token>`
(images/streams accept `?token=`; `GET /system/ping` is exempt).

## System

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/system/ping` | `{"pong": true}` (unauthenticated) |
| GET | `/system/info` | version, resolved device, model classes, counts, uptime |
| GET | `/system/settings` | **read-only** effective-config view (see below) |
| GET | `/system/health` | db / detector / per-camera checks |

### System settings (read-only)

`GET /system/settings` reports the effective configuration the server was
started with. `Settings` is a frozen dataclass built from the environment
(`NV_*` variables) at construction time — runtime patching is out of scope;
restart with different env vars instead. Secrets are never included
(`api_token_set` is a boolean). Storage sizes are live directory/file sums
from the derived paths; missing directories report `0`
(`snapshots_bytes` excludes `snapshots/evidence`, which is counted
separately; `db_bytes` includes the SQLite `-wal`/`-shm` sidecars;
`data_free_bytes` is the free space on the volume holding `data_dir`).
The `retention` block reports the runtime storage rules: `{"mode": "runtime",
"rules": <GET /storage/rules shape>}`; edit them via `PUT /storage/rules`
(not env vars).

```json
{
  "server": {"host": "127.0.0.1", "port": 8000, "api_token_set": true,
              "max_cameras": 64, "log_level": "INFO",
              "allow_private_webhooks": false},
  "analysis": {"device": {"requested": "auto", "resolved": "mps"},
                "model": "yolo11n.pt", "confidence": 0.35, "image_size": 640,
                "analysis_max_fps": 15.0, "workers": 1},
  "retention": {"mode": "runtime", "rules": {"enabled": true,
                 "event_keep_days": 30, "event_max_mb": 0, "reid_keep_days": 7,
                 "reid_max_mb": 0, "metrics_keep_days": 7, "metrics_max_mb": 0,
                 "logs_keep_days": 14, "logs_max_mb": 0, "global_max_mb": 0,
                 "sweep_interval_seconds": 3600, "updated_at": null}},
  "media": {"jpeg_quality": 70, "clip_ring_seconds": 12.0,
             "clip_post_seconds": 5.0, "clip_width": 640,
             "rtsp_transport": "tcp"},
  "reid": {"mode": "auto", "max_tracks": 50000, "embedder": "auto"},
  "metrics_push": {"max_rate": 20},
  "storage": {"db_bytes": 0, "clips_bytes": 0, "snapshots_bytes": 0,
               "evidence_bytes": 0, "reid_bytes": 0, "models_bytes": 0,
               "data_free_bytes": 0},
  "paths": {"data_dir": "…/data", "db_path": "…/data/nanovision.db"}
}
```

## Cameras

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/cameras` | all cameras with status (fps, state, detail) |
| POST | `/cameras` | create: `source_kind` `rtsp`/`onvif` (anything else → 400 `validation_failed` unless a plugin registered the kind); onvif body carries `onvif: {endpoint, username, password, profile_token?, stream_uri?, snapshot_uri?}`; rtsp `source_url` = `rtsp://user:pass@host/path` |
| GET/PATCH/DELETE | `/cameras/{id}` | PATCH: name/location/tags/enabled/analysis/stream/onvif/source_url (pass `"revision": <n>` in the body to guard; stale → 409 `revision_mismatch`). `source_url` is editable for `rtsp` cameras only (changing it restarts capture on the new source). `analysis` accepts `stages` (multi-stage inference, max 3 — see docs/SPEC.md §6); an invalid stage config surfaces as camera `error` status. DELETE → 204. Optional `?purge_data=1\|true\|0\|false` (default `false`): when true, also deletes the camera's rules, events + evidence/clips, ReID tracks + crops, metrics rows and the `nvr:<camera_id>` settings key; other cameras and global ReID saved searches are untouched. Invalid flag → 400 `validation_failed`; unknown camera → 404 |
| GET | `/cameras/{id}/snapshot.jpg?overlay=0\|1` | latest JPEG (409 `camera_offline` before first frame) |
| GET | `/cameras/{id}/stream.mjpeg?overlay=0\|1&max_fps=` | multipart MJPEG live stream |
| GET | `/cameras/{id}/detections` | latest `DetectionFrame` JSON or `null` |
| POST | `/cameras/{id}/ptz/move` | `{pan_speed, tilt_speed, zoom_speed}` in −1..1 (501 without PTZ) |
| POST | `/cameras/{id}/ptz/stop` · `/ptz/preset` | `{preset_token}` |
| GET | `/cameras/{id}/ptz/presets` | the device's real preset list via the ONVIF PTZ service (`GetPresets`): `{"items": [{"token", "name"}], "total": N}` (empty items when the device reports none). `400 not_onvif` for non-ONVIF cameras, `501 unsupported_capability` when the camera lacks PTZ, `502 onvif_error` when the device fails |
| POST | `/cameras/test` | probe without saving: `{source_kind, source_url, onvif?}` — `onvif` runs the device probe, `rtsp` opens the stream and reports `detail` `{opened, width, height, fps, codec?}` (e.g. `H.264` / `H.265`); any other kind → 400 `validation_failed`. Credentials embedded in an RTSP URL are redacted from error messages |

Camera JSON (abridged):

```json
{
  "id": "01a2…", "name": "Front Gate", "source_kind": "rtsp",
  "enabled": true, "location": "Main entrance", "tags": ["outdoor"],
  "source_url": "rtsp://***@192.168.1.10:554/Streaming/Channels/101",
  "analysis": {"mode": "always_on", "target_fps": 10, "decode_width": 960,
                "model": null, "confidence": 0.5, "classes": [],
                "enabled_preview": true,
                "stages": [{"name": "ppe", "model": "yolo11n.pt", "input": "crop:person",
                             "classes": ["helmet", "no_helmet"], "confidence": 0.4,
                             "image_size": 224, "run_every_ms": 500}]},
  "stream": {"max_width": 1280, "jpeg_quality": 70, "target_fps": 12},
  "status": {"state": "online", "detail": "", "fps_capture": 29.8,
              "fps_inference": 9.9, "last_frame_at": "2026-12-14T03:04:05.123Z"},
  "has_onvif": false, "ptz": false, "onvif_endpoint": null, "revision": 3,
  "created_at": "…", "updated_at": "…"
}
```

Credentials are never returned (`has_onvif`/`ptz` flags and the endpoint host
only). Resolved RTSP URLs of ONVIF cameras are not exposed. Camera payloads
carry no `recording` block (there is no continuous recording; long-term video
lives on an external NVR).

## ONVIF

| Method | Path | Body |
| --- | --- | --- |
| POST | `/onvif/discover` | `{"timeout": 4, "mode?": "multicast"\|"unicast"\|"both", "targets?": ["host:port", …]}` → `{"items": [{address, xaddrs, scopes, endpoint, via}], "total": n}` (empty when no devices answer). `targets` (max 16) probes those endpoints directly instead of — with `unicast` — or in addition to (`both`) multicast; for camfarm/CI hosts where UDP multicast is unavailable. `targets` without `mode` defaults to `unicast`; each item's `via` is `multicast`\|`unicast`. Invalid `mode`/`targets` → 400 |
| POST | `/onvif/probe` | `{"endpoint", "username?", "password?", "profile_token?"}` → `{"ok", "device_info", "profiles", "profile_token", "snapshot_uri", "stream_uri", "ptz", "endpoint"}`. `profile_token` selects the media profile whose `GetStreamUri`/`GetSnapshotUri` are resolved (default: first profile; unknown token falls back to the first and the result's `profile_token` reports which profile the URIs belong to). Honors nonstandard device-service paths (falls back to `/onvif/device_service` and reports the endpoint that worked); failed/unreachable host → 200 `{"ok": false, "error": "…"}`; missing endpoint → 400 envelope |
| POST | `/cameras/{id}/probe` | optional body `{"profile_token?"}`. Re-probes an adopted ONVIF camera with its stored endpoint + credentials, refreshes the `onvif` block (device info incl. profiles, stream/snapshot URIs, active profile token, PTZ flag, working endpoint) with a revision bump, returns the updated public camera dict. A `profile_token` switches the camera to that media profile (e.g. H.265 main → H.264 sub stream): its URIs are resolved and stored, and `source_url` tracks the new stream URI so capture restarts. `GET` alias uses the stored profile token. `400 not_onvif` for non-ONVIF cameras, `404` unknown id, `502 onvif_probe_failed` when the device does not answer |
| GET | `/cameras/{id}/onvif/profiles` | media profiles known from the last probe: `{"items": [{token, name, width, height, encoder}], "total": n, "profile_token": <active token|null>, "encoder": <active encoder>}`. Tokens/names/resolutions only — never credentials or URIs. `400 not_onvif`, `404` unknown id |

## Rules

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/rules?camera_id=` | all rules (serialized) |
| POST | `/rules` | validated; `400` with `{"error": {"code": "rule.zone_required", …}}` on invalid |
| GET/PATCH/DELETE | `/rules/{id}` | PATCH honors `If-Match` revision (409 on stale). GET adds `runtime_blocked: "<reason>"` when the engine currently cannot run the rule (e.g. `stage_missing` for a `label_rule` whose stage the camera does not run) |
| POST | `/rules/{id}/arm` | `{"armed": true\|false}` |
| POST | `/rules/{id}/test` | `{"duration_seconds": 10}` (≤60, min 1) → `{"would_trigger", "duration_seconds", "summary", "observations"}` — evaluates against live detections without persisting |
| POST | `/rules/validate` | draft → `{"valid", "errors", "warnings"}` |
| GET | `/rule/templates` | 18 built-in templates with defaults |
| GET | `/rule/families` | `{"families": [FamilySpec…], "total": 17}` — serialized rule family registry for the param-driven UI form (see below); `503 dependency_unavailable` when the registry is unavailable |

### Rule families

`GET /rule/families` serializes the 17 registered `FamilySpec`s (declaration
fields only — the evaluator `factory` is never exposed; tuples become lists;
values are JSON-safe; families are sorted by `id`):

```json
{
  "id": "no_parking", "name": "No Parking", "category": "vehicle",
  "description": "…",
  "emits_events": true,
  "metric_keys": [],
  "zones": {"kinds": ["polygon", "rectangle"], "min_count": 1,
             "max_count": 8, "optional": false, "full_frame_when_empty": false},
  "requires_labels": null,
  "params": [{"key": "dwell_seconds", "kind": "seconds", "title": "…",
               "help": "…", "default": 60, "required": false,
               "min": 1, "max": null, "exclusive_min": false, "choices": null}]
}
```

- `zones` carries the zone requirement: `kinds` (accepted geometry kinds,
  sorted), `min_count`/`max_count`, `optional` (family ignores zones, e.g.
  `camera_offline` — zones present then yield a validation *warning*) and
  `full_frame_when_empty` (zone-less families watch the whole frame).
- `requires_labels` is `{"<stage_id>": ["label", …]}` (empty list = any label
  vocabulary) or `null`; `label_rule.require_labels` is a param with
  `required: true`.
- `params` keeps declaration order, one entry per `ParamSpec` with its
  validation bounds. `kind` is one of `enum|int|float|bool|seconds|str|str_list`;
  `choices` is a list (or `null`); `min`/`max` are inclusive unless
  `exclusive_min`.
- The three metric-only families (`zone_count`, `counting`, `hotspot`) have
  `emits_events: false` and non-empty `metric_keys`.

Rule JSON: see `src/nanovision/models.py::Rule` and docs/RULES.md — 17
families (`type`: intrusion, line_crossing, loitering, dwell, region_entrance,
region_exit, crowd_density, absence, camera_offline, presence, zone_count,
counting, object_left, object_removed, no_parking, label_rule, hotspot) plus
the v2 fields `resolve_mode` (`auto`/`manual`, default `manual`),
`escalation` (≤4 × `{after_seconds, severity}`), `pack_id`, `template_id`.

## Events

Event states: `open` → `acked` → `closed` (manual path) and
`open` → `resolved` (auto path; `resolve_mode="auto"` rules resolve when the
engine ends the event). Terminal states: `closed`, `resolved`.

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/events` | filters: `camera_id, rule_id, severity` (single or comma list), `state` (`open/acked/closed/resolved`), `kind` (`rule/health`), `since`, `until`, `limit` (1–200), `cursor` → `{"items", "next_cursor"}` |
| GET | `/events/{id}` | full event |
| POST | `/events/{id}/ack` · `/close` | lifecycle (idempotent) |
| POST | `/events/{id}/resolve` | no body. Resolves a single event (`{"event": <event JSON>}`). Transitions **only from `open`** — acked/closed/resolved events are returned unchanged (200, idempotent no-op); `event.updated` is published only when the state actually changed. Unknown id → 404 `event_not_found` |
| POST | `/events/batch` | `{"action": "ack"\|"close"\|"resolve", "ids": ["ev…"], "resolve_only_if_auto": false}` → `{"updated": n, "failed": [{"id", "error"}], "events": [...]}`. Max 200 ids (deduped); idempotent no-ops count as updated; only unknown ids land in `failed`. `resolve_only_if_auto` applies to `resolve` only: events whose rule has `resolve_mode="manual"` (or an unknown rule) are skipped |
| POST | `/events/batch_by_filter` | `{"action", "filter": {"camera_id"?, "rule_id"?, "severity"?, "state"?, "until"?}, "limit": 200, "resolve_only_if_auto": false}` → `{"matched": m, "updated": n, "failed": [...]}`. The filter must carry at least one key (400 otherwise — empty filters are rejected to bound blast radius); `state` defaults to `open` so a broad filter cannot rewrite terminal history (pass `"state": "open,resolved"` to widen; comma list supported); `until` accepts unix seconds or RFC 3339; `limit` hard-capped at 200 |
| GET | `/events/{id}/snapshot.jpg` | evidence JPEG (404 `snapshot_missing` if none) |
| GET | `/events/stats?hours=24` | `{"buckets", "total", "by_camera"}` |
| GET | `/events/export` | streaming file download — see below |

### Events export

`GET /events/export` streams the filtered event set as an attachment without
materializing the whole result set (the store is iterated in keyset-paged
batches of ≤200 rows).

Query parameters:

| Param | Meaning |
| --- | --- |
| `format` | `jsonl` (default) or `csv`; anything else → 400 `validation_failed` |
| `camera_id`, `rule_id` | exact-match filters |
| `severity` | single value or comma list (`high,critical`) |
| `state` | single value or comma list (`open,acked,closed,resolved`) |
| `since`, `until` | unix seconds or RFC 3339; inclusive `started_at` bounds; invalid → 400 |
| `limit` | max events, default 5000; values above the 50000 hard cap are clamped; below 1 → 400 |

Response: `Content-Disposition: attachment; filename="events-<UTC date>.jsonl|csv"`,
media type `application/x-ndjson` (jsonl) or `text/csv` (csv). jsonl bodies
carry one `Event.to_api` JSON object per line, newest first (same ordering as
`GET /events`). csv writes a fixed header row followed by one row per event;
`zone_names`, `track_ids` and `payload` cells are JSON-encoded, booleans are
lowercase `true`/`false`, empty cells are blank. Columns (in order):

```
id, kind, type, severity, state, title, description, camera_id, camera_name,
rule_id, rule_name, zone_names, confidence, track_ids, payload, snapshot_path,
dry_run, started_at, ended_at, ack_at, closed_at
```
| GET | `/events/{id}/clip/status` | `{"event_id", "state": "pending"\|"ready"\|"failed"\|"unavailable", "path"?}` — clips are generated automatically for rule events (pre-event ring buffer + post seconds; `params.clip: false` on a rule opts out, `params.clip_post_seconds` 0–30, `params.clip_pre_seconds` capped by the ring) |
| GET | `/events/{id}/clip.mp4` | recorded clip (`video/mp4`, H.264 via PyAV libx264; falls back to `video/x-msvideo` MJPEG when the H.264/cv2 MP4 encoders are unavailable; 404 `clip_missing` while absent) |

Event JSON: `models.Event` via `to_api()` — `id, kind, type, severity, state,
title, description, camera_id, camera_name, rule_id, rule_name, zone_names,
confidence, track_ids, payload, snapshot_path, dry_run, started_at, ended_at,
ack_at, closed_at`. Severity upgrades carry `payload.escalated_to`.

Example:

```bash
curl -s -X POST localhost:8000/api/v1/events/batch \
  -H 'Content-Type: application/json' \
  -d '{"action": "resolve", "ids": ["ev_1", "ev_2"], "resolve_only_if_auto": true}'
```

### Webhook SSRF guard

Webhook targets are resolved before connecting and refused when any returned
address is loopback / private / link-local / unspecified (IPv4-mapped IPv6 is
unwrapped first); unresolvable hosts fail closed; requests are sent with
`follow_redirects=False`. A mixed public+private DNS answer is refused.
**Residual risk (documented, accepted):** the guard resolves DNS once while
the TCP connect re-resolves independently, so a DNS-rebinding attacker with
control of the authoritative nameserver can still reach internal addresses
(TOCTOU between guard and connect). Prefer an egress proxy/allow-list for
hostile networks; enable `allow_private` only for already-trusted ones.

## Metrics

Metric samples are produced by the metric-only rule families (`zone_count`,
`counting`, `hotspot`); key semantics are documented in docs/RULES.md
("Metrics"). Raw rows and per-minute rollups are retained according to the
runtime storage rules (`metrics_keep_days`, default 7; `0` disables age
cleanup) applied by the storage worker; the metrics sink has no purge loop
of its own. All three endpoints degrade with `503`
dependency_unavailable` until the metrics subsystem is wired, and are
404-free: unknown cameras/keys return empty result sets.

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/metrics/latest` | `{"items": [{"camera_id", "series": {key: {"v", "ts", "rule_id"}}}], "ts"}` — latest in-memory sample per (camera, key); `v` is the display value (running total for counters, raw sample for gauges) |
| GET | `/metrics/keys?camera_id=` | `{"items": [key, …]}` — sorted distinct keys (DB ∪ in-memory tail), optionally scoped to one camera |
| GET | `/metrics/series` | params: `camera_id` (required), `key` (required), `since?`, `until?` (unix seconds or RFC 3339), `agg=raw\|1m` (default `raw`), `max_points` (1–2000, default 300), `fields?` (comma list from `vmin,vmax,vlast`; `agg=1m` only) → `{"camera_id", "key", "agg", "max_points", "points": [{"ts", "v", ...}]}`. `raw` stride-downsamples raw rows (last value per bucket kept); `1m` returns one point per minute with `v = vavg` plus the requested fields. Invalid `agg`/`fields`/timestamps → 400 |

```bash
curl -s "localhost:8000/api/v1/metrics/series?camera_id=<id>&key=zone.count&agg=1m&fields=vmin,vmax"
```

## Storage & cleanup

There is **no continuous recording** (no `NV_RECORDING*` settings, no
`/recordings/*` routes). Short **event clips** (pre/post ring buffer, played from event
detail) remain under `data/clips/`; long-term video storage is an external
NVR (ONVIF Profile G playback, see docs/ONVIF.md). The v3
`recording_segments` table stays in the schema as a dormant migration
artifact (nothing reads or writes it).

All endpoints require auth when `NV_API_TOKEN` is set and return the standard
JSON error envelope. Blocking SQLite/filesystem work runs off the event loop.

### `GET /storage/usage?camera_id=<optional>`

```json
{
  "camera_id": null,
  "bytes": {
    "db_bytes": 0, "evidence_bytes": 0, "clips_bytes": 0, "reid_bytes": 0,
    "logs_bytes": 0, "models_bytes": 0, "snapshots_bytes": 0,
    "data_files_bytes": 0, "free_bytes": 0
  },
  "counts": {
    "events": 0, "events_open": 0, "event_clips": 0, "reid_tracks": 0,
    "reid_searches": 0, "metrics_rows": 0, "log_files": 0
  },
  "oldest": {"event_started_at": null, "reid_first_ts": null, "metrics_ts": null},
  "rules": { "...same object as GET /storage/rules..." }
}
```

- `data_files_bytes` = evidence + clips + reid + logs (the global cap input);
  `snapshots_bytes` excludes `snapshots/evidence`; `free_bytes` is free space
  on the data volume; `db_bytes` includes SQLite `-wal`/`-shm` sidecars.
- `oldest` timestamps are RFC 3339 strings (or `null` when the table is empty).
- With `camera_id` the camera must exist (unknown → 404 `not_found`).
  Top-level `bytes`/`counts`/`oldest` remain **global**; a `camera` object is
  added with camera-scoped impact:
  `{"camera_id", "counts": {"events", "events_open", "event_clips",
  "reid_tracks", "metrics_rows"}, "bytes": {"evidence_bytes", "clips_bytes",
  "reid_bytes", "total_bytes"}}` (evidence/clips are files of this camera's
  events; reid is this camera's track crop files).

### `GET /storage/rules` / `PUT /storage/rules`

```json
{
  "enabled": true,
  "event_keep_days": 30, "event_max_mb": 0,
  "reid_keep_days": 7, "reid_max_mb": 0,
  "metrics_keep_days": 7, "metrics_max_mb": 0,
  "logs_keep_days": 14, "logs_max_mb": 0,
  "global_max_mb": 0,
  "sweep_interval_seconds": 3600,
  "updated_at": null
}
```

- Persisted in the `settings` table under key `storage_rules_v1`; `updated_at`
  is an RFC 3339 timestamp (null until first saved).
- `PUT` accepts partial keys (merged onto stored rules) and rejects unknown
  keys or bad types/ranges with 400 `validation_failed`: `enabled` bool;
  `*_keep_days` int 0..3650 (0 disables age cleanup for that type);
  `*_max_mb`/`global_max_mb` int/float 0..1048576 (0 = unlimited);
  `sweep_interval_seconds` int 60..86400.
- `PUT` persists and wakes the retention worker; it never runs a blocking
  sweep inline.

### `POST /storage/cleanup`

```json
{"targets": ["events", "reid", "metrics", "logs", "orphans", "vacuum"],
 "before": "<RFC3339 or unix seconds, optional>", "all": false,
 "camera_id": null, "dry_run": false}
```

- Valid targets: `events|reid|metrics|logs|orphans|vacuum`; empty or unknown
  targets → 400 `validation_failed`.
- For `events|reid|metrics` you must provide `before` OR `all: true`
  (neither → 400 `validation_failed`). `all: true` deletes everything for
  that target and ignores `before`. `logs` uses `before` against file mtime
  (or `all: true` for every log file) and never deletes the active
  `server.log`. `orphans`/`vacuum` need no cutoff.
- `camera_id` scopes `events` (events where `camera_id`), `reid` (tracks where
  `camera_id`), and `metrics` (rows where `camera_id`). Unknown camera → 404
  `not_found`. ReID saved searches are not camera-scoped: they are deleted
  only when target `reid`, `camera_id` is absent, and `all: true`.
- `events` deletes matching events plus `evidence_dir/{id}.jpg` and
  `clips_dir/{id}.{mp4,avi}`.
- `reid` deletes tracks (and crop files) via the ReID store; searches + query
  crops per the rule above.
- `metrics` deletes raw rows plus 1m rollup buckets (`bucket < cutoff`;
  everything when `all`).
- `logs` deletes matching log files; active `server.log` is skipped.
- `orphans` scans evidence, clips and `reid/crops` for files not referenced by
  current DB rows (evidence/clips keyed by event id; crops by `crop_path`).
- `vacuum` runs SQLite `VACUUM` when not dry-run (skipped for `dry_run`);
  response `vacuumed` is true only when it actually ran.
- `dry_run: true` computes counts and file bytes without deleting anything.
- Blocking work runs off the event loop; per-target failures are contained
  and logged (500 `internal_error` only if the whole operation fails).

Response:

```json
{"dry_run": false, "targets": ["events"],
 "deleted": {"events": 0, "evidence_files": 0, "clips": 0,
             "reid_tracks": 0, "reid_searches": 0, "reid_crops": 0,
             "metrics_rows": 0, "log_files": 0, "orphan_files": 0},
 "freed_bytes": 0, "vacuumed": false}
```

### `POST /storage/sweep`

Body `{"dry_run": false}` (optional; non-bool → 400 `validation_failed`).
Applies the saved runtime rules immediately (same response shape as
`/storage/cleanup`; `vacuumed` is always `false`):

- Age purges: events older than `event_keep_days` (0 skips); ReID tracks
  whose `last_ts` is older than `reid_keep_days`; metrics rows older than
  `metrics_keep_days`; log files older than `logs_keep_days` (active
  `server.log` skipped).
- Capacity caps (0 = unlimited), each oldest-first:
  `event_max_mb` (evidence + clips bytes for remaining events),
  `reid_max_mb` (bytes under `data/reid/`), `metrics_max_mb` (estimated
  `metrics_rows * 64` bytes over raw + rollup rows), `logs_max_mb` (deletable
  log bytes excluding `server.log`), and `global_max_mb`
  (`data_files_bytes` = evidence + clips + reid + logs): purge oldest events,
  then oldest ReID tracks, then oldest log files until <= the cap.
- `dry_run: true` returns the planned counts/bytes without deleting; when
  rules `enabled` is false the sweep is a no-op with zero counts.
- The runtime retention worker loads these rules each cycle, skips while
  `enabled` is false, sweeps at startup after a 60 s delay and every
  `sweep_interval_seconds`, and wakes immediately when `PUT /storage/rules`
  saves a change.

## ONVIF NVR / Profile G playback

Per-camera NVR configuration is stored as JSON in the SQLite `settings` table
under key `nvr:<camera_id>` (removed by the camera-delete `purge_data` cascade).
Passwords are stored for device connections and are never returned by any API
response (`has_password` reports presence).

### `GET /api/v1/cameras/{id}/nvr`

Returns the per-camera NVR config and cached probe state:

```json
{"configured": false, "enabled": false, "endpoint": "", "username": "",
 "has_password": false, "vendor": "auto", "channel": "",
 "recording_token": null, "transport": "tcp",
 "inherits_camera_onvif": true, "supported": null, "device_info": {},
 "vendor_detected": null, "capabilities": {"search": false, "replay": false},
 "probe_error": null}
```

- `configured` = `enabled` or an explicit `endpoint`/`recording_token` is set.
- `inherits_camera_onvif` = `endpoint` is empty and the camera has ONVIF config;
  an empty NVR endpoint reuses the camera's ONVIF endpoint and (when not
  overridden) its credentials.
- `supported`, `device_info`, `vendor_detected`, `capabilities`, `probe_error`
  come from cached `last_probe` (null/defaults before the first probe).

### `PUT /api/v1/cameras/{id}/nvr`

Partial update of any subset of `{enabled, endpoint, username, password,
vendor, channel, recording_token, transport}`; returns the GET shape.
Password omitted keeps the stored password; `""` clears it. `endpoint` must be
an `http(s)` URL without embedded credentials or `""`; `vendor` must be
`auto|generic|hikvision|dahua|axis|uniview`; `transport` must be `tcp|udp`.
Unknown fields/types → `400 validation_failed`. Unknown camera → `404
not_found`. Changing endpoint/username/password clears cached `last_probe`.

### `DELETE /api/v1/cameras/{id}/nvr`

`204` clears the config (idempotent); unknown camera → `404 not_found`.

### `POST /api/v1/cameras/{id}/nvr/probe`

Optional body overrides `{endpoint?, username?, password?, vendor?, channel?,
recording_token?}` (used for the probe only, not persisted). Discovers ONVIF
services (Search/Replay), detects vendor, caches `last_probe` and always
returns **200** for an existing camera:

```json
{"ok": true, "error": "", "endpoint_used": "...", "device_info": {...},
 "vendor": "generic", "vendor_detected": null,
 "capabilities": {"search": true, "replay": true}, "supported": true,
 "recording_token": "rec_1", "recordings_info": {...}}
```

`vendor` is the effective adapter (`auto` → detected vendor or `generic`);
device/network/validation failures return `ok: false, error: "..."` (never
5xx). Unknown camera → `404 not_found`.

### `GET /api/v1/cameras/{id}/nvr/recordings?from=&to=&limit=`

`from`/`to` accept RFC 3339 or unix seconds (default last 24 hours); `limit`
is 1..200 (default 100). Requires configured NVR config and probes lazily when
no successful cached probe exists.

```json
{"items": [{"recording_token": "...", "source_id": "...", "name": "...",
            "start_ts": "2026-12-15T00:00:00.000Z",
            "end_ts": "2026-12-15T01:00:00.000Z",
            "duration_seconds": 3600.0}],
 "total": 1, "from": "RFC3339", "to": "RFC3339", "supported": true}
```

Errors: `400 nvr_not_configured` / `400 validation_failed`, `404 not_found`,
`501 unsupported_capability`, `502 onvif_error`, `503 dependency_unavailable`.

### `GET /api/v1/cameras/{id}/nvr/playback.mjpeg?start=&duration=&recording_token=`

Requires `start` (unix seconds; RFC 3339 also accepted); `duration` defaults
to 120 seconds and must be 5..3600; optional `recording_token` overrides the
configured token. When no token is supplied, a recording covering `start` is
resolved via Profile G search. Success returns
`multipart/x-mixed-replace; boundary=frame` MJPEG with the same part framing
as the live stream (`--frame\r\nContent-Type: image/jpeg\r\nContent-Length:
N\r\n\r\n<jpeg>\r\n`). Supports `?token=` auth. Streams for at most
`duration` wall-clock seconds or until client disconnect, then cleans up.
Errors before streaming are JSON envelopes: `400 validation_failed` /
`400 nvr_not_configured`, `404 not_found`, `501 unsupported_capability`,
`502 onvif_error`, `503 dependency_unavailable` (PyAV/OpenCV missing).

### Vendor adapters

Vendor presets `generic|hikvision|dahua|axis|uniview` are applied to
`GetReplayUri` results; `vendor:auto` uses the manufacturer/model detected
during probe else `generic`. Devices (or NVRS) advertising Profile G
Search/Replay services are probed, searched and replayed through the
endpoints above.

## Capability packs

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/packs` | `{"items": [manifest + {"installed", "templates_count"}], "total": n, "errors": [{"id", "path", "error"}]}` — builtin + external packs (`NV_PLUGIN_DIR`); `installed` is true when any rule with this `pack_id` exists; invalid packs appear under `errors`, never a 500 |
| POST | `/packs/{id}/apply` | `{"camera_ids": [...], "model_path"?: str, "armed": true, "dry_run": false}` → `{"pack_id", "dry_run", "results": [{"camera_id", "camera_updated", "warnings": [...], "rules": [{"id", "template_id", "status": "created"\|"kept"\|"would_create"\|"error", "needs_zone"}]}]}` |

Apply behavior: per camera it merges the pack's stages into
`camera.analysis.stages` idempotently (same-name stages are replaced, new
ones appended; `custom:*` stage models are replaced by `model_path` when
given, otherwise a `stage_pending_model` warning is returned), then creates
rules from the pack's template documents. Re-apply is idempotent per
(`pack_id`, `template_id`, camera): existing rules are `kept` untouched;
only new rules are created, armed as requested. `dry_run: true` returns the
would-be plan without writes (`status: "would_create"`). Unknown pack → 404;
unknown camera ids → 404 `unknown_camera`; > `NV_MAX_CAMERAS` ids or bad
flags → 400; stale camera revisions → 409. A template whose family is not
registered fails per-template with `status: "error"` without failing the
request. Manifest format and a pack authoring guide: docs/RULES.md.

```bash
curl -s -X POST localhost:8000/api/v1/packs/footfall/apply \
  -H 'Content-Type: application/json' \
  -d '{"camera_ids": ["01a2…"], "armed": true}'
```

## ReID (Find)

Person appearance search over stored track embeddings. The collector embeds
person tracks (conf ≥ 0.5, bbox ≥ 24 px, re-embed ≥ 8 s) as a pipeline
post-tick hook; the store is capped at `NV_REID_MAX_TRACKS` rows. Embedders:
`colorhist_v1` (always available) and `osnet_x0_25` when
`data/models/osnet_x0_25.pth` exists (`python -m nanovision.reid.download`
fetches it; graceful offline otherwise). `NV_REID_ENABLED=0` (or no
embedder) → `503 reid_disabled`.

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/reid/search` | Body: exactly one of `image_b64` (server default person detection, `detect=true` default; `detect=false` embeds the whole image), `crop_b64` (skips detection), `search_id` (re-run a saved query). Optional: `camera_ids` (≤16), `since`, `until`, `top_k` (1–200, default 50, clamped), `min_score` (0–1, default 0.35, clamped). Images capped at 8 MB decoded → `400 payload_too_large`. → `{"items": [{"query_index", "track_id", "camera_id", "track_key", "ts", "last_ts", "score", "crop_url", "bbox"}], "queries": n, "search_id"}`. When the server default detector cannot be built (missing weights/torch) and `image_b64`+`detect` is used → `503 reid_no_detector` (send `crop_b64` instead) |
| GET | `/reid/tracks` | params: `camera_id?`, `since?`, `until?`, `limit` (1–200, default 50), `cursor?` → `{"items": [track rows + crop_url], "next_cursor"}` (newest first) |
| GET | `/reid/tracks/{id}/crop.jpg` | stored 96×224 crop JPEG (404 `crop_missing`) |
| GET | `/reid/status` | `{"enabled", "embedder", "kind", "dim", "tracks", "osnet_available", "reason", "osnet_reason"}` — powers the Find panel status card |
| DELETE | `/reid/tracks` | body `{"camera_id"?, "until"?}` (until matches `last_ts`) → `{"deleted": n}`; no body clears the whole store |
| DELETE | `/reid/searches` | body optional `{"until"?}` (unix seconds or RFC 3339; matches search `ts < until`; omitted deletes all) → `{"deleted": n}`; deletes saved-search rows and their query crop files |

```bash
curl -s -X POST localhost:8000/api/v1/reid/search \
  -H 'Content-Type: application/json' \
  -d '{"crop_b64": "<base64 jpeg>", "camera_ids": ["01a2…"], "top_k": 20}'
```

## WebSocket

`GET /api/v1/ws` (same token rules). Envelope: `{"v": 1, "type", "ts", …}`.

Client → server: `subscribe {topics: ["events","cameras","detections","metrics"]}`,
`unsubscribe`, `ping`. `subscribe`/`unsubscribe` are applied silently (no ack
reply; subsequent deliveries follow the new topic set, unknown topics are
ignored). Unknown client message types get a `{"v": 1, "type": "error",
"message"}` reply. When a token is configured, unauthorized connections are
closed with code 1008. Known topics (4): `events`, `cameras`, `detections`,
`metrics`.
Server → client:

| Type | Payload | Delivery |
| --- | --- | --- |
| `hello` | `{version, device, cameras[], rules[], events_open}` | on connect |
| `event.created` | `{event}` | **never dropped** — the alarm-banner trigger |
| `event.updated` | `{event}` | never dropped (ack/close/resolve/escalation transitions; carries `payload.escalated_to` on upgrades) |
| `camera.status` | `{camera}` | coalesced per camera |
| `detections` | `{camera_id, tracks[], fps}` | ≤5/s per camera, coalesced; tracks carry `labels: {stage: [labels]}` when stage labels are attached |
| `stream.stats` | `{"camera_id", "ts", "stats": {"fps_capture", "fps_inference", "fps_stream", "encode_ms_ema", "workers"}}` | ≤1/s per camera, coalesced |
| `metrics` | `{"camera_id", "series": {key: {"v", "ts"}}}` | ≤1/s per camera, coalesced; `v` is the display value (running total for counters) |

Slow consumers: coalescable messages (`camera.status`, `detections`,
`stream.stats`, `metrics`) collapse onto the newest per camera;
when `event.*` cannot fit, the connection is closed with code 1013 and the
client re-syncs via `hello`.
