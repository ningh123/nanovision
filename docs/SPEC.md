# NanoVision Specification

**Status: normative contract for all modules.** Domain types live in
`src/nanovision/models.py`; read it first. This document pins module boundaries,
public interfaces, the REST API, and the WebSocket protocol. When code and this
document disagree, fix the code to match the document (or update both together).

## 1. Product summary

Pure-Python VMS + video analytics:

- **Sources**: ONVIF cameras (discovery/probe/stream/snapshot/PTZ) and raw
  RTSP. One capture thread per enabled camera, latest-frame semantics
  (drop-old, never backpressure the capture). Extra kinds can be plugged in
  through `cameras.source.register_source_kind` (used only by the test suite).
- **Inference**: Ultralytics YOLO (default `yolo11n.pt`) + supervision trackers.
  Device auto-detect: CUDA → ROCm → MPS → CPU (env `NV_DEVICE` overrides).
  Model names dispatch through `detector.register_detector_factory` (the test
  suite registers a ground-truth `mock` there; the product ships none).
  Per-camera analysis stages (secondary detectors) attach labels to tracks;
  an optional worker pool parallelizes per-camera ticks.
- **Rules**: pure-Python engine driven by a family registry; 17 families
  (intrusion, line_crossing, loitering, dwell, region_entrance, region_exit,
  crowd_density, absence, camera_offline, presence, zone_count, counting,
  object_left, object_removed, no_parking, label_rule, hotspot), cooldown/
  merge/schedule/arming, resolve modes + escalation ladders, actions: banner,
  snapshot evidence, webhook, log. Metric-only families feed the metrics sink.
- **Metrics**: per-(camera, key) time series with per-minute rollups, WS push
  and REST queries (see §4/§5).
- **Capability packs**: installable bundles of stages + rule templates (see
  §4 REST and docs/RULES.md).
- **ReID**: person appearance embeddings + similarity search (see §4 REST).
- **Serving**: FastAPI + uvicorn, one process. MJPEG annotated live streams per
  camera (server-side overlay: boxes, tracks, zones, stage-label chips).
  WebSocket pushes camera status, events (alarm banners), detections, stream
  stats and metrics. SQLite persistence (schema v2).
- **Frontend**: static vanilla JS/CSS (no build step) served by
  FastAPI: 3-section collapsible icon sidebar (Live, Alerts; Settings bottom),
  video-first live wall (WebSocket JPEG tiles with in-tile alert bands),
  camera workspace (`#/camera/<id>`: alerts / rules & zones / find / settings
  panels + ONVIF NVR playback), Alerts page (active + history), Settings
  sections (cameras, rules & templates + packs, storage & data, system &
  health, preferences & access), bilingual zh/en i18n (see §7).
- **CLI**: `python -m nanovision serve|doctor|discover|version`;
  `python -m nanovision.reid.download` fetches OSNet weights (user-invoked).

## 2. Package layout & module ownership

```
src/nanovision/
  __init__.py, __main__.py, config.py, logging.py, clock.py, ids.py,
  models.py, db.py                    # FOUNDATION (written centrally)
  cameras/
    registry.py                       # CameraRegistry (CRUD + persistence + live status)
    source.py                         # FrameSource ABC + RtspSource + source-kind registry, CaptureManager
    onvif_client.py                   # probe/profiles/stream/snapshot/PTZ (async, lazy deps)
    onvif_discovery.py                # WS-Discovery (UDP multicast + unicast targets)
  inference/
    device.py                         # resolve_torch_device, device_forward_lock
    detector.py                       # Detector protocol, UltralyticsDetector,
                                      #   detector factory registry, DetectionError
    tracker.py                        # Tracker protocol, SupervisionTracker, NullTracker
    annotator.py                      # Annotator: boxes/zones/tracks/label chips -> JPEG
    stages.py                         # StageConfig/StageExecutor: multi-stage inference
    pipeline.py                       # AnalysisEngine: dispatcher + worker pool + post-tick hooks
  rules/
    geometry.py                       # point_in_polygon, bbox utils, line crossing math (pure)
    schedule.py                       # schedule_is_active(schedule, now_local) (pure)
    registry.py                       # FamilySpec/ParamSpec/ZoneSpec + FamilyRegistry
    families/                         # per-family evaluators + specs (zones, behavior,
                                      #   capacity, health, presence, metrics, objects,
                                      #   vehicle, labels)
    engine.py                         # RuleEngine (registry dispatch, escalation, metrics)
    store.py                          # RuleStore (CRUD + registry-driven validate)
    templates.py                      # RULE_TEMPLATES list (18 entries, data)
  metrics/
    store.py                          # MetricsStore: buffering, rate limit, rollups, series
    sink.py                           # MetricSink: engine callable + flusher/WS thread
  plugins/
    loader.py                         # Pack loading/validation (builtin + NV_PLUGIN_DIR)
    builtin/<pack_id>/pack.json       # builtin manifests + templates/*.json + README
  reid/
    embedder.py                       # ColorHistEmbedder, OsNetEmbedder, build_embedder
    store.py                          # ReidStore: vector index + SQLite + crops
    collector.py                      # ReIDCollector (pipeline post-tick hook)
    download.py                       # python -m nanovision.reid.download (OSNet weights)
  events/
    store.py                          # EventStore (query/ack/close/resolve/batch/purge)
    bus.py                            # EventBus (asyncio pub/sub, thread-safe publish, coalescing)
    actions.py                        # ActionRunner (snapshot/webhook/log dispatch)
  server/
    app.py                            # create_app(settings) -> FastAPI (lifespan wiring,
                                      #   retention worker)
    deps.py                           # AppState + request-dependency accessors
    auth.py                           # optional bearer-token middleware
    api_system.py, api_cameras.py, api_onvif.py, api_rules.py, api_events.py,
    api_metrics.py, api_packs.py, api_reid.py, api_storage.py, api_nvr.py,
    api_stream_ws.py
    storage_ops.py                    # usage/rules/cleanup/sweep + camera cascade
    streaming.py                      # MJPEG StreamHub + endpoints wiring helpers
    api_stream_ws.py                  # per-tile WebSocket JPEG stream (stream.ws)
    ws.py                             # /api/v1/ws endpoint + ConnectionManager
    static.py                         # serve web/ with index fallback
  web/                                # FRONTEND (static, no build)
    index.html, css/{nanovision,pages,camera,rules,alerts,settings}.css
    js/{api,ws,state,ui,boot,main,i18n}.js, js/locales/{en,zh}/
    js/pages/{live,camera,alerts,settings}.js, js/pages/settings/*.js
    js/components/{tile,draw,banner,batch,modal,camera*,paramFields,ruleForm}.js
tests/{helpers,unit,api,integration,contract,external}/   # helpers/ = test-only plugins (synthetic, mock)
scripts/                                                  # dev.sh, smoke.sh, ext_e2e.sh, ext_setup.sh
```

Every module is importable without side effects; heavy imports (torch, cv2,
ultralytics, onvif/zeep) are lazy (inside functions/methods) so the server can
boot and run tests on machines without the vision stack configured.

## 3. Threading / concurrency model

- **Capture threads** (one per enabled camera, daemon): decode frames, keep only
  the latest in a `LatestFrame` slot (`Frame` dataclass: `data: np.ndarray BGR`,
  `ts: float`, `seq: int`, `width`, `height`). Never block on inference.
- **AnalysisEngine dispatcher** (daemon thread `nv-analysis`): walks enabled
  cameras every ~50 ms and submits each due camera's tick to a
  `ThreadPoolExecutor` (`nv-analysis-w0..N`, size = `NV_ANALYSIS_WORKERS`,
  clamped 1–8). Per-camera serialization is preserved (a camera whose previous
  tick is still running is skipped). `NV_ANALYSIS_WORKERS=1` is plain
  sequential single-thread behavior.
- **Device forward lock**: with workers > 1 on a non-CPU torch device
  (MPS/CUDA), model forward passes are serialized through a shared lock;
  JPEG encode/annotate/rules stay parallel.
- **Post-tick hooks**: registered callbacks (the ReID collector contract) run
  on the camera's analysis worker thread after the rule tick; exceptions are
  swallowed and throttled.
- **Metrics flusher** (daemon thread `nv-metrics`): drains the sink's bounded
  queue (4096, drop-oldest) into `MetricsStore`, flushes to SQLite every 2 s,
  publishes WS `metrics` ≤1/s per camera. Metrics retention belongs to the
  storage retention worker (the sink has no purge loop).
- **ReID collector**: post-tick hook; embeds person crops with a 10 ms tick
  budget and 8 s per-track throttle; store flushes every 2 s / 256 rows.
- **Storage retention worker** (asyncio task in the app lifespan): loads
  `storage_rules_v1` from the settings table each cycle, skips sweeping while
  `enabled` is false, runs `storage_ops.sweep` (age purges + oldest-first
  size caps + global data-files cap) after a 60 s startup delay, then every
  `sweep_interval_seconds` or immediately when `PUT /storage/rules` wakes it.
- **EventBus**: asyncio queues per subscriber; threads enter via
  `loop.call_soon_threadsafe`. Coalescable types: `camera.status`,
  `detections`, `stream.stats`, `metrics`; `event.*` messages are never
  dropped.
- **SQLite**: `Database` is lock-guarded; short transactions only. Reads from
  asyncio use `anyio.to_thread`.
- **MJPEG StreamHub**: per camera one latest annotated + raw JPEG slot; N
  clients attach as iterators; slow clients get drop-oldest. The raw
  (no-overlay) encode is throttled to ~2 fps while no raw client is attached.

Shutdown order: stop scheduler → stop capture workers → flush bus/metrics →
close DB.

## 4. REST API (`/api/v1`)

Conventions: JSON, snake_case; timestamps RFC 3339 strings (`Event.to_api()` /
camera/rule serializers convert unix floats — helpers in `server/deps.py`:
`serialize_camera(camera)`, `serialize_rule(rule)`); errors:
`{"error": {"code", "message", "details"}}` with proper HTTP codes
(400 validation_failed, 401 unauthorized, 404 not_found, 409 conflict /
revision_mismatch, 501 unsupported_capability, 502 upstream_error,
503 dependency_unavailable / reid_disabled / reid_no_detector,
500 internal_error). Every response carries an `X-Request-Id` header. List
endpoints return `{"items": [...], "total": n}`; events and ReID tracks use
keyset cursors (`{"items", "next_cursor"}`). Full request/response shapes:
docs/API.md.

Auth: when `settings.api_token` is set, all `/api/*` except `GET /api/v1/system/ping`
require `Authorization: Bearer <token>` (or `?token=` for MJPEG `<img>` tags).

### System
- `GET /system/ping` → `{"pong": true}`
- `GET /system/info` → `{"version", "device": {"requested", "resolved", "name"},
  "model": {"name", "loaded", "classes": [...]}, "python", "platform",
  "cameras": {"total", "online"}, "events_open": n, "uptime_seconds",
  "settings": {"max_cameras", "analysis_max_fps"}}`
- `GET /system/health` → `{"healthy": bool, "checks": {"db": {...}, "detector":
  {"state", "detail"}, "cameras": [{...}]}}`
- `GET /system/settings` → read-only effective config; the `retention` block
  is `{"mode": "runtime", "rules": <GET /storage/rules shape>}`.

### Cameras
- `GET /cameras` → items: serialized camera:
  `{"id","name","source_kind","enabled","location","tags","analysis","stream",
    "status": {"state","detail","fps_capture","fps_inference","last_frame_at"},
    "has_onvif": bool, "ptz": bool, "revision","created_at","updated_at"}`
  (never exposes credentials or resolved RTSP URL with credentials; `source_url`
  for non-onvif kinds is included, onvif shows `onvif_endpoint` host only;
  no `recording` block; there is no continuous recording).
  `analysis` includes `stages` (list of loose stage dicts, max 3; strict
  validation happens at pipeline level).
- `POST /cameras` body:
  `{"name", "source_kind": "rtsp"|"onvif", "source_url",
    "location"?, "tags"?, "analysis"?, "stream"?,
    "onvif": {"endpoint","username","password","profile_token"?}?}`
  → 201 serialized camera. Other kinds are rejected (400 `validation_failed`)
  unless a plugin registered them through `cameras.source.register_source_kind`
  (test suites do this for `synthetic`/`file` fixtures).
- `GET /cameras/{id}` / `PATCH /cameras/{id}` (name/location/tags/enabled/
  analysis/stream/onvif/source_url; `source_url` only for `rtsp`
  cameras and changing it restarts capture; pass `revision` in the body to
  guard, stale → 409 revision_mismatch) / `DELETE /cameras/{id}` (204;
  dependent rules are kept by default). Optional `?purge_data=1|true|0|false`
  (default false): when true also deletes the camera's rules, events +
  evidence/clips, ReID tracks + crops, metrics rows and the
  `nvr:<camera_id>` settings key, and notifies the engine rule reload.
- `GET /cameras/{id}/snapshot.jpg?overlay=0|1` → latest annotated/raw JPEG
  (200 image/jpeg; 409 `camera_offline` if no frame yet; JSON error otherwise).
- `GET /cameras/{id}/stream.mjpeg?overlay=0|1&max_fps=` → multipart MJPEG.
- `GET /cameras/{id}/detections` → latest DetectionFrame as JSON or `null`.
- `POST /cameras/{id}/ptz/move` `{pan_speed, tilt_speed, zoom_speed}` (speeds
  -1..1), `POST /cameras/{id}/ptz/stop`, `POST /cameras/{id}/ptz/preset`
  `{preset_token}` → 501 when camera has no PTZ.
- `POST /cameras/test` body `{source_kind, source_url, onvif?}` → probes without
  saving → `{"ok": true, "detail": {...}}` or 200 `{"ok": false, "error": {...}}`.
  Only `onvif` (device probe) and `rtsp` are accepted (anything else → 400
  `validation_failed`). For `rtsp`, `detail` is `{opened, width, height, fps, codec?}`
  (`codec` e.g. `H.264`/`H.265`); RTSP credentials are redacted from error
  messages.

### ONVIF
- `POST /onvif/discover` `{timeout?: 1..10 = 3, mode?: "multicast"|"unicast"|"both",
  targets?: ["host:port", …] ≤ 16}` →
  `{"items": [{"address", "xaddrs", "scopes", "endpoint", "via":
  "multicast"|"unicast"}], "total": n}` (possibly empty). `targets` without
  `mode` defaults to `unicast`; invalid `mode`/`targets` → 400.
- `POST /onvif/probe` `{endpoint, username?, password?, profile_token?}` →
  `{"ok", "device_info": {manufacturer,model,firmware,serial}, "profiles":
  [{"token","name","width","height","encoder"}], "profile_token",
  "snapshot_uri"?, "ptz": bool, "stream_uri"?, "endpoint"}` or
  `{"ok": false, "error": "..."}` (probe failures answer HTTP 200 with
  ok=false). `profile_token` selects the media profile whose stream/snapshot
  URIs are resolved (default first profile; unknown token falls back to the
  first and the result's `profile_token` reports the actual profile). Custom
  device-service paths are honored; `endpoint` reports the URL that worked.
- `POST /cameras/{id}/probe` (optional body `{profile_token?}`; GET alias uses
  the stored token) → re-probes an adopted ONVIF camera with stored
  credentials and refreshes its `onvif` block (device info incl. profiles,
  stream/snapshot URIs, active profile token, PTZ flag, working endpoint;
  revision bump; `source_url` follows the resolved stream URI so a profile
  switch restarts capture); `400 not_onvif`, `404`, `502 onvif_probe_failed`.
- `GET /cameras/{id}/onvif/profiles` → cached media profiles from the last
  probe: `{"items": [{token, name, width, height, encoder}], "total",
  "profile_token", "encoder"}` (`400 not_onvif`, `404`); no credentials/URIs.

### Rules
- `GET /rules?camera_id=` → items: serialized rule (same shape as models.Rule
  JSON; timestamps RFC 3339; adds `runtime_blocked` when the engine reported a
  block for the rule).
- `POST /rules` → validates (`RuleStore.validate`, registry-driven); 400 with
  error code `rule.<issue>` on invalid; 201 otherwise.
- `GET /rules/{id}` / `PATCH /rules/{id}` (If-Match revision optional;
  409 revision_mismatch on stale) / `DELETE /rules/{id}` (204).
- `POST /rules/{id}/arm` `{armed: bool}`; `POST /rules/{id}/test` `{duration_seconds?}`
  → runs the rule against live detections for N seconds (max 60) without
  persisting → `{"would_trigger": n, "duration_seconds", "observations": [...],
  "summary": "..."}`.
- `POST /rules/validate` (draft body) → `{"valid", "errors": [{"code","message"}],
  "warnings": [...]}`.
- `GET /rule/templates` → `{"items": [template...], "total": 18}` (built-in
  templates, see rules/templates.py).

Rule schema v2 (models.Rule): v1 fields plus
`resolve_mode: "auto"|"manual" = "manual"`,
`escalation: [{"after_seconds": 1..86400, "severity"}]` (max 4, extra keys
forbidden), `pack_id: str|None`, `template_id: str|None`. Family list and
per-family params: docs/RULES.md.

### Events
Event states: `open` → `acked` → `closed` (manual) and `open` → `resolved`
(auto; terminal like `closed`). `resolve` moves open events only.

- `GET /events?camera_id&rule_id&severity(single or comma list)&state(open|
  acked|closed|resolved; comma list supported)&kind&since(unix or RFC 3339)
  &until&limit(1..200,50)&cursor`
  → `{"items": [Event.to_api()], "next_cursor": str|null}` (newest first).
- `GET /events/{id}`; `POST /events/{id}/ack`; `POST /events/{id}/close`
  (both idempotent).
- `POST /events/batch` `{action: "ack"|"close"|"resolve", ids: [...] ≤ 200,
  resolve_only_if_auto?: false}` → `{"updated", "failed": [{id, error}],
  "events"}`.
- `POST /events/batch_by_filter` `{action, filter: {camera_id?, rule_id?,
  severity?, state?, until?} (≥ 1 key required, 400 otherwise; state defaults
  to "open"), limit ≤ 200, resolve_only_if_auto?}` → `{"matched", "updated",
  "failed"}`.
- `GET /events/{id}/snapshot.jpg` → evidence JPEG (404 `snapshot_missing`
  when absent).
- `GET /events/{id}/clip/status` → `{"event_id", "state":
  "pending"|"ready"|"failed"|"unavailable", "path"?}`; `GET
  /events/{id}/clip.mp4` → the clip (H.264-in-MP4 via PyAV libx264; falls back
  to cv2 mp4v MP4 / MJPG AVI when the H.264 encoder is unavailable; 404
  `clip_missing`).
- `GET /events/stats?hours=24` → `{"hours": 24, "buckets": [{"from","to",
  "by_severity": {...}, "total"}], "total": n, "by_camera": [{"camera_id",
  "camera_name", "count"}]}`.
- Retention: governed by the runtime storage rules (`event_keep_days`,
  default 30; 0 disables) applied by the storage retention worker; purges
  events together with their evidence JPEGs and clips. Manual
  previews/cleanup live at `/storage/cleanup` and `/storage/sweep`.

### Metrics
- `GET /metrics/latest` → `{"items": [{camera_id, series: {key: {v, ts,
  rule_id}}}], "ts"}` (RFC 3339 timestamps; 503 until the sink is wired).
- `GET /metrics/keys?camera_id=` → `{"items": [key, ...]}`.
- `GET /metrics/series?camera_id&key&since?&until?&agg=raw|1m&max_points
  (1..2000)&fields=vmin,vmax,vlast (agg=1m only)` →
  `{"camera_id", "key", "agg", "max_points", "points": [{ts, v, ...}]}`.
  404-free; 400 on bad `agg`/`fields`/timestamps.

Metric keys (family-emitted): `zone.count`, `zone.count.<class>`,
`zone.dwell_max` (gauges), `counting.count_in|count_out|count_net`
(accumulate counters), `counting.rate_per_min` (gauge), `hotspot.cells`
(gauge, list value), `hotspot.peak` (gauge).

Retention is governed by the runtime storage rules (`metrics_keep_days`,
default 7; 0 disables) applied by the storage retention worker.

### Storage & cleanup
There is no continuous recording (long-term video is an external NVR; the
v3 `recording_segments` table stays dormant). Storage management
uses runtime rules persisted in the `settings` table (`storage_rules_v1`):

- `GET /storage/usage?camera_id=` → global `bytes` (`db_bytes`,
  `evidence_bytes`, `clips_bytes`, `reid_bytes`, `logs_bytes`,
  `models_bytes`, `snapshots_bytes`, `data_files_bytes`, `free_bytes`),
  `counts` (`events`, `events_open`, `event_clips`, `reid_tracks`,
  `reid_searches`, `metrics_rows`, `log_files`), `oldest`
  (`event_started_at`, `reid_first_ts`, `metrics_ts`), `rules`; with
  `camera_id` (404 unknown) adds `camera: {camera_id, counts, bytes}` while
  top-level keys remain global.
- `GET /storage/rules` / `PUT /storage/rules` → `{enabled, event_keep_days
  (30), event_max_mb, reid_keep_days (7), reid_max_mb, metrics_keep_days (7),
  metrics_max_mb, logs_keep_days (14), logs_max_mb, global_max_mb,
  sweep_interval_seconds (3600), updated_at}`. Validation: days int 0..3650,
  MB 0..1048576, interval 60..86400; partial PUTs merge; unknown keys/invalid
  values → 400 `validation_failed`; PUT wakes the worker without blocking.
- `POST /storage/cleanup` `{targets, before?, all?, camera_id?, dry_run?}`:
  targets `events|reid|metrics|logs|orphans|vacuum`; events/reid/metrics
  require `before` or `all:true`; events/reid/metrics accept `camera_id`
  scoping (ReID searches only deleted with `target reid` + no camera_id +
  `all:true`); orphan scan covers evidence/clips/reid crops; vacuum runs
  SQLite `VACUUM`; response `{dry_run, targets, deleted: {events,
  evidence_files, clips, reid_tracks, reid_searches, reid_crops, metrics_rows,
  log_files, orphan_files}, freed_bytes, vacuumed}`; per-target failures are
  contained/logged.
- `POST /storage/sweep` `{dry_run?}`: applies saved rules now (same response
  shape). Age purges (events `started_at`, ReID tracks `last_ts`, metrics raw
  + rollups, log mtimes skipping active `server.log`); capacity caps
  oldest-first for events, ReID dir bytes, metrics estimated rows*64, logs,
  and global `data_files_bytes` (events → ReID tracks → logs).
- `DELETE /reid/searches` `{until?}` → `{"deleted": n}` deletes saved search
  rows and query crop files.
- Worker: loads rules each cycle, skips while `enabled:false`, sweeps on
  startup after 60 s and every `sweep_interval_seconds`, and runs immediately
  when woken by `PUT /storage/rules`.

### Packs
- `GET /packs` → `{"items": [manifest + installed + templates_count], "total",
  "errors": [{id, path, error}]}`.
- `POST /packs/{pack_id}/apply` `{camera_ids ≤ NV_MAX_CAMERAS, model_path?,
  armed = true, dry_run = false}` → `{"pack_id", "dry_run", "results":
  [{camera_id, camera_updated, warnings, rules: [{id, template_id, status:
  created|kept|would_create|error, needs_zone}]}]}`. 404 unknown pack/camera,
  400 validation, 409 revision conflict propagates.

### ReID
- `POST /reid/search` `{image_b64|crop_b64|search_id (exactly one),
  camera_ids ≤ 16?, since?, until?, top_k 1..200?, min_score 0..1?,
  detect? = true}` → `{"items": [{query_index, track_id, camera_id,
  track_key, ts, last_ts, score, crop_url, bbox}], "queries", "search_id"}`.
  503 `reid_disabled` / `reid_no_detector` (detector cannot be built + detect), 400
  `invalid_image`/`payload_too_large` (>8 MB decoded).
- `GET /reid/tracks?camera_id?&since?&until?&limit(1..200)&cursor?` →
  `{"items": [track + crop_url], "next_cursor"}`.
- `GET /reid/tracks/{id}/crop.jpg` → 96×224 JPEG (404 `crop_missing`).
- `GET /reid/status` → `{"enabled", "embedder", "kind", "dim", "tracks",
  "osnet_available", "reason", "osnet_reason"}`.
- `DELETE /reid/tracks` `{camera_id?, until?}` → `{"deleted": n}`.
- `DELETE /reid/searches` `{until?}` → `{"deleted": n}` deletes saved
  searches whose `ts < until` (all when omitted) plus query crop files.

## 5. WebSocket protocol (`/api/v1/ws`)

Every message: `{"v": 1, "type": "...", "ts": "<rfc3339>", "seq": n?, ...}`.
Client may send `{"type":"ping"}` → server `{"type":"pong"}`.
Subscribable topics (`KNOWN_TOPICS`, 4): `events`, `cameras`, `detections`,
`metrics`.
Server→client messages:

- `hello` `{version, device: <human-readable device name>, cameras: [serialized],
  rules: [serialized], events_open}`
  on connect (state bootstrap).
- `camera.status` `{camera: serialized}` (status change; coalescable).
- `event.created` `{event: Event.to_api()}` — the alarm-banner trigger. Never dropped.
- `event.updated` `{event: ...}` (ack/close/resolve transitions and severity
  escalations; escalations carry `payload.escalated_to`). Never dropped.
- `detections` `{camera_id, seq, ts, tracks: [{track_id, label, bbox,
  confidence, labels?: {stage: [label, ...]}}], fps}` (throttled ≤ 5/s per
  camera; `labels` present only when stage labels are attached).
- `stream.stats` `{"camera_id", "ts", "stats": {"fps_capture", "fps_inference",
  "fps_stream", "encode_ms_ema", "workers"}}` (published ≤ 1/s per camera;
  coalescable).
- `metrics` `{"camera_id", "series": {key: {"v", "ts"}}}` (≤1/s per camera,
  coalescable; `v` = display value — running total for accumulate counters,
  raw sample for gauges; per-key `ts` is unix seconds).

Client→server: `{"type":"subscribe","topics":["events","cameras","detections","metrics"]}`
(default all), `unsubscribe`, `ping`. `subscribe`/`unsubscribe` are applied
silently (no ack reply; unknown topics are ignored). Unknown client message
types get `{"type": "error", "message"}`. When a token is configured, an
unauthorized connection is closed with code 1008. Slow consumers: coalescable
messages collapse onto the newest per camera; when `event.*` cannot fit, the
connection closes with code 1013.

## 6. Module interfaces (signatures are the contract)

### cameras/source.py
```python
@dataclass
class Frame:
    data: np.ndarray          # BGR
    ts: float                 # unix seconds
    seq: int
    width: int
    height: int

class FrameSource(ABC):
    name: str
    def open(self) -> None: ...            # raises SourceError on failure
    def read(self) -> Frame | None: ...    # None on transient failure; blocks briefly
    def close(self) -> None: ...
    def is_open(self) -> bool: ...

class RtspSource(FrameSource): ...          # url, transport="tcp" (NV_RTSP_TRANSPORT), decode_width
class SourceError(Exception): ...

def register_source_kind(kind: str, builder: Callable[[Camera, Settings], FrameSource],
                         validate: Callable[[source_url, onvif_payload], str] | None = None) -> None
def unregister_source_kind(kind: str) -> None
def source_kinds() -> tuple[str, ...]       # ("rtsp", "onvif") + registered kinds
def build_source(camera: Camera, settings: Settings) -> FrameSource: ...
                                            # rtsp/onvif -> RtspSource; else registered builder
class LatestFrame:                          # thread-safe single-slot
    def set(self, frame: Frame) -> None
    def get(self) -> Frame | None           # returns and keeps (peek semantics)
    def clear(self) -> None
```

RTSP transport note: `settings.rtsp_transport` (`NV_RTSP_TRANSPORT`,
`tcp` default) is applied through the `OPENCV_FFMPEG_CAPTURE_OPTIONS` env var,
which OpenCV reads once per process when the first capture opens. The
transport is therefore **process-global**: a later source requesting a
different transport is honored only by changing the env before the first
capture opens; mismatches log a warning.

### cameras/registry.py
```python
class CameraRegistry:
    def __init__(self, db: Database, settings: Settings, max_cameras: int = 64)
    def list(self) -> list[Camera]
    def get(self, camera_id) -> Camera | None
    def create(self, data: dict) -> Camera            # raises ValueError (message = reason)
    def update(self, camera_id, patch: dict, revision: int | None) -> Camera  # raises KeyError/ValueError/RevisionConflict
    def delete(self, camera_id) -> None
    def set_status(self, camera_id, state, detail="") -> CameraStatus  # publishes camera.status
    def set_status_stats(self, camera_id, *, fps_capture=None, fps_inference=None, last_frame_at=None)
    def apply_onvif_probe(self, camera_id, probe_update: dict) -> Camera
    def count(self) -> int
class RevisionConflict(Exception): ...
```

### cameras/onvif_client.py
```python
class OnvifProbeResult(BaseModel): ok, device_info, profiles, snapshot_uri, ptz, stream_uri, error, endpoint
async def probe_onvif(endpoint, username="", password="", timeout=6.0) -> OnvifProbeResult
def discover_onvif(timeout=3.0, mode="multicast", unicast_targets=None) -> list[dict]  # onvif_discovery.py (sync)
class OnvifClient:
    def __init__(self, cfg: OnvifConfig)
    async def get_stream_uri(self, profile_token=None) -> str
    async def get_snapshot_uri(self) -> str
    async def ptz_continuous(self, pan, tilt, zoom) -> None
    async def ptz_stop(self) -> None
    async def ptz_goto_preset(self, preset_token) -> None
    def close(self) -> None
```

### inference/*
```python
def resolve_torch_device(settings) -> tuple[str, str]   # (requested, resolved like "cuda:0"/"mps"/"cpu")
def device_forward_lock(resolved: str) -> Lock | None   # shared forward-pass lock (MPS/CUDA)

class Detector(Protocol):
    names: dict[int, str]
    def detect(self, frame_bgr: np.ndarray, confidence: float, classes: list[str]) -> list[Detection]
    def close(self) -> None

class UltralyticsDetector(Detector):   # model, device, image_size; detect_many() batch API
class DetectionError(Exception): ...   # e.g. every requested class unknown -> camera error

DetectorFactory = Callable[[model, device, image_size, models_dir, *, stage: bool], Detector]
def register_detector_factory(model: str, factory: DetectorFactory) -> None
def unregister_detector_factory(model: str) -> None
def build_detector_for(model, device="cpu", image_size=640, models_dir=None, *, stage=False) -> Detector
                                        # registered factory first, else UltralyticsDetector
def build_detector(settings, camera: Camera, device="cpu") -> Detector
                                        # camera.analysis.model or settings.model -> build_detector_for

# stages.py (multi-stage inference)
@dataclass(frozen=True)
class StageConfig:
    name: str; model: str; input: str          # "full_frame" | "crop:<class>"
    classes: tuple[str, ...]; confidence: float; image_size: int; run_every_ms: int
def normalize_stages(raw_stages) -> tuple[StageConfig, ...]   # raises StageConfigError (max 3, unique names)
class StageExecutor:
    def run_stages(self, camera, runtime: StageRuntime, frame, tracks, frame_meta=None) -> bool
    def stage_error(self, runtime) -> str | None
class StageRuntime: ...                        # per-camera cadence clocks + cached detectors
class StageConfigError(ValueError): ...

class Tracker(Protocol):
    def update(self, detections: list[Detection], ts: float) -> list[Track]
    def reset(self) -> None

class SupervisionTracker(Tracker):      # sv.ByteTrack wrapper (model class names bound at build)
class NullTracker(Tracker):             # track_id = per-frame index fallback

class Annotator:
    def annotate(self, frame_bgr, dframe: DetectionFrame | None, zones: list[Zone],
                 alarm: bool = False, extra: dict = {}) -> np.ndarray
    def encode_jpeg(self, img, quality: int) -> bytes

class AnalysisEngine:
    def __init__(self, settings, registry, rule_store, event_store, bus, stream_hub,
                 action_runner=None, *, metric_sink=None): ...
    def start(self) -> None          # dispatcher thread + worker pool
    def stop(self) -> None
    def camera_added/updated/removed(self, camera: Camera) -> None
    def register_post_tick(self, callback(camera_id, frame_bgr, tracks, ts)) -> None
    def latest_detections(self, camera_id) -> DetectionFrame | None
    def stats(self) -> dict
```

### rules/*
```python
# geometry.py (all pure, normalized coords, no numpy needed)
def point_in_polygon(pt, points) -> bool
def point_in_rect(pt, a, b) -> bool
def point_in_zone(pt, zone: Zone) -> bool          # dispatch by kind
def segment_side(a, b, pt) -> float                # sign of cross product
def segment_crossed(prev, cur, a, b) -> bool       # segment-segment intersection
def crossing_direction(prev, cur, a, b) -> "a_to_b"|"b_to_a"|None
def bbox_area(bbox) -> float
def distance(p, q) -> float

# schedule.py
def schedule_is_active(schedule: Schedule | None, now: datetime | None = None) -> bool

# registry.py — family specs (validation is generated from them)
@dataclass(frozen=True)
class ParamSpec:  # kind: enum|int|float|bool|seconds|str|str_list; default/min/max/choices/required
@dataclass(frozen=True)
class ZoneSpec:   # kinds, min_count, max_count, optional, full_frame_when_empty
@dataclass(frozen=True)
class FamilySpec: # type, name, category, description, zones, params, emits_events, metric_keys, factory
class FamilyRegistry:
    def add(self, spec) -> None                    # raises ValueError on duplicates/problems
    def get(self, family_type) -> FamilySpec | None
    def validate_params(self, family_type, params, zones=None) -> list[dict]
registry: FamilyRegistry                             # process-wide singleton
def register_builtin_families() -> None              # idempotent

# engine.py — pure. No I/O. Deterministic given (rules, tracks, times).
class EngineOutcome(BaseModel):
    raised: list[Event]      # full Event objects (state=open)
    ended: list[tuple[str, float]]   # (event_id, ended_at) clear-condition endings
    contributors: list[dict] # merge-window additions {"event_id", "track_ids"}
    escalated: list[dict]    # {"event_id", "severity", "camera_id", "rule_id", "ts"}
    runtime_blocked: list[dict]  # {"camera_id", "rule_id", "type", "reason"}
class RuleEngine:
    def __init__(self, *, metric_sink=None) -> None  # sink(camera_id, rule_id, key, value, ts, accumulate)
    def tick(self, camera: Camera, rules: list[Rule], tracks: list[Track],
             now_unix: float, camera_online: bool = True) -> EngineOutcome
    def reset_camera(self, camera_id) -> None        # on camera delete/disable
    def reset_rule(self, rule_id) -> None            # on rule edit
    def state_summary(self) -> dict                  # debug

# store.py
class RuleStore:
    def __init__(self, db: Database)
    def list(self, camera_id=None) -> list[Rule]
    def get(self, rule_id) -> Rule | None
    def create(self, data: dict) -> Rule             # validates first; raises ValueError
    def update(self, rule_id, patch: dict, revision=None) -> Rule
    def delete(self, rule_id) -> None
    def list_for_camera(self, camera_id) -> list[Rule]   # enabled ones, for engine
    def validate(self, data: dict, partial=False) -> list[dict]  # [{"code","message","severity"}]

# templates.py
RULE_TEMPLATES: list[dict]   # {"id","type","name","description","defaults","zone_hint",
                             #  "category", "pack"?, "needs_zone"?}
```

### metrics/*
```python
class MetricsStore:
    def __init__(self, db: Database, *, max_rate=None, flush_max_samples=512,
                 tail_size=600, max_keys=512)
    def record(self, camera_id, rule_id, key, value, ts, accumulate=False) -> float | None
    def flush(self) -> int
    def series(self, camera_id, key, since=None, until=None, agg="raw",
               max_points=300, fields=None) -> dict      # {"points": [{ts, v, ...}]}
    def latest(self) -> dict                              # {cam: {key: {v, ts, rule_id}}}
    def keys(self, camera_id=None) -> list[str]
    def purge(self, older_than_ts) -> int
    def rehydrate(self) -> int
    def stats(self) -> dict; def drops_total(self) -> int

class MetricSink:                                         # engine-facing callable
    def __init__(self, store, bus=None, publish_interval=1.0, ...)
    def emit/record/__call__(self, camera_id, rule_id, key, value, ts, accumulate=False)
    def start(self) -> None                               # "nv-metrics" flusher thread
    def close(self) -> None
```

### plugins/loader.py
```python
@dataclass(frozen=True)
class Pack:  # id, name, version, description, categories, stages, labels,
             # template_ids, metrics, requirements, templates, path, source, needs_zone_by_template
def load_packs(plugin_dir=None) -> tuple[list[Pack], list[dict]]   # (packs, errors)
def get_pack(pack_id, plugin_dir=None) -> tuple[Pack | None, list[dict]]
```

### reid/*
```python
class PersonEmbedder(Protocol):   # kind: str; dim: int
    def embed(self, crop_bgr) -> np.ndarray           # L2-normalized float32
class ColorHistEmbedder(PersonEmbedder)   # kind="colorhist_v1", dim=176, always available
class OsNetEmbedder(PersonEmbedder)       # kind="osnet_x0_25", dim=512; needs weights + torch
def build_embedder(settings) -> tuple[PersonEmbedder | None, str]   # (embedder, reason)
def embed_batch(embedder, crops) -> np.ndarray
def osnet_status(settings) -> tuple[bool, str]

class ReidStore:
    def __init__(self, db: Database, settings)       # bounded by settings.reid_max_tracks
    def add(self, camera_id, track_key, ts, bbox, crop_bgr, embedding, quality,
            kind=None) -> str                         # row id "rt.<uuid>"
    def search(self, vector, kind=None, top_k=50, camera_ids=None, since=None,
               until=None, min_score=0.35) -> list[dict]
    def tracks(self, camera_id=None, since=None, until=None, limit=50, cursor=None)
    def get_search(self, search_id) -> dict | None
    def add_search(self, vector, kind, result_count, crop_bgr=None, note="") -> str
    def delete(self, camera_id=None, until=None) -> int
    def counts(self) -> dict
    def crop_path_for(self, track_id) -> str | None
    def close(self) -> None

class ReIDCollector:
    def __init__(self, store, embedder, settings)
    def register(self, engine) -> None               # engine.register_post_tick(...)
```

### events/*
```python
class EventStore:
    def __init__(self, db: Database)
    def create(self, event: Event) -> Event
    def update(self, event: Event) -> None               # full-row update
    def get(self, event_id) -> Event | None
    def query(self, camera_id=None, rule_id=None, severity=None, state=None,
              kind=None, since=None, until=None, limit=50, cursor=None) -> tuple[list[Event], str | None]
    def ack(self, event_id) -> Event | None
    def close(self, event_id) -> Event | None
    def resolve(self, event_id, at=None) -> Event | None   # open -> resolved (terminal, idempotent)
    def ack_many(self, ids) -> dict; def close_many(self, ids) -> dict
    def resolve_many(self, ids) -> dict                    # {"updated", "failed", "events"}
    def end(self, event_id, ended_at: float) -> Event | None
    def purge(self, older_than_ts, camera_id=None, batch=500) -> tuple[int, list[str]]
    def count_open(self) -> int
    def stats(self, hours=24) -> dict

class EventBus:
    def subscribe(self) -> int                            # returns subscriber id
    def unsubscribe(self, sub_id) -> None
    async def next(self, sub_id, timeout=None) -> dict | None
    def publish_threadsafe(self, message: dict) -> None   # thread -> loop bridge
    async def publish(self, message: dict) -> None

class ActionRunner:
    def __init__(self, settings, annotator_provider)      # snapshot needs latest frames
    def execute(self, event: Event, camera: Camera, rule: Rule, frame_provider) -> list[dict]
    # returns delivery reports [{"action":..., "state": "succeeded"|"failed", "detail"}]
```

### server/*
- `create_app(settings) -> FastAPI`; lifespan builds AppState
  (`deps.AppState`: settings, db, registry, rule_store, event_store, bus,
  stream_hub, engine, action_runner, metric_store, metric_sink, reid_store,
  detector info) and starts/stops the engine + runtime storage retention
  worker; `/storage/*` is served by `api_storage.py` backed by
  `storage_ops.py`.
- `deps.py`: `app_state(request) -> AppState`; serializers `serialize_camera`,
  `serialize_rule`, `serialize_event` (Event.to_api).
- `streaming.py`:
  ```python
  class StreamHub:
      def attach(self, camera_id) -> int                 # client handle
      def detach(self, camera_id, handle) -> None
      async def stream_jpegs(self, camera_id, handle, max_fps) -> AsyncIterator[bytes]
      def update_jpeg(self, camera_id, jpeg: bytes, ts: float) -> None   # from engine
      def clients(self, camera_id) -> int
      def raw_clients(self, camera_id) -> int            # attached no-overlay clients
      def raw_snapshot(self, camera_id) -> bytes | None  # latest raw JPEG (no overlay)
  ```
- Routers (each `build_router(settings) -> APIRouter`): `api_system`,
  `api_cameras`, `api_onvif` (+ the `/cameras/{id}/probe` alias), `api_rules`,
  `api_events`, `api_metrics`, `api_packs`, `api_reid`; `ws.py` mounts
  `/api/v1/ws`.

## 7. Frontend contract (`web/`)

Single-page app (bilingual zh/en), hash routes: `#/live` (default),
`#/alerts` (active + history tabs), `#/camera/<id>` (camera workspace:
Live / NVR playback + Alerts, Rules & Zones, Find, Settings panels),
`#/settings` (cameras / rules & templates / storage / system / prefs).
Legacy hashes (`#/dashboard`, `#/cameras`, `#/rules`, `#/packs`,
`#/events`, `#/alarms`, `#/playback`, `#/find`) redirect in `main.js`.
ES modules, no frameworks, no build step. Dark professional VMS theme; CSS
custom properties in `:root` (`css/nanovision.css` + `css/pages.css` plus
per-page CSS injected by `ensureStyles()`).

Module contract:
- `js/api.js`: `api.get/post/patch/del(path, body?)` → parsed JSON, throws
  `ApiError{code,message}`; token from `state`; `mediaUrl` for streams.
- `js/ws.js`: `connectWs(h)` auto-reconnect w/ backoff; subscribes to all four
  topics; `WS.on(type, fn)` for typed listeners (detections, stream.stats,
  metrics).
- `js/state.js`: tiny store `{ state, setState, subscribe }`; holds cameras,
  rules, open events map, layout, selection, token, alarm prefs.
- `js/i18n.js` + `js/locales/{en,zh}/*.js`: flat-key dictionaries, `t(key,
  vars)`, `setLocale/getLocale/getLocalePref`, `onLocaleChange`; preference
  `nv_lang` (`auto|zh|en`), `<html lang>` updated, route re-rendered on change.
- `js/boot.js`: `refreshInitialData()` — cameras + rules bootstrap shared by
  the app shell and the live page's error card.
- `js/ui.js`: `el(tag, attrs, children)`, `toast`, `confirmDialog`, locale-aware
  formatters (`formatDateTime`, `relativeTime`, `fmtNum`, `humanBytes`, ...),
  icons, localized severity/state/status/metric helpers.
- `js/pages/*.js`: export `render(container, params)`, optional
  `onRouteParams(params)`, `destroy()`, `title`. `main.js` shell statically
  imports all four page modules (no fetch on navigation), owns the split
  collapsible icon sidebar (Live/Alerts top, Settings bottom), topbar language
  switch, WS wiring and legacy redirects.
- Live wall (`js/pages/live.js` + `components/tile.js` +
  `components/banner.js`):
  - Video-first grid below a slim toolbar; layouts auto/1/4/9/16 of fixed
    16:9 tiles anchored top-left; tile frames arrive over a per-tile
    WebSocket (`GET /api/v1/cameras/{id}/stream.ws`, binary JPEG frames →
    blob URL) so 6+ tiles never starve same-origin HTTP/1.1 connections;
    watchdog/retry, pause freeze-frame, fullscreen.
  - Hover/focus toolbar: rules (→ camera workspace zone drawing), zones
    overlay, snapshot, PTZ, find similar, fullscreen; whole-tile click opens
    `#/camera/<id>`. No tile footer, no right sidebar, no customize panel.
  - In-tile alerts: severity glow plus at most two inset flashing severity
    bands per tile (hover 确认/误报 actions) and an "N more" popover for the
    rest; `resolve_mode: auto` rules clear their own bands, manual rules stay
    until acknowledged/closed.
- Camera workspace (`js/pages/camera.js` + `components/camera*.js`):
  live MJPEG + optional NVR Playback (ONVIF Profile G timeline via
  `GET /cameras/{id}/nvr*` and `playback.mjpeg` in an `<img>`), collapsible
  icon rail: Alerts (this camera's open alerts, default panel), Rules & Zones
  (rule list; zones are drawn on the main picture), Find (ReID scoped to
  camera or all, upload/crop/snapshot/event query), Settings (source/profile/
  re-probe, analysis + multi-stage editor, NVR playback source config,
  per-camera cleanup, delete with `purge_data` cascade).
- Alerts (`js/pages/alerts.js`): master-detail layout with `Active` (open
  alarms grouped by camera + rule, bulk 确认/误报, 确认全部筛选结果) and
  `History` (filters, pagination, export CSV/JSONL) tabs; shared
  `eventDetailModal` (snapshot/clip playback + Open camera / NVR playback at
  time / Find similar actions).
- Settings (`js/pages/settings.js` + `pages/settings/*.js`): Cameras (add
  ONVIF/RTSP, edit → camera workspace Settings panel, delete cascade
  dialog), Rules & Templates (+ capability packs), Storage & Data (usage,
  runtime auto-cleanup rules, sweep preview, manual cleanup/orphans/VACUUM),
  System & Health, Preferences & Access (language, alarm sound, API token).

## 8. CLI (`__main__.py`)

- `nanovision serve [--host] [--port]`: run uvicorn.
- `nanovision doctor`: environment report (python, deps, device, model, paths).
- `nanovision discover [--timeout 3]`: ONVIF discovery to stdout.
- `nanovision version`.
- `python -m nanovision.reid.download`: fetch OSNet x0.25 weights into
  `data/models/` (user-invoked only; never auto-run).

## 9. Configuration (environment)

All env vars are read at `Settings` construction time (see `config.py`).

| Variable | Default | Meaning |
| --- | --- | --- |
| `NV_DATA_DIR` | `./data` | state directory (db, snapshots, logs, models) |
| `NV_HOST` / `NV_PORT` | `127.0.0.1:8000` | bind address |
| `NV_DEVICE` | `auto` | `auto`/`cpu`/`cuda`/`mps`/`rocm` |
| `NV_MODEL` | `yolo11n.pt` | Ultralytics weights (name or path) |
| `NV_CONFIDENCE` | `0.35` | default detector confidence |
| `NV_IMAGE_SIZE` | `640` | inference input size |
| `NV_API_TOKEN` | unset | require `Authorization: Bearer <token>` |
| `NV_LOG_LEVEL` | `INFO` | log level |
| `NV_MAX_CAMERAS` | `64` | camera limit (also the pack-apply batch cap) |
| `NV_ANALYSIS_MAX_FPS` | `15` | global per-camera analysis cap |
| `NV_JPEG_QUALITY` | `70` | MJPEG/snapshot JPEG quality |
| `NV_CLIP_RING_SECONDS` | `12` | pre-event ring length (s) |
| `NV_CLIP_POST_SECONDS` | `5` | post-event capture length (s) |
| `NV_CLIP_WIDTH` | `640` | clip pixel width |
| `NV_ANALYSIS_WORKERS` | `1` | analysis worker threads (1–8; device forward lock on MPS/CUDA) |
| `NV_METRICS_MAX_RATE` | `20` | max metric writes per camera/key-second (drops beyond) |
| `NV_REID_ENABLED` | `auto` | `auto`/`1`/`0` (auto = torch present) |
| `NV_REID_MAX_TRACKS` | `50000` | LRU cap of embedded tracks in the ReID store |
| `NV_REID_EMBEDDER` | `auto` | `auto`/`osnet`/`colorhist` |
| `NV_RTSP_TRANSPORT` | `tcp` | OpenCV RTSP transport (`tcp`/`udp`; process-global, see §6) |
| `NV_PLUGIN_DIR` | unset | extra capability-pack directory |

Storage/retention rules are NOT environment variables anymore: they are
runtime settings stored under `storage_rules_v1` and edited with
`GET/PUT /storage/rules` (see §4 Storage & cleanup).

## 10. Testing policy

- `tests/unit/`: geometry, schedule, rule engine (all families via the
  registry, deterministic clock), rule store validation, registry validation,
  metrics store/sink, stages normalization, reid embedder/store, models
  round-trip, ids/clock, onvif XML parsing (canned payloads), config.
- `tests/helpers/`: test-only plugins registered by `tests/conftest.py` —
  synthetic scene renderer, `synthetic`/`file` frame sources and the
  ground-truth `mock` detector (nothing here ships with the package).
- `tests/api/`: FastAPI TestClient flows: cameras CRUD (synthetic fixture
  cameras), rules CRUD +
  validation errors, events query/ack/close/batch, metrics, packs, reid,
  system info, auth token gate.
- `tests/contract/`: pins the API surface to docs/API.md (routes, shapes,
  status codes).
- `tests/integration/`: synthetic fixture camera + mock detector through
  AnalysisEngine → RuleEngine → EventStore → bus message; MJPEG endpoint smoke.
- `tests/external/`: out-of-process checks against a running server
  (see docs/EXTERNAL-TESTS.md).
- CI command: `.venv/bin/python -m pytest -q`. Tests must not require network,
  real models, or GPU; vision-dependent tests skip when torch is missing.

## 11. Quality bar

- No module prints; use `logging`.
- All public functions have docstrings; comments only for non-obvious logic.
- English for code, comments and documentation; UI is bilingual 中文 / English
  (flat locale dictionaries in `web/js/locales/`).
- Fail loud on programmer errors, degrade gracefully on runtime faults
  (camera offline → status card, never crash the engine; metrics/ReID
  subsystem failures degrade to empty endpoints, never break the tick).
