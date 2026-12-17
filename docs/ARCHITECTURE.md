# NanoVision Architecture

Status: design document matching `docs/SPEC.md` (the normative contract) and the
implementation under `src/nanovision/`.

## 1. What it is

NanoVision is a local-first video surveillance and AI analytics product that runs
as **one Python process** on one host. It ingests cameras (ONVIF, RTSP), runs
Ultralytics YOLO detection with automatic
GPU acceleration (plus optional per-camera second-stage detectors), evaluates a
registry-driven rule engine (17 families, metric-only families included),
produces live metrics and person re-identification data, and serves a live
monitoring wall (MJPEG tiles with in-tile alarms), a camera workspace with
on-video rule drawing and ReID search, an Alerts page and Settings.

Fixed constraints:

- Pure Python 3.11–3.13. No Go, no Node build chain, no Docker, no external media
  server, no cloud dependency.
- Ultralytics is the detection stack; supervision is used for tracking and
  annotation. All zone geometry and rule evaluation are normalized-coordinate
  and framework-agnostic.
- One process owns capture threads, the inference dispatcher + worker pool, the
  rule engine, the metrics flusher, the ReID collector, the storage retention worker,
  SQLite persistence, the HTTP/WebSocket server, and MJPEG streaming.
- The web UI is static vanilla ES modules served by the same process — no
  transpile step, no npm.

## 2. System context

```
 ONVIF cameras ──(WS-Discovery + SOAP)──┐        ┌── browser (vanilla JS SPA)
 RTSP cameras ──────────────────────────┤        │   live wall grid + camera workspace
                                        │        │   alarm banners (WS)
                                        │        │   rule drawing editor + Find
                                        ▼        ▼
                              +--------------------------+
                              |      nanovision serve    |
                              |   (single Python proc)   |
                              +--------------------------+
                               │   │    │     │      │     │
                    capture   disp.  worker rule  metrics  MJPEG hub
                    threads   thread pool   engine flusher  + FastAPI
                    (1/camera,         (YOLO +    (sink)   REST + WS
                     latest-frame)     stages +   reid     + SQLite
                                       rules)     hook
```

## 3. Process and threading model

| Unit | Mechanism | Responsibility |
| --- | --- | --- |
| Capture worker | daemon thread per enabled camera | decode frames (cv2/FFmpeg), keep only the newest `Frame` in a `LatestFrame` slot, never back up |
| AnalysisEngine dispatcher | one daemon thread (`nv-analysis`) | walks due cameras every ~50 ms, submits each tick to the worker pool; a camera whose previous tick is still running is skipped (per-camera serialization) |
| Analysis worker pool | `ThreadPoolExecutor` (`nv-analysis-w0..N`, `NV_ANALYSIS_WORKERS` 1–8) | detect → track → stages → rules → annotate → encode → publish; `1` = plain sequential behavior |
| Device forward lock | shared lock on MPS/CUDA (None on CPU) | serializes model forward passes when workers > 1; JPEG encode/annotate/rules stay parallel |
| Action runner | small executor pool | snapshot evidence, webhook delivery (off the analysis workers) |
| Metrics flusher | daemon thread (`nv-metrics`) | drains the sink's bounded queue (drop-oldest), flushes SQLite every 2 s, publishes WS `metrics` ≤1/s per camera; no retention purge (owned by the storage worker) |
| ReID collector | post-tick hook on the analysis worker | embeds person crops (conf ≥ 0.5, ≥ 24 px, 8 s re-embed throttle, 10 ms tick budget) into the bounded ReID store |
| Storage retention worker | asyncio task (app lifespan) | reloads runtime `storage_rules_v1` each cycle; skips while `enabled:false`; runs `storage_ops.sweep` (age purges + oldest-first size caps + global data-files cap) 60 s after boot, then every `sweep_interval_seconds` or on wake from `PUT /storage/rules` |
| EventBus | asyncio queues per WS subscriber | thread→loop bridge via `call_soon_threadsafe`; coalescing for `camera.status`/`detections`/`stream.stats`/`metrics`; `event.*` messages are never dropped |
| SQLite | lock-guarded connection, WAL | short transactions; JSON columns for device-dependent payloads |
| StreamHub | per-camera latest annotated + raw JPEG slots, per-client drop-oldest queues | N browser tiles share one encoder per camera; raw encode throttled ~2 fps without raw clients |

Shutdown order (everything that touches SQLite stops — drained, not merely
signalled — before the DB closes): clip recorder → engine stop (drains
in-flight tick futures) → ReID collector/store → metrics sink flush →
registry persistence flush → bus close → DB close.

## 4. Data flow (per analysis tick)

1. **Capture**: `CaptureManager` worker pulls frames from the source (RTSP
   TCP/UDP per `NV_RTSP_TRANSPORT`, or the ONVIF-resolved URI) and stores the
   latest in the camera's slot; capture FPS
   is reported via status transitions (`connecting → online`, `offline`,
   `error`) which fan out over WS. During outages a 1 s **no-frame health
   tick** still drives the rule engine with empty tracks and the capture
   manager's liveness, so `camera_offline` fires and clears in real time.
2. **Inference**: when a camera is due, the dispatcher submits the tick; the
   worker reads the slot, runs `Detector.detect` (Ultralytics YOLO, device
   auto-resolved: CUDA → ROCm → MPS → CPU), then `Tracker.update` (ByteTrack)
   producing a `DetectionFrame` with
   normalized boxes and stable track ids/velocities. The tracker is rebuilt
   (not reset) when the model changes, so class names always match.
3. **Stages**: the camera's configured analysis stages (max 3) run on the same
   worker after tracking: `full_frame` stages attach labels to the IoU-best
   track; `crop:<class>` stages batch all matching crops through a
   letterbox-resized second detector. Labels land in
   `track.labels[stage]` (drawn as chips on video), never block the primary
   path, and invalid configs/stage load errors surface as camera `error`
   status.
4. **Rules**: `RuleEngine.tick(camera, rules, tracks, now, camera_online)`
   dispatches every enabled+armed+scheduled rule to its registry-built family
   evaluator against normalized geometry. Evaluators raise/end events
   (cooldown, merge windows, per-rule/per-subject scopes), report sustained
   conditions for **escalation** (severity ladder, `event.updated` +
   `payload.escalated_to`), report `runtime_blocked` reasons (e.g.
   `label_rule` without its stage), and emit **metrics** through the sink.
5. **Metrics**: the sink queues samples (never blocks the tick; bounded
   queue), the flusher thread persists raw rows + per-minute rollups,
   enforces the per-key rate limit, and pushes WS `metrics`; age/size
   retention is applied by the storage retention worker.
6. **ReID**: the collector (post-tick hook) embeds person tracks into the
   bounded store (SQLite + crop JPEGs) after the rule tick.
7. **Events**: raised events get a snapshot evidence JPEG (annotated frame at
   trigger time) written atomically under `data/snapshots/evidence/`, are
   persisted via `EventStore`, and published as `event.created` over WS
   (the UI alarm banners react to this). End transitions publish
   `event.updated`; auto-resolve moves `resolve_mode="auto"` events to the
   terminal `resolved` state. Non-banner actions (snapshot, webhook, log) run
   in the executor; clip assembly is bounded. Event clips are encoded as
   H.264-in-MP4 via PyAV `libx264` (atomic temp→rename), falling back to cv2
   `mp4v` MP4 / MJPG AVI when the H.264 encoder is unavailable.
8. **Presentation**: the annotator draws zones (polygons/rect/lines with
   direction arrows), detection boxes, label chips, track ids, and an ALARM
   state into the frame; both annotated and raw JPEGs are pushed to the
   StreamHub. MJPEG clients attach per camera and receive drop-oldest frames
   at their own pace.

**Storage cleanup**: there is no continuous recording — long-term
video lives on an external NVR (ONVIF Profile G playback). Short event clips
(pre/post ring buffer) stay in `data/clips/`. `server/storage_ops.py` owns
usage accounting, runtime rules (`storage_rules_v1` in the settings table),
manual cleanup (`/storage/cleanup` with dry-run, orphan scan, VACUUM,
per-camera scope), rules-driven sweeps (`/storage/sweep`) and the
camera-delete cascade (`purge_data=1`). The retention worker reloads rules
each cycle and wakes on `PUT /storage/rules`; the metrics sink has no purge
loop of its own. The v3 `recording_segments` table remains in the schema
as a dormant migration artifact (never read or written).

## 5. Module map

| Module | Files | Notes |
| --- | --- | --- |
| Foundation | `config.py models.py db.py ids.py clock.py logging.py` | pydantic domain models; SQLite wrapper with migrations (v3); UUIDv7 ids |
| Capture | `cameras/source.py cameras/registry.py` | `RtspSource` + source-kind registry (plugin seam), thread manager, camera CRUD/persistence |
| ONVIF | `cameras/onvif_discovery.py cameras/onvif_client.py` | stdlib WS-Discovery (multicast + unicast targets); async SOAP client (onvif-zeep-async), PTZ, per-camera re-probe |
| Inference | `inference/device.py detector.py tracker.py annotator.py stages.py pipeline.py` | device autodetect + forward lock, YOLO detector + detector-factory registry (plugin seam), ByteTrack wrapper, overlay renderer + label chips, stage executor, dispatcher + worker pool |
| Rules | `rules/geometry.py schedule.py registry.py families/ engine.py store.py templates.py` | family registry (FamilySpec/ParamSpec/ZoneSpec), 17 family evaluators, pure engine with escalation/metrics, persistence + registry-driven validation, 18 templates |
| Metrics | `metrics/store.py metrics/sink.py` | buffered samples, rate limit, per-minute rollups, series queries, cleanup helpers; engine-facing sink + flusher/WS thread (no own retention purge) |
| Storage | `server/storage_ops.py server/api_storage.py` | usage/rules/cleanup/sweep, runtime retention worker logic, camera-delete data cascade |
| Plugins | `plugins/loader.py plugins/builtin/*` | capability-pack manifest validation; builtin packs ppe/smoking/parking/footfall; external packs via `NV_PLUGIN_DIR` |
| ReID | `reid/embedder.py store.py collector.py download.py` | colorhist/osnet embedders, bounded vector index + crops, post-tick collector, OSNet weight downloader |
| Events | `events/store.py bus.py actions.py` | keyset-paginated event log with resolve/batch/purge, WS bus with coalescing, action runner |
| Server | `server/*` | FastAPI assembly, REST routers (system/cameras/onvif/rules/events/metrics/packs/reid/storage), WS endpoint, MJPEG streaming, runtime storage retention worker, static SPA |
| Web | `web/*` | vanilla JS SPA: live wall with in-tile alerts, camera workspace (rules/zones drawing, find, settings, NVR playback), alerts page, settings, boot panel |

## 6. Storage

SQLite at `data/nanovision.db` (WAL, schema v3). Tables: `cameras`, `rules`
(v2 columns `resolve_mode`, `escalation_json`, `pack_id`, `template_id`),
`events`, `settings`, `schema_migrations`, plus the metrics and ReID tables:

- `metrics` — raw samples `(camera_id, rule_id, key, value, ts)`;
- `metrics_1m` — per-minute rollups `(camera_id, key, bucket, vmin, vmax,
  vavg, vlast, n)`;
- `reid_tracks` — one row per embedded person track (id, camera, track_key,
  first/last sighting, bbox, crop path, L2-normalized embedding BLOB,
  embedding kind, quality);
- `reid_searches` — saved query embeddings.

and one dormant table:

- `recording_segments` — kept untouched by migration v3 (id `seg.<uuidv7>`,
  camera_id, path, start_ts, end_ts, bytes, frames; indexed on
  `(camera_id, start_ts)`). Nothing writes or reads this table (there is no
  continuous recording).

Timestamps are unix floats in the engine and RFC 3339 strings on the API.
JSON columns hold device/model-dependent payloads (onvif config,
analysis/stream configs incl. stages, zones, schedule, params, actions,
escalation, event payload) and runtime settings (`storage_rules_v1`,
per-camera `nvr:<camera_id>` config). Files: evidence JPEGs under
`data/snapshots/evidence/`, event clips under `data/clips/`, ReID crops under
`data/reid/crops/`, logs under `data/logs/`, weights under `data/models/`.
All state is local and disposable; `GET /storage/usage`, `/storage/cleanup`
and `/storage/sweep` account for and prune it.

## 7. API surface (summary)

- REST under `/api/v1`: system (ping/info/health/settings), cameras (CRUD,
  snapshot.jpg, stream.mjpeg, detections, PTZ, probe, test), ONVIF
  (discover with mode/targets, probe), rules (CRUD, arm,
  validate, test, families, 18 templates), events (query/ack/close/batch/
  batch_by_filter/evidence/clips/stats/export), metrics (latest/keys/series),
  packs (list/apply), reid (search/tracks/crop/status/delete tracks/delete
  searches), storage (usage/rules/cleanup/sweep), camera delete cascade
  (`?purge_data=1|true`). There are no continuous-recording endpoints.
- WS `/api/v1/ws`: `hello` bootstrap, `event.created`/`event.updated` (never
  dropped; escalations ride along), `camera.status`, `detections` (throttled,
  with stage labels), `stream.stats` and `metrics` (≤1/s per camera,
  coalesced). Topics: `events`, `cameras`, `detections`, `metrics`.
- Optional bearer-token auth (`NV_API_TOKEN`).

Full shapes: docs/API.md.

## 8. GPU acceleration

`inference/device.py` resolves once at startup: `NV_DEVICE` env override →
otherwise probe torch: `torch.version.hip` (ROCm) → `torch.cuda` →
`torch.backends.mps` → CPU. Ultralytics receives the resolved device string;
a camera whose detector cannot be built (no torch, missing weights) reports
an `error` status and publishes no annotated frames until the vision stack
is in place; every other API keeps working.
`GET /api/v1/system/info` reports requested vs resolved device. With
`NV_ANALYSIS_WORKERS > 1` on a non-CPU torch device, a shared forward-pass
lock serializes model inference across workers while everything else stays
parallel.

## 9. Failure policy

- One failing camera never kills the dispatcher: capture errors become status
  transitions with details; detector errors (including "every requested class
  unknown to the model" and invalid stage configs) degrade that camera to
  `error` status only.
- Browser WS reconnects with backoff and re-fetches state (boot panel with
  Retry).
- MJPEG slow clients get drop-oldest frames; encoder count is fixed per camera;
  the tile watchdog retries stalled streams.
- Rule engine state is in-memory; a restart re-evaluates from current frames
  (no stale alarms persisted as open).
- Storage cleanup/sweep contain per-target exceptions and log them so one
  unreadable file/row never aborts the rest of a sweep; blocking work runs
  in worker threads, never on the event loop.
- Metrics and ReID subsystems degrade independently: sink/store failures are
  swallowed and logged (engine ticks never fail because of them), and their
  REST endpoints answer `503 dependency_unavailable` until wired.
- Bounded memory everywhere: metric queue/tails/rate windows, ReID store
  (`NV_REID_MAX_TRACKS`), engine track slots (30 min TTL), cooldown anchors
  (24 h), zombie camera list, clip job queue, runtime-block table.

## 10. Testing seams

The product ships exactly two camera kinds (`rtsp`, `onvif`) and one detector
backend (Ultralytics). Two tiny process-wide registries let the test suite —
or an integration — add more without the package knowing:

- `cameras.source.register_source_kind(kind, builder, validate=None)`:
  `builder(camera, settings) -> FrameSource` is used by `build_source`, and
  `validate(source_url, onvif_payload) -> source_url` by
  `CameraRegistry.create`/`PATCH`. `source_kinds()` lists built-ins plus
  registered kinds and drives the registry's "unknown source_kind" message.
- `inference.detector.register_detector_factory(model, factory)`:
  `factory(model, device, image_size, models_dir, *, stage: bool)` serves both
  `build_detector` (primary) and the stage executor (`stage=True`); names
  without a factory load `UltralyticsDetector`.

`tests/conftest.py` calls `helpers.registration.register_test_plugins()` once
per session, which registers the `synthetic` scene renderer and looped
`file` source (plus the ground-truth `mock` detector) kept under
`tests/helpers/`. Nothing of that is importable from `nanovision`.
