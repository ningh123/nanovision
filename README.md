# NanoVision

**NanoVision** is a local-first, pure-Python video surveillance and AI analytics
product. One process ingests cameras, runs YOLO detection on the best available
device (CUDA / ROCm / Apple MPS / CPU), evaluates a configurable rule engine,
and serves a live monitoring wall with alarm banners and on-video rule drawing.

No Docker. No Node build. No external media server. No cloud.

```
ONVIF / RTSP cameras ──▶  nanovision serve  ──▶  browser ── Live wall (configurable sidebar)
                              (1 process)            Alerts (active + history)
                              capture · YOLO · rules  Camera workspace · Settings
                              MJPEG hub · REST + WS · SQLite
```

## Highlights

- **Web console (bilingual 中文 / English)** — three-section collapsible icon
  sidebar (Live + Alerts on top, Settings at the bottom). Live is a
  video-first wall of 16:9 tiles; clicking a tile opens the **camera
  workspace** (`#/camera/<id>`) with a collapsible icon rail for Alerts,
  Rules & Zones, Find and Settings, plus Live / NVR Playback mode.
- **Live wall** — grid of annotated MJPEG tiles (detections, tracks, zones,
  stage-label chips, ALARM state drawn server-side); 1/4/9/16/auto layouts;
  minimal per-tile toolbar (rules, zones overlay, snapshot, PTZ, fullscreen).
- **In-tile alarms** — open alerts render as inset flashing severity bands on
  the affected camera's tile (at most two per tile plus a "N more" popover)
  with a severity glow and hover 确认/误报 actions, pushed over WebSocket
  (never polled). Auto-resolve rules clear their own bands when the condition
  ends (`resolve_mode: auto` → events end in the terminal `resolved` state);
  manual rules stay until acknowledged; sustained events escalate through a
  per-rule severity ladder.
- **Alerts** — `#/alerts` merges the active alarm workbench (open/acked across
  all cameras, WS-reconciled, severity-sorted, stale-ack highlight, per-row +
  bulk ack/resolve/close, ack-all/resolve-auto actions) with the full event
  history (filters, 24 h stats, pagination, CSV/JSONL export, evidence
  snapshot + clip playback). Event detail links to the camera workspace,
  NVR playback at that time, and Find-similar.
- **Rules as a plugin architecture** — 17 rule families behind a family
  registry (9 classic + presence, zone_count, counting, object_left,
  object_removed, no_parking, label_rule, hotspot), 18 templates, schedules,
  cooldowns, merge windows, per-rule actions (banner/webhook/snapshot/log);
  validation is generated from the registry, and the same specs power the
  param-driven rule form (`GET /rule/families`) — thresholds like
  `dwell_seconds` or `require_labels` are editable in the UI, rules can be
  created directly from templates without drawing, and metric-only families
  are framed as metrics, not alarms. Per-camera rule management lives in the
  camera workspace Rules & Zones panel; Settings → Rules & Templates keeps
  the global overview, template gallery and capability packs.
- **Metrics** — metric-only families (`zone_count`, `counting`, `hotspot`)
  never alarm; they emit gauges and counters stored in SQLite with per-minute
  rollups, pushed over WS and queryable via `/api/v1/metrics/*`.
- **Capability packs** — installable bundles of model stages + rule templates
  (`ppe`, `smoking`, `parking`, `footfall` built in; drop your own into
  `NV_PLUGIN_DIR`); Settings → Rules & Templates browses them with dry-run
  plans before one apply call configures cameras and creates rules
  idempotently.
- **Multi-stage inference** — up to 3 secondary detectors per camera
  (full-frame or per-person crops) attach labels to tracks; a worker pool
  (`NV_ANALYSIS_WORKERS`) parallelizes cameras on one GPU safely.
- **Find (ReID)** — person appearance embeddings (colorhist always on;
  OSNet x0.25 when weights are downloaded), opened contextually from the
  camera workspace Find panel (scoped to that camera, or all cameras) or from
  an event detail's "Find similar" action, by query image or picture-in-picture
  crop (crop mode bypasses detection, so it also works when no detector model
  can be loaded).
- **On-video rule drawing** — inside the camera workspace Rules & Zones
  panel: draw polygons, rectangles, directional lines, or points right on the
  camera snapshot, manage that camera's rule list/params on the same screen.
- **ONVIF + ONVIF NVR playback** — WS-Discovery (multicast + unicast
  targets), device probe (profiles/stream/snapshot), per-camera re-probe from
  the UI, PTZ (move/stop/presets) driven by an on-tile PTZ pad. Optional
  per-camera NVR playback source uses ONVIF Profile G (Search + Replay) with
  vendor adapters (generic/hikvision/dahua/axis/uniview) and an in-app MJPEG
  relay — long-term video stays on an external NVR (no continuous recording
  in NanoVision). External camfarm/onvif-go interop is exercised by
  `scripts/ext_e2e.sh`.
- **GPU acceleration** — auto-resolves CUDA → ROCm → MPS → CPU
  (`NV_DEVICE` overrides); `doctor` reports what it found.
- **Evidence & events** — every event stores an annotated snapshot plus an
  automatic **video clip** (pre-event ring buffer + post-event seconds,
  H.264-in-MP4 with MJPEG/AVI fallback) playable right in the event dialog;
  events are queryable, acknowledged, closed/resolved (single + batch),
  and exportable as CSV/JSONL via `GET /api/v1/events/export`.
- **Storage & data cleanup** — runtime cleanup rules (per-type keep days and
  size caps, global data-files cap, sweep interval; defaults: events 30 days,
  ReID 7 days, metrics 7 days, logs 14 days, caps unlimited) persisted under
  `storage_rules_v1` and enforced by a background retention worker that wakes
  on rule changes. Manual `POST /storage/cleanup` supports dry-run preview,
  events/ReID/metrics/logs/orphans targets, per-camera scope and SQLite
  `VACUUM`; `POST /storage/sweep` applies saved rules now. `GET
  /storage/usage` reports bytes/counts/oldest timestamps, per camera too.
  Camera delete supports `?purge_data=1|true` cascade (rules, events +
  evidence/clips, ReID tracks + crops, metrics, NVR config), and
  `DELETE /reid/searches` removes saved searches with their query crops.
  **No continuous recording**: short event clips (pre/post ring buffer)
  remain, long-term video lives on an external NVR (ONVIF Profile G). The
  `recording_segments` table in the schema is dormant.
- **Single binary feel** — `pip install -e .` then `nanovision serve`.
  Settings (`#/settings`) contains Cameras (add/edit/delete with cascade
  cleanup), Rules & Templates (+ capability packs), Storage & Data,
  System & Health, and Preferences & Access (language, alarm prefs, API
  token).

## Quick start

```bash
# 1) Environment (Python 3.11–3.13)
uv venv --python 3.12 .venv
uv pip install -p .venv/bin/python -e ".[dev]"

# 2) Run the server
.venv/bin/nanovision serve            # serves http://127.0.0.1:8000

# 3) Add a camera in the UI
#   Settings → Cameras → Add camera → ONVIF Discovery → Scan network
#   (or the RTSP tab for a manual rtsp:// URL)
```

The live wall opens at `http://127.0.0.1:8000`. Cameras are added under
Settings → Cameras (ONVIF discovery or an RTSP URL); rules come from the
camera workspace's Rules & Zones panel or from templates. Alarms appear as
flashing bands on the affected tiles and on the Alerts page. Click any tile
to enter that camera's workspace (rules, metrics, Find, events, settings,
NVR playback).

### CLI

```
nanovision serve [--host H] [--port P]              # run the server
nanovision doctor                                  # environment report
nanovision discover [--timeout 3]                  # ONVIF WS-Discovery scan
nanovision version
python -m nanovision.reid.download                 # fetch OSNet ReID weights (optional)
```

### Real cameras

- **ONVIF**: UI → Settings → Cameras → Add camera → ONVIF Discovery → Scan
  network (or type the endpoint manually) → Probe → pick and confirm a media
  profile (`H264` / `H265` shown per profile) → Add camera. Adopted cameras
  can switch profile later from the edit dialog; the selected profile's
  stream URI is resolved and stored.
- **RTSP**: Settings → Cameras → Add camera → RTSP / manual →
  `rtsp://user:pass@camera/...` → Test (reports codec · resolution · fps) →
  Add camera. H.264 and H.265 sources are both decoded; the URL stays
  editable from the camera edit dialog (transport: `NV_RTSP_TRANSPORT`,
  `tcp` default).
- **NVR playback (ONVIF Profile G)**: per camera, open its workspace →
  Settings → NVR playback source (leave endpoint empty to reuse the camera's
  ONVIF endpoint, or point at an external NVR). Probe detects Search/Replay
  capabilities; the video area's NVR Playback mode shows recorded ranges and
  streams replay through the server relay. Vendor adapters cover
  generic/hikvision/dahua/axis/uniview.
- Optional bearer auth for the API/UI: set `NV_API_TOKEN`.

## Configuration (environment)

| Variable | Default | Meaning |
| --- | --- | --- |
| `NV_DATA_DIR` | `./data` | state directory (db, snapshots, logs, models) |
| `NV_HOST` / `NV_PORT` | `127.0.0.1:8000` | bind address |
| `NV_DEVICE` | `auto` | `auto`/`cpu`/`cuda`/`mps`/`rocm` |
| `NV_MODEL` | `yolo11n.pt` | Ultralytics weights (name or path) |
| `NV_IMAGE_SIZE` | `640` | inference input size |
| `NV_CONFIDENCE` | `0.35` | default detector confidence |
| `NV_API_TOKEN` | unset | require `Authorization: Bearer <token>` on the API |
| `NV_MAX_CAMERAS` | `64` | camera limit |
| `NV_ANALYSIS_MAX_FPS` | `15` | global per-camera analysis cap |
| `NV_ANALYSIS_WORKERS` | `1` | analysis worker threads (1–8; device forward lock on MPS/CUDA) |
| `NV_METRICS_MAX_RATE` | `20` | max metric writes per camera/key-second |
| `NV_REID_ENABLED` | `auto` | ReID on/off (`auto`/`1`/`0`) |
| `NV_REID_MAX_TRACKS` | `50000` | LRU cap of embedded tracks |
| `NV_REID_EMBEDDER` | `auto` | `auto`/`osnet`/`colorhist` |
| `NV_RTSP_TRANSPORT` | `tcp` | OpenCV RTSP transport (`tcp`/`udp`, process-global) |
| `NV_PLUGIN_DIR` | unset | extra capability-pack directory |
| `NV_CLIP_RING_SECONDS` | `12` | pre-event frame ring kept per camera for clips |
| `NV_CLIP_POST_SECONDS` | `5` | seconds recorded after an event fires |
| `NV_CLIP_WIDTH` | `640` | clip pixel width |
| `NV_LOG_LEVEL` | `INFO` | log level |

Storage/retention rules are runtime settings (not environment variables):
read/update them with `GET/PUT /api/v1/storage/rules`; see `docs/API.md`.

## Tests

```bash
.venv/bin/python -m pytest -q        # unit + api + contract + integration + external
scripts/smoke.sh                     # tests + import sanity + CLI
scripts/ext_e2e.sh                   # external interop: camfarm + onvif-go (opt-in)
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — process/threading model, data flow
- [docs/SPEC.md](docs/SPEC.md) — normative contract: modules, REST API, WS protocol, config
- [docs/API.md](docs/API.md) — REST + WebSocket reference with examples
- [docs/RULES.md](docs/RULES.md) — rule families, metrics, capability packs, pack authoring
- [docs/UI.md](docs/UI.md) — the web console (shell, routes, pages, client storage)
- [docs/ONVIF.md](docs/ONVIF.md) — ONVIF support + Profile G NVR playback
- [docs/EXTERNAL-TESTS.md](docs/EXTERNAL-TESTS.md) — external camera interop harness (camfarm, onvif-go)

## Status

Under active development. Working: capture (ONVIF + RTSP;
camfarm/onvif-go interop E2E), detection (Ultralytics, multi-stage), tracking,
rule engine (17 families, registry-driven,
resolve modes + escalation, actions), metrics subsystem, capability packs
(Settings → Rules & Templates), events (auto-resolve, single + batch ops,
snapshot/clip evidence, runtime storage retention/cleanup, CSV/JSONL export),
ReID search (image + crop + saved-search cleanup), storage usage/rules/cleanup/
sweep, camera data-delete cascade, Alerts (active workbench + history), MJPEG
wall with in-tile alert bands,
camera-workspace rule drawing, param-driven rule forms, ONVIF
discovery/probe/re-probe/PTZ pad + Profile G NVR playback relay, Settings
(cameras/rules/templates/storage/system/prefs), bilingual zh/en UI,
REST/WS API, web console. There is no continuous recording (long-term video
is an external NVR; the `recording_segments` table is dormant) and no
built-in demo or synthetic cameras — the test suite plugs its own fixtures
in under `tests/helpers/` through the source-kind and detector-factory
seams. The contract test suite pins the API to the docs.
