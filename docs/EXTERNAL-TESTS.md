# External camera test harness

NanoVision is a camera *consumer*: its value is ingesting other people's
cameras. The product ships no camera simulator (the in-process test suite
plugs synthetic fixtures in under `tests/helpers/`, but those never exercise
the real-RTSP ingest path: H.264 demux, RTSP reconnect behaviour,
control-plane failures). The external harness closes that gap with two
third-party Go tools from author
[`0x524a`](https://github.com/0x524a), which live **outside the product
source** and are **never vendored**:

| Tool | What it is | Why this one |
| --- | --- | --- |
| [`camfarm`](https://github.com/0x524a/camfarm) | synthetic camera fleet: real H.264 over RTSP, ONVIF device/media services, WS-Discovery responder, dashboard with deterministic fault injection | the only tool we found that combines a real-RTSP ingest target (the path in-process fixtures cannot cover) with an ONVIF surface **and** reproducible fault injection - every random decision derives from `--seed`, so failures are replayable (`seed=0x2a spec=sha256:...`) |
| [`onvif-go`](https://github.com/0x524a/onvif-go) | independent ONVIF client library + CLIs + a virtual multi-lens camera server (device/media/PTZ/imaging, WS-Security auth) | an ONVIF implementation from a *different* codebase than camfarm's, so probe/auth/PTZ interop with NanoVision is cross-validated against two independent devices; camfarm itself embeds onvif-go's discovery responder, which makes the responder side testable with two clients |

Both are evaluation dependencies only. They are downloaded at test time into
`.external/` (gitignored) and built there; no product code imports them and
nothing under `.external/` is ever committed. CI without network access or Go
skips the whole harness cleanly (exit 0), so the default suite stays green.

## Setup

```bash
scripts/ext_setup.sh    # fetch + build into .external/ (idempotent, offline-safe)
```

Download order: `gh api repos/OWNER/REPO/tarball` (works on networks where
plain `git clone` hangs) -> copy from `/tmp/nv-eval` (air-gapped seed) ->
`git clone`. Builds `.external/bin/{camfarm,onvif-server,discover,
onvif-diagnostics,wsd-probe}`. Any failure prints a loud `SKIP` line plus the
reason and exits 0.

## Usage

```bash
scripts/ext_e2e.sh                                   # full E2E, ~2.5 min, PASS/FAIL matrix
                                                     # report written to /tmp/nv_ext_e2e_report.txt
NV_EXTERNAL_E2E=1 .venv/bin/python -m pytest tests/external -q   # same matrix as pytest
.venv/bin/python -m pytest tests/external -q                     # skips (default, no env var)
```

Topology (fixed ports, chosen to avoid collisions):

| Process | Ports | Notes |
| --- | --- | --- |
| camfarm (3 cams, seed 42) | RTSP 8554, ONVIF 8899, dashboard 8180, WS-Discovery **unicast** 127.0.0.1:37020 | `--discovery unicast:HOST:PORT` because multicast on loopback is unreliable and camfarm refuses multicast with a loopback listen host. cam-1 = fault-cycle camera, cam-2 = second ONVIF adoption, cam-3 = fleet-only camera reserved for the real-detector stability soak (no fault injections ever touch it) |
| onvif-go vcam | 8898 | `-username admin -password admin -profiles 3`; device service at `/onvif/device_service`. Ships **no WS-Discovery responder** (source-verified: `cmd/onvif-server` never imports the discovery package), so it cannot appear in discovery results; its interop is covered by the direct WSSE probe + PTZ cells |
| NanoVision (`nanovision serve`) | 8905 | temp `NV_DATA_DIR`; every adopted camera runs the real detector (`NV_MODEL` = the local `yolo11n.pt`, override `NV_EXTERNAL_YOLO`); cells that need live analysed video skip when torch or the weights are absent |

## Interop matrix

| Our side | Device | Expected | Notes |
| --- | --- | --- | --- |
| raw unicast WS-Discovery probe (harness, our probe XML) | camfarm responder | **PASS** | ProbeMatches for all fleet cameras (`cam-1`..`cam-3`), XAddrs `http://127.0.0.1:8899/onvif/cam-N/device` |
| onvif-go client (`wsd-probe`, its `ProbeAddress` unicast mode) | camfarm responder | **PASS** | second independent client confirms the responder |
| `POST /api/v1/onvif/discover` (mode=unicast + responder target) | camfarm (loopback) | **PASS** | `{"timeout": 4, "mode": "unicast", "targets": ["127.0.0.1:37020"]}` finds every fleet device and **every fleet item carries `"via": "unicast"`** (strict: any untagged fleet item fails the cell); the discovery-reported device endpoints are extracted and drive the adoption flow below. The onvif-go vcam cannot appear here - its server ships no WS-Discovery responder (recorded as an INFO cell, source-verified) |
| `POST /api/v1/onvif/probe` (anonymous + credentialed) | camfarm `onvif/cam-1/device` | **LIMITED** (camfarm defect, not fixable on our side) | our probe honors the nonstandard device-service path (retries the default path once, reports the working endpoint) - the request provably reaches camfarm's SOAP handler. But camfarm writes **SOAP 1.1** response envelopes (`internal/onvif/envelope.go` hardcodes `schemas.xmlsoap.org/soap/envelope/`) while ONVIF mandates SOAP 1.2, so zeep rejects the payload: `XMLSyntaxError: The XML returned by the server does not contain a valid {http://www.w3.org/2003/05/soap-envelope}Envelope`. curl evidence: `POST /onvif/cam-1/device` → `HTTP 200` with `<soap:Envelope xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/">…` (correct ONVIF payload, wrong envelope NS); `POST /onvif/device_service` → `404 page not found`. Same root cause as the onvif-go CLI quirk below - two independent client families reject camfarm's device-service SOAP. The harness asserts this exact error shape (a 404/connection error would fail: that would mean our path handling regressed). Probe → adopt upgrades automatically if camfarm ever speaks SOAP 1.2 |
| onvif-go `onvif-diagnostics` CLI | camfarm ONVIF | **quirk (INFO)** | the same camfarm defect as the row above: camfarm answers SOAP 1.1, onvif-go's client requires SOAP 1.2 - recorded once per client family, not a NanoVision defect |
| `POST /api/v1/onvif/probe` (admin/admin) | onvif-go vcam | **PASS** | ok:true, `Virtual Multi-Lens Camera`, 3 profiles, stream+snapshot URIs, `ptz:true`; WS-Security UsernameToken digest auth works; wrong credentials are rejected (ok:false) |
| adopt cam-1 through **discovery → probe → adopt** | camfarm | **PASS** | the fault-cycle camera is adopted through the full discovery → probe → adopt flow: the unicast discovery item (endpoint `http://127.0.0.1:8899/onvif/cam-1/device`, `via:"unicast"`) anchors the ONVIF block of `POST /api/v1/cameras`, `source_kind=onvif`, stream URI embedded (`rtsp://127.0.0.1:8554/cam-1`) while the camfarm SOAP 1.1 defect blocks probe resolution - the product ingests the embedded URI directly (no auto-reprobe), so the real-RTSP fault checks keep their validated shape. Online within a few seconds; MJPEG 25-44 SOI frames in 5-6 s. Auto-upgrades to probe-resolved URIs when the probe works |
| `GET /cameras/{id}/snapshot.jpg` on the adopted ONVIF camera | NanoVision | **PASS** | HTTP 200, JPEG SOI header, ~41 KB annotated live frame - the snapshot path works end to end on a discovery-adopted real-RTSP camera |
| adopt cam-2 as ONVIF source | camfarm | **PASS** | online + MJPEG flows; ONVIF block anchored on the cam-2 discovery endpoint; until the camfarm SOAP 1.1 defect is fixed the stream URI is embedded by the harness (probe-resolved URI used automatically once the probe works) |
| PTZ on camfarm camera | camfarm | **PASS (envelope)** | camfarm advertises no PTZ service (`SupportPTZ: false`); our API returns `501 unsupported_capability` - exactly the graceful-envelope behaviour required |
| PTZ on vcam camera (`onvif.ptz: true` from probe) | onvif-go vcam | **PASS** | `ContinuousMove` + `Stop` → `{"ok":true}` - a real SOAP round trip through an independent PTZ implementation |
| PTZ preset recall on vcam (`POST /cameras/{id}/ptz/preset {"preset_token": "preset_0_0"}`) | onvif-go vcam | **PASS** | `GotoPreset` of the vcam's stored "Home" preset accepted (`{"ok":true}`) through the product route - the preset path is exercised against a real ONVIF preset store (the vcam validates tokens per profile; an unknown token would come back `502 onvif_error`) |
| fault: `frame_drop` rate 0.1 on cam-1 | camfarm | **PASS** | degradation, not outage: camera stays online, MJPEG keeps flowing, `/system/health` healthy |
| fault: stream-stop (`rtsp_error` 503 on all + `teardown`) on cam-1 | camfarm | **PASS** | camera offline within ~1 s with detail (`failed to open RTSP stream: rtsp://...`), server healthy throughout; clearing faults → online again within 60 s, MJPEG resumes |
| `camera_offline` rule (offline_seconds=5, high) during outage | NanoVision | **PASS** | the pipeline runs a no-frame health tick (~1 s cadence) during outages, so the health event fires while the camera is down |
| events after recovery | NanoVision | **PASS** | events API healthy, rule still armed, the fault cycle's `camera_offline` health events are in the store |
| stability soak: cam-3 with the REAL detector (yolo11n, `NV_DEVICE=auto` → MPS) for ≥ 60 s | NanoVision | **PASS** (when weights present) | cam-3 (fleet-only, never fault-injected) is adopted with `analysis.model=<abs path to yolo11n.pt>`, `target_fps=8`; the harness samples `status.fps_capture` 11×6 s apart (≥ 66 s window) and requires max fps > 0, state `online` at the end and `/system/health` healthy; resolved inference device is recorded as evidence read *after* the soak (e.g. MPS on Apple silicon; capture fps is bounded by `analysis_max_fps`). Time-boxed and skipped as a LIMITED row when `yolo11n.pt` is absent (repo root by default, override `NV_EXTERNAL_YOLO=`) or torch is missing, so the rest of the matrix stays deterministic everywhere |
| other endpoints (light): `GET /packs`, `GET /reid/status`, `POST /events/batch` | NanoVision | **PASS** | 4 builtin capability packs listed; reid status returns 200 JSON with `enabled`; empty batch rejected with `400 validation_failed` envelope |
| teardown | harness | **PASS** | all three processes exit; `pgrep` shows no orphans |

Reproduce with `scripts/ext_e2e.sh`; the matrix is printed and written to
`/tmp/nv_ext_e2e_report.txt` (override with `NV_EXTERNAL_REPORT=`).

## camfarm fault-injection API (findings)

Routes on the dashboard port (8180 here):

- `POST /api/v1/cameras/{id}/faults` - inject one fault, body = FaultSpec
  (`{"kind": ..., ...}`), response = the camera's current fault list.
  Unknown fields are rejected (`DisallowUnknownFields`).
- `DELETE /api/v1/cameras/{id}/faults` - clear **all** faults (204; there is
  no per-kind clear).
- `GET /api/v1/faults` - fault catalogue (11 kinds).
- `GET /api/v1/cameras` / `GET /api/v1/cameras/{id}` - fleet state, including
  `rtspUrl`, `onvifEndpoint`, `username`/`password` (empty = anonymous),
  `stats.FaultCounts` (per-kind Applied/Suppressed - useful to assert that a
  fault actually fired).

Fault kinds: `frame_drop`, `packet_loss`, `keyframe_starvation`, `rtsp_error`,
`teardown`, `sdp_lie`, `jitter`, `burst_delivery`, `pts_dts_mismatch`,
`pts_delayed`, `accept_then_silence`.

Semantics that shape the harness (from camfarm's `docs/faults.md` + source):

- **Frame-path faults** (`frame_drop`, `packet_loss`, `keyframe_starvation`,
  timing kinds) apply to the *running* stream immediately. An omitted `rate`
  means 0 - the fault is installed but never fires (unlike `rtsp_error`,
  whose default rate is 0.2, and `teardown`/`sdp_lie`, whose omitted rate
  means 1). Always set `rate` explicitly.
- **Control-plane faults** (`rtsp_error`, `teardown`, `sdp_lie`) only affect
  requests/sessions that start *after* injection: `teardown` arms on PLAY, so
  an already-playing reader is untouched. To simulate a stream-stop on an
  existing reader, inject the faults and then bounce the camera
  (`PATCH /api/v1/cameras/{id} {"enabled": false}` → `true`), which the
  harness does. Verified via `stats.FaultCounts`: `rtsp_error Applied`
  increments on each reconnect attempt (503 on DESCRIBE).
- `teardown` counts pump frames deterministically (`afterFrames`), but a
  client torn down at frame N may receive up to N-1 more frames.
- `keyframe_starvation` with a high `keepEvery` (> ~15) also breaks dashboard
  and ONVIF snapshots (the 15 s snapshot deadline is exceeded) - avoid
  combining it with snapshot assertions.

## onvif-go vcam verdict

**Usable headless - adopted as the second ONVIF device.** `onvif-server`
boots instantly, serves standard service paths (`/onvif/device_service`,
`/onvif/media_service`, `/onvif/ptz_service`) which match what our zeep-based
client assumes, enforces WS-Security digest auth, and implements PTZ for real.
Two caveats, both documented in the matrix:

- It has **no video**: `GetStreamUri` returns `rtsp://host:8554/streamN` with
  the port **hardcoded** - there is no RTSP server behind it (and 8554 is
  camfarm's port here, so an adopted vcam camera stays offline with a clear
  detail). The vcam is therefore used for discovery-less probe + credentials +
  PTZ interop, not as a video source. Real-RTSP coverage comes from camfarm.
- It has **no WS-Discovery responder**: `cmd/onvif-server` never imports
  onvif-go's discovery package, so the vcam cannot be discovered by NanoVision
  (or anything else). The `via:"unicast"` discovery assertion therefore covers
  the camfarm fleet; the vcam's interop is proven by the direct WSSE probe and
  the PTZ move/stop/preset cells.
- Its snapshot endpoint (`/onvif/snapshot?profile=...`) does serve a JPEG
  colour-bars pattern; unused by the harness today.

The other CLIs: `discover` (multicast scan), `onvif-diagnostics`
(requires non-empty `-username`/`-password`; used against camfarm for the
independent-client cell), plus the tiny `wsd-probe` wrapper built by
`ext_setup.sh` from onvif-go's discovery package in unicast `ProbeAddress`
mode.

## Known limitations of the harness

- **camfarm device-service SOAP**: camfarm writes SOAP 1.1 response envelopes
  while ONVIF mandates SOAP 1.2, so every spec-compliant client family
  (our zeep-based probe **and** onvif-go's client) rejects the payload. Our
  probe's nonstandard-path handling is proven working (the request reaches
  camfarm's handler - the error is zeep parsing its SOAP reply, not a 404),
  so this is a camfarm defect we cannot fix on our side; recorded as LIMITED
  with curl evidence in the matrix. The harness asserts the precise error
  shape and adopts fleet-known stream URIs meanwhile; probe → adopt
  auto-upgrades if camfarm ever speaks SOAP 1.2.
- **Loopback discovery**: camfarm on loopback only answers unicast (multicast
  on loopback is unreliable, and camfarm refuses multicast mode with a
  loopback listen host). Our discovery client has a unicast mode,
  so the harness discovers the fleet with an explicit responder target; the
  raw unicast probes (stdlib socket + onvif-go client) remain as
  responder-side cross-checks.
- The E2E ports are fixed; concurrent runs (or another NanoVision dev server
  on 8905) fail the port pre-flight loudly instead of trampling each other.
- The pytest suite shares the same fixed ports as the shell script, so the
  two should not run simultaneously.
- camfarm control-plane faults are deterministic for a single client only;
  concurrent readers (e.g. snapshot jobs) consume request draws. The harness
  bounces exactly one camera and reads one MJPEG stream at a time; the
  real-detector soak runs on fleet-dedicated cam-3 that no fault injection
  ever touches, so it cannot perturb the fault cycle.
- **Real-detector soak is conditional**: the ≥ 60 s yolo11n stability cell
  only runs when local weights are found (`<repo>/yolo11n.pt` by default,
  override with `NV_EXTERNAL_YOLO=`) and torch is importable; otherwise it is
   recorded as a LIMITED (skipped) row and everything else is unaffected.

## Never vendored

`.external/` is gitignored and populated at test time by
`scripts/ext_setup.sh`. The tools never link into `src/nanovision`, never
appear in `pyproject.toml`, and no product test imports them directly - only
`tests/external/harness.py` spawns their built binaries as subprocesses. If
`.external/` is deleted, the next `ext_setup.sh` run rebuilds it from the
network (or the local seed directory), and everything else in the repo
continues to work without it.
