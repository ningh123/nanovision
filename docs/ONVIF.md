# ONVIF Support

NanoVision speaks ONVIF for camera onboarding: discovery, probing, stream and
snapshot URI resolution, and PTZ control. It is a Profile S/T *client*
(consumer) and also a Profile G client for NVR recording search and replay —
NanoVision ingests cameras and long-term video stored on an external NVR; it
does not expose itself as an ONVIF device and does not record continuous
video.

## What is supported

| Feature | Transport | Notes |
| --- | --- | --- |
| Discovery | WS-Discovery (UDP multicast 239.255.255.250:3702) | pure-stdlib implementation; sends a Probe for `NetworkVideoTransmitter` and collects ProbeMatches for the timeout window |
| Device probe | SOAP over HTTP (device service) | `GetDeviceInformation`, `GetCapabilities`, `GetProfiles` |
| Stream URI | SOAP (media service) | `GetStreamUri` per profile; the URI is adopted as the camera source |
| Snapshot URI | SOAP (media service) | `GetSnapshotUri`; used by the snapshot endpoint when the stream is offline |
| PTZ | SOAP (PTZ service) | `ContinuousMove`, `Stop`, `GotoPreset` (exposed only when the device advertises a PTZ service) |
| Service discovery | SOAP (device service) | `GetServices` (primary) with a `GetCapabilities` Extension fallback; detects the Search and Replay service XAddrs for Profile G |
| Recording search (Profile G) | SOAP (search service) | `FindRecordings` → `GetRecordingSearchResults` polling → `GetRecordingInformation` / `GetRecordingSummary`; `EndSearch` is best-effort cleanup |
| Replay (Profile G) | SOAP (replay service) + RTSP/HTTP stream | `GetReplayUri` resolved per recording token; the replay stream is decoded server-side with PyAV and relayed to the browser as MJPEG |

Credentials: HTTP digest/basic auth handled by the SOAP stack; for RTSP the
username/password are embedded into the stream URI automatically when the
device returns a URI without credentials.

## Testing ONVIF without hardware

The product itself ships no camera simulator. Interop is exercised by the
opt-in external harness (`scripts/ext_e2e.sh` and `tests/external/`) against
two independent implementations — camfarm (RTSP + ONVIF device/media +
WS-Discovery) and the onvif-go virtual camera (device/media/PTZ with
WS-Security) — covering discovery → probe → adopt, live MJPEG, PTZ and fault
cycles. See [EXTERNAL-TESTS.md](EXTERNAL-TESTS.md) for the matrix and the
setup steps. From the CLI, `.venv/bin/python -m nanovision discover` scans
the network for real devices.

## REST endpoints

- `POST /api/v1/onvif/discover`
  `{"timeout": 4, "mode?": "multicast"|"unicast"|"both", "targets?": ["host:port", …]}` →
  `{"items": [{"address", "xaddrs", "scopes", "endpoint", "via"}]}`.
  `targets` (max 16) probes those endpoints directly instead of (with
  `unicast`) or in addition to (`both`) multicast; `via` reports which leg a
  device answered. Invalid `mode`/`targets` → 400 envelope.
- `POST /api/v1/onvif/probe` `{"endpoint", "username?", "password?", "profile_token?"}` →
  `{"ok", "device_info", "profiles", "profile_token", "snapshot_uri",
  "stream_uri", "ptz", "endpoint"}`. `profiles` items carry
  `{token, name, width, height, encoder}` (`encoder` includes `H264` and
  `H265`). `profile_token` selects the profile whose stream/snapshot URIs are
  resolved (default: first profile; an unknown token falls back to the first
  and the result's `profile_token` reports what was used). A nonstandard
  device-service path in `endpoint` is honored; if the custom path does not
  answer, the probe retries `/onvif/device_service` and `endpoint` reports the
  URL that actually worked.
- `POST /api/v1/cameras/{id}/probe` (optional body `{"profile_token?"}`;
  `GET` alias uses the stored token) → re-probes an adopted ONVIF camera with
  its stored credentials, refreshes the `onvif` block (device info incl.
  profiles, stream/snapshot URIs, active profile token, PTZ flag, working
  endpoint) and returns the updated public camera dict (`400 not_onvif`,
  `404`, `502 onvif_probe_failed`). Passing `profile_token` switches the
  camera to that profile (e.g. H.265 main → H.264 sub stream); the resolved
  `stream_uri` is stored and `source_url` follows it, so capture restarts on
  the newly selected profile.
- `GET /api/v1/cameras/{id}/onvif/profiles` → cached profiles from the last
  probe: `{"items": [{token, name, width, height, encoder}], "total",
  "profile_token", "encoder"}` (`400 not_onvif`, `404`).
- Manual add: the Cameras → Add camera → **RTSP / manual** tab accepts any
  `rtsp://user:pass@host:554/...` URL directly (test + add; the URL can be
  edited later on the camera edit dialog). H.264 and H.265 RTSP sources are
  decoded by the FFmpeg backend; `POST /cameras/test` reports the detected
  codec in `detail.codec`.
- `POST /api/v1/cameras/{id}/ptz/move` `{"pan_speed", "tilt_speed", "zoom_speed"}`
  (speeds −1…1) · `.../ptz/stop` · `.../ptz/preset` `{"preset_token"}`

## ONVIF Profile G / NVR playback

Long-term video is stored on an external NVR (NanoVision itself keeps only
short event clips). Per-camera NVR playback is configured through the
`/api/v1/cameras/{id}/nvr` endpoints and served by a server-side Profile G
relay: search recording ranges, resolve a replay URI, decode with PyAV and
stream MJPEG to the browser.

### Configuration storage and inheritance

Configuration is stored as JSON in the existing SQLite `settings` table under
key `nvr:<camera_id>` (no schema migration; the camera-delete cascade removes
that key). Fields:

```json
{
  "enabled": false,
  "endpoint": "",
  "username": "",
  "password": "",
  "vendor": "auto",
  "channel": "",
  "recording_token": null,
  "transport": "tcp",
  "last_probe": null
}
```

- **Endpoint inheritance**: when `endpoint` is empty and the camera itself is
  an ONVIF camera (`camera.onvif` set), the camera's ONVIF device-service
  endpoint is reused. The camera's username/password are inherited when the
  NVR username is blank (or equals the camera username) and the NVR password
  is blank; setting an explicit NVR endpoint never inherits camera
  credentials.
- **Password handling**: `PUT` omits `password` → keep the stored password;
  `password: ""` → clear it. Passwords are stored for the device connection
  but are never returned by any endpoint (`has_password` reports presence).
  GET/PUT responses never include credentials.
- `configured` is true when `enabled` is true or an explicit `endpoint` or
  `recording_token` is set; `inherits_camera_onvif` is true when `endpoint` is
  empty and the camera has ONVIF config.
- `last_probe` caches the most recent probe result. Changing the endpoint,
  username or password clears it; changing `enabled`/`vendor`/`channel`/
  `recording_token`/`transport` keeps it.
- `vendor` selects the adapter preset: `auto|generic|hikvision|dahua|axis|uniview`.
  `auto` uses the vendor detected from the device manufacturer/model during
  probing, falling back to `generic`.
- `transport` (`tcp|udp`) is the RTSP transport used by the PyAV replay
  decoder.
- `recording_token` is an optional default recording token (a Profile G
  recording identifier / NVR channel hint) used when a playback request does
  not pass one; otherwise the relay resolves a recording covering the
  requested `start` time.

### REST API

All NVR routes live under `/api/v1/cameras/{id}/nvr` and use the standard
JSON error envelope `{"error": {"code", "message", "details"}}`. The router
shares the global bearer/`?token=` auth (important for `<img>` playback URLs).

- `GET /api/v1/cameras/{id}/nvr` → 200:

  ```json
  {"configured": false, "enabled": false, "endpoint": "", "username": "",
   "has_password": false, "vendor": "auto", "channel": "",
   "recording_token": null, "transport": "tcp",
   "inherits_camera_onvif": true, "supported": null, "device_info": {},
   "vendor_detected": null, "capabilities": {"search": false, "replay": false},
   "probe_error": null}
  ```

  `supported`/`device_info`/`vendor_detected`/`capabilities`/`probe_error`
  come from the cached `last_probe` (null/defaults before the first probe).

- `PUT /api/v1/cameras/{id}/nvr` — partial update of any subset of
  `{enabled, endpoint, username, password, vendor, channel, recording_token,
  transport}`; returns the GET shape. `endpoint` must be an `http(s)` URL
  without embedded credentials or `""`; `vendor` and `transport` are
  whitelist-validated. Unknown fields/types → `400 validation_failed`.
- `DELETE /api/v1/cameras/{id}/nvr` → 204 clears the stored config
  (idempotent).
- `POST /api/v1/cameras/{id}/nvr/probe` — optional body overrides
  `{endpoint?, username?, password?, vendor?, channel?, recording_token?}`
  merged over the saved/inherited config (not persisted). Discovers SOAP
  services, detects Search/Replay capabilities and vendor, attempts a
  recording search summary, caches `last_probe` and returns **always 200**
  for an existing camera:

  ```json
  {"ok": true, "error": "", "endpoint_used": "...", "device_info": {...},
   "vendor": "generic", "vendor_detected": null,
   "capabilities": {"search": true, "replay": true}, "supported": true,
   "recording_token": "rec_1", "recordings_info": {
     "available": true, "count": 1, "recording_token": "rec_1",
     "source_id": "...", "name": "...", "earliest": "RFC3339",
     "latest": "RFC3339", "status": "Recording"}}
  ```

  Device/network failures return `ok: false, error: "..."` (never 5xx).
  `vendor` is the effective adapter (configured vendor or, for `auto`, the
  detected vendor or `generic`); `vendor_detected` is the raw detection or
  null. Unknown camera → `404 not_found`. If the saved config has no endpoint
  and the camera is not ONVIF, the probe returns `ok: false`.

- `GET /api/v1/cameras/{id}/nvr/recordings?from=&to=&limit=` — `from`/`to`
  accept RFC 3339 or unix seconds (default: last 24 hours); `limit` is
  1..200 (default 100). Requires configured NVR config; probes lazily if no
  successful cached probe exists. Response:

  ```json
  {"items": [{"recording_token": "...", "source_id": "...", "name": "...",
              "start_ts": "2026-12-15T00:00:00.000Z",
              "end_ts": "2026-12-15T01:00:00.000Z",
              "duration_seconds": 3600.0}],
   "total": 1, "from": "RFC3339", "to": "RFC3339", "supported": true}
  ```

  Recording ranges are filtered client-side by overlap with `[from, to]`
  because Profile G `FindRecordings` is not time-windowed in practice.
  Errors: `400 nvr_not_configured`/`400 validation_failed`, `404 not_found`,
  `501 unsupported_capability` (no search service), `502 onvif_error`.

- `GET /api/v1/cameras/{id}/nvr/playback.mjpeg?start=<unix>&duration=<5..3600>&recording_token=<optional>`
  — requires `start` (unix seconds; RFC 3339 also accepted); `duration`
  defaults to 120 s and must be 5..3600; optional `recording_token` overrides
  the configured token. On success returns a
  `multipart/x-mixed-replace; boundary=frame` MJPEG stream with the exact
  part framing used by the live stream
  (`--frame\r\nContent-Type: image/jpeg\r\nContent-Length: N\r\n\r\n<jpeg>\r\n`).
  When no token is supplied the relay resolves a recording covering `start`
  via Profile G search. Errors before streaming are JSON envelopes:
  `400 validation_failed` / `400 nvr_not_configured`, `404 not_found` (no
  recording covers `start`), `501 unsupported_capability` (missing replay,
  or missing search when no token was provided), `502 onvif_error`,
  `503 dependency_unavailable` (PyAV/OpenCV unavailable).

### Vendor adapters

`src/nanovision/cameras/nvr_adapters.py` provides a registry of vendor
presets. Each adapter exposes `detect(device_info)` (manufacturer/model match)
and `prepare_replay_uri(uri, start_ts, end_ts, cfg)` (best-effort replay URI
tweaks). `vendor: "auto"` picks the detected vendor or falls back to
`generic`; unknown configured values also fall back to `generic`; adapter
failures never break playback (the original URI is used).

| Vendor | Detection | Replay URI behaviour |
| --- | --- | --- |
| `generic` | default | `GetReplayUri` result unchanged; PyAV seeks when the stream supports it |
| `hikvision` | manufacturer contains `hikvision` or model prefix `ds-`/`ids-` | appends `starttime`/`endtime` as compact UTC `YYYYMMDDTHHMMSSZ` (e.g. `Streaming/tracks` playback URLs); existing query params preserved |
| `dahua` | manufacturer contains `dahua`/`alhua` or model prefix `dh-` | appends `starttime`/`endtime` as `YYYY-MM-DD HH:MM:SS` (URL-encoded), matching Dahua playback CGI/RTSP conventions |
| `axis` | manufacturer/model contains `axis` | preset for detection/hints; replay URI unchanged (safe generic fallback) |
| `uniview` | manufacturer contains `uniview`/`unv` | preset for detection/hints; replay URI unchanged (safe generic fallback) |

Adapters also expose optional `recording_token_hint(cfg)` and
`source_hint(cfg)` helpers for channel/recording-token hints. Credentials are
embedded into the replay URI by the client before adapters run.

### Playback relay internals

`src/nanovision/media/nvr_playback.py` implements the server-side relay:

1. Resolve the recording token (unless provided) with a cover lookup and call
   `GetReplayUri` via the Profile G replay service.
2. Apply the vendor adapter transformation to the URI.
3. Open the URI with PyAV (`import av` lazily inside the request; missing
   PyAV → `NvrDependencyError` → API 503 `dependency_unavailable`). RTSP
   URIs get `rtsp_transport=tcp|udp` from the config; open/read timeouts are
   bounded.
4. Attempt to seek toward `start - recording_start` when the container format
   supports seeking (formats flagged `AVFMT_NOTIMESTAMPS`, such as MJPEG over
   HTTP, are skipped because seeking them can block; RTSP seek failures
   reopen at the stream head).
5. A dedicated worker thread owns the container and decodes video frames,
   converting to JPEG with bounded width (1280), quality (75) and frame rate
   (12 fps) and an optional timestamp overlay (`YYYY-MM-DD HH:MM:SS`). The
   first frame is prefetched before the HTTP response starts, so open/decode
   failures return normal JSON error envelopes.
6. The async MJPEG generator drains a small bounded queue; streaming stops at
   the wall-clock `duration` limit, when the recording ends, or when the
   browser disconnects/cancels the request. `finally` cleanup stops the
   worker and releases the PyAV container.

Audio is ignored; replay is video-only MJPEG. There are no playback speed
controls (playback is throttled to the relay frame rate).

### Limitations

- Profile G recording search is mapped to `[EarliestRecording,
  LatestRecording]`/track ranges; devices that require vendor-specific
  `SearchScope` filters or pagination beyond the client's bounded polling
  (10 rounds, 200 results) may return partial ranges. Overlap filtering is
  applied by NanoVision after listing recordings.
- Capability probing attempts to create the Search and Replay SOAP service
  clients; a device that advertises the service but fails the WSDL/binding
  setup reports that capability unsupported.
- Replay seeking depends on the device/RTSP server honoring Range/seek;
  otherwise playback starts at the stream head (or at the timestamp params
  added by the vendor adapter). The negotiated recording offset is based on
  the recording's reported start time.
- Vendor presets only tweak replay URI query params; cameras whose HTTP/RTSP
  replay API needs authentication headers, custom paths, or protocol-specific
  handshakes beyond `GetReplayUri` + credentials in the URI may not play.
- Replay is relayed through one worker thread and JPEG re-encoding per
  client; each concurrent viewer opens its own device replay session. Audio
  tracks are not relayed.
- NVR credentials are stored in the local SQLite settings table (same trust
  model as camera ONVIF credentials) and are never returned by the API.

Notes and limits:

- Discovery uses UDP multicast on the LAN; on macOS the OS may prompt for
  local-network permission, and some Wi-Fi networks (and most camfarm/CI
  loopback setups) block multicast — pass `mode: "unicast"` with explicit
  `targets`, or use the manual endpoint form (`POST /onvif/probe` with the
  device service URL) in that case.
- Media is pulled from the resolved stream URI using the configured RTSP
  transport (see below). H.264/H.265 RTSP is decoded by the FFmpeg backend
  bundled with OpenCV; MJPEG-over-HTTP URIs also work.
- ONVIF event subscription (PullPoint) is out of scope for v1; video-health
  rules (`camera_offline`) cover loss-of-signal alerting.

## RTSP transport (`NV_RTSP_TRANSPORT`)

`NV_RTSP_TRANSPORT` (`tcp` default, `udp` alternative) selects the RTSP
transport used for every RTSP capture. It is applied through the
`OPENCV_FFMPEG_CAPTURE_OPTIONS` environment variable, which OpenCV/FFmpeg
reads **once per process, when the first capture opens** — so the setting is
process-global: all cameras share one transport, and a per-camera override is
not possible with the OpenCV backend. TCP is recommended (packet loss on UDP
shows up as artifacting); set `udp` before starting the server for cameras/
networks that require it. A source requesting a different transport after the
first capture opened logs a one-time warning and keeps the effective
(process-wide) transport.
