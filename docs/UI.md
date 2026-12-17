# NanoVision Web UI

The UI is a static single-page app (vanilla ES modules, no build step) served by
the NanoVision server itself. Open `http://127.0.0.1:8000/` after
`nanovision serve`.

Everything is served from `/static/` (`web/index.html`, `web/css/*`,
`web/js/*`). The shell, Live page and shared toolkit are owned by the
foundation layer; camera workspace, Alerts and Settings are page modules
statically imported by `main.js` and mounted by the router. Static imports
keep route changes free of network fetches (and avoid Chrome's 6 HTTP/1.1
connections-per-origin cap starving `import()` behind live streams).

## App shell

- **Left sidebar** — split top/bottom:
  - top: **Live** (`#/live`) and **Alerts** (`#/alerts`, badge = currently
    open events from `state.openEvents`);
  - bottom: **Settings** (`#/settings`) and the collapse toggle.
  - Collapsing switches the sidebar to an icon rail. The state is persisted in
    `localStorage["nv_sidebar"]` (`"collapsed"` / `"expanded"`); the
    `body.nav-collapsed` class carries the layout switch.
- **Topbar** — page title, language switcher (`auto` / `中文` / `English`,
  persisted in `localStorage["nv_lang"]` via `i18n.setLocale`), system status
  chip (polled from `GET /api/v1/system/info` every 10 s), alarm-sound toggle,
  WebSocket reconnect button (visible while live updates are down) and
  connection dot.
- **WebSocket** — `ws.js` connects to `/api/v1/ws`, subscribes to
  `events, cameras, detections, metrics`, and reconnects with exponential
  backoff. The shell handles `hello`, `event.created`, `event.updated` and
  `camera.status`; high/critical `event.created` messages toast and beep when
  alarm sound is on. `event.updated` is forwarded to
  `components/banner.js#notifyEventState` so persistent alarm strips learn the
  final state even after the event leaves the open map.
- **Boot** — `boot.js` fetches `/cameras` + `/rules` and records
  `booting`/`booted`/`bootError` in `state`. The Live page renders boot, error
  and zero-camera cards from that state; the error card's Retry re-runs the
  same bootstrap without a reload.
- **Locale changes** — `i18n.setLocale` updates `<html lang>` and dispatches
  `nv:locale-changed` (also available through `onLocaleChange`). `main.js`
  updates the shell labels and re-renders the current route (destroy + render)
  so every page picks up the new locale.

## Routes

| Route | Page module | Notes |
| --- | --- | --- |
| `#/live` | `pages/live.js` | default route |
| `#/alerts` | `pages/alerts.js` | `?tab=active\|history` (default `active`), filters `camera,severity,state,q,since,until` |
| `#/camera/<camera_id>` | `pages/camera.js` | query: `panel=alerts\|rules\|find\|settings` (default `alerts`, panel starts expanded), `mode=live\|nvr`, `ts=<unix>`, `event=<event_id>`, `draw=1`, `template=<template_id>` |
| `#/settings` | `pages/settings.js` | `?tab=cameras\|rules\|storage\|system\|prefs` (default `cameras`) |

Legacy hash redirects (implemented in `main.js`, preserving query params via
`history.replaceState`):

- `#/cameras` → `#/settings?tab=cameras`
- `#/rules` → `#/settings?tab=rules` (preserves `new` / `template`)
- `#/packs` → `#/settings?tab=rules&packs=1`
- `#/dashboard` → `#/live`
- `#/playback?camera=<id>` → `#/camera/<id>?mode=nvr`; without `camera` → `#/live`
- `#/find?camera=<id>` → `#/camera/<id>?panel=find`; without `camera` → `#/live`
- `#/events?...` → `#/alerts?tab=history&...`
- `#/alarms?...` → `#/alerts?tab=active&...`
- Unknown routes → `#/live`.

### Page module contract

Page modules export:

- `title` — display name fallback (the shell localizes titles from route meta),
- `render(container, params)` — mounts the page; `params` is a
  `URLSearchParams` of the query string (the camera page parses
  `<camera_id>` from `location.hash` itself),
- optional `onRouteParams(params)` — called when the hash changes while the
  same page stays mounted (same camera id for the camera route; same route for
  alerts/settings/live),
- optional `destroy()` — releases subscriptions, timers and DOM.

`main.js` statically imports `pages/live.js`, `pages/alerts.js`,
`pages/settings.js` and `pages/camera.js` and pre-populates the router's module
cache before boot, so switching routes never fetches JavaScript while tile
streams are active. If a module has an invalid shape, the router renders a
localized "unavailable" empty state with a "Back to Live" link and keeps the
app usable. Changing the camera id destroys and re-renders the camera page;
changing only query params on the same camera calls `onRouteParams`.

## Shared toolkit

### `ui.js`

DOM helper `el()`, inline SVG `icon()` (includes `globe`, `sliders`,
`database`, `film`, `tag`, `key`, `clock`, `download`, `languages`, `storage`,
`chart`, `list`, `chevron-down`, `chevron-right`, `external`, `more`), toasts,
`confirmDialog`, `downloadBlob`, `debounce`, severity/status helpers and
locale-aware formatters (`parseTs`, `tsString`, `formatTime`,
`formatDateTime`, `formatTimeEl`, `relativeTime`, `relativeTimeEl`,
`fmtNum`, `humanBytes`, `humanDuration`). Formatting uses
`Intl.DateTimeFormat` / `Intl.NumberFormat` with the effective locale and
translates relative-time strings, severity/state/status labels, metric labels
  and byte units through `i18n.js`.

### i18n (`i18n.js` + `locales/`)

- Flat dictionaries in `web/js/locales/{en,zh}/<namespace>.js`, merged by
  `i18n.js`: `common.js` (nav/topbar/shared labels, severity, states,
  camera statuses, family names, metric labels), `live.js` (Live wall,
  tiles, PTZ, alarms), `camera.js` (camera workspace), `alerts.js` /
  `settings.js` (Alerts/Settings).
- Exports: `t(key, vars?)`, `setLocale(pref)`, `getLocale()`,
  `getLocalePref()`, `resolveLocale()`, `onLocaleChange(fn)`,
  `applyDocumentLang()`, `hasKey(key)`.
- Preference `auto` follows `navigator.languages`; explicit `zh` / `en` wins.
  Keys fall back to English, then to the key itself. Shared aliases
  (`severity.*`, `state.*`, `status.*`, `family.*`, `metric.*`) are included
  in `common.js` alongside `common.*` keys.
- Server-driven values map well-known ids (rule family ids, severities, event
  states, camera statuses, metric keys) through tables with fallback to the
  server text. API errors show the server message unless a known error code is
  translated.

## Live wall (`#/live`)

Video-first wall: the route is a single tile grid below a slim toolbar — no
right sidebar, alarm rail, tile footer or Customize drawer. System + storage
overview is the topbar system hover card (`main.js`); per-camera metrics
await a plugin-provided panel.

### Toolbar

- layout select (`auto` / 1×1 / 2×2 / 3×3 / 4×4; persisted in
  `state.wallLayout` / `localStorage["nv_wall_layout"]`). Tiles are fixed
  **16:9** sizes computed to fit the available area and anchored to the
  **top-left** of the wall (`justify-content: start; align-content: start`) —
  never stretched to fill the wall and never floated vertically in the
  middle when there are only a few cameras; `auto` uses a square-ish gallery
  by count (2 cameras side by side, 3–4 in 2×2, 5–9 in 3×3, ...) and
  collapses columns on narrow viewports;
- pause/resume streams (`p`, freezes last decoded frames);
- camera filter (name/location/tags/id, debounced 180 ms);
- visible/enabled camera count.

### Tiles (`components/tile.js`)

Each enabled tile opens its own WebSocket to
`/api/v1/cameras/{id}/stream.ws?overlay=1|0&token=…` and receives one binary
JPEG frame per message (the server streams the same annotated frames as the
MJPEG endpoint). Frames are wrapped in short-lived `Blob` object URLs assigned
to the tile `<img>` and the previous URL is revoked; this avoids holding an
HTTP/1.1 connection per tile, which would exhaust Chrome's per-origin
connection limit at 6+ cameras and block REST calls and navigation. The stream
watchdog treats the absence of frames for 8 s as a stall ("Starting…" +
5 s retry cadence); socket errors/closes reconnect through the same retry
flow, while pause/resume, overlay toggles, control-WS reconnects and camera
status transitions reopen the socket as needed. `destroy()` closes the socket,
revokes the last object URL and clears the image source. Freeze-frame pause
still snapshots the current `<img>` onto a canvas.

- **Header** — status dot + camera name stay visible top-left.
- **Hover/focus toolbar** (top-right; hidden at rest, revealed on
  `:hover` / `:focus-within`, always visible on `hover: none` devices):
  - rules pencil → `#/camera/<id>?panel=rules&draw=1`;
  - zones overlay eye (`overlay=1/0`);
  - snapshot (new tab);
  - PTZ pad (only when `camHasPtz(camera)` is true; `createPtzPad` is shared
    with the camera workspace);
  - find similar → `#/camera/<id>?panel=find&snapshot=1`;
  - fullscreen.
- **Whole-tile click** navigates to `#/camera/<id>`. Clicks on toolbar
  buttons, popovers, alerts, form controls and links are excluded. The
  camera workspace is the single camera home (no in-grid zoom/expand).
- **No footer** — tiles carry no status/fps/metrics/rules/alarm fields and
  no metric chips.
- **Stream watchdog / masks / pause** — no decoded frame for 8 s shows
  "Starting…" and retries every 5 s; pause snaps the last frame to a canvas
  and reopens streams on resume; WS reconnect reopens streams. No-signal
  (offline/error) is a video-style overlay: the last frame stays visible
  dimmed/grayscale with subtle scanlines and a large plain centered
  「无信号」 label + "auto reconnecting" line centered as a group on the tile
  (no card/pill, no raw backend detail/URL); a subtle **Reconnect** button is
  absolutely positioned at bottom-center so it never shifts the centered
  label and appears only on hover/focus, while the watchers retry
  automatically. Disabled cameras keep the
  explanatory mask. The all-disabled wall shows a "No cameras enabled" card
  linking to Settings; the zero-camera CTA appears only when no cameras exist.
- **Exports** — `createTile` returns
  `{ root, getCamera, update, syncAlerts, setPaused, requestFullscreen,
  destroy }`; `createPtzPad` and `camHasPtz` are shared with the camera
  workspace and Settings.

### In-place alerts (`components/banner.js`)

Alerts are rendered on the affected camera's tile only (no global rail or
sidebar list):

- **Severity glow** — the tile border/box-shadow uses the highest open
  severity (`alarm-sev-info|low|medium|high|critical`).
- **Inset flashing severity bands** — at most 2 open events per tile, sorted
  by severity (critical first) then newest `started_at`. Each band is inset
  from the tile edges (16px side margins, 6px radius) with the **entire
  background** in its severity colour, centered text `严重级 · 规则名 ·
  开始时间`, and a `tileAlertFlash` **opacity pulse** (1 → 0.55 → 1; 0.7–0.8 s
  for high/critical, 1.1 s for medium, 1.6 s for low/info; holds steady at
  full opacity on hover/focus; disabled under reduced motion). There is no
  colored left-border, white overlay, glow halo or card styling. Confirm (`确认` → resolve) and
  False positive (`误报` → close) buttons are hidden until the band is
  hovered/focused (always visible on coarse pointers); clicking the band
  opens the shared `eventDetailModal`. The whole alert layer stops click
  propagation so alert clicks never navigate to the camera workspace.
- **More pill + alert list popover** — when more than 2 events are open, an
  inset rounded "N more" pill with chevron opens a scrollable alert-list
  popover for that camera (severity dot, rule name, time, hover-only 确认/误报
  per row, 全部确认 batch resolve). Clicking it never navigates; the popover
  closes on outside mousedown / Esc.
- **Actions** — 确认 calls `POST /events/{id}/resolve`; 误报 calls
  `POST /events/{id}/close`; 全部确认 calls
  `POST /events/batch {action:"resolve", ids}` (chunked to 200 ids/request).
  On success the event is removed from `state.openEvents` optimistically and
  the WS `event.updated` confirms; the bands/popover and glow update live.
- **Auto-dismiss vs manual** — configured per rule via `resolve_mode`:
  `auto` rules resolve when the condition clears and disappear automatically;
  `manual` rules stay on the tile until acknowledged/closed. There are no
  banner position or reminder mode preferences.
- **Alerts for hidden/disabled cameras** still count in the left Alerts nav
  badge and are handled on the Alerts page.
- **New-event notifications** — high/critical `event.created` shows a
  topbar toast + optional sound (topbar bell toggle); info/low updates the
  tile/glow only.

### Keyboard

- Arrow keys move focus between visible tiles (grid-aware with current
  column count);
- `f` toggles fullscreen for the focused tile;
- `p` pauses/resumes streams;
- `Esc` closes the alert popover (modals keep their own Esc handling).

### Startup cards

- **Boot panel** — shows REST + WebSocket connection progress.
- **Error card** — shows the boot error with a Retry button that re-runs
  `refreshInitialData()`.
- **Zero cameras CTA** — Add camera links to `#/settings?tab=cameras&add=1`
  (opens the Add camera dialog) and Docs opens a short getting-started
  dialog. All text is localized.

## Camera workspace (`#/camera/<id>`)

The single home for one camera, implemented by `pages/camera.js` (+
`components/camera*.js`, `css/camera.css`). The workspace always has a
**fixed right panel** docked beside the icon rail, **expanded by default**:
plain `#/camera/<id>` entries (e.g. clicking a Live tile) open directly with
the **Alerts** list visible; `panel=alerts|rules|find|settings` selects
another tab (covered events history/metrics await a plugin-provided panel;
alert management for this camera lives in the Alerts panel), `mode=live|nvr`
picks the video mode, and `ts`, `event`, `draw=1`, `template` are deep-link
params. The panel can still be collapsed/expanded via the rail toggle, panel
close button or active rail icon, but every fresh entry starts expanded on
Alerts (or the explicit `panel` route).

- Header: back to Live, camera name, status dot/location, enabled toggle and
  menu (Live/NVR, Rules, Find, Settings, snapshot, Alerts history). Unknown
  ids explain themselves with a link back to Live.
- Mode bar: `Live | NVR Playback` segmented control plus a labeled
  **Find similar** button (`openFindWithSnapshot`) that opens the Find panel
  with the current camera snapshot preloaded (the user then crops the person).
  The mask carries the status detail.
- Video: **Live** annotated MJPEG with overlay toggle, snapshot, fullscreen
  and PTZ pad (`createPtzPad`/`camHasPtz` from `components/tile.js`),
  offline/disabled/error masks with retry; the stream `<img>` is hidden until
  the first frame loads (no broken-image alt text). **NVR Playback** uses
  `GET /cameras/{id}/nvr`, `GET /cameras/{id}/nvr/recordings` (24 h timeline)
  and `playback.mjpeg?start=<unix>` with non-blank degraded states (not
  configured / unsupported / device error / no recordings) and `ts=` seeking.
- **Alerts** panel (`components/cameraAlerts.js`, rail bell icon): this
  camera's open alerts list (count, rule name, severity chip, time/relative,
  hover-only 确认/误报 actions, row click → `eventDetailModal`, refresh,
  "Open alerts page" / "View alert history" links scoped to the camera). This
  is the default panel for plain camera routes and stays expanded on entry.
  Stays in sync with `state.openEvents`; 确认 calls `POST /events/{id}/resolve`,
  误报 `POST /events/{id}/close` and updates the Live wall/list immediately.
- **Rules** panel: the side panel only manages the rule list (enabled/armed
  switches, **edit zones**, edit via `ruleFormModal`, delete, template
  picker); there is no canvas inside the panel. Drawing happens on the
  camera's **main picture**: selecting a rule (or choosing a template) swaps
  the video area for the full-size snapshot `ZoneDrawEditor` stage
  (`.cam-draw-stage`, video hidden while active). The stage is family-aware:
  tools are restricted to the kinds allowed by the rule's `ZoneSpec`
  (`zonePolicy`), the min/max hint is shown, max count is enforced, and new
  zones attach to the selected rule when editing. The toolbar has line
  direction + width (for lines), point radius, delete-zone (confirm for
  existing rule zones), undo/clear, cancel and save (patches only changed
  rules). Rule creation is template/family first: **New rule** opens a
  template picker, and `ruleFormModal` has no embedded canvas — its zones
  section shows summary chips plus a **draw/edit on the camera picture**
  button which hides the modal, runs the picture stage, and returns the zones
  to the form. Deep links: `?panel=rules&draw=1&template=<id>` opens the
  prefilled form and enters drawing immediately; `?panel=rules&rule=<id>` or
  `&draw=1` edits that rule's zones on the picture; `draw=1&new=1` opens the
  blank family form.
- **Find** panel: compact ReID status line, query image (upload/drag/crop/
  current snapshot/event snapshot), **Find similar** entry points from the
  camera mode bar, event detail modal and Alerts detail panel
  (`#/camera/<id>?panel=find&event=<id>`), and Live tile hover toolbar
  (`?panel=find&snapshot=1`). Event entries try to resolve the event's ReID
  person crop automatically (falls back to the event snapshot, then asks the
  user to crop). Snapshot/event queries require dragging a crop rectangle
  around the specific person before searching; a resolved ReID crop is sent
  as `crop_b64`. "All cameras" is visible and checked by default; time range
  (24 h), max results (50) and min similarity (0.35) live in the collapsed
  **Advanced filters** `<details>`, with results below.
- **Settings** panel: unchanged (general fields, source URL / ONVIF
  profile/re-probe, analysis + stage editor, NVR source config + Probe/Save,
  per-camera cleanup preview, delete with `purge_data` cascade).
- Legacy deep links: `?panel=events&event=<id>` (and plain `?event=<id>`
  outside Find) open the shared event detail modal over the workspace;
  `?panel=events` without an event is ignored; `?panel=metrics` is ignored.

## Alerts (`#/alerts`)

Implemented by `pages/alerts.js` (+ `components/modal.js`,
`components/batch.js`, `css/alerts.css`). Master-detail layout: two tabs at
the top, a single filter row, and a split view with the event list on the
left and the selected event's detail panel on the right.

- **Active** (`tab=active`) — **open** alarms only (the left nav badge and
  Live tiles use the same open set). Events are grouped by camera + rule;
  groups are collapsed by default and show severity, rule, camera, count and
  the most severe/newest event is auto-selected. Expanding a group lists its
  events (compact rows select the event in the detail panel). Each row has a
  checkbox for the batch bar.
- **History** (`tab=history`) — filterable, paginated evidence list: each row
  has a 96×54 snapshot thumbnail, severity chip, title, camera, type, time
  and state badge. Supports camera/severity/state/range/search filters,
  CSV/JSONL export, live prepend of new open events and load-more (50/page).
- **Detail panel** (shared by both tabs) — large evidence snapshot (click
  opens the raw image in a new tab), 确认 / 误报 actions, fields (camera,
  rule, started, ended, acked, zones, confidence, description), clip player
  (`mountEventClip` from `modal.js`), camera links (Open camera / NVR
  playback at this time / Find similar), Full details modal and payload JSON.
- **Actions** — two operator actions map 1:1 to the two terminal states:
  **确认** = the problem is resolved → `POST /events/{id}/resolve` (state
  `resolved`); **误报** = false positive → `POST /events/{id}/close` (state
  `closed`). Legacy `acked` events can still be archived as false positives.
  Status labels: open=未处理 / Open, resolved=已解决 / Resolved,
  closed=误报 / False positive, legacy acked=已确认 / Acked. The event detail
  modal uses the same 确认 / 误报 buttons.
- **Filter & batch bar** — filters are persisted in the hash (`camera`,
`severity`, `state`, `q`, `since`, `until`, `range`). **确认全部筛选结果** opens a
  confirmation dialog showing the number of matching open alerts (up to 200)
  before batch-resolving. Selecting rows shows the batch bar with 确认 / 误报
  / 清除.
- Deep links (`#/alerts?tab=history&camera=<id>&since=<ts>&until=<ts>`) and
  `onRouteParams` are honored; switching tabs preserves `camera`.

The shared `eventDetailModal` adds navigation actions when `camera_id` is
present: Open camera (`#/camera/<id>`), NVR playback at the event
time (`#/camera/<id>?mode=nvr&ts=<start>`), and Find similar
(`#/camera/<id>?panel=find&event=<id>&ts=<start>`). Clip playback remains in
the modal.

## Settings (`#/settings`)

Implemented by `pages/settings.js` + `pages/settings/*.js`
(`css/settings.css`, loaded via `ensureStyles`). The topbar title identifies
the page (no in-page heading); a left sub-nav selects one of five sections
via `?tab=`. Advanced/destructive areas use native
`<details class="nvs-collapse">` disclosure panels.

1. **Cameras** — camera table with source badge/endpoint, status/fps,
    analysis summary, location and actions: enable switch, **edit** (jumps to
    `#/camera/<id>?panel=settings`),
   open workspace, NVR playback, PTZ (when available) and delete with usage
   impact + `purge_data` cascade checkbox; Add camera modal (ONVIF discovery /
   RTSP); deep link `?tab=cameras&add=1`.
2. **Rules & Templates** — global rules grouped by camera (All/Alerts/Metrics
   filter, arm/enable, test, edit via `ruleFormModal`, delete). **New rule**
   opens a template picker modal (blank rule or one card per template):
   no-zone templates open the form directly; zone templates ask for a camera
   and navigate to `#/camera/<id>?panel=rules&draw=1&template=<id>` so the
   rule is chosen first and drawn on the camera picture. Capability packs live
   in a collapsed **Capability packs (advanced)** `<details>` (`?packs=1`
   expands and scrolls to it).
3. **Storage & Data** — compact one-line privacy note (event evidence =
   annotated snapshot + event clip; ReID = crops + embeddings + saved searches,
   sensitive/irreversible; continuous video on an external NVR); three key
   stats (NanoVision used / data files / free) + usage bars and counts from
   `GET /storage/usage`; runtime cleanup rules form from
   `GET/PUT /storage/rules` and "Sweep now" via `POST /storage/sweep`
   (`dry_run` preview → confirm → execute). Manual cleanup (target checkboxes,
   older-than/all/camera scope, dry-run preview via `POST /storage/cleanup`,
   confirmed execute) and maintenance (orphan scan, VACUUM) are collapsed
   under **Manual cleanup & maintenance**.
4. **System & Health** — `/system/info`, `/system/health`, per-camera health,
   inference info, about (version/description/open Live), and a collapsed
   read-only `/system/settings` `<details>` (server/analysis/media/ReID/
   storage/paths groups).
5. **Preferences & Access** — language select (`getLocalePref`/`setLocale`),
   alarm sound toggle + preview beep + resolve-mode note, API token input
    (`state.token` / `localStorage["nv_token"]`).

## Client-side storage keys

| Key | Owner | Purpose |
| --- | --- | --- |
| `nv_sidebar` | shell | `"collapsed"` / `"expanded"` sidebar state |
| `nv_lang` | i18n | `"auto"` / `"zh"` / `"en"` |
| `nv_wall_layout` | state | `"auto"` / `"1"` / `"4"` / `"9"` / `"16"` |
| `nv_alarm_sound` | state | `"1"` / `"0"` |
| `nv_token` | state | optional Bearer token for `/api/v1` |

## Design notes

- Dark professional theme; tokens in `css/nanovision.css`, shared `nvx-*`
  page/form/modal/draw styles in `css/pages.css`, page-specific styles in
  `css/alerts.css`, `css/settings.css`, `css/camera.css`, `css/rules.css`.
- `index.html` links `nanovision.css`, `pages.css` and `rules.css` globally;
  page-specific CSS is injected on demand with `ensureStyles()`.
- Severity palette, chips, skeletons, empty states with next actions, toasts
  on mutations, focus-visible outlines, responsive breakpoints (sidebar → icon
  rail at 1100 px), topbar system hover card and `prefers-reduced-motion` are
  respected.
- No frameworks, no build step, no external assets.
