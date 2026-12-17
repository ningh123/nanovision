// Live-wall tile: video-first tile with a persistent status dot +
// camera name, hover/focus toolbar (rules / zones overlay / snapshot / PTZ /
// fullscreen), in-place alert strips + severity glow (components/banner.js),
// offline/disabled/connecting masks, stream watchdog ("Starting…" +
// auto-retry), pause freeze and whole-tile click navigation to the camera
// workspace.
//
// createTile(camera, { zonesOverlayDefault }) ->
//   { root, getCamera, update, syncAlerts, setPaused, requestFullscreen,
//     destroy }
// createPtzPad(camera) and camHasPtz(camera) are shared with the camera
// workspace and Settings.

import { el, icon, statusDot, toast, cameraStatusLabel } from '../ui.js';
import { t } from '../i18n.js';
import { api, mediaUrl } from '../api.js';
import { state, subscribe } from '../state.js';
import { syncTileAlerts, destroyTileAlerts } from './banner.js';

const STALL_AFTER_MS = 8000; // no decoded frame for this long → "Starting…"
const STALL_RETRY_MS = 5000; // auto-retry cadence while starting

// ---- PTZ pad -----------------------------------------------------------------
// Shared by live tiles (overlay popover) and the camera workspace (embedded).
// Press-and-hold sends ptz/move pulses on a 250 ms cadence; release sends
// ptz/stop. The preset dropdown lists the device's REAL presets (ptz/presets,
// cached per session; P1–P8 fallback only when that endpoint errors).

const PTZ_SPEED = 0.6;
const PTZ_ZOOM_SPEED = 0.5;
const PTZ_PULSE_MS = 250;
// Offline fallback for the preset dropdown: used ONLY when the presets
// endpoint errors (device unreachable / no PTZ service). It is never shown
// when the device answers — even an empty device list stays truthful.
const PTZ_FALLBACK_PRESETS = ['1', '2', '3', '4', '5', '6', '7', '8'];

/** Per-session preset cache: camera id -> items from GET /cameras/{id}/ptz/presets. */
const presetCache = new Map();

/** True when the camera advertises ONVIF PTZ (public dict: top-level `ptz`). */
export function camHasPtz(cam) {
  return Boolean(cam && (cam.ptz === true || (cam.onvif && cam.onvif.ptz === true)));
}

/** Fill a preset select with {token, name} entries (name label, token value). */
function fillPresetOptions(select, items) {
  for (const p of items) {
    const token = p && p.token !== undefined && p.token !== null ? String(p.token) : '';
    if (!token) continue;
    const label = p.name ? `${p.name} (${token})` : t('live.ptz.preset_name', { token });
    select.append(el('option', { value: token }, [label]));
  }
}

/**
 * Compact PTZ pad: 8-direction pad + zoom ±, preset dropdown → ptz/preset.
 * The dropdown loads the device's real presets (GET /cameras/{id}/ptz/presets)
 * when the pad opens, cached per camera per session; on endpoint error it
 * falls back to the legacy P1–P8 list. Returns { root, destroy } — the caller
 * positions the pad (tile overlay or panel body) and must call destroy() (or
 * remove root) to stop hold pulses.
 */
export function createPtzPad(camera) {
  const camId = camera.id;
  const camName = camera.name || camId;
  const pulses = new Set();

  const root = el('div', {
    class: 'ptz-pad',
    role: 'group',
    'aria-label': t('live.ptz.group', { name: camName }),
  });

  const stopAll = () => {
    for (const timer of pulses) clearInterval(timer);
    pulses.clear();
  };
  const sendStop = () => {
    api.post(`/cameras/${camId}/ptz/stop`).catch(() => {
      // Stop failures are not actionable (camera gone / offline).
    });
  };
  const toastErr = (err) => {
    toast(t('live.ptz.failed', { msg: (err && err.message) || t('common.unknown_error') }), 'warn', 4000);
  };

  const moveButton = (label, dx, dy, dz, title) => {
    const b = el('button', { class: 'ptz-btn', type: 'button', title, 'aria-label': title }, [label]);
    let timer = null;
    const send = () => {
      api.post(`/cameras/${camId}/ptz/move`, {
        pan_speed: Number((dx * PTZ_SPEED).toFixed(2)),
        tilt_speed: Number((dy * PTZ_SPEED).toFixed(2)),
        zoom_speed: Number((dz * PTZ_ZOOM_SPEED).toFixed(2)),
      }).catch(toastErr);
    };
    const start = (e) => {
      if (e.button !== undefined && e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      try { b.setPointerCapture(e.pointerId); } catch { /* older engines */ }
      send();
      clearInterval(timer);
      timer = setInterval(send, PTZ_PULSE_MS); // hold = 250 ms move pulses
      pulses.add(timer);
    };
    const end = () => {
      if (timer === null) return;
      const timerRef = timer;
      timer = null;
      pulses.delete(timerRef);
      clearInterval(timerRef);
      sendStop(); // release = stop
    };
    b.addEventListener('pointerdown', start);
    b.addEventListener('pointerup', end);
    b.addEventListener('pointercancel', end);
    b.addEventListener('lostpointercapture', end);
    return b;
  };

  const stopBtn = el('button', {
    class: 'ptz-btn ptz-stop',
    type: 'button',
    title: t('live.ptz.stop_title'),
    'aria-label': t('live.ptz.stop_aria'),
  }, ['·']);
  stopBtn.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    e.stopPropagation();
  });
  stopBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    stopAll();
    sendStop();
  });

  const padGrid = el('div', { class: 'ptz-grid' }, [
    moveButton('↖', -1, -1, 0, t('live.ptz.pan_left_up')),
    moveButton('↑', 0, -1, 0, t('live.ptz.tilt_up')),
    moveButton('↗', 1, -1, 0, t('live.ptz.pan_right_up')),
    moveButton('←', -1, 0, 0, t('live.ptz.pan_left')),
    stopBtn,
    moveButton('→', 1, 0, 0, t('live.ptz.pan_right')),
    moveButton('↙', -1, 1, 0, t('live.ptz.pan_left_down')),
    moveButton('↓', 0, 1, 0, t('live.ptz.tilt_down')),
    moveButton('↘', 1, 1, 0, t('live.ptz.pan_right_down')),
  ]);

  const zoomOut = moveButton('−', 0, 0, -1, t('live.ptz.zoom_out'));
  zoomOut.classList.add('ptz-zoom');
  const zoomIn = moveButton('+', 0, 0, 1, t('live.ptz.zoom_in'));
  zoomIn.classList.add('ptz-zoom');

  const presetSel = el('select', { class: 'input input-sm', 'aria-label': t('live.ptz.preset_aria') });
  const presetBtn = el('button', { class: 'btn btn-sm', type: 'button', title: t('live.ptz.go_title') }, [t('live.ptz.go')]);
  presetBtn.addEventListener('click', async (e) => {
    e.stopPropagation();
    if (!presetSel.value) return; // no preset selected (loading / none reported)
    presetBtn.disabled = true;
    try {
      await api.post(`/cameras/${camId}/ptz/preset`, { preset_token: presetSel.value });
    } catch (err) {
      toastErr(err);
    } finally {
      presetBtn.disabled = false;
    }
  });

  // Preset dropdown: the device's REAL preset list (GET /cameras/{id}/ptz/presets),
  // fetched when the pad opens and cached per camera for the session. Endpoint
  // errors keep the toast and fall back to the legacy P1–P8 list; an EMPTY
  // device list stays truthful ("No presets reported" — no fake entries).
  const loadPresets = async () => {
    const showNone = () => {
      presetSel.disabled = true;
      presetSel.append(el('option', { value: '' }, [t('live.ptz.no_presets')]));
      presetBtn.disabled = true;
    };
    const cached = presetCache.get(camId);
    if (cached) {
      if (cached.length) fillPresetOptions(presetSel, cached);
      else showNone();
      return;
    }
    presetBtn.disabled = true;
    presetSel.append(el('option', { value: '' }, [t('live.ptz.presets_loading')]));
    let items = null;
    try {
      const data = await api.get(`/cameras/${camId}/ptz/presets`);
      items = Array.isArray(data && data.items) ? data.items.filter((p) => p && p.token) : [];
    } catch (err) {
      toastErr(err); // 501 unsupported_capability / 502 onvif_error stay visible
    }
    presetSel.replaceChildren(); // drop the loading placeholder
    if (items === null) {
      fillPresetOptions(presetSel, PTZ_FALLBACK_PRESETS.map((tok) => ({ token: tok, name: '' })));
      presetBtn.disabled = false;
      return;
    }
    presetCache.set(camId, items);
    if (items.length) {
      fillPresetOptions(presetSel, items);
      presetBtn.disabled = false;
    } else {
      showNone();
    }
  };
  loadPresets();

  root.append(
    padGrid,
    el('div', { class: 'ptz-zoom-row' }, [zoomOut, zoomIn]),
    el('div', { class: 'ptz-preset-row' }, [presetSel, presetBtn]),
  );

  window.addEventListener('blur', stopAll);
  return {
    root,
    destroy() {
      stopAll();
      window.removeEventListener('blur', stopAll);
    },
  };
}

export function createTile(camera, opts = {}) {
  let cam = camera;
  let overlay = opts.zonesOverlayDefault === false ? 0 : 1; // server-side zones overlay
  let paused = false;
  let destroyed = false;
  let freeze = null;

  // --- stream watchdog -------------------------------------------------------
  let lastFrameAt = Date.now();
  let stallActive = false;
  let stallTimer = null;
  let stallAttempts = 0;
  let streamFailed = true; // last stream socket attempt has not produced a frame yet
  let wsWasOpen = state.wsStatus === 'open';
  let streamWs = null; // per-tile WebSocket delivering binary JPEG frames
  let blobUrl = null; // object URL of the currently displayed frame

  // --- structure -----------------------------------------------------------
  const img = el('img', { class: 'tile-stream', alt: t('live.tile.stream_alt', { name: cam.name || cam.id }) });
  const spinner = el('div', { class: 'tile-loading' }, [el('div', { class: 'spinner' })]);
  const alertLayer = el('div', { class: 'tile-alerts', 'aria-live': 'polite' });
  const mask = el('div', { class: 'tile-mask', hidden: true });
  const nameEl = el('span', { class: 'tile-name' }, [cam.name || cam.id]);
  const dotWrap = el('span', { class: 'tile-dot' }, [statusDot(cam.status ? cam.status.state : 'offline')]);

  const drawBtn = toolButton('pencil', t('live.tile.draw'), openRulesDraw);
  const zonesBtn = toolButton(overlay ? 'eye' : 'eye-off', overlay ? t('live.tile.hide_zones') : t('live.tile.show_zones'), toggleOverlay);
  const snapBtn = toolButton('camera', t('live.tile.snapshot'), openSnapshot);
  const ptzBtn = toolButton('move', t('live.tile.ptz'), togglePtzPad);
  ptzBtn.hidden = !camHasPtz(cam); // only cameras with ONVIF PTZ get the pad
  const findBtn = toolButton('search', t('live.tile.find'), openFind);
  const fullBtn = toolButton('fullscreen', t('live.tile.fullscreen'), () => requestFullscreen());

  const root = el('div', {
    class: 'tile',
    tabindex: 0,
    role: 'region',
    'aria-label': t('live.tile.region', { name: cam.name || cam.id }),
    dataset: { cameraId: cam.id },
  }, [
    img,
    el('div', { class: 'tile-header' }, [
      dotWrap,
      nameEl,
      el('span', { class: 'tile-header-spacer' }),
      el('div', { class: 'tile-toolbar' }, [drawBtn, zonesBtn, snapBtn, ptzBtn, findBtn, fullBtn]),
    ]),
    alertLayer,
    mask,
    spinner,
  ]);

  function toolButton(name, title, onClick) {
    const b = el('button', { class: 'tbtn', type: 'button', title, 'aria-label': title }, [icon(name, 14)]);
    b.addEventListener('click', (e) => {
      e.stopPropagation();
      onClick();
    });
    return b;
  }

  // --- whole-tile click → camera workspace -----------------------------------
  function openCamera() {
    if (destroyed) return;
    if (typeof opts.onOpen === 'function') {
      opts.onOpen(cam);
      return;
    }
    location.hash = `#/camera/${encodeURIComponent(cam.id)}`;
  }

  function openRulesDraw() {
    if (destroyed) return;
    location.hash = `#/camera/${encodeURIComponent(cam.id)}?panel=rules&draw=1`;
  }

  function openFind() {
    if (destroyed) return;
    // Open Find with this camera's current snapshot preloaded as the query
    // image; the user then crops the specific person to search for.
    location.hash = `#/camera/${encodeURIComponent(cam.id)}?panel=find&snapshot=1`;
  }

  root.addEventListener('click', (e) => {
    if (destroyed) return;
    // Toolbar buttons, popovers, links, alerts and form controls handle their
    // own clicks; everything else on the tile opens the camera workspace.
    if (e.target.closest('button, a, input, select, textarea, label, .draw-host, .nvx-draw-root, .tile-alerts, .tile-ptz-pop')) return;
    openCamera();
  });
  root.addEventListener('keydown', (e) => {
    if (destroyed) return;
    if (e.target !== root) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openCamera();
    }
  });

  // --- stream (per-tile WebSocket JPEG frames) -------------------------------
  // Each tile receives one binary JPEG per WebSocket message instead of holding
  // an MJPEG <img> HTTP response. Browsers cap HTTP/1.1 connections per origin
  // (6 in Chrome), so a 6+ tile MJPEG wall starved REST calls and JS loads.
  function streamWsUrl() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const token = encodeURIComponent(state.token || '');
    return `${proto}://${location.host}/api/v1/cameras/${encodeURIComponent(cam.id)}/stream.ws?overlay=${overlay}&token=${token}`;
  }

  function closeStreamSocket() {
    const ws = streamWs;
    streamWs = null;
    if (!ws) return;
    ws.onopen = null;
    ws.onmessage = null;
    ws.onerror = null;
    ws.onclose = null;
    try {
      ws.close();
    } catch {
      // Already closing.
    }
  }

  function revokeBlobUrl() {
    if (!blobUrl) return;
    try {
      URL.revokeObjectURL(blobUrl);
    } catch {
      // Ignore.
    }
    blobUrl = null;
  }

  function clearImage() {
    revokeBlobUrl();
    img.removeAttribute('src');
  }

  function handleStreamDown() {
    streamFailed = true;
    if (destroyed || paused) return;
    const st = cam.status ? cam.status.state : 'offline';
    if (cam.enabled === false || st === 'disabled') return; // mask already explains
    if (st === 'offline' || st === 'error') {
      showMask(st === 'error' ? 'error' : 'offline');
      return;
    }
    beginStall(); // online/connecting but the stream broke → auto-retry
  }

  function handleFrame(data) {
    if (destroyed || paused || !data) return;
    let blob;
    if (data instanceof Blob) {
      blob = data.type ? data : new Blob([data], { type: 'image/jpeg' });
    } else {
      blob = new Blob([data], { type: 'image/jpeg' });
    }
    const url = URL.createObjectURL(blob);
    const previous = blobUrl;
    blobUrl = url;
    img.src = url;
    if (previous && previous !== url) {
      try {
        URL.revokeObjectURL(previous);
      } catch {
        // Ignore.
      }
    }
    // Mirror the old <img> load path: a received frame proves the stream works.
    lastFrameAt = Date.now();
    stallAttempts = 0;
    streamFailed = false;
    stopStall();
    spinner.hidden = true;
    // A decoded frame proves the stream works; hide the mask even if the
    // cached camera status is stale (the next status push corrects it).
    if (cam.enabled !== false && !paused) {
      setNoSignal(false);
      setMaskHidden(true);
    }
    if (freeze) {
      freeze.remove();
      freeze = null;
    }
  }

  function openStreamSocket() {
    if (destroyed || paused) return;
    closeStreamSocket();
    let ws;
    try {
      ws = new WebSocket(streamWsUrl());
    } catch {
      handleStreamDown();
      return;
    }
    ws.binaryType = 'arraybuffer';
    streamWs = ws;
    ws.onopen = () => {
      if (ws !== streamWs || destroyed) return;
      lastFrameAt = Date.now();
    };
    ws.onmessage = (event) => {
      if (ws !== streamWs || destroyed) return;
      handleFrame(event.data);
    };
    ws.onerror = () => {
      if (ws !== streamWs || destroyed) return;
      handleStreamDown();
    };
    ws.onclose = () => {
      if (ws !== streamWs) return;
      streamWs = null;
      if (destroyed || paused) return;
      handleStreamDown();
    };
  }

  function setNoSignal(on) {
    root.classList.toggle('no-signal', Boolean(on));
  }

  function showMask(kind) {
    mask.innerHTML = '';
    if (kind === 'connecting') {
      setNoSignal(false);
      mask.append(
        el('div', { class: 'spinner' }),
        el('div', { class: 'tile-mask-title' }, [t('live.tile.connecting')]),
      );
    } else {
      // Video-style no-signal overlay: the last frame stays visible dimmed
      // with a plain large centered label (no card/pill); reconnect appears
      // only on hover while the stream/status watchers retry automatically.
      setNoSignal(true);
      const retryBtn = el('button', {
        class: 'tile-nosignal-retry',
        type: 'button',
      }, [t('live.tile.reconnect')]);
      retryBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        retryStream();
      });
      mask.append(
        el('div', { class: 'tile-nosignal-text' }, [t('live.tile.no_signal')]),
        el('div', { class: 'tile-mask-sub' }, [t('live.tile.auto_reconnecting')]),
        retryBtn,
      );
    }
    spinner.hidden = true;
    setMaskHidden(false);
  }

  /** Toggle the tile mask; the inline fallback protects against a stale
      cached stylesheet whose `.tile-mask{display:flex}` beats [hidden]. */
  function setMaskHidden(hide) {
    mask.hidden = hide;
    mask.style.display = hide ? 'none' : '';
  }

  /** Watchdog: no frame message for STALL_AFTER_MS → "Starting…" + auto-retry. */
  function checkStall() {
    if (destroyed || paused || stallActive) return;
    const st = cam.status ? cam.status.state : 'offline';
    if (cam.enabled === false || st === 'disabled' || st === 'offline' || st === 'error') return;
    // Without a connected control WS we have no camera-status liveness signal
    // and must not bounce a working stream (same semantics as before).
    if (state.wsStatus !== 'open') return;
    if (Date.now() - lastFrameAt < STALL_AFTER_MS) return;
    beginStall();
  }

  function beginStall() {
    if (destroyed || stallActive) return;
    stallActive = true;
    stallAttempts = 1;
    showStallMask();
    retryNow();
    stallTimer = setInterval(() => {
      if (destroyed || paused) {
        stopStall();
        return;
      }
      const st = cam.status ? cam.status.state : 'offline';
      if (cam.enabled === false || st === 'disabled') {
        stopStall();
        return;
      }
      stallAttempts += 1;
      showStallMask();
      retryNow();
    }, STALL_RETRY_MS);
  }

  function stopStall() {
    if (stallTimer !== null) {
      clearInterval(stallTimer);
      stallTimer = null;
    }
    stallActive = false;
  }

  function showStallMask() {
    setNoSignal(true);
    mask.innerHTML = '';
    mask.append(
      el('div', { class: 'spinner' }),
      el('div', { class: 'tile-mask-title' }, [t('live.tile.starting')]),
      el('div', { class: 'tile-mask-sub mono' }, [
        t('live.tile.attempt', {
          attempt: stallAttempts,
          seconds: Math.round(STALL_RETRY_MS / 1000),
        }),
      ]),
    );
    spinner.hidden = true;
    setMaskHidden(false);
  }

  function retryNow() {
    if (destroyed || paused) return;
    // Reopen the stream WebSocket (closing any previous socket first).
    streamFailed = true;
    lastFrameAt = Date.now();
    openStreamSocket();
  }

  function retryStream() {
    if (destroyed || paused) return;
    stopStall();
    lastFrameAt = Date.now();
    stallAttempts = 0;
    setMaskHidden(true);
    spinner.hidden = false;
    retryNow();
  }

  // Stall watchdog tick (1 s cadence, cheap timestamp comparison).
  const stallWatch = setInterval(checkStall, 1000);

  // A control-WS reconnect usually follows a server restart (or a network
  // drop): the old stream socket is gone, so reopen it.
  const unsubWs = subscribe('wsStatus', (next) => {
    const isOpen = next === 'open';
    if (isOpen && !wsWasOpen && !destroyed && !paused && cam.enabled !== false) {
      stopStall();
      stallAttempts = 0;
      if (!img.naturalWidth) spinner.hidden = false;
      retryNow();
    }
    wsWasOpen = isOpen;
  });

  function toggleOverlay() {
    overlay = overlay ? 0 : 1;
    zonesBtn.innerHTML = '';
    zonesBtn.append(icon(overlay ? 'eye' : 'eye-off', 14));
    const title = overlay ? t('live.tile.hide_zones') : t('live.tile.show_zones');
    zonesBtn.title = title;
    zonesBtn.setAttribute('aria-label', title);
    zonesBtn.classList.toggle('active', overlay === 1);
    if (!paused && !destroyed) {
      retryNow();
    }
  }
  zonesBtn.classList.toggle('active', overlay === 1);

  function openSnapshot() {
    window.open(mediaUrl(`/cameras/${cam.id}/snapshot.jpg`, { overlay: '1' }), '_blank', 'noopener');
  }

  function requestFullscreen() {
    if (destroyed) return;
    if (document.fullscreenElement === root) {
      document.exitFullscreen().catch(() => {});
    } else if (root.requestFullscreen) {
      root.requestFullscreen().catch(() => toast(t('live.tile.fullscreen_unavailable'), 'warn', 2500));
    }
  }

  // --- pause (freeze frame) -------------------------------------------------
  function setPaused(p) {
    if (paused === p || destroyed) return;
    paused = p;
    if (p) {
      stopStall();
      closeStreamSocket();
      // Snapshot the last decoded frame so the tile does not go blank.
      try {
        if (img.naturalWidth > 0) {
          const c = document.createElement('canvas');
          c.width = img.naturalWidth;
          c.height = img.naturalHeight;
          c.getContext('2d').drawImage(img, 0, 0);
          c.className = 'tile-freeze';
          freeze = c;
        }
      } catch {
        freeze = null; // Tainted canvas etc. — fall through to blank.
      }
      if (freeze) img.after(freeze);
      clearImage();
      root.classList.add('paused');
    } else {
      if (freeze) {
        freeze.remove();
        freeze = null;
      }
      root.classList.remove('paused');
      lastFrameAt = Date.now();
      spinner.hidden = false;
      retryNow();
    }
  }

  // --- updates ---------------------------------------------------------------
  function update(next) {
    if (destroyed || !next) return;
    const prevSt = cam.status ? cam.status.state : 'offline';
    const prevEnabled = cam.enabled !== false;
    cam = next;
    nameEl.textContent = cam.name || cam.id;
    root.setAttribute('aria-label', t('live.tile.region', { name: cam.name || cam.id }));
    img.alt = t('live.tile.stream_alt', { name: cam.name || cam.id });
    dotWrap.innerHTML = '';
    dotWrap.append(statusDot(cam.status ? cam.status.state : 'offline'));
    ptzBtn.hidden = !camHasPtz(cam); // capability can appear via re-probe
    const st = cam.status ? cam.status.state : 'offline';
    if (cam.enabled === false || st === 'disabled') {
      stopStall();
      closeStreamSocket();
      clearImage();
      showMaskDisabled();
    } else if (st === 'online') {
      setNoSignal(false);
      if (!stallActive) setMaskHidden(true);
    } else if (st === 'connecting') {
      if (!stallActive) showMask('connecting');
    } else {
      stopStall();
      closeStreamSocket();
      showMask(st === 'error' ? 'error' : 'offline');
    }
    // Open the stream socket as soon as the camera is live, instead of
    // waiting for the stall watchdog to notice the missing frames.
    const live = cam.enabled !== false && (st === 'online' || st === 'connecting');
    if (live && !paused) {
      const wasLive = prevEnabled && (prevSt === 'online' || prevSt === 'connecting');
      if (!streamWs) {
        spinner.hidden = false;
        retryNow();
      } else if (!wasLive && streamFailed && !stallActive) {
        // Coming back from offline/error: the old socket is usually dead.
        stopStall();
        spinner.hidden = false;
        retryNow();
      }
    }
  }

  function showMaskDisabled() {
    setNoSignal(false);
    mask.innerHTML = '';
    mask.append(
      el('span', { class: 'tile-mask-icon' }, [icon('eye-off', 26)]),
      el('div', { class: 'tile-mask-title' }, [t('live.tile.disabled_title')]),
      el('div', { class: 'tile-mask-sub' }, [t('live.tile.disabled_sub')]),
    );
    spinner.hidden = true;
    setMaskHidden(false);
  }

  // --- PTZ pad overlay ---------------------------------------------------------
  let ptzPop = null; // { host, pad, onDoc }

  function togglePtzPad() {
    if (ptzPop) {
      closePtzPad();
      return;
    }
    const pad = createPtzPad(cam);
    ptzPop = { host: null, pad, onDoc: null };
    const host = el('div', { class: 'tile-ptz-pop', onmousedown: (e) => e.stopPropagation() }, [pad.root]);
    host.addEventListener('click', (e) => e.stopPropagation());
    ptzPop.host = host;
    root.appendChild(host);
    const onDoc = (e) => {
      if (ptzPop && ptzPop.host && !ptzPop.host.contains(e.target) && e.target !== ptzBtn && !ptzBtn.contains(e.target)) {
        closePtzPad();
      }
    };
    ptzPop.onDoc = onDoc;
    document.addEventListener('mousedown', onDoc, true);
  }

  function closePtzPad() {
    if (!ptzPop) return;
    if (ptzPop.onDoc) document.removeEventListener('mousedown', ptzPop.onDoc, true);
    if (ptzPop.pad) ptzPop.pad.destroy(); // stops in-flight hold pulses
    ptzPop.host.remove();
    ptzPop = null;
  }

  // --- in-place alerts --------------------------------------------------------
  function syncAlerts(events) {
    if (destroyed) return;
    syncTileAlerts(alertLayer, events, { root });
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    stopStall();
    clearInterval(stallWatch);
    unsubWs();
    closePtzPad();
    destroyTileAlerts(alertLayer);
    closeStreamSocket();
    revokeBlobUrl();
    img.removeAttribute('src');
    freeze = null;
    root.remove();
  }

  const handle = {
    root,
    getCamera: () => cam,
    update,
    syncAlerts,
    setPaused,
    requestFullscreen,
    destroy,
  };
  update(cam);
  return handle;
}
