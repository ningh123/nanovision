// Camera workspace — Find panel: person re-identification search scoped to
// this camera by default (optional "All cameras"), query image upload/drag,
// camera snapshot / event snapshot query, crop rectangle mode (crop_b64),
// time/score/top-k filters and result cards jumping to Alerts history.

import { t } from '../i18n.js';
import { el, icon, toast, formatDateTime, parseTs } from '../ui.js';
import { api, mediaUrl } from '../api.js';
import { apiErrorText } from './cameraShared.js';

const RANGES = [
  ['1h', 'camera.find.range1h'],
  ['24h', 'camera.find.range24h'],
  ['7d', 'camera.find.range7d'],
  ['', 'camera.find.rangeAll'],
];

/**
 * @param {object} ctx { cameraId, camera, getCameras() }
 * @returns {{ root, applyParams(params), setCamera(cam), destroy() }}
 */
export function createFindPanel(ctx) {
  const cameraId = ctx.cameraId;
  let destroyed = false;
  let lastParamsKey = '';

  let statusBox = null;
  let queryPreview = null;
  let queryMeta = null;
  let fileInput = null;
  let dropZone = null;
  let snapSel = null;
  let rangeSel = null;
  let topKInput = null;
  let scoreInput = null;
  let scoreVal = null;
  let searchBtn = null;
  let resultsEl = null;
  let resultsCount = null;
  let cropMeta = null;
  let cropClearBtn = null;
  let allCamerasInput = null;
  let scopeHint = null;

  let query = null; // { b64, name, previewUrl, cropRect: {x1,y1,x2,y2} | null }

  const root = el('div', { class: 'cam-find' });

  /* ---- helpers ---- */

  function camerasList() {
    if (typeof ctx.getCameras === 'function') {
      const list = ctx.getCameras();
      if (Array.isArray(list)) return list;
    }
    return [];
  }

  function cameraLabel(id) {
    const cam = camerasList().find((c) => c && c.id === id);
    return cam ? (cam.name || id) : (id || '—');
  }

  /** Asset URL for server-provided paths (crop_url) — append auth token. */
  function assetUrl(u) {
    if (!u) return '';
    if (u.startsWith('http://') || u.startsWith('https://')) return u;
    if (u.startsWith('/api/')) {
      const path = u.replace(/^\/api\/v1/, '');
      return mediaUrl(path);
    }
    return mediaUrl(`/${String(u).replace(/^\/+/, '')}`);
  }

  function fileToDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ''));
      reader.onerror = () => reject(new Error(t('camera.error.fileRead')));
      reader.readAsDataURL(file);
    });
  }

  /* ---- ReID status ---- */

  async function checkStatus() {
    if (!statusBox || destroyed) return;
    try {
      const res = await api.get('/reid/status');
      if (destroyed || !statusBox) return;
      if (res && res.enabled) {
        const embedder = res.kind || res.embedder || t('camera.common.unknown');
        const dimText = res.dim ? t('camera.find.statusDim', { dim: res.dim }) : '';
        const tracksText = res.tracks != null
          ? t('camera.find.statusTracks', { n: res.tracks })
          : t('camera.find.statusTracksUnknown');
        statusBox.replaceChildren(el('div', { class: 'panel nvx-reid-status ok' }, [
          el('span', { class: 'nvx-reid-status-dot' }),
          el('span', {}, [t('camera.find.statusReady', { embedder, dim: dimText, tracks: tracksText })]),
        ]));
      } else {
        statusBox.replaceChildren(el('div', { class: 'panel nvx-reid-status off' }, [
          icon('warning', 18),
          el('div', {}, [t('camera.find.statusDisabledTitle')]),
          el('div', { class: 'nvx-sub' }, [
            res && res.reason ? String(res.reason) : t('camera.find.statusDisabledHint'),
          ]),
        ]));
      }
    } catch (err) {
      if (destroyed || !statusBox) return;
      const unavailable = err && err.status === 404;
      statusBox.replaceChildren(el('div', { class: 'panel nvx-reid-status off' }, [
        icon('warning', 18),
        el('div', {}, [unavailable ? t('camera.find.statusUnavailableTitle') : t('camera.find.statusCheckFailed')]),
        el('div', { class: 'nvx-sub' }, [
          unavailable ? t('camera.find.statusUnavailableText') : apiErrorText(err),
        ]),
      ]));
    }
  }

  /* ---- query image + crop ---- */

  function setQuery(b64DataUrl, name, opts = {}) {
    const comma = b64DataUrl.indexOf(',');
    query = {
      b64: comma >= 0 ? b64DataUrl.slice(comma + 1) : b64DataUrl,
      name: name || t('camera.find.queryImageDefault'),
      previewUrl: b64DataUrl,
      cropRect: null,
      // Snapshot/event queries may contain several people: require a crop
      // selection so the search targets one specific person.
      needCrop: Boolean(opts.needCrop),
      sendCrop: Boolean(opts.sendCrop),
      source: opts.source || 'upload',
    };
    renderQuery();
  }

  function renderQuery() {
    if (!queryPreview || !queryMeta) return;
    queryPreview.replaceChildren();
    queryMeta.textContent = '';
    if (dropZone) dropZone.classList.remove('has-image', 'needs-crop');
    if (cropMeta) cropMeta.textContent = '';
    if (cropClearBtn) cropClearBtn.hidden = true;
    if (!query) {
      queryPreview.append(el('span', { class: 'nvx-dropzone-empty' }, [icon('search', 22)]));
      queryMeta.textContent = t('camera.find.noQueryYet');
      return;
    }
    if (dropZone) dropZone.classList.add('has-image');

    const img = el('img', { class: 'nvx-query-thumb', alt: t('camera.find.queryAlt') });
    img.src = query.previewUrl;
    queryPreview.append(img);

    // Crop rectangle selector: drag over the preview to draw a rect; search
    // then sends crop_b64 (server skips detection — works without a detector model).
    const rect = el('div', { class: 'nvx-crop-rect', hidden: true });
    const surface = el('div', {
      class: 'nvx-crop-surface',
      title: t('camera.find.cropTitle'),
    }, [rect]);
    let drag = null;
    const frac = (e) => {
      const r = surface.getBoundingClientRect();
      return {
        x1: Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width))),
        y1: Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(1, r.height))),
      };
    };
    const paintRect = () => {
      if (!query || !query.cropRect) {
        rect.hidden = true;
        return;
      }
      const { x1, y1, x2, y2 } = query.cropRect;
      rect.hidden = false;
      rect.style.left = `${Math.min(x1, x2) * 100}%`;
      rect.style.top = `${Math.min(y1, y2) * 100}%`;
      rect.style.width = `${Math.abs(x2 - x1) * 100}%`;
      rect.style.height = `${Math.abs(y2 - y1) * 100}%`;
    };
    surface.addEventListener('pointerdown', (e) => {
      if (!query) return;
      e.preventDefault();
      e.stopPropagation();
      try { surface.setPointerCapture(e.pointerId); } catch { /* older engines */ }
      drag = frac(e);
      query.cropRect = { ...drag, x2: drag.x1, y2: drag.y1 };
      paintRect();
    });
    surface.addEventListener('pointermove', (e) => {
      if (!drag || !query) return;
      const p = frac(e);
      query.cropRect = { x1: drag.x1, y1: drag.y1, x2: p.x1, y2: p.y1 };
      paintRect();
    });
    const finishDrag = () => {
      if (!drag || !query) return;
      drag = null;
      const r = query.cropRect;
      const area = r ? Math.abs(r.x2 - r.x1) * Math.abs(r.y2 - r.y1) : 0;
      if (!r || area < 0.002) query.cropRect = null;
      paintRect();
      syncCropMeta();
    };
    surface.addEventListener('pointerup', finishDrag);
    surface.addEventListener('pointercancel', finishDrag);
    surface.addEventListener('click', (e) => e.stopPropagation());
    if (query.cropRect) paintRect();
    syncCropMeta();
    queryMeta.textContent = `${query.name} · ${t('camera.find.sizeMb', { mb: (query.b64.length * 0.75 / 1024 / 1024).toFixed(2) })}`;
  }

  function syncCropMeta() {
    if (!cropMeta) return;
    if (!query) {
      cropMeta.textContent = '';
      if (cropClearBtn) cropClearBtn.hidden = true;
      if (dropZone) dropZone.classList.remove('needs-crop');
      return;
    }
    if (query.cropRect) {
      const w = Math.round(Math.abs(query.cropRect.x2 - query.cropRect.x1) * 100);
      const h = Math.round(Math.abs(query.cropRect.y2 - query.cropRect.y1) * 100);
      cropMeta.textContent = t('camera.find.cropMeta', { w, h });
      if (cropClearBtn) cropClearBtn.hidden = false;
      if (dropZone) dropZone.classList.remove('needs-crop');
    } else if (query.sendCrop) {
      cropMeta.textContent = t('camera.find.personCropMeta');
      if (cropClearBtn) cropClearBtn.hidden = true;
      if (dropZone) dropZone.classList.remove('needs-crop');
    } else if (query.needCrop) {
      cropMeta.textContent = t('camera.find.cropRequiredHint');
      if (cropClearBtn) cropClearBtn.hidden = true;
      if (dropZone) dropZone.classList.add('needs-crop');
    } else {
      cropMeta.textContent = t('camera.find.fullImageMeta');
      if (cropClearBtn) cropClearBtn.hidden = true;
      if (dropZone) dropZone.classList.remove('needs-crop');
    }
  }

  function cropToB64() {
    return new Promise((resolve, reject) => {
      if (!query || !query.cropRect) {
        resolve(null);
        return;
      }
      const img = new Image();
      img.onload = () => {
        try {
          const { x1, y1, x2, y2 } = query.cropRect;
          const sx = Math.round(Math.min(x1, x2) * img.naturalWidth);
          const sy = Math.round(Math.min(y1, y2) * img.naturalHeight);
          const sw = Math.max(1, Math.round(Math.abs(x2 - x1) * img.naturalWidth));
          const sh = Math.max(1, Math.round(Math.abs(y2 - y1) * img.naturalHeight));
          const c = document.createElement('canvas');
          c.width = sw;
          c.height = sh;
          c.getContext('2d').drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
          const dataUrl = c.toDataURL('image/jpeg', 0.85);
          resolve(dataUrl.slice(dataUrl.indexOf(',') + 1));
        } catch (err) {
          reject(err);
        }
      };
      img.onerror = () => reject(new Error(t('camera.error.cropLoad')));
      img.src = query.previewUrl;
    });
  }

  async function fetchSnapshotAsQuery(url, name, opts = {}) {
    toast(t('camera.find.fetchingSnapshot'), 'info', 1800);
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const dataUrl = await fileToDataUrl(blob);
      if (destroyed) return;
      setQuery(dataUrl, name, opts);
    } catch (err) {
      if (destroyed) return;
      toast(t('camera.find.snapshotLoadFailed', { message: apiErrorText(err) }), 'error', 4500);
    }
  }

  function useCameraSnapshot() {
    if (destroyed) return;
    fetchSnapshotAsQuery(
      mediaUrl(`/cameras/${encodeURIComponent(cameraId)}/snapshot.jpg`, { overlay: '0', _: Date.now() }),
      t('camera.find.cameraSnapshotName'),
      { needCrop: true, source: 'snapshot' },
    );
  }

  /** Find the ReID store crop of the person who triggered an event. */
  async function eventTrackCropDataUrl(eventId) {
    try {
      const res = await api.get(`/events/${encodeURIComponent(eventId)}`);
      const ev = res && res.event ? res.event : res;
      if (!ev || !ev.camera_id) return null;
      const start = parseTs(ev.started_at);
      if (!start) return null;
      const startMs = start.getTime();
      const end = ev.ended_at ? parseTs(ev.ended_at) : null;
      const endMs = end ? end.getTime() : startMs;
      const since = new Date(startMs - 15000).toISOString();
      const until = new Date(endMs + 15000).toISOString();
      const params = new URLSearchParams({
        camera_id: ev.camera_id,
        since,
        until,
        limit: '100',
      });
      const tracks = await api.get(`/reid/tracks?${params.toString()}`);
      const items = (tracks && tracks.items) || [];
      const keys = new Set((ev.track_ids || []).map(String));
      const matches = items.filter((it) => it && keys.has(String(it.track_key)));
      if (!matches.length) return null;
      matches.sort((a, b) => {
        const ta = parseTs(a.ts);
        const tb = parseTs(b.ts);
        return Math.abs((ta ? ta.getTime() : 0) - startMs) - Math.abs((tb ? tb.getTime() : 0) - startMs);
      });
      const best = matches[0];
      const url = best.crop_url
        ? assetUrl(best.crop_url)
        : mediaUrl(`/reid/tracks/${encodeURIComponent(best.id)}/crop.jpg`);
      const r = await fetch(url);
      if (!r.ok) return null;
      const blob = await r.blob();
      return await fileToDataUrl(blob);
    } catch {
      return null;
    }
  }

  /** Event entry: prefer the event's person crop; fall back to its snapshot
      (then the user crops the person manually). */
  async function useEventQuery(eventId) {
    if (!eventId || destroyed) return;
    const cropDataUrl = await eventTrackCropDataUrl(eventId);
    if (destroyed) return;
    if (cropDataUrl) {
      setQuery(cropDataUrl, t('camera.find.eventTrackName', { id: eventId }), {
        sendCrop: true,
        source: 'event-track',
      });
      return;
    }
    fetchSnapshotAsQuery(
      mediaUrl(`/events/${encodeURIComponent(eventId)}/snapshot.jpg`),
      t('camera.find.eventSnapshotName', { id: eventId }),
      { needCrop: true, source: 'event' },
    );
  }

  async function loadSnapshotOptions() {
    if (!snapSel) return;
    snapSel.replaceChildren();
    snapSel.append(el('option', { value: '' }, [t('camera.find.eventSelectPlaceholder')]));
    try {
      const res = await api.get(`/events?camera_id=${encodeURIComponent(cameraId)}&limit=20`);
      if (destroyed || !snapSel) return;
      const items = (res && res.items) || [];
      for (const ev of items) {
        const label = `${ev.rule_name || ev.title || ev.type || t('camera.find.eventFallback')} · ${formatDateTime(ev.started_at)}`;
        snapSel.append(el('option', { value: ev.id }, [label.slice(0, 90)]));
      }
    } catch {
      if (destroyed || !snapSel) return;
      snapSel.append(el('option', { value: '', disabled: true }, [t('camera.find.eventsUnavailable')]));
    }
  }

  /* ---- search ---- */

  function scopeIsAllCameras() {
    return !!(allCamerasInput && allCamerasInput.checked);
  }

  function updateScopeHint() {
    if (!scopeHint) return;
    scopeHint.textContent = scopeIsAllCameras()
      ? t('camera.find.scopeAllHint')
      : t('camera.find.scopeCameraHint', { camera: cameraLabel(cameraId) });
  }

  async function runSearch() {
    if (destroyed) return;
    if (!query) {
      toast(t('camera.find.pickQueryFirst'), 'warn', 4000);
      return;
    }
    if (query.needCrop && !query.cropRect) {
      toast(t('camera.find.cropRequired'), 'warn', 4000);
      if (dropZone) dropZone.classList.add('needs-crop');
      return;
    }
    const body = {
      top_k: Math.max(1, Math.min(200, parseInt(topKInput.value, 10) || 50)),
      min_score: Number.isFinite(Number(scoreInput.value)) ? Number(scoreInput.value) : 0.35,
    };
    try {
      if (query.cropRect) {
        const crop = await cropToB64();
        if (!crop) {
          toast(t('camera.find.cropExtractFailed'), 'warn', 4000);
          return;
        }
        body.crop_b64 = crop;
      } else if (query.sendCrop) {
        // A pre-cropped person image (e.g. resolved from the event's ReID
        // track) skips server-side detection.
        body.crop_b64 = query.b64;
      } else {
        body.image_b64 = query.b64;
      }
    } catch (err) {
      resultsEl.replaceChildren(el('div', { class: 'panel empty-state' }, [
        icon('warning', 26),
        el('div', {}, [t('camera.find.cropFailed')]),
        el('div', { class: 'nvx-sub' }, [(err && err.message) || t('camera.common.unknown')]),
      ]));
      return;
    }
    if (!scopeIsAllCameras()) body.camera_ids = [cameraId];
    if (rangeSel.value) {
      const ms = rangeSel.value === '1h'
        ? 3600e3
        : rangeSel.value === '24h'
          ? 24 * 3600e3
          : 7 * 24 * 3600e3;
      body.since = new Date(Date.now() - ms).toISOString();
    }

    searchBtn.disabled = true;
    searchBtn.textContent = t('camera.find.searching');
    resultsEl.replaceChildren(el('div', { class: 'nvx-find-busy' }, [
      el('span', { class: 'nvx-spin' }),
      el('span', {}, [t('camera.find.searchingBusy')]),
    ]));
    try {
      const res = await api.post('/reid/search', body);
      if (destroyed) return;
      renderResults((res && res.items) || []);
    } catch (err) {
      if (destroyed) return;
      renderSearchError(err);
    } finally {
      if (searchBtn) {
        searchBtn.disabled = false;
        searchBtn.textContent = t('camera.find.search');
      }
    }
  }

  function renderSearchError(err) {
    if (err && err.status === 404) {
      resultsEl.replaceChildren(el('div', { class: 'panel empty-state' }, [
        icon('search', 26),
        el('div', {}, [t('camera.find.searchUnavailableTitle')]),
        el('div', { class: 'nvx-sub' }, [t('camera.find.searchUnavailableText')]),
      ]));
    } else if (err && err.code === 'reid_disabled') {
      resultsEl.replaceChildren(el('div', { class: 'panel empty-state' }, [
        icon('warning', 26),
        el('div', {}, [t('camera.find.reidDisabledTitle')]),
        el('div', { class: 'nvx-sub' }, [(err && err.message) || t('camera.find.statusDisabledHint')]),
      ]));
    } else if (err && err.code === 'reid_no_detector') {
      resultsEl.replaceChildren(el('div', { class: 'panel empty-state' }, [
        icon('warning', 26),
        el('div', {}, [t('camera.find.noDetectorTitle')]),
        el('div', { class: 'nvx-sub' }, [
          (err && err.message) || t('camera.find.noDetectorText'),
          el('div', { style: { marginTop: '8px' } }, [
            t('camera.find.noDetectorCropPrefix'),
            el('span', { class: 'mono' }, ['crop_b64']),
            t('camera.find.noDetectorCropSuffix'),
          ]),
        ]),
      ]));
    } else {
      resultsEl.replaceChildren(el('div', { class: 'panel empty-state' }, [
        icon('warning', 26),
        el('div', {}, [t('camera.find.searchFailed')]),
        el('div', { class: 'nvx-sub' }, [apiErrorText(err)]),
      ]));
    }
  }

  function renderResults(items) {
    if (destroyed || !resultsEl) return;
    if (resultsCount) {
      resultsCount.textContent = items.length
        ? t('camera.find.matchCount', { n: items.length })
        : '';
    }
    if (!items.length) {
      resultsEl.replaceChildren(el('div', { class: 'panel empty-state' }, [
        icon('search', 26),
        el('div', {}, [t('camera.find.noMatches')]),
        el('div', { class: 'nvx-sub' }, [t('camera.find.noMatchesHint')]),
      ]));
      return;
    }
    const grid = el('div', { class: 'nvx-find-grid' });
    for (const r of items) {
      const score = Math.max(0, Math.min(1, Number(r.score) || 0));
      const img = el('img', { class: 'nvx-find-thumb', alt: t('camera.find.trackAlt', { id: r.track_id || '' }) });
      img.addEventListener('error', () => {
        img.replaceWith(el('span', { class: 'nvx-find-thumb-missing' }, [icon('users', 20)]));
      });
      img.src = assetUrl(r.crop_url);

      const card = el('div', {
        class: 'nvx-find-card',
        role: 'button',
        tabindex: '0',
        title: t('camera.find.resultTitle'),
      }, [
        el('div', { class: 'nvx-find-thumb-wrap' }, [img]),
        el('div', { class: 'nvx-find-meta' }, [
          el('span', { class: 'nvx-find-cam' }, [cameraLabel(r.camera_id)]),
          el('span', { class: 'nvx-sub mono' }, [formatDateTime(r.ts) || '—']),
          el('span', { class: 'nvx-sub mono' }, [t('camera.find.trackId', { id: r.track_id || '—' })]),
        ]),
        el('div', { class: 'nvx-find-score', title: t('camera.find.scoreTitle', { score: score.toFixed(3) }) }, [
          el('div', { class: 'nvx-find-score-bar' }, [
            el('div', { class: 'nvx-find-score-fill', style: `width:${(score * 100).toFixed(1)}%;` }),
          ]),
          el('span', { class: 'mono' }, [score.toFixed(2)]),
        ]),
      ]);

      const open = () => jumpToAlerts(r);
      card.addEventListener('click', open);
      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          open();
        }
      });
      grid.append(card);
    }
    resultsEl.replaceChildren(grid);
  }

  function jumpToAlerts(result) {
    if (!result) return;
    const params = new URLSearchParams();
    params.set('tab', 'history');
    if (result.camera_id) params.set('camera', result.camera_id);
    else params.set('camera', cameraId);
    const tsRaw = result.ts;
    let tsSec = null;
    if (typeof tsRaw === 'number' && Number.isFinite(tsRaw)) {
      tsSec = tsRaw > 1e12 ? tsRaw / 1000 : tsRaw;
    } else if (tsRaw) {
      const d = new Date(tsRaw);
      if (!Number.isNaN(d.getTime())) tsSec = d.getTime() / 1000;
    }
    if (tsSec != null && Number.isFinite(tsSec)) {
      params.set('since', String(Math.floor(tsSec - 60)));
      params.set('until', String(Math.floor(tsSec + 60)));
    }
    location.hash = `#/alerts?${params.toString()}`;
  }

  /* ---- DOM build ---- */

  function buildUi() {
    fileInput = el('input', { type: 'file', accept: 'image/*', class: 'nvx-hidden-input' });
    fileInput.addEventListener('change', async () => {
      const f = fileInput.files && fileInput.files[0];
      if (!f) return;
      try {
        setQuery(await fileToDataUrl(f), f.name);
      } catch (err) {
        toast(t('camera.find.readImageFailed', { message: apiErrorText(err) }), 'error');
      }
      fileInput.value = '';
    });

    queryPreview = el('div', { class: 'nvx-query-preview' });
    queryMeta = el('div', { class: 'nvx-sub' }, [t('camera.find.noQueryYet')]);
    cropMeta = el('div', { class: 'nvx-hint' }, ['']);
    cropClearBtn = el('button', {
      class: 'btn btn-sm btn-ghost',
      type: 'button',
      title: t('camera.find.clearCropTitle'),
      hidden: true,
    }, [t('camera.find.clearCrop')]);
    cropClearBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (!query) return;
      query.cropRect = null;
      renderQuery();
    });
    dropZone = el('div', {
      class: 'nvx-dropzone cam-find-dropzone',
      role: 'button',
      tabindex: '0',
      'aria-label': t('camera.find.dropzoneAria'),
    }, [
      queryPreview,
      el('div', { class: 'cam-find-drop-meta' }, [
        queryMeta,
        cropMeta,
        el('div', {}, [cropClearBtn]),
      ]),
      el('div', { class: 'nvx-dropzone-hint' }, [t('camera.find.dropzoneHint')]),
    ]);
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        fileInput.click();
      }
    });
    dropZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropZone.classList.add('drag-over');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
    dropZone.addEventListener('drop', async (e) => {
      e.preventDefault();
      dropZone.classList.remove('drag-over');
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (!f) return;
      if (!f.type.startsWith('image/')) {
        toast(t('camera.find.dropImageWarn'), 'warn', 4000);
        return;
      }
      try {
        setQuery(await fileToDataUrl(f), f.name);
      } catch (err) {
        toast(t('camera.find.readImageFailed', { message: apiErrorText(err) }), 'error');
      }
    });
    renderQuery();

    const snapBtn = el('button', { class: 'btn btn-ghost btn-sm', type: 'button' }, [
      icon('camera', 14), el('span', {}, [t('camera.find.useCameraSnapshot')]),
    ]);
    snapBtn.addEventListener('click', useCameraSnapshot);

    snapSel = el('select', { class: 'input input-sm', 'aria-label': t('camera.find.eventSelectAria') });
    snapSel.addEventListener('change', () => {
      if (snapSel.value) useEventQuery(snapSel.value);
    });

    allCamerasInput = el('input', { type: 'checkbox' });
    allCamerasInput.checked = true; // search every camera by default
    allCamerasInput.addEventListener('change', updateScopeHint);
    const scopeRow = el('label', { class: 'nvx-check-row' }, [
      el('span', { class: 'nvx-switch' }, [allCamerasInput, el('span', { class: 'nvx-switch-ui' })]),
      el('span', {}, [t('camera.find.allCameras')]),
    ]);
    scopeHint = el('div', { class: 'nvx-hint' }, ['']);
    updateScopeHint();

    rangeSel = el('select', { class: 'input', 'aria-label': t('camera.find.timeRange') });
    for (const [v, labelKey] of RANGES) rangeSel.append(el('option', { value: v }, [t(labelKey)]));
    rangeSel.value = '24h'; // default range (advanced filters stay collapsed)
    topKInput = el('input', {
      class: 'input',
      type: 'number',
      min: '1',
      max: '200',
      value: '50',
      'aria-label': t('camera.find.maxResults'),
    });
    scoreInput = el('input', {
      class: 'input',
      type: 'range',
      min: '0',
      max: '1',
      step: '0.05',
      'aria-label': t('camera.find.minScore'),
    });
    scoreInput.value = '0.35';
    scoreVal = el('span', { class: 'nvx-range-val mono' }, ['0.35']);
    scoreInput.addEventListener('input', () => {
      scoreVal.textContent = Number(scoreInput.value).toFixed(2);
    });

    searchBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('camera.find.search')]);
    searchBtn.addEventListener('click', runSearch);

    const advanced = el('details', { class: 'cam-find-advanced' }, [
      el('summary', {}, [t('camera.find.advanced')]),
      el('div', { class: 'cam-find-advanced-body' }, [
        el('div', { class: 'nvx-form-grid' }, [
          el('div', { class: 'nvx-field' }, [el('label', { class: 'nvx-label' }, [t('camera.find.timeRange')]), rangeSel]),
          el('div', { class: 'nvx-field' }, [el('label', { class: 'nvx-label' }, [t('camera.find.maxResults')]), topKInput]),
        ]),
        el('div', { class: 'nvx-field' }, [
          el('label', { class: 'nvx-label' }, [t('camera.find.minScore')]),
          el('div', { class: 'nvx-range-row' }, [scoreInput, scoreVal]),
        ]),
      ]),
    ]);

    const queryPanel = el('div', { class: 'panel cam-find-panel' }, [
      el('div', { class: 'nvx-card-head' }, [icon('search', 15), el('span', {}, [t('camera.find.query')])]),
      dropZone,
      fileInput,
      el('div', { class: 'cam-find-quick' }, [snapBtn]),
      el('div', { class: 'nvx-field' }, [
        el('label', { class: 'nvx-label' }, [t('camera.find.eventSnapshotLabel')]),
        snapSel,
      ]),
      el('div', { class: 'nvx-field' }, [
        scopeRow,
        scopeHint,
      ]),
      advanced,
      el('div', {}, [searchBtn]),
      el('div', { class: 'nvx-note' }, [t('camera.find.note')]),
    ]);

    resultsCount = el('span', { class: 'nvx-sub mono' }, ['']);
    resultsEl = el('div', { class: 'nvx-find-results' }, [
      el('div', { class: 'panel empty-state' }, [
        icon('search', 26),
        el('div', {}, [t('camera.find.pickQueryTitle')]),
        el('div', { class: 'nvx-sub' }, [t('camera.find.pickQueryHint')]),
      ]),
    ]);

    const resultsPanel = el('div', { class: 'cam-find-right' }, [
      el('div', { class: 'nvx-card-head', style: { marginBottom: '8px' } }, [
        icon('users', 15),
        el('span', {}, [t('camera.find.results')]),
        el('span', { class: 'flex-spacer' }),
        resultsCount,
      ]),
      resultsEl,
    ]);

    statusBox = el('div', {});

    root.replaceChildren(el('div', { class: 'cam-find-layout' }, [
      statusBox,
      queryPanel,
      resultsPanel,
    ]));

    checkStatus();
    loadSnapshotOptions();
  }

  function applyParams(params) {
    if (!params || typeof params.get !== 'function' || destroyed) return;
    const key = params.toString();
    if (key === lastParamsKey) return;
    lastParamsKey = key;
    const eventId = params.get('event');
    if (eventId) {
      useEventQuery(eventId);
      return;
    }
    if (params.get('snapshot') === '1') {
      useCameraSnapshot();
    }
  }

  function startFromSnapshot() {
    if (destroyed) return;
    useCameraSnapshot();
  }

  function setCamera() {
    // Scope is fixed to the camera id captured at creation; page rebuilds on
    // camera navigation.
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    statusBox = null;
    queryPreview = null;
    queryMeta = null;
    cropMeta = null;
    cropClearBtn = null;
    fileInput = null;
    dropZone = null;
    snapSel = null;
    rangeSel = null;
    topKInput = null;
    scoreInput = null;
    scoreVal = null;
    searchBtn = null;
    resultsEl = null;
    resultsCount = null;
    allCamerasInput = null;
    scopeHint = null;
    query = null;
    root.replaceChildren();
  }

  buildUi();

  return { root, applyParams, startFromSnapshot, setCamera, destroy };
}
