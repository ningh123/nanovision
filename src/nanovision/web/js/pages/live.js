// Live wall page: video-first MJPEG tile grid. The wall fills the
// route; there is no right sidebar, no bottom alarm rail, no tile footer and
// no Customize drawer. Alerts are rendered in-place on the affected camera's
// tile (components/banner.js): top alert strips + severity border glow.
//
// Toolbar: layout picker, pause, camera filter, visible/enabled count.
// Tiles: name + status top-left, toolbar buttons revealed on hover/focus,
// whole-tile click opens the camera workspace. Keyboard: arrows move focus,
// `f` fullscreen, `p` pause.
//
// System info (device/model/uptime/storage) lives in the topbar hover card
// (main.js); per-camera metrics live in the camera workspace Metrics panel.

import { state, setState, subscribe } from '../state.js';
import { el, icon as uiIcon, toast, debounce } from '../ui.js';
import { t } from '../i18n.js';
import { createTile } from '../components/tile.js';
import { refreshInitialData } from '../boot.js';
import { openModal } from '../components/modal.js';

export const id = 'live';
export const title = 'Live';
export const icon = 'live';

let pageEl = null;
let grid = null;
let scrollBox = null;
let statusBox = null;
let skeletonBox = null;
let layoutSel = null;
let pauseBtn = null;
let filterInput = null;
let countEl = null;

let tiles = new Map();
let unsubs = [];
let resizeObs = null;
let keyHandler = null;
let destroyedFlag = false;
let currentFilter = '';
let curCols = 1;

// ---- route entry point -----------------------------------------------------

/** Route entry point. */
export function render(container, params = new URLSearchParams()) {
  void params;
  destroyedFlag = false;
  tiles = new Map();
  unsubs = [];
  currentFilter = '';
  container.innerHTML = '';

  // ---- toolbar -------------------------------------------------------------
  layoutSel = el('select', {
    class: 'input input-sm',
    title: t('live.toolbar.layout'),
    'aria-label': t('live.toolbar.layout'),
  }, [
    el('option', { value: 'auto' }, [t('live.toolbar.layout_auto')]),
    el('option', { value: '1' }, ['1 × 1']),
    el('option', { value: '4' }, ['2 × 2']),
    el('option', { value: '9' }, ['3 × 3']),
    el('option', { value: '16' }, ['4 × 4']),
  ]);
  layoutSel.value = state.wallLayout;
  layoutSel.addEventListener('change', () => setState({ wallLayout: layoutSel.value }));

  pauseBtn = el('button', { class: 'btn btn-icon', type: 'button' });
  pauseBtn.addEventListener('click', togglePause);

  filterInput = el('input', {
    class: 'input input-sm wall-filter',
    type: 'search',
    placeholder: t('live.toolbar.filter_placeholder'),
    'aria-label': t('live.toolbar.filter_aria'),
    spellcheck: 'false',
  });
  const debouncedFilter = debounce(() => applyFilter(filterInput.value), 180);
  filterInput.addEventListener('input', debouncedFilter);

  countEl = el('span', {
    class: 'chip-count mono',
    title: t('live.toolbar.count_title'),
  }, ['0 / 0']);

  const toolbar = el('div', { class: 'wall-toolbar' }, [
    layoutSel,
    pauseBtn,
    el('span', { class: 'toolbar-sep' }),
    filterInput,
    countEl,
    el('span', { class: 'flex-spacer' }),
  ]);

  // ---- wall grid / status cards --------------------------------------------
  grid = el('div', { class: 'wall-grid' });
  skeletonBox = el('div', { class: 'wall-skeletons' }, [
    el('div', { class: 'tile-skeleton skeleton' }),
    el('div', { class: 'tile-skeleton skeleton' }),
    el('div', { class: 'tile-skeleton skeleton' }),
    el('div', { class: 'tile-skeleton skeleton' }),
  ]);
  statusBox = el('div', { class: 'wall-status' });
  scrollBox = el('div', { class: 'wall-scroll' }, [grid, statusBox, skeletonBox]);

  pageEl = el('div', { class: 'live-page' }, [toolbar, scrollBox]);
  container.appendChild(pageEl);

  updatePauseBtn();
  syncCameras();
  layoutGrid();
  renderStatusCard();

  if (!state.booted) showSkeletons(true);

  // ---- subscriptions -------------------------------------------------------
  unsubs.push(subscribe('cameras', () => {
    syncCameras();
    layoutGrid();
    renderStatusCard();
  }));
  unsubs.push(subscribe('openEvents', () => {
    syncEvents();
  }));
  unsubs.push(subscribe('wallLayout', () => {
    if (layoutSel) layoutSel.value = state.wallLayout;
    layoutGrid();
  }));
  unsubs.push(subscribe('paused', () => {
    for (const tile of tiles.values()) tile.setPaused(state.paused);
    updatePauseBtn();
  }));
  unsubs.push(subscribe('booted', () => {
    showSkeletons(false);
    layoutGrid();
    renderStatusCard();
  }));
  unsubs.push(subscribe('bootError', renderStatusCard));
  unsubs.push(subscribe('booting', renderStatusCard));
  unsubs.push(subscribe('wsStatus', () => renderStatusCard()));

  // ---- resize + keyboard ---------------------------------------------------
  if (typeof ResizeObserver === 'function') {
    resizeObs = new ResizeObserver(() => layoutGrid());
    resizeObs.observe(scrollBox);
  }
  keyHandler = onKey;
  document.addEventListener('keydown', keyHandler);
}

/** Called by the router when the hash changes while live is already mounted. */
export function onRouteParams(params) {
  // Live has no route parameters; kept for the router page contract.
  void params;
}

export function destroy() {
  destroyedFlag = true;
  for (const u of unsubs) {
    try {
      u();
    } catch {
      // Ignore.
    }
  }
  unsubs = [];
  if (resizeObs) {
    resizeObs.disconnect();
    resizeObs = null;
  }
  if (keyHandler) {
    document.removeEventListener('keydown', keyHandler);
    keyHandler = null;
  }
  for (const tile of tiles.values()) tile.destroy();
  tiles = new Map();
  if (pageEl) {
    pageEl.remove();
    pageEl = null;
  }
  grid = null;
  scrollBox = null;
  statusBox = null;
  skeletonBox = null;
  layoutSel = null;
  pauseBtn = null;
  filterInput = null;
  countEl = null;
}

// ---- pause / layout / filter -------------------------------------------------

function updatePauseBtn() {
  if (!pauseBtn) return;
  pauseBtn.innerHTML = '';
  pauseBtn.append(uiIcon(state.paused ? 'play' : 'pause', 15));
  const label = state.paused ? t('live.toolbar.resume') : t('live.toolbar.pause');
  pauseBtn.title = label;
  pauseBtn.setAttribute('aria-label', label);
  pauseBtn.setAttribute('aria-pressed', String(state.paused));
  pauseBtn.classList.toggle('active', state.paused);
}

function togglePause() {
  setState({ paused: !state.paused });
}

function showSkeletons(show) {
  if (skeletonBox) skeletonBox.hidden = !show;
}

// ---- startup cards (boot / error / zero cameras) -----------------------------

function renderStatusCard() {
  if (!statusBox || destroyedFlag) return;
  const totalCount = state.cameras.length;
  const enabledCount = state.cameras.filter((c) => c && c.enabled !== false).length;
  const needCard = !state.booted || state.bootError ||
    (state.booted && !state.bootError && totalCount === 0) ||
    (state.booted && !state.bootError && totalCount > 0 && enabledCount === 0);
  statusBox.innerHTML = '';
  statusBox.hidden = !needCard;
  grid.style.display = needCard ? 'none' : '';
  if (!needCard) return;

  if (!state.booted) {
    statusBox.append(buildBootPanel());
    return;
  }
  if (state.bootError) {
    statusBox.append(buildErrorCard());
    return;
  }
  if (totalCount === 0) {
    statusBox.append(buildCtaCard());
    return;
  }
  if (enabledCount === 0) {
    statusBox.append(buildNoEnabledCard());
  }
}

function buildNoEnabledCard() {
  const settingsBtn = el('a', { class: 'btn btn-primary', href: '#/settings?tab=cameras' }, [t('live.no_enabled.action')]);
  return el('div', { class: 'boot-panel' }, [
    el('div', { class: 'boot-card' }, [
      el('span', { class: 'boot-logo' }, [uiIcon('cameras', 30)]),
      el('h3', {}, [t('live.no_enabled.title')]),
      el('p', { class: 'text-muted' }, [t('live.no_enabled.body')]),
      el('div', { class: 'cta-actions' }, [settingsBtn]),
    ]),
  ]);
}

function buildBootPanel() {
  const wsLabel = state.wsStatus === 'open'
    ? t('topbar.conn_connected')
    : state.wsStatus === 'reconnecting'
      ? t('topbar.conn_reconnecting')
      : t('common.connecting');
  const restState = state.booting
    ? t('live.boot.rest_booting')
    : state.bootError
      ? t('live.boot.rest_unreachable')
      : t('live.boot.rest_waiting');
  return el('div', { class: 'boot-panel' }, [
    el('div', { class: 'boot-card', role: 'status' }, [
      el('div', { class: 'boot-logo' }, [uiIcon('live', 30)]),
      el('h3', {}, [t('live.boot.title')]),
      el('div', { class: 'boot-rows' }, [
        el('div', { class: 'boot-row' }, [
          el('span', { class: 'k' }, [t('live.boot.rest_label')]),
          el('span', { class: state.booting ? 'v boot-warn' : 'v' }, [restState]),
        ]),
        el('div', { class: 'boot-row' }, [
          el('span', { class: 'k' }, [t('live.boot.ws_label')]),
          el('span', { class: state.wsStatus === 'open' ? 'v boot-ok' : 'v boot-warn' }, [wsLabel]),
        ]),
      ]),
      el('div', { class: 'spinner' }),
    ]),
  ]);
}

function buildErrorCard() {
  const retryBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('common.retry')]);
  retryBtn.addEventListener('click', () => {
    retryBtn.disabled = true;
    retryBtn.textContent = t('common.retrying');
    refreshInitialData();
  });
  return el('div', { class: 'boot-panel' }, [
    el('div', { class: 'boot-card', role: 'alert' }, [
      el('span', { class: 'boot-error-icon' }, [uiIcon('warning', 30)]),
      el('h3', {}, [t('live.boot.error_title')]),
      el('p', { class: 'text-muted' }, [String(state.bootError || t('live.boot.network_error'))]),
      el('p', { class: 'text-muted boot-sub' }, [t('live.boot.error_sub')]),
      retryBtn,
    ]),
  ]);
}

function buildCtaCard() {
  const addBtn = el('a', { class: 'btn btn-primary', href: '#/settings?tab=cameras&add=1' }, [t('live.cta.add_camera')]);
  const docsBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('common.docs')]);
  docsBtn.addEventListener('click', () => {
    try {
      openModal({
        title: t('live.docs.title'),
        width: '520px',
        content: el('div', { class: 'nvx-confirm-text' }, [
          el('p', {}, [t('live.docs.intro')]),
          el('p', {}, [t('live.docs.quick_start')]),
          el('p', {}, ['• ', el('strong', {}, [t('live.cta.add_camera')]), ' — ', t('live.docs.item_add')]),
          el('p', {}, [
            el('span', { class: 'mono' }, ['nanovision serve']),
            t('live.docs.item_cli_after'),
          ]),
          el('p', {}, [t('live.docs.item_draw')]),
        ]),
        actions: [{ label: t('common.close'), kind: 'ghost' }],
      });
    } catch {
      toast(t('live.docs.title'), 'info', 3000);
    }
  });
  return el('div', { class: 'boot-panel' }, [
    el('div', { class: 'boot-card' }, [
      el('span', { class: 'boot-logo' }, [uiIcon('cameras', 30)]),
      el('h3', {}, [t('live.cta.title')]),
      el('p', { class: 'text-muted' }, [t('live.cta.body')]),
      el('div', { class: 'cta-actions' }, [addBtn, docsBtn]),
    ]),
  ]);
}

// ---- camera sync / layout ----------------------------------------------------

function syncCameras() {
  if (!grid || destroyedFlag) return;
  const enabled = state.cameras
    .filter((c) => c && c.enabled !== false)
    .sort((a, b) => String(a.name || '').localeCompare(String(b.name || ''), undefined, { sensitivity: 'base' }));

  const seen = new Set();
  for (const cam of enabled) {
    seen.add(cam.id);
    let tile = tiles.get(cam.id);
    if (!tile) {
      tile = createTile(cam, { zonesOverlayDefault: true });
      tiles.set(cam.id, tile);
    } else {
      tile.update(cam);
    }
    grid.appendChild(tile.root); // re-append keeps DOM order == sorted order
  }
  for (const [cid, tile] of Array.from(tiles)) {
    if (!seen.has(cid)) {
      tile.destroy();
      tiles.delete(cid);
    }
  }
  syncEvents();
  showSkeletons(false);
  applyFilter(currentFilter);
}

function syncEvents() {
  if (destroyedFlag) return;
  const byCam = new Map();
  for (const ev of state.openEvents.values()) {
    if (!ev || !ev.camera_id) continue;
    if (!byCam.has(ev.camera_id)) byCam.set(ev.camera_id, []);
    byCam.get(ev.camera_id).push(ev);
  }
  for (const [cid, tile] of tiles) {
    tile.syncAlerts(byCam.get(cid) || []);
  }
}

function applyFilter(q) {
  if (!grid) return;
  currentFilter = String(q || '').trim().toLowerCase();
  for (const tile of tiles.values()) {
    const c = tile.getCamera();
    const hay = `${c.name || ''} ${c.location || ''} ${(c.tags || []).join(' ')} ${c.id}`.toLowerCase();
    tile.root.hidden = currentFilter !== '' && !hay.includes(currentFilter);
  }
  layoutGrid();
}

function layoutGrid() {
  if (!grid || !scrollBox || destroyedFlag) return;
  const visible = [];
  for (const tile of tiles.values()) if (!tile.root.hidden) visible.push(tile);
  const n = visible.length;
  const enabledCount = state.cameras.filter((c) => c && c.enabled !== false).length;
  if (countEl) countEl.textContent = `${n} / ${enabledCount}`;
  if (n === 0 || renderStatusCardNeedsSpace()) {
    grid.style.display = 'none';
    return;
  }
  grid.style.display = 'grid';

  // Fixed 16:9 tiles sized to fit the available area — never stretched to
  // fill the wall. Tiles are anchored to the top-left of the wall instead of
  // floating in the middle when there are only a few cameras.
  const gap = 10;
  const pad = 12;
  const viewW = Math.max(120, (scrollBox.clientWidth || 1280) - pad * 2);
  const viewH = Math.max(120, (scrollBox.clientHeight || 720) - pad * 2);

  let cols;
  if (state.wallLayout === 'auto') {
    // Square-ish gallery layout by count (2 cameras side by side, 3–4 in 2×2,
    // 5–9 in 3×3, ...); collapse columns on very narrow viewports.
    cols = Math.max(1, Math.ceil(Math.sqrt(n)));
    while (cols > 1 && (viewW - (cols - 1) * gap) / cols < 220) cols -= 1;
  } else {
    const side = Math.round(Math.sqrt(Math.max(1, Number(state.wallLayout) || 1)));
    cols = Math.max(1, Math.min(n, side));
  }
  const rows = Math.max(1, Math.ceil(n / cols));
  const maxByWidth = (viewW - (cols - 1) * gap) / cols;
  const maxByHeight = ((viewH - (rows - 1) * gap) / rows) * (16 / 9);
  const tileW = Math.max(120, Math.floor(Math.min(maxByWidth, maxByHeight)));
  const tileH = Math.max(68, Math.round((tileW * 9) / 16));
  curCols = cols;
  grid.style.gridTemplateColumns = `repeat(${cols}, ${tileW}px)`;
  grid.style.gridTemplateRows = 'none';
  grid.style.gridAutoRows = `${tileH}px`;
  grid.style.justifyContent = 'start';
  grid.style.alignContent = 'start';
}

function renderStatusCardNeedsSpace() {
  if (!statusBox || statusBox.hidden) return false;
  const total = state.cameras.length;
  const enabled = state.cameras.filter((c) => c && c.enabled !== false).length;
  return !state.booted || Boolean(state.bootError) ||
    (state.booted && !state.bootError && (total === 0 || enabled === 0));
}

// ---- keyboard ---------------------------------------------------------------

function onKey(e) {
  if (destroyedFlag) return;
  if (document.querySelector('.nv-overlay, .modal-overlay')) return; // open dialogs handle Esc themselves
  const tag = e.target && e.target.tagName;
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || (e.target && e.target.isContentEditable)) return;

  if (e.key === 'p' || e.key === 'P') {
    togglePause();
    return;
  }
  if (e.key === 'f' || e.key === 'F') {
    const tile = focusedTile();
    if (tile) {
      e.preventDefault();
      tile.requestFullscreen();
    }
    return;
  }
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft' || e.key === 'ArrowUp' || e.key === 'ArrowDown') {
    moveFocus(e);
  }
}

function focusedTile() {
  const a = document.activeElement;
  if (!a || !a.classList || !a.classList.contains('tile')) return null;
  for (const tile of tiles.values()) if (tile.root === a) return tile;
  return null;
}

function moveFocus(e) {
  if (!grid) return;
  const arr = Array.from(grid.querySelectorAll('.tile:not([hidden])'));
  if (!arr.length) return;
  let i = arr.indexOf(document.activeElement);
  if (i < 0) {
    e.preventDefault();
    arr[0].focus();
    return;
  }
  let j = i;
  if (e.key === 'ArrowRight') j = i + 1;
  else if (e.key === 'ArrowLeft') j = i - 1;
  else if (e.key === 'ArrowDown') j = i + curCols;
  else if (e.key === 'ArrowUp') j = i - curCols;
  else return;
  e.preventDefault();
  j = Math.max(0, Math.min(arr.length - 1, j));
  const next = arr[j];
  if (next) {
    next.scrollIntoView({ block: 'nearest' });
    next.focus();
  }
}
