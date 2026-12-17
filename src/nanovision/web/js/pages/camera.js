// Camera workspace page (#/camera/<id>): header with back link/status/enabled
// toggle/menu, Live | NVR Playback video area, and a fixed right panel with
// Alerts, Rules, Find and Settings tabs. The right panel is expanded by
// default (Alerts selected); query params: panel, mode, ts, event, draw,
// template.

import { t } from '../i18n.js';
import { api, mediaUrl } from '../api.js';
import { el, icon, toast } from '../ui.js';
import { state, setState, subscribe } from '../state.js';
import {
  PANEL_IDS, parseCameraRoute, ensureCameraStyles, apiErrorText, revHeaders,
  upsertCameraState, statusLabel, cameraStatusDot,
} from '../components/cameraShared.js';
import { createLiveView } from '../components/cameraLive.js';
import { createNvrView } from '../components/cameraNvr.js';
import { createRulesPanel } from '../components/cameraRules.js';
import { createFindPanel } from '../components/cameraFind.js';
import { createSettingsPanel } from '../components/cameraSettings.js';
import { createAlertsPanel } from '../components/cameraAlerts.js';
import { eventDetailModal } from '../components/modal.js';

export let title = t('camera.title');
if (typeof window !== 'undefined') {
  window.addEventListener('nv:locale-changed', () => {
    title = t('camera.title');
  });
}

const PANEL_DEFS = [
  { id: 'alerts', icon: 'bell', titleKey: 'camera.rail.alerts', create: createAlertsPanel },
  { id: 'rules', icon: 'rules', titleKey: 'camera.rail.rules', create: createRulesPanel },
  { id: 'find', icon: 'search', titleKey: 'camera.rail.find', create: createFindPanel },
  { id: 'settings', icon: 'settings', titleKey: 'camera.rail.settings', create: createSettingsPanel },
];

/* ---- page state ---- */
let containerEl = null;
let rootEl = null;
let destroyed = false;
let cameraId = '';
let cam = null;
let cameras = [];
let camerasLoaded = false;
let camerasLoadError = null;
let loadSeq = 0;
let paramsRef = new URLSearchParams();
let unsubs = [];

/* ---- DOM refs ---- */
let workspaceEl = null;
let videoHost = null;
let drawStageHost = null;
let sideEl = null;
let panelEl = null;
let panelBody = null;
let panelTitleEl = null;
let railEl = null;
let railBtns = new Map();
let railToggleBtn = null;
let headerNameEl = null;
let headerDotEl = null;
let headerStatusEl = null;
let headerLocEl = null;
let headerEnabledInput = null;
let headerMenu = null;
let menuBtn = null;
let menuDocHandler = null;
let menuKeyHandler = null;

/* ---- modes / panels ---- */
let currentMode = 'live';
let modeBtns = new Map();
let liveView = null;
let nvrView = null;
let panelInstances = new Map();
let activePanel = null;
let panelOpen = false;
let panelMaximized = false;
let lastEventModalId = null;

/* ------------------------------------------------------------- helpers ---- */

function normalizeParams(params) {
  if (params && typeof params.get === 'function') {
    try {
      return new URLSearchParams(params.toString());
    } catch {
      return new URLSearchParams();
    }
  }
  return parseCameraRoute().params;
}

function menuItem(label, iconName, onClick) {
  const b = el('button', { class: 'cam-menu-item', type: 'button', role: 'menuitem' }, [
    icon(iconName, 14), el('span', {}, [label]),
  ]);
  b.addEventListener('click', () => {
    closeMenu();
    onClick();
  });
  return b;
}

function statusTextFor(camera) {
  if (!camera) return statusLabel('offline');
  const st = camera.enabled === false ? 'disabled' : ((camera.status && camera.status.state) || 'offline');
  return statusLabel(st);
}

/* ------------------------------------------------------------ menu ------- */

function closeMenu() {
  if (headerMenu) headerMenu.hidden = true;
  if (menuBtn) menuBtn.setAttribute('aria-expanded', 'false');
  if (menuDocHandler) {
    document.removeEventListener('mousedown', menuDocHandler, true);
    menuDocHandler = null;
  }
  if (menuKeyHandler) {
    document.removeEventListener('keydown', menuKeyHandler, true);
    menuKeyHandler = null;
  }
}

function openMenu() {
  if (!headerMenu) return;
  headerMenu.hidden = false;
  if (menuBtn) menuBtn.setAttribute('aria-expanded', 'true');
  if (!menuDocHandler) {
    menuDocHandler = (e) => {
      if (!headerMenu) return;
      if (headerMenu.contains(e.target)) return;
      if (menuBtn && menuBtn.contains(e.target)) return;
      closeMenu();
    };
    document.addEventListener('mousedown', menuDocHandler, true);
  }
  if (!menuKeyHandler) {
    menuKeyHandler = (e) => {
      if (e.key === 'Escape') closeMenu();
    };
    document.addEventListener('keydown', menuKeyHandler, true);
  }
}

function toggleMenu() {
  if (!headerMenu) return;
  if (headerMenu.hidden) openMenu();
  else closeMenu();
}

/* ------------------------------------------------------------ header ----- */

function buildHeader() {
  const back = el('a', {
    class: 'btn btn-ghost btn-icon cam-back',
    href: '#/live',
    title: t('camera.header.back'),
    'aria-label': t('camera.header.back'),
  }, [icon('chevron', 16)]);

  headerNameEl = el('h1', { class: 'cam-title' }, [cam.name || cam.id]);
  headerDotEl = el('span', { class: 'cam-header-dot' }, [cameraStatusDot(cam)]);
  headerStatusEl = el('span', { class: 'nvx-sub cam-header-status' });
  headerLocEl = el('span', { class: 'nvx-sub cam-header-loc' });

  headerEnabledInput = el('input', { type: 'checkbox', 'aria-label': t('camera.header.enabledLabel') });
  headerEnabledInput.checked = cam.enabled !== false;
  headerEnabledInput.addEventListener('change', toggleEnabled);
  const enabledWrap = el('label', {
    class: 'nvx-switch-cell cam-enabled-toggle',
    title: t('camera.header.enabledLabel'),
  }, [
    el('span', { class: 'nvx-switch' }, [headerEnabledInput, el('span', { class: 'nvx-switch-ui' })]),
    el('span', { class: 'cam-enabled-label' }, [t('camera.header.enabled')]),
  ]);

  menuBtn = el('button', {
    class: 'btn btn-icon cam-menu-btn',
    type: 'button',
    title: t('camera.header.menu'),
    'aria-label': t('camera.header.menu'),
    'aria-haspopup': 'menu',
    'aria-expanded': 'false',
  }, [el('span', { class: 'cam-menu-dots', 'aria-hidden': 'true' }, ['⋯'])]);

  headerMenu = el('div', { class: 'cam-menu', role: 'menu', hidden: true }, [
    menuItem(t('camera.menu.live'), 'live', () => setMode('live')),
    menuItem(t('camera.menu.nvr'), 'play', () => setMode('nvr', paramsRef)),
    el('div', { class: 'cam-menu-sep', role: 'separator' }),
    menuItem(t('camera.menu.rules'), 'rules', () => openPanel('rules')),
    menuItem(t('camera.menu.find'), 'search', () => openFindWithSnapshot()),
    menuItem(t('camera.menu.settings'), 'settings', () => openPanel('settings')),
    el('div', { class: 'cam-menu-sep', role: 'separator' }),
    el('a', {
      class: 'cam-menu-item',
      href: mediaUrl(`/cameras/${encodeURIComponent(cameraId)}/snapshot.jpg`, { overlay: '1' }),
      target: '_blank',
      rel: 'noopener',
      role: 'menuitem',
    }, [icon('camera', 14), el('span', {}, [t('camera.menu.snapshot')])]),
    el('a', {
      class: 'cam-menu-item',
      href: `#/alerts?tab=history&camera=${encodeURIComponent(cameraId)}`,
      role: 'menuitem',
    }, [icon('external', 14), el('span', {}, [t('camera.menu.alerts')])]),
  ]);
  menuBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleMenu();
  });

  const titleRow = el('div', { class: 'cam-title-row' }, [
    headerNameEl,
    headerDotEl,
    headerStatusEl,
  ]);
  const metaRow = el('div', { class: 'cam-header-meta' }, [headerLocEl]);

  return el('header', { class: 'cam-header' }, [
    back,
    el('div', { class: 'cam-header-main' }, [titleRow, metaRow]),
    el('span', { class: 'flex-spacer' }),
    el('div', { class: 'cam-header-actions' }, [enabledWrap, menuBtn, headerMenu]),
  ]);
}

function syncHeader() {
  if (!cam || !headerNameEl) return;
  headerNameEl.textContent = cam.name || cam.id;
  if (headerDotEl) headerDotEl.replaceChildren(cameraStatusDot(cam));
  if (headerStatusEl) {
    headerStatusEl.textContent = statusTextFor(cam);
    headerStatusEl.title = (cam.status && cam.status.detail) || '';
  }
  if (headerLocEl) {
    headerLocEl.textContent = cam.location || '';
    headerLocEl.hidden = !cam.location;
  }
  if (headerEnabledInput) {
    const enabled = cam.enabled !== false;
    headerEnabledInput.checked = enabled;
    const label = enabled ? t('camera.header.disable') : t('camera.header.enable');
    headerEnabledInput.setAttribute('aria-label', label);
    headerEnabledInput.title = label;
  }
  try {
    document.title = `${cam.name || t('camera.title')} · NanoVision`;
  } catch { /* noop */ }
}

async function toggleEnabled() {
  if (!cam || !headerEnabledInput) return;
  const next = headerEnabledInput.checked;
  headerEnabledInput.disabled = true;
  try {
    const updated = await api.patch(
      `/cameras/${encodeURIComponent(cameraId)}`,
      { enabled: next },
      revHeaders(cam),
    );
    if (destroyed) return;
    if (updated && updated.id) {
      applyCameraUpdate(updated);
    } else {
      cam = { ...cam, enabled: next, revision: Number(cam.revision || 1) + 1 };
      upsertCameraState(cam);
      syncHeader();
      propagateCamera();
    }
    toast(next
      ? t('camera.header.enabledToast', { name: cam.name || cameraId })
      : t('camera.header.disabledToast', { name: cam.name || cameraId }), 'success');
  } catch (err) {
    headerEnabledInput.checked = !next;
    if (!destroyed) toast(apiErrorText(err), 'error');
  } finally {
    if (!destroyed && headerEnabledInput) headerEnabledInput.disabled = false;
  }
}

/* --------------------------------------------------------- camera update -- */

function propagateCamera() {
  if (liveView) liveView.setCamera(cam);
  if (nvrView) nvrView.setCamera(cam);
  for (const inst of panelInstances.values()) {
    try {
      if (inst.setCamera) inst.setCamera(cam);
    } catch { /* panel must not break the page */ }
  }
  syncHeader();
  updatePanelVisibility();
}

function applyCameraUpdate(updated) {
  if (!updated || !updated.id) return;
  cam = updated;
  upsertCameraState(updated);
  propagateCamera();
}

function onStateCameras() {
  if (destroyed || !camerasLoaded) return;
  const list = Array.isArray(state.cameras) ? state.cameras : [];
  cameras = list;
  const found = list.find((c) => c && c.id === cameraId) || null;
  if (found) {
    if (JSON.stringify(found) !== JSON.stringify(cam)) {
      cam = found;
      propagateCamera();
    }
    return;
  }
  if (cam) {
    cam = null;
    renderNotFound();
  }
}

/* ------------------------------------------------------------ workspaces -- */

function loadingCard() {
  return el('div', { class: 'nvx-page cam-page-wrap' }, [
    el('div', { class: 'panel cam-loading' }, [
      el('span', { class: 'spinner' }), el('span', {}, [t('camera.loading')]),
    ]),
  ]);
}

function clearViews() {
  closeMenu();
  if (liveView) {
    try { liveView.destroy(); } catch { /* noop */ }
    liveView = null;
  }
  if (nvrView) {
    try { nvrView.destroy(); } catch { /* noop */ }
    nvrView = null;
  }
  for (const inst of panelInstances.values()) {
    try { if (inst.destroy) inst.destroy(); } catch { /* noop */ }
  }
  panelInstances.clear();
  activePanel = null;
  panelOpen = false;
  workspaceEl = null;
  videoHost = null;
  drawStageHost = null;
  sideEl = null;
  panelMaximized = false;
  lastEventModalId = null;
  panelEl = null;
  panelBody = null;
  panelTitleEl = null;
  railEl = null;
  railBtns = new Map();
  railToggleBtn = null;
  headerNameEl = null;
  headerDotEl = null;
  headerStatusEl = null;
  headerLocEl = null;
  headerEnabledInput = null;
  headerMenu = null;
  menuBtn = null;
  modeBtns = new Map();
}

function renderNotFound() {
  if (!rootEl) return;
  clearViews();
  rootEl.replaceChildren(el('div', { class: 'nvx-page cam-empty-page' }, [
    el('div', { class: 'panel empty-state' }, [
      el('span', { class: 'empty-icon' }, [icon('camera', 34)]),
      el('h3', {}, [t('camera.notFoundTitle')]),
      el('p', {}, [t('camera.notFoundText', { id: cameraId || '—' })]),
      el('div', { class: 'nvx-empty-actions' }, [
        el('a', { class: 'btn btn-primary', href: '#/live' }, [t('camera.backToLive')]),
      ]),
    ]),
  ]));
  try { document.title = `${t('camera.title')} · NanoVision`; } catch { /* noop */ }
}

function renderLoadError() {
  if (!rootEl) return;
  clearViews();
  const retry = el('button', { class: 'btn btn-primary', type: 'button' }, [t('camera.common.retry')]);
  retry.addEventListener('click', () => {
    if (!rootEl) return;
    rootEl.replaceChildren(loadingCard());
    loadCamera();
  });
  rootEl.replaceChildren(el('div', { class: 'nvx-page cam-empty-page' }, [
    el('div', { class: 'panel empty-state' }, [
      el('span', { class: 'empty-icon' }, [icon('warning', 34)]),
      el('h3', {}, [t('camera.loadErrorTitle')]),
      el('p', {}, [camerasLoadError || t('camera.error.network')]),
      el('div', { class: 'nvx-empty-actions' }, [
        el('a', { class: 'btn btn-ghost', href: '#/live' }, [t('camera.backToLive')]),
        retry,
      ]),
    ]),
  ]));
}

/* ---- mode views ---- */

function setMode(mode, params = null) {
  if (destroyed || !videoHost) return;
  // Switching Live/NVR while the rules panel is drawing exits drawing mode.
  const rulesInst = panelInstances.get('rules');
  if (rulesInst && typeof rulesInst.cancelDrawing === 'function') {
    try { rulesInst.cancelDrawing(); } catch { /* noop */ }
  }
  const next = mode === 'nvr' ? 'nvr' : 'live';
  currentMode = next;
  for (const [m, b] of modeBtns) {
    const active = m === next;
    b.classList.toggle('active', active);
    b.setAttribute('aria-pressed', String(active));
  }
  if (liveView) {
    liveView.destroy();
    liveView = null;
  }
  if (nvrView) {
    nvrView.destroy();
    nvrView = null;
  }
  videoHost.replaceChildren();
  if (next === 'nvr') {
    nvrView = createNvrView({
      cameraId,
      camera: cam,
      openSettings: (opts) => openPanel('settings', opts),
    });
    videoHost.append(nvrView.root);
    if (params && typeof nvrView.applyParams === 'function') nvrView.applyParams(params);
  } else {
    liveView = createLiveView({
      cameraId,
      camera: cam,
      openSettings: () => openPanel('settings'),
    });
    videoHost.append(liveView.root);
  }
}

/* ---- panels ---- */

function panelCtx() {
  return {
    cameraId,
    camera: cam,
    getCamera: () => cam,
    getCameras: () => cameras,
    openPanel,
    openSettings: (opts) => openPanel('settings', opts),
    onCameraUpdated: (updated) => applyCameraUpdate(updated),
    setPanelMaximized: (on) => setPanelMaximized(on),
    isPanelMaximized: () => panelMaximized,
    getDrawHost: () => drawStageHost,
    setDrawingActive: (on) => setDrawingActive(on),
  };
}

/* Rule drawing stage: while active the main video area is replaced by the
   full-size snapshot zone editor (Rules panel controls it). */
function setDrawingActive(on) {
  if (!workspaceEl) return false;
  const active = Boolean(on);
  workspaceEl.classList.toggle('cam-drawing', active);
  if (drawStageHost) drawStageHost.hidden = !active;
  if (videoHost) videoHost.hidden = active;
  return active;
}

/* Maximized panel (used by the Rules "enlarge drawing" toggle): the side
   panel fills the workspace and the video area is hidden while active. */
function setPanelMaximized(on) {
  if (!workspaceEl) return false;
  panelMaximized = Boolean(on);
  workspaceEl.classList.toggle('cam-workspace-max', panelMaximized);
  return panelMaximized;
}

/* Find entry from the camera workspace: open the Find panel and prefill the
   current camera snapshot as the query image (the user then crops a person). */
function openFindWithSnapshot() {
  if (!sideEl) return;
  openPanel('find');
  const inst = panelInstances.get('find');
  if (inst && typeof inst.startFromSnapshot === 'function') {
    try { inst.startFromSnapshot(); } catch { /* noop */ }
  }
}

function ensurePanel(tab) {
  if (panelInstances.has(tab)) return panelInstances.get(tab);
  const def = PANEL_DEFS.find((d) => d.id === tab);
  if (!def || !panelBody) return null;
  let inst = null;
  try {
    inst = def.create(panelCtx());
  } catch (err) {
    console.error(`[camera] panel "${tab}" failed to render`, err);
    inst = {
      root: el('div', { class: 'cam-panel-error' }, [
        icon('warning', 16), el('span', {}, [apiErrorText(err)]),
      ]),
      destroy() {},
    };
  }
  inst.root.hidden = true;
  panelBody.append(inst.root);
  panelInstances.set(tab, inst);
  return inst;
}

function updatePanelVisibility() {
  if (!sideEl) return;
  sideEl.classList.toggle('collapsed', !panelOpen);
  if (panelEl) panelEl.hidden = !panelOpen;
  for (const [id, inst] of panelInstances) {
    if (inst && inst.root) inst.root.hidden = !(panelOpen && id === activePanel);
  }
  const def = PANEL_DEFS.find((d) => d.id === activePanel);
  if (panelTitleEl) panelTitleEl.textContent = def ? t(def.titleKey) : '';
  for (const [id, btn] of railBtns) {
    const active = id === activePanel;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  }
  if (railToggleBtn) {
    const label = panelOpen ? t('camera.panel.collapse') : t('camera.panel.expand');
    railToggleBtn.title = label;
    railToggleBtn.setAttribute('aria-label', label);
    railToggleBtn.classList.toggle('open', panelOpen);
    railToggleBtn.replaceChildren(icon(panelOpen ? 'contract' : 'expand', 15));
  }
}

function openPanel(tab, opts = {}) {
  if (!PANEL_IDS.includes(tab) || !sideEl) return;
  const wasOpenSame = panelOpen && activePanel === tab;
  const forceShow = !!(opts && opts.forceShow);
  if (panelOpen && activePanel && activePanel !== tab) {
    const prev = panelInstances.get(activePanel);
    if (prev && prev.onHide) {
      try { prev.onHide(); } catch { /* noop */ }
    }
    setPanelMaximized(false);
  }
  panelOpen = true;
  activePanel = tab;
  const inst = ensurePanel(tab);
  updatePanelVisibility();
  if (inst && inst.onShow && (!wasOpenSame || forceShow)) {
    try { inst.onShow(); } catch { /* noop */ }
  }
  if (opts && opts.nvr && tab === 'settings' && inst && typeof inst.focusNvr === 'function') {
    setTimeout(() => {
      if (!destroyed && inst) inst.focusNvr();
    }, 30);
  }
}

function togglePanel() {
  if (!sideEl) return;
  if (panelOpen) {
    if (activePanel) {
      const prev = panelInstances.get(activePanel);
      if (prev && prev.onHide) {
        try { prev.onHide(); } catch { /* noop */ }
      }
    }
    panelOpen = false;
    setPanelMaximized(false);
    updatePanelVisibility();
    return;
  }
  panelOpen = true;
  if (!activePanel) activePanel = 'rules';
  const inst = ensurePanel(activePanel);
  updatePanelVisibility();
  if (inst && inst.onShow) {
    try { inst.onShow(); } catch { /* noop */ }
  }
}

function buildRail() {
  railBtns = new Map();
  const buttons = PANEL_DEFS.map((def) => {
    const label = t(def.titleKey);
    const b = el('button', {
      class: 'cam-rail-btn',
      type: 'button',
      title: label,
      'aria-label': label,
      'aria-pressed': 'false',
      dataset: { panel: def.id },
    }, [icon(def.icon, 18)]);
    b.addEventListener('click', () => {
      if (panelOpen && activePanel === def.id) togglePanel();
      else openPanel(def.id);
    });
    railBtns.set(def.id, b);
    return b;
  });
  railToggleBtn = el('button', {
    class: 'btn btn-icon btn-ghost cam-rail-toggle',
    type: 'button',
    title: t('camera.panel.expand'),
    'aria-label': t('camera.panel.expand'),
  }, [icon('expand', 15)]);
  railToggleBtn.addEventListener('click', togglePanel);
  return el('aside', {
    class: 'cam-rail',
    'aria-label': t('camera.rail.aria'),
  }, [
    ...buttons,
    el('span', { class: 'flex-spacer' }),
    railToggleBtn,
  ]);
}

function buildPanel() {
  panelTitleEl = el('span', { class: 'cam-panel-title' }, [t('camera.panel.title')]);
  const collapseBtn = el('button', {
    class: 'btn btn-icon btn-ghost cam-panel-collapse',
    type: 'button',
    title: t('camera.panel.collapse'),
    'aria-label': t('camera.panel.collapse'),
  }, [icon('close', 15)]);
  collapseBtn.addEventListener('click', () => {
    if (panelOpen) togglePanel();
  });
  panelBody = el('div', { class: 'cam-panel-body' });
  return el('section', {
    class: 'cam-panel',
    'aria-label': t('camera.panel.aria'),
    hidden: true,
  }, [
    el('div', { class: 'cam-panel-head' }, [panelTitleEl, el('span', { class: 'flex-spacer' }), collapseBtn]),
    panelBody,
  ]);
}

/* ---- route params ---- */

function computeWanted(params) {
  const panelParam = params.get('panel');
  const draw = params.get('draw') === '1';
  const eventParam = params.get('event');
  const tsParam = params.get('ts');
  const modeParam = params.get('mode');
  let wantedPanel = null;
  if (panelParam && PANEL_IDS.includes(panelParam)) wantedPanel = panelParam;
  else if (draw) wantedPanel = 'rules';
  void tsParam;
  let wantedMode = null;
  if (modeParam === 'nvr') wantedMode = 'nvr';
  else if (modeParam === 'live') wantedMode = 'live';
  return { wantedPanel, wantedMode, eventParam, panelParam };
}

function openEventModalFromParam(eventId) {
  if (!eventId || eventId === lastEventModalId) return;
  lastEventModalId = eventId;
  api.get(`/events/${encodeURIComponent(eventId)}`).then((res) => {
    if (destroyed) return;
    const ev = res && res.event ? res.event : res;
    if (ev && ev.id) eventDetailModal(ev);
  }).catch(() => {
    // Unknown event id in a deep link: stay on the camera workspace.
  });
}

function applyRouteParams(params, initial = false) {
  if (!workspaceEl) return;
  const { wantedPanel, wantedMode, eventParam, panelParam } = computeWanted(params);
  if (!initial && wantedMode && wantedMode !== currentMode) {
    setMode(wantedMode, null);
  }
  if (wantedPanel) {
    openPanel(wantedPanel, { forceShow: initial });
  } else if (initial || !panelOpen || activePanel !== 'alerts') {
    // The camera workspace always has its right panel expanded by default
    // with the alerts list; explicit ?panel=... routes win, while navigation
    // to a plain camera route (e.g. from a Live tile) lands on Alerts.
    openPanel('alerts', { forceShow: initial });
  }
  if (activePanel) {
    const inst = ensurePanel(activePanel);
    if (inst && inst.applyParams) {
      try { inst.applyParams(params); } catch (err) { console.error('[camera] panel params failed', err); }
    }
  }
  if (currentMode === 'nvr' && nvrView && nvrView.applyParams) {
    try { nvrView.applyParams(params); } catch (err) { console.error('[camera] nvr params failed', err); }
  }
  // Legacy events deep links (?panel=events&event=<id>) and plain ?event=<id>
  // open the shared event detail modal over the workspace; Find deep links
  // (?panel=find&event=<id>) keep the event for the Find query instead.
  if (eventParam && panelParam !== 'find') {
    openEventModalFromParam(eventParam);
  }
}

/* ---- workspace build ---- */

function renderWorkspace() {
  if (!rootEl || !cam) return;
  clearViews();
  rootEl.replaceChildren();

  paramsRef = paramsRef instanceof URLSearchParams ? paramsRef : new URLSearchParams();
  const { wantedPanel, wantedMode } = computeWanted(paramsRef);
  panelOpen = true;
  activePanel = wantedPanel || 'alerts';
  currentMode = wantedMode || 'live';

  // Header
  const header = buildHeader();
  rootEl.append(header);

  // Mode bar + video
  const seg = el('div', { class: 'cam-seg cam-mode-seg', role: 'group', 'aria-label': t('camera.mode.aria') });
  modeBtns = new Map();
  for (const [m, labelKey, iconName] of [
    ['live', 'camera.mode.live', 'live'],
    ['nvr', 'camera.mode.nvr', 'play'],
  ]) {
    const b = el('button', { class: 'cam-seg-btn', type: 'button', 'aria-pressed': 'false' }, [
      icon(iconName, 14), el('span', {}, [t(labelKey)]),
    ]);
    b.addEventListener('click', () => {
      if (currentMode !== m) setMode(m, m === 'nvr' ? paramsRef : null);
    });
    modeBtns.set(m, b);
    seg.append(b);
  }
  const findEntryBtn = el('button', {
    class: 'btn btn-sm cam-find-entry',
    type: 'button',
    title: t('camera.find.entryTitle'),
  }, [icon('search', 14), el('span', {}, [t('camera.find.entry')])]);
  findEntryBtn.addEventListener('click', () => openFindWithSnapshot());
  const modeBar = el('div', { class: 'cam-mode-bar' }, [
    seg,
    el('span', { class: 'flex-spacer' }),
    findEntryBtn,
  ]);

  videoHost = el('div', { class: 'cam-video-host' });
  drawStageHost = el('div', { class: 'cam-draw-stage', hidden: true });
  const main = el('section', { class: 'cam-main' }, [modeBar, videoHost, drawStageHost]);

  panelEl = buildPanel();
  railEl = buildRail();
  sideEl = el('div', { class: 'cam-side' }, [panelEl, railEl]);

  workspaceEl = el('div', { class: 'cam-workspace' }, [main, sideEl]);
  rootEl.append(workspaceEl);

  syncHeader();
  updatePanelVisibility();
  // Build the initial mode view (no params yet; applyRouteParams handles them once).
  setMode(currentMode, null);
  updatePanelVisibility();
  applyRouteParams(paramsRef, true);
}

/* ---- data loading ---- */

async function loadCamera() {
  const seq = ++loadSeq;
  camerasLoadError = null;
  camerasLoaded = false;
  let list = [];
  let fetchFailed = false;
  try {
    const res = await api.get('/cameras');
    list = (res && res.items) || [];
  } catch (err) {
    if (destroyed || seq !== loadSeq) return;
    fetchFailed = true;
    camerasLoadError = apiErrorText(err);
    list = Array.isArray(state.cameras) ? state.cameras.slice() : [];
  }
  if (destroyed || seq !== loadSeq) return;
  cameras = list;
  if (!fetchFailed) {
    try { setState({ cameras: list }); } catch { /* noop */ }
  }
  // Rules are refreshed in the background; the rules panel also loads them.
  api.get('/rules').then((rres) => {
    if (destroyed) return;
    if (rres && Array.isArray(rres.items)) {
      try { setState({ rules: rres.items }); } catch { /* noop */ }
    }
  }).catch(() => {});

  cam = cameras.find((c) => c && c.id === cameraId) || null;
  camerasLoaded = true;
  if (!cam) {
    if (fetchFailed) renderLoadError();
    else renderNotFound();
    return;
  }
  renderWorkspace();
}

/* ------------------------------------------------------------- lifecycle -- */

export function render(container, params) {
  ensureCameraStyles();
  destroyed = false;
  loadSeq += 1;
  containerEl = (container && container.nodeType) ? container : document.getElementById('page');
  if (!containerEl) return;

  const route = parseCameraRoute();
  cameraId = route.id;
  paramsRef = normalizeParams(params);
  if (!paramsRef.toString() && route.params.toString()) paramsRef = route.params;

  cam = null;
  cameras = [];
  camerasLoaded = false;
  camerasLoadError = null;
  panelInstances = new Map();
  activePanel = null;
  panelOpen = false;
  currentMode = 'live';
  liveView = null;
  nvrView = null;

  containerEl.replaceChildren();
  rootEl = el('div', { class: 'cam-page-wrap' });
  containerEl.append(rootEl);
  rootEl.replaceChildren(loadingCard());

  for (const u of unsubs) {
    try { u(); } catch { /* noop */ }
  }
  unsubs = [subscribe('cameras', onStateCameras)];

  loadCamera();
}

export function onRouteParams(params) {
  if (destroyed) return;
  const route = parseCameraRoute();
  if (route.id !== cameraId) {
    teardownViews();
    render(containerEl, params);
    return;
  }
  paramsRef = normalizeParams(params);
  if (!paramsRef.toString() && route.params.toString()) paramsRef = route.params;
  if (workspaceEl) applyRouteParams(paramsRef, false);
}

function teardownViews() {
  loadSeq += 1;
  clearViews();
  for (const u of unsubs) {
    try { u(); } catch { /* noop */ }
  }
  unsubs = [];
}

export function destroy() {
  destroyed = true;
  teardownViews();
  closeMenu();
  if (rootEl) {
    rootEl.replaceChildren();
    rootEl.remove();
    rootEl = null;
  }
  containerEl = null;
  cam = null;
  cameras = [];
  camerasLoaded = false;
  paramsRef = new URLSearchParams();
}

