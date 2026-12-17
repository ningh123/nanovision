// NanoVision app shell: split sidebar navigation, compact topbar, hash router
// with legacy redirects, WebSocket wiring, system-info polling, alarm sound
// and locale switching.

import { state, setState, subscribe } from './state.js';
import { api } from './api.js';
import { connectWs, reconnectNow } from './ws.js';
import { el, icon, toast, humanDuration, humanBytes } from './ui.js';
import { refreshInitialData } from './boot.js';
import { t, setLocale, getLocalePref, onLocaleChange } from './i18n.js';
import * as livePage from './pages/live.js';
// Page modules are imported statically (and cached below) so route changes
// never fetch JavaScript while the Live wall is open: Chrome caps HTTP/1.1
// connections per origin at 6, and lazy import()/REST requests would starve
// behind a wall of streaming tiles. Static module graph loading happens before
// boot (before any tile stream starts).
import * as alertsPage from './pages/alerts.js';
import * as settingsPage from './pages/settings.js';
import * as cameraPage from './pages/camera.js';

// Top-level navigation: Live + Alerts at the top, Settings at the bottom.
const NAV_META = [
  { key: 'live', href: '#/live', icon: 'live', labelKey: 'nav.live' },
  { key: 'alerts', href: '#/alerts', icon: 'bell', labelKey: 'nav.alerts' },
  { key: 'settings', href: '#/settings', icon: 'settings', labelKey: 'nav.settings' },
];

const ROUTE_META = {
  live: { titleKey: 'nav.live' },
  alerts: { titleKey: 'nav.alerts' },
  settings: { titleKey: 'nav.settings' },
  camera: { titleKey: 'nav.camera' },
};

const PAGE_KEYS = new Set(Object.keys(ROUTE_META));
const NAV_ACTIVE = { live: 'live', alerts: 'alerts', settings: 'settings', camera: 'live' };

const moduleCache = new Map([
  ['live', livePage],
  ['alerts', alertsPage],
  ['settings', settingsPage],
  ['camera', cameraPage],
]);
const warnedMissing = new Set();

let current = null; // { key, routeKey, cameraId, page, params, hash }
let lastParsed = null;
let navSeq = 0; // guards against races while a dynamic page module loads
let lastLoadError = null;

let navItems = new Map(); // route key -> <a>
let navLabels = new Map(); // route key -> <span>
let eventsBadge = null;
let sysChip = null;
let sysChipText = null;
let sysWrap = null;
let sysPop = null;
let sysOpen = false;
let sysCloseTimer = null;
let sysStorage = null;
let sysStorageAt = 0;
let sysStorageLoading = false;
let sysStorageError = null;
let connDot = null;
let wsRetryBtn = null;
let bellBtn = null;
let pageTitle = null;
let langSelect = null;
let langAutoOption = null;
let collapseBtn = null;
let collapseLabel = null;
let sidebarEl = null;
let audioCtx = null;

// ---- shell -----------------------------------------------------------------

function buildShell() {
  const app = document.getElementById('app');
  if (!app) return;

  const logo = el('span', { class: 'brand-logo', 'aria-hidden': 'true' });
  logo.innerHTML =
    '<svg viewBox="0 0 24 24" width="26" height="26" fill="none">' +
    '<rect x="1.5" y="1.5" width="21" height="21" rx="5.5" stroke="#3b82f6" stroke-width="1.6"/>' +
    '<path d="M4.5 12s3-5 7.5-5 7.5 5 7.5 5-3 5-7.5 5-7.5-5-7.5-5Z" stroke="#60a5fa" stroke-width="1.6"/>' +
    '<circle cx="12" cy="12" r="2.4" fill="#60a5fa"/></svg>';

  const brand = el('div', { class: 'brand' }, [
    logo,
    el('span', { class: 'brand-text' }, ['NanoVision']),
  ]);

  const buildNavItem = (meta) => {
    const label = el('span', { class: 'nav-label' }, [t(meta.labelKey)]);
    const badge = meta.key === 'alerts' ? el('span', { class: 'nav-badge mono', hidden: true }) : null;
    const item = el('a', {
      class: 'nav-item',
      href: meta.href,
      title: t(meta.labelKey),
      dataset: { route: meta.key },
    }, [icon(meta.icon, 19), label, badge]);
    navLabels.set(meta.key, label);
    navItems.set(meta.key, item);
    if (badge) eventsBadge = badge;
    return item;
  };

  const navMain = el('nav', { class: 'nav nav-main', 'aria-label': t('nav.main_aria') }, [
    buildNavItem(NAV_META[0]),
    buildNavItem(NAV_META[1]),
  ]);

  collapseLabel = el('span', { class: 'nav-label' }, [t('nav.collapse')]);
  collapseBtn = el('button', {
    class: 'nav-item nav-collapse sidebar-toggle',
    type: 'button',
    title: t('nav.collapse'),
    'aria-label': t('nav.collapse'),
  }, [icon('chevron', 19), collapseLabel]);
  collapseBtn.addEventListener('click', toggleSidebar);

  const navFoot = el('nav', { class: 'nav nav-foot', 'aria-label': t('nav.foot_aria') }, [
    buildNavItem(NAV_META[2]),
    collapseBtn,
  ]);

  sidebarEl = el('aside', { class: 'sidebar', 'aria-label': t('nav.sidebar_aria') }, [
    brand,
    navMain,
    el('div', { class: 'nav-spacer' }),
    navFoot,
  ]);

  // Topbar
  pageTitle = el('h1', { class: 'topbar-title', id: 'page-title' }, [t('nav.live')]);

  langAutoOption = el('option', { value: 'auto' }, [t('topbar.lang_auto')]);
  langSelect = el('select', {
    class: 'input input-sm topbar-lang-select',
    'aria-label': t('topbar.lang_aria'),
    title: t('topbar.lang_aria'),
  }, [
    langAutoOption,
    el('option', { value: 'zh' }, ['中文']),
    el('option', { value: 'en' }, ['English']),
  ]);
  langSelect.value = getLocalePref();
  langSelect.addEventListener('change', () => {
    setLocale(langSelect.value);
    langSelect.value = getLocalePref();
  });
  const langWrap = el('label', { class: 'topbar-lang' }, [
    icon('languages', 15),
    langSelect,
  ]);

  // Topbar system chip: hover/focus opens a system + storage overview card;
  // clicking navigates to Settings → System & Health.
  sysChipText = el('span', { class: 'sys-chip-text' }, [t('topbar.system_loading')]);
  sysChip = el('button', {
    class: 'sys-chip',
    type: 'button',
    title: t('topbar.system_title'),
    'aria-haspopup': 'dialog',
    'aria-expanded': 'false',
  }, [sysChipText, icon('chevron-down', 11)]);
  sysChip.addEventListener('click', () => {
    closeSysPop();
    location.hash = '#/settings?tab=system';
  });
  sysPop = el('div', {
    class: 'sys-pop',
    role: 'dialog',
    'aria-label': t('topbar.system_title'),
    hidden: true,
  });
  sysWrap = el('div', { class: 'sys-chip-wrap' }, [sysChip, sysPop]);
  sysWrap.addEventListener('mouseenter', () => {
    if (sysCloseTimer) {
      clearTimeout(sysCloseTimer);
      sysCloseTimer = null;
    }
    openSysPop();
  });
  sysWrap.addEventListener('mouseleave', () => {
    if (sysCloseTimer) clearTimeout(sysCloseTimer);
    sysCloseTimer = setTimeout(closeSysPop, 180);
  });
  sysWrap.addEventListener('focusin', () => openSysPop());
  sysWrap.addEventListener('focusout', (e) => {
    if (e.relatedTarget && sysWrap.contains(e.relatedTarget)) return;
    if (sysCloseTimer) clearTimeout(sysCloseTimer);
    sysCloseTimer = setTimeout(closeSysPop, 180);
  });

  bellBtn = el('button', { class: 'btn btn-icon', type: 'button' });
  bellBtn.addEventListener('click', () => {
    setState({ alarmSound: !state.alarmSound });
    if (state.alarmSound) playAlarm('medium'); // audible confirmation + unlocks AudioContext
  });
  connDot = el('span', { class: 'conn-dot conn-off', title: t('topbar.conn_disconnected'), role: 'img' });
  // Retry CTA while the WebSocket link is down (ws.js keeps retrying in the
  // background; this forces an immediate reconnect attempt).
  wsRetryBtn = el('button', {
    class: 'btn btn-icon',
    type: 'button',
    title: t('topbar.reconnect'),
    'aria-label': t('topbar.reconnect'),
    hidden: true,
  }, [icon('refresh', 15)]);
  wsRetryBtn.addEventListener('click', () => {
    reconnectNow();
  });

  const topbar = el('header', { class: 'topbar' }, [
    pageTitle,
    el('span', { class: 'flex-spacer' }),
    langWrap,
    sysWrap,
    bellBtn,
    wsRetryBtn,
    connDot,
  ]);

  const main = el('div', { class: 'main', id: 'main' }, [
    topbar,
    el('main', { class: 'page', id: 'page', tabindex: '-1' }),
  ]);

  app.innerHTML = '';
  app.append(sidebarEl, main);

  updateShellLabels();
  updateBell();
  updateConn();
  updateBadge();

  // Sidebar collapse state
  let collapsed = false;
  try {
    collapsed = localStorage.getItem('nv_sidebar') === 'collapsed';
  } catch {
    // Ignore.
  }
  document.body.classList.toggle('nav-collapsed', collapsed);
  updateCollapseButton();
}

function toggleSidebar() {
  const collapsed = !document.body.classList.contains('nav-collapsed');
  document.body.classList.toggle('nav-collapsed', collapsed);
  try {
    localStorage.setItem('nv_sidebar', collapsed ? 'collapsed' : 'expanded');
  } catch {
    // Ignore.
  }
  updateCollapseButton();
}

function updateCollapseButton() {
  if (!collapseBtn) return;
  const collapsed = document.body.classList.contains('nav-collapsed');
  const label = collapsed ? t('nav.expand') : t('nav.collapse');
  collapseBtn.title = label;
  collapseBtn.setAttribute('aria-label', label);
  collapseBtn.setAttribute('aria-expanded', String(!collapsed));
  if (collapseLabel) collapseLabel.textContent = label;
}

function updateShellLabels() {
  if (!sidebarEl) return;
  sidebarEl.setAttribute('aria-label', t('nav.sidebar_aria'));
  const mainNav = sidebarEl.querySelector('.nav-main');
  if (mainNav) mainNav.setAttribute('aria-label', t('nav.main_aria'));
  const footNav = sidebarEl.querySelector('.nav-foot');
  if (footNav) footNav.setAttribute('aria-label', t('nav.foot_aria'));
  for (const meta of NAV_META) {
    const label = navLabels.get(meta.key);
    if (label) label.textContent = t(meta.labelKey);
    const item = navItems.get(meta.key);
    if (item) item.title = t(meta.labelKey);
  }
  if (langAutoOption) langAutoOption.textContent = t('topbar.lang_auto');
  if (langSelect) {
    langSelect.setAttribute('aria-label', t('topbar.lang_aria'));
    langSelect.title = t('topbar.lang_aria');
    langSelect.value = getLocalePref();
  }
  updateCollapseButton();
  updateBell();
  updateConn();
  updateSysChip();
  updateBadge();
  if (current) updateTitle(current.routeKey, current.page);
  else if (lastParsed) updateTitle(lastParsed.routeKey, null);
}

// ---- router ----------------------------------------------------------------

function buildHash(path, params) {
  const q = params ? params.toString() : '';
  return `#${path}${q ? `?${q}` : ''}`;
}

function parseHash(raw = location.hash || '#/live') {
  const h = String(raw || '').startsWith('#') ? String(raw) : `#${raw || '/live'}`;
  const body = h.slice(1);
  const qi = body.indexOf('?');
  const pathPart = qi >= 0 ? body.slice(0, qi) : body;
  const queryPart = qi >= 0 ? body.slice(qi + 1) : '';
  const clean = pathPart.replace(/^\/+|\/+$/g, '');
  const params = new URLSearchParams(queryPart);
  if (!clean) return { hash: h, routeKey: 'live', cameraId: null, params };
  if (clean === 'camera' || clean.startsWith('camera/')) {
    const rest = clean === 'camera' ? '' : clean.slice('camera/'.length);
    const seg = rest.split('/')[0] || '';
    let cameraId = '';
    try {
      cameraId = decodeURIComponent(seg);
    } catch {
      cameraId = seg;
    }
    return { hash: h, routeKey: 'camera', cameraId, params };
  }
  return { hash: h, routeKey: clean, cameraId: null, params };
}

/** Legacy hash redirects, preserving query params. */
function legacyRedirect(parsed) {
  const params = new URLSearchParams(parsed.params);
  switch (parsed.routeKey) {
    case 'cameras':
      params.set('tab', 'cameras');
      return buildHash('/settings', params);
    case 'rules':
      params.set('tab', 'rules');
      return buildHash('/settings', params);
    case 'packs':
      params.set('tab', 'rules');
      params.set('packs', '1');
      return buildHash('/settings', params);
    case 'dashboard':
      return buildHash('/live', params);
    case 'playback': {
      const cam = params.get('camera');
      params.delete('camera');
      if (cam) {
        params.set('mode', 'nvr');
        return buildHash(`/camera/${encodeURIComponent(cam)}`, params);
      }
      return buildHash('/live', params);
    }
    case 'find': {
      const cam = params.get('camera');
      params.delete('camera');
      if (cam) {
        params.set('panel', 'find');
        return buildHash(`/camera/${encodeURIComponent(cam)}`, params);
      }
      return buildHash('/live', params);
    }
    case 'events':
      params.set('tab', 'history');
      return buildHash('/alerts', params);
    case 'alarms':
      params.set('tab', 'active');
      return buildHash('/alerts', params);
    default:
      return null;
  }
}

function replaceHash(next) {
  try {
    history.replaceState(null, '', next);
  } catch {
    location.hash = next;
  }
}

function route() {
  const parsed = parseHash();
  const redirect = legacyRedirect(parsed);
  if (redirect && redirect !== parsed.hash) {
    replaceHash(redirect);
    return routeFrom(parseHash(redirect));
  }
  if (!PAGE_KEYS.has(parsed.routeKey) || (parsed.routeKey === 'camera' && !parsed.cameraId)) {
    replaceHash('#/live');
    return routeFrom(parseHash('#/live'));
  }
  return routeFrom(parsed);
}

async function routeFrom(parsed, { force = false } = {}) {
  const container = document.getElementById('page');
  if (!container) return;
  const seq = ++navSeq;
  lastParsed = parsed;

  let mod = moduleCache.get(parsed.routeKey);
  if (!mod || typeof mod.render !== 'function') {
    // No network fetch happens here — every page module is statically
    // imported before boot. A missing/broken module degrades gracefully.
    mod = null;
    lastLoadError = new Error(`${parsed.routeKey} module unavailable`);
    console.warn(`[router] page "${parsed.routeKey}" unavailable`);
    if (!warnedMissing.has(parsed.routeKey)) {
      warnedMissing.add(parsed.routeKey);
      toast(t('common.page_unavailable.toast', { title: routeLabel(parsed.routeKey) }), 'warn', 4000);
    }
  } else {
    warnedMissing.delete(parsed.routeKey);
    lastLoadError = null;
  }
  if (!mod) {
    destroyCurrent();
    setActiveNav(parsed.routeKey);
    updateTitle(parsed.routeKey, null);
    renderUnavailable(container, parsed.routeKey, lastLoadError);
    return;
  }

  const key = parsed.routeKey === 'camera' ? `camera:${parsed.cameraId}` : parsed.routeKey;
  if (!force && current && current.key === key && typeof mod.onRouteParams === 'function') {
    current.params = parsed.params;
    current.hash = parsed.hash;
    setActiveNav(parsed.routeKey);
    try {
      mod.onRouteParams(parsed.params);
    } catch (err) {
      console.error('[router] onRouteParams failed', err);
    }
    return;
  }

  destroyCurrent();
  current = {
    key,
    routeKey: parsed.routeKey,
    cameraId: parsed.cameraId,
    page: mod,
    params: parsed.params,
    hash: parsed.hash,
  };
  container.innerHTML = '';
  setActiveNav(parsed.routeKey);
  try {
    mod.render(container, parsed.params);
  } catch (err) {
    console.error('[router] render failed', err);
    destroyCurrent();
    renderUnavailable(container, parsed.routeKey, err);
  }
}

function destroyCurrent() {
  try {
    if (current && current.page && typeof current.page.destroy === 'function') {
      current.page.destroy();
    }
  } catch (err) {
    console.error('[router] destroy failed', err);
  }
  current = null;
}

function routeLabel(routeKey) {
  const meta = ROUTE_META[routeKey];
  return meta ? t(meta.titleKey) : routeKey;
}

function updateTitle(routeKey, mod) {
  const meta = ROUTE_META[routeKey];
  let text;
  if (routeKey === 'camera') {
    // Camera workspace: keep the camera's own name when the header is mounted
    // (panel switches re-run the router and would otherwise reset the title to
    // the generic "Camera").
    const heading = document.querySelector('.cam-title');
    const name = heading && heading.textContent ? heading.textContent.trim() : '';
    text = name || (meta ? t(meta.titleKey) : routeKey);
  } else if (meta) text = t(meta.titleKey);
  else if (mod && typeof mod.title === 'string' && mod.title) text = mod.title;
  else text = routeKey;
  if (pageTitle) pageTitle.textContent = text;
  document.title = `${text} · NanoVision`;
}

function renderUnavailable(container, routeKey, err) {
  container.innerHTML = '';
  const label = routeLabel(routeKey);
  container.appendChild(
    el('div', { class: 'empty-state page-pad' }, [
      el('span', { class: 'empty-icon' }, [icon('warning', 34)]),
      el('h3', {}, [t('common.page_unavailable.title', { title: label })]),
      el('p', {}, [
        t('common.page_unavailable.body'),
        err && err.message
          ? el('div', { class: 'text-muted mono', style: { fontSize: '11px', marginTop: '6px' } }, [err.message])
          : '',
      ]),
      el('a', { class: 'btn', href: '#/live' }, [t('common.back_live')]),
    ]),
  );
}

function setActiveNav(routeKey) {
  const activeKey = NAV_ACTIVE[routeKey] || '';
  for (const [key, item] of navItems) {
    const on = key === activeKey;
    item.classList.toggle('active', on);
    if (on) item.setAttribute('aria-current', 'page');
    else item.removeAttribute('aria-current');
  }
  const mod = current && current.routeKey === routeKey
    ? current.page
    : moduleCache.get(routeKey);
  updateTitle(routeKey, mod);
}

function handleLocaleChange() {
  updateShellLabels();
  if (lastParsed) {
    routeFrom(lastParsed, { force: true }).catch((err) => console.error('[router] locale re-render failed', err));
  }
}

// ---- data / websocket ------------------------------------------------------

async function refreshOpenEvents() {
  try {
    // Only 'open' events belong in the map: resolved/acked/closed clear their
    // banners/badges.
    const res = await api.get('/events?state=open&limit=200');
    const items = (res && res.items) || [];
    setState({ openEvents: new Map(items.filter((e) => e && e.id).map((e) => [e.id, e])) });
  } catch {
    // Non-fatal; banners will populate as events arrive over WS.
  }
}

async function pollSystem() {
  try {
    const info = await api.get('/system/info');
    setState({ system: info });
  } catch {
    // Keep the last known status.
  }
}

const wsHandle = { conn: null };

function connectEvents() {
  wsHandle.conn = connectWs({
    hello(msg) {
      // Bootstrap payload per spec §5: {version, device, cameras, rules, events_open}
      if (msg && Array.isArray(msg.cameras)) setState({ cameras: msg.cameras });
      if (msg && Array.isArray(msg.rules)) setState({ rules: msg.rules });
      refreshOpenEvents();
      pollSystem();
    },
    'event.created'(msg) {
      const ev = msg && msg.event;
      if (!ev || !ev.id) return;
      const map = new Map(state.openEvents);
      if (ev.state === 'open') map.set(ev.id, ev);
      else map.delete(ev.id);
      setState({ openEvents: map });
      if (ev.state === 'open' && (ev.severity === 'high' || ev.severity === 'critical')) {
        const name = ev.rule_name || ev.title || t('common.event');
        const where = ev.camera_name ? ` — ${ev.camera_name}` : '';
        toast(`${name}${where}`, ev.severity === 'critical' ? 'error' : 'warn', 6000);
        playAlarm(ev.severity);
      }
    },
    'event.updated'(msg) {
      const ev = msg && msg.event;
      if (!ev || !ev.id) return;
      const map = new Map(state.openEvents);
      if (ev.state === 'open') map.set(ev.id, ev);
      else map.delete(ev.id);
      setState({ openEvents: map });
    },
    'camera.status'(msg) {
      const cam = msg && msg.camera;
      if (!cam || !cam.id) return;
      const arr = state.cameras.slice();
      const i = arr.findIndex((c) => c.id === cam.id);
      if (i >= 0) arr[i] = { ...arr[i], ...cam };
      else arr.push(cam);
      setState({ cameras: arr });
    },
    // detections / stream.stats are dispatched to WS.on listeners by ws.js
  });
}

// ---- topbar ----------------------------------------------------------------

function updateBell() {
  if (!bellBtn) return;
  bellBtn.innerHTML = '';
  bellBtn.append(icon(state.alarmSound ? 'bell' : 'bell-off', 16));
  const label = state.alarmSound ? t('topbar.alarm_on') : t('topbar.alarm_off');
  bellBtn.title = label;
  bellBtn.setAttribute('aria-label', label);
  bellBtn.setAttribute('aria-pressed', String(state.alarmSound));
  bellBtn.classList.toggle('active', state.alarmSound);
}

function updateConn() {
  if (!connDot) return;
  connDot.className = `conn-dot conn-${state.wsStatus === 'open' ? 'ok' : state.wsStatus === 'reconnecting' ? 'warn' : 'off'}`;
  const label = state.wsStatus === 'open'
    ? t('topbar.conn_connected')
    : state.wsStatus === 'reconnecting'
      ? t('topbar.conn_reconnecting')
      : t('topbar.conn_disconnected');
  connDot.title = label;
  connDot.setAttribute('aria-label', label);
  // Retry CTA is visible whenever live updates are not connected (auto
  // backoff retry keeps running; the button forces an immediate attempt).
  if (wsRetryBtn) {
    wsRetryBtn.hidden = state.wsStatus === 'open';
    wsRetryBtn.title = t('topbar.reconnect');
    wsRetryBtn.setAttribute('aria-label', t('topbar.reconnect'));
  }
}

function updateSysChip() {
  if (!sysChip) return;
  const s = state.system;
  const textEl = sysChipText || sysChip;
  if (!s) {
    textEl.textContent = t('topbar.system_loading');
    sysChip.title = t('topbar.system_title');
    if (sysOpen) renderSysPop();
    return;
  }
  const dev = (s.device && (s.device.name || s.device.resolved || s.device.requested)) || '—';
  const online = s.cameras ? s.cameras.online : 0;
  const total = s.cameras ? s.cameras.total : 0;
  textEl.textContent = t('topbar.system_chip', { device: dev, online, total });
  const modelName = s.model && s.model.name ? s.model.name : '—';
  const modelState = s.model && s.model.loaded ? '' : ` (${t('topbar.model_not_loaded')})`;
  const model = `${modelName}${modelState}`;
  const uptime = humanDuration(s.uptime_seconds);
  sysChip.title = t('topbar.system_title_full', {
    version: s.version || '—',
    model,
    uptime,
  });
  if (sysOpen) renderSysPop();
}

// ---- topbar system hover card ----------------------------------------------

function openSysPop() {
  if (!sysPop || !sysChip) return;
  if (sysCloseTimer) {
    clearTimeout(sysCloseTimer);
    sysCloseTimer = null;
  }
  sysOpen = true;
  sysPop.hidden = false;
  sysChip.setAttribute('aria-expanded', 'true');
  renderSysPop();
  maybeLoadSysStorage();
}

function closeSysPop() {
  if (sysCloseTimer) {
    clearTimeout(sysCloseTimer);
    sysCloseTimer = null;
  }
  if (!sysPop) return;
  sysOpen = false;
  sysPop.hidden = true;
  if (sysChip) sysChip.setAttribute('aria-expanded', 'false');
}

async function maybeLoadSysStorage(force = false) {
  if (sysStorageLoading) return;
  if (!force && sysStorage && Date.now() - sysStorageAt < 15000) return;
  sysStorageLoading = true;
  sysStorageError = null;
  if (sysOpen) renderSysPop();
  try {
    const data = await api.get('/storage/usage');
    sysStorage = data || {};
    sysStorageAt = Date.now();
  } catch (err) {
    sysStorageError = (err && err.message) || t('common.request_failed');
  } finally {
    sysStorageLoading = false;
    if (sysOpen) renderSysPop();
  }
}

function sysKv(label, value) {
  return el('div', { class: 'sys-pop-row' }, [
    el('span', { class: 'sys-pop-k' }, [label]),
    el('span', { class: 'sys-pop-v mono' }, [
      value === null || value === undefined || value === '' ? '—' : String(value),
    ]),
  ]);
}

function sysStorageBar(label, value, total, kind) {
  const frac = total > 0 ? Math.max(0, Math.min(1, value / total)) : 0;
  return el('div', { class: 'sys-pop-bar-row' }, [
    el('span', { class: 'sys-pop-bar-label' }, [label]),
    el('div', { class: 'sys-pop-bar' }, [
      el('div', {
        class: ['sys-pop-bar-fill', `sys-pop-bar-${kind}`],
        style: { width: `${(frac * 100).toFixed(1)}%` },
      }),
    ]),
    el('span', { class: 'sys-pop-bar-val mono' }, [humanBytes(value || 0)]),
  ]);
}

function renderSysPop() {
  if (!sysPop) return;
  const s = state.system;
  const infoBox = el('div', { class: 'sys-pop-section' });
  if (!s) {
    infoBox.append(el('div', { class: 'sys-pop-muted' }, [t('topbar.sys.loading')]));
  } else {
    const dev = (s.device && (s.device.name || s.device.resolved || s.device.requested)) || '—';
    const modelName = s.model && s.model.name ? s.model.name : '—';
    const model = `${modelName}${s.model && s.model.loaded === false ? ` (${t('topbar.model_not_loaded')})` : ''}`;
    const online = s.cameras ? s.cameras.online : 0;
    const total = s.cameras ? s.cameras.total : 0;
    infoBox.append(
      sysKv(t('topbar.sys.device'), dev),
      sysKv(t('topbar.sys.model'), model),
      sysKv(t('topbar.sys.version'), s.version || '—'),
      sysKv(t('topbar.sys.uptime'), humanDuration(s.uptime_seconds)),
      sysKv(t('topbar.sys.cameras'), `${online} / ${total}`),
    );
  }

  const storageBox = el('div', { class: 'sys-pop-section sys-pop-storage' }, [
    el('div', { class: 'sys-pop-subhead' }, [t('topbar.sys.storage')]),
  ]);
  if (sysStorageLoading && !sysStorage) {
    storageBox.append(el('div', { class: 'sys-pop-muted' }, [t('topbar.sys.loading')]));
  } else if (!sysStorage) {
    storageBox.append(el('div', { class: 'sys-pop-muted' }, [
      `${t('topbar.sys.unavailable')}${sysStorageError ? ` — ${sysStorageError}` : ''}`,
    ]));
  } else {
    const bytes = sysStorage.bytes || {};
    const direct = Number(bytes.data_files_bytes);
    const used = Number.isFinite(direct) && direct >= 0
      ? direct
      : (Number(bytes.evidence_bytes) || 0) + (Number(bytes.clips_bytes) || 0) +
        (Number(bytes.reid_bytes) || 0) + (Number(bytes.logs_bytes) || 0);
    const free = Number(bytes.free_bytes) || 0;
    const total = used + free;
    storageBox.append(
      sysStorageBar(t('topbar.sys.used'), used, total, 'used'),
      sysStorageBar(t('topbar.sys.free'), free, total, 'free'),
    );
    const breakdown = [
      [t('topbar.sys.evidence'), bytes.evidence_bytes],
      [t('topbar.sys.clips'), bytes.clips_bytes],
      [t('topbar.sys.reid'), bytes.reid_bytes],
      [t('topbar.sys.logs'), bytes.logs_bytes],
      [t('topbar.sys.database'), bytes.db_bytes],
    ];
    const breakdownBox = el('div', { class: 'sys-pop-breakdown' });
    for (const [label, val] of breakdown) breakdownBox.append(sysKv(label, humanBytes(val || 0)));
    storageBox.append(breakdownBox);
  }

  sysPop.replaceChildren(
    el('div', { class: 'sys-pop-head' }, [t('topbar.system_title')]),
    infoBox,
    storageBox,
    el('a', { class: 'sys-pop-link', href: '#/settings?tab=system' }, [
      el('span', {}, [t('topbar.sys.open_settings')]),
      icon('chevron-right', 12),
    ]),
  );
}

function updateBadge() {
  if (!eventsBadge) return;
  // Counts open events (any severity) — resolved/acked/closed clear it.
  let n = 0;
  for (const ev of state.openEvents.values()) {
    if (ev.state === 'open') n += 1;
  }
  eventsBadge.textContent = n > 99 ? '99+' : String(n);
  eventsBadge.hidden = n === 0;
  eventsBadge.title = t('nav.alerts_badge_title', { n });
}

// ---- alarm sound -----------------------------------------------------------

function playAlarm(severity) {
  if (!state.alarmSound) return;
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    audioCtx = audioCtx || new Ctx();
    if (audioCtx.state === 'suspended') void audioCtx.resume();
    const base = audioCtx.currentTime + 0.02;
    const tones = severity === 'critical'
      ? [[base, 880], [base + 0.19, 988]]
      : [[base, 880]];
    for (const [at, freq] of tones) {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = 'sine';
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.0001, at);
      gain.gain.exponentialRampToValueAtTime(0.18, at + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, at + 0.17);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(at);
      osc.stop(at + 0.19);
    }
  } catch {
    // Audio unavailable — stay silent.
  }
}

// ---- boot ------------------------------------------------------------------

function boot() {
  buildShell();

  subscribe('system', updateSysChip);
  subscribe('wsStatus', updateConn);
  subscribe('alarmSound', updateBell);
  subscribe('openEvents', updateBadge);
  onLocaleChange(handleLocaleChange);

  window.addEventListener('hashchange', route);
  route(); // initial page

  refreshInitialData(); // boot.js — failures surface on the live boot panel
  pollSystem();
  setInterval(pollSystem, 10000);
  connectEvents();

  window.addEventListener('beforeunload', () => {
    if (wsHandle.conn) wsHandle.conn.close();
  });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
