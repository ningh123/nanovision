/* NanoVision web — Alerts page (#/alerts).
   Two tabs share one master-detail layout:

     #/alerts?tab=active   open alarms grouped by camera + rule (groups
                           collapsed by default, the most severe/newest event
                           auto-selected); live WS reconciliation.
     #/alerts?tab=history  filterable, paginated evidence list with snapshot
                           thumbnails, batch actions, CSV / JSONL export.

   Left = list, right = selected event detail panel (evidence snapshot, clip,
   fields, 确认 → resolve / 误报 → close, camera actions). Batch selection
   shows a batch bar; "确认全部筛选结果" asks for confirmation first.

   Filters share one model and are preserved across tabs and in the hash:
   camera, severity (comma list), state, q, since, until, range. Deep links:
   #/alerts?tab=history&camera=<id>&since=<ts>&until=<ts>. */

import { api, mediaUrl } from '../api.js';
import {
  el, toast, icon as uiIcon, formatDateTime, formatTime, relativeTime,
  relativeTimeEl, refreshRelativeTimes, debounce, downloadBlob, parseTs,
} from '../ui.js';
import { state, subscribe } from '../state.js';
import { WS, reconnectNow } from '../ws.js';
import {
  eventDetailModal, confirmDialog, mountEventClip,
} from '../components/modal.js';
import {
  batchEvents, batchUnavailable, batchDisabledReason,
} from '../components/batch.js';
import { t, hasKey } from '../i18n.js';

export let title = t('alerts.title');

/* ------------------------------------------------------------ constants ---- */

const SEVERITIES = ['info', 'low', 'medium', 'high', 'critical'];
const SEV_RANK = { critical: 0, high: 1, medium: 2, low: 3, info: 4 };
const VALID_STATES = ['open', 'acked', 'resolved', 'closed'];
const RANGE_MS = { '1h': 3600e3, '24h': 24 * 3600e3, '7d': 7 * 24 * 3600e3 };
const PAGE_LIMIT = 200; // matches the server hard cap per query
const HISTORY_LIMIT = 50;

/* --------------------------------------------------------------- state ---- */

let rootEl = null;
let contentEl = null;
let tabsEl = null;
let tabButtons = new Map(); // tab -> { link, badge }
let currentTab = 'active';
let filters = defaultFilters();
let view = null;            // active/history view state for the rendered tab
let viewSeq = 0;
let destroyed = false;
let unsubs = [];
let tickTimer = null;
let camerasCache = [];
let wasWsOpen = false;
let paramsSignature = '';

/* ------------------------------------------------------------- styling ---- */

function ensureStyles() {
  if (typeof document === 'undefined') return;
  if (document.getElementById('nvx-alerts-css')) return;
  const link = document.createElement('link');
  link.id = 'nvx-alerts-css';
  link.rel = 'stylesheet';
  link.href = '/static/css/alerts.css';
  document.head.append(link);
}

/* ------------------------------------------------------------- helpers ---- */

function errText(err) {
  return (err && err.message) || (err && err.code) || t('alerts.load.failed');
}

function defaultFilters() {
  return {
    camera: '',
    sev: new Set(SEVERITIES),
    state: '',
    q: '',
    since: '',
    until: '',
    range: '24h', // history preset ('1h' | '24h' | '7d' | 'all' | 'custom')
  };
}

function hashParams() {
  const h = location.hash || '#/alerts';
  const qi = h.indexOf('?');
  return new URLSearchParams(qi >= 0 ? h.slice(qi + 1) : '');
}

function parseFilters(params) {
  const f = defaultFilters();
  if (!params || typeof params.has !== 'function') return f;
  if (params.has('camera')) f.camera = params.get('camera') || '';
  if (params.has('severity')) {
    const wanted = new Set(String(params.get('severity') || '')
      .split(',').map((s) => s.trim().toLowerCase()).filter(Boolean));
    const next = new Set(SEVERITIES.filter((s) => wanted.has(s)));
    if (next.size) f.sev = next;
  }
  if (params.has('state')) {
    const s = String(params.get('state') || '').trim().toLowerCase();
    if (VALID_STATES.includes(s)) f.state = s;
  }
  if (params.has('q')) f.q = params.get('q') || '';
  if (params.has('since')) f.since = params.get('since') || '';
  if (params.has('until')) f.until = params.get('until') || '';
  if (params.has('range')) {
    const r = String(params.get('range') || '').trim().toLowerCase();
    if (['1h', '24h', '7d', 'all'].includes(r)) f.range = r;
  }
  if (f.since || f.until) f.range = 'custom';
  return f;
}

function paramsFromFilters(tab = currentTab) {
  const q = new URLSearchParams();
  q.set('tab', tab);
  if (filters.camera) q.set('camera', filters.camera);
  const sevs = SEVERITIES.filter((s) => filters.sev.has(s));
  if (sevs.length && sevs.length < SEVERITIES.length) q.set('severity', sevs.join(','));
  if (VALID_STATES.includes(filters.state)) q.set('state', filters.state);
  if (filters.q) q.set('q', filters.q);
  if (filters.since) q.set('since', filters.since);
  if (filters.until) q.set('until', filters.until);
  if (tab === 'history' && !filters.since && !filters.until && filters.range !== '24h' && filters.range !== 'custom') {
    q.set('range', filters.range);
  }
  return q;
}

function buildHash(tab = currentTab) {
  return `#/alerts?${paramsFromFilters(tab).toString()}`;
}

function syncHash() {
  const params = paramsFromFilters(currentTab);
  try {
    const next = `#/alerts?${params.toString()}`;
    if (location.hash !== next) {
      history.replaceState(null, '', `${location.pathname}${location.search}${next}`);
    }
  } catch {
    /* replaceState unavailable — the page still works, URL stays stale */
  }
  paramsSignature = signatureOf(currentTab, params);
  refreshTabLinks();
}

function signatureOf(tab, params) {
  return `${tab}?${params ? params.toString() : ''}`;
}

function isLive(v) {
  return !destroyed && view === v && v && v.tab === currentTab;
}

function skeletonRows(n = 5) {
  const box = el('div', {});
  for (let i = 0; i < n; i += 1) box.append(el('div', { class: 'skeleton nva-skel-row' }));
  return box;
}

function startedMs(ev) {
  const d = parseTs(ev && ev.started_at);
  return d ? d.getTime() : 0;
}

function fallbackState(kind) {
  return kind === 'resolve' ? 'resolved' : 'closed';
}

/** Severity-first (critical → info), then newest first. */
function sortEvents(list) {
  return list.slice().sort((a, b) => {
    const sa = SEV_RANK[a.severity] ?? SEV_RANK.medium;
    const sb = SEV_RANK[b.severity] ?? SEV_RANK.medium;
    if (sa !== sb) return sa - sb;
    const ta = startedMs(a);
    const tb = startedMs(b);
    if (ta !== tb) return tb - ta;
    return String(b.id).localeCompare(String(a.id));
  });
}

function sevLabel(sev) {
  const s = SEVERITIES.includes(sev) ? sev : 'medium';
  return t(`alerts.severity.${s}`);
}

/** Localized rule-family label with server/type fallback. */
function familyLabel(type) {
  if (!type) return '';
  for (const key of [`family.${type}`, `common.family.${type}`]) {
    if (hasKey(key)) return t(key);
  }
  return String(type).replace(/_/g, ' ');
}

function sevChipNode(sev) {
  const s = SEVERITIES.includes(sev) ? sev : 'medium';
  return el('span', { class: ['chip', 'nva-sev-chip', `sev-${s}`] }, [sevLabel(s)]);
}

function stateLabel(st) {
  const key = `alerts.state.${st}`;
  const label = t(key);
  return label === key ? String(st || '') : label;
}

function stateBadge(st) {
  return el('span', { class: `nvx-state-badge nvx-state-${st}` }, [stateLabel(st)]);
}

function explicitTimeRange() {
  const out = {};
  if (filters.since) out.since = filters.since;
  if (filters.until) out.until = filters.until;
  return out;
}

function effectiveHistoryRange() {
  if (filters.since || filters.until) {
    return { since: filters.since || undefined, until: filters.until || undefined };
  }
  if (filters.range === 'all' || filters.range === 'custom') return {};
  const ms = RANGE_MS[filters.range];
  if (!ms) return {};
  return { since: new Date(Date.now() - ms).toISOString(), until: undefined };
}

function withinRange(ev, range) {
  if (!range || (!range.since && !range.until)) return true;
  const tMs = startedMs(ev);
  if (!tMs) return true;
  if (range.since) {
    const d = parseTs(range.since);
    if (d && tMs < d.getTime()) return false;
  }
  if (range.until) {
    const d = parseTs(range.until);
    if (d && tMs > d.getTime()) return false;
  }
  return true;
}

function historyStateValue() {
  return VALID_STATES.includes(filters.state) ? filters.state : '';
}

function hasCustomHistoryRange() {
  return Boolean(filters.since || filters.until);
}

function isDefaultFilters() {
  return !filters.camera && !filters.state && !filters.q && !filters.since && !filters.until
    && filters.sev.size === SEVERITIES.length && filters.range === '24h';
}

function eventName(ev) {
  return ev.rule_name || ev.title || ev.type || t('alerts.active.alarmFallback');
}

function eventStartUnix(ev) {
  const d = parseTs(ev && ev.started_at);
  if (!d) return null;
  const ms = d.getTime();
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
}

/* ------------------------------------------------------------- cameras ---- */

async function loadCameras() {
  camerasCache = (state && Array.isArray(state.cameras) && state.cameras) || [];
  if (!camerasCache.length) {
    try {
      const res = await api.get('/cameras');
      camerasCache = (res && res.items) || [];
    } catch {
      // Camera filter simply stays empty.
    }
  }
  refreshCameraOptions();
}

function refreshCameraOptions() {
  if (!view || !view.dom || !view.dom.camSel) return;
  const sel = view.dom.camSel;
  const current = filters.camera || '';
  sel.replaceChildren(el('option', { value: '' }, [t('alerts.filters.allCameras')]));
  const sorted = camerasCache.slice().sort((a, b) => String(a.name || '').localeCompare(String(b.name || '')));
  for (const c of sorted) sel.append(el('option', { value: c.id }, [c.name || c.id]));
  if (current && !sorted.some((c) => c.id === current)) {
    sel.append(el('option', { value: current }, [current]));
  }
  sel.value = current;
}

function onCamerasChanged() {
  if (state && Array.isArray(state.cameras)) {
    camerasCache = state.cameras.slice();
    refreshCameraOptions();
  }
}

/* -------------------------------------------------------------- filtering -- */

function matchesCommon(ev) {
  if (!ev) return false;
  if (filters.camera && ev.camera_id !== filters.camera) return false;
  if (filters.sev.size < SEVERITIES.length && !filters.sev.has(ev.severity)) return false;
  if (filters.q) {
    const hay = `${ev.title || ''} ${ev.rule_name || ''} ${ev.camera_name || ''}`.toLowerCase();
    if (!hay.includes(filters.q.toLowerCase())) return false;
  }
  return true;
}

function activeMatches(ev) {
  if (!ev) return false;
  if (ev.state !== 'open') return false;
  if (!matchesCommon(ev)) return false;
  if (!withinRange(ev, explicitTimeRange())) return false;
  return true;
}

function historyMatches(ev) {
  if (!ev) return false;
  const st = historyStateValue();
  if (st && ev.state !== st) return false;
  if (!matchesCommon(ev)) return false;
  if (!withinRange(ev, effectiveHistoryRange())) return false;
  return true;
}

/* ------------------------------------------------------------- list/detail - */

function freshView(tab) {
  viewSeq += 1;
  return {
    tab,
    seq: viewSeq,
    loadSeq: 0,
    items: [],
    cursor: null,
    knownOpen: new Set(),
    selection: new Set(),
    selectedId: null,
    expanded: new Set(), // active group keys expanded
    rowRefs: new Map(),
    dom: {},
  };
}

function findItem(v, id) {
  return v.items.find((x) => x && x.id === id) || null;
}

function selectedEvent(v) {
  if (!v || !v.selectedId) return null;
  return findItem(v, v.selectedId);
}

function ensureSelection(v, visible) {
  if (v.selectedId && visible.some((ev) => ev.id === v.selectedId)) return;
  v.selectedId = visible.length ? visible[0].id : null;
}

/* ---- shared: batch bar ---------------------------------------------------- */

function selectionApplicable(v, action) {
  if (!v.selection || v.selection.size === 0) return false;
  for (const id of v.selection) {
    const ev = findItem(v, id);
    if (!ev) continue;
    if (action === 'resolve') {
      if (ev.state === 'open') return true;
    } else if (action === 'close') {
      if (ev.state === 'open' || ev.state === 'acked') return true;
    }
  }
  return false;
}

function buildBatchBar(v) {
  v.dom.batchLabel = el('span', { class: 'nva-sub mono' }, [t('alerts.batch.selected', { n: 0 })]);
  v.dom.batchBtns = new Map();
  const btns = [];
  for (const [action, labelKey, titleKey] of [
    ['resolve', 'alerts.batch.confirm', 'alerts.batch.titleConfirm'],
    ['close', 'alerts.batch.falsePositive', 'alerts.batch.titleFalsePositive'],
  ]) {
    const b = el('button', { class: 'btn btn-sm', type: 'button' }, [t(labelKey)]);
    b.addEventListener('click', () => runBatch(v, action, b));
    v.dom.batchBtns.set(action, b);
    btns.push(b);
  }
  const clearBtn = el('button', {
    class: 'btn btn-sm btn-ghost',
    type: 'button',
    title: t('alerts.batch.clearTitle'),
  }, [t('alerts.batch.clear')]);
  clearBtn.addEventListener('click', () => {
    v.selection.clear();
    syncRowChecks(v);
    refreshBatchBar(v);
  });
  v.dom.batchBar = el('div', { class: 'nva-batchbar', hidden: true }, [
    v.dom.batchLabel, ...btns, el('span', { class: 'flex-spacer' }), clearBtn,
  ]);
  v.dom.batchTitles = {
    resolve: { ok: 'alerts.batch.titleConfirm', not: 'alerts.batch.notApplicableConfirm' },
    close: { ok: 'alerts.batch.titleFalsePositive', not: 'alerts.batch.notApplicableFalsePositive' },
  };
  return v.dom.batchBar;
}

function refreshBatchBar(v) {
  if (!isLive(v) || !v.dom.batchBar) return;
  const broken = batchUnavailable();
  const n = v.selection.size;
  v.dom.batchBar.hidden = n === 0 && !broken;
  if (v.dom.batchLabel) v.dom.batchLabel.textContent = t('alerts.batch.selected', { n });
  for (const [action, btn] of v.dom.batchBtns) {
    const applicable = selectionApplicable(v, action);
    const titles = v.dom.batchTitles[action];
    btn.disabled = broken || !applicable;
    btn.title = broken ? batchDisabledReason() : applicable ? t(titles.ok) : t(titles.not);
  }
}

function syncRowChecks(v) {
  if (!isLive(v) || !v.dom.listEl) return;
  for (const box of v.dom.listEl.querySelectorAll('input.ev-check')) {
    const id = box.dataset.eventId;
    if (id) box.checked = v.selection.has(id);
  }
}

function makeCheck(v, ev) {
  const check = el('input', {
    type: 'checkbox',
    class: 'ev-check',
    title: t('alerts.active.selectTitle'),
    'aria-label': t('alerts.active.selectAria', { name: eventName(ev) }),
    dataset: { eventId: ev.id },
  });
  check.addEventListener('click', (e) => e.stopPropagation());
  check.addEventListener('change', () => {
    if (check.checked) v.selection.add(ev.id);
    else v.selection.delete(ev.id);
    refreshBatchBar(v);
  });
  return check;
}

/* ---- shared: detail panel ------------------------------------------------- */

function detailEmpty() {
  return el('div', { class: 'nva-detail-empty' }, [
    uiIcon('events', 28),
    el('div', { class: 'nva-detail-empty-title' }, [t('alerts.detail.emptyTitle')]),
    el('div', { class: 'nva-sub' }, [t('alerts.detail.emptySub')]),
  ]);
}

function buildDetailPanel(v, ev) {
  const sev = SEVERITIES.includes(ev.severity) ? ev.severity : 'medium';
  const titleText = eventName(ev);

  const head = el('div', { class: `nva-detail-head sev-${sev}` }, [
    el('span', { class: 'nva-detail-chiprow' }, [
      sevChipNode(sev),
      stateBadge(ev.state),
    ]),
    el('div', { class: 'nva-detail-title' }, [titleText]),
    el('div', { class: 'nva-detail-meta' }, [
      el('span', {}, [ev.camera_name || ev.camera_id || '—']),
      el('span', {}, ['·']),
      el('span', {}, [`${formatTime(ev.started_at)} · ${relativeTime(ev.started_at)}`]),
    ]),
  ]);

  // Evidence snapshot (large, clickable to open the raw image).
  const media = el('div', { class: 'nva-detail-media' });
  if (ev.id) {
    const link = el('a', {
      class: 'nva-detail-img-link',
      href: mediaUrl(`/events/${ev.id}/snapshot.jpg`),
      target: '_blank',
      rel: 'noopener',
      title: t('alerts.detail.openSnapshot'),
    });
    const img = el('img', { class: 'nva-detail-img', alt: t('alerts.active.thumbAlt') });
    img.addEventListener('error', () => {
      link.replaceWith(el('div', { class: 'nva-detail-noimg' }, [
        uiIcon('camera', 22),
        el('span', {}, [t('alerts.detail.noSnapshot')]),
      ]));
    });
    img.src = mediaUrl(`/events/${ev.id}/snapshot.jpg`);
    link.append(img);
    media.append(link);
  }

  // Actions: 确认 (problem resolved → resolve) / 误报 (false positive → close).
  const actions = el('div', { class: 'nva-detail-actions' });
  if (ev.state === 'open') {
    const confirmBtn = el('button', {
      class: 'btn btn-primary',
      type: 'button',
      title: t('alerts.detail.confirmTitle'),
    }, [uiIcon('check', 14), el('span', {}, [t('alerts.detail.confirm')])]);
    confirmBtn.addEventListener('click', () => runEventAction(v, ev, 'resolve', confirmBtn));
    actions.append(confirmBtn);
  }
  if (ev.state === 'open' || ev.state === 'acked') {
    const fpBtn = el('button', {
      class: 'btn btn-ghost',
      type: 'button',
      title: t('alerts.detail.falsePositiveTitle'),
    }, [uiIcon('close', 14), el('span', {}, [t('alerts.detail.falsePositive')])]);
    fpBtn.addEventListener('click', () => runEventAction(v, ev, 'close', fpBtn));
    actions.append(fpBtn);
  }

  const kvRow = (key, value) => el('div', { class: 'nva-kv' }, [
    el('span', { class: 'nva-k' }, [key]),
    el('span', { class: 'nva-v' }, [value === null || value === undefined || value === '' ? '—' : value]),
  ]);

  const fields = el('div', { class: 'nva-detail-grid' }, [
    kvRow(t('alerts.field.camera'), ev.camera_name || ev.camera_id || '—'),
    kvRow(t('alerts.field.rule'), ev.rule_name || ev.rule_id || '—'),
    kvRow(t('alerts.field.started'), `${formatDateTime(ev.started_at)} · ${relativeTime(ev.started_at)}`),
    ev.ended_at ? kvRow(t('alerts.field.ended'), `${formatDateTime(ev.ended_at)} · ${relativeTime(ev.ended_at)}`) : null,
    ev.ack_at ? kvRow(t('alerts.field.acked'), `${formatDateTime(ev.ack_at)} · ${relativeTime(ev.ack_at)}`) : null,
    Array.isArray(ev.zone_names) && ev.zone_names.length
      ? kvRow(t('alerts.field.zones'), ev.zone_names.join(', '))
      : null,
    typeof ev.confidence === 'number' && ev.confidence > 0
      ? kvRow(t('alerts.field.confidence'), `${Math.round(ev.confidence * 100)}%`)
      : null,
    ev.description ? kvRow(t('alerts.field.description'), ev.description) : null,
  ].filter(Boolean));

  const clipBox = el('div', { class: 'nva-detail-clip' });

  // Camera workspace links + full details modal.
  const links = el('div', {
    class: 'nva-detail-links',
    role: 'group',
    'aria-label': t('alerts.detail.cameraLinksAria'),
  });
  if (ev.camera_id) {
    const camId = encodeURIComponent(ev.camera_id);
    const ts = eventStartUnix(ev);
    const openHref = `#/camera/${camId}`;
    const nvrHref = `#/camera/${camId}?mode=nvr${ts != null ? `&ts=${ts}` : ''}`;
    const findHref = `#/camera/${camId}?panel=find${ev.id ? `&event=${encodeURIComponent(ev.id)}` : ''}${ts != null ? `&ts=${ts}` : ''}`;
    links.append(
      el('a', { class: 'btn btn-ghost btn-sm', href: openHref }, [uiIcon('camera', 14), el('span', {}, [t('alerts.detail.openCamera')])]),
      el('a', { class: 'btn btn-ghost btn-sm', href: nvrHref }, [uiIcon('play', 14), el('span', {}, [t('alerts.detail.nvrPlayback')])]),
      el('a', { class: 'btn btn-ghost btn-sm', href: findHref }, [uiIcon('search', 14), el('span', {}, [t('alerts.detail.findSimilar')])]),
    );
  }
  const fullBtn = el('button', { class: 'btn btn-ghost btn-sm', type: 'button' }, [
    uiIcon('external', 14),
    el('span', {}, [t('alerts.detail.fullDetails')]),
  ]);
  fullBtn.addEventListener('click', () => openEventModal(ev, v));
  links.append(fullBtn);

  const payload = ev.payload && Object.keys(ev.payload).length
    ? el('details', { class: 'nvx-details' }, [
      el('summary', {}, [t('alerts.field.payload')]),
      el('pre', { class: 'nvx-mono' }, [JSON.stringify(ev.payload, null, 2)]),
    ])
    : null;

  const node = el('div', { class: 'nva-detail' }, [
    head,
    media,
    actions,
    fields,
    clipBox,
    links,
    payload,
  ]);
  return { node, clipBox };
}

function renderDetail(v) {
  if (!isLive(v) || !v.dom.detailEl) return;
  const ev = selectedEvent(v);
  if (!ev) {
    v.dom.detailEl.replaceChildren(detailEmpty());
    return;
  }
  const { node, clipBox } = buildDetailPanel(v, ev);
  v.dom.detailEl.replaceChildren(node);
  if (ev.id) mountEventClip(clipBox, ev.id);
}

function openEventModal(ev, v) {
  eventDetailModal(ev, {
    onChanged: (updated) => {
      if (!updated || !updated.id) return;
      applyEventUpdate(v, updated);
    },
  });
}

/* ---- shared: event actions ------------------------------------------------ */

function applyEventUpdate(v, updated) {
  if (!isLive(v) || !updated || !updated.id) return;
  const i = v.items.findIndex((x) => x && x.id === updated.id);
  if (v.tab === 'active') {
    if (updated.state === 'open') {
      if (i >= 0) v.items[i] = updated;
      else v.items.unshift(updated);
    } else if (i >= 0) {
      v.items.splice(i, 1);
      v.selection.delete(updated.id);
      if (v.selectedId === updated.id) v.selectedId = null;
    }
    renderActiveList(v);
  } else {
    if (i >= 0) {
      v.items[i] = { ...v.items[i], ...updated };
    } else if (updated.state === 'open' && historyMatches(updated)) {
      v.items.unshift(updated);
    }
    renderHistoryList(v);
  }
}

function applyBatchLocally(v, ids, res, fallback) {
  const byId = new Map();
  for (const ev of (res && res.events) || []) {
    if (ev && ev.id) byId.set(ev.id, ev);
  }
  for (const id of ids) {
    const i = v.items.findIndex((x) => x && x.id === id);
    const srv = byId.get(id);
    if (v.tab === 'active') {
      if (i >= 0) v.items.splice(i, 1); // terminal states leave the active list
    } else if (i >= 0) {
      v.items[i] = srv || { ...v.items[i], state: fallback };
    }
    v.selection.delete(id);
  }
  if (v.tab === 'active') {
    if (v.selectedId && ids.includes(v.selectedId)) v.selectedId = null;
    renderActiveList(v);
  } else {
    renderHistoryList(v);
  }
}

async function runEventAction(v, ev, action, btn) {
  const original = btn.textContent;
  btn.disabled = true;
  btn.textContent = t('alerts.active.working');
  try {
    const res = await api.post(`/events/${encodeURIComponent(ev.id)}/${action}`);
    const updated = res && res.event ? res.event : res;
    const next = updated && updated.id ? updated : { ...ev, state: fallbackState(action) };
    applyEventUpdate(v, next);
    toast(t(action === 'resolve' ? 'alerts.detail.confirmToast' : 'alerts.detail.falsePositiveToast'), 'success', 2500);
  } catch (err) {
    if (err && err.status === 404) {
      applyEventUpdate(v, { ...ev, state: fallbackState(action) });
      toast(t('alerts.active.goneToast'), 'warn', 4000);
    } else {
      const label = action === 'resolve'
        ? t('alerts.detail.confirm')
        : t('alerts.detail.falsePositive');
      toast(t('alerts.active.actionFailed', { action: label, error: errText(err) }), 'error', 5000);
      if (btn.isConnected) {
        btn.disabled = false;
        btn.textContent = original;
      }
    }
  }
}

async function runBatch(v, action, btn) {
  const ids = Array.from(v.selection).filter((id) => {
    const ev = findItem(v, id);
    if (!ev) return false;
    return action === 'resolve' ? ev.state === 'open' : (ev.state === 'open' || ev.state === 'acked');
  });
  if (!ids.length) return;
  const original = btn.textContent;
  btn.disabled = true;
  btn.textContent = t('alerts.batch.working');
  try {
    const res = await batchEvents(action, ids);
    applyBatchLocally(v, ids, res, fallbackState(action));
    const updated = res && res.updated != null ? res.updated : ids.length;
    const failed = ((res && res.failed) || []).length;
    const doneKey = action === 'resolve' ? 'alerts.batch.doneConfirm' : 'alerts.batch.doneFalsePositive';
    toast(
      t(doneKey, { n: updated }) + (failed ? t('alerts.batch.failedCount', { n: failed }) : ''),
      failed ? 'warn' : 'success',
      4000,
    );
  } catch (err) {
    if (err && err.status === 404) {
      toast(t('alerts.batch.unavailable'), 'warn', 5000);
    } else {
      const failKey = action === 'resolve' ? 'alerts.batch.confirmFailed' : 'alerts.batch.falsePositiveFailed';
      toast(t(failKey, { error: errText(err) }), 'error', 5000);
    }
  } finally {
    if (btn.isConnected) {
      btn.textContent = original;
      refreshBatchBar(v);
    }
  }
}

/* ---- shared: confirm all filtered ----------------------------------------- */

/**
 * Collect the open events matching the current tab's filters (up to the
 * server page cap 200), ask for confirmation, then batch-resolve them.
 */
async function confirmAllFiltered(v, btn) {
  const params = new URLSearchParams();
  params.set('state', 'open');
  params.set('limit', String(PAGE_LIMIT));
  if (filters.camera) params.set('camera_id', filters.camera);
  const sevs = SEVERITIES.filter((s) => filters.sev.has(s));
  if (sevs.length && sevs.length < SEVERITIES.length) params.set('severity', sevs.join(','));
  if (v.tab === 'active') {
    const tr = explicitTimeRange();
    if (tr.since) params.set('since', tr.since);
    if (tr.until) params.set('until', tr.until);
  } else {
    if (historyStateValue() && historyStateValue() !== 'open') {
      toast(t('alerts.batch.noMatchOpen'), 'info', 3500);
      return;
    }
    const tr = effectiveHistoryRange();
    if (tr.since) params.set('since', tr.since);
    if (tr.until) params.set('until', tr.until);
  }
  const original = btn.textContent;
  btn.disabled = true;
  btn.textContent = t('alerts.batch.working');
  try {
    const page = await api.get(`/events?${params.toString()}`);
    const fresh = ((page && page.items) || []).filter((ev) => {
      if (!ev || ev.state !== 'open') return false;
      if (!matchesCommon(ev)) return false;
      return v.tab === 'active'
        ? withinRange(ev, explicitTimeRange())
        : withinRange(ev, effectiveHistoryRange());
    }).slice(0, PAGE_LIMIT);
    const ids = fresh.map((ev) => ev.id);
    if (!ids.length) {
      toast(t('alerts.batch.noMatchOpen'), 'info', 3500);
      return;
    }
    const capped = ids.length >= PAGE_LIMIT;
    const msg = t('alerts.batch.confirmAllMessage', { n: ids.length })
      + (capped ? `\n${t('alerts.batch.capNote')}` : '');
    const ok = await confirmDialog(msg, {
      confirmLabel: t('alerts.batch.confirm'),
    });
    if (!ok || !isLive(v)) return;
    const res = await batchEvents('resolve', ids);
    const updated = res && res.updated != null ? res.updated : ids.length;
    const failed = ((res && res.failed) || []).length;
    applyBatchLocally(v, ids, res, 'resolved');
    toast(
      t('alerts.batch.confirmAllDone', { updated, matched: ids.length })
        + (failed ? t('alerts.batch.failedCount', { n: failed }) : ''),
      failed ? 'warn' : 'success',
      4000,
    );
  } catch (err) {
    if (err && err.status === 404) {
      toast(t('alerts.batch.unavailable'), 'warn', 5000);
    } else {
      toast(t('alerts.batch.confirmAllFailed', { error: errText(err) }), 'error', 5000);
    }
  } finally {
    if (btn.isConnected) {
      btn.disabled = false;
      btn.textContent = original;
    }
  }
}

/* =================================================================== active */

function activeVisibleItems(v) {
  return sortEvents((v.items || []).filter(activeMatches));
}

function groupActive(items) {
  const groups = new Map();
  for (const ev of items) {
    const ruleKey = ev.rule_id || ev.rule_name || ev.type || '';
    const key = `${ev.camera_id || ''}::${ruleKey}`;
    let g = groups.get(key);
    if (!g) {
      g = {
        key,
        camera: ev.camera_name || ev.camera_id || '—',
        rule: ev.rule_name || ev.title || ev.type || t('alerts.active.alarmFallback'),
        severity: ev.severity || 'medium',
        latest: startedMs(ev),
        events: [],
      };
      groups.set(key, g);
    }
    g.events.push(ev);
    const rank = SEV_RANK[ev.severity] ?? SEV_RANK.medium;
    if (rank < (SEV_RANK[g.severity] ?? SEV_RANK.medium)) g.severity = ev.severity;
    const ms = startedMs(ev);
    if (ms > g.latest) g.latest = ms;
  }
  const list = Array.from(groups.values());
  for (const g of list) g.events = sortEvents(g.events);
  list.sort((a, b) => {
    const sa = SEV_RANK[a.severity] ?? SEV_RANK.medium;
    const sb = SEV_RANK[b.severity] ?? SEV_RANK.medium;
    if (sa !== sb) return sa - sb;
    if (a.latest !== b.latest) return b.latest - a.latest;
    return a.key.localeCompare(b.key);
  });
  return list;
}

function activeGroupHeader(v, g) {
  const open = v.expanded.has(g.key);
  const hasSelected = g.events.some((ev) => ev.id === v.selectedId);
  const sev = SEVERITIES.includes(g.severity) ? g.severity : 'medium';
  const chev = uiIcon(open ? 'chevron-down' : 'chevron-right', 14);
  chev.classList.add('nva-group-chev');
  const btn = el('button', {
    class: ['nva-group-head', `sev-${sev}`, hasSelected ? 'has-selected' : ''],
    type: 'button',
    'aria-expanded': String(open),
    title: open ? t('alerts.active.collapseGroup') : t('alerts.active.expandGroup'),
  }, [
    chev,
    sevChipNode(sev),
    el('span', { class: 'nva-group-rule' }, [g.rule]),
    el('span', { class: 'nva-group-cam' }, [g.camera]),
    el('span', { class: 'nva-group-count mono' }, [String(g.events.length)]),
  ]);
  btn.addEventListener('click', () => {
    if (v.expanded.has(g.key)) v.expanded.delete(g.key);
    else v.expanded.add(g.key);
    renderActiveList(v);
  });
  return btn;
}

function activeEventRow(v, ev, opts = {}) {
  const selected = ev.id === v.selectedId;
  const sev = SEVERITIES.includes(ev.severity) ? ev.severity : 'medium';
  const time = relativeTimeEl(ev.started_at);
  time.classList.add('nva-sub');
  const check = opts.check === false ? null : makeCheck(v, ev);
  const row = el('div', {
    class: [
      'nva-erow',
      selected ? 'selected' : '',
      opts.child ? 'nva-erow-child' : '',
    ],
    role: 'button',
    tabindex: 0,
    'aria-pressed': String(selected),
    dataset: { eventId: ev.id },
  }, [
    check,
    el('span', { class: ['nva-sev-dot', `sev-${sev}`] }),
    el('div', { class: 'nva-erow-main' }, [
      opts.child
        ? el('span', { class: 'nva-erow-title mono' }, [`${formatTime(ev.started_at)} · ${relativeTime(ev.started_at)}`])
        : el('span', { class: 'nva-erow-title' }, [eventName(ev)]),
      opts.child
        ? null
        : el('span', { class: 'nva-erow-sub' }, [ev.camera_name || ev.camera_id || '—']),
    ]),
    opts.child ? null : time,
  ].filter(Boolean));
  const select = () => {
    if (v.selectedId === ev.id) return;
    v.selectedId = ev.id;
    renderActiveList(v);
  };
  row.addEventListener('click', select);
  row.addEventListener('keydown', (e) => {
    if (e.target !== row) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      select();
    }
  });
  return row;
}

function renderActiveList(v) {
  if (!isLive(v) || v.tab !== 'active' || !v.dom.listEl) return;
  const visible = activeVisibleItems(v);
  ensureSelection(v, visible);

  if (!v.items.length) {
    v.dom.listEl.replaceChildren(el('div', { class: 'panel empty-state nva-empty' }, [
      uiIcon('bell', 26),
      el('div', {}, [t('alerts.active.emptyTitle')]),
      el('div', { class: 'nva-sub' }, [t('alerts.active.emptySub')]),
    ]));
    syncRowChecks(v);
    refreshBatchBar(v);
    renderDetail(v);
    return;
  }
  if (!visible.length) {
    const clearBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('alerts.active.clearFilters')]);
    clearBtn.addEventListener('click', () => {
      filters = defaultFilters();
      syncHash();
      syncFilterControls(v);
      renderActiveList(v);
    });
    v.dom.listEl.replaceChildren(el('div', { class: 'panel empty-state nva-empty' }, [
      uiIcon('search', 24),
      el('div', {}, [t('alerts.active.noMatchTitle')]),
      el('div', { class: 'nva-sub' }, [t('alerts.active.noMatchSub')]),
      clearBtn,
    ]));
    syncRowChecks(v);
    refreshBatchBar(v);
    renderDetail(v);
    return;
  }

  const groups = groupActive(visible);
  const box = el('div', { class: 'nva-list', role: 'list', 'aria-label': t('alerts.active.listAria') });

  const summary = el('div', { class: 'nva-list-summary' }, [
    el('span', {}, [t('alerts.active.openCount', { n: visible.length })]),
  ]);
  // Per-severity open counts (compact chips don't replace the filters).
  const counts = {};
  for (const ev of visible) counts[ev.severity] = (counts[ev.severity] || 0) + 1;
  for (const sev of SEVERITIES) {
    if (!counts[sev]) continue;
    summary.append(el('span', { class: ['nva-count-pill', `sev-${sev}`] }, [
      `${sevLabel(sev)} ${counts[sev]}`,
    ]));
  }
  box.append(summary);

  for (const g of groups) {
    if (g.events.length === 1) {
      box.append(activeEventRow(v, g.events[0]));
      continue;
    }
    const children = v.expanded.has(g.key)
      ? el('div', { class: 'nva-group-children' }, g.events.map((ev) => activeEventRow(v, ev, { child: true })))
      : null;
    box.append(el('div', { class: 'nva-group' }, [activeGroupHeader(v, g), children].filter(Boolean)));
  }

  v.dom.listEl.replaceChildren(box);
  syncRowChecks(v);
  refreshBatchBar(v);
  renderDetail(v);
}

/* ---- active: data --------------------------------------------------------- */

async function activeLoad(v, { reset = true } = {}) {
  if (!isLive(v) || v.tab !== 'active') return;
  const seq = (v.loadSeq = (v.loadSeq || 0) + 1);
  if (reset && v.dom.listEl) v.dom.listEl.replaceChildren(skeletonRows(4));
  try {
    const params = new URLSearchParams();
    params.set('state', 'open');
    params.set('limit', String(PAGE_LIMIT));
    const tr = explicitTimeRange();
    if (tr.since) params.set('since', tr.since);
    if (tr.until) params.set('until', tr.until);
    const res = await api.get(`/events?${params.toString()}`);
    if (!isLive(v) || seq !== v.loadSeq) return;
    const fresh = ((res && res.items) || []).filter((e) => e && e.id && e.state === 'open');
    if (reset) {
      v.items = fresh;
      const ids = new Set(v.items.map((e) => e.id));
      for (const id of Array.from(v.selection)) if (!ids.has(id)) v.selection.delete(id);
      if (v.selectedId && !ids.has(v.selectedId)) v.selectedId = null;
    } else {
      for (const ev of fresh) {
        const i = v.items.findIndex((x) => x.id === ev.id);
        if (i >= 0) v.items[i] = ev;
        else v.items.push(ev);
      }
    }
    renderActiveList(v);
  } catch (err) {
    if (!isLive(v) || seq !== v.loadSeq) return;
    if (reset && v.dom.listEl) {
      v.dom.listEl.replaceChildren(el('div', { class: 'panel empty-state nva-empty' }, [
        uiIcon('warning'),
        el('div', {}, [t('alerts.active.loadFailed')]),
        el('div', { class: 'nva-sub' }, [errText(err)]),
        el('button', { class: 'btn btn-ghost', type: 'button', onclick: () => activeLoad(v, { reset: true }) }, [t('alerts.load.retry')]),
      ]));
    } else {
      toast(t('alerts.active.refreshFailed', { error: errText(err) }), 'error');
    }
  }
}

function activeReconcile(v, ev) {
  if (!isLive(v) || v.tab !== 'active') return;
  if (!ev || !ev.id) return;
  const i = v.items.findIndex((x) => x.id === ev.id);
  if (ev.state === 'open') {
    if (i >= 0) v.items[i] = ev;
    else v.items.unshift(ev);
    if (v.items.length > PAGE_LIMIT) v.items = sortEvents(v.items).slice(0, PAGE_LIMIT);
    renderActiveList(v);
    return;
  }
  if (i >= 0) {
    v.items.splice(i, 1);
    v.selection.delete(ev.id);
    if (v.selectedId === ev.id) v.selectedId = null;
    renderActiveList(v);
  }
}

/* ---- active: filter bar ---------------------------------------------------- */

function renderActiveTab(host) {
  const v = freshView('active');
  view = v;
  v.dom.sevChips = new Map();
  v.dom.rowRefs = new Map();

  v.dom.banner = el('div', { class: 'nva-banner', hidden: true, role: 'status' }, [
    uiIcon('warning', 15),
    el('span', {}, [t('alerts.banner.reconnecting')]),
  ]);
  const retryBtn = el('button', {
    class: 'btn btn-sm btn-ghost',
    type: 'button',
    title: t('alerts.banner.retryTitle'),
  }, [t('alerts.banner.retryNow')]);
  retryBtn.addEventListener('click', () => reconnectNow());
  v.dom.banner.append(retryBtn);

  const filterSection = activeBuildFilterBar(v);
  v.dom.listEl = el('div', { class: 'nva-list-pane-body' }, [skeletonRows(4)]);
  v.dom.detailEl = el('aside', { class: 'nva-detail-pane', 'aria-label': t('alerts.detail.aria') }, [detailEmpty()]);
  v.dom.splitEl = el('div', { class: 'nva-split' }, [
    el('div', { class: 'nva-list-pane' }, [v.dom.listEl]),
    v.dom.detailEl,
  ]);

  host.replaceChildren(v.dom.banner, filterSection, v.dom.splitEl);

  refreshCameraOptions();
  syncFilterControls(v);
  renderDetail(v);
  activeLoad(v, { reset: true });
  updateWsBanner();
}

function activeBuildFilterBar(v) {
  v.dom.camSel = el('select', {
    class: 'input nva-cam',
    title: t('alerts.filters.cameraTitle'),
    'aria-label': t('alerts.filters.cameraAria'),
  });
  v.dom.camSel.addEventListener('change', () => {
    filters.camera = v.dom.camSel.value;
    syncHash();
    renderActiveList(v);
  });

  const sevGroup = el('div', { class: 'nva-sev-group' });
  v.dom.allChip = el('button', {
    class: 'nvx-chip-toggle nva-chip-toggle active',
    type: 'button',
    title: t('alerts.filters.allSeverities'),
  }, [t('alerts.filters.severityAll')]);
  v.dom.allChip.addEventListener('click', () => {
    filters.sev = new Set(SEVERITIES);
    syncFilterControls(v);
    syncHash();
    renderActiveList(v);
  });
  sevGroup.append(v.dom.allChip);
  for (const sev of SEVERITIES) {
    const chip = el('button', {
      class: 'nvx-chip-toggle nva-chip-toggle active',
      type: 'button',
      'data-sev': sev,
      title: t('alerts.filters.toggleSev', { sev: sevLabel(sev) }),
    }, [sevLabel(sev)]);
    chip.addEventListener('click', () => {
      if (filters.sev.has(sev)) filters.sev.delete(sev);
      else filters.sev.add(sev);
      if (!filters.sev.size) filters.sev = new Set(SEVERITIES);
      syncFilterControls(v);
      syncHash();
      renderActiveList(v);
    });
    v.dom.sevChips.set(sev, chip);
    sevGroup.append(chip);
  }

  v.dom.searchInp = el('input', {
    class: 'input nva-search',
    type: 'search',
    placeholder: t('alerts.filters.searchPlaceholder'),
    title: t('alerts.filters.searchTitle'),
    'aria-label': t('alerts.filters.searchAria'),
  });
  const onSearch = debounce(() => {
    if (!isLive(v) || !v.dom.searchInp) return;
    filters.q = v.dom.searchInp.value.trim();
    syncHash();
    renderActiveList(v);
  }, 250);
  v.dom.searchInp.addEventListener('input', onSearch);

  v.dom.confirmAllBtn = el('button', {
    class: 'btn btn-sm nva-quick',
    type: 'button',
    title: t('alerts.filters.confirmAllTitle'),
  }, [t('alerts.filters.confirmAllFiltered')]);
  v.dom.confirmAllBtn.addEventListener('click', () => confirmAllFiltered(v, v.dom.confirmAllBtn));

  const bar = el('div', { class: 'panel nva-filterbar' }, [
    v.dom.camSel,
    sevGroup,
    v.dom.searchInp,
    el('span', { class: 'flex-spacer' }),
    v.dom.confirmAllBtn,
  ]);

  return el('div', { class: 'nva-filter-wrap' }, [bar, buildBatchBar(v)]);
}

function syncFilterControls(v) {
  if (!isLive(v) || !v.dom) return;
  for (const [sev, chip] of v.dom.sevChips || new Map()) {
    chip.classList.toggle('active', filters.sev.has(sev));
  }
  if (v.dom.allChip) v.dom.allChip.classList.toggle('active', filters.sev.size === SEVERITIES.length);
  if (v.dom.searchInp && v.dom.searchInp.value !== filters.q) v.dom.searchInp.value = filters.q;
  if (v.dom.camSel) {
    if (filters.camera && !Array.from(v.dom.camSel.options).some((o) => o.value === filters.camera)) {
      v.dom.camSel.append(el('option', { value: filters.camera }, [filters.camera]));
    }
    v.dom.camSel.value = filters.camera || '';
  }
  if (v.dom.stateSel) v.dom.stateSel.value = historyStateValue();
  if (v.dom.rangeSel) {
    if (hasCustomHistoryRange()) {
      if (!Array.from(v.dom.rangeSel.options).some((o) => o.value === 'custom')) {
        v.dom.rangeSel.append(el('option', { value: 'custom' }, [t('alerts.filters.rangeCustom')]));
      }
      v.dom.rangeSel.value = 'custom';
    } else {
      v.dom.rangeSel.value = ['1h', '24h', '7d', 'all'].includes(filters.range) ? filters.range : '24h';
    }
  }
}

/* ================================================================== history */

function historyVisibleItems(v) {
  return (v.items || []).filter(historyMatches);
}

function historyEventRow(v, ev) {
  const selected = ev.id === v.selectedId;
  const sev = SEVERITIES.includes(ev.severity) ? ev.severity : 'medium';
  const check = makeCheck(v, ev);

  const thumb = el('img', { class: 'nva-hrow-thumb', alt: t('alerts.history.thumbAlt') });
  thumb.addEventListener('load', () => { thumb.style.visibility = 'visible'; });
  thumb.addEventListener('error', () => { thumb.style.visibility = 'hidden'; });
  thumb.style.visibility = 'hidden';
  thumb.src = mediaUrl(`/events/${ev.id}/snapshot.jpg`);

  const row = el('div', {
    class: ['nva-hrow', selected ? 'selected' : ''],
    role: 'button',
    tabindex: 0,
    'aria-pressed': String(selected),
    dataset: { eventId: ev.id },
  }, [
    check,
    el('div', { class: 'nva-hrow-thumb-wrap' }, [thumb, uiIcon('camera', 18)]),
    el('div', { class: 'nva-hrow-main' }, [
      el('div', { class: 'nva-hrow-top' }, [
        sevChipNode(sev),
        el('span', { class: 'nva-hrow-title' }, [ev.title || ev.rule_name || t('alerts.history.noTitle')]),
        stateBadge(ev.state),
      ]),
      el('div', { class: 'nva-hrow-meta' }, [
        el('span', {}, [ev.camera_name || ev.camera_id || '—']),
        el('span', { class: 'nva-hrow-type' }, [familyLabel(ev.type)]),
        el('span', {}, [formatTime(ev.started_at)]),
        relativeTimeEl(ev.started_at),
      ]),
    ]),
  ]);
  const select = () => {
    if (v.selectedId === ev.id) return;
    v.selectedId = ev.id;
    renderHistoryList(v);
  };
  row.addEventListener('click', (e) => {
    if (e.target.closest('.ev-check')) return;
    select();
  });
  row.addEventListener('keydown', (e) => {
    if (e.target !== row) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      select();
    }
  });
  return row;
}

function renderHistoryList(v) {
  if (!isLive(v) || v.tab !== 'history' || !v.dom.listEl) return;
  const shown = historyVisibleItems(v);
  ensureSelection(v, shown);

  if (!shown.length) {
    const clearBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('alerts.history.clearFilters')]);
    clearBtn.addEventListener('click', () => {
      filters = defaultFilters();
      syncHash();
      syncFilterControls(v);
      historyLoad(v, { reset: true });
    });
    v.dom.listEl.replaceChildren(el('div', { class: 'panel empty-state nva-empty' }, [
      uiIcon('events'),
      el('div', {}, [t('alerts.history.emptyTitle')]),
      el('div', { class: 'nva-sub' }, [t('alerts.history.emptySub')]),
      isDefaultFilters() ? null : clearBtn,
    ].filter(Boolean)));
    refreshBatchBar(v);
    renderDetail(v);
    return;
  }

  const box = el('div', { class: 'nva-hlist', role: 'list', 'aria-label': t('alerts.history.listAria') });
  for (const ev of shown) box.append(historyEventRow(v, ev));
  if (v.cursor) {
    const more = el('button', { class: 'btn btn-ghost nva-load-more', type: 'button' }, [t('alerts.history.loadMore')]);
    more.addEventListener('click', () => {
      more.disabled = true;
      more.textContent = t('alerts.history.loading');
      historyLoad(v, { reset: false });
    });
    box.append(more);
  }
  v.dom.listEl.replaceChildren(box);
  syncRowChecks(v);
  refreshBatchBar(v);
  renderDetail(v);
}

function historyBuildQuery(v, reset) {
  const params = new URLSearchParams();
  if (filters.camera) params.set('camera_id', filters.camera);
  const sevs = SEVERITIES.filter((s) => filters.sev.has(s));
  if (sevs.length && sevs.length < SEVERITIES.length) params.set('severity', sevs.join(','));
  const st = historyStateValue();
  if (st) params.set('state', st);
  const tr = effectiveHistoryRange();
  if (tr.since) params.set('since', tr.since);
  if (tr.until) params.set('until', tr.until);
  params.set('limit', String(HISTORY_LIMIT));
  if (!reset && v.cursor) params.set('cursor', v.cursor);
  return params.toString();
}

async function historyLoad(v, { reset = true } = {}) {
  if (!isLive(v) || v.tab !== 'history' || !v.dom.listEl) return;
  const seq = (v.loadSeq = (v.loadSeq || 0) + 1);
  if (reset) {
    v.cursor = null;
    v.dom.listEl.replaceChildren(skeletonRows(5));
  }
  try {
    const res = await api.get(`/events?${historyBuildQuery(v, reset)}`);
    if (!isLive(v) || seq !== v.loadSeq) return;
    const fresh = (res && res.items) || [];
    if (reset) {
      v.items = fresh.filter((e) => e && e.id);
      const ids = new Set(v.items.map((e) => e.id));
      for (const id of Array.from(v.selection)) if (!ids.has(id)) v.selection.delete(id);
      if (v.selectedId && !ids.has(v.selectedId)) v.selectedId = null;
    } else {
      v.items = v.items.concat(fresh.filter((e) => e && e.id));
    }
    v.cursor = (res && res.next_cursor) || null;
    renderHistoryList(v);
  } catch (err) {
    if (!isLive(v) || seq !== v.loadSeq) return;
    if (reset) {
      v.dom.listEl.replaceChildren(el('div', { class: 'panel empty-state nva-empty' }, [
        uiIcon('warning'),
        el('div', {}, [t('alerts.history.loadFailed')]),
        el('div', { class: 'nva-sub' }, [errText(err)]),
        el('button', { class: 'btn btn-ghost', type: 'button', onclick: () => historyLoad(v, { reset: true }) }, [t('alerts.load.retry')]),
      ]));
    } else {
      toast(errText(err), 'error');
    }
  }
}

/* ---- history: export ------------------------------------------------------ */

function historyExportQuery() {
  const params = new URLSearchParams();
  if (filters.camera) params.set('camera_id', filters.camera);
  const sevs = SEVERITIES.filter((s) => filters.sev.has(s));
  if (sevs.length && sevs.length < SEVERITIES.length) params.set('severity', sevs.join(','));
  const st = historyStateValue();
  if (st) params.set('state', st);
  const tr = effectiveHistoryRange();
  if (tr.since) params.set('since', tr.since);
  if (tr.until) params.set('until', tr.until);
  return params;
}

async function historyExportEvents(v, btn) {
  const format = v.dom.exportSel && v.dom.exportSel.value === 'csv' ? 'csv' : 'jsonl';
  const params = historyExportQuery();
  params.set('format', format);
  const headers = {};
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  const original = btn.textContent;
  btn.disabled = true;
  btn.textContent = t('alerts.export.exporting');
  try {
    const res = await fetch(`/api/v1/events/export?${params.toString()}`, { headers });
    if (!res.ok) {
      let message = res.statusText || `HTTP ${res.status}`;
      try {
        const env = await res.json();
        if (env && env.error && env.error.message) message = env.error.message;
      } catch {
        /* non-JSON error body */
      }
      throw new Error(message);
    }
    const blob = await res.blob();
    const stamp = new Date().toISOString().slice(0, 10);
    downloadBlob(`nanovision-events-${stamp}.${format}`, blob);
    toast(t('alerts.export.done', { format: format.toUpperCase(), size: (blob.size / 1024).toFixed(1) }), 'success');
  } catch (err) {
    toast(t('alerts.export.failed', { error: errText(err) }), 'error');
  } finally {
    if (btn.isConnected) {
      btn.disabled = false;
      btn.textContent = original;
    }
  }
}

/* ---- history: live sync --------------------------------------------------- */

function historySyncOpenEvents(v) {
  if (!isLive(v) || v.tab !== 'history') return;
  const map = state && state.openEvents;
  if (!map || typeof map.forEach !== 'function') return;
  let changed = false;
  map.forEach((ev, key) => {
    const id = ev && ev.id ? ev.id : key;
    if (v.knownOpen.has(id)) return;
    v.knownOpen.add(id);
    if (ev && historyMatches(ev) && !v.items.some((x) => x.id === id)) {
      v.items.unshift(ev);
      changed = true;
    }
  });
  if (changed) renderHistoryList(v);
}

function historyWsEvent(v, ev) {
  if (!isLive(v) || v.tab !== 'history' || !ev || !ev.id) return;
  const i = v.items.findIndex((x) => x.id === ev.id);
  if (i >= 0) {
    v.items[i] = { ...v.items[i], ...ev };
    renderHistoryList(v);
    return;
  }
  if (ev.state === 'open' && historyMatches(ev)) {
    v.items.unshift(ev);
    renderHistoryList(v);
  }
}

/* ---- history: filter bar --------------------------------------------------- */

function historyBuildFilterBar(v) {
  v.dom.camSel = el('select', {
    class: 'input nva-cam',
    title: t('alerts.filters.cameraTitle'),
    'aria-label': t('alerts.filters.cameraAria'),
  });
  v.dom.camSel.addEventListener('change', () => {
    filters.camera = v.dom.camSel.value;
    syncHash();
    historyLoad(v, { reset: true });
  });

  const sevGroup = el('div', { class: 'nva-sev-group' });
  v.dom.allChip = el('button', {
    class: 'nvx-chip-toggle nva-chip-toggle active',
    type: 'button',
    title: t('alerts.filters.allSeverities'),
  }, [t('alerts.filters.severityAll')]);
  v.dom.allChip.addEventListener('click', () => {
    filters.sev = new Set(SEVERITIES);
    syncFilterControls(v);
    syncHash();
    historyLoad(v, { reset: true });
  });
  sevGroup.append(v.dom.allChip);
  for (const sev of SEVERITIES) {
    const chip = el('button', {
      class: 'nvx-chip-toggle nva-chip-toggle active',
      type: 'button',
      'data-sev': sev,
      title: t('alerts.filters.toggleSev', { sev: sevLabel(sev) }),
    }, [sevLabel(sev)]);
    chip.addEventListener('click', () => {
      if (filters.sev.has(sev)) filters.sev.delete(sev);
      else filters.sev.add(sev);
      if (!filters.sev.size) filters.sev = new Set(SEVERITIES);
      syncFilterControls(v);
      syncHash();
      historyLoad(v, { reset: true });
    });
    v.dom.sevChips.set(sev, chip);
    sevGroup.append(chip);
  }

  v.dom.stateSel = el('select', {
    class: 'input',
    title: t('alerts.filters.stateAria'),
    'aria-label': t('alerts.filters.stateAria'),
  });
  for (const [val, label] of [
    ['', t('alerts.state.all')],
    ['open', t('alerts.filters.stateOpen')],
    ['acked', t('alerts.filters.stateAcked')],
    ['resolved', t('alerts.filters.stateResolved')],
    ['closed', t('alerts.filters.stateClosed')],
  ]) {
    v.dom.stateSel.append(el('option', { value: val }, [label]));
  }
  v.dom.stateSel.addEventListener('change', () => {
    filters.state = v.dom.stateSel.value;
    syncHash();
    historyLoad(v, { reset: true });
  });

  v.dom.rangeSel = el('select', {
    class: 'input',
    title: t('alerts.filters.range'),
    'aria-label': t('alerts.filters.range'),
  });
  for (const [val, label] of [
    ['1h', t('alerts.filters.range1h')],
    ['24h', t('alerts.filters.range24h')],
    ['7d', t('alerts.filters.range7d')],
    ['all', t('alerts.filters.rangeAll')],
  ]) {
    v.dom.rangeSel.append(el('option', { value: val }, [label]));
  }
  v.dom.rangeSel.addEventListener('change', () => {
    const val = v.dom.rangeSel.value;
    if (val === 'custom') return;
    filters.range = val;
    filters.since = '';
    filters.until = '';
    syncHash();
    historyLoad(v, { reset: true });
  });

  v.dom.searchInp = el('input', {
    class: 'input nva-search',
    type: 'search',
    placeholder: t('alerts.filters.searchHistoryPlaceholder'),
    title: t('alerts.filters.searchTitleHistory'),
    'aria-label': t('alerts.filters.searchAria'),
  });
  const onSearch = debounce(() => {
    if (!isLive(v) || !v.dom.searchInp) return;
    filters.q = v.dom.searchInp.value.trim();
    syncHash();
    renderHistoryList(v);
  }, 250);
  v.dom.searchInp.addEventListener('input', onSearch);

  v.dom.exportSel = el('select', {
    class: 'input nva-export-format',
    title: t('alerts.filters.exportFormat'),
    'aria-label': t('alerts.filters.exportFormat'),
  });
  v.dom.exportSel.append(el('option', { value: 'jsonl' }, ['JSONL']));
  v.dom.exportSel.append(el('option', { value: 'csv' }, ['CSV']));

  v.dom.exportBtn = el('button', {
    class: 'btn btn-sm nva-export',
    type: 'button',
    title: t('alerts.filters.exportTitle'),
  }, [t('alerts.filters.export')]);
  v.dom.exportBtn.addEventListener('click', () => historyExportEvents(v, v.dom.exportBtn));

  v.dom.confirmAllBtn = el('button', {
    class: 'btn btn-sm nva-quick',
    type: 'button',
    title: t('alerts.filters.confirmAllTitle'),
  }, [t('alerts.filters.confirmAllFiltered')]);
  v.dom.confirmAllBtn.addEventListener('click', () => confirmAllFiltered(v, v.dom.confirmAllBtn));

  const bar = el('div', { class: 'panel nva-filterbar' }, [
    v.dom.camSel,
    sevGroup,
    v.dom.stateSel,
    v.dom.rangeSel,
    v.dom.searchInp,
    v.dom.exportSel,
    v.dom.exportBtn,
    el('span', { class: 'flex-spacer' }),
    v.dom.confirmAllBtn,
  ]);
  return el('div', { class: 'nva-filter-wrap' }, [bar, buildBatchBar(v)]);
}

function renderHistoryTab(host) {
  const v = freshView('history');
  view = v;
  v.dom.sevChips = new Map();
  v.dom.rowRefs = new Map();
  v.knownOpen = new Set();
  const map = state && state.openEvents;
  if (map && typeof map.forEach === 'function') {
    map.forEach((ev, key) => v.knownOpen.add(ev && ev.id ? ev.id : key));
  }

  v.dom.banner = el('div', { class: 'nva-banner', hidden: true, role: 'status' }, [
    uiIcon('warning', 15),
    el('span', {}, [t('alerts.banner.reconnecting')]),
  ]);
  const retryBtn = el('button', {
    class: 'btn btn-sm btn-ghost',
    type: 'button',
    title: t('alerts.banner.retryTitle'),
  }, [t('alerts.banner.retryNow')]);
  retryBtn.addEventListener('click', () => reconnectNow());
  v.dom.banner.append(retryBtn);

  const filterSection = historyBuildFilterBar(v);
  v.dom.listEl = el('div', { class: 'nva-list-pane-body' }, [skeletonRows(5)]);
  v.dom.detailEl = el('aside', { class: 'nva-detail-pane', 'aria-label': t('alerts.detail.aria') }, [detailEmpty()]);
  v.dom.splitEl = el('div', { class: 'nva-split' }, [
    el('div', { class: 'nva-list-pane' }, [v.dom.listEl]),
    v.dom.detailEl,
  ]);

  host.replaceChildren(v.dom.banner, filterSection, v.dom.splitEl);

  refreshCameraOptions();
  syncFilterControls(v);
  renderDetail(v);
  historyLoad(v, { reset: true });
  updateWsBanner();
}

/* ==================================================================== page */

function updateWsBanner() {
  if (!view || !view.dom || !view.dom.banner) return;
  view.dom.banner.hidden = state.wsStatus === 'open';
}

function updateTabBadges() {
  let n = 0;
  const map = state && state.openEvents;
  if (map && typeof map.forEach === 'function') {
    map.forEach((ev) => {
      if (ev && ev.state === 'open') n += 1;
    });
  }
  const activeTab = tabButtons.get('active');
  if (activeTab && activeTab.badge) {
    activeTab.badge.textContent = n > 99 ? '99+' : String(n);
    activeTab.badge.hidden = n === 0;
    activeTab.badge.title = t('alerts.tab.openCount', { n });
  }
}

function refreshTabLinks() {
  for (const [tab, entry] of tabButtons) {
    if (entry && entry.link) entry.link.setAttribute('href', buildHash(tab));
  }
}

function updateTabChrome() {
  for (const [tab, entry] of tabButtons) {
    if (!entry || !entry.link) continue;
    const active = tab === currentTab;
    entry.link.classList.toggle('active', active);
    entry.link.setAttribute('aria-selected', String(active));
  }
}

function renderTab() {
  if (!contentEl || destroyed) return;
  updateTabChrome();
  refreshTabLinks();
  if (currentTab === 'history') renderHistoryTab(contentEl);
  else renderActiveTab(contentEl);
  refreshCameraOptions();
  updateWsBanner();
  updateTabBadges();
}

function switchTab(next) {
  if (next === currentTab) return;
  currentTab = next === 'history' ? 'history' : 'active';
  syncHash();
  renderTab();
}

function tabLink(tab, labelKey, withBadge = false) {
  const badge = withBadge ? el('span', { class: 'nva-tab-badge mono', hidden: true }) : null;
  const children = [el('span', {}, [t(labelKey)])];
  if (badge) children.push(badge);
  const link = el('a', {
    class: 'nva-tab',
    href: buildHash(tab),
    role: 'tab',
    'aria-selected': 'false',
  }, children);
  link.addEventListener('click', (e) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    e.preventDefault();
    switchTab(tab);
  });
  tabButtons.set(tab, { link, badge });
  return link;
}

function buildShell() {
  tabButtons = new Map();
  title = t('alerts.title');
  tabsEl = el('div', {
    class: 'nva-tabs',
    role: 'tablist',
    'aria-label': t('alerts.tabsAria'),
  }, [
    tabLink('active', 'alerts.tab.active', true),
    tabLink('history', 'alerts.tab.history'),
  ]);
  contentEl = el('div', { class: 'nva-content' });
  rootEl = el('div', { class: 'nva-page' }, [tabsEl, contentEl]);
}

/* ---- websocket / state handlers ------------------------------------------- */

function onWsEvent(msg) {
  if (destroyed || !view) return;
  const ev = msg && msg.event;
  if (!ev || !ev.id) return;
  if (view.tab === 'active') activeReconcile(view, ev);
  else if (view.tab === 'history') historyWsEvent(view, ev);
}

function onOpenEventsChange() {
  if (destroyed) return;
  updateTabBadges();
  if (view && view.tab === 'history') historySyncOpenEvents(view);
}

function onWsStatus() {
  updateWsBanner();
  const up = state.wsStatus === 'open';
  if (up && !wasWsOpen && view) {
    if (view.tab === 'active') activeLoad(view, { reset: true });
    else if (view.tab === 'history') historyLoad(view, { reset: true });
  }
  wasWsOpen = up;
}

function tick() {
  if (destroyed || !rootEl) return;
  refreshRelativeTimes(rootEl);
}

/* ---- router interface ------------------------------------------------------ */

export function render(container, params = null) {
  ensureStyles();
  destroyed = false;
  title = t('alerts.title');

  const q = params && typeof params.has === 'function' ? params : hashParams();
  currentTab = q.get('tab') === 'history' ? 'history' : 'active';
  filters = parseFilters(q);
  paramsSignature = signatureOf(currentTab, q);

  buildShell();
  if (container) container.replaceChildren(rootEl);

  updateTabChrome();
  refreshTabLinks();
  renderTab();
  loadCameras();
  updateTabBadges();
  wasWsOpen = state.wsStatus === 'open';
  updateWsBanner();

  unsubs = [];
  try { unsubs.push(WS.on('event.created', onWsEvent)); } catch { /* ws not wired */ }
  try { unsubs.push(WS.on('event.updated', onWsEvent)); } catch { /* ws not wired */ }
  try { unsubs.push(subscribe('openEvents', onOpenEventsChange)); } catch { /* state not wired */ }
  try { unsubs.push(subscribe('cameras', onCamerasChanged)); } catch { /* state not wired */ }
  try { unsubs.push(subscribe('wsStatus', onWsStatus)); } catch { /* state not wired */ }
  if (tickTimer !== null) clearInterval(tickTimer);
  tickTimer = setInterval(tick, 30000);
}

/** Router hook: hash changed to #/alerts?… while the page is already mounted. */
export function onRouteParams(params) {
  if (destroyed || !rootEl || !params || typeof params.has !== 'function') return;
  const nextTab = params.get('tab') === 'history' ? 'history' : 'active';
  const nextSig = signatureOf(nextTab, params);
  if (nextSig === paramsSignature) return;
  paramsSignature = nextSig;
  currentTab = nextTab;
  filters = parseFilters(params);
  renderTab();
  loadCameras();
}

export function destroy() {
  destroyed = true;
  for (const off of unsubs) {
    if (typeof off === 'function') {
      try { off(); } catch { /* noop */ }
    }
  }
  unsubs = [];
  if (tickTimer !== null) {
    clearInterval(tickTimer);
    tickTimer = null;
  }
  rootEl = null;
  contentEl = null;
  tabsEl = null;
  tabButtons = new Map();
  view = null;
  filters = defaultFilters();
  camerasCache = [];
  paramsSignature = '';
}
