// NanoVision UI toolkit: DOM builder, toasts, dialogs, formatting, icons.
// Formatting helpers are locale-aware (Intl.DateTimeFormat / Intl.NumberFormat)
// and resolve labels through i18n.js; everything else stays dependency-free.

import { t, getLocale, hasKey } from './i18n.js';

const ICONS = {
  live: '<rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/><path d="M10.2 7.2l4.6 2.8-4.6 2.8z" fill="currentColor" stroke="none"/>',
  cameras: '<path d="m22 8-6 4 6 4V8Z"/><rect x="2" y="6" width="14" height="12" rx="2"/>',
  rules: '<rect x="8" y="2" width="8" height="4" rx="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="m9 14 2 2 4-4"/>',
  events: '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
  settings: '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
  bell: '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>',
  'bell-off': '<path d="M8.7 3A6 6 0 0 1 18 8c0 4.5 1.2 7 2 8"/><path d="M17 17H3s3-2 3-8c0-.7.1-1.3.3-1.9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/><line x1="2" y1="2" x2="22" y2="22"/>',
  pencil: '<path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/>',
  edit: '<path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.5 2.5a2.12 2.12 0 0 1 3 3L12 15l-4 1 1-4Z"/>',
  eye: '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>',
  'eye-off': '<path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-10-8-10-8a18.45 18.45 0 0 1 5.06-5.94"/><path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 10 8 10 8a18.5 18.5 0 0 1-2.16 3.19"/><path d="M14.12 14.12a3 3 0 1 1-4.24-4.24"/><line x1="1" y1="1" x2="23" y2="23"/>',
  camera: '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/>',
  fullscreen: '<path d="M8 3H5a2 2 0 0 0-2 2v3"/><path d="M21 8V5a2 2 0 0 0-2-2h-3"/><path d="M3 16v3a2 2 0 0 0 2 2h3"/><path d="M16 21h3a2 2 0 0 0 2-2v-3"/>',
  close: '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
  plus: '<line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>',
  trash: '<path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><line x1="10" y1="11" x2="10" y2="17"/><line x1="14" y1="11" x2="14" y2="17"/>',
  play: '<polygon points="6 4 20 12 6 20 6 4"/>',
  pause: '<line x1="9" y1="5" x2="9" y2="19"/><line x1="15" y1="5" x2="15" y2="19"/>',
  grid: '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/>',
  refresh: '<polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/>',
  warning: '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
  info: '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
  check: '<polyline points="20 6 9 17 4 12"/>',
  dot: '<circle cx="12" cy="12" r="5" fill="currentColor" stroke="none"/>',
  chevron: '<polyline points="15 18 9 12 15 6"/>',
  'chevron-down': '<polyline points="6 9 12 15 18 9"/>',
  'chevron-right': '<polyline points="9 18 15 12 9 6"/>',
  'panel-right': '<rect x="3" y="3" width="18" height="18" rx="2"/><line x1="15" y1="3" x2="15" y2="21"/>',
  search: '<circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.2" y2="16.2"/>',
  expand: '<polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>',
  contract: '<polyline points="4 14 10 14 10 20"/><polyline points="20 10 14 10 14 4"/><line x1="14" y1="10" x2="21" y2="3"/><line x1="3" y1="21" x2="10" y2="14"/>',
  grip: '<circle cx="9" cy="6" r="1.4" fill="currentColor" stroke="none"/><circle cx="15" cy="6" r="1.4" fill="currentColor" stroke="none"/><circle cx="9" cy="12" r="1.4" fill="currentColor" stroke="none"/><circle cx="15" cy="12" r="1.4" fill="currentColor" stroke="none"/><circle cx="9" cy="18" r="1.4" fill="currentColor" stroke="none"/><circle cx="15" cy="18" r="1.4" fill="currentColor" stroke="none"/>',
  gauge: '<path d="M20.2 15.5a8.5 8.5 0 1 0-16.4 0"/><line x1="12" y1="13.5" x2="15.5" y2="9.5"/><circle cx="12" cy="14.5" r="1.4" fill="currentColor" stroke="none"/>',
  activity: '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
  zap: '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
  flame: '<path d="M12 22c4.4 0 7-2.9 7-6.8 0-3.2-2-5.6-3.6-7.2-.9 1.6-2 2.4-3.4 2.6.4-2.2-.2-4.3-2-6.6-2.6 2.2-5 5.5-5 11.2C5 18.9 7.6 22 12 22Z"/>',
  users: '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
  box: '<path d="M21 8v8l-9 5-9-5V8l9-5 9 5Z"/><path d="M3.3 8.3 12 13l8.7-4.7"/><line x1="12" y1="22" x2="12" y2="13"/>',
  book: '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2Z"/>',
  'arrow-up': '<line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/>',
  'arrow-down': '<line x1="12" y1="5" x2="12" y2="19"/><polyline points="19 12 12 19 5 12"/>',
  layers: '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
  move: '<polyline points="5 9 2 12 5 15"/><polyline points="9 5 12 2 15 5"/><polyline points="15 19 12 22 9 19"/><polyline points="19 9 22 12 19 15"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="12" y1="2" x2="12" y2="22"/>',
  globe: '<circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10Z"/>',
  sliders: '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
  database: '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>',
  film: '<rect x="2" y="2" width="20" height="20" rx="2.18"/><line x1="7" y1="2" x2="7" y2="22"/><line x1="17" y1="2" x2="17" y2="22"/><line x1="2" y1="12" x2="22" y2="12"/><line x1="2" y1="7" x2="7" y2="7"/><line x1="2" y1="17" x2="7" y2="17"/><line x1="17" y1="17" x2="22" y2="17"/><line x1="17" y1="7" x2="22" y2="7"/>',
  tag: '<path d="M20.59 13.41 13.42 20.6a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82Z"/><line x1="7" y1="7" x2="7.01" y2="7"/>',
  key: '<circle cx="7.5" cy="15.5" r="5.5"/><path d="m21 2-9.6 9.6"/><path d="m15.5 7.5 3 3L22 7l-3-3"/>',
  clock: '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
  languages: '<path d="m5 8 6 6"/><path d="m4 14 6-6 2-3"/><path d="M2 5h12"/><path d="M7 2h1"/><path d="m22 22-5-10-5 10"/><path d="M14 18h6"/>',
  storage: '<rect x="2" y="3" width="20" height="7" rx="2"/><rect x="2" y="14" width="20" height="7" rx="2"/><line x1="6" y1="6.5" x2="6.01" y2="6.5"/><line x1="6" y1="17.5" x2="6.01" y2="17.5"/>',
  chart: '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/><line x1="2" y1="20" x2="22" y2="20"/>',
  list: '<line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/>',
  external: '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/>',
  more: '<circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none"/><circle cx="19" cy="12" r="1.4" fill="currentColor" stroke="none"/><circle cx="5" cy="12" r="1.4" fill="currentColor" stroke="none"/>',
};

/**
 * Hyperscript-style DOM builder.
 * attrs: { class, dataset, style, on<event>, aria-*, and regular attributes }.
 * children: string | Node | array | null/false (skipped). Attributes are
 * applied AFTER children so <select value> works once options exist.
 */
export function el(tag, attrs = {}, children = null) {
  const node = document.createElement(tag);
  appendChildren(node, children);
  applyAttrs(node, attrs);
  return node;
}

function appendChildren(node, children) {
  if (children === null || children === undefined || children === false) return;
  if (Array.isArray(children)) {
    for (const c of children) appendChildren(node, c);
    return;
  }
  if (children instanceof Node) {
    node.appendChild(children);
  } else {
    node.appendChild(document.createTextNode(String(children)));
  }
}

function applyAttrs(node, attrs) {
  if (!attrs) return;
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') {
      node.className = Array.isArray(value) ? value.filter(Boolean).join(' ') : value;
    } else if (key === 'dataset') {
      Object.assign(node.dataset, value);
    } else if (key === 'style') {
      if (typeof value === 'string') node.style.cssText = value;
      else Object.assign(node.style, value);
    } else if (key.startsWith('on') && typeof value === 'function') {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (
      key === 'value' || key === 'checked' || key === 'disabled' || key === 'hidden' ||
      key === 'selected' || key === 'readOnly' || key === 'tabIndex' || key === 'open'
    ) {
      node[key] = value;
    } else {
      node.setAttribute(key, value === true ? '' : value);
    }
  }
}

/** Inline SVG icon by name (stroke style, currentColor). */
export function icon(name, size = 18) {
  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', String(size));
  svg.setAttribute('height', String(size));
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.8');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  svg.classList.add('icon', `icon-${name}`);
  svg.innerHTML = ICONS[name] || ICONS.dot;
  return svg;
}

/** Toast notification. kind: 'success' | 'error' | 'warn' | 'info'. */
let toastBox = null;
export function toast(message, kind = 'info', timeout = 4000) {
  if (!toastBox || !toastBox.isConnected) {
    toastBox = el('div', { id: 'nv-toasts', 'aria-live': 'polite' });
    document.body.appendChild(toastBox);
  }
  const iconName = kind === 'success' ? 'check' : kind === 'error' || kind === 'warn' ? 'warning' : 'info';
  const tEl = el('div', { class: ['toast', `toast-${kind}`], role: 'status' }, [
    el('span', { class: 'toast-icon' }, [icon(iconName, 15)]),
    el('div', { class: 'toast-msg' }, [String(message)]),
  ]);
  const dismiss = () => {
    if (!tEl.isConnected) return;
    tEl.classList.remove('show');
    setTimeout(() => tEl.remove(), 220);
  };
  tEl.addEventListener('click', dismiss);
  toastBox.appendChild(tEl);
  while (toastBox.children.length > 6) toastBox.firstElementChild.remove();
  requestAnimationFrame(() => tEl.classList.add('show'));
  if (timeout > 0) setTimeout(dismiss, timeout);
  return tEl;
}

// ---- labels -----------------------------------------------------------------

const SEVERITIES = ['info', 'low', 'medium', 'high', 'critical'];
const CAMERA_STATUSES = ['online', 'offline', 'connecting', 'disabled', 'error'];

/** Localized severity label ('info' ... 'critical'). */
export function severityLabel(sev) {
  const s = SEVERITIES.includes(sev) ? sev : 'medium';
  return t(`common.severity.${s}`);
}

/** Localized event-state label with raw-value fallback. */
export function eventStateLabel(st) {
  if (!st) return '';
  const key = `common.state.${st}`;
  return hasKey(key) ? t(key) : String(st);
}

/** Localized camera-status label ('online' ... 'error'). */
export function cameraStatusLabel(st) {
  const s = CAMERA_STATUSES.includes(st) ? st : 'offline';
  return t(`common.status.${s}`);
}

/** Localized metric-key label; falls back to the raw key. */
export function metricLabel(key) {
  if (!key) return '';
  const k = `common.metric.${key}`;
  return hasKey(k) ? t(k) : String(key);
}

/** Severity badge chip ('info'|'low'|'medium'|'high'|'critical'). */
export function severityChip(sev) {
  const s = SEVERITIES.includes(sev) ? sev : 'medium';
  return el('span', { class: ['chip', `sev-${s}`] }, [severityLabel(s)]);
}

/** Colored status dot for camera state ('online'|'offline'|'connecting'|'disabled'|'error'). */
export function statusDot(stateName) {
  const s = CAMERA_STATUSES.includes(stateName) ? stateName : 'offline';
  const label = cameraStatusLabel(s);
  return el('span', {
    class: ['status-dot', `dot-${s}`],
    role: 'img',
    'aria-label': t('common.status_dot_aria', { status: label }),
    title: label,
  });
}

/** Hex color for a severity. */
export function severityColor(sev) {
  return {
    info: '#64748b',
    low: '#38bdf8',
    medium: '#f59e0b',
    high: '#f97316',
    critical: '#ef4444',
  }[sev] || '#f59e0b';
}

// ---- time / number formatting (locale-aware) ---------------------------------

function localeTag() {
  return getLocale() === 'zh' ? 'zh-CN' : 'en-US';
}

const dtfCache = new Map();
function dtf(kind, opts) {
  const key = `${localeTag()}|${kind}`;
  let f = dtfCache.get(key);
  if (!f) {
    try {
      f = new Intl.DateTimeFormat(localeTag(), opts);
    } catch {
      f = null;
    }
    dtfCache.set(key, f);
  }
  return f;
}

function timeFormatter() {
  return dtf('time', { hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23' });
}

function dateFormatter() {
  return dtf('date', { year: 'numeric', month: '2-digit', day: '2-digit' });
}

const numCache = new Map();
function numberFormatter(maxFractionDigits = 0) {
  const digits = Math.max(0, Math.min(20, Number(maxFractionDigits) || 0));
  const key = `${localeTag()}|${digits}`;
  let f = numCache.get(key);
  if (!f) {
    try {
      f = new Intl.NumberFormat(localeTag(), {
        minimumFractionDigits: 0,
        maximumFractionDigits: digits,
      });
    } catch {
      f = null;
    }
    numCache.set(key, f);
  }
  return f;
}

/** Parse unix seconds or an RFC 3339 / ISO string into a Date (or null). */
export function parseTs(value) {
  if (value === null || value === undefined || value === '') return null;
  if (typeof value === 'number' && Number.isFinite(value)) {
    return new Date(value * 1000);
  }
  const n = Number(value);
  if (typeof value === 'string' && /^\d+(\.\d+)?$/.test(value) && Number.isFinite(n)) {
    return new Date(n * 1000);
  }
  const tParse = Date.parse(value);
  return Number.isNaN(tParse) ? null : new Date(tParse);
}

function pad(n) {
  return String(n).padStart(2, '0');
}

/** Local time-of-day string (locale-aware). */
export function tsString(value) {
  const d = parseTs(value);
  if (!d) return '—';
  const f = timeFormatter();
  if (f) {
    try {
      return f.format(d);
    } catch {
      // Fall through to manual formatting.
    }
  }
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

/** Full local date + time string (locale-aware). */
export function formatDateTime(value) {
  const d = parseTs(value);
  if (!d) return '';
  const df = dateFormatter();
  const tf = timeFormatter();
  if (df && tf) {
    try {
      return `${df.format(d)} ${tf.format(d)}`;
    } catch {
      // Fall through to manual formatting.
    }
  }
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${tsString(value)}`;
}

/**
 * Local time-of-day string for the given unix seconds / ISO value.
 * (Returns a plain string so it is safe inside template literals.)
 */
export function formatTime(value) {
  return tsString(value);
}

/** Time element variant: time text with the full local date as hover title. */
export function formatTimeEl(value) {
  const span = el('span', { class: 'time mono', title: formatDateTime(value) });
  span.textContent = tsString(value);
  return span;
}

/** Relative "12s ago" / "3m ago" string (locale-aware). */
export function relativeTime(value) {
  const d = parseTs(value);
  if (!d) return '—';
  const s = Math.max(0, (Date.now() - d.getTime()) / 1000);
  if (s < 5) return t('common.time.just_now');
  if (s < 60) return t('common.time.seconds_ago', { n: Math.floor(s) });
  if (s < 3600) return t('common.time.minutes_ago', { n: Math.floor(s / 60) });
  if (s < 86400) return t('common.time.hours_ago', { n: Math.floor(s / 3600) });
  return t('common.time.days_ago', { n: Math.floor(s / 86400) });
}

/** Element showing relative time, refreshed via refreshRelativeTimes(). */
export function relativeTimeEl(value) {
  const span = el('span', { class: 'rel-time', dataset: { ts: String(parseTs(value) ? parseTs(value).getTime() : '') } });
  span.textContent = relativeTime(value);
  return span;
}

export function refreshRelativeTimes(root = document) {
  root.querySelectorAll('[data-ts]').forEach((n) => {
    const ms = Number(n.dataset.ts);
    if (Number.isFinite(ms) && ms > 0) n.textContent = relativeTime(new Date(ms).toISOString());
  });
}

/** Localized duration for uptime strings ("2d 3h 4m"). */
export function humanDuration(value) {
  const s = Math.max(0, Math.floor(Number(value) || 0));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (d) {
    return [
      t('common.duration.days', { n: d }),
      t('common.duration.hours', { n: h }),
      t('common.duration.minutes', { n: m }),
    ].join(' ');
  }
  if (h) {
    return [
      t('common.duration.hours', { n: h }),
      t('common.duration.minutes', { n: m }),
    ].join(' ');
  }
  if (m) {
    return [
      t('common.duration.minutes', { n: m }),
      t('common.duration.seconds', { n: sec }),
    ].join(' ');
  }
  return t('common.duration.seconds', { n: sec });
}

/** Localized byte size string ("12.4 MB"). */
export function humanBytes(value) {
  const v = Number(value);
  if (!Number.isFinite(v) || v <= 0) {
    return `${numberFormatter(0).format(0)} ${t('common.unit.bytes')}`;
  }
  const units = ['bytes', 'kb', 'mb', 'gb', 'tb'];
  let x = v;
  let i = 0;
  while (x >= 1024 && i < units.length - 1) {
    x /= 1024;
    i += 1;
  }
  const digits = i === 0 || x >= 100 ? 0 : 1;
  return `${numberFormatter(digits).format(x)} ${t(`common.unit.${units[i]}`)}`;
}

// ---- dialog ---------------------------------------------------------------

/**
 * Small self-contained confirm dialog. Resolves true on confirm, false on
 * cancel / Esc / backdrop click. (Kept independent from components/modal.js.)
 */
export function confirmDialog(message, opts = {}) {
  const title = opts.title || t('common.confirm_title');
  const confirmText = opts.confirmText || t('common.confirm');
  const cancelText = opts.cancelText || t('common.cancel');
  const danger = opts.danger !== false;
  return new Promise((resolve) => {
    const finish = (val) => {
      document.removeEventListener('keydown', onKey, true);
      overlay.remove();
      resolve(val);
    };
    const onKey = (e) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        finish(false);
      } else if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        finish(true);
      }
    };
    const cancelBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [cancelText]);
    const okBtn = el('button', { class: ['btn', danger ? 'btn-danger' : 'btn-primary'], type: 'button' }, [confirmText]);
    cancelBtn.addEventListener('click', () => finish(false));
    okBtn.addEventListener('click', () => finish(true));
    const overlay = el('div', { class: 'nv-overlay' }, [
      el('div', { class: 'nv-dialog', role: 'alertdialog', 'aria-modal': 'true', 'aria-label': title }, [
        el('div', { class: 'nv-dialog-title' }, [title]),
        el('div', { class: 'nv-dialog-msg' }, [String(message)]),
        el('div', { class: 'nv-dialog-actions' }, [cancelBtn, okBtn]),
      ]),
    ]);
    overlay.addEventListener('mousedown', (e) => {
      if (e.target === overlay) finish(false);
    });
    document.addEventListener('keydown', onKey, true);
    document.body.appendChild(overlay);
    okBtn.focus();
  });
}

/** Trigger a client-side download of a Blob. */
export function downloadBlob(name, blob) {
  const url = URL.createObjectURL(blob);
  const a = el('a', { href: url, download: name || 'download' });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

/** Classic trailing debounce. */
export function debounce(fn, ms = 200) {
  let timer = null;
  const wrapped = (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
  wrapped.cancel = () => clearTimeout(timer);
  return wrapped;
}

/** Format a metric value for display: integers plain, others 1 decimal. */
export function fmtNum(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  if (Number.isInteger(n)) return numberFormatter(0).format(n);
  if (Math.abs(n) >= 100) return numberFormatter(0).format(n);
  return numberFormatter(1).format(n);
}
