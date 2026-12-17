// Shared helpers for the camera workspace (pages/camera.js and camera*.js
// components): style injection, i18n label mappings with server-English
// fallback, API error translation, revision headers and small formatters.

import { t } from '../i18n.js';
import { api } from '../api.js';
import { fmtNum } from '../ui.js';
import { state, setState } from '../state.js';

export const PANEL_IDS = ['alerts', 'rules', 'find', 'settings'];

export const SEVERITIES = ['info', 'low', 'medium', 'high', 'critical'];
export const EVENT_STATES = ['open', 'acked', 'closed', 'resolved'];
export const CAMERA_STATUSES = ['online', 'offline', 'connecting', 'disabled', 'error'];

/** Inject pages.css / rules.css / camera.css once (unique link ids). */
export function ensureCameraStyles() {
  const links = [
    ['nvx-pages-css', '/static/css/pages.css'],
    ['nvx-rules-css', '/static/css/rules.css'],
    ['nvx-camera-css', '/static/css/camera.css'],
  ];
  for (const [id, href] of links) {
    if (document.getElementById(id)) continue;
    const link = document.createElement('link');
    link.id = id;
    link.rel = 'stylesheet';
    link.href = href;
    document.head.append(link);
  }
}

/** Parse `#/camera/<id>?query` into { id, params }. */
export function parseCameraRoute() {
  const raw = location.hash || '';
  const qi = raw.indexOf('?');
  const pathPart = (qi >= 0 ? raw.slice(1, qi) : raw.slice(1)).replace(/^\/+|\/+$/g, '');
  const queryPart = qi >= 0 ? raw.slice(qi + 1) : '';
  const parts = pathPart.split('/').filter(Boolean);
  let id = '';
  if (parts[0] === 'camera' && parts[1]) {
    try {
      id = decodeURIComponent(parts[1]);
    } catch {
      id = parts[1];
    }
  }
  return { id, params: new URLSearchParams(queryPart) };
}

/** Read the `If-Match` revision guard for a rule/camera object. */
export function revHeaders(resource) {
  if (resource && resource.revision !== undefined && resource.revision !== null) {
    return { headers: { 'If-Match': `"${resource.revision}"` } };
  }
  return undefined;
}

/* ------------------------------------------------------------ mappings ---- */

/**
 * Translate a key, falling back to `fallback` when the key is absent from the
 * dictionaries. t() returns the key itself for missing entries.
 */
function tOr(key, fallback) {
  const value = t(key);
  if (value === key) return fallback;
  return value;
}

export function familyLabel(type, fallback = null) {
  if (!type) return fallback || '—';
  const key = `camera.family.${type}`;
  return tOr(key, fallback || String(type).replace(/_/g, ' '));
}

export function familyDescription(spec) {
  if (!spec) return '';
  const id = spec.id || spec.type;
  const key = id ? `camera.familyDesc.${id}` : '';
  const fb = spec.description || '';
  return key ? tOr(key, fb) : fb;
}

export function templateLabel(tpl) {
  if (!tpl) return '';
  const id = tpl.id || '';
  const key = id ? `camera.template.${id}` : '';
  return key ? tOr(key, tpl.name || id) : (tpl.name || '');
}

export function severityLabel(sev) {
  if (!sev) return '';
  return tOr(`camera.severity.${sev}`, String(sev));
}

export function stateLabel(st) {
  if (!st) return '';
  return tOr(`camera.state.${st}`, String(st));
}

export function statusLabel(st) {
  if (!st) return '';
  return tOr(`camera.status.${st}`, String(st));
}

export function vendorLabel(vendor) {
  if (!vendor) return '';
  return tOr(`camera.nvr.vendor.${vendor}`, String(vendor));
}

const KNOWN_METRICS = [
  'zone.count', 'zone.dwell_max', 'counting.count_in', 'counting.count_out',
  'counting.count_net', 'counting.rate_per_min', 'hotspot.peak', 'hotspot.cells',
];

export function metricLabel(key) {
  if (!key) return '';
  const directKey = `camera.metric.${key}`;
  const direct = tOr(directKey, null);
  if (direct !== null) return direct;
  if (String(key).startsWith('zone.count.')) {
    return t('camera.metric.zoneCountClass', { class: String(key).slice('zone.count.'.length) });
  }
  return String(key);
}

export const COMMON_METRIC_KEYS = KNOWN_METRICS;

/* -------------------------------------------------------------- errors ---- */

const ERROR_CODE_KEYS = {
  network_error: 'camera.error.network',
  validation_failed: 'camera.error.validation',
  not_found: 'camera.error.notFound',
  nvr_not_configured: 'camera.error.nvrNotConfigured',
  unsupported_capability: 'camera.error.unsupportedCapability',
  onvif_error: 'camera.error.onvif',
  dependency_unavailable: 'camera.error.dependency',
  internal_error: 'camera.error.internal',
  reid_disabled: 'camera.error.reidDisabled',
  reid_no_detector: 'camera.error.reidNoDetector',
  invalid_image: 'camera.error.invalidImage',
  payload_too_large: 'camera.error.payloadTooLarge',
  camera_offline: 'camera.error.cameraOffline',
  not_onvif: 'camera.error.notOnvif',
  probe_failed: 'camera.error.probeFailed',
  conflict: 'camera.error.conflict',
  revision_conflict: 'camera.error.conflict',
  stale_revision: 'camera.error.conflict',
  invalid_rule: 'camera.error.invalidRule',
};

/** Localized error text: known err.code translation first, server message fallback. */
export function apiErrorText(err) {
  if (!err) return t('camera.error.requestFailed');
  const code = err.code ? String(err.code) : '';
  if (code && ERROR_CODE_KEYS[code]) return t(ERROR_CODE_KEYS[code]);
  if (err.status === 409) return t('camera.error.conflict');
  if (err.message) return String(err.message);
  if (code) return code;
  return t('camera.error.requestFailed');
}

/* ------------------------------------------------------------- state ------ */

export function upsertCameraState(updated) {
  if (!updated || !updated.id) return;
  const arr = state.cameras.slice();
  const i = arr.findIndex((c) => c && c.id === updated.id);
  if (i >= 0) arr[i] = updated;
  else arr.push(updated);
  setState({ cameras: arr });
}

export function removeCameraState(cameraId) {
  const arr = state.cameras.filter((c) => c && c.id !== cameraId);
  setState({ cameras: arr });
}

export async function reloadRulesState() {
  const res = await api.get('/rules');
  const items = (res && res.items) || [];
  setState({ rules: items });
  return items;
}

export async function reloadCamerasState() {
  const res = await api.get('/cameras');
  const items = (res && res.items) || [];
  setState({ cameras: items });
  return items;
}

/**
 * PATCH a rule; retries once without capability-pack provenance fields when
 * the backend rejects unknown top-level keys.
 */
export async function patchRule(ruleId, data, rev) {
  try {
    return await api.patch(`/rules/${ruleId}`, data, rev);
  } catch (err) {
    const hasExtras = data && (data.pack_id !== undefined || data.template_id !== undefined);
    if (hasExtras && err && (err.status === 400 || err.status === 422)) {
      const { pack_id, template_id, ...rest } = data;
      void pack_id;
      void template_id;
      return api.patch(`/rules/${ruleId}`, rest, rev);
    }
    throw err;
  }
}

/* ---------------------------------------------------------- formatters ---- */

export function fmtBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = n;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024;
    i += 1;
  }
  return `${fmtNum(value)} ${units[i]}`;
}

export function fmtScore(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  return n.toFixed(2);
}

export function clampNum(v, a, b) {
  return Math.min(b, Math.max(a, Number(v)));
}

/** Local date key "YYYY-MM-DD" for a Date or unix ms. */
export function dayKey(dateOrMs) {
  const d = dateOrMs instanceof Date ? dateOrMs : new Date(Number(dateOrMs));
  const pad = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

/** Local midnight Date for a "YYYY-MM-DD" string (null when invalid). */
export function dateFromDayKey(key) {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(key || ''));
  if (!m) return null;
  const d = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]), 0, 0, 0, 0);
  return Number.isNaN(d.getTime()) ? null : d;
}

/** Add days to a local Date (DST-safe by calendar fields). */
export function addDays(date, days) {
  const d = new Date(date.getFullYear(), date.getMonth(), date.getDate() + days, 0, 0, 0, 0);
  return d;
}

/** Make a simple status dot element with localized label/title. */
export function cameraStatusDot(cam) {
  const enabled = !cam || cam.enabled !== false;
  const st = !enabled ? 'disabled' : ((cam && cam.status && cam.status.state) || 'offline');
  const safe = CAMERA_STATUSES.includes(st) ? st : 'offline';
  const label = statusLabel(safe);
  const span = document.createElement('span');
  span.className = `status-dot dot-${safe}`;
  span.setAttribute('role', 'img');
  span.setAttribute('aria-label', label);
  span.setAttribute('title', label);
  return span;
}
