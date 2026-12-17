// Batch event operations shared by the Alerts page. Wraps POST /events/batch
// and POST /events/batch_by_filter. If the endpoints are unavailable (404), the
// first 404 flips a module flag so callers can disable the buttons with an
// explanatory tooltip instead of failing.

import { api } from '../api.js';
import { t } from '../i18n.js';

const ACTIONS = new Set(['ack', 'close', 'resolve']);
const MAX_IDS = 200;

let unavailable = false;

/** True once a batch endpoint answered 404 (buttons should disable). */
export function batchUnavailable() {
  return unavailable;
}

export function markBatchUnavailable() {
  unavailable = true;
}

/**
 * Run a batch action over explicit event ids (≤200).
 * @returns {{updated: number, failed: Array, events?: Array}}
 * @throws ApiError (status 404 marks batch ops unavailable)
 */
export async function batchEvents(action, ids) {
  if (!ACTIONS.has(action)) throw new Error(t('alerts.batch.unknownAction', { action }));
  const list = (Array.isArray(ids) ? ids : []).filter(Boolean).slice(0, MAX_IDS);
  if (!list.length) return { updated: 0, failed: [] };
  try {
    return await api.post('/events/batch', { action, ids: list });
  } catch (err) {
    if (err && err.status === 404) unavailable = true;
    throw err;
  }
}

/**
 * Run a batch action over a server-side filter (≤200 events).
 * `filter` accepts { camera_id?, rule_id?, severity?, state?, until? }.
 * `resolveOnlyIfAuto` passes the server's `resolve_only_if_auto` flag through
 * (resolve only; events whose rule has resolve_mode="manual" are skipped).
 * @returns {{matched: number, updated: number, failed: Array}}
 */
export async function batchByFilter(action, filter = {}, resolveOnlyIfAuto = false) {
  if (!ACTIONS.has(action)) throw new Error(t('alerts.batch.unknownAction', { action }));
  const clean = {};
  for (const key of ['camera_id', 'rule_id', 'severity', 'state', 'until']) {
    if (filter[key] !== undefined && filter[key] !== null && filter[key] !== '') clean[key] = filter[key];
  }
  const body = { action, filter: clean, limit: MAX_IDS };
  if (resolveOnlyIfAuto) body.resolve_only_if_auto = true;
  try {
    return await api.post('/events/batch_by_filter', body);
  } catch (err) {
    if (err && err.status === 404) unavailable = true;
    throw err;
  }
}

/** Tooltip text for disabled batch buttons (404 during rollout). */
export function batchDisabledReason() {
  return t('alerts.batch.unavailableDetail');
}

/** Apply a batch result to a plain event array (optimistic reconcile). */
export function applyBatchResult(items, result, fallbackState) {
  if (!Array.isArray(items)) return items;
  const byId = new Map();
  for (const ev of (result && result.events) || []) {
    if (ev && ev.id) byId.set(ev.id, ev);
  }
  const ids = new Set((result && result.acknowledged_ids) || []);
  return items.map((ev) => {
    if (!ev || !ev.id) return ev;
    if (byId.has(ev.id)) return byId.get(ev.id);
    if (ids.has(ev.id)) return { ...ev, state: fallbackState };
    return ev;
  });
}
