// Per-tile alert overlays for the live wall.
//
// Every camera tile renders the OPEN events of its own camera:
//   - tile border/glow colour = highest severity among the camera's open events
//   - at most MAX_VISIBLE compact strips at the top of the tile (severity,
//     rule name, start time, ack ✓); clicking a strip opens the shared event
//     detail modal
//   - when more than MAX_VISIBLE events are open, a "more" button opens a
//     popover listing every open event for this camera with per-row ack and
//     an "Acknowledge all" action (POST /events/batch {action:"ack", ids})
//   - acknowledgement removes the event from state.openEvents optimistically;
//     the WS event.updated confirms. Events resolved by the engine (rule
//     resolve_mode="auto") leave the map the same way and disappear here.
//
// Public API (used by components/tile.js):
//   syncTileAlerts(layer, events, { root })  — reconcile a tile's layer
//   destroyTileAlerts(layer)                 — drop listeners / context

import { api } from '../api.js';
import { el, icon, parseTs, formatTime, toast } from '../ui.js';
import { state, setState } from '../state.js';
import { t } from '../i18n.js';
import { eventDetailModal } from './modal.js';

const MAX_VISIBLE = 2; // strips shown before the "more" button
const BATCH_MAX = 200; // keep /events/batch requests comfortably small
const SEVS = ['info', 'low', 'medium', 'high', 'critical'];
const SEV_RANK = { info: 1, low: 2, medium: 3, high: 4, critical: 5 };
const SEV_CLASSES = SEVS.map((s) => `alarm-sev-${s}`);

// layer element -> { events, open, root, onDoc, onKey }
const ctxByLayer = new WeakMap();

// ---- helpers ---------------------------------------------------------------

function sevOf(event) {
  return SEVS.includes(event && event.severity) ? event.severity : 'medium';
}

function startMs(ev) {
  const d = parseTs(ev && ev.started_at);
  return d ? d.getTime() : 0;
}

function eventName(ev) {
  return ev.rule_name || ev.title || ev.type || t('common.event');
}

function sortEvents(events) {
  return events.slice().sort((a, b) => {
    const sa = SEV_RANK[sevOf(a)];
    const sb = SEV_RANK[sevOf(b)];
    if (sa !== sb) return sb - sa;
    return startMs(b) - startMs(a);
  });
}

function topSeverity(events) {
  let top = null;
  let rank = 0;
  for (const ev of events) {
    const sev = sevOf(ev);
    if (SEV_RANK[sev] > rank) {
      rank = SEV_RANK[sev];
      top = sev;
    }
  }
  return top;
}

function applyGlow(root, events) {
  if (!root) return;
  root.classList.remove('alarm', ...SEV_CLASSES);
  const top = topSeverity(events);
  if (top) root.classList.add('alarm', `alarm-sev-${top}`);
}

/** Remove acknowledged events from state.openEvents (WS confirms shortly). */
function removeOpenEvents(ids) {
  if (!ids || !ids.length) return;
  const next = new Map(state.openEvents);
  let changed = false;
  for (const id of ids) {
    if (next.delete(id)) changed = true;
  }
  if (changed) setState({ openEvents: next });
}

function actionFailed(err, kind) {
  const key = kind === 'close' ? 'live.alerts.false_positive_failed' : 'live.alerts.ack_failed';
  toast(
    t(key, { msg: (err && err.message) || t('common.unknown_error') }),
    'error',
    5000,
  );
}

async function confirmOne(event, btn) {
  if (btn) btn.disabled = true;
  try {
    // 确认 = the problem is resolved (terminal resolved state).
    await api.post(`/events/${encodeURIComponent(event.id)}/resolve`);
    removeOpenEvents([event.id]);
  } catch (err) {
    if (btn) btn.disabled = false;
    actionFailed(err, 'resolve');
  }
}

async function falsePositiveOne(event, btn) {
  if (btn) btn.disabled = true;
  try {
    // 误报 = mark as false positive / archive (terminal closed state).
    await api.post(`/events/${encodeURIComponent(event.id)}/close`);
    removeOpenEvents([event.id]);
  } catch (err) {
    if (btn) btn.disabled = false;
    actionFailed(err, 'close');
  }
}

async function confirmAll(events, btn) {
  const ids = events.map((ev) => ev && ev.id).filter(Boolean);
  if (!ids.length) return;
  if (btn) btn.disabled = true;
  try {
    for (let i = 0; i < ids.length; i += BATCH_MAX) {
      await api.post('/events/batch', { action: 'resolve', ids: ids.slice(i, i + BATCH_MAX) });
    }
    removeOpenEvents(ids);
    toast(t('live.alerts.ack_all_done', { n: ids.length }), 'info', 3000);
  } catch (err) {
    if (btn) btn.disabled = false;
    actionFailed(err, 'resolve');
  }
}

function openDetail(event) {
  try {
    eventDetailModal(event);
  } catch {
    toast(`${eventName(event)}${event.camera_name ? ` — ${event.camera_name}` : ''}`, 'info', 4000);
  }
}

// ---- DOM builders ----------------------------------------------------------

function actionButtons(event) {
  const name = eventName(event);
  const confirmBtn = el('button', {
    class: 'tile-alert-action tile-alert-confirm',
    type: 'button',
    title: t('live.alerts.confirm_title'),
    'aria-label': t('live.alerts.confirm_aria', { name }),
  }, [t('live.alerts.confirm_btn')]);
  confirmBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    confirmOne(event, confirmBtn);
  });
  const fpBtn = el('button', {
    class: 'tile-alert-action tile-alert-fp',
    type: 'button',
    title: t('live.alerts.false_positive_title'),
    'aria-label': t('live.alerts.false_positive_aria', { name }),
  }, [t('live.alerts.false_positive_btn')]);
  fpBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    falsePositiveOne(event, fpBtn);
  });
  const wrap = el('span', { class: 'tile-alert-actions' }, [confirmBtn, fpBtn]);
  wrap.addEventListener('click', (e) => e.stopPropagation());
  return wrap;
}

function buildStrip(event) {
  const sev = sevOf(event);
  const sevLabel = t(`common.severity.${sev}`);
  const strip = el('div', {
    class: ['tile-alert', `sev-${sev}`],
    role: 'button',
    tabindex: 0,
    dataset: { eventId: event.id || '' },
    title: t('live.alerts.click_detail'),
  }, [
    el('span', { class: 'tile-alert-text' }, [
      el('span', { class: 'tile-alert-name' }, [`${sevLabel} · ${eventName(event)}`]),
      el('span', { class: 'tile-alert-sep' }, ['·']),
      el('span', { class: 'tile-alert-time mono' }, [formatTime(event.started_at)]),
    ]),
    actionButtons(event),
  ]);
  const activate = (e) => {
    if (e) e.stopPropagation();
    openDetail(event);
  };
  strip.addEventListener('click', (e) => {
    if (e.target.closest('.tile-alert-actions')) return;
    activate(e);
  });
  strip.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      activate(e);
    }
  });
  return strip;
}

function buildMoreButton(layer, hiddenCount, open) {
  const btn = el('button', {
    class: ['tile-alert-more', open ? 'active' : ''],
    type: 'button',
    'aria-haspopup': 'dialog',
    'aria-expanded': String(open),
  }, [
    el('span', {}, [t('live.alerts.more', { n: hiddenCount })]),
    icon('chevron-down', 12),
  ]);
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    setOpen(layer, !open);
  });
  return btn;
}

function buildPopover(layer, ctx) {
  const events = ctx.events;
  const allBtn = el('button', {
    class: 'tile-alert-pop-all',
    type: 'button',
  }, [el('span', {}, [t('live.alerts.ack_all')])]);
  allBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    confirmAll(events, allBtn);
  });

  const list = el('div', { class: 'tile-alert-pop-list', role: 'list' });
  for (const ev of events) {
    const sev = sevOf(ev);
    const row = el('div', {
      class: ['tile-alert-pop-row', `sev-${sev}`],
      role: 'listitem',
      tabindex: 0,
      dataset: { eventId: ev.id || '' },
    }, [
      el('span', { class: 'tile-alert-pop-dot' }),
      el('span', { class: 'tile-alert-pop-name' }, [eventName(ev)]),
      el('span', { class: 'tile-alert-pop-time mono' }, [formatTime(ev.started_at)]),
      actionButtons(ev),
    ]);
    const activate = (e) => {
      if (e) e.stopPropagation();
      setOpen(layer, false);
      openDetail(ev);
    };
    row.addEventListener('click', (e) => {
      if (e.target.closest('.tile-alert-actions')) return;
      activate(e);
    });
    row.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        activate(e);
      }
    });
    list.append(row);
  }

  const pop = el('div', {
    class: 'tile-alert-pop',
    role: 'dialog',
    'aria-label': t('live.alerts.active_title'),
    onmousedown: (e) => e.stopPropagation(),
  }, [
    el('div', { class: 'tile-alert-pop-head' }, [
      el('span', { class: 'tile-alert-pop-title' }, [
        t('live.alerts.active_count', { n: events.length }),
      ]),
      el('span', { class: 'flex-spacer' }),
      allBtn,
    ]),
    list,
  ]);
  pop.addEventListener('click', (e) => e.stopPropagation());

  // Constrain the popover to the tile's own height so it is never clipped.
  if (ctx.root && ctx.root.clientHeight) {
    const avail = Math.max(96, ctx.root.clientHeight - 118);
    pop.style.maxHeight = `${Math.min(300, avail)}px`;
  }
  return pop;
}

// ---- reconciliation --------------------------------------------------------

function detachListeners(ctx) {
  if (ctx.onDoc) {
    document.removeEventListener('mousedown', ctx.onDoc, true);
    ctx.onDoc = null;
  }
  if (ctx.onKey) {
    document.removeEventListener('keydown', ctx.onKey, true);
    ctx.onKey = null;
  }
}

function setOpen(layer, open) {
  const ctx = ctxByLayer.get(layer);
  if (!ctx) return;
  if (open === ctx.open) return;
  ctx.open = open;
  if (open) {
    ctx.onDoc = (e) => {
      const cur = ctxByLayer.get(layer);
      if (!cur || !cur.open) return;
      const pop = layer.querySelector('.tile-alert-pop');
      if (pop && pop.contains(e.target)) return;
      const more = layer.querySelector('.tile-alert-more');
      if (more && more.contains(e.target)) return;
      setOpen(layer, false);
    };
    ctx.onKey = (e) => {
      if (e.key === 'Escape') {
        setOpen(layer, false);
      }
    };
    document.addEventListener('mousedown', ctx.onDoc, true);
    document.addEventListener('keydown', ctx.onKey, true);
  } else {
    detachListeners(ctx);
  }
  render(layer);
}

function render(layer) {
  const ctx = ctxByLayer.get(layer);
  if (!ctx) return;
  const events = ctx.events;
  layer.replaceChildren();
  applyGlow(ctx.root, events);
  if (!events.length) {
    if (ctx.open) {
      ctx.open = false;
      detachListeners(ctx);
    }
    return;
  }
  if (events.length <= MAX_VISIBLE && ctx.open) {
    ctx.open = false;
    detachListeners(ctx);
  }
  for (const ev of events.slice(0, MAX_VISIBLE)) layer.append(buildStrip(ev));
  if (events.length > MAX_VISIBLE) {
    layer.append(buildMoreButton(layer, events.length - MAX_VISIBLE, ctx.open));
    if (ctx.open) layer.append(buildPopover(layer, ctx));
  }
}

/**
 * Reconcile a tile's alert layer with the open events of its camera.
 * `opts.root` is the tile root element that receives the severity glow.
 */
export function syncTileAlerts(layer, events, opts = {}) {
  if (!layer) return;
  let ctx = ctxByLayer.get(layer);
  if (!ctx) {
    ctx = { events: [], open: false, root: null, onDoc: null, onKey: null };
    ctxByLayer.set(layer, ctx);
    // Clicks anywhere in the alert overlay must never bubble to the tile's
    // click-to-open-camera handler.
    for (const type of ['click', 'dblclick', 'mousedown', 'pointerdown']) {
      layer.addEventListener(type, (e) => e.stopPropagation());
    }
  }
  if (opts.root) ctx.root = opts.root;
  const list = (Array.isArray(events) ? events : []).filter(
    (ev) => ev && ev.id && ev.state === 'open',
  );
  ctx.events = sortEvents(list);
  if (ctx.events.length <= MAX_VISIBLE && ctx.open) {
    ctx.open = false;
    detachListeners(ctx);
  }
  render(layer);
}

/** Drop document listeners for a tile that is being removed. */
export function destroyTileAlerts(layer) {
  if (!layer) return;
  const ctx = ctxByLayer.get(layer);
  if (!ctx) return;
  detachListeners(ctx);
  ctx.open = false;
  ctx.events = [];
  ctxByLayer.delete(layer);
}
