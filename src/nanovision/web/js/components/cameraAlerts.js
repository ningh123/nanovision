// Camera workspace — Alerts panel.
// Shows this camera's open alerts as a manageable list: severity chip, rule
// name, start time, hover-only 确认 (resolve) / 误报 (close) actions, row click
// opens the shared event detail modal, and links to the full Alerts page.
// Stays in sync with state.openEvents (and the control WS via main.js).

import { t } from '../i18n.js';
import { el, icon, toast, formatTime, relativeTime } from '../ui.js';
import { api } from '../api.js';
import { state, setState, subscribe } from '../state.js';
import { eventDetailModal } from './modal.js';
import { SEVERITIES, severityLabel, apiErrorText } from './cameraShared.js';

const SEV_RANK = { critical: 0, high: 1, medium: 2, low: 3, info: 4 };
const REFRESH_DEBOUNCE_MS = 180;

/**
 * @param {object} ctx { cameraId, camera }
 * @returns {{ root, onShow(), onHide(), setCamera(cam), destroy() }}
 */
export function createAlertsPanel(ctx) {
  const cameraId = ctx.cameraId;
  let destroyed = false;
  let items = [];
  let loaded = false;
  let loading = false;
  let loadError = null;
  let seq = 0;
  let refreshTimer = null;
  let unsub = null;

  const root = el('div', { class: 'cam-alerts' });

  function sortItems(list) {
    return list.slice().sort((a, b) => {
      const sa = SEV_RANK[a.severity] ?? SEV_RANK.medium;
      const sb = SEV_RANK[b.severity] ?? SEV_RANK.medium;
      if (sa !== sb) return sa - sb;
      const ta = a.started_at ? new Date(a.started_at).getTime() : 0;
      const tb = b.started_at ? new Date(b.started_at).getTime() : 0;
      if (ta !== tb) return tb - ta;
      return String(b.id).localeCompare(String(a.id));
    });
  }

  async function load({ silent = false } = {}) {
    if (destroyed) return;
    const my = ++seq;
    if (!silent) {
      loading = true;
      loadError = null;
      render();
    }
    try {
      const res = await api.get(
        `/events?camera_id=${encodeURIComponent(cameraId)}&state=open&limit=200`,
      );
      if (destroyed || my !== seq) return;
      const list = ((res && res.items) || []).filter((e) => e && e.id && e.state === 'open');
      items = sortItems(list);
      loaded = true;
      loadError = null;
    } catch (err) {
      if (destroyed || my !== seq) return;
      loadError = apiErrorText(err);
      if (!loaded) items = [];
    } finally {
      if (destroyed || my !== seq) return;
      loading = false;
      render();
    }
  }

  function scheduleRefresh() {
    if (destroyed) return;
    if (refreshTimer !== null) clearTimeout(refreshTimer);
    refreshTimer = setTimeout(() => {
      refreshTimer = null;
      load({ silent: true });
    }, REFRESH_DEBOUNCE_MS);
  }

  function removeOpenEventLocal(id) {
    const map = new Map(state.openEvents);
    if (map.delete(id)) {
      setState({ openEvents: map });
    }
    items = items.filter((ev) => ev.id !== id);
    if (!destroyed) render();
  }

  async function act(ev, action, btn) {
    if (btn) btn.disabled = true;
    try {
      await api.post(`/events/${encodeURIComponent(ev.id)}/${action}`);
      removeOpenEventLocal(ev.id);
      toast(
        t(action === 'resolve' ? 'camera.alerts.confirmToast' : 'camera.alerts.fpToast'),
        'success',
        2500,
      );
    } catch (err) {
      if (btn) btn.disabled = false;
      toast(t('camera.alerts.actionFailed', { msg: apiErrorText(err) }), 'error', 5000);
    }
  }

  function openDetail(ev) {
    eventDetailModal(ev, {
      onChanged: (updated) => {
        if (!updated || !updated.id || destroyed) return;
        if (updated.state !== 'open') {
          removeOpenEventLocal(updated.id);
        } else {
          items = items.map((x) => (x.id === updated.id ? updated : x));
          render();
        }
      },
    });
  }

  function sevKey(sev) {
    return SEVERITIES.includes(sev) ? sev : 'medium';
  }

  function row(ev) {
    const sev = sevKey(ev.severity);
    const rule = ev.rule_name || ev.title || ev.type || t('camera.alerts.fallback');
    const confirmBtn = el('button', {
      class: 'cam-alert-act cam-alert-confirm',
      type: 'button',
      title: t('camera.alerts.confirmTitle'),
    }, [t('camera.alerts.confirm')]);
    confirmBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      act(ev, 'resolve', confirmBtn);
    });
    const fpBtn = el('button', {
      class: 'cam-alert-act cam-alert-fp',
      type: 'button',
      title: t('camera.alerts.fpTitle'),
    }, [t('camera.alerts.fp')]);
    fpBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      act(ev, 'close', fpBtn);
    });

    const timeEl = el('span', { class: 'cam-alert-time mono' }, [formatTime(ev.started_at)]);
    const relEl = el('span', { class: 'cam-alert-rel' }, [relativeTime(ev.started_at)]);
    const node = el('div', {
      class: `cam-alert-row sev-${sev}`,
      role: 'button',
      tabindex: 0,
      dataset: { eventId: ev.id || '' },
      title: t('camera.alerts.openDetail'),
    }, [
      el('span', { class: `cam-alert-sev chip sev-${sev}` }, [severityLabel(sev)]),
      el('div', { class: 'cam-alert-main' }, [
        el('div', { class: 'cam-alert-name' }, [rule]),
        el('div', { class: 'cam-alert-meta' }, [timeEl, relEl]),
      ]),
      el('div', { class: 'cam-alert-actions' }, [confirmBtn, fpBtn]),
    ]);
    const open = (e) => {
      if (e) e.stopPropagation();
      openDetail(ev);
    };
    node.addEventListener('click', (e) => {
      if (e.target.closest('.cam-alert-actions')) return;
      open(e);
    });
    node.addEventListener('keydown', (e) => {
      if (e.target !== node) return;
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        open(e);
      }
    });
    return node;
  }

  function render() {
    if (destroyed) return;
    const wrap = el('div', { class: 'cam-alerts-wrap' });
    const alertsHref = `#/alerts?tab=active&camera=${encodeURIComponent(cameraId)}`;
    const historyHref = `#/alerts?tab=history&camera=${encodeURIComponent(cameraId)}`;

    const refreshBtn = el('button', {
      class: 'btn btn-icon btn-ghost btn-sm',
      type: 'button',
      title: t('camera.alerts.refresh'),
      'aria-label': t('camera.alerts.refresh'),
    }, [icon('refresh', 14)]);
    refreshBtn.addEventListener('click', () => load({ silent: false }));

    wrap.append(el('div', { class: 'cam-alerts-head' }, [
      el('span', { class: 'cam-alerts-count' }, [t('camera.alerts.openCount', { n: items.length })]),
      el('span', { class: 'flex-spacer' }),
      refreshBtn,
      el('a', { class: 'btn btn-ghost btn-sm cam-alerts-link', href: alertsHref }, [
        icon('external', 13),
        el('span', {}, [t('camera.alerts.openPage')]),
      ]),
    ]));

    if (loadError && !loaded) {
      const retry = el('button', { class: 'btn btn-sm', type: 'button' }, [t('camera.common.retry')]);
      retry.addEventListener('click', () => load());
      wrap.append(el('div', { class: 'cam-panel-empty' }, [
        icon('warning', 22),
        el('div', {}, [loadError]),
        retry,
      ]));
      root.replaceChildren(wrap);
      return;
    }

    if (!loaded && loading) {
      wrap.append(el('div', { class: 'cam-panel-loading' }, [
        el('span', { class: 'spinner' }), el('span', {}, [t('camera.common.loading')]),
      ]));
      root.replaceChildren(wrap);
      return;
    }

    if (!items.length) {
      wrap.append(el('div', { class: 'cam-panel-empty' }, [
        icon('bell', 24),
        el('div', {}, [t('camera.alerts.emptyTitle')]),
        el('div', { class: 'nvx-hint' }, [t('camera.alerts.emptySub')]),
        el('a', { class: 'btn btn-ghost btn-sm', href: historyHref }, [
          icon('events', 13),
          el('span', {}, [t('camera.alerts.historyPage')]),
        ]),
      ]));
      root.replaceChildren(wrap);
      return;
    }

    const list = el('div', { class: 'cam-alert-list', role: 'list', 'aria-label': t('camera.alerts.listAria') });
    for (const ev of items) list.append(row(ev));
    wrap.append(list);
    wrap.append(el('div', { class: 'cam-alerts-foot' }, [
      el('a', { class: 'nvs-sub cam-alerts-link', href: historyHref }, [t('camera.alerts.historyPage')]),
    ]));
    root.replaceChildren(wrap);
  }

  function onShow() {
    if (destroyed) return;
    if (!loaded && !loading) load();
  }

  function onHide() {
    // Keep data in memory; refresh next time the panel is shown.
  }

  function setCamera() {
    // Camera id is fixed for this panel instance; page rebuilds on navigation.
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    seq += 1;
    if (refreshTimer !== null) {
      clearTimeout(refreshTimer);
      refreshTimer = null;
    }
    if (unsub) {
      try { unsub(); } catch { /* noop */ }
      unsub = null;
    }
    items = [];
    root.replaceChildren();
  }

  try {
    unsub = subscribe('openEvents', scheduleRefresh);
  } catch {
    unsub = null;
  }
  render();
  load();

  return { root, onShow, onHide, setCamera, destroy };
}
