/* NanoVision web — modal dialogs (shared by all pages).
   Stable exports used by other modules:
     openModal({ title, content, actions, onClose, width, dismissible }) -> { close, root }
     confirmDialog(message, opts?) -> Promise<boolean>
     ruleFormModal({ camera, cameras, rule, zones, modelClasses, template, onSave, onClose })
       -> Promise<{ close, root }> (async: family specs / templates are fetched first)
     eventDetailModal(event, { onChanged })
     mountEventClip(container, eventId) — poll clip/status and mount <video>
     RULE_TYPE_INFO — legacy rule-type metadata, derived from the family
       fallback table in paramFields.js (kept for backward compatibility). */

import { el, toast, icon, formatTime, parseTs, relativeTime } from '../ui.js';
import { api, mediaUrl } from '../api.js';
import { t } from '../i18n.js';
import { FALLBACK_FAMILIES, fetchFamilySpecs, fetchTemplates, zonePolicy } from './paramFields.js';
import { buildRuleForm } from './ruleForm.js';

/* Legacy rule-type metadata derived from the registry fallback table so the
   zone semantics (needsZones) come from family specs, not hand-written flags. */
export const RULE_TYPE_INFO = Object.fromEntries(FALLBACK_FAMILIES.map((f) => [f.id, {
  label: f.name,
  desc: f.description,
  needsZones: zonePolicy(f).required,
}]));

/* ------------------------------------------------------------- helpers ---- */

/* Modal styles live in css/alerts.css (owned by the Alerts/Settings agent);
   load it on demand so dialogs opened from Live or the camera workspace are
   styled even when the Alerts page has not been visited yet. */
function ensureModalStyles() {
  if (typeof document === 'undefined') return;
  if (document.getElementById('nvx-alerts-css')) return;
  const link = document.createElement('link');
  link.id = 'nvx-alerts-css';
  link.rel = 'stylesheet';
  link.href = '/static/css/alerts.css';
  document.head.append(link);
}

function btnClass(kind) {
  if (kind === 'primary') return 'btn btn-primary';
  if (kind === 'danger') return 'btn btn-danger';
  return 'btn btn-ghost';
}

function errText(err) {
  return (err && err.message) || (err && err.code) || t('alerts.load.failed');
}

function sevChip(sev) {
  const s = ['info', 'low', 'medium', 'high', 'critical'].includes(sev) ? sev : 'medium';
  return el('span', { class: ['chip', `sev-${s}`] }, [t(`alerts.severity.${s}`)]);
}

function stateBadge(st) {
  const key = `alerts.state.${st}`;
  const label = t(key);
  return el('span', { class: `nvx-state-badge nvx-state-${st}` }, [label === key ? String(st || '') : label]);
}

function kvRow(key, value) {
  return el('div', { class: 'nvx-meta-row' }, [
    el('span', { class: 'nvx-k' }, [key]),
    el('span', { class: 'nvx-v' }, [value === null || value === undefined || value === '' ? '—' : String(value)]),
  ]);
}

function kvRowNode(key, node) {
  return el('div', { class: 'nvx-meta-row' }, [
    el('span', { class: 'nvx-k' }, [key]),
    el('span', { class: 'nvx-v' }, [node]),
  ]);
}

/** Event start time as whole unix seconds (or null when unparsable). */
function eventStartUnix(ev) {
  const d = parseTs(ev && ev.started_at);
  if (!d) return null;
  const ms = d.getTime();
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
}

/* ----------------------------------------------------------- openModal ---- */

export function openModal({ title, content, actions = [], onClose, width, dismissible = true } = {}) {
  ensureModalStyles();
  const overlay = el('div', { class: 'modal-overlay nvx-modal-overlay' });
  const modal = el('div', { class: 'modal-dialog nvx-modal', role: 'dialog', 'aria-modal': 'true' });
  if (width) modal.style.width = typeof width === 'number' ? width + 'px' : width;

  const head = el('div', { class: 'nvx-modal-head' }, [
    el('h3', { class: 'nvx-modal-title' }, [title || '']),
  ]);
  const closeBtn = el('button', {
    class: 'btn btn-icon',
    type: 'button',
    title: t('alerts.modal.close'),
    'aria-label': t('alerts.modal.close'),
  }, [icon('close')]);
  head.append(closeBtn);

  const body = el('div', { class: 'nvx-modal-body' });

  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    document.removeEventListener('keydown', onKey, true);
    overlay.remove();
    if (typeof onClose === 'function') onClose();
  };

  const onKey = (e) => {
    if (e.key === 'Escape' && dismissible) {
      e.preventDefault();
      e.stopPropagation();
      close();
    }
  };

  closeBtn.addEventListener('click', () => close());
  overlay.addEventListener('mousedown', (e) => {
    if (dismissible && e.target === overlay) close();
  });
  document.addEventListener('keydown', onKey, true);

  if (Array.isArray(actions) && actions.length) {
    const foot = el('div', { class: 'nvx-modal-foot' });
    for (const a of actions) {
      const btn = el('button', { class: btnClass(a.kind), type: 'button' }, [a.label || t('alerts.modal.ok')]);
      btn.addEventListener('click', () => {
        if (typeof a.onClick === 'function') a.onClick(close, btn);
        else close();
      });
      foot.append(btn);
    }
    modal.append(head, body, foot);
  } else {
    modal.append(head, body);
  }

  const contentEl = typeof content === 'function' ? content() : content;
  if (contentEl) body.append(contentEl);
  overlay.append(modal);
  document.body.append(overlay);

  const first = body.querySelector('input, select, textarea');
  if (first) {
    try { first.focus(); } catch { /* non-focusable */ }
  }

  return { close, root: overlay };
}

/* -------------------------------------------------------- confirmDialog ---- */

export function confirmDialog(message, { title, confirmLabel, cancelLabel, danger = false } = {}) {
  return new Promise((resolve) => {
    let result = false;
    openModal({
      title: title || t('alerts.modal.confirmTitle'),
      width: '430px',
      content: el('div', { class: 'nvx-confirm-text' }, [String(message)]),
      actions: [
        { label: cancelLabel || t('alerts.modal.cancel'), kind: 'ghost' },
        {
          label: confirmLabel || t('alerts.modal.confirm'),
          kind: danger ? 'danger' : 'primary',
          onClick: (close) => {
            result = true;
            close();
          },
        },
      ],
      onClose: () => resolve(result),
    });
  });
}

/* --------------------------------------------------------- ruleFormModal ---- */

/** Template id passed through the camera-workspace live-draw handoff hash
    (`#/camera/<id>?panel=rules&draw=1&template=…`; older builds used
    `#/live?...&draw=1&template=…` — both are accepted). */
function hashDrawTemplate() {
  try {
    const h = location.hash || '';
    const qi = h.indexOf('?');
    if (qi < 0) return null;
    const params = new URLSearchParams(h.slice(qi + 1));
    if (params.get('draw') !== '1') return null;
    return params.get('template') || null;
  } catch {
    return null;
  }
}

/**
 * Open the family-spec driven rule form in a dialog. Creating (no `rule`)
 * pre-fills from `template` when given; in the draw flow the template id
 * is picked up from the handoff hash (`&draw=1&template=…`), keeping the
 * shape→type guess only for template-less draws. Validation errors are
 * rendered inside the form (client mirror + server `details.issues`).
 */
export async function ruleFormModal({
  camera = null,
  cameras = null,
  rule = null,
  zones = null,
  modelClasses = [],
  template = null,
  families = null,
  onSave,
  onClose,
  onDrawZones = null,
  autoDrawZones = false,
} = {}) {
  let familyList = Array.isArray(families) && families.length ? families : null;
  if (!familyList) {
    try {
      familyList = (await fetchFamilySpecs()).families;
    } catch {
      familyList = [];
    }
  }

  let tpl = template && template.id ? template : null;
  if (!tpl && !rule) {
    const tid = hashDrawTemplate();
    if (tid) {
      try {
        const { items } = await fetchTemplates();
        tpl = items.find((x) => x && x.id === tid) || null;
      } catch {
        tpl = null; // no template prefill — shape→type fallback applies
      }
    }
  }

  const form = buildRuleForm({
    camera,
    cameras,
    rule,
    zones,
    modelClasses,
    families: familyList,
    template: tpl,
    onSave,
    onDrawZones,
    autoDrawZones,
  });

  const handle = openModal({
    title: form.title,
    width: '720px',
    content: form.node,
    onClose: () => {
      form.destroy();
      if (typeof onClose === 'function') onClose();
    },
    actions: [
      { label: t('alerts.modal.cancel'), kind: 'ghost' },
      {
        label: form.saveLabel,
        kind: 'primary',
        onClick: (close) => {
          const btn = handle.root.querySelector('.nvx-modal-foot .btn-primary');
          form.submit(close, btn);
        },
      },
    ],
  });
  return handle;
}

/* ------------------------------------------------------ eventDetailModal ---- */

export function eventDetailModal(event, { onChanged } = {}) {
  let current = { ...event };
  let bodyBox = null;
  let handle = null;

  function renderBody() {
    const ev = current;
    const box = el('div', {});

    box.append(el('div', { class: `nvx-ev-head sev-${ev.severity}` }, [
      el('span', { class: 'nvx-ev-title' }, [ev.title || ev.type || t('alerts.modal.eventFallbackTitle')]),
      sevChip(ev.severity),
    ]));

    const meta = el('div', {});
    meta.append(kvRow(t('alerts.field.camera'), ev.camera_name || ev.camera_id || '—'));
    meta.append(kvRow(t('alerts.field.rule'), ev.rule_name || ev.rule_id || '—'));
    meta.append(kvRow(t('alerts.field.started'), `${formatTime(ev.started_at)} · ${relativeTime(ev.started_at)}`));
    if (ev.ended_at) {
      meta.append(kvRow(t('alerts.field.ended'), `${formatTime(ev.ended_at)} · ${relativeTime(ev.ended_at)}`));
    }
    if (ev.ack_at) {
      meta.append(kvRow(t('alerts.field.acked'), `${formatTime(ev.ack_at)} · ${relativeTime(ev.ack_at)}`));
    }
    meta.append(kvRowNode(t('alerts.field.state'), stateBadge(ev.state)));
    if (typeof ev.confidence === 'number' && ev.confidence > 0) {
      meta.append(kvRow(t('alerts.field.confidence'), `${Math.round(ev.confidence * 100)}%`));
    }
    if (Array.isArray(ev.track_ids) && ev.track_ids.length) {
      meta.append(kvRow(t('alerts.field.tracks'), ev.track_ids.join(', ')));
    }
    if (Array.isArray(ev.zone_names) && ev.zone_names.length) {
      meta.append(kvRow(t('alerts.field.zones'), ev.zone_names.join(', ')));
    }
    if (ev.description) {
      meta.append(kvRow(t('alerts.field.description'), ev.description));
    }
    box.append(meta);

    /* evidence snapshot */
    if (ev.id) {
      const wrap = el('div', { class: 'nvx-evidence-wrap' });
      const img = el('img', { class: 'nvx-evidence', alt: t('alerts.modal.snapshotAlt') });
      img.style.display = 'none';
      img.addEventListener('load', () => { img.style.display = 'block'; });
      img.addEventListener('error', () => { wrap.replaceChildren(); });
      img.src = mediaUrl(`/events/${ev.id}/snapshot.jpg`);
      wrap.append(img);
      box.append(wrap);
    }

    /* clip (pre/post alarm video) */
    if (ev.id) {
      const clipBox = el('div', { class: 'nvx-clip-box' });
      box.append(clipBox);
      mountEventClip(clipBox, ev.id);
    }

    /* payload */
    const details = el('details', { class: 'nvx-details' }, [
      el('summary', {}, [t('alerts.modal.payload')]),
      el('pre', { class: 'nvx-mono' }, [JSON.stringify(ev.payload || {}, null, 2)]),
    ]);
    box.append(details);

    /* action row — two operator actions map to the two terminal states:
       确认 (问题已解决) → resolve; 误报 (false positive) → close. Resolve only
       transitions from `open`; legacy acked events can still be archived. */
    const actionsRow = el('div', { class: 'nvx-ev-actions' });
    if (ev.state === 'open') {
      const confirmBtn = el('button', {
        class: 'btn btn-primary',
        type: 'button',
        title: t('alerts.modal.confirmTitle'),
      }, [t('alerts.modal.confirm')]);
      confirmBtn.addEventListener('click', () => doAction('resolve', confirmBtn));
      actionsRow.append(confirmBtn);
    }
    if (ev.state === 'open' || ev.state === 'acked') {
      const fpBtn = el('button', {
        class: 'btn btn-ghost',
        type: 'button',
        title: t('alerts.modal.falsePositiveTitle'),
      }, [t('alerts.modal.falsePositive')]);
      fpBtn.addEventListener('click', () => doAction('close', fpBtn));
      actionsRow.append(fpBtn);
    }
    if (actionsRow.childNodes.length) box.append(actionsRow);

    /* camera workspace actions (only when the event carries a camera id) */
    if (ev.camera_id) {
      const camId = encodeURIComponent(ev.camera_id);
      const ts = eventStartUnix(ev);
      const openHref = `#/camera/${camId}`;
      const nvrHref = `#/camera/${camId}?mode=nvr${ts != null ? `&ts=${ts}` : ''}`;
      const findHref = `#/camera/${camId}?panel=find${ev.id ? `&event=${encodeURIComponent(ev.id)}` : ''}${ts != null ? `&ts=${ts}` : ''}`;
      const closeOnNav = () => {
        if (handle && typeof handle.close === 'function') handle.close();
      };
      const camRow = el('div', {
        class: 'nvx-ev-camera-actions',
        role: 'group',
        'aria-label': t('alerts.modal.cameraActionsAria'),
      }, [
        el('a', { class: 'btn btn-ghost', href: openHref, onclick: closeOnNav }, [icon('camera', 14), el('span', {}, [t('alerts.modal.openCamera')])]),
        el('a', { class: 'btn btn-ghost', href: nvrHref, onclick: closeOnNav }, [icon('play', 14), el('span', {}, [t('alerts.modal.nvrPlayback')])]),
        el('a', { class: 'btn btn-ghost', href: findHref, onclick: closeOnNav }, [icon('search', 14), el('span', {}, [t('alerts.modal.findSimilar')])]),
      ]);
      box.append(camRow);
    }
    return box;
  }

  async function doAction(kind, btn) {
    btn.disabled = true;
    try {
      let res = null;
      if (kind === 'ack') res = await api.post(`/events/${current.id}/ack`);
      else if (kind === 'resolve') res = await api.post(`/events/${current.id}/resolve`);
      else res = await api.post(`/events/${current.id}/close`);
      /* Single-resolve returns {"event": <event>}; ack/close return the event
         directly. Accept both envelopes defensively. */
      const updated = (res && res.event) ? res.event : res;
      const fallbackState = kind === 'ack' ? 'acked' : kind === 'resolve' ? 'resolved' : 'closed';
      current = (updated && updated.id) ? updated : { ...current, state: fallbackState };
      try {
        const toastKey = kind === 'ack'
          ? 'alerts.modal.ackToast'
          : kind === 'resolve' ? 'alerts.modal.confirmToast' : 'alerts.modal.falsePositiveToast';
        toast(t(toastKey), 'success');
      } catch { /* noop */ }
      if (typeof onChanged === 'function') onChanged(current);
      bodyBox.replaceChildren(renderBody());
    } catch (err) {
      try {
        const failKey = kind === 'ack'
          ? 'alerts.modal.ackFailed'
          : kind === 'resolve' ? 'alerts.modal.confirmFailed' : 'alerts.modal.falsePositiveFailed';
        const msg = err && (err.message || err.code)
          ? t(failKey, { error: errText(err) })
          : t('alerts.modal.actionFailed');
        toast(msg, 'error');
      } catch { /* noop */ }
      btn.disabled = false;
    }
  }

  bodyBox = renderBody();
  const typeLabel = event.title || event.type || t('alerts.modal.eventFallbackTitle');
  handle = openModal({
    title: t('alerts.modal.eventTitle', { type: typeLabel }),
    width: '620px',
    content: bodyBox,
    actions: [{ label: t('alerts.modal.dismiss'), kind: 'ghost' }],
  });
  return handle;
}

/* ------------------------------------------------------------ event clip ---- */

const CLIP_POLL_INTERVAL_MS = 1500;
const CLIP_POLL_MAX_MS = 30000;

/**
 * Fill `container` with the event clip once it is ready.
 * Polls clip/status while the assembly is pending (max ~30s), renders a
 * <video> player when ready, shows the terminal state otherwise, and stays
 * empty (graceful) when clips are unavailable for this event.
 */
export async function mountEventClip(container, eventId) {
  let waited = 0;
  for (;;) {
    if (!container.isConnected) return;
    let info = null;
    try {
      info = await api.get(`/events/${eventId}/clip/status`);
    } catch {
      container.replaceChildren(); // endpoint missing/failed: show nothing
      return;
    }
    if (!container.isConnected) return;
    const clipState = info && info.state;
    if (clipState === 'ready') {
      container.replaceChildren(el('div', { class: 'nvx-section' }, [
        el('div', { class: 'nvx-label' }, [t('alerts.modal.clip')]),
        el('video', {
          controls: '',
          preload: 'metadata',
          src: mediaUrl(`/events/${eventId}/clip.mp4`),
          style: 'width:100%;',
        }),
      ]));
      return;
    }
    if (clipState !== 'pending' || waited >= CLIP_POLL_MAX_MS) {
      if (clipState === 'unavailable') {
        container.replaceChildren(); // no clip for this event: show nothing
      } else if (clipState === 'pending') {
        container.replaceChildren(el('div', { class: 'nvx-hint' }, [t('alerts.modal.clipPending')]));
      } else if (!clipState || clipState === 'failed' || clipState === 'error') {
        container.replaceChildren(el('div', { class: 'nvx-hint' }, [t('alerts.modal.clipFailed')]));
      } else {
        container.replaceChildren(el('div', { class: 'nvx-hint' }, [t('alerts.modal.clipState', { state: clipState })]));
      }
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, CLIP_POLL_INTERVAL_MS));
    waited += CLIP_POLL_INTERVAL_MS;
  }
}
