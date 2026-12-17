/* NanoVision web — Settings › Rules & Templates section.
   Global rules overview (grouped by camera, All/Alerts/Metrics filter,
   arm/enable switches, test, edit via ruleFormModal, delete), template
   gallery (Use -> ruleFormModal prefilled; Draw on camera -> camera picker
   then #/camera/<id>?panel=rules&draw=1&template=<id>), and capability
   packs as a subsection. Deep links: new=1, template=<id>, packs=1. */

import { api } from '../../api.js';
import { el, toast, icon as uiIcon } from '../../ui.js';
import { state, setState } from '../../state.js';
import { ruleFormModal, openModal, confirmDialog } from '../../components/modal.js';
import {
  fetchFamilySpecs, isMetricFamily, metricKeys, zonePolicy, familySpec,
} from '../../components/paramFields.js';
import { t, hasKey } from '../../i18n.js';
import {
  ensureSettingsStyles, errText, emptyState, loadingBlock, cameraStatusLabel, revHeaders,
} from './shared.js';

/* --------------------------------------------------------------- state ---- */

let hostEl = null;
let chipsEl = null;
let tplEl = null;
let groupsEl = null;
let packsEl = null;

let rulesList = [];
let camerasList = [];
let templates = [];
let packsBodyEl = null;
let families = [];
let familiesLive = false;
let modelClasses = [];
let filterMode = 'all';
let pendingRoute = null;
let loaded = false;
let destroyed = false;
let wantPacksScroll = false;

let packsCache = [];
let packErrors = [];
let packLoadError = '';
let selectedCams = new Set();
let packsArmed = true;

/* ------------------------------------------------------------- helpers ---- */

function revHeadersFor(rule) {
  return revHeaders(rule);
}

/**
 * PATCH a rule; retries once without capability-pack provenance fields when
 * the backend predates them (unknown top-level keys are rejected until the
 * pack columns land).
 */
async function patchRule(ruleId, data, rev) {
  try {
    return await api.patch(`/rules/${ruleId}`, data, rev);
  } catch (err) {
    const hasPackExtras = data && (data.pack_id !== undefined || data.template_id !== undefined);
    if (hasPackExtras && err && (err.status === 400 || err.status === 422)) {
      const { pack_id, template_id, ...rest } = data;
      void pack_id;
      void template_id;
      return api.patch(`/rules/${ruleId}`, rest, rev);
    }
    throw err;
  }
}

function cameraById(cameraId) {
  return camerasList.find((c) => c.id === cameraId) || null;
}

function cameraName(cameraId) {
  const cam = cameraById(cameraId) || (state.cameras || []).find((c) => c.id === cameraId);
  return cam ? cam.name : cameraId;
}

function sevChipSafe(sev) {
  const s = ['info', 'low', 'medium', 'high', 'critical'].includes(sev) ? sev : 'medium';
  return el('span', { class: ['chip', 'nvs-sev-chip', `sev-${s}`] }, [t(`alerts.severity.${s}`)]);
}

function dayLabel(d) {
  const key = `settings.rules.day.${d}`;
  const v = t(key);
  return v === key ? String(d) : v;
}

function typeLabel(rule) {
  const type = (rule && rule.type) || '';
  for (const key of [`family.${type}`, `common.family.${type}`]) {
    if (type && hasKey(key)) return t(key);
  }
  const spec = familySpec(families, type);
  return spec.name || String(type).replace(/_/g, ' ');
}

function stripRouteParams(removeKeys) {
  try {
    const h = location.hash || '#/settings';
    const qi = h.indexOf('?');
    const p = new URLSearchParams(qi >= 0 ? h.slice(qi + 1) : '');
    for (const k of removeKeys) p.delete(k);
    p.set('tab', 'rules');
    const qs = p.toString();
    history.replaceState(null, '', `${location.pathname}${location.search}#/settings${qs ? `?${qs}` : ''}`);
  } catch {
    /* leave the hash as-is */
  }
}

function readRouteRequest(params) {
  if (!params || typeof params.get !== 'function') return null;
  const isNew = params.get('new') === '1';
  const tplId = params.get('template') || null;
  if (!isNew && !tplId) return null;
  return { new: '1', template: tplId };
}

/* --------------------------------------------------------------- load ---- */

async function load() {
  if (destroyed || !hostEl) return;
  const results = await Promise.allSettled([
    api.get('/rules'),
    api.get('/cameras'),
    api.get('/rule/templates'),
    api.get('/system/info'),
    fetchFamilySpecs(),
    api.get('/packs'),
  ]);
  if (destroyed || !hostEl) return;

  rulesList = results[0].status === 'fulfilled'
    ? ((results[0].value && results[0].value.items) || [])
    : (state.rules || []);
  camerasList = results[1].status === 'fulfilled'
    ? ((results[1].value && results[1].value.items) || [])
    : (state.cameras || []);
  templates = results[2].status === 'fulfilled'
    ? ((results[2].value && results[2].value.items) || [])
    : [];
  modelClasses = results[3].status === 'fulfilled'
    ? ((results[3].value && results[3].value.model && results[3].value.model.classes) || [])
    : [];
  if (results[4].status === 'fulfilled') {
    families = results[4].value.families || [];
    familiesLive = results[4].value.live !== false;
  } else {
    families = [];
    familiesLive = false;
  }
  if (results[5].status === 'fulfilled') {
    packsCache = (results[5].value && results[5].value.items) || [];
    packErrors = (results[5].value && results[5].value.errors) || [];
    packLoadError = '';
  } else {
    packsCache = [];
    packErrors = [];
    packLoadError = errText(results[5].reason);
  }
  if (results[0].status === 'rejected') {
    toast(t('settings.rules.loadFailed', { error: errText(results[0].reason) }), 'error');
  }
  loaded = true;
  setState({ rules: rulesList, cameras: camerasList });
  renderChips();
  renderGroups();
  renderPacks();
  consumeRouteRequest();
  if (wantPacksScroll) {
    wantPacksScroll = false;
    scrollToPacks();
  }
}

/** Refresh only the rules data (used after a capability-pack apply). */
async function refreshRulesData() {
  try {
    const res = await api.get('/rules');
    if (destroyed) return;
    rulesList = (res && res.items) || [];
    setState({ rules: rulesList });
    renderChips();
    renderGroups();
  } catch {
    /* keep the previous list */
  }
}

/* ------------------------------------------------- new-rule deep link ---- */

function consumeRouteRequest() {
  const req = pendingRoute;
  pendingRoute = null;
  if (!req) return;
  stripRouteParams(['new', 'template']);
  const tpl = req.template ? (templates.find((x) => x && x.id === req.template) || null) : null;
  if (!tpl) {
    openTemplatePicker();
    return;
  }
  if (tpl.needs_zone === false) openCreateForm(tpl);
  else pickCameraAndDraw(tpl);
}

export function onParams(params) {
  if (!params || typeof params.get !== 'function') return;
  if (params.get('packs') === '1') {
    if (loaded) scrollToPacks();
    else wantPacksScroll = true;
  }
  const req = readRouteRequest(params);
  if (req) {
    pendingRoute = req;
    if (loaded) consumeRouteRequest();
  }
}

function scrollToPacks() {
  if (!packsEl) return;
  if (packsEl.tagName === 'DETAILS') packsEl.open = true;
  if (typeof packsEl.scrollIntoView !== 'function') return;
  try {
    packsEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch {
    packsEl.scrollIntoView();
  }
}

/* ----------------------------------------------------------- templates ---- */

function openTemplatePicker() {
  if (!templates.length) {
    toast(t('settings.rules.noTemplatesError'), 'warn');
  }
  const content = el('div', { class: 'nvs-tpl-picker' }, [
    el('div', { class: 'nvs-hint' }, [t('settings.rules.templatePickerHint')]),
  ]);
  const blankCard = el('div', { class: 'panel nvs-tpl-card' }, [
    el('div', { class: 'nvs-tpl-head' }, [
      el('span', { class: 'nvs-tname' }, [t('settings.rules.blankRule')]),
    ]),
    el('p', {}, [t('settings.rules.blankRuleDesc')]),
    (() => {
      const b = el('button', { class: 'btn btn-primary btn-sm', type: 'button' }, [t('settings.rules.blankRuleBtn')]);
      b.addEventListener('click', () => {
        if (typeof handle.close === 'function') handle.close();
        pickCameraAndDraw(null);
      });
      return b;
    })(),
  ]);
  content.append(blankCard);

  for (const tpl of templates) {
    if (!tpl || !tpl.id) continue;
    const needsZone = tpl.needs_zone !== false;
    const actions = el('div', { class: 'nvs-tpl-actions' });
    const useBtn = el('button', { class: 'btn btn-primary btn-sm', type: 'button' }, [
      needsZone ? t('settings.rules.drawOnCamera') : t('settings.rules.use'),
    ]);
    useBtn.addEventListener('click', () => {
      if (typeof handle.close === 'function') handle.close();
      if (needsZone) pickCameraAndDraw(tpl);
      else openCreateForm(tpl);
    });
    actions.append(useBtn);
    const card = el('div', { class: 'panel nvs-tpl-card' }, [
      el('div', { class: 'nvs-tpl-head' }, [
        el('span', { class: 'nvs-tname' }, [tpl.name]),
        el('span', { class: 'nvs-kbadge' }, [tpl.category || tpl.type]),
        needsZone ? null : el('span', { class: 'nvs-kbadge metric' }, [t('settings.rules.noZone')]),
      ].filter(Boolean)),
      el('p', {}, [tpl.description || tpl.zone_hint || '']),
      actions,
    ]);
    content.append(card);
  }

  const handle = openModal({
    title: t('settings.rules.templatePickerTitle'),
    width: '640px',
    content,
    actions: [{ label: t('settings.common.close'), kind: 'ghost' }],
  });
}

/* ------------------------------------------------------------ new rule ---- */

function pickCameraAndDraw(template) {
  if (!camerasList.length) {
    toast(t('settings.rules.addCameraFirstDraw'), 'error');
    window.location.hash = '#/settings?tab=cameras';
    return;
  }
  const sel = el('select', { class: 'input', 'aria-label': t('settings.rules.chooseCamera') });
  for (const c of camerasList) {
    const rawState = c.enabled !== false && c.status && c.status.state === 'online'
      ? 'online'
      : (c.status && c.status.state) || 'offline';
    sel.append(el('option', { value: c.id }, [
      t('settings.rules.cameraOption', { name: c.name, status: cameraStatusLabel(rawState) }),
    ]));
  }
  openModal({
    title: t('settings.rules.chooseCamera'),
    width: '440px',
    content: el('div', {}, [
      el('div', { class: 'nvs-hint', style: 'margin-bottom:10px;' }, [t('settings.rules.chooseCameraHint')]),
      sel,
    ]),
    actions: [
      { label: t('settings.common.cancel'), kind: 'ghost' },
      {
        label: t('settings.rules.chooseCameraBtn'),
        kind: 'primary',
        onClick: (close) => {
          close();
          const tplPart = template && template.id
            ? `&template=${encodeURIComponent(template.id)}`
            : '&new=1';
          window.location.hash = `#/camera/${encodeURIComponent(sel.value)}?panel=rules&draw=1${tplPart}`;
          toast(t('settings.rules.drawToast'), 'info');
        },
      },
    ],
  });
}

/** Direct-create: opens the family-driven form without leaving the page.
    Zone families embed the zone editor inside the form. */
function openCreateForm(template) {
  if (!camerasList.length) {
    toast(t('settings.rules.addCameraFirst'), 'error');
    window.location.hash = '#/settings?tab=cameras';
    return;
  }
  ruleFormModal({
    camera: null,
    cameras: camerasList,
    rule: null,
    zones: null,
    template: template || null,
    families,
    modelClasses,
    onSave: async (data) => {
      const created = await api.post('/rules', data);
      toast(t('settings.rules.created', { name: data.name }), 'success');
      await load();
      return created != null;
    },
  });
}

/* -------------------------------------------------------- filter chips ---- */

function modeCounts() {
  let metrics = 0;
  for (const r of rulesList) {
    if (isMetricFamily(families, r.type)) metrics += 1;
  }
  return { all: rulesList.length, alerts: rulesList.length - metrics, metrics };
}

function renderChips() {
  if (!chipsEl) return;
  const counts = modeCounts();
  const defs = [
    ['all', t('settings.rules.filter.all'), counts.all, t('settings.rules.filter.allTitle')],
    ['alerts', t('settings.rules.filter.alerts'), counts.alerts, t('settings.rules.filter.alertsTitle')],
    ['metrics', t('settings.rules.filter.metrics'), counts.metrics, t('settings.rules.filter.metricsTitle')],
  ];
  const wrap = el('div', { class: 'nvs-filter-chips' }, [
    el('span', { class: 'nvs-label' }, [t('settings.rules.filter.show')]),
  ]);
  for (const [mode, label, n, tip] of defs) {
    const chip = el('button', {
      class: `nvx-chip-toggle nvs-chip-toggle${filterMode === mode ? ' active' : ''}`,
      type: 'button',
      title: tip,
    }, [`${label} (${n})`]);
    chip.addEventListener('click', () => {
      filterMode = mode;
      renderChips();
      renderGroups();
    });
    wrap.append(chip);
  }
  if (!familiesLive) {
    wrap.append(el('span', {
      class: 'nvs-kbadge',
      title: t('settings.rules.builtinFamiliesTitle'),
    }, [t('settings.rules.builtinFamilies')]));
  }
  chipsEl.replaceChildren(wrap);
}

/* ------------------------------------------------------------- groups ---- */

function ruleMatchesMode(rule) {
  if (filterMode === 'all') return true;
  const metric = isMetricFamily(families, rule.type);
  return filterMode === 'metrics' ? metric : !metric;
}

function renderGroups() {
  if (!groupsEl) return;
  if (!rulesList.length) {
    const createBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.rules.createFirst')]);
    createBtn.addEventListener('click', () => openTemplatePicker());
    groupsEl.replaceChildren(el('div', { class: 'panel empty-state nvs-empty' }, [
      uiIcon('rules', 28),
      el('div', {}, [t('settings.rules.noRulesTitle')]),
      el('div', { class: 'nvs-sub' }, [t('settings.rules.noRulesSub')]),
      el('div', { class: 'nvs-empty-actions' }, [createBtn]),
    ]));
    return;
  }

  const visible = rulesList.filter(ruleMatchesMode);
  if (!visible.length) {
    groupsEl.replaceChildren(emptyState(
      filterMode === 'metrics' ? 'gauge' : 'bell',
      filterMode === 'metrics' ? t('settings.rules.noMetricTitle') : t('settings.rules.noAlertTitle'),
      filterMode === 'metrics' ? t('settings.rules.noMetricSub') : t('settings.rules.noAlertSub'),
    ));
    return;
  }

  const byCamera = new Map();
  for (const r of visible) {
    if (!byCamera.has(r.camera_id)) byCamera.set(r.camera_id, []);
    byCamera.get(r.camera_id).push(r);
  }

  const box = el('div', {});
  const entries = [...byCamera.entries()].sort((x, y) => {
    const cx = cameraById(x[0]);
    const cy = cameraById(y[0]);
    return (cx ? cx.name : x[0]).localeCompare(cy ? cy.name : y[0]);
  });

  for (const [cameraId, rules] of entries) {
    const cam = cameraById(cameraId);
    rules.sort((a, b) => (a.name || '').localeCompare(b.name || ''));
    const group = el('div', { class: 'panel nvs-cam-group' }, [
      el('div', { class: 'nvs-cam-group-head' }, [
        uiIcon('camera', 16),
        el('span', {}, [cam ? cam.name : t('settings.rules.unknownCamera')]),
        el('span', { class: 'nvs-sub' }, [cam && cam.location ? cam.location : '']),
        el('span', { class: 'flex-spacer' }),
        el('span', { class: 'nvs-kbadge' }, [t('settings.rules.ruleCount', { n: rules.length })]),
      ]),
    ]);
    for (const rule of rules) group.append(ruleRow(rule));
    box.append(group);
  }
  groupsEl.replaceChildren(box);
}

/* --------------------------------------------------------- rule detail ---- */

function scheduleSummary(schedule) {
  if (!schedule) return t('settings.rules.schedule.always');
  const days = Array.isArray(schedule.days) && schedule.days.length
    ? schedule.days.map((d) => dayLabel(d)).join(', ')
    : t('settings.rules.schedule.everyDay');
  const windows = Array.isArray(schedule.windows) && schedule.windows.length
    ? schedule.windows.map((w) => `${w.start}–${w.end}`).join(', ')
    : t('settings.rules.schedule.allDay');
  return `${days} · ${windows}`;
}

function actionsSummary(rule) {
  if (!Array.isArray(rule.actions) || !rule.actions.length) return t('settings.rules.actions.none');
  return rule.actions.map((a) => {
    if (!a || !a.type) return '—';
    if (a.type === 'webhook' && a.config && a.config.url) {
      return t('settings.rules.actions.webhook', { url: a.config.url });
    }
    return a.type;
  }).join(' · ');
}

function ruleDetail(rule) {
  const spec = familySpec(families, rule.type);
  const policy = zonePolicy(spec);
  const zoneNames = Array.isArray(rule.zones) ? rule.zones : [];
  let zonesText;
  if (zoneNames.length) {
    zonesText = zoneNames.map((z) => t('settings.rules.detail.zoneItem', {
      name: z.name || '—',
      kind: z.kind || '—',
    })).join(', ');
  } else if (policy.watchOnly) {
    zonesText = t('settings.rules.detail.zonesUnused');
  } else if (policy.fullFrame) {
    zonesText = t('settings.rules.detail.zonesFull');
  } else {
    zonesText = t('settings.rules.detail.zonesNone');
  }
  const paramsText = rule.params && Object.keys(rule.params).length
    ? Object.entries(rule.params).map(([k, v]) => `${k}: ${typeof v === 'object' ? JSON.stringify(v) : String(v)}`).join(' · ')
    : t('settings.rules.detail.defaults');
  const box = el('div', { class: 'nvs-rule-detail', hidden: true });
  const rows = [
    [t('settings.rules.detail.zones'), zonesText],
    [t('settings.rules.detail.params'), paramsText],
    [t('settings.rules.detail.schedule'), scheduleSummary(rule.schedule)],
    [t('settings.rules.detail.actions'), actionsSummary(rule)],
    [t('settings.rules.detail.notes'), rule.notes || '—'],
  ];
  for (const [k, v] of rows) {
    box.append(el('div', { class: 'nvs-meta-row' }, [
      el('span', { class: 'nvs-meta-k' }, [k]),
      el('span', { class: 'nvs-meta-v' }, [v]),
    ]));
  }
  return box;
}

/* -------------------------------------------------------------- rows ---- */

function ruleRow(rule) {
  const spec = familySpec(families, rule.type);
  const zoneCount = Array.isArray(rule.zones) ? rule.zones.length : 0;
  const metric = isMetricFamily(families, rule.type);
  const keys = metric ? metricKeys(families, rule.type) : [];
  const actionCount = Array.isArray(rule.actions) ? rule.actions.length : 0;
  const hasSchedule = !!(rule.schedule && (
    (rule.schedule.days && rule.schedule.days.length) || (rule.schedule.windows && rule.schedule.windows.length)
  ));
  const interval = rule.params && rule.params.interval_seconds != null ? rule.params.interval_seconds : null;

  /* armed switch */
  const armInput = el('input', {
    type: 'checkbox',
    title: rule.armed ? t('settings.rules.disarm') : t('settings.rules.arm'),
    'aria-label': rule.armed ? t('settings.rules.disarm') : t('settings.rules.arm'),
  });
  armInput.checked = !!rule.armed;
  armInput.addEventListener('change', async () => {
    try {
      await api.post(`/rules/${rule.id}/arm`, { armed: armInput.checked });
      rule.armed = armInput.checked;
      toast(rule.armed
        ? t('settings.rules.armToast', { name: rule.name })
        : t('settings.rules.disarmToast', { name: rule.name }), 'success');
    } catch (err) {
      armInput.checked = !armInput.checked;
      toast(errText(err), 'error');
    }
  });
  const armCell = el('span', { class: 'nvs-switch-cell' }, [
    el('span', { class: 'nvs-switch' }, [armInput, el('span', { class: 'nvs-switch-ui' })]),
    el('span', {}, [t('settings.rules.armedLabel')]),
  ]);

  /* enabled switch */
  const enInput = el('input', {
    type: 'checkbox',
    title: rule.enabled !== false ? t('settings.rules.disableTitle') : t('settings.rules.enableTitle'),
    'aria-label': rule.enabled !== false ? t('settings.rules.disableTitle') : t('settings.rules.enableTitle'),
  });
  enInput.checked = rule.enabled !== false;
  enInput.addEventListener('change', async () => {
    try {
      const updated = await api.patch(`/rules/${rule.id}`, { enabled: enInput.checked }, revHeadersFor(rule));
      rule.enabled = enInput.checked;
      if (updated && updated.revision != null) rule.revision = updated.revision;
      toast(rule.enabled
        ? t('settings.rules.enableToast', { name: rule.name })
        : t('settings.rules.disableToast', { name: rule.name }), 'success');
    } catch (err) {
      enInput.checked = !enInput.checked;
      toast(errText(err), 'error');
    }
  });
  const enCell = el('span', { class: 'nvs-switch-cell' }, [
    el('span', { class: 'nvs-switch' }, [enInput, el('span', { class: 'nvs-switch-ui' })]),
    el('span', {}, [t('settings.rules.enabledLabel')]),
  ]);

  /* test */
  const testBtn = el('button', {
    class: 'btn btn-ghost',
    type: 'button',
    title: t('settings.rules.testTitle'),
  }, [t('settings.rules.test')]);
  testBtn.addEventListener('click', () => testRule(rule, testBtn));

  /* edit */
  const editBtn = el('button', {
    class: 'btn btn-icon',
    type: 'button',
    title: t('settings.rules.editTitle'),
    'aria-label': t('settings.rules.editTitle'),
  }, [uiIcon('pencil')]);
  editBtn.addEventListener('click', () => editRule(rule));

  /* delete */
  const delBtn = el('button', {
    class: 'btn btn-icon',
    type: 'button',
    title: t('settings.rules.deleteTitle'),
    'aria-label': t('settings.rules.deleteTitle'),
  }, [uiIcon('trash')]);
  delBtn.addEventListener('click', () => deleteRule(rule));

  /* expand toggle + detail */
  const detail = ruleDetail(rule);
  const chevron = el('button', {
    class: 'btn btn-icon nvs-rule-expand',
    type: 'button',
    title: t('settings.rules.detailShow'),
    'aria-label': t('settings.rules.detailShow'),
  }, [uiIcon('chevron')]);
  function toggleDetail() {
    detail.hidden = !detail.hidden;
    chevron.classList.toggle('open', !detail.hidden);
    chevron.title = detail.hidden ? t('settings.rules.detailShow') : t('settings.rules.detailHide');
  }
  chevron.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleDetail();
  });

  /* metric framing: metric-only rows lead with a metric badge, never alarm copy */
  let subText;
  if (metric) {
    const zones = zoneCount === 0
      ? t('settings.rules.metricSubZonesFull')
      : t('settings.rules.metricSubZones', { n: zoneCount });
    subText = t('settings.rules.metricSub', {
      zones,
      keys: keys.join(', ') || t('settings.rules.filter.metrics'),
      every: interval != null ? t('settings.rules.metricEvery', { seconds: interval }) : '',
    });
  } else {
    subText = t('settings.rules.alertSub', {
      zones: t('settings.rules.metricSubZones', { n: zoneCount }),
      conf: rule.confidence != null ? Number(rule.confidence).toFixed(2) : '—',
      cooldown: rule.cooldown_seconds != null ? rule.cooldown_seconds : '—',
      escalation: Array.isArray(rule.escalation) && rule.escalation.length
        ? t('settings.rules.escalates', { n: rule.escalation.length })
        : '',
    });
  }

  const main = el('div', { class: 'nvs-rule-main', title: t('settings.rules.detailToggleTitle') }, [
    metric
      ? el('span', { class: 'nvs-kbadge metric', title: t('settings.rules.metricBadgeTitle') }, [t('settings.rules.metricBadge')])
      : sevChipSafe(rule.severity),
    el('span', { class: 'nvs-rule-name' }, [rule.name]),
    el('span', { class: 'nvs-type-badge' }, [typeLabel(rule)]),
    rule.resolve_mode === 'auto' && !metric
      ? el('span', { class: 'nvs-kbadge autoresolve', title: t('settings.rules.autoResolveTitle') }, [t('settings.rules.autoResolve')])
      : null,
    hasSchedule
      ? el('span', { class: 'nvs-kbadge schedule', title: t('settings.rules.scheduledTitle', { summary: scheduleSummary(rule.schedule) }) }, [t('settings.rules.scheduled')])
      : null,
    actionCount
      ? el('span', { class: 'nvs-kbadge actions', title: t('settings.rules.actionsTitle', { summary: actionsSummary(rule) }) }, [t('settings.rules.actionCount', { n: actionCount })])
      : null,
    (rule.pack_id || rule.template_id)
      ? el('span', {
        class: 'nvs-kbadge pack',
        title: t('settings.rules.packTitle', {
          pack: rule.pack_id || '',
          sep: rule.pack_id && rule.template_id ? ' · ' : '',
          template: rule.template_id || '',
        }),
      }, [t('settings.rules.packBadge', { id: rule.pack_id || rule.template_id })])
      : null,
    el('span', { class: 'nvs-sub' }, [subText]),
  ].filter(Boolean));

  const row = el('div', { class: `nvs-rule-row${metric ? ' is-metric' : ''}` }, [
    main,
    armCell,
    enCell,
    el('div', { class: 'nvs-rule-actions' }, [testBtn, editBtn, delBtn, chevron]),
    detail,
  ]);
  main.addEventListener('click', toggleDetail);
  return row;
}

async function testRule(rule, btn) {
  btn.disabled = true;
  const original = btn.textContent;
  const spin = el('span', { class: 'nvs-spin' });
  btn.replaceChildren(spin, el('span', {}, [` ${t('settings.rules.testing')}`]));

  /* remove any previous result panel */
  let panel = btn.closest('.nvs-rule-row').nextElementSibling;
  if (panel && panel.classList && panel.classList.contains('nvs-test-result')) panel.remove();

  try {
    const res = await api.post(`/rules/${rule.id}/test`, { duration_seconds: 10 });
    if (destroyed) return;
    const n = res && res.would_trigger != null ? res.would_trigger : 0;
    const closeBtn = el('button', {
      class: 'btn btn-icon nvs-tr-close',
      type: 'button',
      title: t('settings.rules.dismiss'),
      'aria-label': t('settings.rules.dismiss'),
    }, [uiIcon('close')]);
    panel = el('div', { class: 'nvs-test-result' }, [
      el('span', {}, [t('settings.rules.testResult')]),
      el('strong', {}, [t('settings.rules.wouldTrigger', { n })]),
      res && res.summary ? el('span', {}, [t('settings.rules.testSummary', { summary: res.summary })]) : null,
      closeBtn,
    ].filter(Boolean));
    closeBtn.addEventListener('click', () => panel.remove());
    const hostRow = btn.closest('.nvs-rule-row');
    if (hostRow) hostRow.after(panel);
  } catch (err) {
    toast(t('settings.rules.testFailed', { error: errText(err) }), 'error');
  } finally {
    btn.disabled = false;
    btn.replaceChildren(original);
  }
}

function editRule(rule) {
  ruleFormModal({
    camera: cameraById(rule.camera_id),
    rule,
    zones: null,
    families,
    modelClasses,
    onSave: async (data) => {
      await patchRule(rule.id, data, revHeadersFor(rule));
      toast(t('settings.rules.updated', { name: data.name }), 'success');
      await load();
      return true;
    },
  });
}

async function deleteRule(rule) {
  const ok = await confirmDialog(t('settings.rules.deleteConfirm', { name: rule.name }), {
    title: t('settings.rules.deleteTitle'),
    confirmLabel: t('settings.rules.deleteConfirmBtn'),
    danger: true,
  });
  if (!ok) return;
  try {
    await api.del(`/rules/${rule.id}`);
    toast(t('settings.rules.deleted', { name: rule.name }), 'success');
    await load();
  } catch (err) {
    toast(errText(err), 'error');
  }
}

/* ====================================================== capability packs */

function statusBadge(status) {
  const key = `settings.rules.packs.status.${status}`;
  const label = t(key);
  const cls = `nvs-pack-st is-${status || 'error'}`;
  return el('span', { class: cls }, [label === key ? String(status || '—') : label]);
}

function renderPacks() {
  if (!packsBodyEl || destroyed) return;
  packsBodyEl.replaceChildren(buildPacksSection());
}

function buildPacksSection() {
  const section = el('div', { class: 'nvs-packs-section' });

  const refreshBtn = el('button', {
    class: 'btn btn-ghost btn-icon',
    type: 'button',
    title: t('settings.rules.packs.refresh'),
    'aria-label': t('settings.rules.packs.refresh'),
  }, [uiIcon('refresh')]);
  refreshBtn.addEventListener('click', () => load());

  section.append(el('div', { class: 'nvs-section-head nvs-packs-head' }, [
    el('div', {}, [
      el('h2', { class: 'nvs-h2' }, [t('settings.rules.packs.heading')]),
      el('div', { class: 'nvs-sub' }, [t('settings.rules.packs.subtitle')]),
    ]),
    el('span', { class: 'flex-spacer' }),
    refreshBtn,
  ]));

  if (packLoadError) {
    const retry = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('settings.common.retry')]);
    retry.addEventListener('click', () => load());
    section.append(emptyState('warning', t('settings.rules.packs.failedLoad'), packLoadError, retry));
    return section;
  }

  const parts = [];

  if (packErrors.length) {
    const box = el('div', { class: 'panel nvs-packs-errors' }, [
      el('div', { class: 'nvs-card-head' }, [
        uiIcon('warning', 15),
        el('span', {}, [t('settings.rules.packs.someFailed')]),
      ]),
    ]);
    for (const e of packErrors) {
      box.append(el('div', { class: 'nvs-test-result-line fail' }, [
        `${e.id || e.path || 'pack'}: ${e.error || t('settings.rules.packs.invalidManifest')}`,
      ]));
    }
    parts.push(box);
  }

  parts.push(packCameraPanel());

  if (!packsCache.length) {
    parts.push(emptyState(
      'box',
      t('settings.rules.packs.noPacksTitle'),
      t('settings.rules.packs.noPacksSub'),
    ));
  } else if (!camerasList.length) {
    const goBtn = el('a', { class: 'btn btn-primary', href: '#/settings?tab=cameras' }, [t('settings.rules.packs.goCameras')]);
    parts.push(emptyState('camera', t('settings.rules.packs.addCameraTitle'), t('settings.rules.packs.addCameraSub'), goBtn));
  } else {
    for (const pack of packsCache) parts.push(packCard(pack));
  }

  section.append(...parts);
  return section;
}

function packCameraPanel() {
  const cams = camerasList.filter((c) => c && c.enabled !== false);
  for (const idv of Array.from(selectedCams)) {
    if (!camerasList.some((c) => c.id === idv)) selectedCams.delete(idv);
  }
  const countEl = el('span', { class: 'nvs-sub' }, [t('settings.rules.packs.selected', { n: selectedCams.size })]);
  const chips = el('div', { class: 'nvs-chip-group' });
  const chipButtons = new Map();
  let allBtn = null;

  function refreshChips() {
    if (allBtn) allBtn.classList.toggle('active', cams.length > 0 && selectedCams.size === cams.length);
    for (const [idv, chip] of chipButtons) chip.classList.toggle('active', selectedCams.has(idv));
    countEl.textContent = t('settings.rules.packs.selected', { n: selectedCams.size });
  }

  if (!cams.length) {
    chips.append(el('span', { class: 'nvs-sub' }, [t('settings.rules.packs.noCameras')]));
  } else {
    allBtn = el('button', {
      class: `nvx-chip-toggle nvs-chip-toggle${selectedCams.size === cams.length ? ' active' : ''}`,
      type: 'button',
      title: t('settings.rules.packs.selectAllTitle'),
    }, [t('settings.rules.packs.all')]);
    allBtn.addEventListener('click', () => {
      if (selectedCams.size === cams.length) selectedCams.clear();
      else for (const c of cams) selectedCams.add(c.id);
      refreshChips();
    });
    chips.append(allBtn);
    for (const cam of cams) {
      const chip = el('button', {
        class: `nvx-chip-toggle nvs-chip-toggle${selectedCams.has(cam.id) ? ' active' : ''}`,
        type: 'button',
        title: t('settings.rules.packs.toggleCam', { name: cam.name }),
      }, [cam.name]);
      chip.addEventListener('click', () => {
        if (selectedCams.has(cam.id)) selectedCams.delete(cam.id);
        else selectedCams.add(cam.id);
        refreshChips();
      });
      chipButtons.set(cam.id, chip);
      chips.append(chip);
    }
  }

  const armedInput = el('input', { type: 'checkbox' });
  armedInput.checked = packsArmed;
  armedInput.addEventListener('change', () => { packsArmed = armedInput.checked; });
  const armedSw = el('label', { class: 'nvs-check-row' }, [
    el('span', { class: 'nvs-switch' }, [armedInput, el('span', { class: 'nvs-switch-ui' })]),
    el('span', {}, [t('settings.rules.packs.armNew')]),
  ]);

  return el('div', { class: 'panel nvs-packs-cameras' }, [
    el('div', { class: 'nvs-card-head' }, [
      uiIcon('cameras', 16),
      el('span', {}, [t('settings.rules.packs.targetCameras')]),
      countEl,
      el('span', { class: 'flex-spacer' }),
      armedSw,
    ]),
    chips,
  ]);
}

function packCard(pack) {
  const head = el('div', { class: 'nvs-card-head' }, [
    uiIcon('box', 16),
    el('span', { class: 'nvs-pack-name' }, [pack.name || pack.id]),
    el('span', { class: 'nvs-kbadge' }, [t('settings.rules.packs.version', { version: pack.version || '—' })]),
    pack.installed ? el('span', { class: 'nvs-kbadge onvif' }, [t('settings.rules.packs.installed')]) : null,
    el('span', { class: 'flex-spacer' }),
    el('span', { class: 'nvs-sub mono' }, [pack.id || '']),
  ].filter(Boolean));

  const metaBits = [];
  if ((pack.categories || []).length) metaBits.push(t('settings.rules.packs.categories', { list: pack.categories.join(', ') }));
  metaBits.push(t('settings.rules.packs.templates', { n: pack.templates_count || (pack.template_ids || []).length }));
  if ((pack.stages || []).length) metaBits.push(t('settings.rules.packs.stages', { n: pack.stages.length }));
  if ((pack.labels || []).length) metaBits.push(t('settings.rules.packs.labels', { list: pack.labels.join(', ') }));
  const meta = el('div', { class: 'nvs-pack-meta' }, metaBits.map((text) => el('span', { class: 'nvs-sub' }, [text])));

  const desc = pack.description ? el('div', { class: 'nvs-sub nvs-pack-desc' }, [pack.description]) : null;

  const modelInp = el('input', {
    class: 'input input-sm',
    type: 'text',
    placeholder: t('settings.rules.packs.modelPlaceholder'),
    'aria-label': t('settings.rules.packs.modelAria', { id: pack.id }),
  });

  const dryBtn = el('button', { class: 'btn', type: 'button' }, [t('settings.rules.packs.dryRun')]);
  const applyBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.rules.packs.apply')]);
  const out = el('div', { class: 'nvs-packs-out' });

  dryBtn.addEventListener('click', () => runApply(pack, { dryRun: true, modelInp, dryBtn, applyBtn, out }));
  applyBtn.addEventListener('click', async () => {
    if (!selectedCams.size) {
      toast(t('settings.rules.packs.selectFirst'), 'warn', 3500);
      return;
    }
    const ok = await confirmDialog(
      t('settings.rules.packs.applyConfirm', { name: pack.name || pack.id, n: selectedCams.size }),
      { title: t('settings.rules.packs.applyConfirmTitle'), confirmLabel: t('settings.rules.packs.applyConfirmBtn'), danger: false },
    );
    if (!ok) return;
    runApply(pack, { dryRun: false, modelInp, dryBtn, applyBtn, out });
  });

  const card = el('div', { class: 'panel nvs-pack-card' }, [head]);
  if (desc) card.append(desc);
  card.append(meta);
  if ((pack.stages || []).some((s) => String((s && s.model) || '').startsWith('custom:'))) {
    card.append(el('div', { class: 'nvs-field' }, [
      el('label', { class: 'nvs-label' }, [t('settings.rules.packs.customWeights')]),
      modelInp,
      el('div', { class: 'nvs-hint' }, [t('settings.rules.packs.customHint')]),
    ]));
  }
  card.append(el('div', { class: 'nvs-range-row' }, [dryBtn, applyBtn]), out);
  return card;
}

async function runApply(pack, { dryRun, modelInp, dryBtn, applyBtn, out }) {
  if (!selectedCams.size) {
    toast(t('settings.rules.packs.selectFirst'), 'warn', 3500);
    return;
  }
  const btn = dryRun ? dryBtn : applyBtn;
  const original = btn.textContent;
  btn.disabled = true;
  dryBtn.disabled = true;
  applyBtn.disabled = true;
  btn.textContent = dryRun ? t('settings.rules.packs.planning') : t('settings.rules.packs.applying');
  out.replaceChildren(el('div', { class: 'nvs-sub' }, [
    dryRun ? t('settings.rules.packs.planningChanges') : t('settings.rules.packs.applyingPack'),
  ]));

  const body = {
    camera_ids: Array.from(selectedCams),
    armed: packsArmed,
    dry_run: dryRun,
  };
  const mp = modelInp && modelInp.value.trim();
  if (mp) body.model_path = mp;

  try {
    const res = await api.post(`/packs/${encodeURIComponent(pack.id)}/apply`, body);
    if (destroyed) return;
    renderPackResult(res, out, dryRun);
    if (!dryRun) {
      const n = (res.results || []).reduce((acc, r) => acc + (r.rules || []).filter((x) => x.status === 'created').length, 0);
      const cams = (res.results || []).filter((r) => r.camera_updated).length;
      toast(
        t('settings.rules.packs.appliedToast', {
          n,
          cams: cams ? t('settings.rules.packs.camsSuffix', { n: cams }) : '',
        }),
        'success',
        4500,
      );
      await refreshRulesData();
    }
  } catch (err) {
    if (destroyed) return;
    if (err && err.code === 'unknown_camera') {
      const ids = (err.details && err.details.unknown_camera_ids) || [];
      out.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
        t('settings.rules.packs.unknownCameras', { ids: ids.join(', ') || errText(err) }),
      ]));
      selectedCams.clear();
      toast(t('settings.rules.packs.applyFailed', { error: errText(err) }), 'error', 5000);
      await load();
    } else if (err && err.code === 'revision_mismatch') {
      out.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
        t('settings.rules.packs.revMismatch'),
      ]));
      toast(t('settings.rules.packs.applyFailed', { error: errText(err) }), 'error', 5000);
    } else if (err && err.status === 503) {
      out.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
        t('settings.rules.packs.dependency', { error: errText(err) }),
      ]));
      toast(t('settings.rules.packs.applyFailed', { error: errText(err) }), 'error', 5000);
    } else {
      out.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [errText(err)]));
      const failKey = dryRun ? 'settings.rules.packs.dryFailed' : 'settings.rules.packs.applyFailed';
      toast(t(failKey, { error: errText(err) }), 'error', 5000);
    }
  } finally {
    btn.textContent = original;
    btn.disabled = false;
    dryBtn.disabled = false;
    applyBtn.disabled = false;
  }
}

function renderPackResult(res, out, dryRun) {
  const wrap = el('div', { class: 'nvs-packs-plan' }, [
    el('div', { class: 'nvs-sub' }, [
      dryRun ? t('settings.rules.packs.planTitle') : t('settings.rules.packs.resultTitle'),
    ]),
  ]);
  for (const camRes of res.results || []) {
    const table = el('table', { class: 'table nvs-table nvs-packs-table' }, [
      el('thead', {}, [el('tr', {}, [
        el('th', {}, [t('settings.rules.packs.col.camera')]),
        el('th', {}, [t('settings.rules.packs.col.template')]),
        el('th', {}, [t('settings.rules.packs.col.status')]),
        el('th', {}, [t('settings.rules.packs.col.zone')]),
      ])]),
    ]);
    const tbody = el('tbody', {});
    for (const rule of camRes.rules || []) {
      tbody.append(el('tr', {}, [
        el('td', {}, [cameraName(camRes.camera_id)]),
        el('td', { class: 'mono' }, [rule.template_id || '—']),
        el('td', {}, [
          statusBadge(rule.status),
          rule.error ? el('span', { class: 'nvs-sub' }, [` — ${rule.error}`]) : null,
        ].filter(Boolean)),
        el('td', {}, [rule.needs_zone
          ? el('span', { class: 'nvs-kbadge' }, [t('settings.rules.packs.needsZone')])
          : el('span', { class: 'nvs-sub' }, ['—'])]),
      ]));
    }
    if (!(camRes.rules || []).length) {
      tbody.append(el('tr', {}, [
        el('td', {}, [cameraName(camRes.camera_id)]),
        el('td', { colspan: '3' }, [el('span', { class: 'nvs-sub' }, [t('settings.rules.packs.noTemplates')])]),
      ]));
    }
    table.append(tbody);
    wrap.append(table);
    for (const w of camRes.warnings || []) {
      wrap.append(el('div', { class: 'nvs-warn-text' }, [uiIcon('warning', 13), el('span', {}, [w])]));
    }
    if (dryRun && camRes.camera_updated) {
      wrap.append(el('div', { class: 'nvs-sub' }, [
        t('settings.rules.packs.camWouldUpdate', { name: cameraName(camRes.camera_id) }),
      ]));
    }
  }
  out.replaceChildren(wrap);
}

/* --------------------------------------------------------------- page ---- */

function buildRoot() {
  const newBtn = el('button', {
    class: 'btn btn-primary',
    type: 'button',
    title: t('settings.rules.newTitle'),
  }, [uiIcon('plus'), el('span', {}, [t('settings.rules.new')])]);
  newBtn.addEventListener('click', () => openTemplatePicker());

  const head = el('div', { class: 'nvs-section-head' }, [
    el('div', {}, [
      el('h2', { class: 'nvs-h2' }, [t('settings.rules.heading')]),
      el('div', { class: 'nvs-sub' }, [t('settings.rules.subtitle')]),
    ]),
    el('span', { class: 'flex-spacer' }),
    newBtn,
  ]);

  chipsEl = el('div', { class: 'nvs-chips-row' });
  tplEl = el('div', {});
  groupsEl = el('div', {}, [loadingBlock(3)]);
  packsBodyEl = el('div', { class: 'nvs-packs-body' }, [loadingBlock(2)]);
  packsEl = el('details', { class: 'nvs-collapse nvs-packs-host' }, [
    el('summary', {}, [t('settings.rules.packs.summary')]),
    packsBodyEl,
  ]);

  return el('div', { class: 'nvs-section nvs-rules' }, [head, chipsEl, groupsEl, packsEl]);
}

export function render(host, params = null) {
  ensureSettingsStyles();
  destroyed = false;
  loaded = false;
  hostEl = host;
  rulesList = [];
  camerasList = [];
  templates = [];
  families = [];
  familiesLive = false;
  modelClasses = [];
  filterMode = 'all';
  packsCache = [];
  packErrors = [];
  packLoadError = '';
  selectedCams = new Set();
  packsArmed = true;
  wantPacksScroll = Boolean(params && typeof params.get === 'function' && params.get('packs') === '1');
  pendingRoute = readRouteRequest(params);

  host.replaceChildren(buildRoot());
  load();
}

export function destroy() {
  destroyed = true;
  hostEl = null;
  chipsEl = null;
  tplEl = null;
  groupsEl = null;
  packsEl = null;
  packsBodyEl = null;
  rulesList = [];
  camerasList = [];
  templates = [];
  families = [];
  familiesLive = false;
  modelClasses = [];
  filterMode = 'all';
  pendingRoute = null;
  loaded = false;
  packsCache = [];
  packErrors = [];
  packLoadError = '';
  selectedCams = new Set();
  wantPacksScroll = false;
}
