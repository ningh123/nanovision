/* NanoVision web — Settings › Storage & Data section.
   Usage cards/bars + counts from GET /storage/usage, automatic cleanup rules
   editor (GET/PUT /storage/rules) with "Run automatic cleanup now"
   (POST /storage/sweep dry_run preview -> confirm -> execute), manual cleanup
   with dry-run preview + explicit confirm (POST /storage/cleanup), and orphan
   scan / VACUUM maintenance actions. */

import { api } from '../../api.js';
import { el, toast, icon as uiIcon, formatDateTime, parseTs } from '../../ui.js';
import { confirmDialog } from '../../components/modal.js';
import { t } from '../../i18n.js';
import {
  ensureSettingsStyles, errText, humanBytes, fmtNumber, loadingBlock,
} from './shared.js';

/* --------------------------------------------------------------- state ---- */

let hostEl = null;
let destroyed = false;
let usageHost = null;
let autoHost = null;
let manualHost = null;
let maintHost = null;

let camerasList = [];
let scopeCamera = '';
let usageData = null;
let rulesData = null;
let usageSeq = 0;
let rulesSeq = 0;

let autoCtl = null;
let manualCtl = null;
let manualState = {
  targets: new Set(['events']),
  scope: 'older',
  days: 30,
  camera: '',
};
let manualPreview = null; // { body, res }
let orphanPreview = null; // { files, bytes }
let maintOut = null;

const AUTO_TYPES = [
  { id: 'events', daysKey: 'event_keep_days', mbKey: 'event_max_mb' },
  { id: 'reid', daysKey: 'reid_keep_days', mbKey: 'reid_max_mb' },
  { id: 'metrics', daysKey: 'metrics_keep_days', mbKey: 'metrics_max_mb' },
  { id: 'logs', daysKey: 'logs_keep_days', mbKey: 'logs_max_mb' },
];

const MANUAL_TARGETS = ['events', 'reid', 'metrics', 'logs', 'orphans', 'vacuum'];
const CUTOFF_TARGETS = ['events', 'reid', 'metrics', 'logs'];

const CLEANUP_COUNT_KEYS = [
  ['events', 'settings.storage.sweep.deletedEvents'],
  ['evidence_files', 'settings.storage.sweep.evidenceFiles'],
  ['clips', 'settings.storage.sweep.clips'],
  ['reid_tracks', 'settings.storage.sweep.reidTracks'],
  ['reid_searches', 'settings.storage.sweep.reidSearches'],
  ['reid_crops', 'settings.storage.sweep.reidCrops'],
  ['metrics_rows', 'settings.storage.sweep.metricsRows'],
  ['log_files', 'settings.storage.sweep.logFiles'],
  ['orphan_files', 'settings.storage.sweep.orphanFiles'],
];

/* ------------------------------------------------------------- helpers ---- */

function normalizeRules(res) {
  if (!res || typeof res !== 'object') return null;
  if (res.rules && typeof res.rules === 'object' && typeof res.rules.enabled !== 'undefined') return res.rules;
  if (typeof res.enabled !== 'undefined') return res;
  return null;
}

function usageBytes(usage) {
  return (usage && usage.bytes) || {};
}

function usageCounts(usage) {
  return (usage && usage.counts) || {};
}

function formatTs(value) {
  if (!value) return '—';
  if (!parseTs(value)) return String(value);
  return formatDateTime(value);
}

/* ------------------------------------------------------------- loading ---- */

async function loadCameras() {
  try {
    const res = await api.get('/cameras');
    if (destroyed) return;
    camerasList = (res && res.items) || [];
  } catch {
    camerasList = [];
  }
}

async function loadUsage() {
  const seq = ++usageSeq;
  if (usageHost) usageHost.replaceChildren(loadingBlock(3));
  try {
    const qs = scopeCamera ? `?camera_id=${encodeURIComponent(scopeCamera)}` : '';
    const res = await api.get(`/storage/usage${qs}`);
    if (destroyed || seq !== usageSeq) return;
    usageData = res || {};
    if (!rulesData) {
      const fromUsage = normalizeRules(usageData.rules);
      if (fromUsage) {
        rulesData = fromUsage;
        if (autoHost) renderAutoForm();
      }
    }
    renderUsage();
  } catch (err) {
    if (destroyed || seq !== usageSeq) return;
    if (usageHost) {
      usageHost.replaceChildren(errorPanel(t('settings.storage.failed', { error: errText(err) }), () => loadUsage()));
    }
  }
}

async function loadRules() {
  const seq = ++rulesSeq;
  if (autoHost) autoHost.replaceChildren(loadingBlock(2));
  try {
    const res = await api.get('/storage/rules');
    if (destroyed || seq !== rulesSeq) return;
    rulesData = normalizeRules(res) || rulesData;
    if (!rulesData) {
      if (autoHost) {
        autoHost.replaceChildren(errorPanel(
          t('settings.storage.auto.loadFailed', { error: t('settings.common.failed') }),
          () => loadRules(),
        ));
      }
      return;
    }
    renderAutoForm();
  } catch (err) {
    if (destroyed || seq !== rulesSeq) return;
    const fromUsage = normalizeRules(usageData && usageData.rules);
    if (fromUsage) {
      rulesData = fromUsage;
      renderAutoForm();
      return;
    }
    if (autoHost) {
      autoHost.replaceChildren(errorPanel(
        t('settings.storage.auto.loadFailed', { error: errText(err) }),
        () => loadRules(),
      ));
    }
  }
}

function errorPanel(message, retryFn) {
  const box = el('div', { class: 'panel nvs-error-panel' }, [
    uiIcon('warning', 18),
    el('span', {}, [message]),
  ]);
  if (retryFn) {
    const b = el('button', { class: 'btn btn-ghost btn-sm', type: 'button' }, [t('settings.storage.retry')]);
    b.addEventListener('click', retryFn);
    box.append(b);
  }
  return box;
}

/* ---------------------------------------------------------- usage view ---- */

function usageBarRow(label, value, totalUsed) {
  const pct = totalUsed > 0 ? Math.max(0, Math.min(100, (value / totalUsed) * 100)) : 0;
  return el('div', { class: 'nvs-usage-row' }, [
    el('span', { class: 'nvs-usage-label' }, [label]),
    el('div', { class: 'nvs-usage-bar', title: humanBytes(value) }, [
      el('div', { class: 'nvs-usage-fill', style: `width:${pct.toFixed(1)}%;` }),
    ]),
    el('span', { class: 'nvs-usage-val mono' }, [humanBytes(value)]),
  ]);
}

function statCard(label, value, sub) {
  return el('div', { class: 'panel nvs-stat-card' }, [
    el('span', { class: 'nvs-stat-label' }, [label]),
    el('span', { class: 'nvs-stat-value' }, [value]),
    sub ? el('span', { class: 'nvs-stat-sub' }, [sub]) : null,
  ].filter(Boolean));
}

function renderUsage() {
  if (!usageHost) return;
  const usage = usageData || {};
  const bytes = usageBytes(usage);
  const counts = usageCounts(usage);

  const scopeSel = el('select', {
    class: 'input',
    title: t('settings.storage.cameraScopeHint'),
    'aria-label': t('settings.storage.cameraScope'),
  });
  scopeSel.append(el('option', { value: '' }, [t('settings.storage.cameraScopeAll')]));
  for (const c of camerasList) scopeSel.append(el('option', { value: c.id }, [c.name || c.id]));
  if (scopeCamera && !camerasList.some((c) => c.id === scopeCamera)) {
    scopeSel.append(el('option', { value: scopeCamera }, [scopeCamera]));
  }
  scopeSel.value = scopeCamera;
  scopeSel.addEventListener('change', () => {
    scopeCamera = scopeSel.value;
    loadUsage();
  });

  const freeBytes = Number(bytes.free_bytes ?? bytes.data_free_bytes) || 0;
  const cats = [
    ['db_bytes', 'settings.storage.cards.db'],
    ['evidence_bytes', 'settings.storage.cards.evidence'],
    ['clips_bytes', 'settings.storage.cards.clips'],
    ['reid_bytes', 'settings.storage.cards.reid'],
    ['logs_bytes', 'settings.storage.cards.logs'],
    ['models_bytes', 'settings.storage.cards.models'],
    ['snapshots_bytes', 'settings.storage.cards.snapshots'],
    ['data_files_bytes', 'settings.storage.cards.dataFiles'],
  ];
  let used = 0;
  for (const [key] of cats) {
    if (key === 'data_files_bytes') continue; // avoid double-counting
    used += Number(bytes[key]) || 0;
  }
  const dataFiles = Number(bytes.data_files_bytes) || (
    (Number(bytes.evidence_bytes) || 0)
    + (Number(bytes.clips_bytes) || 0)
    + (Number(bytes.reid_bytes) || 0)
    + (Number(bytes.logs_bytes) || 0)
  );

  const countItems = [
    ['events', 'settings.storage.counts.events', counts.events],
    ['events_open', 'settings.storage.counts.eventsOpen', counts.events_open],
    ['event_clips', 'settings.storage.counts.eventClips', counts.event_clips],
    ['reid_tracks', 'settings.storage.counts.reidTracks', counts.reid_tracks],
    ['reid_searches', 'settings.storage.counts.reidSearches', counts.reid_searches],
    ['metrics_rows', 'settings.storage.counts.metricsRows', counts.metrics_rows],
    ['log_files', 'settings.storage.counts.logFiles', counts.log_files],
  ];
  const oldest = usage.oldest || {};

  const box = el('div', { class: 'nvs-storage' });

  box.append(el('div', { class: 'nvs-section-head' }, [
    el('div', {}, [
      el('h2', { class: 'nvs-h2' }, [t('settings.storage.heading')]),
      el('div', { class: 'nvs-sub' }, [t('settings.storage.subtitle')]),
    ]),
    el('span', { class: 'flex-spacer' }),
    el('span', { class: 'nvs-scope-label' }, [t('settings.storage.cameraScope')]),
    scopeSel,
  ]));

  box.append(el('div', { class: 'nvs-note nvs-storage-note' }, [t('settings.storage.privacyNote')]));

  box.append(el('div', { class: 'nvs-stat-cards' }, [
    statCard(t('settings.storage.cards.used'), humanBytes(used)),
    statCard(t('settings.storage.cards.dataFiles'), humanBytes(dataFiles)),
    statCard(t('settings.storage.cards.free'), humanBytes(freeBytes)),
  ]));

  const bars = el('div', { class: 'panel nvs-usage-panel' }, [
    el('div', { class: 'nvs-card-head' }, [uiIcon('box', 16), el('span', {}, [t('settings.storage.heading')])]),
  ]);
  const maxUsed = Math.max(used, 1);
  for (const [key, labelKey] of cats) {
    bars.append(usageBarRow(t(labelKey), Number(bytes[key]) || 0, maxUsed));
  }
  box.append(bars);

  const countGrid = el('div', { class: 'nvs-count-grid' });
  for (const [, labelKey, value] of countItems) {
    countGrid.append(el('div', { class: 'panel nvs-count-card' }, [
      el('span', { class: 'nvs-count-value' }, [fmtNumber(Number(value) || 0, 0)]),
      el('span', { class: 'nvs-count-label' }, [t(labelKey)]),
    ]));
  }
  box.append(countGrid);

  /* camera-scoped usage (returned alongside the global totals) */
  const camUsage = usage.camera && typeof usage.camera === 'object' ? usage.camera : null;
  if (scopeCamera && camUsage) {
    const cc = camUsage.counts || {};
    const cb = camUsage.bytes || {};
    box.append(el('div', { class: 'panel nvs-scoped-panel' }, [
      el('div', { class: 'nvs-card-head' }, [uiIcon('camera', 16), el('span', {}, [t('settings.storage.scopedTitle')])]),
      el('div', { class: 'nvs-scoped-grid' }, [
        el('span', {}, [t('settings.storage.scopedEvents', { n: Number(cc.events) || 0 })]),
        el('span', {}, [t('settings.storage.scopedEventsOpen', { n: Number(cc.events_open) || 0 })]),
        el('span', {}, [t('settings.storage.scopedEventClips', { n: Number(cc.event_clips) || 0 })]),
        el('span', {}, [t('settings.storage.scopedReid', { n: Number(cc.reid_tracks) || 0 })]),
        el('span', {}, [t('settings.storage.scopedMetrics', { n: Number(cc.metrics_rows) || 0 })]),
        el('div', { class: 'nvs-scoped-bytes nvs-sub' }, [t('settings.storage.scopedBytes', {
          evidence: humanBytes(Number(cb.evidence_bytes) || 0),
          clips: humanBytes(Number(cb.clips_bytes) || 0),
          reid: humanBytes(Number(cb.reid_bytes) || 0),
          total: humanBytes(Number(cb.total_bytes) || 0),
        })]),
      ]),
    ]));
  }

  usageHost.replaceChildren(box);
}

/* ------------------------------------------------------ automatic rules ---- */

function numInput(value, { min, max, step, ariaLabel }) {
  const inp = el('input', {
    class: 'input nvs-num',
    type: 'number',
    min: String(min),
    max: String(max),
    step: String(step),
    'aria-label': ariaLabel,
  });
  inp.value = String(value);
  return inp;
}

function renderAutoForm() {
  if (!autoHost || !rulesData) return;
  const r = rulesData;
  const errBox = el('div', { class: 'nvs-error-text' });
  errBox.style.display = 'none';

  const enabledInput = el('input', { type: 'checkbox' });
  enabledInput.checked = r.enabled !== false;
  const enabledRow = el('label', { class: 'nvs-check-row' }, [
    el('span', { class: 'nvs-switch' }, [enabledInput, el('span', { class: 'nvs-switch-ui' })]),
    el('span', {}, [t('settings.storage.auto.enabled')]),
  ]);

  const typeRows = new Map();
  const rows = el('div', { class: 'nvs-auto-rows' });
  for (const def of AUTO_TYPES) {
    const daysInp = numInput(r[def.daysKey] != null ? r[def.daysKey] : 0, {
      min: 0, max: 3650, step: 1, ariaLabel: `${t(`settings.storage.auto.type.${def.id}`)} — ${t('settings.storage.auto.keepDays')}`,
    });
    const mbInp = numInput(r[def.mbKey] != null ? r[def.mbKey] : 0, {
      min: 0, max: 1048576, step: 1, ariaLabel: `${t(`settings.storage.auto.type.${def.id}`)} — ${t('settings.storage.auto.maxMb')}`,
    });
    typeRows.set(def.id, { daysInp, mbInp });
    rows.append(el('div', { class: 'nvs-auto-row' }, [
      el('span', { class: 'nvs-auto-type' }, [t(`settings.storage.auto.type.${def.id}`)]),
      el('label', { class: 'nvs-auto-field' }, [
        el('span', { class: 'nvs-sub' }, [t('settings.storage.auto.keepDays')]),
        daysInp,
      ]),
      el('label', { class: 'nvs-auto-field' }, [
        el('span', { class: 'nvs-sub' }, [t('settings.storage.auto.maxMb')]),
        mbInp,
      ]),
    ]));
  }

  const globalInp = numInput(r.global_max_mb != null ? r.global_max_mb : 0, {
    min: 0, max: 1048576, step: 1, ariaLabel: t('settings.storage.auto.globalMaxMb'),
  });
  const intervalInp = numInput(r.sweep_interval_seconds != null ? r.sweep_interval_seconds : 3600, {
    min: 60, max: 86400, step: 1, ariaLabel: t('settings.storage.auto.sweepInterval'),
  });

  const updatedEl = el('div', { class: 'nvs-sub' }, [
    t('settings.storage.auto.updatedAt', {
      time: r.updated_at ? formatTs(r.updated_at) : t('settings.storage.auto.neverUpdated'),
    }),
  ]);

  const outEl = el('div', { class: 'nvs-cleanup-out' });

  function showErrors(lines) {
    if (!lines.length) {
      errBox.style.display = 'none';
      errBox.replaceChildren();
      return;
    }
    errBox.replaceChildren(...lines.map((line) => el('div', {}, [line])));
    errBox.style.display = 'block';
  }

  function collect() {
    const issues = [];
    const next = { enabled: enabledInput.checked };
    for (const def of AUTO_TYPES) {
      const { daysInp, mbInp } = typeRows.get(def.id);
      const days = Number(daysInp.value);
      if (!Number.isInteger(days) || days < 0 || days > 3650) issues.push(t('settings.storage.auto.invalidDays'));
      const mb = Number(mbInp.value);
      if (!Number.isFinite(mb) || mb < 0 || mb > 1048576) issues.push(t('settings.storage.auto.invalidMb'));
      next[def.daysKey] = Number.isFinite(days) ? Math.trunc(days) : 0;
      next[def.mbKey] = Number.isFinite(mb) ? mb : 0;
    }
    const globalMax = Number(globalInp.value);
    if (!Number.isFinite(globalMax) || globalMax < 0 || globalMax > 1048576) {
      issues.push(t('settings.storage.auto.invalidMb'));
    }
    const interval = Number(intervalInp.value);
    if (!Number.isInteger(interval) || interval < 60 || interval > 86400) {
      issues.push(t('settings.storage.auto.invalidInterval'));
    }
    next.global_max_mb = Number.isFinite(globalMax) ? globalMax : 0;
    next.sweep_interval_seconds = Number.isFinite(interval) ? Math.trunc(interval) : 3600;
    return { issues: Array.from(new Set(issues)), body: next };
  }

  const saveBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.storage.auto.save')]);
  saveBtn.addEventListener('click', async () => {
    const { issues, body } = collect();
    showErrors(issues);
    if (issues.length) return;
    const original = saveBtn.textContent;
    saveBtn.disabled = true;
    saveBtn.textContent = t('settings.storage.auto.saving');
    try {
      const saved = await api('PUT', '/storage/rules', body);
      const fresh = normalizeRules(saved);
      if (fresh) rulesData = fresh;
      updatedEl.textContent = t('settings.storage.auto.updatedAt', {
        time: rulesData && rulesData.updated_at ? formatTs(rulesData.updated_at) : formatTs(new Date().toISOString()),
      });
      toast(t('settings.storage.auto.saved'), 'success');
      loadUsage();
    } catch (err) {
      errBox.textContent = t('settings.storage.auto.saveFailed', { error: errText(err) });
      errBox.style.display = 'block';
      toast(t('settings.storage.auto.saveFailed', { error: errText(err) }), 'error');
    } finally {
      saveBtn.disabled = false;
      saveBtn.textContent = original;
    }
  });

  const runBtn = el('button', {
    class: 'btn btn-ghost',
    type: 'button',
    title: t('settings.storage.auto.runTitle'),
  }, [t('settings.storage.auto.runNow')]);
  runBtn.addEventListener('click', async () => {
    const original = runBtn.textContent;
    runBtn.disabled = true;
    runBtn.textContent = t('settings.storage.manual.previewing');
    outEl.replaceChildren(el('div', { class: 'nvs-sub' }, [t('settings.storage.manual.previewing')]));
    try {
      const preview = await api.post('/storage/sweep', { dry_run: true });
      if (destroyed) return;
      renderSweepPreview(outEl, preview || {}, runBtn);
    } catch (err) {
      if (destroyed) return;
      outEl.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
        t('settings.storage.auto.runFailed', { error: errText(err) }),
      ]));
      toast(t('settings.storage.auto.runFailed', { error: errText(err) }), 'error', 5000);
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = original;
    }
  });

  const panel = el('div', { class: 'panel nvs-auto-panel' }, [
    el('div', { class: 'nvs-card-head' }, [uiIcon('settings', 16), el('span', {}, [t('settings.storage.auto.heading')])]),
    el('div', { class: 'nvs-sub' }, [t('settings.storage.auto.subtitle')]),
    enabledRow,
    rows,
    el('div', { class: 'nvs-form-grid nvs-auto-extra' }, [
      el('div', { class: 'nvs-field' }, [
        el('label', { class: 'nvs-label' }, [t('settings.storage.auto.globalMaxMb')]),
        globalInp,
      ]),
      el('div', { class: 'nvs-field' }, [
        el('label', { class: 'nvs-label' }, [t('settings.storage.auto.sweepInterval')]),
        intervalInp,
      ]),
    ]),
    updatedEl,
    errBox,
    el('div', { class: 'nvs-range-row' }, [saveBtn, runBtn]),
  ]);

  autoCtl = { enabledInput, typeRows, globalInp, intervalInp, errBox };
  autoHost.replaceChildren(panel, outEl);
}

function renderSweepPreview(outEl, preview, runBtn) {
  const wrap = el('div', { class: 'panel nvs-cleanup-panel' }, [
    el('div', { class: 'nvs-card-head' }, [uiIcon('warning', 16), el('span', {}, [t('settings.storage.auto.runPreviewTitle')])]),
    el('div', { class: 'nvs-sub' }, [t('settings.storage.auto.runPreviewText')]),
    renderCleanupSummary(preview, true),
  ]);
  const cancelBtn = el('button', { class: 'btn btn-ghost btn-sm', type: 'button' }, [t('settings.common.cancel')]);
  cancelBtn.addEventListener('click', () => outEl.replaceChildren());
  const confirmBtn = el('button', { class: 'btn btn-danger btn-sm', type: 'button' }, [t('settings.storage.auto.runConfirm')]);
  confirmBtn.addEventListener('click', async () => {
    const ok = await confirmDialog(t('settings.storage.auto.runPreviewText'), {
      title: t('settings.storage.auto.runPreviewTitle'),
      confirmLabel: t('settings.storage.auto.runConfirm'),
      danger: true,
    });
    if (!ok) return;
    const original = confirmBtn.textContent;
    confirmBtn.disabled = true;
    confirmBtn.textContent = t('settings.storage.manual.executing');
    try {
      const res = await api.post('/storage/sweep', { dry_run: false });
      if (destroyed) return;
      const freed = humanBytes(Number(res && res.freed_bytes) || 0);
      const resultPanel = el('div', { class: 'panel nvs-cleanup-panel' }, [
        el('div', { class: 'nvs-card-head' }, [uiIcon('check', 16), el('span', {}, [t('settings.storage.sweep.summaryTitle')])]),
        renderCleanupSummary(res || {}, false),
      ]);
      outEl.replaceChildren(resultPanel);
      toast(t('settings.storage.auto.runDone', { size: freed }), 'success', 4500);
      loadUsage();
    } catch (err) {
      if (!destroyed) {
        confirmBtn.disabled = false;
        confirmBtn.textContent = original;
        toast(t('settings.storage.auto.runFailed', { error: errText(err) }), 'error', 5000);
      }
    }
  });
  const row = el('div', { class: 'nvs-range-row' }, [cancelBtn, confirmBtn]);
  wrap.append(row);
  outEl.replaceChildren(wrap);
  void runBtn;
}

/* ----------------------------------------------------- cleanup summary ---- */

function renderCleanupSummary(res, dryRun) {
  const deleted = (res && res.deleted) || {};
  const lines = [];
  for (const [key, labelKey] of CLEANUP_COUNT_KEYS) {
    const n = Number(deleted[key]) || 0;
    if (n > 0) lines.push(el('div', { class: 'nvs-summary-line' }, [t(labelKey, { n })]));
  }
  const box = el('div', { class: 'nvs-cleanup-summary' });
  if (!lines.length) {
    box.append(el('div', { class: 'nvs-sub' }, [t('settings.storage.sweep.nothing')]));
  } else {
    box.append(...lines);
  }
  box.append(el('div', { class: 'nvs-summary-freed' }, [
    t('settings.storage.sweep.freed', { size: humanBytes(Number(res && res.freed_bytes) || 0) }),
  ]));
  if (res && res.vacuumed) {
    box.append(el('div', { class: 'nvs-summary-vacuum' }, [t('settings.storage.sweep.vacuumed')]));
  }
  if (dryRun || (res && res.dry_run)) {
    box.append(el('div', { class: 'nvs-sub nvs-dry-note' }, [t('settings.storage.sweep.dryRunNote')]));
  }
  return box;
}

/* --------------------------------------------------------- manual panel ---- */

function renderManualPanel() {
  if (!manualHost) return;

  const errBox = el('div', { class: 'nvs-error-text' });
  errBox.style.display = 'none';
  const outEl = el('div', { class: 'nvs-cleanup-out' });

  function invalidate() {
    manualPreview = null;
    if (outEl) outEl.replaceChildren();
  }

  const targetInputs = new Map();
  const targetsGrid = el('div', { class: 'nvs-target-grid', role: 'group', 'aria-label': t('settings.storage.manual.targetsAria') });
  for (const id of MANUAL_TARGETS) {
    const cb = el('input', { type: 'checkbox' });
    cb.checked = manualState.targets.has(id);
    cb.addEventListener('change', () => {
      if (cb.checked) manualState.targets.add(id);
      else manualState.targets.delete(id);
      updateTargetCount();
      invalidate();
    });
    targetInputs.set(id, cb);
    targetsGrid.append(el('label', { class: 'nvs-check-row nvs-target-row' }, [
      el('span', { class: 'nvs-switch' }, [cb, el('span', { class: 'nvs-switch-ui' })]),
      el('span', {}, [t(`settings.storage.manual.target.${id}`)]),
    ]));
  }
  const targetCountEl = el('span', { class: 'nvs-sub' }, []);
  function updateTargetCount() {
    targetCountEl.textContent = t('settings.storage.manual.targetsChosen', { n: manualState.targets.size });
  }
  updateTargetCount();

  const daysInp = el('input', {
    class: 'input nvs-num',
    type: 'number',
    min: '1',
    step: '1',
    'aria-label': t('settings.storage.manual.scopeDays'),
  });
  daysInp.value = String(manualState.days);

  const radioName = `nvsScope${Math.random().toString(36).slice(2)}`;
  const olderRadio = el('input', { type: 'radio', name: radioName, value: 'older' });
  const allRadio = el('input', { type: 'radio', name: radioName, value: 'all' });
  olderRadio.checked = manualState.scope !== 'all';
  allRadio.checked = manualState.scope === 'all';
  const scopeHint = el('div', { class: 'nvs-hint' }, []);
  function syncScope() {
    const isAll = manualState.scope === 'all';
    daysInp.disabled = isAll;
    scopeHint.textContent = isAll
      ? t('settings.storage.manual.scopeAllHint')
      : t('settings.storage.manual.scopeOlderHint');
    const cut = Array.from(manualState.targets).some((id) => CUTOFF_TARGETS.includes(id));
    daysInp.disabled = isAll || !cut;
  }
  olderRadio.addEventListener('change', () => {
    if (olderRadio.checked) manualState.scope = 'older';
    syncScope();
    invalidate();
  });
  allRadio.addEventListener('change', () => {
    if (allRadio.checked) manualState.scope = 'all';
    syncScope();
    invalidate();
  });
  daysInp.addEventListener('input', () => {
    manualState.days = parseInt(daysInp.value, 10);
    invalidate();
  });
  // keep scope synced when targets change
  targetsGrid.addEventListener('change', syncScope);

  const scopeRow = el('div', { class: 'nvs-scope-row' }, [
    el('label', { class: 'nvs-radio-row' }, [
      olderRadio,
      el('span', {}, [t('settings.storage.manual.scopeOlder')]),
      daysInp,
      el('span', { class: 'nvs-sub' }, [t('settings.storage.manual.scopeDays')]),
    ]),
    el('label', { class: 'nvs-radio-row' }, [
      allRadio,
      el('span', {}, [t('settings.storage.manual.scopeAll')]),
    ]),
  ]);

  const camSel = el('select', {
    class: 'input',
    title: t('settings.storage.manual.camera'),
    'aria-label': t('settings.storage.manual.camera'),
  });
  camSel.append(el('option', { value: '' }, [t('settings.storage.manual.allCameras')]));
  for (const c of camerasList) camSel.append(el('option', { value: c.id }, [c.name || c.id]));
  camSel.value = manualState.camera;
  camSel.addEventListener('change', () => {
    manualState.camera = camSel.value;
    invalidate();
  });

  function showErrors(lines) {
    if (!lines.length) {
      errBox.style.display = 'none';
      errBox.replaceChildren();
      return;
    }
    errBox.replaceChildren(...lines.map((line) => el('div', {}, [line])));
    errBox.style.display = 'block';
  }

  function buildBody(dryRun) {
    const issues = [];
    const targets = MANUAL_TARGETS.filter((id) => manualState.targets.has(id));
    if (!targets.length) issues.push(t('settings.storage.manual.needTarget'));
    const needsCutoff = targets.some((id) => CUTOFF_TARGETS.includes(id));
    const body = { targets, dry_run: dryRun };
    if (needsCutoff) {
      if (manualState.scope === 'all') {
        body.all = true;
      } else {
        const days = Number(manualState.days);
        if (!Number.isInteger(days) || days < 1) {
          issues.push(t('settings.storage.manual.invalidDays'));
        } else {
          body.before = new Date(Date.now() - days * 86400000).toISOString();
        }
      }
    }
    if (manualState.camera) body.camera_id = manualState.camera;
    return { issues, body };
  }

  const previewBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.storage.manual.preview')]);
  previewBtn.addEventListener('click', async () => {
    const { issues, body } = buildBody(true);
    showErrors(issues);
    if (issues.length) return;
    const original = previewBtn.textContent;
    previewBtn.disabled = true;
    previewBtn.textContent = t('settings.storage.manual.previewing');
    outEl.replaceChildren(el('div', { class: 'nvs-sub' }, [t('settings.storage.manual.previewing')]));
    try {
      const res = await api.post('/storage/cleanup', body);
      if (destroyed) return;
      manualPreview = { body, res: res || {} };
      renderManualPreview(outEl, body, res || {}, invalidate);
    } catch (err) {
      if (destroyed) return;
      manualPreview = null;
      outEl.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
        t('settings.storage.manual.previewFailed', { error: errText(err) }),
      ]));
      toast(t('settings.storage.manual.previewFailed', { error: errText(err) }), 'error', 5000);
    } finally {
      previewBtn.disabled = false;
      previewBtn.textContent = original;
    }
  });

  const panel = el('div', { class: 'panel nvs-manual-panel' }, [
    el('div', { class: 'nvs-card-head' }, [uiIcon('trash', 16), el('span', {}, [t('settings.storage.manual.heading')])]),
    el('div', { class: 'nvs-sub' }, [t('settings.storage.manual.subtitle')]),
    el('div', { class: 'nvs-label' }, [t('settings.storage.manual.targets')]),
    targetsGrid,
    targetCountEl,
    el('div', { class: 'nvs-hint' }, [t('settings.storage.manual.orphansHelp')]),
    el('div', { class: 'nvs-hint' }, [t('settings.storage.manual.vacuumHelp')]),
    el('div', { class: 'nvs-label' }, [t('settings.storage.manual.scope')]),
    scopeRow,
    scopeHint,
    el('div', { class: 'nvs-field' }, [
      el('label', { class: 'nvs-label' }, [t('settings.storage.manual.camera')]),
      camSel,
    ]),
    errBox,
    el('div', { class: 'nvs-range-row' }, [previewBtn]),
  ]);

  manualCtl = { targetInputs, daysInp, camSel };
  syncScope();
  manualHost.replaceChildren(panel, outEl);
}

function renderManualPreview(outEl, body, preview, invalidate) {
  const heading = t('settings.storage.manual.previewHeading');
  const wrap = el('div', { class: 'panel nvs-cleanup-panel' }, [
    el('div', { class: 'nvs-card-head' }, [uiIcon('info', 16), el('span', {}, [heading])]),
    renderCleanupSummary(preview, true),
  ]);
  const cancelBtn = el('button', { class: 'btn btn-ghost btn-sm', type: 'button' }, [t('settings.common.cancel')]);
  cancelBtn.addEventListener('click', () => {
    if (typeof invalidate === 'function') invalidate();
    else outEl.replaceChildren();
  });
  const execBtn = el('button', { class: 'btn btn-danger btn-sm', type: 'button' }, [t('settings.storage.manual.execute')]);
  execBtn.addEventListener('click', async () => {
    const isAll = body.all === true;
    const ok = await confirmDialog(
      isAll ? t('settings.storage.manual.allConfirm') : t('settings.storage.manual.confirm'),
      {
        title: isAll ? t('settings.storage.manual.allConfirmTitle') : t('settings.storage.manual.confirmTitle'),
        confirmLabel: isAll ? t('settings.storage.manual.allConfirmBtn') : t('settings.storage.manual.confirmBtn'),
        danger: true,
      },
    );
    if (!ok) return;
    const original = execBtn.textContent;
    execBtn.disabled = true;
    execBtn.textContent = t('settings.storage.manual.executing');
    try {
      const res = await api.post('/storage/cleanup', { ...body, dry_run: false });
      if (destroyed) return;
      const freed = humanBytes(Number(res && res.freed_bytes) || 0);
      outEl.replaceChildren(el('div', { class: 'panel nvs-cleanup-panel' }, [
        el('div', { class: 'nvs-card-head' }, [uiIcon('check', 16), el('span', {}, [t('settings.storage.manual.resultHeading')])]),
        renderCleanupSummary(res || {}, false),
      ]));
      manualPreview = null;
      toast(t('settings.storage.manual.done', { size: freed }), 'success', 4500);
      loadUsage();
    } catch (err) {
      if (destroyed) return;
      execBtn.disabled = false;
      execBtn.textContent = original;
      toast(t('settings.storage.manual.cleanupFailed', { error: errText(err) }), 'error', 5000);
    }
  });
  wrap.append(el('div', { class: 'nvs-range-row' }, [cancelBtn, execBtn]));
  outEl.replaceChildren(wrap);
}

/* ----------------------------------------------------- maintenance panel ---- */

function renderMaintenancePanel() {
  if (!maintHost) return;

  const scanBtn = el('button', {
    class: 'btn btn-ghost',
    type: 'button',
    title: t('settings.storage.orphan.scanTitle'),
  }, [t('settings.storage.orphan.scan')]);

  const vacuumBtn = el('button', {
    class: 'btn btn-ghost',
    type: 'button',
    title: t('settings.storage.vacuum.runTitle'),
  }, [t('settings.storage.vacuum.run')]);

  maintOut = el('div', { class: 'nvs-cleanup-out' });

  scanBtn.addEventListener('click', async () => {
    const original = scanBtn.textContent;
    scanBtn.disabled = true;
    scanBtn.textContent = t('settings.storage.manual.previewing');
    maintOut.replaceChildren(el('div', { class: 'nvs-sub' }, [t('settings.storage.manual.previewing')]));
    try {
      const res = await api.post('/storage/cleanup', { targets: ['orphans'], dry_run: true });
      if (destroyed || !maintOut) return;
      const files = Number(res && res.deleted && res.deleted.orphan_files) || 0;
      const bytes = Number(res && res.freed_bytes) || 0;
      orphanPreview = { files, bytes };
      const box = el('div', { class: 'panel nvs-cleanup-panel' }, [
        el('div', { class: 'nvs-card-head' }, [uiIcon('info', 16), el('span', {}, [t('settings.storage.orphan.heading')])]),
        el('div', { class: 'nvs-summary-line' }, [
          t('settings.storage.orphan.scanned', { files, size: humanBytes(bytes) }),
        ]),
      ]);
      if (files > 0) {
        const cleanBtn = el('button', { class: 'btn btn-danger btn-sm', type: 'button' }, [t('settings.storage.orphan.clean')]);
        cleanBtn.addEventListener('click', async () => {
          const ok = await confirmDialog(
            t('settings.storage.orphan.cleanConfirm', { files, size: humanBytes(bytes) }),
            {
              title: t('settings.storage.orphan.heading'),
              confirmLabel: t('settings.storage.orphan.cleanConfirmBtn'),
              danger: true,
            },
          );
          if (!ok) return;
          cleanBtn.disabled = true;
          try {
            const delRes = await api.post('/storage/cleanup', { targets: ['orphans'], dry_run: false });
            if (destroyed) return;
            const delFiles = Number(delRes && delRes.deleted && delRes.deleted.orphan_files) || files;
            const freed = Number(delRes && delRes.freed_bytes) || bytes;
            toast(t('settings.storage.orphan.cleaned', { files: delFiles, size: humanBytes(freed) }), 'success', 4500);
            orphanPreview = null;
            maintOut.replaceChildren(el('div', { class: 'panel nvs-cleanup-panel' }, [
              renderCleanupSummary(delRes || {}, false),
            ]));
            loadUsage();
          } catch (err) {
            if (!destroyed) {
              cleanBtn.disabled = false;
              toast(t('settings.storage.orphan.cleanFailed', { error: errText(err) }), 'error', 5000);
            }
          }
        });
        box.append(el('div', { class: 'nvs-range-row' }, [cleanBtn]));
      }
      maintOut.replaceChildren(box);
    } catch (err) {
      if (destroyed || !maintOut) return;
      maintOut.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
        t('settings.storage.orphan.scanFailed', { error: errText(err) }),
      ]));
      toast(t('settings.storage.orphan.scanFailed', { error: errText(err) }), 'error', 5000);
    } finally {
      scanBtn.disabled = false;
      scanBtn.textContent = original;
    }
  });

  vacuumBtn.addEventListener('click', async () => {
    const ok = await confirmDialog(t('settings.storage.vacuum.confirm'), {
      title: t('settings.storage.vacuum.run'),
      confirmLabel: t('settings.storage.vacuum.confirmBtn'),
      danger: true,
    });
    if (!ok) return;
    const original = vacuumBtn.textContent;
    vacuumBtn.disabled = true;
    vacuumBtn.textContent = t('settings.storage.manual.executing');
    try {
      await api.post('/storage/cleanup', { targets: ['vacuum'], dry_run: false });
      if (destroyed) return;
      toast(t('settings.storage.vacuum.done'), 'success');
      loadUsage();
    } catch (err) {
      if (!destroyed) toast(t('settings.storage.vacuum.failed', { error: errText(err) }), 'error', 5000);
    } finally {
      vacuumBtn.disabled = false;
      vacuumBtn.textContent = original;
    }
  });

  maintHost.replaceChildren(el('div', { class: 'panel nvs-maint-panel' }, [
    el('div', { class: 'nvs-card-head' }, [uiIcon('box', 16), el('span', {}, [t('settings.storage.orphan.heading')])]),
    el('div', { class: 'nvs-hint' }, [t('settings.storage.manual.orphansHelp')]),
    el('div', { class: 'nvs-range-row' }, [scanBtn, vacuumBtn]),
    maintOut,
  ]));
}

/* --------------------------------------------------------------- page ---- */

export function render(host) {
  ensureSettingsStyles();
  destroyed = false;
  hostEl = host;
  usageData = null;
  rulesData = null;
  manualPreview = null;
  orphanPreview = null;
  manualState = { targets: new Set(['events']), scope: 'older', days: 30, camera: '' };
  scopeCamera = '';

  usageHost = el('div', {}, [loadingBlock(3)]);
  autoHost = el('div', {}, [loadingBlock(2)]);
  manualHost = el('div', {});
  maintHost = el('div', {});

  const manualDetails = el('details', { class: 'nvs-collapse nvs-storage-manual' }, [
    el('summary', {}, [t('settings.storage.manualSection')]),
    el('div', { class: 'nvs-collapse-body' }, [manualHost, maintHost]),
  ]);
  host.replaceChildren(el('div', { class: 'nvs-section nvs-storage' }, [
    usageHost, autoHost, manualDetails,
  ]));

  renderManualPanel();
  renderMaintenancePanel();

  (async () => {
    await loadCameras();
    if (destroyed) return;
    renderManualPanel();
    await Promise.all([loadUsage(), loadRules()]);
  })();
}

export function destroy() {
  destroyed = true;
  hostEl = null;
  usageHost = null;
  autoHost = null;
  manualHost = null;
  maintHost = null;
  maintOut = null;
  camerasList = [];
  usageData = null;
  rulesData = null;
  autoCtl = null;
  manualCtl = null;
  manualPreview = null;
  orphanPreview = null;
}
