/* NanoVision web — Settings › System & Health section.
   /system/info, /system/health (db / detector / cameras), read-only
   /system/settings groups (server / analysis / media / reid / storage /
   paths, plus runtime retention rules shown generically) and about. */

import { api } from '../../api.js';
import { el, toast, icon as uiIcon, formatDateTime, parseTs } from '../../ui.js';
import { state, setState } from '../../state.js';
import { t } from '../../i18n.js';
import {
  ensureSettingsStyles, errText, humanBytes, fmtNumber, cameraStatusLabel,
  statusDotSafe, card, kvRow, loadingBlock,
} from './shared.js';

let hostEl = null;
let infoHost = null;
let healthHost = null;
let inferenceHost = null;
let serverHost = null;
let aboutHost = null;
let destroyed = false;
let loadSeq = 0;

/* ------------------------------------------------------------- helpers ---- */

function humanUptime(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d) return t('settings.system.uptimeDhm', { d, h, m });
  if (h) return t('settings.system.uptimeHm', { h, m });
  if (m) return t('settings.system.uptimeMs', { m, s: s % 60 });
  return t('settings.system.uptimeS', { s });
}

function modelsInUseText(model) {
  const usage = model && model.models_in_use ? Object.entries(model.models_in_use) : [];
  if (!usage.length) return '';
  const list = usage.map(([name, count]) => `${name} x${count}`).join(', ');
  return ` · ${t('settings.system.modelsInUse', { list })}`;
}

function formatTs(value) {
  if (!value) return '—';
  if (!parseTs(value)) return String(value);
  return formatDateTime(value);
}

function groupTitle(text) {
  return el('div', { class: 'nvs-group-title' }, [text]);
}

function healthStateLabel(stateName) {
  const s = String(stateName || '');
  const key = `settings.system.healthState.${s}`;
  const out = t(key);
  return out === key ? s : out;
}

function errorTextLine(message) {
  return el('div', { class: 'nvs-warn-text' }, [uiIcon('warning', 14), el('span', {}, [message])]);
}

/* ---------------------------------------------------------- info card ---- */

function fillInfo(info) {
  const dev = info.device || {};
  const model = info.model || {};
  const cams = info.cameras || {};
  const classes = Array.isArray(model.classes) ? model.classes : [];
  const deviceText = `${dev.resolved || '—'}${dev.requested && dev.requested !== dev.resolved
    ? ` (${t('settings.system.deviceRequested', { requested: dev.requested })})`
    : ''}`;
  const modelText = `${model.name || '—'}${modelsInUseText(model)}${model.loaded === false
    ? ` (${t('settings.system.modelNotLoaded')})`
    : ''} · ${t('settings.system.classesCount', { n: classes.length })}`;
  const camsText = `${cams.total != null ? cams.total : '—'}${cams.online != null
    ? ` · ${cams.online} ${cameraStatusLabel('online')}`
    : ''}`;
  infoHost.replaceChildren(
    kvRow(t('settings.system.kv.version'), info.version),
    kvRow(t('settings.system.kv.device'), deviceText),
    kvRow(t('settings.system.kv.model'), modelText),
    kvRow(t('settings.system.kv.uptime'), humanUptime(info.uptime_seconds)),
    kvRow(t('settings.system.kv.cameras'), camsText),
    kvRow(t('settings.system.kv.openEvents'), info.events_open != null ? info.events_open : '—'),
    kvRow(t('settings.system.kv.python'), info.python),
    kvRow(t('settings.system.kv.platform'), info.platform),
  );
}

/* -------------------------------------------------------- health card ---- */

function fillHealth(health) {
  const h = health || {};
  const checks = h.checks || {};
  const db = checks.db || {};
  const detector = checks.detector || {};
  const cams = Array.isArray(checks.cameras) ? checks.cameras : [];

  const badge = el('span', {
    class: `nvs-health-badge ${h.healthy ? 'is-ok' : 'is-bad'}`,
  }, [h.healthy ? t('settings.system.healthOk') : t('settings.system.healthBad')]);

  const dbState = db.ok ? t('settings.system.healthState.ok') : t('settings.system.healthState.error');
  const detState = healthStateLabel(detector.state);

  const camBox = el('div', { class: 'nvs-health-cams' });
  if (!cams.length) {
    camBox.append(el('div', { class: 'nvs-sub' }, [t('settings.system.healthNoCameras')]));
  } else {
    for (const cam of cams) {
      const st = cam.state || 'offline';
      const fps = t('settings.system.healthCamLine', {
        state: cameraStatusLabel(st),
        capture: fmtNumber(Number(cam.fps_capture) || 0, 1),
        inference: fmtNumber(Number(cam.fps_inference) || 0, 1),
      });
      camBox.append(el('div', { class: 'nvs-health-cam-row' }, [
        statusDotSafe(st),
        el('span', { class: 'nvs-health-cam-name' }, [cam.name || cam.id || '—']),
        el('span', { class: 'nvs-sub' }, [cam.detail ? `${cam.detail} · ${fps}` : fps]),
      ]));
    }
  }

  healthHost.replaceChildren(
    el('div', { class: 'nvs-health-head' }, [badge]),
    kvRow(
      t('settings.system.db'),
      t('settings.system.healthDbLine', { state: dbState, detail: db.detail || '—' }),
    ),
    kvRow(
      t('settings.system.detector'),
      t('settings.system.healthDetectorLine', { state: detState, detail: detector.detail || '—' }),
    ),
    el('div', { class: 'nvs-label', style: 'margin-top:6px;' }, [t('settings.system.cameras')]),
    camBox,
  );
}

/* ------------------------------------------------------ inference card ---- */

function fillInference(info) {
  if (!inferenceHost) return;
  const settings = (info && info.settings) || {};
  const model = (info && info.model) || {};
  const classes = Array.isArray(model.classes) ? model.classes : [];
  inferenceHost.replaceChildren(
    kvRow(t('settings.system.kv.maxCameras'), settings.max_cameras),
    kvRow(t('settings.system.kv.analysisMaxFps'), settings.analysis_max_fps),
    kvRow(t('settings.system.kv.model'), `${model.name || '—'}${modelsInUseText(model)}`),
    kvRow(t('settings.system.kv.classes'), classes.length || '—'),
    el('div', { class: 'nvs-note' }, [t('settings.system.inferenceNote')]),
  );
}

/* -------------------------------------------------- server settings card ---- */

function retentionLabel(key) {
  const localeKey = `settings.system.retention.${key}`;
  const out = t(localeKey);
  return out === localeKey ? key : out;
}

function retentionValue(key, value) {
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'boolean') return value ? t('settings.common.yes') : t('settings.common.no');
  if (key.endsWith('_at') || key.endsWith('_time')) return formatTs(value);
  return String(value);
}

function storageBar(label, bytes, maxBytes) {
  const frac = maxBytes > 0 ? Math.max(0.02, Math.min(1, bytes / maxBytes)) : 0;
  return el('div', { class: 'nvs-usage-row' }, [
    el('span', { class: 'nvs-usage-label' }, [label]),
    el('div', { class: 'nvs-usage-bar', title: humanBytes(bytes) }, [
      el('div', { class: 'nvs-usage-fill', style: `width:${(frac * 100).toFixed(1)}%;` }),
    ]),
    el('span', { class: 'nvs-usage-val mono' }, [humanBytes(bytes)]),
  ]);
}

function renderServerSettings(s) {
  const server = s.server || {};
  const analysis = s.analysis || {};
  const device = analysis.device || {};
  const media = s.media || {};
  const reid = s.reid || {};
  const push = s.metrics_push || {};
  const storage = s.storage || {};
  const paths = s.paths || {};

  const box = el('div', { class: 'nvs-server-settings' });

  box.append(
    groupTitle(t('settings.system.groups.server')),
    kvRow(t('settings.system.server.hostPort'), `${server.host || '—'}${server.port != null ? ` : ${server.port}` : ''}`),
    kvRow(t('settings.system.server.apiTokenSet'), server.api_token_set ? t('settings.common.yes') : t('settings.common.no')),
    kvRow(t('settings.system.server.maxCameras'), server.max_cameras),
    kvRow(t('settings.system.server.logLevel'), server.log_level),
    kvRow(
      t('settings.system.server.privateWebhooks'),
      server.allow_private_webhooks ? t('settings.system.server.allowed') : t('settings.system.server.blocked'),
    ),
    groupTitle(t('settings.system.groups.analysis')),
    kvRow(
      t('settings.system.kv.device'),
      `${device.resolved || '—'}${device.requested && device.requested !== device.resolved
        ? ` (${t('settings.system.deviceRequested', { requested: device.requested })})`
        : ''}`,
    ),
    kvRow(t('settings.system.analysis.model'), analysis.model),
    kvRow(
      t('settings.system.analysis.confidenceImageSize'),
      `${analysis.confidence != null ? analysis.confidence : '—'} / ${analysis.image_size != null ? analysis.image_size : '—'}`,
    ),
    kvRow(
      t('settings.system.analysis.maxFpsWorkers'),
      `${analysis.analysis_max_fps != null ? analysis.analysis_max_fps : '—'} / ${analysis.workers != null ? analysis.workers : '—'}`,
    ),
  );

  /* retention: new shape {mode:"runtime", rules:{...}} or legacy hours */
  if (s.retention && typeof s.retention === 'object') {
    const retention = s.retention;
    box.append(groupTitle(t('settings.system.groups.retention')));
    if (retention.mode) {
      box.append(kvRow(t('settings.system.retention.mode'), String(retention.mode)));
    }
    if (retention.rules && typeof retention.rules === 'object') {
      for (const [key, value] of Object.entries(retention.rules)) {
        box.append(kvRow(retentionLabel(key), retentionValue(key, value)));
      }
      box.append(el('div', { class: 'nvs-note' }, [t('settings.system.retentionRuntime')]));
    } else {
      for (const [key, value] of Object.entries(retention)) {
        if (key === 'mode' || key === 'rules') continue;
        box.append(kvRow(retentionLabel(key), retentionValue(key, value)));
      }
    }
  }

  box.append(
    groupTitle(t('settings.system.groups.media')),
    kvRow(
      t('settings.system.media.jpegQualityClipRing'),
      `${media.jpeg_quality != null ? media.jpeg_quality : '—'} / ${media.clip_ring_seconds != null ? `${media.clip_ring_seconds} s` : '—'}`,
    ),
    kvRow(t('settings.system.media.rtspTransport'), media.rtsp_transport),
    groupTitle(t('settings.system.groups.reid')),
    kvRow(
      t('settings.system.reid.modeMaxTracks'),
      `${reid.mode || '—'} / ${reid.max_tracks != null ? reid.max_tracks : '—'}`,
    ),
    kvRow(t('settings.system.reid.embedder'), reid.embedder),
    kvRow(
      t('settings.system.reid.metricsPushMaxRate'),
      push.max_rate != null ? `${push.max_rate}/s` : '—',
    ),
    groupTitle(t('settings.system.groups.storage')),
  );

  const dirs = [
    ['db_bytes', 'settings.system.storage.db'],
    ['clips_bytes', 'settings.system.storage.clips'],
    ['snapshots_bytes', 'settings.system.storage.snapshots'],
    ['evidence_bytes', 'settings.system.storage.evidence'],
    ['reid_bytes', 'settings.system.storage.reid'],
    ['models_bytes', 'settings.system.storage.models'],
  ];
  const present = dirs.filter(([key]) => storage[key] !== undefined);
  const maxBytes = Math.max(0, ...present.map(([key]) => Number(storage[key]) || 0));
  for (const [key, labelKey] of present) {
    box.append(storageBar(t(labelKey), Number(storage[key]) || 0, maxBytes));
  }
  const free = storage.data_free_bytes != null ? storage.data_free_bytes : storage.free_bytes;
  box.append(kvRow(
    t('settings.system.storage.freeOnDataVolume'),
    free != null ? humanBytes(free) : '—',
  ));

  box.append(
    groupTitle(t('settings.system.groups.paths')),
    kvRow(t('settings.system.paths.dataDir'), paths.data_dir),
    kvRow(t('settings.system.paths.database'), paths.db_path),
    el('div', { class: 'nvs-note' }, [t('settings.system.readonlyNote')]),
  );

  return box;
}

/* ------------------------------------------------------------- about ---- */

function fillAbout(info) {
  if (!aboutHost) return;
  const version = (info && info.version) || (state.system && state.system.version) || '—';
  const openBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('settings.system.openLive')]);
  openBtn.addEventListener('click', () => { window.location.hash = '#/live'; });
  aboutHost.replaceChildren(
    el('div', { class: 'nvs-sub' }, [t('settings.system.aboutText')]),
    kvRow(t('settings.system.kv.version'), version),
    el('div', { class: 'nvs-row-actions' }, [openBtn]),
  );
}

/* --------------------------------------------------------------- load ---- */

async function load() {
  if (!hostEl || destroyed) return;
  const seq = ++loadSeq;
  infoHost.replaceChildren(loadingBlock(3));
  healthHost.replaceChildren(loadingBlock(2));
  inferenceHost.replaceChildren(loadingBlock(1));
  serverHost.replaceChildren(loadingBlock(3));

  const [infoRes, healthRes, settingsRes] = await Promise.allSettled([
    api.get('/system/info'),
    api.get('/system/health'),
    api.get('/system/settings'),
  ]);
  if (destroyed || seq !== loadSeq) return;

  let info = null;
  if (infoRes.status === 'fulfilled') {
    info = infoRes.value || {};
    setState({ system: info });
    fillInfo(info);
  } else {
    infoHost.replaceChildren(errorTextLine(t('settings.system.infoFailed', { error: errText(infoRes.reason) })));
  }
  fillInference(info || state.system || null);
  fillAbout(info || state.system || null);

  if (healthRes.status === 'fulfilled') {
    fillHealth(healthRes.value || {});
  } else {
    healthHost.replaceChildren(errorTextLine(t('settings.system.healthFailed', { error: errText(healthRes.reason) })));
  }

  if (settingsRes.status === 'fulfilled') {
    serverHost.replaceChildren(renderServerSettings(settingsRes.value || {}));
  } else {
    const unavailable = settingsRes.reason && settingsRes.reason.status === 404;
    serverHost.replaceChildren(errorTextLine(
      unavailable
        ? t('settings.system.serverSettingsUnavailable')
        : t('settings.system.serverSettingsFailed', { error: errText(settingsRes.reason) }),
    ));
  }
}

/* --------------------------------------------------------------- page ---- */

function buildRoot() {
  const refreshBtn = el('button', {
    class: 'btn btn-ghost btn-icon',
    type: 'button',
    title: t('settings.system.refreshTitle'),
    'aria-label': t('settings.system.refreshTitle'),
  }, [uiIcon('refresh')]);
  refreshBtn.addEventListener('click', () => load());

  const head = el('div', { class: 'nvs-section-head' }, [
    el('div', {}, [
      el('h2', { class: 'nvs-h2' }, [t('settings.system.heading')]),
      el('div', { class: 'nvs-sub' }, [t('settings.system.subtitle')]),
    ]),
    el('span', { class: 'flex-spacer' }),
    refreshBtn,
  ]);

  infoHost = el('div', {}, [loadingBlock(3)]);
  const infoCard = card(t('settings.system.system'), 'settings');
  infoCard.append(infoHost);

  healthHost = el('div', {}, [loadingBlock(2)]);
  const healthCard = card(t('settings.system.health'), 'activity');
  healthCard.append(healthHost);

  inferenceHost = el('div', {}, [loadingBlock(1)]);
  const inferenceCard = card(t('settings.system.inference'), 'gauge');
  inferenceCard.append(inferenceHost);

  serverHost = el('div', {}, [loadingBlock(3)]);
  const serverCard = el('details', { class: 'panel nvs-collapse nvs-system-server' }, [
    el('summary', {}, [t('settings.system.serverSettings')]),
    el('div', { class: 'nvs-collapse-body' }, [serverHost]),
  ]);

  aboutHost = el('div', {}, []);
  const aboutCard = card(t('settings.system.about'), 'live');
  aboutCard.append(aboutHost);

  return el('div', { class: 'nvs-section nvs-system' }, [
    head,
    el('div', { class: 'nvs-system-grid' }, [
      infoCard,
      healthCard,
      inferenceCard,
      aboutCard,
      el('div', { class: 'nvs-system-full' }, [serverCard]),
    ]),
  ]);
}

export function render(host) {
  ensureSettingsStyles();
  destroyed = false;
  hostEl = host;
  host.replaceChildren(buildRoot());
  load();
}

export function destroy() {
  destroyed = true;
  hostEl = null;
  infoHost = null;
  healthHost = null;
  inferenceHost = null;
  serverHost = null;
  aboutHost = null;
}
