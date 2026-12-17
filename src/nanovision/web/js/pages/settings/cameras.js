/* NanoVision web — Settings › Cameras section.
   Table of cameras with add (ONVIF discovery / RTSP), enable/disable,
   workspace and NVR playback links, and cascade-aware delete. Per-camera
   editing (analysis, stream, ONVIF profile + stages) lives in the camera
   workspace Settings panel. Polls every 5s while the section is mounted. */

import { api } from '../../api.js';
import { el, toast, icon as uiIcon } from '../../ui.js';
import { state, setState } from '../../state.js';
import { openModal } from '../../components/modal.js';
import { createPtzPad, camHasPtz } from '../../components/tile.js';
import { t } from '../../i18n.js';
import {
  ensureSettingsStyles, errText, humanBytes, cameraStatusLabel, statusDotSafe,
  revHeaders, field, textField, passField, emptyState,
  loadingBlock, fmtNumber,
} from './shared.js';

let hostEl = null;
let bodyEl = null;
let pollTimer = null;
let lastJson = '';
let loadInFlight = false;
let destroyed = false;

/* ------------------------------------------------------------- refresh ---- */

async function load({ force = false } = {}) {
  if (!bodyEl || destroyed || loadInFlight) return;
  loadInFlight = true;
  try {
    const res = await api.get('/cameras');
    if (destroyed || !bodyEl) return;
    const items = (res && res.items) || [];
    setState({ cameras: items });
    const json = JSON.stringify(items);
    if (force || json !== lastJson || !bodyEl.querySelector('table')) {
      lastJson = json;
      renderList(items);
    }
  } catch (err) {
    if (!destroyed && bodyEl && !bodyEl.querySelector('table')) renderError(err);
  } finally {
    loadInFlight = false;
  }
}

function renderError(err) {
  bodyEl.replaceChildren(emptyState('warning', t('settings.cameras.loadFailed'), errText(err), (() => {
    const b = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('settings.common.retry')]);
    b.addEventListener('click', () => load({ force: true }));
    return b;
  })()));
}

/* ---------------------------------------------------------------- list ---- */

function renderList(items) {
  if (!bodyEl) return;
  if (!items.length) {
    const addBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.cameras.add')]);
    addBtn.addEventListener('click', openAddModal);
    bodyEl.replaceChildren(emptyState(
      'camera',
      t('settings.cameras.emptyTitle'),
      t('settings.cameras.emptySub'),
      addBtn,
    ));
    return;
  }

  const tbody = el('tbody', {});
  for (const cam of items) tbody.append(renderRow(cam));
  bodyEl.replaceChildren(el('div', { class: 'nvs-table-wrap' }, [
    el('table', { class: 'table nvs-table' }, [
      el('thead', {}, [el('tr', {}, [
        el('th', {}, [t('settings.cameras.col.camera')]),
        el('th', {}, [t('settings.cameras.col.source')]),
        el('th', {}, [t('settings.cameras.col.status')]),
        el('th', {}, [t('settings.cameras.col.analysis')]),
        el('th', {}, [t('settings.cameras.col.location')]),
        el('th', { class: 'nvs-actions-th' }, [t('settings.cameras.col.actions')]),
      ])]),
      tbody,
    ]),
  ]));
}

function renderRow(cam) {
  const status = cam.status || {};
  const enabled = cam.enabled !== false;
  const statusText = enabled ? (status.state || 'offline') : 'disabled';

  const fpsSub = `${Number(status.fps_capture || 0).toFixed(1)} / ${Number(status.fps_inference || 0).toFixed(1)} fps`;
  const analysis = cam.analysis || {};

  let sourceSub = '';
  if (cam.source_kind === 'onvif') {
    sourceSub = cam.onvif_endpoint || t('settings.cameras.onvifDevice');
  } else {
    sourceSub = cam.source_url || '';
  }

  /* enable switch */
  const swInput = el('input', {
    type: 'checkbox',
    title: enabled ? t('settings.cameras.disableTitle') : t('settings.cameras.enableTitle'),
    'aria-label': enabled ? t('settings.cameras.disableTitle') : t('settings.cameras.enableTitle'),
  });
  swInput.checked = enabled;
  swInput.addEventListener('change', async () => {
    try {
      await api.patch(`/cameras/${cam.id}`, { enabled: swInput.checked }, revHeaders(cam));
      toast(swInput.checked
        ? t('settings.cameras.enabledToast', { name: cam.name })
        : t('settings.cameras.disabledToast', { name: cam.name }), 'success');
      await load({ force: true });
    } catch (err) {
      swInput.checked = !swInput.checked;
      toast(errText(err), 'error');
    }
  });
  const sw = el('span', { class: 'nvs-switch' }, [swInput, el('span', { class: 'nvs-switch-ui' })]);

  // Single-camera editing lives in the camera workspace Settings panel (no
  // duplicate edit dialog here); the pencil jumps straight to that panel.
  const editBtn = el('a', {
    class: 'btn btn-icon',
    href: `#/camera/${encodeURIComponent(cam.id)}?panel=settings`,
    title: t('settings.cameras.editTitle'),
    'aria-label': t('settings.cameras.editTitle'),
  }, [uiIcon('pencil')]);

  const workspaceHref = `#/camera/${encodeURIComponent(cam.id)}`;
  const workspaceBtn = el('a', {
    class: 'btn btn-icon',
    href: workspaceHref,
    title: t('settings.cameras.openTitle'),
    'aria-label': t('settings.cameras.openAria', { name: cam.name }),
  }, [uiIcon('camera')]);

  const nvrBtn = el('a', {
    class: 'btn btn-icon',
    href: `${workspaceHref}?mode=nvr`,
    title: t('settings.cameras.nvrTitle'),
    'aria-label': t('settings.cameras.nvrAria', { name: cam.name }),
  }, [uiIcon('play')]);

  const delBtn = el('button', {
    class: 'btn btn-icon',
    type: 'button',
    title: t('settings.cameras.deleteTitle'),
    'aria-label': t('settings.cameras.deleteTitle'),
  }, [uiIcon('trash')]);
  delBtn.addEventListener('click', () => deleteCamera(cam));

  const actionBtns = [sw, editBtn, workspaceBtn, nvrBtn];
  if (camHasPtz(cam)) {
    const ptzBtn = el('button', {
      class: 'btn btn-icon',
      type: 'button',
      title: t('settings.cameras.ptzTitle'),
      'aria-label': t('settings.cameras.ptzTitle'),
    }, [uiIcon('move')]);
    ptzBtn.addEventListener('click', () => openPtzModal(cam));
    actionBtns.push(ptzBtn);
  }
  actionBtns.push(delBtn);

  return el('tr', {}, [
    el('td', {}, [
      el('div', { class: 'nvs-name-cell' }, [
        el('strong', {}, [cam.name]),
        el('span', { class: 'nvs-sub-line' }, [sourceSub]),
      ]),
    ]),
    el('td', {}, [el('span', {
      class: `nvs-kbadge${cam.source_kind === 'onvif' ? ' onvif' : ''}`,
    }, [t(`settings.cameras.kind.${cam.source_kind}`) || cam.source_kind])]),
    el('td', {}, [
      el('div', { class: 'nvs-status-cell' }, [
        statusDotSafe(statusText),
        el('div', { class: 'nvs-name-cell' }, [
          el('span', {}, [cameraStatusLabel(statusText)]),
          el('span', { class: 'nvs-sub-line', title: t('settings.cameras.fpsTitle') }, [fpsSub]),
        ]),
      ]),
    ]),
    el('td', {}, [
      el('div', { class: 'nvs-name-cell' }, [
        el('span', {}, [analysis.mode === 'off' ? t('settings.cameras.analysisOff') : t('settings.cameras.analysisOn')]),
        el('span', { class: 'nvs-sub-line' }, [t('settings.cameras.analysisSub', {
          fps: analysis.target_fps != null ? analysis.target_fps : '—',
          conf: analysis.confidence != null ? Number(analysis.confidence).toFixed(2) : '—',
        })]),
      ]),
    ]),
    el('td', {}, [el('span', { class: 'nvs-sub' }, [cam.location || '—'])]),
    el('td', {}, [
      el('div', { class: 'nvs-actions-cell' }, actionBtns),
    ]),
  ]);
}

/* ------------------------------------------------------- delete dialog ---- */

function renderDeleteImpact(box, usage) {
  const camObj = usage && usage.camera && typeof usage.camera === 'object' ? usage.camera : null;
  const counts = (camObj && camObj.counts) || (usage && usage.counts) || {};
  const bytes = (camObj && camObj.bytes) || (usage && usage.bytes) || {};
  const evidence = Number(bytes.evidence_bytes) || 0;
  const clips = Number(bytes.clips_bytes) || 0;
  const reid = Number(bytes.reid_bytes) || 0;
  const total = Number(bytes.total_bytes) || (evidence + clips + reid);
  const line = (text) => el('div', { class: 'nvs-impact-line' }, [text]);
  box.replaceChildren(
    line(t('settings.cameras.deleteEvents', { n: Number(counts.events) || 0 })),
    line(t('settings.cameras.deleteEventClips', { n: Number(counts.event_clips) || 0 })),
    line(t('settings.cameras.deleteReid', { n: Number(counts.reid_tracks) || 0 })),
    line(t('settings.cameras.deleteMetrics', { n: Number(counts.metrics_rows) || 0 })),
    line(t('settings.cameras.deleteBytes', {
      evidence: humanBytes(evidence),
      clips: humanBytes(clips),
      reid: humanBytes(reid),
      total: humanBytes(total),
    })),
  );
}

function deleteCamera(cam) {
  let busy = false;
  const impactBox = el('div', { class: 'nvs-impact' }, [
    el('div', { class: 'nvs-hint' }, [t('settings.cameras.deleteImpactLoading')]),
  ]);
  const purgeInput = el('input', { type: 'checkbox' });
  purgeInput.checked = true;
  const purgeSw = el('label', { class: 'nvs-check-row' }, [
    el('span', { class: 'nvs-switch' }, [purgeInput, el('span', { class: 'nvs-switch-ui' })]),
    el('span', {}, [t('settings.cameras.deletePurgeLabel')]),
  ]);
  const content = el('div', { class: 'nvs-delete-dialog' }, [
    el('div', { class: 'nvs-confirm-text' }, [t('settings.cameras.deleteDesc')]),
    el('div', { class: 'nvs-impact-title' }, [t('settings.cameras.deleteImpactTitle')]),
    impactBox,
    el('div', { class: 'nvs-purge-box' }, [
      purgeSw,
      el('div', { class: 'nvs-hint' }, [t('settings.cameras.deletePurgeHint')]),
    ]),
  ]);

  openModal({
    title: t('settings.cameras.deleteHeading', { name: cam.name }),
    width: '480px',
    content,
    actions: [
      { label: t('settings.common.cancel'), kind: 'ghost' },
      {
        label: t('settings.cameras.deleteConfirm'),
        kind: 'danger',
        onClick: async (close) => {
          if (busy) return;
          busy = true;
          try {
            const purge = purgeInput.checked ? '1' : '0';
            await api.del(`/cameras/${encodeURIComponent(cam.id)}?purge_data=${purge}`);
            toast(t('settings.cameras.deleteDone', { name: cam.name }), 'success');
            close();
            lastJson = '';
            if (hostEl) await load({ force: true });
          } catch (err) {
            busy = false;
            toast(t('settings.cameras.deleteFailed', { error: errText(err) }), 'error');
          }
        },
      },
    ],
  });

  api.get(`/storage/usage?camera_id=${encodeURIComponent(cam.id)}`).then((usage) => {
    if (!impactBox.isConnected) return;
    renderDeleteImpact(impactBox, usage);
  }).catch((err) => {
    if (!impactBox.isConnected) return;
    impactBox.replaceChildren(el('div', { class: 'nvs-warn-text' }, [
      t('settings.cameras.deleteImpactFailed', { error: errText(err) }),
    ]));
  });
}

/* ----------------------------------------------------------- add modal ---- */

function openAddModal() {
  const content = el('div', { class: 'nvs-add-modal' });
  const tabBody = el('div', { class: 'nvs-tab-body' });
  const modal = openModal({
    title: t('settings.cameras.addTitle'),
    width: '700px',
    content,
    actions: [{ label: t('settings.common.cancel'), kind: 'ghost' }],
  });

  const tabsRow = el('div', { class: 'nvs-tabs' });
  const tabDefs = [
    ['onvif', 'settings.cameras.tab.onvif'],
    ['rtsp', 'settings.cameras.tab.rtsp'],
  ];
  const tabBtns = new Map();
  for (const [key, labelKey] of tabDefs) {
    const b = el('button', { class: 'nvs-tab', type: 'button' }, [t(labelKey)]);
    b.addEventListener('click', () => setTab(key));
    tabBtns.set(key, b);
    tabsRow.append(b);
  }

  function setTab(tab) {
    for (const [key, btn] of tabBtns) btn.classList.toggle('active', key === tab);
    tabBody.replaceChildren(
      tab === 'onvif' ? onvifTab(() => modal.close()) : rtspTab(() => modal.close()),
    );
  }

  content.replaceChildren(tabsRow, tabBody);
  setTab('onvif');
}

async function saveCamera(body, close, errEl) {
  if (!body.name || !body.name.trim()) {
    if (errEl) {
      errEl.textContent = t('settings.cameras.error.nameRequired');
      errEl.style.display = 'block';
    }
    return;
  }
  try {
    await api.post('/cameras', body);
    toast(t('settings.cameras.added', { name: body.name.trim() }), 'success');
    close();
    lastJson = '';
    if (hostEl) await load({ force: true });
  } catch (err) {
    toast(errText(err), 'error');
  }
}

/* ONVIF discovery tab: scan (or enter endpoint manually) -> credentials ->
   probe -> pick + confirm a media profile -> add camera. Nothing is added
   without the user confirming the device, profile and name. */
function onvifTab(close) {
  const box = el('div', {});

  const scanBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.cameras.onvif.scan')]);
  const scanStatus = el('span', { class: 'nvs-sub' }, [t('settings.cameras.onvif.scanHint')]);
  const devBox = el('div', {});

  const endpointInp = textField(t('settings.cameras.field.endpoint'), '', t('settings.cameras.placeholder.endpoint'));
  const userInp = textField(t('settings.cameras.field.username'), '');
  const passInp = passField(t('settings.cameras.field.password'), '');
  const probeBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.cameras.onvif.probe')]);
  const probeBox = el('div', {});
  const credStep = el('div', { class: 'nvs-step' }, [
    el('div', { class: 'nvs-hint' }, [t('settings.cameras.onvif.credHint')]),
    endpointInp.node,
    el('div', { class: 'nvs-form-grid' }, [userInp.node, passInp.node]),
    el('div', { class: 'nvs-range-row' }, [probeBtn]),
  ]);

  const nameInp = textField(t('settings.cameras.field.name'), '', t('settings.cameras.placeholder.name'));
  nameInp.input.addEventListener('input', () => { nameInp.input.dataset.touched = '1'; });
  const locInp = textField(t('settings.cameras.field.location'), '', t('settings.cameras.placeholder.location'));
  const confirmBox = el('div', { class: 'nvs-confirm-box' });
  const saveErr = el('div', { class: 'nvs-error-text' }, [t('settings.cameras.error.nameRequired')]);
  saveErr.style.display = 'none';
  const saveBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.cameras.onvif.add')]);
  saveBtn.disabled = true;
  const saveStep = el('div', { class: 'nvs-step', style: 'display:none;' }, [
    nameInp.node,
    locInp.node,
    confirmBox,
    saveErr,
    el('div', {}, [saveBtn]),
  ]);

  let probe = null;
  let probeCtx = null; // { endpoint, username, password } of the last successful probe
  let selectedProfile = null;
  const resolved = new Map(); // profile token -> { stream_uri, snapshot_uri }
  let resolveSeq = 0;
  let resolving = false;
  let resolveError = '';
  let probeRadioName = `nvsprof${Math.random().toString(36).slice(2)}`;

  function sanitizeUri(uri) {
    if (!uri) return '';
    try {
      const u = new URL(uri);
      return `${u.protocol}//${u.host}${u.pathname || ''}`;
    } catch {
      return String(uri);
    }
  }

  function probeCtxMatches() {
    if (!probeCtx) return false;
    return endpointInp.input.value.trim() === probeCtx.endpoint
      && userInp.input.value === probeCtx.username
      && passInp.input.value === probeCtx.password;
  }

  function resetProbe() {
    resolveSeq += 1;
    probe = null;
    probeCtx = null;
    selectedProfile = null;
    resolved.clear();
    resolving = false;
    resolveError = '';
    probeRadioName = `nvsprof${Math.random().toString(36).slice(2)}`;
    probeBox.replaceChildren();
    saveStep.style.display = 'none';
    confirmBox.replaceChildren();
    saveBtn.disabled = true;
  }

  function updateConfirm() {
    confirmBox.replaceChildren();
    if (!probe) return;
    if (!selectedProfile) {
      confirmBox.append(el('div', { class: 'nvs-hint' }, [t('settings.cameras.onvif.selectProfile')]));
      saveBtn.disabled = true;
      return;
    }
    const p = selectedProfile;
    confirmBox.append(el('div', {}, [
      el('strong', {}, [p.name || p.token || t('settings.cameras.profileActive', { encoder: '—' })]),
      el('span', {}, [` · ${p.encoder || '—'} · ${p.width || '?'}×${p.height || '?'} · ${p.token || '—'}`]),
    ]));
    const entry = resolved.get(p.token);
    if (resolving) {
      confirmBox.append(el('div', { class: 'nvs-hint' }, [t('settings.cameras.onvif.resolving')]));
    } else if (entry && entry.stream_uri) {
      confirmBox.append(el('div', { class: 'nvs-hint' }, [t('settings.cameras.onvif.stream', { uri: sanitizeUri(entry.stream_uri) })]));
      confirmBox.append(el('div', { class: 'nvs-hint' }, [t('settings.cameras.onvif.codecHint')]));
    } else if (resolveError) {
      confirmBox.append(el('div', { class: 'nvs-test-result-line fail' }, [
        t('settings.cameras.onvif.resolveFailed', { error: resolveError }),
      ]));
      const retry = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('settings.common.retry')]);
      retry.addEventListener('click', () => ensureProfileResolved(p));
      confirmBox.append(retry);
    } else {
      const resolveBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('settings.cameras.onvif.resolveStream')]);
      resolveBtn.addEventListener('click', () => ensureProfileResolved(p));
      confirmBox.append(resolveBtn);
    }
    const ctxOk = probeCtxMatches();
    if (!ctxOk) {
      confirmBox.append(el('div', { class: 'nvs-test-result-line fail' }, [t('settings.cameras.onvif.ctxChanged')]));
    }
    saveBtn.disabled = !(entry && entry.stream_uri && ctxOk);
  }

  async function ensureProfileResolved(p) {
    if (!p || !p.token) return;
    const existing = resolved.get(p.token);
    if (existing && existing.stream_uri) {
      updateConfirm();
      return;
    }
    const seq = ++resolveSeq;
    resolving = true;
    resolveError = '';
    updateConfirm();
    try {
      if (!probeCtx) throw new Error(t('settings.cameras.onvif.probeFirst'));
      const res = await api.post('/onvif/probe', {
        endpoint: probeCtx.endpoint,
        username: probeCtx.username,
        password: probeCtx.password,
        profile_token: p.token,
      });
      if (seq !== resolveSeq) return;
      resolving = false;
      if (!res || !res.ok) throw new Error((res && res.error) || t('settings.cameras.onvif.probeFailedShort'));
      if (!res.stream_uri) throw new Error(t('settings.cameras.onvif.noStreamUri'));
      resolved.set(p.token, { stream_uri: res.stream_uri, snapshot_uri: res.snapshot_uri || null });
    } catch (err) {
      if (seq !== resolveSeq) return;
      resolving = false;
      resolveError = errText(err);
    }
    updateConfirm();
  }

  function selectProfile(p) {
    selectedProfile = p;
    resolveError = '';
    resolveSeq += 1;
    resolving = false;
    if (!nameInp.input.dataset.touched) {
      const model = (probe && probe.device_info && probe.device_info.model) || 'ONVIF';
      nameInp.input.value = `${model}${p.name ? ` · ${p.name}` : ''}`.trim().slice(0, 60);
    }
    updateConfirm();
    ensureProfileResolved(p);
  }

  [endpointInp.input, userInp.input, passInp.input].forEach((inp) => {
    inp.addEventListener('input', () => updateConfirm());
  });

  scanBtn.addEventListener('click', async () => {
    scanBtn.disabled = true;
    scanBtn.textContent = t('settings.cameras.onvif.scanning');
    devBox.replaceChildren();
    resetProbe();
    try {
      const res = await api.post('/onvif/discover', { timeout: 4 });
      if (!box.isConnected) return;
      const devices = (res && res.items) || [];
      renderDevices(devices);
    } catch (err) {
      if (box.isConnected) {
        devBox.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
          t('settings.cameras.onvif.scanFailed', { error: errText(err) }),
        ]));
      }
    } finally {
      scanBtn.disabled = false;
      scanBtn.textContent = t('settings.cameras.onvif.scan');
    }
  });

  function renderDevices(devices) {
    if (!devices.length) {
      devBox.replaceChildren(el('div', { class: 'nvs-hint' }, [t('settings.cameras.onvif.noDevices')]));
      return;
    }
    const list = el('div', { class: 'nvs-device-list' });
    devices.forEach((d, i) => {
      const radio = el('input', { type: 'radio', name: `nvsdev${probeRadioName}` });
      const main = el('div', { class: 'nvs-radio-main' }, [
        el('span', {}, [d.model || d.manufacturer || t('settings.cameras.onvif.deviceAlt')]),
        el('span', { class: 'nvs-radio-sub' }, [d.endpoint || d.address || t('settings.cameras.onvif.unknownAddress')]),
      ]);
      if (d.scopes) main.append(el('span', { class: 'nvs-radio-sub' }, [String(d.scopes).slice(0, 90)]));
      const row = el('label', { class: 'nvs-radio-row' }, [radio, main]);
      radio.addEventListener('change', () => {
        row.classList.add('checked');
        for (const r of list.children) if (r !== row) r.classList.remove('checked');
        resetProbe();
        endpointInp.input.value = d.endpoint || `http://${d.address || ''}/onvif/device_service`;
        endpointInp.input.focus();
      });
      if (i === 0) { radio.checked = true; row.classList.add('checked'); }
      list.append(row);
    });
    devBox.replaceChildren(list);
    if (devices[0]) {
      endpointInp.input.value = devices[0].endpoint || `http://${devices[0].address || ''}/onvif/device_service`;
    }
  }

  probeBtn.addEventListener('click', async () => {
    const endpoint = endpointInp.input.value.trim();
    if (!endpoint) {
      probeBox.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [t('settings.cameras.onvif.endpointRequired')]));
      return;
    }
    resetProbe();
    probeBtn.disabled = true;
    probeBtn.textContent = t('settings.cameras.onvif.probing');
    probeBox.replaceChildren(el('span', { class: 'nvs-spin' }));
    try {
      const res = await api.post('/onvif/probe', {
        endpoint,
        username: userInp.input.value,
        password: passInp.input.value,
      });
      if (!box.isConnected) return;
      if (!res || !res.ok) {
        probeBox.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
          t('settings.cameras.onvif.probeFailed', { error: (res && res.error) || t('settings.cameras.onvif.unknownError') }),
        ]));
        return;
      }
      probe = res;
      probeCtx = { endpoint, username: userInp.input.value, password: passInp.input.value };
      if (res.profile_token && res.stream_uri) {
        resolved.set(res.profile_token, { stream_uri: res.stream_uri, snapshot_uri: res.snapshot_uri || null });
      }
      renderProbe(res);
    } catch (err) {
      probe = null;
      if (box.isConnected) {
        probeBox.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
          t('settings.cameras.onvif.probeFailed', { error: errText(err) }),
        ]));
      }
    } finally {
      probeBtn.disabled = false;
      probeBtn.textContent = t('settings.cameras.onvif.probe');
    }
  });

  function renderProbe(res) {
    const info = res.device_info || {};
    const infoBits = [
      `${info.manufacturer || t('settings.cameras.onvif.unknownManufacturer')} ${info.model || ''}`.trim(),
      info.firmware_version ? t('settings.cameras.onvif.firmware', { version: info.firmware_version }) : '',
    ].filter(Boolean).join(' · ');
    const infoBox = el('div', { class: 'nvs-test-result-line ok' }, [
      infoBits,
      res.ptz ? el('span', { class: 'nvs-kbadge onvif' }, ['PTZ']) : null,
    ].filter(Boolean));

    const profList = el('div', { class: 'nvs-device-list' });
    const profiles = res.profiles || [];
    profiles.forEach((p, i) => {
      const radio = el('input', { type: 'radio', name: probeRadioName });
      radio.value = p.token || `profile-${i}`;
      const main = el('div', { class: 'nvs-radio-main' }, [
        el('span', {}, [p.name || p.token || t('settings.cameras.onvif.profileFallback', { n: i + 1 })]),
        el('span', { class: 'nvs-radio-sub' }, [`${p.width || '?'}×${p.height || '?'} · ${p.encoder || '—'} · ${p.token || '—'}`]),
      ]);
      const row = el('label', { class: 'nvs-radio-row' }, [radio, main]);
      radio.addEventListener('change', () => {
        row.classList.add('checked');
        for (const r of profList.children) if (r !== row) r.classList.remove('checked');
        selectProfile(p);
      });
      profList.append(row);
    });

    probeBox.replaceChildren(
      infoBox,
      el('div', { class: 'nvs-label', style: 'margin-top:10px;' }, [t('settings.cameras.onvif.profiles')]),
      profiles.length ? profList : el('div', { class: 'nvs-hint' }, [t('settings.cameras.onvif.noProfiles')]),
    );
    saveStep.style.display = '';
    updateConfirm();
  }

  saveBtn.addEventListener('click', () => {
    if (!probe || !selectedProfile || !probeCtx) return;
    const entry = resolved.get(selectedProfile.token);
    if (!entry || !entry.stream_uri) return;
    if (!probeCtxMatches()) {
      updateConfirm();
      return;
    }
    const deviceInfo = { ...(probe.device_info || {}), profiles: probe.profiles || [] };
    saveCamera({
      name: nameInp.input.value.trim(),
      source_kind: 'onvif',
      location: locInp.input.value.trim(),
      onvif: {
        endpoint: probeCtx.endpoint,
        username: probeCtx.username,
        password: probeCtx.password,
        profile_token: selectedProfile.token,
        stream_uri: entry.stream_uri,
        snapshot_uri: entry.snapshot_uri || null,
        ptz: !!probe.ptz,
        device_info: deviceInfo,
      },
    }, close, saveErr);
  });

  box.append(
    el('div', { class: 'nvs-range-row' }, [scanBtn, scanStatus]),
    devBox,
    credStep,
    probeBox,
    saveStep,
  );
  return box;
}

function formatProbeDetail(detail) {
  if (!detail || typeof detail !== 'object') return '';
  const bits = [];
  if (detail.codec) bits.push(detail.codec);
  if (detail.width && detail.height) bits.push(`${detail.width}×${detail.height}`);
  if (detail.fps) bits.push(`${fmtNumber(detail.fps, 2)} fps`);
  return bits.join(' · ');
}

/* RTSP tab: enter the stream URL, test it (codec · resolution · fps), add. */
function rtspTab(close) {
  const box = el('div', {});
  const nameInp = textField(t('settings.cameras.field.name'), '', t('settings.cameras.placeholder.rtspName'));
  const urlInp = textField(t('settings.cameras.field.streamUrl'), '', t('settings.cameras.placeholder.streamUrl'));
  const locInp = textField(t('settings.cameras.field.location'), '', t('settings.cameras.placeholder.location'));
  const testBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('settings.cameras.testConnection')]);
  const testOut = el('div', {});
  const saveErr = el('div', { class: 'nvs-error-text' }, [t('settings.cameras.error.nameAndSource')]);
  saveErr.style.display = 'none';
  const saveBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.cameras.onvif.add')]);

  testBtn.addEventListener('click', async () => {
    const url = urlInp.input.value.trim();
    if (!url) {
      testOut.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [t('settings.cameras.error.sourceRequired')]));
      return;
    }
    testBtn.disabled = true;
    testBtn.textContent = t('settings.cameras.testing');
    testOut.replaceChildren(el('span', { class: 'nvs-spin' }));
    try {
      const res = await api.post('/cameras/test', { source_kind: 'rtsp', source_url: url });
      if (!box.isConnected) return;
      if (res && res.ok) {
        const detail = formatProbeDetail(res.detail);
        testOut.replaceChildren(el('div', { class: 'nvs-test-result-line ok' }, [
          detail ? t('settings.cameras.sourceOkDetail', { detail }) : t('settings.cameras.sourceOk'),
        ]));
      } else {
        const msg = (res && res.error && (res.error.message || res.error.code)) || t('settings.cameras.testSourceDidNotOpen');
        testOut.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
          t('settings.cameras.testFailed', { error: msg }),
        ]));
      }
    } catch (err) {
      if (box.isConnected) {
        testOut.replaceChildren(el('div', { class: 'nvs-test-result-line fail' }, [
          t('settings.cameras.testFailed', { error: errText(err) }),
        ]));
      }
    } finally {
      testBtn.disabled = false;
      testBtn.textContent = t('settings.cameras.testConnection');
    }
  });

  saveBtn.addEventListener('click', () => {
    const url = urlInp.input.value.trim();
    if (!nameInp.input.value.trim() || !url) {
      saveErr.textContent = !nameInp.input.value.trim()
        ? t('settings.cameras.error.nameRequired')
        : t('settings.cameras.error.sourceRequired');
      saveErr.style.display = 'block';
      return;
    }
    saveErr.style.display = 'none';
    saveCamera({
      name: nameInp.input.value.trim(),
      source_kind: 'rtsp',
      source_url: url,
      location: locInp.input.value.trim(),
    }, close, saveErr);
  });

  box.append(
    el('div', { class: 'nvs-hint' }, [t('settings.cameras.rtspHint')]),
    el('div', { class: 'nvs-form-grid' }, [
      nameInp.node,
      locInp.node,
      el('div', { class: 'nvs-field nvs-field-full' }, [urlInp.node]),
    ]),
    el('div', { class: 'nvs-range-row' }, [testBtn, saveBtn]),
    saveErr,
    testOut,
  );
  return box;
}

/* ---------------------------------------------------------- ptz modal ---- */

function openPtzModal(cam) {
  const pad = createPtzPad(cam);
  openModal({
    title: t('settings.cameras.ptzTitleModal', { name: cam.name }),
    width: '300px',
    content: el('div', { class: 'nvs-ptz-modal' }, [
      pad.root,
      el('div', { class: 'nvs-hint' }, [t('settings.cameras.ptzHint')]),
    ]),
    actions: [{ label: t('settings.common.close'), kind: 'ghost' }],
    onClose: () => pad.destroy(), // stops any in-flight hold pulses
  });
}

/* --------------------------------------------------------------- page ---- */

function buildSectionHead() {
  const refreshBtn = el('button', {
    class: 'btn btn-ghost btn-icon',
    type: 'button',
    title: t('settings.cameras.refreshTitle'),
    'aria-label': t('settings.cameras.refreshTitle'),
  }, [uiIcon('refresh')]);
  refreshBtn.addEventListener('click', () => load({ force: true }));

  const addBtn = el('button', { class: 'btn btn-primary', type: 'button', title: t('settings.cameras.addTitle') }, [
    uiIcon('plus'),
    el('span', {}, [t('settings.cameras.add')]),
  ]);
  addBtn.addEventListener('click', openAddModal);

  return el('div', { class: 'nvs-section-head' }, [
    el('div', {}, [
      el('h2', { class: 'nvs-h2' }, [t('settings.cameras.heading')]),
      el('div', { class: 'nvs-sub' }, [t('settings.cameras.subtitle')]),
    ]),
    el('span', { class: 'flex-spacer' }),
    refreshBtn,
    addBtn,
  ]);
}

/** Consume `?tab=cameras&add=1` once and open the Add camera dialog. */
function consumeAddParam(params) {
  if (!params || typeof params.get !== 'function' || params.get('add') !== '1') return;
  try {
    const next = new URLSearchParams(params.toString());
    next.delete('add');
    const qs = next.toString();
    history.replaceState(null, '', `${location.pathname}${location.search}#/settings${qs ? `?${qs}` : ''}`);
  } catch {
    /* leave the hash as-is */
  }
  openAddModal();
}

export function render(host, params = null) {
  ensureSettingsStyles();
  destroyed = false;
  hostEl = host;
  lastJson = '';

  bodyEl = el('div', {}, [loadingBlock(5)]);
  host.replaceChildren(el('div', { class: 'nvs-section nvs-cameras' }, [buildSectionHead(), bodyEl]));

  load({ force: true });
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(() => load(), 5000);
  consumeAddParam(params);
}

export function onParams(params) {
  consumeAddParam(params);
}

export function destroy() {
  destroyed = true;
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  hostEl = null;
  bodyEl = null;
  lastJson = '';
}
