// Camera workspace — Settings panel: camera general fields, source URL /
// ONVIF profile re-probe, analysis + multi-stage editor, NVR playback source
// (GET/PUT /cameras/{id}/nvr, POST /nvr/probe), per-camera data cleanup
// (preview GET /storage/usage?camera_id= -> POST /storage/cleanup all) and
// camera deletion with purge_data cascade.

import { t } from '../i18n.js';
import { el, icon, toast, fmtNum } from '../ui.js';
import { api, mediaUrl } from '../api.js';
import { camHasPtz } from './tile.js';
import { modalConfirm } from './cameraDialogs.js';
import {
  apiErrorText, revHeaders, upsertCameraState, removeCameraState, fmtBytes, vendorLabel,
} from './cameraShared.js';

const STAGE_MAX = 3;
const VENDORS = ['auto', 'generic', 'hikvision', 'dahua', 'axis', 'uniview'];
const TRANSPORTS = ['tcp', 'udp'];

/**
 * @param {object} ctx { cameraId, getCamera(), onCameraUpdated(cam) }
 * @returns {{ root, focusNvr(), setCamera(cam), destroy() }}
 */
export function createSettingsPanel(ctx) {
  const cameraId = ctx.cameraId;
  let cam = typeof ctx.getCamera === 'function' ? ctx.getCamera() : ctx.camera;
  if (!cam) cam = { id: cameraId, name: cameraId, analysis: {}, source_kind: '' };
  let destroyed = false;

  /* ---- form refs ---- */
  let enabledInput = null;
  let nameInput = null;
  let locInput = null;
  let sourceUrlInput = null;
  let profileSel = null;
  let probeBtn = null;
  let probeInfo = null;
  let modeSel = null;
  let fpsInput = null;
  let fpsVal = null;
  let decodeSel = null;
  let confInput = null;
  let confVal = null;
  let modelCtl = null;
  let stagesCtl = null;
  let saveBtn = null;

  /* ---- ONVIF state ---- */
  let onvifProfiles = [];
  let activeToken = null;
  let activeEncoder = '';

  /* ---- NVR state ---- */
  const root = el('div', { class: 'cam-settings' });
  let nvrSection = null;
  let nvrBody = null;
  let nvrConfig = null;
  let nvrProbeResult = null;
  let nvrLoading = true;
  let nvrError = null;
  let nvrSeq = 0;
  let nvrRefs = null;

  /* ---- helpers ---- */

  function field(labelText, control, hint) {
    const wrap = el('div', { class: 'nvx-field' }, [
      el('label', { class: 'nvx-label' }, [labelText]),
      control,
    ]);
    if (hint) wrap.append(el('div', { class: 'nvx-hint' }, [hint]));
    return wrap;
  }

  function selectControl(options, value) {
    const sel = el('select', { class: 'input' });
    for (const opt of options) sel.append(el('option', { value: String(opt[0]) }, [opt[1]]));
    sel.value = String(value);
    return sel;
  }

  function textControl(value, placeholder, type = 'text') {
    const inp = el('input', {
      class: 'input',
      type,
      placeholder: placeholder || '',
      autocomplete: type === 'password' ? 'off' : undefined,
    });
    inp.value = value === null || value === undefined ? '' : String(value);
    return inp;
  }

  function rangeControl(min, max, step, value, format) {
    const input = el('input', { class: 'input', type: 'range', min: String(min), max: String(max), step: String(step) });
    input.value = String(value);
    const val = el('span', { class: 'nvx-range-val' }, [format(Number(value))]);
    input.addEventListener('input', () => {
      val.textContent = format(parseFloat(input.value));
    });
    return { node: el('div', { class: 'nvx-range-row' }, [input, val]), input, val };
  }

  function sourceKindLabel(kind) {
    if (!kind) return '—';
    const key = `camera.settings.sourceKind.${kind}`;
    const tr = t(key);
    return tr === key ? String(kind).toUpperCase() : tr;
  }

  function deviceInfoText(info) {
    if (!info || typeof info !== 'object') return '';
    const bits = [];
    const manu = info.manufacturer || info.manufacturer_name || '';
    const model = info.model || '';
    const name = [manu, model].filter(Boolean).join(' ');
    if (name) bits.push(name);
    if (info.firmware_version) bits.push(t('camera.nvr.firmware', { version: info.firmware_version }));
    if (info.serial_number) bits.push(t('camera.nvr.serial', { serial: info.serial_number }));
    if (info.hardware_id) bits.push(`hw ${info.hardware_id}`);
    if (!bits.length) {
      const keys = Object.keys(info).filter((k) => info[k] !== null && info[k] !== '' && typeof info[k] !== 'object');
      if (keys.length) bits.push(keys.slice(0, 4).map((k) => `${k}: ${info[k]}`).join(' · '));
    }
    return bits.join(' · ');
  }

  function stringifyBrief(v, max = 240) {
    if (v === null || v === undefined) return '';
    if (typeof v === 'string') return v.length > max ? `${v.slice(0, max)}…` : v;
    try {
      const s = JSON.stringify(v);
      return s.length > max ? `${s.slice(0, max)}…` : s;
    } catch {
      return String(v);
    }
  }

  function kvRow(k, v) {
    return el('div', { class: 'nvx-kv' }, [
      el('span', { class: 'nvx-k' }, [k]),
      el('span', { class: 'nvx-v' }, [v === null || v === undefined || v === '' ? '—' : String(v)]),
    ]);
  }

  function section(title, iconName, children, extraClass = '') {
    return el('div', { class: `panel cam-settings-section ${extraClass}`.trim() }, [
      el('div', { class: 'nvx-card-head' }, [icon(iconName, 15), el('span', {}, [title])]),
      ...children,
    ]);
  }

  /* ---- model + stages editors ---- */

  function modelField(a) {
    const sel = el('select', { class: 'input', 'aria-label': t('camera.settings.model') });
    const options = [
      ['', t('camera.settings.modelServerDefault')],
      ['yolo11n.pt', t('camera.settings.modelYolo')],
      ['__custom__', t('camera.settings.modelCustom')],
    ];
    for (const [v, label] of options) sel.append(el('option', { value: v }, [label]));
    const current = a.model || '';
    const isCustom = current && current !== 'yolo11n.pt';
    sel.value = isCustom ? '__custom__' : current;

    const inp = el('input', {
      class: 'input',
      type: 'text',
      placeholder: t('camera.settings.modelPathPlaceholder'),
      'aria-label': t('camera.settings.modelPathLabel'),
    });
    inp.value = isCustom ? current : '';
    const customWrap = el('div', { class: 'nvx-field' }, [
      inp,
      el('div', { class: 'nvx-hint' }, [t('camera.settings.modelPathHint')]),
    ]);
    customWrap.style.display = isCustom ? '' : 'none';
    sel.addEventListener('change', () => {
      customWrap.style.display = sel.value === '__custom__' ? '' : 'none';
      if (sel.value === '__custom__') inp.focus();
    });
    return {
      node: el('div', { class: 'nvx-field' }, [
        el('label', { class: 'nvx-label' }, [t('camera.settings.model')]),
        sel,
        customWrap,
      ]),
      value() {
        if (sel.value === '__custom__') {
          const path = inp.value.trim();
          return path || current || null;
        }
        return sel.value === '' ? null : sel.value;
      },
    };
  }

  function stagesEditor(a) {
    const stages = (Array.isArray(a.stages) ? a.stages : []).map((s) => ({ ...s, classes: Array.isArray(s.classes) ? s.classes.slice() : [] }));
    const list = el('div', { class: 'stages-list' });
    const errBox = el('div', { class: 'nvx-error-text' });
    errBox.style.display = 'none';

    function miniInput(label, value, placeholder) {
      const inp = el('input', { class: 'input input-sm', type: 'text', placeholder: placeholder || '' });
      inp.value = value === null || value === undefined ? '' : String(value);
      return { node: field(label, inp), input: inp };
    }

    function iconBtn(name, title, onClick) {
      const b = el('button', { class: 'btn btn-icon btn-ghost', type: 'button', title, 'aria-label': title }, [icon(name, 13)]);
      b.addEventListener('click', onClick);
      return b;
    }

    function render() {
      list.replaceChildren();
      if (!stages.length) {
        list.append(el('div', { class: 'nvx-hint' }, [t('camera.settings.noStages')]));
      }
      stages.forEach((stage, idx) => {
        const nameInp = miniInput(t('camera.settings.stageName'), stage.name);
        nameInp.input.addEventListener('change', () => { stage.name = nameInp.input.value; });
        const modelInp = miniInput(t('camera.settings.stageModel'), stage.model, t('camera.settings.stageModelPlaceholder'));
        modelInp.input.addEventListener('change', () => { stage.model = modelInp.input.value; });

        const cropClass = String(stage.input || '').startsWith('crop:') ? stage.input.slice(5) : '';
        const kindSel = el('select', { class: 'input input-sm', 'aria-label': t('camera.settings.stageInput'), title: t('camera.settings.stageInput') }, [
          el('option', { value: 'full_frame' }, [t('camera.settings.stageInputFullFrame')]),
          el('option', { value: '__crop__' }, [t('camera.settings.stageInputCrop')]),
        ]);
        kindSel.value = cropClass ? '__crop__' : 'full_frame';
        const cropInp = miniInput(t('camera.settings.cropClass'), cropClass, t('camera.settings.cropClassPlaceholder'));
        const cropWrap = el('div', { class: 'nvx-field' }, [cropInp.node]);
        cropWrap.style.display = cropClass ? '' : 'none';
        kindSel.addEventListener('change', () => {
          cropWrap.style.display = kindSel.value === '__crop__' ? '' : 'none';
          stage.input = kindSel.value === '__crop__' ? `crop:${cropInp.input.value.trim()}` : 'full_frame';
        });
        cropInp.input.addEventListener('change', () => {
          if (kindSel.value === '__crop__') stage.input = `crop:${cropInp.input.value.trim()}`;
        });

        const classesInp = miniInput(t('camera.settings.classes'), (stage.classes || []).join(', '), t('camera.settings.classesPlaceholder'));
        classesInp.input.addEventListener('change', () => {
          stage.classes = classesInp.input.value.split(',').map((c) => c.trim()).filter(Boolean);
        });
        const confInp = miniInput(t('camera.settings.confidence'), stage.confidence != null ? stage.confidence : 0.4);
        confInp.input.type = 'number';
        confInp.input.step = '0.05';
        confInp.input.min = '0.05';
        confInp.input.max = '0.99';
        confInp.input.addEventListener('change', () => { stage.confidence = parseFloat(confInp.input.value); });
        const sizeInp = miniInput(t('camera.settings.imageSize'), stage.image_size != null ? stage.image_size : 224);
        sizeInp.input.type = 'number';
        sizeInp.input.min = '32';
        sizeInp.input.max = '1024';
        sizeInp.input.addEventListener('change', () => { stage.image_size = parseInt(sizeInp.input.value, 10); });
        const msInp = miniInput(t('camera.settings.runEvery'), stage.run_every_ms != null ? stage.run_every_ms : 500);
        msInp.input.type = 'number';
        msInp.input.min = '50';
        msInp.input.step = '50';
        msInp.input.addEventListener('change', () => { stage.run_every_ms = parseInt(msInp.input.value, 10); });

        const upBtn = iconBtn('arrow-up', t('camera.settings.moveStageUp'), () => {
          if (idx === 0) return;
          [stages[idx - 1], stages[idx]] = [stages[idx], stages[idx - 1]];
          render();
        });
        const downBtn = iconBtn('arrow-down', t('camera.settings.moveStageDown'), () => {
          if (idx >= stages.length - 1) return;
          [stages[idx + 1], stages[idx]] = [stages[idx], stages[idx + 1]];
          render();
        });
        const rmBtn = iconBtn('trash', t('camera.settings.removeStage'), () => {
          stages.splice(idx, 1);
          render();
        });

        list.append(el('div', { class: 'stages-row' }, [
          el('div', { class: 'stages-row-head' }, [
            el('span', { class: 'nvx-kbadge' }, [t('camera.settings.stageNumber', { n: idx + 1 })]),
            el('span', { class: 'flex-spacer' }),
            upBtn,
            downBtn,
            rmBtn,
          ]),
          el('div', { class: 'nvx-form-grid' }, [nameInp.node, modelInp.node]),
          el('div', { class: 'nvx-form-grid' }, [
            el('div', { class: 'nvx-field' }, [el('label', { class: 'nvx-label' }, [t('camera.settings.stageInput')]), kindSel]),
            cropWrap,
          ]),
          el('div', { class: 'nvx-form-grid' }, [classesInp.node, confInp.node, sizeInp.node, msInp.node]),
        ]));
      });
    }

    function validate() {
      const issues = [];
      if (stages.length > STAGE_MAX) {
        issues.push(t('camera.settings.stageIssue.maxStages', { max: STAGE_MAX, got: stages.length }));
      }
      const names = new Set();
      stages.forEach((s, i) => {
        const where = `stages[${i}]`;
        const name = String(s.name || '').trim();
        if (!name) issues.push(t('camera.settings.stageIssue.nameRequired', { where }));
        else if (name.length > 40) issues.push(t('camera.settings.stageIssue.nameTooLong', { where, max: 40 }));
        else if (names.has(name)) issues.push(t('camera.settings.stageIssue.nameDuplicate', { where, name }));
        names.add(name);
        if (!String(s.model || '').trim()) issues.push(t('camera.settings.stageIssue.modelRequired', { where, name }));
        const input = String(s.input || '');
        if (input !== 'full_frame' && !(input.startsWith('crop:') && input.slice(5).trim())) {
          issues.push(t('camera.settings.stageIssue.inputInvalid', { where, name }));
        }
        if (!Array.isArray(s.classes) || !s.classes.length) {
          issues.push(t('camera.settings.stageIssue.classesRequired', { where, name }));
        }
        const conf = Number(s.confidence);
        if (!Number.isFinite(conf) || conf < 0.05 || conf > 0.99) {
          issues.push(t('camera.settings.stageIssue.confidence', { where, name }));
        }
        const size = Number(s.image_size);
        if (!Number.isFinite(size) || size < 32 || size > 1024 || !Number.isInteger(size)) {
          issues.push(t('camera.settings.stageIssue.imageSize', { where, name }));
        }
        const ms = Number(s.run_every_ms);
        if (!Number.isFinite(ms) || ms < 50) {
          issues.push(t('camera.settings.stageIssue.runEvery', { where, name }));
        }
      });
      return issues;
    }

    render();

    const addBtn = el('button', { class: 'btn btn-sm', type: 'button' }, [icon('plus', 13), el('span', {}, [t('camera.settings.addStage')])]);
    addBtn.addEventListener('click', () => {
      if (stages.length >= STAGE_MAX) {
        errBox.textContent = t('camera.settings.stageIssue.maxStages', { max: STAGE_MAX, got: stages.length });
        errBox.style.display = 'block';
        return;
      }
      stages.push({
        name: `stage${stages.length + 1}`,
        model: 'yolo11n.pt',
        input: 'full_frame',
        classes: [],
        confidence: 0.4,
        image_size: 224,
        run_every_ms: 500,
      });
      errBox.style.display = 'none';
      render();
    });

    return {
      node: el('div', { class: 'nvx-field cam-stages-field' }, [
        el('div', { class: 'nvx-label' }, [t('camera.settings.stagesTitle')]),
        list,
        errBox,
        addBtn,
        el('div', { class: 'nvx-hint' }, [t('camera.settings.stagesHint')]),
      ]),
      value() {
        const issues = validate();
        if (issues.length) {
          errBox.textContent = issues[0];
          errBox.style.display = 'block';
          errBox.title = issues.join('\n');
          return { error: issues };
        }
        errBox.style.display = 'none';
        return {
          stages: stages.map((s) => ({
            name: String(s.name || '').trim(),
            model: String(s.model || '').trim(),
            input: String(s.input || 'full_frame'),
            classes: Array.isArray(s.classes) ? s.classes : [],
            confidence: Number(s.confidence),
            image_size: Number(s.image_size),
            run_every_ms: Number(s.run_every_ms),
          })),
        };
      },
    };
  }

  /* ---- ONVIF controls ---- */

  function renderProfileOptions() {
    if (!profileSel) return;
    profileSel.replaceChildren();
    if (!onvifProfiles.length) {
      profileSel.append(el('option', { value: '' }, [t('camera.settings.noProfiles')]));
      profileSel.disabled = true;
      return;
    }
    profileSel.disabled = false;
    for (const p of onvifProfiles) {
      profileSel.append(el('option', { value: p.token }, [
        `${p.name || p.token} — ${p.encoder || t('camera.settings.profileVideo')} ${p.width || '?'}×${p.height || '?'}`,
      ]));
    }
    const tokens = onvifProfiles.map((p) => p.token);
    if (activeToken && tokens.includes(activeToken)) profileSel.value = activeToken;
  }

  function fillProbeInfo() {
    if (!probeInfo) return;
    const bits = [
      t('camera.settings.endpointLine', { endpoint: cam.onvif_endpoint || '—' }),
      t('camera.settings.ptzLine', { ptz: camHasPtz(cam) ? t('camera.common.yes') : t('camera.common.no') }),
    ];
    if (activeEncoder) bits.push(t('camera.settings.profileLine', { profile: activeEncoder }));
    probeInfo.textContent = bits.join(' · ');
  }

  async function loadOnvifProfiles() {
    if (cam.source_kind !== 'onvif' || cam.has_onvif === false) return;
    try {
      const res = await api.get(`/cameras/${encodeURIComponent(cameraId)}/onvif/profiles`);
      if (destroyed) return;
      onvifProfiles = Array.isArray(res && res.items) ? res.items : [];
      activeToken = (res && res.profile_token) || activeToken;
      activeEncoder = (res && res.encoder) || '';
    } catch {
      if (destroyed) return;
      onvifProfiles = [];
    }
    renderProfileOptions();
    fillProbeInfo();
  }

  async function reprobeOnvif() {
    if (!probeBtn || destroyed) return;
    probeBtn.disabled = true;
    const original = probeBtn.textContent;
    probeBtn.textContent = t('camera.settings.reprobing');
    try {
      const chosen = profileSel && profileSel.value ? profileSel.value : null;
      const body = chosen ? { profile_token: chosen } : {};
      const updated = await api.post(`/cameras/${encodeURIComponent(cameraId)}/probe`, body);
      if (destroyed) return;
      if (updated && updated.id) {
        cam = updated;
        upsertCameraState(updated);
        if (typeof ctx.onCameraUpdated === 'function') ctx.onCameraUpdated(updated);
      }
      await loadOnvifProfiles();
      const img = previewImgEl;
      if (img) img.src = mediaUrl(`/cameras/${encodeURIComponent(cameraId)}/snapshot.jpg`, { overlay: '0', _: Date.now() });
      const profileLabel = activeEncoder ? t('camera.settings.profileLabel', { profile: activeEncoder }) : t('camera.settings.defaultProfile');
      toast(t('camera.settings.reprobeDone', { profile: profileLabel }), 'success', 3500);
    } catch (err) {
      if (!destroyed) toast(t('camera.settings.reprobeFailed', { message: apiErrorText(err) }), 'error', 5000);
    } finally {
      if (!destroyed && probeBtn) {
        probeBtn.disabled = false;
        probeBtn.textContent = original || t('camera.settings.reprobe');
      }
    }
  }

  let previewImgEl = null;

  function previewImg() {
    const wrap = el('div', { class: 'nvx-evidence-wrap cam-settings-preview' });
    const img = el('img', { class: 'nvx-evidence', alt: t('camera.settings.snapshotAlt') });
    img.style.display = 'none';
    img.addEventListener('load', () => { img.style.display = 'block'; });
    img.addEventListener('error', () => { wrap.replaceChildren(); });
    img.src = mediaUrl(`/cameras/${encodeURIComponent(cameraId)}/snapshot.jpg`, { overlay: '0', _: Date.now() });
    previewImgEl = img;
    wrap.append(img);
    return wrap;
  }

  /* ---- camera form ---- */

  function buildCameraForm() {
    const a = cam.analysis || {};
    const s = cam.stream || {};
    void s;

    /* general */
    enabledInput = el('input', { type: 'checkbox', 'aria-label': t('camera.settings.enabled') });
    enabledInput.checked = cam.enabled !== false;
    const enabledRow = el('label', { class: 'nvx-check-row' }, [
      el('span', { class: 'nvx-switch' }, [enabledInput, el('span', { class: 'nvx-switch-ui' })]),
      el('span', {}, [t('camera.settings.enabled')]),
    ]);
    nameInput = textControl(cam.name || '');
    locInput = textControl(cam.location || '', t('camera.settings.locationPlaceholder'));

    const general = section(t('camera.settings.general'), 'camera', [
      enabledRow,
      el('div', { class: 'nvx-form-grid' }, [
        field(t('camera.settings.name'), nameInput),
        field(t('camera.settings.location'), locInput),
      ]),
      el('div', { class: 'nvx-hint' }, [t('camera.settings.idLine', { id: cameraId })]),
    ]);

    /* source */
    const sourceChildren = [
      el('div', { class: 'cam-settings-kindrow' }, [
        el('span', { class: 'nvx-kbadge' + (cam.source_kind === 'onvif' ? ' onvif' : '') }, [sourceKindLabel(cam.source_kind)]),
      ]),
    ];
    if (cam.source_kind === 'rtsp') {
      sourceUrlInput = textControl(
        cam.source_url || '',
        t('camera.settings.rtspPlaceholder'),
      );
      sourceChildren.push(field(
        t('camera.settings.rtspUrl'),
        sourceUrlInput,
        t('camera.settings.rtspHint'),
      ));
    } else if (cam.source_kind === 'onvif') {
      profileSel = el('select', {
        class: 'input',
        'aria-label': t('camera.settings.onvifProfile'),
        title: t('camera.settings.onvifProfileTitle'),
      });
      probeBtn = el('button', { class: 'btn', type: 'button', title: t('camera.settings.reprobeTitle') }, [t('camera.settings.reprobe')]);
      probeBtn.addEventListener('click', reprobeOnvif);
      probeInfo = el('span', { class: 'nvx-sub' });
      renderProfileOptions();
      fillProbeInfo();
      loadOnvifProfiles();
      sourceChildren.push(el('div', { class: 'nvx-field' }, [
        el('label', { class: 'nvx-label' }, [t('camera.settings.onvifProfile')]),
        el('div', { class: 'nvx-range-row' }, [profileSel, probeBtn]),
        probeInfo,
        el('div', { class: 'nvx-hint' }, [t('camera.settings.onvifProfileHint')]),
      ]));
    } else {
      sourceChildren.push(el('div', { class: 'nvx-hint' }, [t('camera.settings.sourceReadOnly')]));
    }
    const sourceSec = section(t('camera.settings.source'), 'live', sourceChildren);

    /* analysis */
    modeSel = selectControl([
      ['off', t('camera.settings.modeOff')],
      ['always_on', t('camera.settings.modeAlwaysOn')],
    ], a.mode || 'always_on');
    const fpsCtl = rangeControl(1, 15, 0.5, a.target_fps != null ? a.target_fps : 8, (v) => `${Number(v).toFixed(1)} fps`);
    fpsInput = fpsCtl.input;
    fpsVal = fpsCtl.val;
    decodeSel = selectControl([
      ['640', '640 px'],
      ['960', '960 px'],
      ['1280', '1280 px'],
      ['1920', '1920 px'],
    ], String(a.decode_width || 960));
    const confCtl = rangeControl(0.05, 0.99, 0.01, a.confidence != null ? a.confidence : 0.5, (v) => Number(v).toFixed(2));
    confInput = confCtl.input;
    confVal = confCtl.val;
    modelCtl = modelField(a);
    stagesCtl = stagesEditor(a);

    const analysisSec = section(t('camera.settings.analysis'), 'gauge', [
      el('div', { class: 'nvx-form-grid' }, [
        field(t('camera.settings.mode'), modeSel),
        field(t('camera.settings.decodeWidth'), decodeSel),
        field(t('camera.settings.targetFps'), fpsCtl.node),
        field(t('camera.settings.confidence'), confCtl.node),
      ]),
      modelCtl.node,
      stagesCtl.node,
    ]);

    /* save */
    saveBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('camera.settings.save')]);
    saveBtn.addEventListener('click', saveCamera);
    const saveRow = el('div', { class: 'cam-settings-save-row' }, [
      saveBtn,
      el('span', { class: 'nvx-hint' }, [t('camera.settings.saveHint')]),
    ]);

    /* preview */
    const previewSec = section(t('camera.settings.preview'), 'camera', [
      previewImg(),
      el('div', { class: 'nvx-hint' }, [t('camera.settings.previewHint')]),
    ]);

    root.append(general, sourceSec, analysisSec, previewSec, saveRow);
  }

  async function saveCamera() {
    if (destroyed || !saveBtn) return;
    const name = nameInput ? nameInput.value.trim() : '';
    if (!name) {
      toast(t('camera.settings.nameRequired'), 'error');
      return;
    }
    const manualSource = cam.source_kind === 'rtsp';
    let newSourceUrl = null;
    if (manualSource && sourceUrlInput) {
      newSourceUrl = sourceUrlInput.value.trim();
      if (!newSourceUrl) {
        toast(t('camera.settings.sourceRequired'), 'error');
        return;
      }
    }
    const stageRes = stagesCtl.value();
    if (stageRes.error) {
      toast(t('camera.settings.stagesInvalid', { message: stageRes.error[0] }), 'error', 5000);
      return;
    }
    const patch = {
      name,
      location: locInput ? locInput.value.trim() : '',
      enabled: enabledInput ? enabledInput.checked : camelEnable(cam),
      analysis: {
        ...(cam.analysis || {}),
        mode: modeSel ? modeSel.value : 'always_on',
        target_fps: parseFloat(fpsInput ? fpsInput.value : '8'),
        decode_width: parseInt(decodeSel ? decodeSel.value : '960', 10),
        confidence: parseFloat(confInput ? confInput.value : '0.5'),
        model: modelCtl ? modelCtl.value() : null,
        stages: stageRes.stages,
      },
    };
    if (manualSource && sourceUrlInput && newSourceUrl !== (cam.source_url || '')) {
      patch.source_url = newSourceUrl;
    }
    const orig = saveBtn.textContent;
    saveBtn.disabled = true;
    saveBtn.textContent = t('camera.settings.saving');
    try {
      const updated = await api.patch(`/cameras/${encodeURIComponent(cameraId)}`, patch, revHeaders(cam));
      if (destroyed) return;
      if (updated && updated.id) {
        cam = updated;
        upsertCameraState(updated);
        if (typeof ctx.onCameraUpdated === 'function') ctx.onCameraUpdated(updated);
      } else {
        cam = { ...cam, ...patch, revision: Number(cam.revision || 1) + 1 };
      }
      enabledInput.checked = cam.enabled !== false;
      nameInput.value = cam.name || name;
      locInput.value = cam.location || '';
      if (sourceUrlInput && cam.source_url !== undefined) sourceUrlInput.value = cam.source_url;
      toast(t('camera.settings.saved'), 'success');
    } catch (err) {
      if (!destroyed) toast(apiErrorText(err), 'error', 5000);
    } finally {
      if (!destroyed && saveBtn) {
        saveBtn.disabled = false;
        saveBtn.textContent = orig;
      }
    }
  }

  function camelEnable(c) {
    return c && c.enabled !== false;
  }

  /* ---- NVR section ---- */

  function buildNvrSection() {
    nvrSection = section(t('camera.settings.nvrTitle'), 'film', [
      el('div', { class: 'nvx-hint' }, [t('camera.settings.nvrIntro')]),
      nvrBody = el('div', { class: 'cam-nvr-config' }, [
        el('div', { class: 'cam-panel-loading' }, [
          el('span', { class: 'spinner' }), el('span', {}, [t('camera.common.loading')]),
        ]),
      ]),
    ]);
    root.append(nvrSection);
  }

  async function loadNvrConfig() {
    const seq = ++nvrSeq;
    nvrLoading = true;
    nvrError = null;
    if (nvrBody) {
      nvrBody.replaceChildren(el('div', { class: 'cam-panel-loading' }, [
        el('span', { class: 'spinner' }), el('span', {}, [t('camera.common.loading')]),
      ]));
    }
    try {
      const res = await api.get(`/cameras/${encodeURIComponent(cameraId)}/nvr`);
      if (destroyed || seq !== nvrSeq) return;
      nvrConfig = res && typeof res === 'object' ? res : {};
      nvrProbeResult = null;
      nvrLoading = false;
      nvrError = null;
      renderNvrForm();
    } catch (err) {
      if (destroyed || seq !== nvrSeq) return;
      nvrLoading = false;
      nvrConfig = null;
      nvrError = apiErrorText(err);
      renderNvrError();
    }
  }

  function renderNvrError() {
    if (!nvrBody) return;
    const retry = el('button', { class: 'btn btn-sm', type: 'button' }, [t('camera.common.retry')]);
    retry.addEventListener('click', loadNvrConfig);
    nvrBody.replaceChildren(el('div', { class: 'cam-panel-error' }, [
      icon('warning', 15),
      el('span', {}, [nvrError || t('camera.error.requestFailed')]),
      retry,
    ]));
  }

  function renderNvrForm() {
    if (!nvrBody) return;
    const cfg = nvrConfig || {};
    nvrBody.replaceChildren();

    const statusBox = el('div', { class: 'cam-nvr-status' });

    nvrRefs = {
      enabled: el('input', { type: 'checkbox' }),
      endpoint: textControl(cfg.endpoint || '', t('camera.settings.nvrEndpointPlaceholder')),
      username: textControl(cfg.username || '', t('camera.settings.nvrUsernamePlaceholder')),
      password: textControl('', cfg.has_password ? t('camera.settings.nvrPasswordKeep') : t('camera.settings.nvrPasswordPlaceholder'), 'password'),
      vendor: selectControl(VENDORS.map((v) => [v, vendorLabel(v)]), cfg.vendor || 'auto'),
      channel: textControl(cfg.channel || '', t('camera.settings.nvrChannelPlaceholder')),
      token: textControl(cfg.recording_token || '', t('camera.settings.nvrTokenPlaceholder')),
      transport: selectControl(TRANSPORTS.map((tr) => [tr, tr.toUpperCase()]), cfg.transport || 'tcp'),
      statusBox,
    };
    nvrRefs.enabled.checked = cfg.enabled === true;
    nvrRefs.enabled.setAttribute('aria-label', t('camera.settings.nvrEnabled'));
    if (cfg.has_password) nvrRefs.password.placeholder = t('camera.settings.nvrPasswordKeep');

    const enabledRow = el('label', { class: 'nvx-check-row' }, [
      el('span', { class: 'nvx-switch' }, [nvrRefs.enabled, el('span', { class: 'nvx-switch-ui' })]),
      el('span', {}, [t('camera.settings.nvrEnabled')]),
    ]);

    const saveNvrBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('camera.settings.nvrSave')]);
    saveNvrBtn.addEventListener('click', saveNvrConfig);
    const probeNvrBtn = el('button', { class: 'btn', type: 'button' }, [t('camera.settings.nvrProbe')]);
    probeNvrBtn.addEventListener('click', probeNvr);
    const reloadBtn = el('button', { class: 'btn btn-ghost btn-icon', type: 'button', title: t('camera.settings.nvrReload'), 'aria-label': t('camera.settings.nvrReload') }, [icon('refresh', 14)]);
    reloadBtn.addEventListener('click', loadNvrConfig);

    nvrRefs.saveBtn = saveNvrBtn;
    nvrRefs.probeBtn = probeNvrBtn;

    nvrBody.append(
      statusBox,
      enabledRow,
      el('div', { class: 'nvx-form-grid cam-nvr-form' }, [
        field(t('camera.settings.nvrEndpoint'), nvrRefs.endpoint, t('camera.settings.nvrEndpointHint')),
        el('div', { class: 'nvx-field' }, [el('label', { class: 'nvx-label' }, [t('camera.settings.nvrVendor')]), nvrRefs.vendor]),
        field(t('camera.settings.nvrUsername'), nvrRefs.username),
        field(t('camera.settings.nvrPassword'), nvrRefs.password, cfg.has_password ? t('camera.settings.nvrPasswordStored') : t('camera.settings.nvrPasswordHint')),
        field(t('camera.settings.nvrChannel'), nvrRefs.channel),
        el('div', { class: 'nvx-field' }, [el('label', { class: 'nvx-label' }, [t('camera.settings.nvrTransport')]), nvrRefs.transport]),
        field(t('camera.settings.nvrRecordingToken'), nvrRefs.token, t('camera.settings.nvrRecordingTokenHint')),
      ]),
      el('div', { class: 'cam-nvr-btnrow' }, [probeNvrBtn, saveNvrBtn, reloadBtn]),
      el('div', { class: 'nvx-hint' }, [t('camera.settings.nvrFieldsHint')]),
    );
    renderNvrStatus();
  }

  function renderNvrStatus() {
    const box = nvrRefs && nvrRefs.statusBox;
    if (!box) return;
    const cfg = nvrConfig || {};
    const probe = nvrProbeResult;
    box.replaceChildren();

    const caps = (probe && probe.capabilities) || cfg.capabilities || {};
    const supported = probe && probe.supported !== undefined ? probe.supported : cfg.supported;
    const vendorDetected = (probe && probe.vendor_detected) || cfg.vendor_detected;
    const deviceInfo = (probe && probe.device_info) || cfg.device_info;

    const head = el('div', { class: 'cam-nvr-status-head' }, [
      el('span', { class: 'nvx-kbadge' + (cfg.configured ? ' onvif' : '') }, [
        cfg.configured ? t('camera.settings.nvrConfigured') : t('camera.settings.nvrNotConfigured'),
      ]),
      cfg.inherits_camera_onvif ? el('span', { class: 'nvx-kbadge' }, [t('camera.settings.nvrInheritsOnvif')]) : null,
      el('span', { class: 'nvx-kbadge' + (supported === true ? ' onvif' : '') }, [
        t('camera.settings.nvrSupportedLine', {
          value: supported === true
            ? t('camera.common.yes')
            : supported === false
              ? t('camera.common.no')
              : t('camera.common.unknown'),
        }),
      ]),
      el('span', { class: 'nvx-kbadge' + (caps.search ? ' onvif' : '') }, [
        t('camera.settings.nvrCapSearchLine', { value: caps.search ? t('camera.common.yes') : t('camera.common.no') }),
      ]),
      el('span', { class: 'nvx-kbadge' + (caps.replay ? ' onvif' : '') }, [
        t('camera.settings.nvrCapReplayLine', { value: caps.replay ? t('camera.common.yes') : t('camera.common.no') }),
      ]),
    ].filter(Boolean));
    box.append(head);

    const rows = el('div', { class: 'cam-nvr-status-rows' });
    rows.append(kvRow(t('camera.settings.nvrVendor'), vendorLabel(cfg.vendor || 'auto')));
    if (vendorDetected) rows.append(kvRow(t('camera.settings.nvrVendorDetected'), vendorLabel(vendorDetected)));
    rows.append(kvRow(t('camera.settings.nvrChannel'), cfg.channel || '—'));
    rows.append(kvRow(t('camera.settings.nvrTransport'), String(cfg.transport || 'tcp').toUpperCase()));
    rows.append(kvRow(t('camera.settings.nvrRecordingToken'), cfg.recording_token || '—'));
    rows.append(kvRow(t('camera.settings.nvrPasswordStoredLabel'), cfg.has_password ? t('camera.common.yes') : t('camera.common.no')));
    if (deviceInfo && Object.keys(deviceInfo).length) {
      const infoText = deviceInfoText(deviceInfo);
      if (infoText) rows.append(kvRow(t('camera.settings.nvrDeviceInfo'), infoText));
    }
    if (probe && probe.endpoint_used) rows.append(kvRow(t('camera.settings.nvrEndpointUsed'), probe.endpoint_used));
    if (probe && probe.recording_token) rows.append(kvRow(t('camera.settings.nvrProbeToken'), probe.recording_token));
    if (probe && probe.recordings_info) rows.append(kvRow(t('camera.settings.nvrRecordingsInfo'), stringifyBrief(probe.recordings_info)));
    box.append(rows);

    const errText = probe && probe.ok === false
      ? String(probe.error || t('camera.settings.nvrProbeUnknownError'))
      : (cfg.probe_error ? String(cfg.probe_error) : '');
    if (errText) {
      box.append(el('div', { class: 'cam-nvr-probe-error' }, [
        icon('warning', 14), el('span', {}, [errText]),
      ]));
    } else if (probe && probe.ok === true) {
      box.append(el('div', { class: 'cam-nvr-probe-ok' }, [icon('check', 14), el('span', {}, [t('camera.settings.nvrProbeOk')])]));
    }
  }

  function readNvrForm() {
    const refs = nvrRefs;
    if (!refs) return null;
    const body = {
      enabled: refs.enabled.checked,
      endpoint: refs.endpoint.value.trim(),
      username: refs.username.value,
      vendor: refs.vendor.value,
      channel: refs.channel.value.trim(),
      recording_token: refs.token.value.trim() ? refs.token.value.trim() : null,
      transport: refs.transport.value,
    };
    if (refs.password.value) body.password = refs.password.value;
    return body;
  }

  async function saveNvrConfig() {
    const refs = nvrRefs;
    const body = readNvrForm();
    if (!body || !refs) return;
    refs.saveBtn.disabled = true;
    refs.probeBtn.disabled = true;
    try {
      const updated = await api('PUT', `/cameras/${encodeURIComponent(cameraId)}/nvr`, body);
      if (destroyed) return;
      nvrConfig = updated && typeof updated === 'object' ? updated : { ...(nvrConfig || {}), ...body, configured: true };
      nvrProbeResult = null;
      // Clear password input, update placeholder and status.
      refs.password.value = '';
      refs.password.placeholder = nvrConfig.has_password ? t('camera.settings.nvrPasswordKeep') : t('camera.settings.nvrPasswordPlaceholder');
      if (typeof nvrConfig.enabled === 'boolean') refs.enabled.checked = nvrConfig.enabled;
      toast(t('camera.settings.nvrSaved'), 'success');
      renderNvrStatus();
    } catch (err) {
      if (!destroyed) toast(apiErrorText(err), 'error', 4500);
    } finally {
      if (!destroyed && nvrRefs) {
        nvrRefs.saveBtn.disabled = false;
        nvrRefs.probeBtn.disabled = false;
      }
    }
  }

  async function probeNvr() {
    const refs = nvrRefs;
    const body = readNvrForm();
    if (!body || !refs) return;
    // Probe accepts optional overrides; drop fields left empty where saved
    // values should be used (except endpoint, which has explicit inherit semantics).
    const probeBody = {};
    if (body.endpoint || (nvrConfig && nvrConfig.endpoint)) probeBody.endpoint = body.endpoint;
    if (body.username) probeBody.username = body.username;
    if (body.password) probeBody.password = body.password;
    if (body.vendor) probeBody.vendor = body.vendor;
    if (body.channel) probeBody.channel = body.channel;
    if (body.recording_token) probeBody.recording_token = body.recording_token;

    refs.saveBtn.disabled = true;
    refs.probeBtn.disabled = true;
    try {
      const res = await api.post(`/cameras/${encodeURIComponent(cameraId)}/nvr/probe`, probeBody);
      if (destroyed) return;
      nvrProbeResult = res && typeof res === 'object' ? res : { ok: false, error: t('camera.settings.nvrProbeUnknownError') };
      if (nvrProbeResult.ok) toast(t('camera.settings.nvrProbeOk'), 'success');
      else toast(t('camera.settings.nvrProbeFailed', { error: nvrProbeResult.error || t('camera.settings.nvrProbeUnknownError') }), 'warn', 5000);
      // Refresh cached config (last_probe) without resetting form inputs.
      try {
        const cfg = await api.get(`/cameras/${encodeURIComponent(cameraId)}/nvr`);
        if (!destroyed && cfg && typeof cfg === 'object') {
          nvrConfig = cfg;
          if (nvrRefs) {
            nvrRefs.password.placeholder = cfg.has_password ? t('camera.settings.nvrPasswordKeep') : t('camera.settings.nvrPasswordPlaceholder');
          }
        }
      } catch {
        // Probe result is still rendered below.
      }
      renderNvrStatus();
    } catch (err) {
      if (!destroyed) toast(apiErrorText(err), 'error', 4500);
    } finally {
      if (!destroyed && nvrRefs) {
        nvrRefs.saveBtn.disabled = false;
        nvrRefs.probeBtn.disabled = false;
      }
    }
  }

  /* ---- data section ---- */

  function usagePreview(usage) {
    const rootUsage = usage && typeof usage === 'object' ? usage : {};
    const camUsage = rootUsage.camera && typeof rootUsage.camera === 'object' ? rootUsage.camera : null;
    const counts = (camUsage && camUsage.counts) || rootUsage.counts || {};
    const bytes = (camUsage && camUsage.bytes) || rootUsage.bytes || {};
    const rows = [
      ['camera.storage.events', fmtNum(counts.events || 0)],
      ['camera.storage.eventsOpen', fmtNum(counts.events_open || 0)],
      ['camera.storage.eventClips', fmtNum(counts.event_clips || 0)],
      ['camera.storage.reidTracks', fmtNum(counts.reid_tracks || 0)],
      ['camera.storage.metricsRows', fmtNum(counts.metrics_rows || 0)],
      ['camera.storage.evidenceBytes', fmtBytes(bytes.evidence_bytes || 0)],
      ['camera.storage.clipsBytes', fmtBytes(bytes.clips_bytes || 0)],
      ['camera.storage.reidBytes', fmtBytes(bytes.reid_bytes || 0)],
    ];
    const totalBytes = bytes.total_bytes !== undefined
      ? bytes.total_bytes
      : ((bytes.evidence_bytes || 0) + (bytes.clips_bytes || 0) + (bytes.reid_bytes || 0));
    rows.push(['camera.storage.totalBytes', fmtBytes(totalBytes)]);
    return el('div', { class: 'cam-usage-list' }, rows.map(([key, val]) => (
      kvRow(t(key), val)
    )));
  }

  async function cleanupCameraData() {
    if (destroyed || !cleanupBtn) return;
    cleanupBtn.disabled = true;
    let usage = null;
    let usageErr = null;
    try {
      usage = await api.get(`/storage/usage?camera_id=${encodeURIComponent(cameraId)}`);
    } catch (err) {
      usageErr = apiErrorText(err);
    }
    if (destroyed) {
      cleanupBtn.disabled = false;
      return;
    }
    const content = el('div', { class: 'cam-data-preview' }, [
      el('p', {}, [t('camera.storage.cleanupPrompt')]),
      usage
        ? usagePreview(usage)
        : el('div', { class: 'nvx-hint' }, [t('camera.storage.usageUnavailable', { message: usageErr || '' })]),
      el('div', { class: 'nvx-note' }, [t('camera.storage.cleanupNote')]),
    ]);
    const ok = await modalConfirm({
      title: t('camera.storage.cleanupTitle'),
      content,
      confirmLabel: t('camera.storage.cleanupConfirm'),
      cancelLabel: t('camera.common.cancel'),
      danger: true,
    });
    if (!ok || destroyed) {
      cleanupBtn.disabled = false;
      return;
    }
    try {
      const res = await api.post('/storage/cleanup', {
        camera_id: cameraId,
        targets: ['events', 'reid', 'metrics'],
        all: true,
      });
      if (destroyed) return;
      toast(t('camera.storage.cleanupDone', { freed: fmtBytes(res && res.freed_bytes) }), 'success', 4500);
    } catch (err) {
      if (!destroyed) toast(apiErrorText(err), 'error', 4500);
    } finally {
      if (!destroyed && cleanupBtn) cleanupBtn.disabled = false;
    }
  }

  async function deleteCamera() {
    if (destroyed || !deleteBtn) return;
    deleteBtn.disabled = true;
    let usage = null;
    let usageErr = null;
    try {
      usage = await api.get(`/storage/usage?camera_id=${encodeURIComponent(cameraId)}`);
    } catch (err) {
      usageErr = apiErrorText(err);
    }
    if (destroyed) {
      deleteBtn.disabled = false;
      return;
    }
    const purgeInput = el('input', { type: 'checkbox' });
    purgeInput.checked = true;
    const purgeRow = el('label', { class: 'nvx-check-row' }, [
      el('span', { class: 'nvx-switch' }, [purgeInput, el('span', { class: 'nvx-switch-ui' })]),
      el('span', {}, [t('camera.storage.purgeLabel')]),
    ]);
    const content = el('div', { class: 'cam-data-preview' }, [
      el('p', {}, [t('camera.storage.deletePrompt', { name: (cam && cam.name) || cameraId })]),
      usage
        ? usagePreview(usage)
        : el('div', { class: 'nvx-hint' }, [t('camera.storage.usageUnavailable', { message: usageErr || '' })]),
      purgeRow,
      el('div', { class: 'nvx-note' }, [t('camera.storage.deleteNote')]),
    ]);
    const ok = await modalConfirm({
      title: t('camera.storage.deleteTitle'),
      content,
      confirmLabel: t('camera.storage.deleteConfirm'),
      cancelLabel: t('camera.common.cancel'),
      danger: true,
    });
    if (!ok || destroyed) {
      deleteBtn.disabled = false;
      return;
    }
    const purge = purgeInput.checked ? '1' : '0';
    try {
      await api.del(`/cameras/${encodeURIComponent(cameraId)}?purge_data=${purge}`);
      removeCameraState(cameraId);
      toast(t('camera.storage.deleteDone', { name: (cam && cam.name) || cameraId }), 'success');
      location.hash = '#/live';
    } catch (err) {
      if (!destroyed) {
        toast(apiErrorText(err), 'error', 4500);
        deleteBtn.disabled = false;
      }
    }
  }

  let cleanupBtn = null;
  let deleteBtn = null;

  function buildDataSection() {
    cleanupBtn = el('button', { class: 'btn', type: 'button' }, [icon('trash', 14), el('span', {}, [t('camera.storage.cleanupButton')])]);
    cleanupBtn.addEventListener('click', cleanupCameraData);
    deleteBtn = el('button', { class: 'btn btn-danger', type: 'button' }, [icon('trash', 14), el('span', {}, [t('camera.storage.deleteButton')])]);
    deleteBtn.addEventListener('click', deleteCamera);
    const sec = section(t('camera.settings.dataTitle'), 'database', [
      el('div', { class: 'nvx-note' }, [t('camera.settings.dataIntro')]),
      el('div', { class: 'cam-data-actions' }, [cleanupBtn, deleteBtn]),
      el('div', { class: 'nvx-hint' }, [t('camera.settings.dataHint')]),
    ]);
    root.append(sec);
  }

  /* ---- external updates / lifecycle ---- */

  function focusNvr() {
    if (!nvrSection) return;
    try {
      nvrSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch { /* noop */ }
    nvrSection.classList.add('cam-section-flash');
    setTimeout(() => {
      if (nvrSection) nvrSection.classList.remove('cam-section-flash');
    }, 1500);
  }

  function setCamera(next) {
    if (destroyed || !next) return;
    const prev = cam;
    cam = { ...cam, ...next };
    if (enabledInput && next.enabled !== undefined) enabledInput.checked = next.enabled !== false;
    if (next.revision !== undefined) cam.revision = next.revision;
    // Keep source kind / ONVIF info roughly in sync if a re-probe updated it.
    if (prev && next.source_kind && next.source_kind !== prev.source_kind) {
      // Source kind is not editable in place; ignore until reload.
    }
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    nvrSeq += 1;
    nvrRefs = null;
    root.replaceChildren();
  }

  buildCameraForm();
  buildNvrSection();
  buildDataSection();
  loadNvrConfig();

  return { root, focusNvr, setCamera, destroy };
}
