/* NanoVision web — rule form builder (create / edit).
   Family-spec driven: renders one control per ParamSpec from GET /rule/families
   (static fallback in paramFields.js), applies template defaults, embeds the
   draw.js zone editor for zone families and ships an actions editor
   (banner / snapshot / webhook / log). Client-side validation mirrors the
   pinned `rule.*` codes BEFORE submit; server `details.issues` are surfaced
   in the form when a save still fails.

   Stable export:
     buildRuleForm({ camera, cameras, rule, zones, modelClasses, families,
                     template, onSave }) -> { node, title, saveLabel,
                     submit(close, btn), destroy() }
   components/modal.js mounts the node in a dialog and delegates submit. */

import { t } from '../i18n.js';
import { el, toast, icon } from '../ui.js';
import { mediaUrl } from '../api.js';
import { familySpec, zonePolicy, renderParamControls, validateParams } from './paramFields.js';
import {
  familyLabel, familyDescription, templateLabel, severityLabel, statusLabel, apiErrorText,
} from './cameraShared.js';

const SEVERITIES = ['info', 'low', 'medium', 'high', 'critical'];
const DAY_KEYS = [['1', 'camera.ruleForm.day1'], ['2', 'camera.ruleForm.day2'], ['3', 'camera.ruleForm.day3'], ['4', 'camera.ruleForm.day4'], ['5', 'camera.ruleForm.day5'], ['6', 'camera.ruleForm.day6'], ['7', 'camera.ruleForm.day7']];
const ACTION_TYPE_KEYS = [
  ['banner', 'camera.ruleForm.actionBanner'],
  ['snapshot', 'camera.ruleForm.actionSnapshot'],
  ['webhook', 'camera.ruleForm.actionWebhook'],
  ['log', 'camera.ruleForm.actionLog'],
];

/* ------------------------------------------------------------ helpers ---- */

function field(labelText, control, hint) {
  const wrap = el('div', { class: 'nvx-field' }, [
    el('label', { class: 'nvx-label' }, [labelText]),
    control,
  ]);
  if (hint) wrap.append(el('div', { class: 'nvx-hint' }, [hint]));
  return wrap;
}

function rangeControl(min, max, step, value, format) {
  const input = el('input', { class: 'input', type: 'range', min: String(min), max: String(max), step: String(step) });
  input.value = String(value);
  const val = el('span', { class: 'nvx-range-val' }, [format(value)]);
  input.addEventListener('input', () => {
    val.textContent = format(parseFloat(input.value));
  });
  const row = el('div', { class: 'nvx-range-row' }, [input, val]);
  return { node: row, input };
}

function selectControl(options, value) {
  const sel = el('select', { class: 'input' });
  for (const opt of options) {
    const o = el('option', { value: opt[0] }, [opt[1]]);
    sel.append(o);
  }
  sel.value = value;
  return sel;
}

function switchControl(checked, label) {
  const input = el('input', { type: 'checkbox' });
  input.checked = !!checked;
  const row = el('label', { class: 'nvx-check-row' }, [
    el('span', { class: 'nvx-switch' }, [input, el('span', { class: 'nvx-switch-ui' })]),
    el('span', {}, [label]),
  ]);
  return { node: row, input };
}

function zoneChip(z) {
  return el('span', { class: 'nvx-zone-chip', title: t('camera.ruleForm.zoneKindTitle', { kind: z.kind || '' }) }, [
    el('span', {}, [z.name || t('camera.ruleForm.zoneFallback')]),
    el('span', { class: 'nvx-zk' }, [z.kind || '']),
  ]);
}

/** Plain API JSON for a zone (draw-editor zones carry extra UI fields). */
function zoneApiJson(z) {
  const out = {
    name: z.name || t('camera.draw.defaultZoneName'),
    kind: z.kind,
    points: (z.points || []).map((p) => ({ x: Number(p.x), y: Number(p.y) })),
  };
  if (z.kind === 'line') {
    out.direction = z.direction || 'both';
    out.width = typeof z.width === 'number' ? z.width : 0.02;
  }
  if (z.kind === 'point') {
    out.radius = typeof z.radius === 'number' ? z.radius : 0.05;
  }
  return out;
}

function guessTypeFromZones(zones) {
  const first = zones && zones[0];
  if (first && first.kind === 'line') return 'line_crossing';
  return 'intrusion';
}

/* --------------------------------------------------------- form builder ---- */

export function buildRuleForm({
  camera = null,
  cameras = null,
  rule = null,
  zones = null,
  modelClasses = [],
  families = [],
  template = null,
  onSave = null,
  onDrawZones = null,
  autoDrawZones = false,
} = {}) {
  const isEdit = !!(rule && rule.id);
  let formDestroyed = false;
  const tpl = (!isEdit && template && template.id) ? template : null;
  const tplDefaults = (tpl && tpl.defaults) || {};

  const initialZones = (Array.isArray(zones) && zones.length
    ? zones
    : (rule && Array.isArray(rule.zones) ? rule.zones : []))
    .map((z) => zoneApiJson(z));

  const initType = (rule && rule.type) || (tpl && tpl.type) || guessTypeFromZones(initialZones);

  /* --- name --- */
  const nameInput = el('input', { class: 'input', type: 'text', maxlength: '120', placeholder: t('camera.ruleForm.namePlaceholder') });
  nameInput.value = (rule && rule.name) || (tpl && tpl.name) || '';

  /* --- camera --- */
  let cameraSel = null;
  const canPickCamera = !isEdit && Array.isArray(cameras) && cameras.length > 0;
  if (canPickCamera) {
    cameraSel = el('select', { class: 'input', title: t('camera.ruleForm.cameraTitle'), 'aria-label': t('camera.ruleForm.camera') });
    for (const c of cameras) {
      const st = c.enabled !== false && c.status && c.status.state === 'online' ? 'online' : (c.status && c.status.state) || 'offline';
      cameraSel.append(el('option', { value: c.id }, [`${c.name} (${statusLabel(st)})`]));
    }
    const preset = (camera && camera.id) || (cameras[0] && cameras[0].id) || '';
    if (preset && cameras.some((c) => c.id === preset)) cameraSel.value = preset;
    cameraSel.addEventListener('change', () => {
      // Zones are drawn on the chosen camera's picture from the draw button.
      syncZoneSummary();
    });
  }

  function currentCameraId() {
    if (isEdit) return (rule && rule.camera_id) || (camera && camera.id) || '';
    if (cameraSel) return cameraSel.value;
    return (camera && camera.id) || '';
  }

  function currentCamera() {
    const id = currentCameraId();
    if (camera && camera.id === id) return camera;
    if (Array.isArray(cameras)) return cameras.find((c) => c.id === id) || null;
    return null;
  }

  /* --- rule type --- */
  const typeSel = selectControl(
    (families.length ? families : [familySpec(families, initType)]).map((f) => [f.id || f.type, familyLabel(f.id || f.type, f.name || f.id)]),
    initType,
  );
  const typeDesc = el('div', { class: 'nvx-hint' }, [familyDescription(familySpec(families, initType))]);

  /* --- family params (re-rendered when the type changes) --- */
  let paramsCtl = null;
  const paramsBox = el('div', {});

  function initialParamsFor(type) {
    const fromTpl = (tpl && tpl.type === type && tplDefaults.params) ? tplDefaults.params : {};
    const fromRule = (rule && rule.type === type && rule.params) ? rule.params : {};
    return { ...fromTpl, ...fromRule };
  }

  function renderParams(type) {
    const spec = familySpec(families, type);
    /* carry values over for params shared between the old and new family */
    let initial = initialParamsFor(type);
    if (paramsCtl) {
      const prev = paramsCtl.collect();
      const known = new Set((spec.params || []).map((p) => p.key));
      const carried = {};
      let any = false;
      for (const k of Object.keys(prev)) {
        if (known.has(k) && prev[k] !== undefined && prev[k] !== null) {
          carried[k] = prev[k];
          any = true;
        }
      }
      if (any) initial = carried;
    }
    paramsCtl = renderParamControls(spec, initial);
    const section = el('div', { class: 'nvx-section nvx-field-full' }, [
      el('div', { class: 'nvx-label' }, [t('camera.ruleForm.familyParamsTitle')]),
      el('div', { class: 'nvx-hint' }, [t('camera.ruleForm.familyParamsHint', { family: familyLabel(spec.id, spec.name) })]),
      paramsCtl.node,
    ]);
    section.style.display = (spec.params || []).length ? '' : 'none';
    paramsBox.replaceChildren(section);
  }

  /* --- zones (rule-family policy + draw on the camera picture) --- */
  const seedZones = initialZones.slice();
  const zoneSummary = el('div', { class: 'nvx-sev-group', style: 'flex-wrap:wrap;' });
  const zoneWarn = el('div', { class: 'nvx-warn-text' }, [
    icon('warning'),
    el('span', {}, [t('camera.ruleForm.zoneWarn')]),
  ]);
  const zonesBox = el('div', {});
  const drawBtn = el('button', {
    class: 'btn btn-ghost',
    type: 'button',
    title: t('camera.ruleForm.drawBtnTitle'),
  }, [icon('pencil', 14), el('span', {}, [t('camera.ruleForm.drawBtn')])]);

  function zonePolicyNow() {
    return zonePolicy(familySpec(families, typeSel.value));
  }

  function currentZones() {
    return seedZones.slice();
  }

  function syncZoneSummary() {
    if (!zoneSummary || !zoneWarn) return;
    const policy = zonePolicyNow();
    const zonesNow = currentZones();
    zoneSummary.replaceChildren(...zonesNow.map((z) => zoneChip(z)));
    if (!zonesNow.length) {
      zoneSummary.append(el('span', { class: 'nvx-hint' }, [t('camera.ruleForm.noZones')]));
    }
    const allowed = policy.watchOnly ? [] : policy.kinds;
    const matching = zonesNow.filter((z) => allowed.includes(z.kind)).length;
    const kindsText = allowed.join(' / ');
    zoneWarn.replaceChildren(icon('warning'), el('span', {}, [
      t('camera.ruleForm.zoneWarnDynamic', { min: policy.minCount, kinds: kindsText }),
    ]));
    zoneWarn.style.display = policy.required && matching < policy.minCount ? '' : 'none';
  }

  function renderZonesSection(type) {
    const policy = zonePolicy(familySpec(families, type));
    if (policy.watchOnly) {
      zonesBox.replaceChildren();
      zonesBox.style.display = 'none';
      return;
    }
    zonesBox.style.display = '';
    const tplHint = (tpl && tpl.type === type && tpl.zone_hint) ? tpl.zone_hint : '';
    const hints = [];
    if (policy.optional && policy.fullFrame) {
      hints.push(t('camera.ruleForm.zonesOptionalHint'));
    } else if (policy.required) {
      hints.push(t('camera.ruleForm.zonesRequiredHint', { kinds: policy.kinds.join(' / ') }));
    }
    if (tplHint) hints.push(tplHint);
    const section = el('div', { class: 'nvx-section nvx-field-full' }, [
      el('div', { class: 'nvx-label' }, [t('camera.ruleForm.zonesLabel')]),
      zoneSummary,
      zoneWarn,
      hints.length ? el('div', { class: 'nvx-hint' }, [hints.join(' ')]) : null,
      drawBtn,
    ].filter(Boolean));
    zonesBox.replaceChildren(section);
    syncZoneSummary();
  }

  let drawingZones = false;
  drawBtn.addEventListener('click', async () => {
    if (drawingZones || formDestroyed) return;
    const camId = currentCameraId();
    if (!camId) {
      toast(t('camera.ruleForm.chooseCameraFirst'), 'warn');
      if (cameraSel) cameraSel.focus();
      return;
    }
    const type = typeSel.value;
    const overlay = drawBtn.closest('.modal-overlay');
    if (typeof onDrawZones === 'function') {
      const prevDisplay = overlay ? overlay.style.display : '';
      if (overlay) overlay.style.display = 'none';
      drawBtn.disabled = true;
      drawingZones = true;
      try {
        const res = await onDrawZones({
          camera: currentCamera(),
          cameraId: camId,
          type,
          zones: currentZones().map((z) => zoneApiJson(z)),
          template: tpl,
        });
        if (Array.isArray(res)) {
          seedZones.length = 0;
          seedZones.push(...res.map((z) => zoneApiJson(z)));
        }
      } catch (err) {
        toast(apiErrorText(err), 'error');
      } finally {
        if (overlay) overlay.style.display = prevDisplay;
        drawBtn.disabled = false;
        drawingZones = false;
        syncZoneSummary();
      }
      return;
    }
    // No live drawing hook (e.g. form opened from Settings): go to the camera
    // workspace picture with this rule/template selected so drawing happens on
    // the camera's own picture.
    if (overlay) overlay.remove();
    const params = new URLSearchParams();
    params.set('panel', 'rules');
    params.set('draw', '1');
    if (rule && rule.id) params.set('rule', rule.id);
    else if (tpl && tpl.id) params.set('template', tpl.id);
    location.hash = `#/camera/${encodeURIComponent(camId)}?${params.toString()}`;
  });

  /* --- objects --- */
  const selectedObjects = new Set(
    (rule && rule.objects) || (Array.isArray(tplDefaults.objects) ? tplDefaults.objects : []) || [],
  );
  const objectsWrap = el('div', { class: 'nvx-sev-group', style: 'flex-wrap:wrap;' });
  const objectsSection = el('div', { class: 'nvx-section nvx-field-full' }, [
    el('div', { class: 'nvx-label' }, [t('camera.ruleForm.objectsLabel')]),
    objectsWrap,
    el('div', { class: 'nvx-hint' }, [t('camera.ruleForm.objectsHint')]),
  ]);
  (function renderObjectChips() {
    objectsWrap.replaceChildren();
    const classes = Array.isArray(modelClasses) ? modelClasses : [];
    if (!classes.length) {
      objectsWrap.append(el('span', { class: 'nvx-hint' }, [t('camera.ruleForm.noModelClasses')]));
      return;
    }
    for (const cls of classes) {
      const chip = el('button', { class: 'nvx-chip-toggle' + (selectedObjects.has(cls) ? ' active' : '') }, [cls]);
      chip.addEventListener('click', () => {
        if (selectedObjects.has(cls)) selectedObjects.delete(cls);
        else selectedObjects.add(cls);
        chip.classList.toggle('active');
      });
      objectsWrap.append(chip);
    }
  })();

  /* --- severity / resolve mode / escalation / durations --- */
  const sevSel = selectControl(
    SEVERITIES.map((s) => [s, severityLabel(s)]),
    (rule && rule.severity) || tplDefaults.severity || 'medium',
  );

  const resolveSel = selectControl(
    [['manual', t('camera.ruleForm.resolveManual')], ['auto', t('camera.ruleForm.resolveAuto')]],
    ((rule && rule.resolve_mode) || tplDefaults.resolve_mode) === 'auto' ? 'auto' : 'manual',
  );

  const escalationRows = []; // { row, after, sev }
  const ladderBox = el('div', { class: 'nvx-device-list', style: 'max-height:none; margin:0;' });
  function addEscalationRow(afterVal, sevVal) {
    const after = el('input', {
      class: 'input',
      type: 'number',
      min: '1',
      max: '86400',
      step: '1',
      title: t('camera.ruleForm.afterTitle'),
      'aria-label': t('camera.ruleForm.afterAria'),
    });
    after.value = String(Number(afterVal) > 0 ? Math.round(Number(afterVal)) : 60);
    const sev = selectControl(
      SEVERITIES.map((s) => [s, severityLabel(s)]),
      SEVERITIES.includes(sevVal) ? sevVal : 'high',
    );
    sev.setAttribute('aria-label', t('camera.ruleForm.escalatedSeverity'));
    const rm = el('button', { class: 'btn btn-icon', type: 'button', title: t('camera.ruleForm.removeEscalation') }, [icon('close')]);
    const row = el('div', { class: 'nvx-range-row' }, [after, el('span', { class: 'nvx-hint' }, ['s →']), sev, rm]);
    rm.addEventListener('click', () => {
      const i = escalationRows.findIndex((r) => r.row === row);
      if (i >= 0) escalationRows.splice(i, 1);
      row.remove();
    });
    escalationRows.push({ row, after, sev });
    ladderBox.append(row);
  }
  const initEscalation = (rule && Array.isArray(rule.escalation) && rule.escalation.length)
    ? rule.escalation
    : (Array.isArray(tplDefaults.escalation) ? tplDefaults.escalation : []);
  for (const step of initEscalation) {
    if (step && typeof step === 'object') addEscalationRow(step.after_seconds, step.severity);
  }
  const addStepBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('camera.ruleForm.addEscalation')]);
  addStepBtn.addEventListener('click', () => {
    if (escalationRows.length >= 4) {
      toast(t('camera.ruleForm.escalationCap'), 'info', 3000);
      return;
    }
    const last = escalationRows[escalationRows.length - 1];
    const nextAfter = last ? Math.max(1, Math.round(parseFloat(last.after.value) || 0) + 60) : 60;
    addEscalationRow(nextAfter, 'high');
  });
  const escalationSection = el('div', { class: 'nvx-section nvx-field-full', style: 'margin-top:0;' }, [
    el('div', { class: 'nvx-label' }, [t('camera.ruleForm.escalationTitle')]),
    el('div', { class: 'nvx-hint' }, [t('camera.ruleForm.escalationHint')]),
    ladderBox,
    addStepBtn,
  ]);

  const conf = rangeControl(0.05, 0.99, 0.01, (rule && rule.confidence) || tplDefaults.confidence || 0.5, (v) => v.toFixed(2));

  function numInput(value, step, max) {
    const inp = el('input', { class: 'input', type: 'number', min: '0', max: String(max), step: String(step) });
    inp.value = String(value);
    return inp;
  }
  const minDur = numInput(
    rule ? rule.min_duration_seconds : (tplDefaults.min_duration_seconds != null ? tplDefaults.min_duration_seconds : 0),
    0.5,
    86400,
  );
  const cooldown = numInput(
    rule ? rule.cooldown_seconds : (tplDefaults.cooldown_seconds != null ? tplDefaults.cooldown_seconds : 30),
    1,
    86400,
  );
  const mergeWin = numInput(rule ? rule.merge_window_seconds : 0, 1, 3600);

  const enabled = switchControl(rule ? rule.enabled : true, t('camera.ruleForm.enabled'));
  const armed = switchControl(rule ? rule.armed : !(tpl && tpl.needs_zone === false), t('camera.ruleForm.armed'));

  /* --- actions editor (Rule.actions rows) --- */
  const actionsBox = el('div', { class: 'nvx-device-list', style: 'max-height:none;' });
  const actionRows = []; // { row, typeSel, config }

  function buildActionConfig(type, config) {
    const base = config && typeof config === 'object' ? config : {};
    if (type !== 'webhook') {
      const hints = {
        banner: t('camera.ruleForm.actionHintBanner'),
        snapshot: t('camera.ruleForm.actionHintSnapshot'),
        log: t('camera.ruleForm.actionHintLog'),
      };
      return {
        node: el('div', { class: 'nvx-hint' }, [hints[type] || t('camera.ruleForm.noActionConfig')]),
        collect: () => ({ ...base }),
      };
    }
    const url = el('input', { class: 'input', type: 'text', placeholder: t('camera.ruleForm.webhookUrlPlaceholder'), 'aria-label': t('camera.ruleForm.webhookUrl') });
    url.value = typeof base.url === 'string' ? base.url : '';
    const secret = el('input', { class: 'input', type: 'text', placeholder: t('camera.ruleForm.webhookSecretPlaceholder'), 'aria-label': t('camera.ruleForm.webhookSecret'), autocomplete: 'off' });
    secret.value = typeof base.secret === 'string' ? base.secret : '';
    const timeout = el('input', { class: 'input', type: 'number', min: '0.5', max: '30', step: '0.5', 'aria-label': t('camera.ruleForm.webhookTimeoutAria'), title: t('camera.ruleForm.webhookTimeoutTitle') });
    timeout.value = String(typeof base.timeout_seconds === 'number' ? base.timeout_seconds : 10);
    const allowPrivate = el('input', { type: 'checkbox', title: t('camera.ruleForm.allowPrivateTitle') });
    allowPrivate.checked = base.allow_private === true;

    /* headers as key/value rows (default Content-Type: application/json) */
    const headerRows = []; // { row, key, val }
    const headersBox = el('div', { class: 'nvx-headers-box' });
    const initialHeaders = (base.headers && typeof base.headers === 'object' && !Array.isArray(base.headers))
      ? Object.entries(base.headers)
      : [['Content-Type', 'application/json']];
    function addHeaderRow(k, v) {
      const key = el('input', { class: 'input', type: 'text', placeholder: t('camera.ruleForm.headerPlaceholder'), 'aria-label': t('camera.ruleForm.headerName') });
      key.value = k || '';
      const val = el('input', { class: 'input', type: 'text', placeholder: t('camera.ruleForm.valuePlaceholder'), 'aria-label': t('camera.ruleForm.headerValue') });
      val.value = v || '';
      const rm = el('button', { class: 'btn btn-icon', type: 'button', title: t('camera.ruleForm.removeHeader') }, [icon('close', 13)]);
      const row = el('div', { class: 'nvx-range-row' }, [key, val, rm]);
      rm.addEventListener('click', () => {
        const i = headerRows.findIndex((r) => r.row === row);
        if (i >= 0) headerRows.splice(i, 1);
        row.remove();
      });
      headerRows.push({ row, key, val });
      headersBox.append(row);
    }
    for (const [k, v] of initialHeaders) addHeaderRow(k, v);
    const addHeaderBtn = el('button', { class: 'btn btn-ghost btn-sm', type: 'button' }, [t('camera.ruleForm.addHeader')]);
    addHeaderBtn.addEventListener('click', () => addHeaderRow('', ''));

    return {
      node: el('div', { class: 'nvx-webhook-cfg' }, [
        field(t('camera.ruleForm.webhookUrl'), url),
        el('div', { class: 'nvx-section', style: 'margin-top:6px;' }, [
          el('div', { class: 'nvx-label' }, [t('camera.ruleForm.headersLabel')]),
          headersBox,
          addHeaderBtn,
        ]),
        el('div', { class: 'nvx-webhook-line' }, [
          field(t('camera.ruleForm.webhookSecret'), secret, t('camera.ruleForm.webhookSecretHint')),
          field(t('camera.ruleForm.webhookTimeout'), timeout, t('camera.ruleForm.webhookTimeoutHint')),
          el('label', { class: 'nvx-check-row' }, [
            el('span', { class: 'nvx-switch' }, [allowPrivate, el('span', { class: 'nvx-switch-ui' })]),
            el('span', {}, [t('camera.ruleForm.allowPrivate')]),
          ]),
        ]),
      ]),
      collect: () => {
        const headers = {};
        for (const r of headerRows) {
          const k = r.key.value.trim();
          if (k) headers[k] = r.val.value;
        }
        const cfg = {
          url: url.value.trim(),
          headers,
          timeout_seconds: parseFloat(timeout.value) || 10,
          allow_private: allowPrivate.checked,
        };
        if (secret.value.trim()) cfg.secret = secret.value.trim();
        return cfg;
      },
    };
  }

  function addActionRow(type, config) {
    const typeSelA = selectControl(ACTION_TYPE_KEYS.map(([v, key]) => [v, t(key)]), type);
    typeSelA.setAttribute('aria-label', t('camera.ruleForm.actionType'));
    const cfgBox = el('div', { class: 'nvx-action-cfg' });
    const rm = el('button', { class: 'btn btn-icon', type: 'button', title: t('camera.ruleForm.removeAction') }, [icon('close', 14)]);
    const row = el('div', { class: 'nvx-action-row' }, [typeSelA, cfgBox, rm]);
    let cfgCtl = buildActionConfig(typeSelA.value, config);
    function renderCfg() {
      cfgCtl = buildActionConfig(typeSelA.value, {});
      cfgBox.replaceChildren(cfgCtl.node);
    }
    typeSelA.addEventListener('change', renderCfg);
    rm.addEventListener('click', () => {
      const i = actionRows.findIndex((r) => r.row === row);
      if (i >= 0) actionRows.splice(i, 1);
      row.remove();
    });
    cfgBox.replaceChildren(cfgCtl.node);
    actionRows.push({ row, typeSel: typeSelA, config: () => cfgCtl.collect() });
    actionsBox.append(row);
  }

  const initActions = (rule && Array.isArray(rule.actions))
    ? rule.actions
    : (isEdit ? [] : [{ type: 'banner', config: {} }]);
  for (const a of initActions) {
    if (a && typeof a === 'object' && a.type) addActionRow(a.type, a.config || {});
  }
  const addActionBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('camera.ruleForm.addAction')]);
  addActionBtn.addEventListener('click', () => addActionRow('banner', {}));
  const actionsSection = el('div', { class: 'nvx-section nvx-field-full' }, [
    el('div', { class: 'nvx-label' }, [t('camera.ruleForm.actionsLabel')]),
    el('div', { class: 'nvx-hint' }, [t('camera.ruleForm.actionsHint')]),
    actionsBox,
    addActionBtn,
  ]);

  /* --- schedule --- */
  const saved = (rule && rule.schedule) || null;
  const hasCustom = !!(saved && ((saved.days && saved.days.length) || (saved.windows && saved.windows.length)));
  const scheduleSel = selectControl([
    ['always', t('camera.ruleForm.scheduleAlways')],
    ['custom', t('camera.ruleForm.scheduleCustom')],
  ], hasCustom ? 'custom' : 'always');

  const selectedDays = new Set((saved && saved.days) || []);
  const daysWrap = el('div', { class: 'nvx-sev-group', style: 'flex-wrap:wrap;' });
  for (const [v, labKey] of DAY_KEYS) {
    const chip = el('button', { class: 'nvx-chip-toggle' + (selectedDays.has(Number(v)) ? ' active' : '') }, [t(labKey)]);
    chip.addEventListener('click', () => {
      const n = Number(v);
      if (selectedDays.has(n)) selectedDays.delete(n);
      else selectedDays.add(n);
      chip.classList.toggle('active');
    });
    daysWrap.append(chip);
  }
  const daysHint = el('div', { class: 'nvx-hint' }, [t('camera.ruleForm.daysHint')]);

  const windowsBox = el('div', { class: 'nvx-device-list', style: 'max-height:none;' });
  const windowRows = [];
  function addWindowRow(startVal, endVal) {
    const start = el('input', { class: 'input', type: 'time' });
    start.value = startVal || '22:00';
    const endInp = el('input', { class: 'input', type: 'time' });
    endInp.value = endVal || '06:00';
    const rm = el('button', { class: 'btn btn-icon', title: t('camera.ruleForm.removeWindow') }, [icon('close')]);
    const row = el('div', { class: 'nvx-range-row' }, [start, el('span', { class: 'nvx-hint' }, [t('camera.ruleForm.to')]), endInp, rm]);
    rm.addEventListener('click', () => {
      const i = windowRows.findIndex((r) => r.row === row);
      if (i >= 0) windowRows.splice(i, 1);
      row.remove();
    });
    windowRows.push({ row, start, end: endInp });
    windowsBox.append(row);
    return row;
  }
  if (saved && Array.isArray(saved.windows)) {
    for (const w of saved.windows) addWindowRow(w.start, w.end);
  }
  const addWinBtn = el('button', { class: 'btn btn-ghost' }, [t('camera.ruleForm.addWindow')]);
  addWinBtn.addEventListener('click', () => addWindowRow());

  const customWrap = el('div', { class: 'nvx-section', style: 'margin-top:0;' }, [
    el('div', { class: 'nvx-label' }, [t('camera.ruleForm.weekdays')]),
    daysWrap,
    daysHint,
    el('div', { class: 'nvx-label', style: 'margin-top:8px;' }, [t('camera.ruleForm.timeWindows')]),
    windowsBox,
    addWinBtn,
  ]);
  function updateScheduleUI() {
    customWrap.style.display = scheduleSel.value === 'custom' ? '' : 'none';
  }
  scheduleSel.addEventListener('change', updateScheduleUI);

  /* --- notes --- */
  const notes = el('textarea', { class: 'input', rows: '3', maxlength: '2000', placeholder: t('camera.ruleForm.notesPlaceholder') });
  notes.value = (rule && rule.notes) || '';

  /* --- type change re-renders the policy-driven sections --- */
  function updateTypeUI() {
    const spec = familySpec(families, typeSel.value);
    typeDesc.textContent = familyDescription(spec);
    const policy = zonePolicy(spec);
    renderParams(typeSel.value);
    renderZonesSection(typeSel.value);
    objectsSection.style.display = policy.watchOnly ? 'none' : '';
    syncZoneSummary();
  }
  typeSel.addEventListener('change', updateTypeUI);

  /* --- issues box --- */
  const issuesBox = el('div', { class: 'nvx-issues', hidden: true });
  function showIssues(issues) {
    const list = Array.isArray(issues) ? issues.filter(Boolean) : [];
    if (!list.length) {
      issuesBox.hidden = true;
      issuesBox.replaceChildren();
      return;
    }
    issuesBox.replaceChildren(
      el('div', { class: 'nvx-issues-title' }, [t('camera.ruleForm.fixIssues')]),
      el('ul', {}, list.map((i) => el('li', {}, [
        el('span', { class: 'nvx-issue-code mono' }, [i.code || 'error']),
        el('span', {}, [i.message || '']),
      ]))),
    );
    issuesBox.hidden = false;
    try { issuesBox.scrollIntoView({ block: 'nearest', behavior: 'smooth' }); } catch { /* noop */ }
  }

  /* --- layout --- */
  const tplBadge = tpl
    ? el('div', { class: 'nvx-pack-badge' }, [
      icon('box', 13),
      el('span', {}, [tpl.pack
        ? t('camera.ruleForm.templateBadgePack', { name: templateLabel(tpl), pack: tpl.pack })
        : t('camera.ruleForm.templateBadge', { name: templateLabel(tpl) })]),
    ])
    : null;

  const content = el('div', {}, [
    tplBadge || '',
    el('div', { class: 'nvx-form-grid' }, [
      el('div', { class: 'nvx-field nvx-field-full' }, [
        el('label', { class: 'nvx-label' }, [t('camera.ruleForm.name')]),
        nameInput,
      ]),
      canPickCamera
        ? el('div', { class: 'nvx-field nvx-field-full' }, [
          el('label', { class: 'nvx-label' }, [t('camera.ruleForm.camera')]),
          cameraSel,
        ])
        : null,
      el('div', { class: 'nvx-field nvx-field-full' }, [
        el('label', { class: 'nvx-label' }, [t('camera.ruleForm.ruleType')]),
        typeSel,
        typeDesc,
      ]),
      zonesBox,
      objectsSection,
      paramsBox,
      field(t('camera.ruleForm.severity'), sevSel),
      el('div', { class: 'nvx-field' }, [
        el('label', { class: 'nvx-label' }, [t('camera.ruleForm.confidence')]),
        conf.node,
      ]),
      field(t('camera.ruleForm.minDuration'), minDur, t('camera.ruleForm.minDurationHint')),
      field(t('camera.ruleForm.cooldown'), cooldown, t('camera.ruleForm.cooldownHint')),
      field(t('camera.ruleForm.mergeWindow'), mergeWin, t('camera.ruleForm.mergeWindowHint')),
      field(t('camera.ruleForm.resolveMode'), resolveSel, t('camera.ruleForm.resolveModeHint')),
      escalationSection,
      actionsSection,
      enabled.node,
      armed.node,
      el('div', { class: 'nvx-field nvx-field-full' }, [
        el('label', { class: 'nvx-label' }, [t('camera.ruleForm.schedule')]),
        scheduleSel,
      ]),
      customWrap,
      el('div', { class: 'nvx-field nvx-field-full' }, [
        el('label', { class: 'nvx-label' }, [t('camera.ruleForm.notes')]),
        notes,
      ]),
      el('div', { class: 'nvx-field nvx-field-full' }, [issuesBox]),
    ].filter(Boolean)),
  ]);

  /* ------------------------------------------------------- validation ---- */

  function buildSchedule() {
    if (scheduleSel.value !== 'custom') return { schedule: null };
    const windows = [];
    let invalid = false;
    for (const r of windowRows) {
      if (!r.start.value && !r.end.value) continue; // fully empty row: ignore
      if (!r.start.value || !r.end.value) { invalid = true; continue; }
      windows.push({ start: r.start.value, end: r.end.value });
    }
    if (invalid) return { error: true };
    return {
      schedule: {
        timezone: 'local',
        days: [...selectedDays].sort((a, b) => a - b),
        windows,
      },
    };
  }

  function buildEscalation() {
    const steps = [];
    for (const r of escalationRows) {
      const after = Math.round(parseFloat(r.after.value) || 0);
      if (!Number.isFinite(after) || after < 1 || after > 86400) return { error: true };
      steps.push({ after_seconds: after, severity: r.sev.value });
    }
    steps.sort((a, b) => a.after_seconds - b.after_seconds);
    return { escalation: steps };
  }

  function parseNonNegative(input, label, code, issues, max = 86400) {
    const raw = input.value.trim();
    const n = raw === '' ? NaN : Number(raw);
    if (!Number.isFinite(n) || n < 0 || n > max) {
      issues.push({ code, message: t('camera.ruleForm.issueNumberRange', { label, max }) });
      return 0;
    }
    return n;
  }

  function validateZones() {
    const policy = zonePolicyNow();
    if (policy.watchOnly) return { zones: [], issues: [] };
    const zonesNow = currentZones().map((z) => zoneApiJson(z));
    const issues = [];
    const matching = zonesNow.filter((z) => policy.kinds.includes(z.kind)).length;
    const kindsText = policy.kinds.join(' or ');
    if (matching < policy.minCount) {
      issues.push({
        code: 'rule.zone_required',
        message: t('camera.ruleForm.issueZoneRequired', { min: policy.minCount, kinds: kindsText }),
      });
    }
    if (matching > policy.maxCount) {
      issues.push({
        code: 'rule.zone_limit',
        message: t('camera.ruleForm.issueZoneMax', { max: policy.maxCount, kinds: kindsText }),
      });
    }
    if (zonesNow.length > 16) {
      issues.push({ code: 'rule.zone_limit', message: t('camera.ruleForm.issueZoneTotal') });
    }
    return { zones: zonesNow, issues };
  }

  function validateActions() {
    const issues = [];
    const rows = actionRows.map((r) => ({ type: r.typeSel.value, config: r.config() }));
    for (const r of rows) {
      if (r.type === 'webhook') {
        const url = r.config.url || '';
        if (!url) {
          issues.push({ code: 'rule.action_invalid', message: t('camera.ruleForm.issueWebhookUrlNeeded') });
        } else if (!/^https?:\/\//i.test(url)) {
          issues.push({ code: 'rule.action_invalid', message: t('camera.ruleForm.issueWebhookUrlScheme') });
        }
        const timeoutVal = r.config.timeout_seconds;
        if (!Number.isFinite(timeoutVal) || timeoutVal < 0.5 || timeoutVal > 30) {
          issues.push({ code: 'rule.action_invalid', message: t('camera.ruleForm.issueWebhookTimeout') });
        }
      }
    }
    return { actions: rows, issues };
  }

  function buildData() {
    const issues = [];
    const name = nameInput.value.trim();
    if (!name || name.length > 120) {
      issues.push({ code: 'rule.name_invalid', message: t('camera.ruleForm.issueName') });
    }
    const camId = currentCameraId();
    if (!camId) {
      issues.push({ code: 'rule.camera_missing', message: t('camera.ruleForm.issueCameraMissing') });
    }
    const sched = buildSchedule();
    if (sched.error) {
      issues.push({ code: 'rule.schedule_invalid', message: t('camera.ruleForm.issueSchedule') });
    }
    const ladder = buildEscalation();
    if (ladder.error) {
      issues.push({ code: 'rule.escalation_invalid', message: t('camera.ruleForm.issueEscalation') });
    }

    const type = typeSel.value;
    const minDurVal = parseNonNegative(minDur, t('camera.ruleForm.minDuration'), 'rule.duration_invalid', issues);
    const cooldownVal = parseNonNegative(cooldown, t('camera.ruleForm.cooldown'), 'rule.cooldown_invalid', issues);
    const mergeVal = parseNonNegative(mergeWin, t('camera.ruleForm.mergeWindow'), 'rule.cooldown_invalid', issues, 3600);
    if (Number.isFinite(mergeVal) && mergeVal > 3600) {
      issues.push({ code: 'rule.cooldown_invalid', message: t('camera.ruleForm.issueMergeRange') });
    }
    if ((type === 'dwell' || type === 'absence') && Number.isFinite(minDurVal) && minDurVal < 1) {
      issues.push({ code: 'rule.duration_invalid', message: t('camera.ruleForm.issueDurationMin', { type: familyLabel(type, type) }) });
    }

    const zoneCheck = validateZones();
    issues.push(...zoneCheck.issues);
    issues.push(...paramsCtl.validate());
    const actionCheck = validateActions();
    issues.push(...actionCheck.issues);

    if (issues.length) {
      showIssues(issues);
      return null;
    }
    showIssues([]);

    const policy = zonePolicyNow();
    const ruleData = {
      name,
      type,
      camera_id: camId,
      objects: policy.watchOnly ? [] : [...selectedObjects],
      objects_match: (rule && rule.objects_match) || 'any',
      confidence: parseFloat(conf.input.value),
      min_duration_seconds: minDurVal,
      cooldown_seconds: cooldownVal,
      merge_window_seconds: mergeVal,
      severity: sevSel.value,
      resolve_mode: resolveSel.value,
      escalation: ladder.escalation,
      enabled: enabled.input.checked,
      armed: armed.input.checked,
      schedule: sched.schedule,
      zones: zoneCheck.zones,
      params: paramsCtl.collect(),
      actions: actionCheck.actions,
      notes: notes.value,
    };
    /* Capability-pack provenance: sent along so it round-trips once the
       backend lands; unknown keys are rejected until then (rules.js retries
       without them). */
    if (isEdit) {
      if (rule.pack_id) ruleData.pack_id = rule.pack_id;
      if (rule.template_id) ruleData.template_id = rule.template_id;
    }
    return ruleData;
  }

  async function submit(close, btn) {
    const data = buildData();
    if (!data) return false;

    const original = btn ? btn.textContent : '';
    if (btn) {
      btn.disabled = true;
      btn.textContent = t('camera.common.saving');
    }
    let ok = false;
    try {
      ok = (await onSave(data)) === true;
    } catch (err) {
      ok = false;
      const details = err && err.details;
      const serverIssues = details && Array.isArray(details.issues) ? details.issues : [];
      showIssues(serverIssues);
      if (!serverIssues.length) {
        try { toast(apiErrorText(err), 'error'); } catch { /* noop */ }
      }
    }
    if (btn) {
      btn.disabled = false;
      btn.textContent = original;
    }
    if (ok) close();
    return ok;
  }

  function destroy() {
    formDestroyed = true;
  }

  updateTypeUI();
  updateScheduleUI();
  if (autoDrawZones) {
    setTimeout(() => {
      if (!formDestroyed && drawBtn && drawBtn.isConnected) drawBtn.click();
    }, 80);
  }

  return {
    node: content,
    title: isEdit
      ? t('camera.ruleForm.titleEdit', { name: rule.name })
      : (tpl ? t('camera.ruleForm.titleFromTemplate', { name: templateLabel(tpl) }) : t('camera.ruleForm.titleNew')),
    saveLabel: isEdit ? t('camera.ruleForm.saveChanges') : t('camera.ruleForm.createRule'),
    submit,
    destroy,
  };
}
