// Camera workspace — Rules panel.
//
// The panel manages this camera's rules (list, enabled/armed switches, edit
// params via ruleFormModal, delete, template picker). Drawing/editing zones
// happens on the camera's MAIN picture (the full-size snapshot stage owned by
// pages/camera.js): selecting a rule or a template first, then drawing with
// tools restricted by that family's ZoneSpec policy. The rule form modal no
// longer embeds a canvas — its zones button calls back into this panel which
// hides the modal, opens the picture stage, and returns the drawn zones.
//
// Deep links: ?panel=rules&draw=1&template=<id> (opens the prefilled form and
// immediately enters picture drawing), ?panel=rules&rule=<id>&draw=1 (edits
// that rule's zones on the picture).

import { t } from '../i18n.js';
import { el, icon, toast, confirmDialog } from '../ui.js';
import { api, mediaUrl } from '../api.js';
import { state, setState } from '../state.js';
import { ruleFormModal, openModal } from './modal.js';
import { ZoneDrawEditor } from './draw.js';
import {
  fetchFamilySpecs, fetchTemplates, familySpec, zonePolicy,
} from './paramFields.js';
import {
  familyLabel, templateLabel, severityLabel, apiErrorText,
  revHeaders, patchRule, reloadRulesState,
} from './cameraShared.js';

/**
 * @param {object} ctx { cameraId, getCamera(), getCameras(), getDrawHost(),
 *                       setDrawingActive(active) }
 * @returns {{ root, applyParams(params), onShow(), onHide(), cancelDrawing(),
 *             setCamera(cam), destroy() }}
 */
export function createRulesPanel(ctx) {
  const cameraId = ctx.cameraId;
  let cam = typeof ctx.getCamera === 'function' ? ctx.getCamera() : ctx.camera;
  let destroyed = false;
  let loaded = false;
  let loadError = null;

  let families = [];
  let templates = [];
  let modelClasses = [];
  let camRules = [];
  let selectedRuleId = null;

  let editor = null;           // active ZoneDrawEditor on the main picture
  let editorEpoch = 0;
  let finishedEdits = null;
  let draftResolve = null;     // pending onDrawZones promise resolver

  let listEl = null;
  let hintEl = null;
  let headerEl = null;
  let rootBuilt = false;

  let pendingDraw = false;
  let pendingTemplateId = null;
  let pendingRuleId = null;
  let pendingNew = false;
  let lastAppliedKey = '';

  const root = el('div', { class: 'cam-rules' });

  /* ---- data loading ---- */

  async function loadData() {
    loadError = null;
    const results = await Promise.allSettled([
      api.get('/rules'),
      fetchFamilySpecs(),
      fetchTemplates(),
      api.get('/system/info'),
    ]);
    if (destroyed) return;

    if (results[0].status === 'fulfilled') {
      const items = (results[0].value && results[0].value.items) || [];
      setState({ rules: items });
      camRules = items.filter((r) => r && r.camera_id === cameraId);
    } else {
      const fallback = Array.isArray(state.rules) ? state.rules : [];
      camRules = fallback.filter((r) => r && r.camera_id === cameraId);
      if (!fallback.length) loadError = apiErrorText(results[0].reason);
    }

    families = results[1].status === 'fulfilled' ? (results[1].value.families || []) : [];
    templates = results[2].status === 'fulfilled' ? (results[2].value.items || []) : [];
    modelClasses = results[3].status === 'fulfilled'
      ? ((results[3].value && results[3].value.model && results[3].value.model.classes) || [])
      : [];

    loaded = true;
    buildUi();
    consumePendingParams();
  }

  async function refreshRules() {
    try {
      const items = await reloadRulesState();
      if (destroyed) return;
      camRules = (Array.isArray(items) ? items : []).filter((r) => r && r.camera_id === cameraId);
      if (selectedRuleId && !camRules.some((r) => r.id === selectedRuleId)) selectedRuleId = null;
      renderList();
    } catch (err) {
      if (!destroyed) toast(apiErrorText(err), 'error');
    }
  }

  function mergeRuleLocal(updated) {
    if (!updated || !updated.id) return;
    camRules = camRules.map((r) => (r.id === updated.id ? updated : r));
    const all = (state.rules || []).slice();
    const i = all.findIndex((r) => r && r.id === updated.id);
    if (i >= 0) all[i] = updated;
    else all.push(updated);
    setState({ rules: all });
  }

  /* ---- UI build ---- */

  function buildUi() {
    if (rootBuilt) return;
    rootBuilt = true;
    root.replaceChildren();

    const newBtn = el('button', {
      class: 'btn btn-primary btn-sm',
      type: 'button',
      title: t('camera.rules.newRuleHint'),
    }, [icon('plus', 14), el('span', {}, [t('camera.rules.newRule')])]);
    newBtn.addEventListener('click', openTemplatePicker);

    headerEl = el('div', { class: 'cam-rules-head' }, [
      el('div', { class: 'cam-rules-title' }, [t('camera.rules.title')]),
      el('span', { class: 'flex-spacer' }),
      newBtn,
    ]);

    hintEl = el('div', { class: 'nvx-hint cam-rules-hint' }, [t('camera.rules.drawHint')]);

    listEl = el('div', { class: 'cam-rules-list' });

    const wrap = el('div', { class: 'cam-rules-wrap' }, [
      headerEl,
      hintEl,
      el('div', { class: 'cam-rules-list-head' }, [t('camera.rules.listTitle')]),
      listEl,
    ]);
    root.replaceChildren(wrap);

    renderList();
  }

  function renderLoading() {
    root.replaceChildren(el('div', { class: 'cam-panel-loading' }, [
      el('span', { class: 'spinner' }), el('span', {}, [t('camera.common.loading')]),
    ]));
  }

  /* ---- family policy helpers ------------------------------------------ */

  function specForType(type) {
    return familySpec(families, type);
  }

  function policyForSpec(spec) {
    const policy = zonePolicy(spec);
    const kinds = policy.watchOnly ? [] : policy.kinds.slice();
    return { ...policy, kinds };
  }

  function policyHint(spec, policy) {
    if (!spec) return t('camera.rules.drawHint');
    const familyId = spec.id || spec.type || '';
    const family = familyLabel(familyId, familyId || null);
    if (policy.watchOnly || !policy.kinds.length) {
      return t('camera.rules.policyNoZones', { family });
    }
    const kinds = policy.kinds.map((k) => t(`camera.draw.tool.${k}`)).join(' / ');
    if (policy.optional) return t('camera.rules.policyOptional', { family, kinds });
    return t('camera.rules.policyRequired', { family, kinds, min: policy.minCount, max: policy.maxCount });
  }

  function setHint(text) {
    if (hintEl) hintEl.textContent = text;
  }

  /* ---- main-picture drawing stage ------------------------------------- */

  function drawHost() {
    return typeof ctx.getDrawHost === 'function' ? ctx.getDrawHost() : null;
  }

  function setStageActive(active) {
    if (typeof ctx.setDrawingActive === 'function') {
      try { ctx.setDrawingActive(active); } catch { /* noop */ }
    }
  }

  function destroyStageEditor() {
    if (editor) {
      const inst = editor;
      editor = null;
      try { inst.destroy(); } catch { /* noop */ }
    }
    const host = drawHost();
    if (host) {
      try { host.replaceChildren(); } catch { /* noop */ }
    }
  }

  function createStageEditor(opts = {}) {
    const host = drawHost();
    if (!host) return null;
    destroyStageEditor();
    host.replaceChildren();
    let inst = null;
    const defaultClose = () => handleStageClosed(inst);
    inst = new ZoneDrawEditor(host, {
      camera: cam,
      rules: opts.rules || camRules,
      imageUrl: mediaUrl(`/cameras/${encodeURIComponent(cameraId)}/snapshot.jpg`, {
        overlay: '0',
        _: Date.now(),
      }),
      onChange: opts.onChange || ((edits) => {
        finishedEdits = Array.isArray(edits) ? edits : [];
      }),
      onClose: opts.onClose || defaultClose,
      onNoChangesSave: typeof opts.onNoChangesSave === 'function' ? opts.onNoChangesSave : null,
    });
    editor = inst;
    if (opts.hideDeleteRule && inst.deleteRuleBtn) inst.deleteRuleBtn.style.display = 'none';
    if (opts.saveLabel && inst.saveBtn) inst.saveBtn.textContent = opts.saveLabel;
    if (opts.policy && typeof inst.setPolicy === 'function') {
      inst.setPolicy(opts.policy, {
        ruleId: Object.prototype.hasOwnProperty.call(opts, 'metaRuleId') ? opts.metaRuleId : null,
        countAll: Boolean(opts.countAll),
      });
    }
    setStageActive(true);
    requestAnimationFrame(() => {
      if (editor === inst && typeof inst.resize === 'function') {
        try { inst.resize(); } catch { /* noop */ }
      }
    });
    return inst;
  }

  /** Persistent rule-zone editing closed (save or cancel). */
  async function handleStageClosed(inst) {
    if (editor !== inst) return;
    editor = null;
    setStageActive(false);
    const host = drawHost();
    if (host) {
      try { host.replaceChildren(); } catch { /* noop */ }
    }
    const edits = finishedEdits || [];
    finishedEdits = null;
    selectedRuleId = null;
    setHint(t('camera.rules.drawHint'));
    const epoch = ++editorEpoch;
    if (edits.length) {
      let firstErr = null;
      for (const edit of edits) {
        const rule = camRules.find((r) => r && r.id === edit.ruleId);
        const data = { zones: edit.zones };
        try {
          const updated = await patchRule(edit.ruleId, data, revHeaders(rule));
          if (updated && updated.id) mergeRuleLocal(updated);
        } catch (err) {
          if (!firstErr) firstErr = err;
        }
      }
      if (destroyed || epoch !== editorEpoch) return;
      if (firstErr) toast(apiErrorText(firstErr), 'error');
      else toast(t('camera.rules.zonesSaved'), 'success');
    }
    if (destroyed || epoch !== editorEpoch) return;
    try {
      const items = await reloadRulesState();
      if (destroyed || epoch !== editorEpoch) return;
      camRules = (Array.isArray(items) ? items : []).filter((r) => r && r.camera_id === cameraId);
    } catch {
      // Keep the in-memory list; zones were already patched above.
    }
    if (destroyed || epoch !== editorEpoch) return;
    renderList();
  }

  /** Enter picture-stage editing for an existing rule's zones. */
  function enterRuleDraw(ruleId) {
    if (destroyed) return;
    const rule = camRules.find((r) => r && r.id === ruleId);
    if (!rule) return;
    const spec = specForType(rule.type);
    const policy = policyForSpec(spec);
    if (policy.watchOnly || !policy.kinds.length) {
      // This family needs no drawn zones: selecting just explains the policy.
      if (editor) destroyStageEditor();
      setStageActive(false);
      selectedRuleId = ruleId;
      setHint(policyHint(spec, policy));
      renderList();
      return;
    }
    selectedRuleId = ruleId;
    finishedEdits = null;
    setHint(policyHint(spec, policy));
    const inst = createStageEditor({
      rules: camRules,
      policy,
      metaRuleId: ruleId,
      saveLabel: t('camera.rules.saveZones'),
    });
    if (inst && typeof inst.selectRule === 'function') inst.selectRule(ruleId);
    renderList();
  }

  /**
   * Draw zones for the rule form modal (draft rule '__draft__'): hides the
   * modal while the user draws on the camera picture; resolves with the
   * drawn zones on save, or null when cancelled.
   */
  function drawZonesForForm({ type, zones }) {
    return new Promise((resolve) => {
      const host = drawHost();
      if (!host) {
        resolve(null);
        return;
      }
      const prevSelected = selectedRuleId;
      selectedRuleId = null;
      destroyStageEditor();
      finishedEdits = null;
      const spec = specForType(type);
      const policy = policyForSpec(spec);
      setHint(policyHint(spec, policy));
      const draftZones = Array.isArray(zones) ? zones : [];
      const draftRules = [{
        id: '__draft__',
        name: t('camera.ruleForm.ruleZonesDraft'),
        zones: draftZones,
      }];
      let result = null;
      let inst = null;
      draftResolve = (value) => {
        draftResolve = null;
        resolve(value);
      };
      inst = createStageEditor({
        rules: draftRules,
        policy,
        metaRuleId: '__draft__',
        hideDeleteRule: true,
        saveLabel: t('camera.ruleForm.applyZonesBtn'),
        onChange: (edits) => {
          if (Array.isArray(edits) && edits[0] && Array.isArray(edits[0].zones)) {
            result = edits[0].zones;
          }
        },
        onNoChangesSave: (zs) => {
          result = Array.isArray(zs) ? zs : [];
        },
        onClose: () => {
          if (editor === inst) editor = null;
          setStageActive(false);
          const hostNow = drawHost();
          if (hostNow) {
            try { hostNow.replaceChildren(); } catch { /* noop */ }
          }
          selectedRuleId = prevSelected;
          setHint(t('camera.rules.drawHint'));
          renderList();
          const finish = draftResolve;
          draftResolve = null;
          if (finish) finish(result);
        },
      });
      if (!inst) {
        selectedRuleId = prevSelected;
        setStageActive(false);
        const finish = draftResolve;
        draftResolve = null;
        if (finish) finish(null);
        return;
      }
      if (draftZones.length && typeof inst.selectRule === 'function') {
        inst.selectRule('__draft__');
      } else if (typeof inst.startDrawing === 'function') {
        const allowed = (policy.kinds || []).filter((k) => ['polygon', 'rectangle', 'line', 'point'].includes(k));
        inst.startDrawing(allowed[0] || 'polygon');
      }
    });
  }

  /** Exit picture drawing (panel hidden / switched / mode changed). */
  function cancelDrawing() {
    finishedEdits = null;
    if (editor) {
      destroyStageEditor();
    }
    setStageActive(false);
    selectedRuleId = null;
    setHint(t('camera.rules.drawHint'));
    if (!destroyed) renderList();
    const finish = draftResolve;
    draftResolve = null;
    if (finish) finish(null);
  }

  /* ---- rule list ---- */

  function renderList() {
    if (!listEl) return;
    listEl.replaceChildren();
    if (loadError) {
      const retry = el('button', { class: 'btn btn-sm', type: 'button' }, [t('camera.common.retry')]);
      retry.addEventListener('click', () => {
        loadError = null;
        renderList();
        loadData();
      });
      listEl.append(el('div', { class: 'cam-panel-empty' }, [
        icon('warning', 22), el('div', {}, [loadError]), retry,
      ]));
      return;
    }
    if (!camRules.length) {
      const newBtn = el('button', { class: 'btn btn-sm', type: 'button' }, [icon('plus', 13), el('span', {}, [t('camera.rules.newRule')])]);
      newBtn.addEventListener('click', openTemplatePicker);
      listEl.append(el('div', { class: 'cam-panel-empty' }, [
        icon('rules', 22),
        el('div', {}, [t('camera.rules.noRules')]),
        el('div', { class: 'nvx-hint' }, [t('camera.rules.noRulesHint')]),
        newBtn,
      ]));
      return;
    }
    const sorted = camRules.slice().sort((a, b) => String(a.name || '').localeCompare(String(b.name || '')));
    for (const rule of sorted) listEl.append(ruleRow(rule));
  }

  function severityBadge(sev) {
    const s = ['info', 'low', 'medium', 'high', 'critical'].includes(sev) ? sev : 'medium';
    return el('span', { class: `chip sev-${s} cam-rule-sev` }, [severityLabel(s)]);
  }

  function selectRule(ruleId) {
    if (selectedRuleId === ruleId) {
      if (editor) {
        // Toggle off: _cancel confirms discard when there are unsaved edits.
        try { editor._cancel(); } catch { cancelDrawing(); }
      } else {
        selectedRuleId = null;
        setHint(t('camera.rules.drawHint'));
        renderList();
      }
      return;
    }
    enterRuleDraw(ruleId);
  }

  function ruleRow(rule) {
    const selected = selectedRuleId === rule.id;
    const zones = Array.isArray(rule.zones) ? rule.zones.length : 0;
    const sev = rule.severity || 'medium';

    const main = el('div', {
      class: 'cam-rule-main',
      role: 'button',
      tabindex: '0',
      title: t('camera.rules.selectHint'),
    }, [
      el('div', { class: 'cam-rule-title-line' }, [
        severityBadge(sev),
        el('span', { class: 'cam-rule-name' }, [rule.name || rule.id]),
      ]),
      el('div', { class: 'cam-rule-meta' }, [
        el('span', { class: 'nvx-kbadge' }, [familyLabel(rule.type, rule.type)]),
        el('span', { class: 'cam-rule-zones' }, [t('camera.rules.zoneCount', { n: zones })]),
        rule.template_id ? el('span', { class: 'nvx-kbadge pack' }, [t('camera.rules.fromTemplate')]) : null,
      ].filter(Boolean)),
    ]);
    const onMain = () => selectRule(rule.id);
    main.addEventListener('click', onMain);
    main.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        onMain();
      }
    });

    const enabledInput = el('input', {
      type: 'checkbox',
      title: rule.enabled !== false ? t('camera.rules.disableRule') : t('camera.rules.enableRule'),
      'aria-label': t('camera.rules.enabledLabel'),
    });
    enabledInput.checked = rule.enabled !== false;
    enabledInput.addEventListener('change', () => toggleRuleField(rule, 'enabled', enabledInput));

    const armedInput = el('input', {
      type: 'checkbox',
      title: rule.armed ? t('camera.rules.disarmRule') : t('camera.rules.armRule'),
      'aria-label': t('camera.rules.armedLabel'),
    });
    armedInput.checked = !!rule.armed;
    armedInput.addEventListener('change', () => toggleRuleField(rule, 'armed', armedInput));

    const switches = el('div', { class: 'cam-rule-switches' }, [
      el('label', { class: 'nvx-switch-cell' }, [
        el('span', { class: 'nvx-switch' }, [enabledInput, el('span', { class: 'nvx-switch-ui' })]),
        el('span', {}, [t('camera.rules.enabledLabel')]),
      ]),
      el('label', { class: 'nvx-switch-cell' }, [
        el('span', { class: 'nvx-switch' }, [armedInput, el('span', { class: 'nvx-switch-ui' })]),
        el('span', {}, [t('camera.rules.armedLabel')]),
      ]),
    ]);

    const editZonesBtn = el('button', {
      class: 'btn btn-icon btn-ghost',
      type: 'button',
      title: t('camera.rules.editZonesTitle'),
      'aria-label': t('camera.rules.editZones'),
    }, [icon('layers', 14)]);
    editZonesBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (selectedRuleId === rule.id && editor) {
        if (editor.canvas) {
          try { editor.canvas.focus({ preventScroll: true }); } catch { /* noop */ }
        }
      } else {
        selectRule(rule.id);
      }
    });

    const editBtn = el('button', {
      class: 'btn btn-icon btn-ghost',
      type: 'button',
      title: t('camera.rules.edit'),
      'aria-label': t('camera.rules.edit'),
    }, [icon('pencil', 14)]);
    editBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      editRule(rule);
    });

    const delBtn = el('button', {
      class: 'btn btn-icon btn-ghost',
      type: 'button',
      title: t('camera.rules.delete'),
      'aria-label': t('camera.rules.delete'),
    }, [icon('trash', 14)]);
    delBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      deleteRule(rule);
    });

    return el('div', {
      class: 'cam-rule-row' + (selected ? ' selected' : ''),
      dataset: { ruleId: rule.id },
    }, [
      main,
      el('div', { class: 'cam-rule-foot' }, [
        switches,
        el('span', { class: 'flex-spacer' }),
        el('div', { class: 'cam-rule-actions' }, [editZonesBtn, editBtn, delBtn]),
      ]),
    ]);
  }

  /* ---- mutations ---- */

  async function toggleRuleField(rule, field, input) {
    input.disabled = true;
    try {
      const updated = await patchRule(rule.id, { [field]: input.checked }, revHeaders(rule));
      if (updated && updated.id) mergeRuleLocal(updated);
      else rule[field] = input.checked;
      let msg;
      if (field === 'enabled') {
        msg = input.checked
          ? t('camera.rules.ruleEnabled', { name: rule.name })
          : t('camera.rules.ruleDisabled', { name: rule.name });
      } else {
        msg = input.checked
          ? t('camera.rules.ruleArmed', { name: rule.name })
          : t('camera.rules.ruleDisarmed', { name: rule.name });
      }
      toast(msg, 'success');
      renderList();
    } catch (err) {
      input.checked = !input.checked;
      input.disabled = false;
      toast(apiErrorText(err), 'error');
    }
  }

  function openRuleForm({ rule = null, template = null, zones = null, autoDrawZones = false } = {}) {
    ruleFormModal({
      camera: cam,
      cameras: null, // camera workspace -> camera is fixed/preselected
      rule,
      zones,
      template,
      families,
      modelClasses,
      onDrawZones: drawZonesForForm,
      autoDrawZones,
      onSave: async (data) => {
        if (rule && rule.id) {
          const updated = await patchRule(rule.id, data, revHeaders(rule));
          if (updated && updated.id) mergeRuleLocal(updated);
          toast(t('camera.rules.ruleUpdated', { name: data.name }), 'success');
        } else {
          await api.post('/rules', data);
          toast(t('camera.rules.ruleCreated', { name: data.name }), 'success');
        }
        await refreshRules();
        return true;
      },
    });
  }

  function editRule(rule) {
    openRuleForm({ rule });
  }

  async function deleteRule(rule) {
    const ok = await confirmDialog(
      t('camera.rules.deleteConfirm', { name: rule.name || rule.id }),
      {
        title: t('camera.rules.deleteTitle'),
        confirmText: t('camera.rules.delete'),
        cancelText: t('camera.common.cancel'),
        danger: true,
      },
    );
    if (!ok || destroyed) return;
    try {
      await api.del(`/rules/${encodeURIComponent(rule.id)}`);
      toast(t('camera.rules.ruleDeleted', { name: rule.name || rule.id }), 'success');
      if (selectedRuleId === rule.id) {
        if (editor) destroyStageEditor();
        setStageActive(false);
        selectedRuleId = null;
        setHint(t('camera.rules.drawHint'));
      }
      await refreshRules();
    } catch (err) {
      toast(apiErrorText(err), 'error');
    }
  }

  /* ---- template picker ---- */

  async function openTemplatePicker() {
    if (destroyed) return;
    if (!templates.length) {
      try {
        const res = await fetchTemplates();
        templates = res.items || [];
      } catch {
        templates = [];
      }
    }
    const content = el('div', { class: 'cam-tpl-picker' });
    content.append(el('div', { class: 'nvx-hint' }, [t('camera.rules.templatePickerHint')]));

    const blankCard = el('div', { class: 'cam-tpl-card' }, [
      el('div', { class: 'cam-tpl-head' }, [
        el('span', { class: 'cam-tpl-name' }, [t('camera.rules.blankRule')]),
      ]),
      el('div', { class: 'nvx-hint' }, [t('camera.rules.blankRuleHint')]),
    ]);
    const blankFormBtn = el('button', { class: 'btn btn-primary btn-sm', type: 'button' }, [t('camera.rules.openBlankForm')]);
    blankFormBtn.addEventListener('click', () => {
      if (typeof handle.close === 'function') handle.close();
      openRuleForm({ template: null });
    });
    blankCard.append(el('div', { class: 'cam-tpl-actions' }, [blankFormBtn]));
    content.append(blankCard);

    if (!templates.length) {
      content.append(el('div', { class: 'cam-panel-empty' }, [
        icon('warning', 20), el('div', {}, [t('camera.rules.noTemplates')]),
      ]));
    } else {
      for (const tpl of templates) {
        if (!tpl || !tpl.id) continue;
        const name = templateLabel(tpl);
        const desc = tpl.description || tpl.zone_hint || '';
        const card = el('div', { class: 'cam-tpl-card' }, [
          el('div', { class: 'cam-tpl-head' }, [
            el('span', { class: 'cam-tpl-name' }, [name]),
            el('span', { class: 'nvx-kbadge' }, [familyLabel(tpl.type, tpl.category || tpl.type)]),
            tpl.needs_zone === false ? el('span', { class: 'nvx-kbadge metric' }, [t('camera.rules.noZone')]) : null,
          ].filter(Boolean)),
          desc ? el('div', { class: 'nvx-hint' }, [desc]) : null,
        ].filter(Boolean));
        const useBtn = el('button', { class: 'btn btn-primary btn-sm', type: 'button' }, [
          tpl.needs_zone === false ? t('camera.rules.useTemplate') : t('camera.rules.drawWithTemplate'),
        ]);
        useBtn.addEventListener('click', () => {
          if (typeof handle.close === 'function') handle.close();
          openRuleForm({ template: tpl });
        });
        card.append(el('div', { class: 'cam-tpl-actions' }, [useBtn]));
        content.append(card);
      }
    }

    const handle = openModal({
      title: t('camera.rules.templatePickerTitle'),
      width: '620px',
      content,
      actions: [{ label: t('camera.common.close'), kind: 'ghost' }],
    });
  }

  /* ---- deep links ---- */

  function applyParams(params) {
    if (!params || typeof params.get !== 'function') return;
    const key = params.toString();
    if (key === lastAppliedKey) return;
    lastAppliedKey = key;
    const ruleId = params.get('rule') || null;
    const draw = params.get('draw') === '1';
    const templateId = params.get('template') || null;
    const isNew = params.get('new') === '1';
    if (!loaded) {
      pendingRuleId = ruleId;
      pendingDraw = draw;
      pendingTemplateId = templateId;
      pendingNew = isNew;
      return;
    }
    if (ruleId) {
      if (camRules.some((r) => r && r.id === ruleId)) enterRuleDraw(ruleId);
      return;
    }
    if (templateId) {
      const tpl = templates.find((x) => x && x.id === templateId) || null;
      if (tpl) openRuleForm({ template: tpl, autoDrawZones: draw });
      else toast(t('camera.rules.templateMissing', { id: templateId }), 'warn');
      return;
    }
    if (isNew) {
      // New blank rule: the form picks the family first; its zones button
      // then opens the camera picture for drawing.
      openRuleForm({ template: null });
      return;
    }
    if (draw) {
      // No rule type selected yet: choose a template/family first.
      openTemplatePicker();
    }
  }

  function consumePendingParams() {
    if (!pendingDraw && !pendingTemplateId && !pendingRuleId && !pendingNew) return;
    const p = new URLSearchParams();
    if (pendingRuleId) p.set('rule', pendingRuleId);
    if (pendingDraw) p.set('draw', '1');
    if (pendingTemplateId) p.set('template', pendingTemplateId);
    if (pendingNew) p.set('new', '1');
    pendingRuleId = null;
    pendingDraw = false;
    pendingTemplateId = null;
    pendingNew = false;
    lastAppliedKey = '';
    applyParams(p);
  }

  function onShow() {
    if (destroyed) return;
    if (editor && typeof editor.resize === 'function') {
      requestAnimationFrame(() => {
        if (!destroyed && editor) {
          try { editor.resize(); } catch { /* noop */ }
        }
      });
    }
  }

  function onHide() {
    if (destroyed) return;
    if (editor || selectedRuleId) cancelDrawing();
  }

  function setCamera(next) {
    if (next) cam = next;
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    editorEpoch += 1;
    destroyStageEditor();
    setStageActive(false);
    const finish = draftResolve;
    draftResolve = null;
    if (finish) {
      try { finish(null); } catch { /* noop */ }
    }
    listEl = null;
    hintEl = null;
    headerEl = null;
    root.replaceChildren();
  }

  renderLoading();
  loadData();

  return { root, applyParams, onShow, onHide, cancelDrawing, setCamera, destroy };
}
