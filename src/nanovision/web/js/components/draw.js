/* NanoVision web — on-video zone drawing editor for the live wall.
   Stable exports:
     class ZoneDrawEditor(container, { camera, rules, imageUrl, onChange, onClose })
     drawZoneShape(ctx, zone, w, h, { color, selected }) — shared renderer.

   The editor fills `container` (parent must be position:relative; enforced here).
   All geometry is normalized [0,1] against the snapshot frame; the snapshot is
   drawn with object-fit:cover math and pointer coords are mapped through the
   same transform, so zones always match the live stream framing.

   Explicit buttons only (onChange is never called during free drawing):
     - "Save rule…" with freshly drawn zones  -> opens ruleFormModal
       (components/modal.js) pre-filled with those zones; on save it POSTs
       /rules, refreshes state.rules, then closes the editor.
     - "Save rule…" with edits to existing rules' zones
       -> onChange([{ ruleId, name, zones: [zoneJson...] }, ...]) then onClose().
     - "Delete rule" -> DELETE /rules/{id} for the selected zone's rule,
       refresh state.rules, then onClose().
*/

import { t } from '../i18n.js';
import { el, toast, confirmDialog } from '../ui.js';
import { api } from '../api.js';
import { setState } from '../state.js';
import { ruleFormModal } from './modal.js';
import { apiErrorText } from './cameraShared.js';

let _modelClasses = null;

async function getModelClasses() {
  if (_modelClasses) return _modelClasses;
  try {
    const info = await api.get('/system/info');
    _modelClasses = (info && info.model && Array.isArray(info.model.classes)) ? info.model.classes : [];
  } catch {
    _modelClasses = [];
  }
  return _modelClasses;
}

function refreshRulesState() {
  return api.get('/rules')
    .then((res) => setState({ rules: (res && res.items) || [] }))
    .catch(() => { /* non-fatal */ });
}

function errText(err) {
  return apiErrorText(err);
}

/* ------------------------------------------------------------ utilities ---- */

function clamp(v, a, b) {
  return Math.min(b, Math.max(a, v));
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function round6(v) {
  return Math.round(v * 1e6) / 1e6;
}

function accentColor() {
  try {
    const v = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
    if (v) return v;
  } catch { /* noop */ }
  return '#3b82f6';
}

function hashHue(str) {
  let h = 0;
  const s = String(str);
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
  return h % 360;
}

function ruleColor(ruleId) {
  return `hsl(${hashHue(ruleId)}, 70%, 62%)`;
}

function pointInPolygon(pt, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const pi = pts[i];
    const pj = pts[j];
    if ((pi.y > pt.y) !== (pj.y > pt.y)) {
      const xint = ((pj.x - pi.x) * (pt.y - pi.y)) / (pj.y - pi.y) + pi.x;
      if (pt.x < xint) inside = !inside;
    }
  }
  return inside;
}

function segDistPx(p, a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  let t = len2 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2 : 0;
  t = clamp(t, 0, 1);
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

function cloneZone(z) {
  return {
    ...z,
    points: z.points.map((p) => ({ x: p.x, y: p.y })),
  };
}

/** Plain JSON for a zone (API shape from SPEC §4 models.Zone, minus id). */
function zoneJson(z) {
  const out = {
    name: z.name || t('camera.draw.defaultZoneName'),
    kind: z.kind,
    points: (z.points || []).map((p) => ({ x: round6(p.x), y: round6(p.y) })),
  };
  if (z.kind === 'line') {
    out.direction = z.direction || 'both';
    out.width = typeof z.width === 'number' ? round6(z.width) : 0.02;
  }
  if (z.kind === 'point') {
    out.radius = typeof z.radius === 'number' ? round6(z.radius) : 0.05;
  }
  return out;
}

/* ------------------------------------------------------- shape renderer ---- */

export function drawZoneShape(ctx, zone, w, h, opts = {}) {
  if (!zone || !Array.isArray(zone.points)) return;
  const color = opts.color || '#ffffff';
  const selected = !!opts.selected;
  const dimmed = !!opts.dimmed;
  const pts = zone.points.map((p) => ({ x: p.x * w, y: p.y * h }));

  ctx.save();
  if (dimmed) ctx.globalAlpha = 0.55;
  ctx.strokeStyle = color;
  ctx.lineWidth = selected ? 2.6 : 1.6;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  if (zone.kind === 'polygon' && pts.length >= 3) {
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.closePath();
    ctx.save();
    ctx.globalAlpha *= 0.16;
    ctx.fillStyle = color;
    ctx.fill();
    ctx.restore();
    ctx.stroke();
  } else if (zone.kind === 'rectangle' && pts.length >= 2) {
    const x = Math.min(pts[0].x, pts[1].x);
    const y = Math.min(pts[0].y, pts[1].y);
    const rw = Math.abs(pts[1].x - pts[0].x);
    const rh = Math.abs(pts[1].y - pts[0].y);
    ctx.save();
    ctx.globalAlpha *= 0.16;
    ctx.fillStyle = color;
    ctx.fillRect(x, y, rw, rh);
    ctx.restore();
    ctx.strokeRect(x, y, rw, rh);
  } else if (zone.kind === 'line' && pts.length >= 2) {
    const [a, b] = pts;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
    /* arrowhead at B pointing A -> B */
    const ang = Math.atan2(b.y - a.y, b.x - a.x);
    const hl = 11;
    ctx.beginPath();
    ctx.moveTo(b.x, b.y);
    ctx.lineTo(b.x - hl * Math.cos(ang - 0.45), b.y - hl * Math.sin(ang - 0.45));
    ctx.moveTo(b.x, b.y);
    ctx.lineTo(b.x - hl * Math.cos(ang + 0.45), b.y - hl * Math.sin(ang + 0.45));
    ctx.stroke();
    if (opts.label) {
      const dir = zone.direction || 'both';
      const text = dir === 'a_to_b' ? 'A→B' : dir === 'b_to_a' ? 'B→A' : 'A↔B';
      ctx.font = '600 11px ui-sans-serif, system-ui, sans-serif';
      const tw = ctx.measureText(text).width;
      const lx = clamp(b.x + 8, 2, w - tw - 10);
      const ly = clamp(b.y - 8, 12, h - 6);
      ctx.save();
      ctx.fillStyle = 'rgba(0,0,0,0.65)';
      ctx.fillRect(lx - 4, ly - 11, tw + 8, 15);
      ctx.fillStyle = color;
      ctx.fillText(text, lx, ly);
      ctx.restore();
    }
  } else if (zone.kind === 'point' && pts.length >= 1) {
    const c = pts[0];
    const r = typeof zone.radius === 'number' ? zone.radius : 0.05;
    ctx.beginPath();
    ctx.ellipse(c.x, c.y, r * w, r * h, 0, 0, Math.PI * 2);
    ctx.save();
    ctx.globalAlpha *= 0.18;
    ctx.fillStyle = color;
    ctx.fill();
    ctx.restore();
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(c.x, c.y, 2.6, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  } else if (pts.length) {
    /* degenerate zone: draw the raw polyline so it stays visible/editable */
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.stroke();
  }
  ctx.restore();
}

/* ------------------------------------------------------------- svg icons ---- */

const SVG_NS = 'http://www.w3.org/2000/svg';

function svgEl(children) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.8');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  for (const c of children) svg.append(c);
  return svg;
}

function pathEl(d) {
  const p = document.createElementNS(SVG_NS, 'path');
  p.setAttribute('d', d);
  return p;
}

function circleEl(cx, cy, r) {
  const c = document.createElementNS(SVG_NS, 'circle');
  c.setAttribute('cx', String(cx));
  c.setAttribute('cy', String(cy));
  c.setAttribute('r', String(r));
  return c;
}

function toolSvg(kind) {
  if (kind === 'select') return svgEl([pathEl('M6 4l6 15 2.2-5.8L20 11z')]);
  if (kind === 'polygon') return svgEl([pathEl('M12 3l8 6.5-3 11.5H7L4 9.5z')]);
  if (kind === 'rectangle') return svgEl([pathEl('M4 6h16v12H4z')]);
  if (kind === 'line') return svgEl([pathEl('M5 19L19 5'), pathEl('M13 5h6v6')]);
  return svgEl([circleEl(12, 12, 4.5)]);
}

/* ----------------------------------------------------------- the editor ---- */

const TOOLS = ['select', 'polygon', 'rectangle', 'line', 'point'];

export class ZoneDrawEditor {
  constructor(container, {
    camera = null,
    rules = [],
    imageUrl = null,
    onChange = null,
    onClose = null,
    template = null,
    policy = null,
    onNoChangesSave = null,
  } = {}) {
    this.container = container;
    this.camera = camera;
    this.rules = Array.isArray(rules) ? rules : [];
    this.imageUrl = imageUrl;
    this.onChange = onChange;
    this.onClose = onClose;
    this.onNoChangesSave = onNoChangesSave;
    this.template = template || null;
    this.highlightRuleId = null;
    // Family/template zone policy: restricts the available drawing tools and
    // the maximum zone count, and optionally assigns new zones to an existing
    // rule when editing that rule's zones.
    this.policy = policy || null;
    this.activeRuleId = null;

    this.zones = [];          // working set: existing + newly drawn zones
    this.undoStack = [];
    this.selectedId = null;
    this.hoverId = null;
    this.tool = this.rules.length ? 'select' : (this._allowedKinds()[0] || 'polygon');
    this.pointRadius = 0.08;
    this.lineWidth = 0.02;
    this.pending = null;      // in-progress drawing
    this.drag = null;
    this.destroyed = false;
    this._seq = 1;
    this._newSeq = 1;
    this.img = null;
    this.view = { dx: 0, dy: 0, dw: 0, dh: 0 };
    this.cssW = 0;
    this.cssH = 0;
    this.dpr = 1;

    this._seedExistingZones();
    this._buildDom();
    this._syncToolButtons();
    this._bind();
    this._loadImage();
    this.resize();
    this.updateToolbar();
    this.redraw();
  }

  /* ------------------------------------------------------- policy ------ */

  _allowedKinds() {
    if (this.policy && Array.isArray(this.policy.kinds)) return this.policy.kinds.slice();
    return ['polygon', 'rectangle', 'line', 'point'];
  }

  _isToolAllowed(tool) {
    return tool === 'select' || this._allowedKinds().includes(tool);
  }

  _scopeCount() {
    if (this.activeRuleId) return this.zones.filter((z) => z.ruleId === this.activeRuleId).length;
    if (this.policy && this.policy.countAll) return this.zones.length;
    return this.zones.filter((z) => !z.ruleId).length;
  }

  _canAdd(kind) {
    if (!this._allowedKinds().includes(kind)) {
      const label = t(`camera.draw.tool.${kind}`);
      toast(t('camera.draw.kindNotAllowed', { kind: label }), 'warn');
      return false;
    }
    const max = this.policy && typeof this.policy.maxCount === 'number' ? this.policy.maxCount : 0;
    if (max > 0 && this._scopeCount() >= max) {
      toast(t('camera.draw.zoneLimit', { max }), 'warn');
      return false;
    }
    return true;
  }

  _syncToolButtons() {
    const allowed = this._allowedKinds();
    for (const [name, btn] of this._toolBtns || []) {
      btn.hidden = name !== 'select' && !allowed.includes(name);
    }
  }

  /**
   * Apply/replace the family zone policy.
   * meta.ruleId assigns newly drawn zones to an existing rule (edit mode);
   * meta.countAll makes the max-count check cover every zone in the editor
   * (used by the embedded editor inside the rule form).
   */
  setPolicy(policy, meta = {}) {
    if (this.destroyed) return;
    this.policy = policy || null;
    if (Object.prototype.hasOwnProperty.call(meta, 'ruleId')) {
      this.activeRuleId = meta.ruleId || null;
      this.highlightRuleId = this.activeRuleId;
    }
    if (Object.prototype.hasOwnProperty.call(meta, 'countAll')) {
      this.policy = { ...(this.policy || {}), countAll: Boolean(meta.countAll) };
    }
    this.pending = null;
    if (this.tool !== 'select' && !this._isToolAllowed(this.tool)) {
      this.tool = 'select';
    }
    this._syncToolButtons();
    this.updateToolbar();
    this.redraw();
  }

  /* ---------------------------------------------------------- setup ---- */

  _seedExistingZones() {
    this.initialKeys = new Map();
    for (const rule of this.rules) {
      const zs = Array.isArray(rule.zones) ? rule.zones : [];
      for (const z of zs) {
        this.zones.push({
          id: `x${this._seq++}`,
          name: z.name || t('camera.draw.defaultZoneName'),
          kind: z.kind,
          points: (z.points || []).map((p) => ({ x: Number(p.x), y: Number(p.y) })),
          direction: z.direction || 'both',
          radius: typeof z.radius === 'number' ? z.radius : 0.05,
          width: typeof z.width === 'number' ? z.width : 0.02,
          ruleId: rule.id,
          ruleName: rule.name || rule.id,
          color: ruleColor(rule.id),
        });
      }
      this.initialKeys.set(rule.id, JSON.stringify(zs.map(zoneJson)));
    }
  }

  _buildDom() {
    const pos = getComputedStyle(this.container).position;
    if (pos === 'static' || pos === '') this.container.style.position = 'relative';
    this.container.classList.add('nvx-draw-host');

    this.root = el('div', { class: 'nvx-draw-root' });
    this.canvasWrap = el('div', { class: 'nvx-draw-canvas-wrap' });
    this.canvas = el('canvas', { class: 'nvx-draw-canvas' });
    this.hint = el('div', { class: 'nvx-draw-hint' }, ['']);
    this.canvasWrap.append(this.canvas, this.hint);

    /* toolbar */
    this.toolbar = el('div', { class: 'nvx-draw-toolbar' });

    this.toolsBox = el('div', { class: 'nvx-draw-tools' });
    this._toolBtns = new Map();
    const toolLabels = {
      select: t('camera.draw.tool.select'),
      polygon: t('camera.draw.tool.polygon'),
      rectangle: t('camera.draw.tool.rectangle'),
      line: t('camera.draw.tool.line'),
      point: t('camera.draw.tool.point'),
    };
    for (const tool of TOOLS) {
      const b = el('button', { class: 'nvx-tool', title: toolLabels[tool] }, [toolSvg(tool), el('span', {}, [toolLabels[tool]])]);
      b.addEventListener('click', () => this._setTool(tool));
      this._toolBtns.set(tool, b);
      this.toolsBox.append(b);
    }

    /* direction control (line tool) */
    this.dirBox = el('div', { class: 'nvx-draw-ctl' }, [el('span', {}, [t('camera.draw.direction')])]);
    this.dirSel = el('select', { class: 'input', title: t('camera.draw.directionTitle') });
    for (const [v, labKey] of [
      ['both', 'camera.draw.dirBoth'],
      ['a_to_b', 'camera.draw.dirAToB'],
      ['b_to_a', 'camera.draw.dirBToA'],
    ]) {
      this.dirSel.append(el('option', { value: v }, [t(labKey)]));
    }
    this.dirSel.value = 'both';
    this.dirSel.addEventListener('change', () => {
      const sel = this._selected();
      if (sel && sel.kind === 'line') {
        this._pushUndo();
        sel.direction = this.dirSel.value;
        this.redraw();
      }
    });
    this.dirBox.append(this.dirSel);

    /* radius control (point tool) */
    this.radiusBox = el('div', { class: 'nvx-draw-ctl' }, [el('span', {}, [t('camera.draw.radius')])]);
    this.radiusInput = el('input', { type: 'range', min: '0.01', max: '0.3', step: '0.005', title: t('camera.draw.radiusTitle') });
    this.radiusInput.value = String(this.pointRadius);
    this.radiusVal = el('span', { class: 'nvx-range-val', style: 'min-width:36px;' }, ['0.08']);
    this.radiusInput.addEventListener('input', () => {
      this.pointRadius = parseFloat(this.radiusInput.value);
      this.radiusVal.textContent = this.pointRadius.toFixed(2);
      const sel = this._selected();
      if (sel && sel.kind === 'point') {
        sel.radius = this.pointRadius;
        this.redraw();
      }
    });
    this.radiusBox.append(this.radiusInput, this.radiusVal);

    /* line width control (line tool / selected line) */
    this.widthBox = el('div', { class: 'nvx-draw-ctl' }, [el('span', {}, [t('camera.draw.width')])]);
    this.widthInput = el('input', {
      type: 'range',
      min: '0.005',
      max: '0.12',
      step: '0.005',
      title: t('camera.draw.widthTitle'),
    });
    this.widthInput.value = String(this.lineWidth);
    this.widthVal = el('span', { class: 'nvx-range-val', style: { 'min-width': '36px' } }, ['0.02']);
    this.widthInput.addEventListener('input', () => {
      this.lineWidth = parseFloat(this.widthInput.value);
      this.widthVal.textContent = this.lineWidth.toFixed(2);
      const sel = this._selected();
      if (sel && sel.kind === 'line') {
        sel.width = this.lineWidth;
        this.redraw();
      }
    });
    this.widthBox.append(this.widthInput, this.widthVal);

    /* zone chips */
    this.chips = el('div', { class: 'nvx-draw-chips' });

    /* buttons */
    this.deleteZoneBtn = el('button', {
      class: 'btn btn-ghost',
      type: 'button',
      title: t('camera.draw.deleteZoneTitle'),
      'aria-label': t('camera.draw.deleteZone'),
    }, [t('camera.draw.deleteZone')]);
    this.deleteZoneBtn.addEventListener('click', () => { this._deleteSelectedZone(); });

    this.undoBtn = el('button', { class: 'btn btn-ghost', title: t('camera.draw.undoTitle') }, [t('camera.draw.undo')]);
    this.undoBtn.addEventListener('click', () => this._undo());
    this.clearBtn = el('button', { class: 'btn btn-ghost', title: t('camera.draw.clearTitle') }, [t('camera.draw.clear')]);
    this.clearBtn.addEventListener('click', () => this._clearAll());

    this.deleteRuleBtn = el('button', { class: 'btn btn-danger', title: t('camera.draw.deleteRuleTitle') }, [t('camera.draw.deleteRule')]);
    this.deleteRuleBtn.addEventListener('click', () => this._deleteRule());

    this.cancelBtn = el('button', { class: 'btn btn-ghost' }, [t('camera.common.cancel')]);
    this.cancelBtn.addEventListener('click', () => this._cancel());

    this.saveBtn = el('button', { class: 'btn btn-primary', title: t('camera.draw.saveTitle') }, [t('camera.draw.save')]);
    this.saveBtn.addEventListener('click', () => {
      this._save().catch((err) => {
        try { toast(t('camera.draw.saveFailed', { message: errText(err) }), 'error'); } catch { /* noop */ }
      });
    });

    this.toolbar.append(
      this.toolsBox,
      this.dirBox,
      this.radiusBox,
      this.widthBox,
      this.chips,
      this.deleteZoneBtn,
      this.undoBtn,
      this.clearBtn,
      this.deleteRuleBtn,
      el('span', { class: 'flex-spacer' }),
      this.cancelBtn,
      this.saveBtn,
    );

    this.root.append(this.canvasWrap, this.toolbar);
    // Stop pointer/click gestures from bubbling into the tile's click-to-zoom
    // handler (the editor is mounted inside the tile on the Live wall).
    for (const type of ['click', 'dblclick', 'mousedown', 'pointerdown', 'contextmenu']) {
      this.root.addEventListener(type, (e) => e.stopPropagation());
    }
    this.container.append(this.root);
  }

  _bind() {
    this._onPointerDown = (e) => this._pointerDown(e);
    this._onPointerMove = (e) => this._pointerMove(e);
    this._onPointerUp = (e) => this._pointerUp(e);
    this._onDblClick = () => {
      if (this.pending && this.pending.kind === 'polygon') this._finishPolygon();
    };
    this._onContext = (e) => {
      e.preventDefault();
      if (this.pending && this.pending.kind === 'polygon') this._finishPolygon();
      else if (this.pending) { this.pending = null; this.redraw(); }
    };
    this._onLeave = () => {
      if (!this.pending && !this.drag) {
        this.hoverId = null;
        this.canvas.style.cursor = 'default';
        this.redraw();
      }
    };
    this._onKey = (e) => this._keydown(e);

    this.canvas.addEventListener('pointerdown', this._onPointerDown);
    this.canvas.addEventListener('pointermove', this._onPointerMove);
    this.canvas.addEventListener('pointerup', this._onPointerUp);
    this.canvas.addEventListener('dblclick', this._onDblClick);
    this.canvas.addEventListener('contextmenu', this._onContext);
    this.canvas.addEventListener('pointerleave', this._onLeave);
    window.addEventListener('keydown', this._onKey);

    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(this.canvasWrap);
  }

  _loadImage() {
    if (!this.imageUrl) {
      this.img = null;
      return;
    }
    const img = new Image();
    img.onload = () => {
      if (this.destroyed) return;
      this.img = img;
      this.resize();
    };
    img.onerror = () => {
      this.img = null;
      this.redraw();
    };
    img.src = this.imageUrl;
  }

  /* ------------------------------------------------- coordinate mapping ---- */

  resize() {
    if (this.destroyed) return;
    const rect = this.canvasWrap.getBoundingClientRect();
    this.dpr = window.devicePixelRatio || 1;
    this.cssW = Math.max(20, Math.round(rect.width));
    this.cssH = Math.max(20, Math.round(rect.height));
    this.canvas.width = Math.round(this.cssW * this.dpr);
    this.canvas.height = Math.round(this.cssH * this.dpr);
    this.canvas.style.width = `${this.cssW}px`;
    this.canvas.style.height = `${this.cssH}px`;
    /* object-fit: cover math — snapshot fills the canvas, overflow cropped */
    const iw = this.img ? this.img.naturalWidth : 0;
    const ih = this.img ? this.img.naturalHeight : 0;
    if (iw && ih) {
      const s = Math.max(this.cssW / iw, this.cssH / ih);
      const dw = iw * s;
      const dh = ih * s;
      this.view = { dx: (this.cssW - dw) / 2, dy: (this.cssH - dh) / 2, dw, dh };
    } else {
      this.view = { dx: 0, dy: 0, dw: this.cssW, dh: this.cssH };
    }
    this.redraw();
  }

  _canvasPoint(e) {
    const rect = this.canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  _toNorm(p) {
    const v = this.view;
    return {
      x: clamp((p.x - v.dx) / (v.dw || 1), 0, 1),
      y: clamp((p.y - v.dy) / (v.dh || 1), 0, 1),
    };
  }

  _toCanvas(n) {
    const v = this.view;
    return { x: v.dx + n.x * v.dw, y: v.dy + n.y * v.dh };
  }

  /* --------------------------------------------------------- rendering ---- */

  redraw() {
    if (this.destroyed) return;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.cssW, this.cssH);
    if (this.img) {
      const v = this.view;
      ctx.drawImage(this.img, v.dx, v.dy, v.dw, v.dh);
    } else {
      ctx.fillStyle = '#101418';
      ctx.fillRect(0, 0, this.cssW, this.cssH);
    }
    const sel = this._selected();
    const highlight = this.highlightRuleId;
    const anyFocus = !!sel || (!!highlight && this.zones.some((z) => z.ruleId === highlight));
    for (const z of this.zones) {
      const focused = z.id === this.selectedId || (!!highlight && z.ruleId === highlight);
      drawZoneShape(ctx, z, this.cssW, this.cssH, {
        color: z.color,
        selected: focused,
        dimmed: anyFocus && !focused,
        label: focused || z.id === this.hoverId,
      });
    }
    if (sel) this._drawHandles(ctx, sel);
    this._drawPending(ctx);
    this._updateHint();
  }

  _handles(zone) {
    const pts = zone.points;
    if (zone.kind === 'polygon' || zone.kind === 'line') {
      return pts.map((pt, i) => ({ pt, apply: (q) => { zone.points[i] = { x: q.x, y: q.y }; } }));
    }
    if (zone.kind === 'rectangle' && pts.length >= 2) {
      const [a, b] = pts;
      const mk = (x, y, ox, oy) => ({
        pt: { x, y },
        apply: (q) => {
          zone.points[0] = { x: q.x, y: q.y };
          zone.points[1] = { x: ox, y: oy };
        },
      });
      return [
        mk(a.x, a.y, b.x, b.y),
        mk(b.x, b.y, a.x, a.y),
        mk(a.x, b.y, b.x, a.y),
        mk(b.x, a.y, a.x, b.y),
      ];
    }
    if (zone.kind === 'point' && pts.length >= 1) {
      return [{ pt: pts[0], apply: (q) => { zone.points[0] = { x: q.x, y: q.y }; } }];
    }
    return [];
  }

  _drawHandles(ctx, zone) {
    for (const h of this._handles(zone)) {
      const p = this._toCanvas(h.pt);
      ctx.save();
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = zone.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.rect(p.x - 3.5, p.y - 3.5, 7, 7);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }

  _drawPending(ctx) {
    if (!this.pending) return;
    const pd = this.pending;
    const accent = accentColor();
    if (pd.kind === 'polygon') {
      const pts = pd.points.map((n) => this._toCanvas(n));
      ctx.save();
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      if (pts.length) {
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
        if (pd.cursorCanvas) ctx.lineTo(pd.cursorCanvas.x, pd.cursorCanvas.y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = accent;
        ctx.fill();
      }
      /* snap ring on the first point */
      if (pts.length >= 3 && pd.cursorCanvas && dist(pd.cursorCanvas, pts[0]) < 10) {
        ctx.beginPath();
        ctx.arc(pts[0].x, pts[0].y, 8, 0, Math.PI * 2);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.restore();
    } else if (pd.points.length && pd.cursor) {
      const a = pd.points[0];
      const fake = pd.kind === 'rectangle'
        ? { name: '', kind: 'rectangle', points: [a, pd.cursor] }
        : { name: '', kind: 'line', points: [a, pd.cursor], direction: 'a_to_b' };
      drawZoneShape(ctx, fake, this.cssW, this.cssH, { color: accent, selected: true, label: pd.kind === 'line' });
    } else if (pd.kind === 'point' && pd.cursor) {
      const fake = { name: '', kind: 'point', points: [pd.cursor], radius: this.pointRadius };
      drawZoneShape(ctx, fake, this.cssW, this.cssH, { color: accent, selected: true });
    }
  }

  _updateHint() {
    if (!this.hint) return;
    const hints = {
      select: t('camera.draw.hintSelect'),
      polygon: t('camera.draw.hintPolygon'),
      rectangle: t('camera.draw.hintRectangle'),
      line: t('camera.draw.hintLine'),
      point: t('camera.draw.hintPoint'),
    };
    let text = hints[this.tool] || '';
    if (this.pending && this.pending.kind === 'polygon') {
      text = t('camera.draw.pendingPoints', { n: this.pending.points.length });
    }
    this.hint.textContent = text;
    this.hint.style.display = text ? '' : 'none';
  }

  /* -------------------------------------------------------- interaction ---- */

  _setTool(t) {
    if (!this._isToolAllowed(t)) return;
    this.tool = t;
    this.pending = null;
    for (const [name, btn] of this._toolBtns) btn.classList.toggle('active', name === t);
    this.canvas.style.cursor = t === 'select' ? 'default' : 'crosshair';
    this.updateToolbar();
    this.redraw();
  }

  _pointerDown(e) {
    if (e.button === 2) return;
    const p = this._canvasPoint(e);
    const n = this._toNorm(p);

    if (this.tool === 'select') {
      const sel = this._selected();
      if (sel) {
        const vi = this._vertexAt(sel, p);
        if (vi >= 0) {
          this._pushUndo();
          this.drag = { mode: 'vertex', zone: sel, index: vi };
          try { this.canvas.setPointerCapture(e.pointerId); } catch { /* noop */ }
          return;
        }
      }
      const z = this._zoneAt(p);
      if (z) {
        this._pushUndo();
        this.selectedId = z.id;
        this.drag = { mode: 'move', zone: z, startNorm: n, orig: cloneZone(z) };
        try { this.canvas.setPointerCapture(e.pointerId); } catch { /* noop */ }
        this.updateToolbar();
        this.redraw();
        return;
      }
      this.selectedId = null;
      this.updateToolbar();
      this.redraw();
      return;
    }

    if (this.tool === 'polygon') {
      if (!this.pending) {
        this.pending = { kind: 'polygon', points: [n], cursorCanvas: p };
      } else {
        const firstC = this._toCanvas(this.pending.points[0]);
        if (this.pending.points.length >= 3 && dist(p, firstC) < 10) {
          this._finishPolygon();
          return;
        }
        const last = this.pending.points[this.pending.points.length - 1];
        if (dist(n, last) < 0.004) return; // ignore micro-jitter clicks
        if (this.pending.points.length >= 64) {
          try { toast(t('camera.draw.polygonMax'), 'info'); } catch { /* noop */ }
          return;
        }
        this.pending.points.push(n);
      }
      this.pending.cursorCanvas = p;
      this.redraw();
      return;
    }

    if (this.tool === 'rectangle' || this.tool === 'line') {
      this.pending = { kind: this.tool, points: [n], cursor: n, cursorCanvas: p };
      try { this.canvas.setPointerCapture(e.pointerId); } catch { /* noop */ }
      this.redraw();
      return;
    }

    if (this.tool === 'point') {
      if (!this._canAdd('point')) return;
      this._pushUndo();
      this._addZone({
        kind: 'point',
        points: [n],
        radius: this.pointRadius,
        name: this._nextName(this.activeRuleId),
      });
      this.redraw();
    }
  }

  _pointerMove(e) {
    const p = this._canvasPoint(e);
    const n = this._toNorm(p);

    if (this.drag) {
      if (this.drag.mode === 'vertex') {
        this.drag.zone && this._handles(this.drag.zone)[this.drag.index]?.apply(n);
      } else {
        this._moveZone(n);
      }
      this.redraw();
      return;
    }

    if (this.pending) {
      this.pending.cursor = n;
      this.pending.cursorCanvas = p;
      if (this.pending.kind === 'polygon') {
        this.pending.snapFirst = this.pending.points.length >= 3 && dist(p, this._toCanvas(this.pending.points[0])) < 10;
      }
      this.redraw();
      return;
    }

    if (this.tool === 'select') {
      const sel = this._selected();
      let cursor = 'default';
      let hov = null;
      if (sel && this._vertexAt(sel, p) >= 0) cursor = 'pointer';
      else {
        const z = this._zoneAt(p);
        if (z) {
          hov = z.id;
          cursor = 'move';
        }
      }
      this.canvas.style.cursor = cursor;
      if (hov !== this.hoverId) {
        this.hoverId = hov;
        this.redraw();
      }
    }
  }

  _pointerUp() {
    if (this.drag) {
      this.drag = null;
      this.updateToolbar();
      return;
    }
    if (this.pending && (this.pending.kind === 'rectangle' || this.pending.kind === 'line')) {
      const a = this.pending.points[0];
      const b = this.pending.cursor || a;
      if (dist(a, b) >= 0.012 && this._canAdd(this.pending.kind)) {
        this._pushUndo();
        const zone = {
          kind: this.pending.kind,
          points: [a, b],
          name: this._nextName(this.activeRuleId),
        };
        if (this.pending.kind === 'line') {
          zone.direction = this.dirSel.value;
          zone.width = this.lineWidth;
        }
        this._addZone(zone);
      }
      this.pending = null;
      this.redraw();
    }
  }

  async _keydown(e) {
    if (this.destroyed) return;
    const tag = e.target && e.target.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
    if (e.key === 'Escape') {
      if (this.pending) {
        this.pending = null;
        this.redraw();
      } else if (this.selectedId) {
        this.selectedId = null;
        this.updateToolbar();
        this.redraw();
      } else {
        await this._cancel();
      }
    } else if (e.key === 'Enter') {
      if (this.pending && this.pending.kind === 'polygon') this._finishPolygon();
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      if (this._selected()) {
        e.preventDefault();
        await this._deleteSelectedZone();
      }
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      this._undo();
    }
  }

  /* ----------------------------------------------------------- editing ---- */

  _selected() {
    return this.zones.find((z) => z.id === this.selectedId) || null;
  }

  _nextName(ruleId = null) {
    const scope = ruleId
      ? this.zones.filter((z) => z.ruleId === ruleId)
      : this.zones.filter((z) => !z.ruleId);
    const used = new Set(scope.map((z) => z.name));
    for (;;) {
      const name = t('camera.draw.zoneName', { n: this._newSeq++ });
      if (!used.has(name)) return name;
    }
  }

  _addZone(zone) {
    zone.id = `n${this._seq++}`;
    zone.color = accentColor();
    zone.isNew = true;
    if (this.activeRuleId) {
      const rule = this.rules.find((r) => r && r.id === this.activeRuleId);
      if (rule) {
        zone.ruleId = rule.id;
        zone.ruleName = rule.name || rule.id;
        zone.color = ruleColor(rule.id);
        zone.isNew = false; // appended to the existing rule's zones on save
      }
    }
    if (zone.kind === 'polygon' && zone.points.length >= 3) {
      const first = zone.points[0];
      const last = zone.points[zone.points.length - 1];
      if (dist(first, last) < 0.004) zone.points.pop(); // snap: drop duplicated closing point
    }
    this.zones.push(zone);
    this.selectedId = zone.id;
    this.updateToolbar();
  }

  _finishPolygon() {
    const pts = this.pending.points;
    while (pts.length >= 2 && dist(pts[pts.length - 1], pts[pts.length - 2]) < 0.004) pts.pop();
    if (pts.length >= 3) {
      if (this._canAdd('polygon')) {
        this._pushUndo();
        this._addZone({
          kind: 'polygon',
          points: pts.slice(),
          name: this._nextName(this.activeRuleId),
        });
      }
    } else {
      try { toast(t('camera.draw.polygonMin'), 'info'); } catch { /* noop */ }
    }
    this.pending = null;
    this.redraw();
  }

  _vertexAt(zone, p) {
    const hs = this._handles(zone);
    for (let i = 0; i < hs.length; i++) {
      if (dist(this._toCanvas(hs[i].pt), p) < 10) return i;
    }
    return -1;
  }

  _zoneAt(p) {
    const n = this._toNorm(p);
    for (let i = this.zones.length - 1; i >= 0; i--) {
      const z = this.zones[i];
      const ptsC = z.points.map((q) => this._toCanvas(q));
      if (z.kind === 'point') {
        const c = ptsC[0];
        if (dist(p, c) <= Math.max(8, (z.radius || 0.05) * this.view.dw)) return z;
      } else if (z.kind === 'line' && ptsC.length >= 2) {
        const band = Math.max(7, ((z.width || 0.02) * this.view.dw) / 2);
        if (segDistPx(p, ptsC[0], ptsC[1]) <= band) return z;
      } else if (z.kind === 'rectangle' && ptsC.length >= 2) {
        const x1 = Math.min(ptsC[0].x, ptsC[1].x);
        const x2 = Math.max(ptsC[0].x, ptsC[1].x);
        const y1 = Math.min(ptsC[0].y, ptsC[1].y);
        const y2 = Math.max(ptsC[0].y, ptsC[1].y);
        const inside = p.x >= x1 && p.x <= x2 && p.y >= y1 && p.y <= y2;
        const nearEdge = Math.min(
          segDistPx(p, { x: x1, y: y1 }, { x: x2, y: y1 }),
          segDistPx(p, { x: x2, y: y1 }, { x: x2, y: y2 }),
          segDistPx(p, { x: x2, y: y2 }, { x: x1, y: y2 }),
          segDistPx(p, { x: x1, y: y2 }, { x: x1, y: y1 }),
        ) <= 6;
        if (inside || nearEdge) return z;
      } else if (z.kind === 'polygon' && ptsC.length >= 3) {
        if (pointInPolygon(n, z.points)) return z;
        let near = false;
        for (let k = 0; k < ptsC.length; k++) {
          if (segDistPx(p, ptsC[k], ptsC[(k + 1) % ptsC.length]) <= 6) { near = true; break; }
        }
        if (near) return z;
      } else if (ptsC.length && dist(p, ptsC[0]) <= 8) {
        return z;
      }
    }
    return null;
  }

  _moveZone(n) {
    const { zone, startNorm, orig } = this.drag;
    let dx = n.x - startNorm.x;
    let dy = n.y - startNorm.y;
    const xs = orig.points.map((q) => q.x);
    const ys = orig.points.map((q) => q.y);
    dx = clamp(dx, -Math.min(...xs), 1 - Math.max(...xs));
    dy = clamp(dy, -Math.min(...ys), 1 - Math.max(...ys));
    zone.points = orig.points.map((q) => ({ x: q.x + dx, y: q.y + dy }));
  }

  async _deleteSelectedZone() {
    const z = this._selected();
    if (!z) return;
    if (z.ruleId) {
      const ok = await confirmDialog(
        t('camera.draw.removeZoneConfirm', { zone: z.name, rule: z.ruleName }),
        {
          title: t('camera.draw.removeZoneTitle'),
          confirmText: t('camera.draw.removeZone'),
          cancelText: t('camera.common.cancel'),
          danger: true,
        },
      );
      if (!ok) return;
    }
    this._pushUndo();
    this.zones = this.zones.filter((x) => x.id !== z.id);
    this.selectedId = null;
    this.updateToolbar();
    this.redraw();
  }

  /* ------------------------------------------------------- undo / clear ---- */

  _pushUndo() {
    this.undoStack.push(JSON.stringify(this.zones));
    if (this.undoStack.length > 50) this.undoStack.shift();
  }

  _undo() {
    if (this.pending && this.pending.kind === 'polygon' && this.pending.points.length) {
      this.pending.points.pop();
      if (!this.pending.points.length) this.pending = null;
      this.redraw();
      return;
    }
    const snap = this.undoStack.pop();
    if (!snap) {
      try { toast(t('camera.draw.nothingToUndo'), 'info'); } catch { /* noop */ }
      return;
    }
    this.zones = JSON.parse(snap);
    if (this.selectedId && !this.zones.some((z) => z.id === this.selectedId)) this.selectedId = null;
    this.updateToolbar();
    this.redraw();
  }

  async _clearAll() {
    if (!this.zones.length) return;
    const ok = await confirmDialog(
      t('camera.draw.clearConfirm'),
      {
        title: t('camera.draw.clearConfirmTitle'),
        confirmText: t('camera.draw.clearAll'),
        cancelText: t('camera.common.cancel'),
        danger: true,
      },
    );
    if (!ok) return;
    this._pushUndo();
    this.zones = [];
    this.pending = null;
    this.selectedId = null;
    this.updateToolbar();
    this.redraw();
  }

  _dirty() {
    if (this.zones.some((z) => z.isNew)) return true;
    for (const rule of this.rules) {
      const mine = this.zones.filter((z) => z.ruleId === rule.id).map(zoneJson);
      if (JSON.stringify(mine) !== this.initialKeys.get(rule.id)) return true;
    }
    return false;
  }

  /* -------------------------------------------------------------- apply ---- */

  async _cancel() {
    if (this._dirty()) {
      const ok = await confirmDialog(t('camera.draw.discardConfirm'), {
        title: t('camera.draw.discardTitle'),
        confirmText: t('camera.draw.discard'),
        cancelText: t('camera.common.cancel'),
        danger: true,
      });
      if (!ok) return;
    }
    this.destroy();
    if (typeof this.onClose === 'function') this.onClose();
  }

  async _deleteRule() {
    const z = this._selected();
    if (!z || !z.ruleId) return;
    const rule = this.rules.find((r) => r.id === z.ruleId);
    const ok = await confirmDialog(
      t('camera.draw.deleteRuleConfirm', { rule: rule ? rule.name : z.ruleId }),
      {
        title: t('camera.draw.deleteRuleConfirmTitle'),
        confirmText: t('camera.draw.deleteRule'),
        cancelText: t('camera.common.cancel'),
        danger: true,
      },
    );
    if (!ok) return;
    try {
      await api.del(`/rules/${z.ruleId}`);
      toast(t('camera.rules.ruleDeleted', { name: rule ? rule.name : z.ruleId }), 'success');
      await refreshRulesState();
      this.destroy();
      if (typeof this.onClose === 'function') this.onClose();
    } catch (err) {
      try { toast(t('camera.draw.deleteRuleFailed', { message: errText(err) }), 'error'); } catch { /* noop */ }
    }
  }

  async _save() {
    const newZones = this.zones.filter((z) => z.isNew);
    const existingEdits = [];
    for (const rule of this.rules) {
      const mine = this.zones.filter((z) => z.ruleId === rule.id).map(zoneJson);
      if (JSON.stringify(mine) !== this.initialKeys.get(rule.id)) {
        existingEdits.push({ ruleId: rule.id, name: rule.name || null, zones: mine });
      }
    }
    if (!newZones.length && !existingEdits.length) {
      if (typeof this.onNoChangesSave === 'function') {
        const zones = this.zones.map(zoneJson);
        const cb = this.onNoChangesSave;
        this.destroy();
        try { cb(zones); } catch { /* noop */ }
        if (typeof this.onClose === 'function') this.onClose();
        return;
      }
      try { toast(t('camera.draw.noChanges'), 'info'); } catch { /* noop */ }
      return;
    }

    if (newZones.length) {
      /* Configure the new rule in the modal, zones pre-filled. */
      await this._configureNewRule(newZones, existingEdits);
      return;
    }

    const cb = this.onChange;
    this.destroy();
    if (typeof cb === 'function') cb(existingEdits);
    if (typeof this.onClose === 'function') this.onClose();
  }

  async _configureNewRule(newZones, existingEdits) {
    let saved = false;
    let classes = [];
    try {
      classes = await getModelClasses();
    } catch {
      classes = [];
    }
    ruleFormModal({
      camera: this.camera,
      rule: null,
      zones: newZones.map(zoneJson),
      modelClasses: classes,
      template: this.template || null,
      onSave: async (data) => {
        try {
          await api.post('/rules', data);
          try { toast(t('camera.rules.ruleCreated', { name: data.name }), 'success'); } catch { /* noop */ }
          await refreshRulesState();
          saved = true;
          return true;
        } catch (err) {
          try { toast(errText(err), 'error'); } catch { /* noop */ }
          return false;
        }
      },
      onClose: () => {
        /* Cancelled -> keep the editor open so the drawn zones are not lost.
           Saved (or modal otherwise finished) -> close the editor and forward
           any pending edits to existing rules. */
        if (!saved) return;
        const cb = this.onChange;
        this.destroy();
        if (existingEdits.length && typeof cb === 'function') cb(existingEdits);
        if (typeof this.onClose === 'function') this.onClose();
      },
    });
  }

  /* ------------------------------------------------------- external API ---- */

  /** Start drawing with the given tool (polygon by default). */
  startDrawing(tool = 'polygon') {
    if (this.destroyed) return;
    const allowed = TOOLS.includes(tool) ? tool : 'polygon';
    if (allowed !== 'select') {
      this.highlightRuleId = null;
      if (this.selectedId) this.selectedId = null;
    }
    this._setTool(allowed);
    try {
      this.canvas.focus({ preventScroll: true });
    } catch { /* non-focusable */ }
  }

  /** Highlight all zones that belong to a rule (null clears). */
  setHighlightRule(ruleId) {
    if (this.destroyed) return;
    this.highlightRuleId = ruleId || null;
    this.activeRuleId = ruleId || null;
    if (this.highlightRuleId) {
      const match = this.zones.find((z) => z.ruleId === this.highlightRuleId) || null;
      if (match && this.selectedId && !this.zones.some((z) => z.id === this.selectedId && z.ruleId === this.highlightRuleId)) {
        this.selectedId = match.id;
      }
    }
    this.updateToolbar();
    this.redraw();
  }

  /** Select and highlight a rule's zones (focusing its first zone). */
  selectRule(ruleId) {
    if (this.destroyed) return;
    this.highlightRuleId = ruleId || null;
    this.activeRuleId = ruleId || null;
    const first = ruleId ? (this.zones.find((z) => z.ruleId === ruleId) || null) : null;
    this.selectedId = first ? first.id : null;
    if (first) this._setTool('select');
    else this.updateToolbar();
    this.redraw();
  }

  /* ------------------------------------------------------------ toolbar ---- */

  updateToolbar() {
    if (this.destroyed) return;
    const sel = this._selected();
    for (const [name, btn] of this._toolBtns) btn.classList.toggle('active', name === this.tool);
    this.dirBox.style.display = (this.tool === 'line' || (sel && sel.kind === 'line')) ? '' : 'none';
    if (sel && sel.kind === 'line') this.dirSel.value = sel.direction || 'both';
    this.radiusBox.style.display = (this.tool === 'point' || (sel && sel.kind === 'point')) ? '' : 'none';
    if (sel && sel.kind === 'point') {
      this.radiusInput.value = String(sel.radius || 0.05);
      this.radiusVal.textContent = (sel.radius || 0.05).toFixed(2);
    }
    if (this.widthBox) {
      this.widthBox.style.display = (this.tool === 'line' || (sel && sel.kind === 'line')) ? '' : 'none';
      if (sel && sel.kind === 'line') {
        this.lineWidth = typeof sel.width === 'number' ? sel.width : this.lineWidth;
        this.widthInput.value = String(this.lineWidth);
        this.widthVal.textContent = this.lineWidth.toFixed(2);
      }
    }
    if (this.deleteZoneBtn) this.deleteZoneBtn.disabled = !sel;
    this.deleteRuleBtn.style.display = (sel && sel.ruleId) ? '' : 'none';
    this.saveBtn.disabled = !(this.zones.length > 0 || sel);
    this.clearBtn.disabled = !this.zones.length;
    this._syncToolButtons();
    const canUndo = this.undoStack.length > 0
      || (this.pending && this.pending.kind === 'polygon' && this.pending.points.length > 0);
    this.undoBtn.disabled = !canUndo;
    this._updateChips();
    this._updateHint();
  }

  _updateChips() {
    this.chips.replaceChildren();
    if (!this.zones.length) {
      this.chips.append(el('span', { class: 'nvx-none' }, [t('camera.draw.noZonesYet')]));
      return;
    }
    for (const z of this.zones) {
      const label = z.ruleId ? (z.name ? `${z.ruleName} · ${z.name}` : z.ruleName) : z.name;
      const chip = el('button', {
        class: 'nvx-draw-chip' + (z.id === this.selectedId || (this.highlightRuleId && z.ruleId === this.highlightRuleId) ? ' selected' : ''),
        title: z.ruleId
          ? t('camera.draw.chipTitleExisting', { zone: z.name, rule: z.ruleName, kind: z.kind })
          : t('camera.draw.chipTitleNew', { zone: z.name, kind: z.kind }),
      }, [
        el('span', { class: 'nvx-chip-dot', style: `background:${z.color};` }),
        el('span', { class: 'nvx-cname' }, [label]),
      ]);
      chip.addEventListener('click', () => {
        this.selectedId = z.id;
        this._setTool('select');
      });
      this.chips.append(chip);
    }
  }

  /* ------------------------------------------------------------ teardown ---- */

  destroy() {
    if (this.destroyed) return;
    this.destroyed = true;
    if (this._ro) {
      this._ro.disconnect();
      this._ro = null;
    }
    window.removeEventListener('keydown', this._onKey);
    if (this.root && this.root.parentNode) this.root.remove();
    this.zones = [];
    this.undoStack = [];
    this.pending = null;
    this.drag = null;
    this.img = null;
    this.selectedId = null;
    this.hoverId = null;
    if (this.container) {
      this.container.classList.remove('nvx-draw-host');
      /* live.js marks the tile root with 'editing' while the editor is open;
         clear it here since the editor may close itself (save/cancel). */
      const host = this.container.parentNode;
      if (host && host.classList) host.classList.remove('editing');
    }
  }
}
