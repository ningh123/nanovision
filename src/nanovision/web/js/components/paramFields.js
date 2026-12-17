/* NanoVision web — rule family specs + param-driven form controls.
   The rule form and the Rules list are driven by `GET /rule/families`
   (ParamSpec per family param). When the endpoint is unavailable (older
   server / 503) FALLBACK_FAMILIES — a static mirror of the built-in
   registry, kept in sync with rules/families/*.py — keeps the UI working.

   Stable exports:
     FALLBACK_FAMILIES                  static mirror of GET /rule/families
     fetchFamilySpecs()                 -> { families, live }
     fetchTemplates()                   -> { items, live }
     familySpec(families, type)         spec or a minimal synthesized fallback
     isMetricFamily(families, type)     true for emits_events:false families
     metricKeys(families, type)         family metric key list (or [])
     zonePolicy(spec)                   { required, kinds, minCount, maxCount, fullFrame, watchOnly }
     validateParams(spec, params)       client-side mirror of the registry codes
     renderParamControls(spec, init)    -> { node, collect(), validate() } */

import { t } from '../i18n.js';
import { el } from '../ui.js';
import { api } from '../api.js';

/* ------------------------------------------------- fallback family specs ---- */
/* Mirrors the server serializer (GET /rule/families): one entry per family
   with zones + ParamSpec declarations. Defaults/values match rules/families/.
   Kept as a fetch-failure fallback only — the live endpoint wins when present. */

const MIN_AREA = {
  key: 'min_area', kind: 'float', min: 0, exclusive_min: false, default: null,
  required: false, title: 'Min area',
  help: 'Ignore tracks whose bbox area is below this normalized value.',
};
const MAX_AREA = {
  key: 'max_area', kind: 'float', min: 0, exclusive_min: false, default: null,
  required: false, title: 'Max area',
  help: 'Ignore tracks whose bbox area is above this normalized value.',
};

const CLEAR_AFTER = (def) => ({
  key: 'clear_after_seconds', kind: 'seconds', min: 0, exclusive_min: false,
  default: def, required: false, title: 'Clear after seconds',
  help: 'Seconds the condition must stay cleared before the event is ended.',
});

const AREA_ZONES = { kinds: ['polygon', 'rectangle'], min_count: 1, max_count: null, full_frame_when_empty: false };

export const FALLBACK_FAMILIES = [
  {
    id: 'intrusion', name: 'Intrusion', category: 'perimeter', emits_events: true,
    metric_keys: [],
    description: 'Alarm while an object stays inside a protected area for the configured minimum duration.',
    zones: { kinds: ['polygon', 'rectangle'], min_count: 1, max_count: null, full_frame_when_empty: false },
    params: [CLEAR_AFTER(2), MIN_AREA, MAX_AREA],
  },
  {
    id: 'line_crossing', name: 'Line Crossing', category: 'perimeter', emits_events: true,
    metric_keys: [],
    description: 'Transient alarm each time an object crosses a drawn tripwire line, optionally filtered by direction.',
    zones: { kinds: ['line'], min_count: 1, max_count: null, full_frame_when_empty: false },
    params: [
      {
        key: 'count_mode', kind: 'enum', choices: ['per_track', 'per_crossing'], default: 'per_track',
        required: false, title: 'Count mode',
        help: 'per_track fires once per direction until the track leaves the band for 5 s; per_crossing fires on every crossing.',
      },
      {
        key: 'direction', kind: 'enum', choices: ['both', 'a_to_b', 'b_to_a'], default: 'both',
        required: false, title: 'Direction', help: 'Overrides the zone direction when explicitly set.',
      },
      MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'loitering', name: 'Loitering', category: 'behavior', emits_events: true,
    metric_keys: [],
    description: 'Objects that stay within an area unusually long while barely moving.',
    zones: AREA_ZONES,
    params: [
      {
        key: 'max_speed', kind: 'float', min: 0, exclusive_min: true, default: 0.02,
        required: false, title: 'Max speed',
        help: 'Mean speed (normalized units/s) under which presence counts as loitering.',
      },
      CLEAR_AFTER(5), MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'dwell', name: 'Dwell', category: 'behavior', emits_events: true,
    metric_keys: [],
    description: 'A specific object remains in an area longer than the configured time, once per object.',
    zones: AREA_ZONES,
    params: [
      { key: 'trigger_once_per_track', kind: 'bool', default: true, required: false, title: 'Trigger once per track', help: '' },
      CLEAR_AFTER(2), MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'region_entrance', name: 'Region Entrance', category: 'perimeter', emits_events: true,
    metric_keys: [],
    description: 'Transient alarm the moment an object enters the region from outside.',
    zones: AREA_ZONES,
    params: [CLEAR_AFTER(2), MIN_AREA, MAX_AREA],
  },
  {
    id: 'region_exit', name: 'Region Exit', category: 'perimeter', emits_events: true,
    metric_keys: [],
    description: 'Transient alarm when an object that stayed in the region leaves it.',
    zones: AREA_ZONES,
    params: [CLEAR_AFTER(2), MIN_AREA, MAX_AREA],
  },
  {
    id: 'crowd_density', name: 'Crowd Density', category: 'capacity', emits_events: true,
    metric_keys: [],
    description: 'Too many objects present inside the zone at the same time (occupancy limits, queues).',
    zones: AREA_ZONES,
    params: [
      {
        key: 'count_threshold', kind: 'float', min: 2, exclusive_min: false, default: 3,
        required: false, title: 'Count threshold',
        help: 'Trigger while at least this many qualifying objects are inside.',
      },
      CLEAR_AFTER(10), MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'absence', name: 'Absence', category: 'capacity', emits_events: true,
    metric_keys: [],
    description: 'Zone stays empty (no matching objects) for the minimum duration.',
    zones: { kinds: ['polygon', 'rectangle', 'point'], min_count: 1, max_count: null, full_frame_when_empty: false },
    params: [CLEAR_AFTER(5), MIN_AREA, MAX_AREA],
  },
  {
    id: 'camera_offline', name: 'Camera Offline', category: 'health', emits_events: true,
    metric_keys: [],
    description: 'Camera stops producing frames. Health rule — needs no zones or objects.',
    zones: { kinds: [], min_count: 0, max_count: null, full_frame_when_empty: false, optional: true },
    params: [
      {
        key: 'offline_seconds', kind: 'seconds', min: 0, exclusive_min: false, default: 15,
        required: false, title: 'Offline seconds',
        help: 'Raise after the camera has been without frames this long.',
      },
    ],
  },
  {
    id: 'presence', name: 'Presence', category: 'perimeter', emits_events: true,
    metric_keys: [],
    description: 'Alarm stays open while any matching object is inside the area.',
    zones: { kinds: ['polygon', 'rectangle'], min_count: 1, max_count: 8, full_frame_when_empty: false },
    params: [CLEAR_AFTER(2), MIN_AREA, MAX_AREA],
  },
  {
    id: 'object_left', name: 'Object Left', category: 'safety', emits_events: true,
    metric_keys: [],
    description: 'A new object appears in the zone and stays there (unattended object).',
    zones: { kinds: ['polygon', 'rectangle'], min_count: 1, max_count: 4, full_frame_when_empty: false },
    params: [
      {
        key: 'min_duration_seconds', kind: 'seconds', min: 0, exclusive_min: false, default: 10,
        required: false, title: 'Min duration seconds', help: '',
      },
      CLEAR_AFTER(5),
      {
        key: 'ignore_existing_seconds', kind: 'seconds', min: 0, exclusive_min: false, default: 60,
        required: false, title: 'Ignore existing seconds',
        help: 'Objects already present during this startup window never trigger.',
      },
      MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'object_removed', name: 'Object Removed', category: 'safety', emits_events: true,
    metric_keys: [],
    description: 'A static object present during the baseline disappears.',
    zones: { kinds: ['polygon', 'rectangle'], min_count: 1, max_count: 4, full_frame_when_empty: false },
    params: [
      {
        key: 'baseline_seconds', kind: 'seconds', min: 1, exclusive_min: false, default: 30,
        required: false, title: 'Baseline seconds', help: '',
      },
      {
        key: 'min_duration_seconds', kind: 'seconds', min: 1, exclusive_min: false, default: 5,
        required: false, title: 'Min duration seconds', help: '',
      },
      {
        key: 'rearm_seconds', kind: 'seconds', min: 1, exclusive_min: false, default: 300,
        required: false, title: 'Rearm seconds',
        help: 'Resolve the alarm after this long open; baseline re-arms after.',
      },
      MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'no_parking', name: 'No Parking', category: 'vehicle', emits_events: true,
    metric_keys: [],
    description: 'A vehicle dwells inside the zone longer than the dwell time.',
    zones: { kinds: ['polygon', 'rectangle'], min_count: 1, max_count: 8, full_frame_when_empty: false },
    params: [
      {
        key: 'objects', kind: 'str_list', default: ['car'], required: false,
        title: 'Vehicle classes', help: 'Class names treated as vehicles (empty = use the rule\'s objects).',
      },
      {
        key: 'dwell_seconds', kind: 'seconds', min: 1, exclusive_min: false, default: 60,
        required: false, title: 'Dwell seconds', help: '',
      },
      CLEAR_AFTER(10), MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'label_rule', name: 'Label compliance (PPE / smoking)', category: 'safety', emits_events: true,
    metric_keys: [],
    description: 'Require or forbid stage labels (e.g. helmet) inside the zone — or the whole frame when no zone is drawn.',
    zones: { kinds: ['polygon', 'rectangle'], min_count: 0, max_count: 8, full_frame_when_empty: true },
    requires_labels: { ppe: [] },
    params: [
      {
        key: 'mode', kind: 'enum', choices: ['require', 'forbid'], default: 'require',
        required: false, title: 'Mode',
        help: 'require: alarm while the labels are missing; forbid: alarm while any label is present.',
      },
      {
        key: 'require_labels', kind: 'str_list', default: null, required: true,
        title: 'Labels',
        help: 'Label list the rule enforces (required for both modes), e.g. helmet, vest.',
      },
      {
        key: 'label_stage', kind: 'str', default: 'ppe', required: false,
        title: 'Label stage', help: 'Camera analysis stage whose labels are checked.',
      },
      CLEAR_AFTER(3), MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'zone_count', name: 'Zone occupancy (metric)', category: 'metric', emits_events: false,
    metric_keys: ['zone.count', 'zone.count.<class>', 'zone.dwell_max'],
    description: 'Counts objects in the zone; feeds dashboard counters. No alarms.',
    zones: { kinds: ['polygon', 'rectangle'], min_count: 0, max_count: 8, full_frame_when_empty: true },
    params: [
      { key: 'per_class', kind: 'bool', default: true, required: false, title: 'Per class', help: 'Also emit zone.count.<class> gauges.' },
      {
        key: 'interval_seconds', kind: 'seconds', min: 0.1, max: 3600, exclusive_min: false,
        default: 1, required: false, title: 'Interval seconds',
        help: 'Seconds between metric emissions.',
      },
      MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'counting', name: 'Tripwire counting (metric)', category: 'metric', emits_events: false,
    metric_keys: ['counting.count_in', 'counting.count_out', 'counting.count_net', 'counting.rate_per_min'],
    description: 'Counts line crossings per direction; feeds counters. No alarms. Requires a line zone.',
    zones: { kinds: ['line'], min_count: 1, max_count: 8, full_frame_when_empty: false },
    params: [
      {
        key: 'direction', kind: 'enum', choices: ['both', 'a_to_b', 'b_to_a'], default: 'both',
        required: false, title: 'Direction', help: 'Only count crossings in this direction.',
      },
      {
        key: 'interval_seconds', kind: 'seconds', min: 0.1, max: 3600, exclusive_min: false,
        default: 1, required: false, title: 'Interval seconds',
        help: 'Seconds between metric emissions.',
      },
      MIN_AREA, MAX_AREA,
    ],
  },
  {
    id: 'hotspot', name: 'Hotspot heatmap (metric)', category: 'metric', emits_events: false,
    metric_keys: ['hotspot.cells', 'hotspot.peak'],
    description: 'Grid heatmap of presence over a time window. No alarms.',
    zones: { kinds: ['polygon', 'rectangle'], min_count: 0, max_count: 1, full_frame_when_empty: true },
    params: [
      {
        key: 'grid', kind: 'enum', choices: [8, 16], default: 8, required: false,
        title: 'Grid', help: 'Grid resolution (8x8 or 16x16 cells).',
      },
      {
        key: 'window_seconds', kind: 'seconds', min: 1, exclusive_min: false, default: 600,
        required: false, title: 'Window seconds', help: 'Cell sightings older than this expire.',
      },
      {
        key: 'interval_seconds', kind: 'seconds', min: 0.1, max: 3600, exclusive_min: false,
        default: 5, required: false, title: 'Interval seconds',
        help: 'Seconds between metric emissions.',
      },
      MIN_AREA, MAX_AREA,
    ],
  },
];

/* ------------------------------------------------------------- fetchers ---- */

/** GET /rule/families with graceful degradation to the static mirror. */
export async function fetchFamilySpecs() {
  try {
    const res = await api.get('/rule/families');
    const families = Array.isArray(res && res.families) ? res.families : [];
    if (families.length) return { families, live: true };
  } catch {
    /* endpoint missing (404) / registry unavailable (503) / network — fall back */
  }
  return { families: FALLBACK_FAMILIES, live: false };
}

/** GET /rule/templates — items envelope (older servers returned a bare list). */
export async function fetchTemplates() {
  try {
    const res = await api.get('/rule/templates');
    const items = Array.isArray(res) ? res : ((res && Array.isArray(res.items)) ? res.items : []);
    return { items, live: true };
  } catch {
    return { items: [], live: false };
  }
}

/* ------------------------------------------------------------- lookups ---- */

/** Spec for `type`, or a minimal synthesized spec so unknown/removed families
    stay editable (no params, default zone policy). */
export function familySpec(families, type) {
  const found = (families || []).find((f) => f && (f.id === type || f.type === type));
  if (found) return found;
  return {
    id: type,
    name: type ? type.replace('_', ' ') : t('camera.param.unknownFamily'),
    category: 'perimeter',
    description: t('camera.param.familySpecUnavailable'),
    emits_events: true,
    metric_keys: [],
    zones: { kinds: ['polygon', 'rectangle'], min_count: 1, max_count: null, full_frame_when_empty: false },
    params: [],
  };
}

export function isMetricFamily(families, type) {
  const spec = (families || []).find((f) => f && (f.id === type || f.type === type));
  return !!(spec && spec.emits_events === false);
}

export function metricKeys(families, type) {
  const spec = (families || []).find((f) => f && (f.id === type || f.type === type));
  return (spec && Array.isArray(spec.metric_keys)) ? spec.metric_keys : [];
}

/** Zone requirements of a family, with the corrected semantics:
    watchOnly (zones unused, e.g. camera_offline) / optional (min_count 0 or
    full_frame_when_empty) / required (counting, line_crossing, ...). */
export function zonePolicy(spec) {
  const z = (spec && spec.zones) || {};
  const kinds = Array.isArray(z.kinds) && z.kinds.length ? z.kinds : ['polygon', 'rectangle'];
  const minCount = typeof z.min_count === 'number' ? z.min_count : 1;
  const watchOnly = !!z.optional;
  const fullFrame = !!z.full_frame_when_empty;
  return {
    watchOnly,
    fullFrame,
    kinds,
    minCount,
    maxCount: typeof z.max_count === 'number' ? z.max_count : 16,
    required: !watchOnly && minCount > 0,
    optional: !watchOnly && minCount === 0,
  };
}

/* ---------------------------------------------------------- validation ---- */

function numIssue(spec, p, value) {
  /* Mirrors registry.ParamSpec.issue range checks (rule.param_range). */
  const min = typeof p.min === 'number' ? p.min : null;
  const max = typeof p.max === 'number' ? p.max : null;
  const label = p.title || p.key;
  if (min !== null) {
    if (p.exclusive_min && value <= min) {
      return { code: 'rule.param_range', message: t('camera.param.mustBeGreater', { label, min }), severity: 'error' };
    }
    if (!p.exclusive_min && value < min) {
      return { code: 'rule.param_range', message: t('camera.param.mustBeAtLeast', { label, min }), severity: 'error' };
    }
  }
  if (max !== null && value > max) {
    return { code: 'rule.param_range', message: t('camera.param.mustBeAtMost', { label, max }), severity: 'error' };
  }
  if (p.kind === 'seconds' && value < 0) {
    return { code: 'rule.param_range', message: t('camera.param.mustBeAtLeastSeconds', { label }), severity: 'error' };
  }
  return null;
}

/**
 * Client-side mirror of the registry-generated param validation
 * (rule.unknown_param / rule.param_value / rule.param_range), including the
 * shared max_area > min_area sanity check. Returns an issues array.
 */
export function validateParams(spec, params) {
  const issues = [];
  const specs = (spec && Array.isArray(spec.params)) ? spec.params : [];
  const values = (params && typeof params === 'object') ? params : {};
  const known = new Set(specs.map((p) => p.key));

  for (const key of Object.keys(values)) {
    if (!known.has(key)) {
      issues.push({
        code: 'rule.unknown_param',
        message: t('camera.param.unknownParam', { family: spec.id || spec.type, key }),
        severity: 'error',
      });
    }
  }

  for (const p of specs) {
    const label = p.title || p.key;
    const v = values[p.key];
    if (v === undefined || v === null) {
      if (p.required) {
        issues.push({ code: 'rule.param_value', message: t('camera.param.requiredField', { label }), severity: 'error' });
      }
      continue;
    }
    if (p.kind === 'enum') {
      const choices = Array.isArray(p.choices) ? p.choices : [];
      if (!choices.some((c) => String(c) === String(v))) {
        issues.push({
          code: 'rule.param_value',
          message: t('camera.param.enumValue', {
            label,
            choices: choices.map((c) => String(c)).join(', '),
          }),
          severity: 'error',
        });
      }
    } else if (p.kind === 'bool') {
      if (typeof v !== 'boolean') {
        issues.push({ code: 'rule.param_value', message: t('camera.param.boolValue', { label }), severity: 'error' });
      }
    } else if (p.kind === 'int') {
      if (typeof v !== 'number' || !Number.isFinite(v) || !Number.isInteger(v)) {
        issues.push({ code: 'rule.param_value', message: t('camera.param.intValue', { label }), severity: 'error' });
      } else {
        const issue = numIssue(spec, p, v);
        if (issue) issues.push(issue);
      }
    } else if (p.kind === 'float' || p.kind === 'seconds') {
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        issues.push({ code: 'rule.param_value', message: t('camera.param.numberValue', { label }), severity: 'error' });
      } else {
        const issue = numIssue(spec, p, v);
        if (issue) issues.push(issue);
      }
    } else if (p.kind === 'str') {
      if (typeof v !== 'string' || v.length < 1 || v.length > 120) {
        issues.push({
          code: 'rule.param_value',
          message: t('camera.param.stringValue', { label }),
          severity: 'error',
        });
      }
    } else if (p.kind === 'str_list') {
      const okList = Array.isArray(v) && v.every((s) => typeof s === 'string' && s.length >= 1 && s.length <= 64);
      if (!okList) {
        issues.push({
          code: 'rule.param_value',
          message: t('camera.param.listValue', { label }),
          severity: 'error',
        });
      } else if (v.length > 64) {
        issues.push({
          code: 'rule.param_range',
          message: t('camera.param.listMax', { label, max: 64 }),
          severity: 'error',
        });
      } else if (p.required && !v.length) {
        issues.push({
          code: 'rule.param_value',
          message: t('camera.param.listRequired', { label }),
          severity: 'error',
        });
      }
    }
  }

  /* Shared engine filter sanity (mirrors registry.param_issues). */
  const minArea = values.min_area;
  const maxArea = values.max_area;
  if (
    typeof minArea === 'number' && Number.isFinite(minArea) &&
    typeof maxArea === 'number' && Number.isFinite(maxArea) &&
    maxArea <= minArea
  ) {
    issues.push({
      code: 'rule.param_range',
      message: t('camera.param.maxAreaGreater'),
      severity: 'error',
    });
  }
  return issues;
}

/* ------------------------------------------------------------ controls ---- */

function paramTitle(p) {
  if (!p || !p.key) return p && p.title ? p.title : '';
  const key = `camera.paramTitle.${p.key}`;
  const translated = t(key);
  return translated === key ? (p.title || p.key) : translated;
}

function paramLabel(p) {
  const label = el('label', { class: 'nvx-label' }, [paramTitle(p)]);
  if (p.required) label.append(el('span', { class: 'nvx-required-mark', title: t('camera.param.required') }, [' *']));
  return label;
}

function numberControl(p, value) {
  const input = el('input', {
    class: 'input',
    type: 'number',
    step: p.kind === 'int' ? '1' : 'any',
    placeholder: p.default === null || p.default === undefined ? t('camera.param.notSet') : String(p.default),
  });
  if (typeof p.min === 'number') input.min = String(p.min);
  if (typeof p.max === 'number') input.max = String(p.max);
  if (value !== undefined && value !== null) input.value = String(value);
  return input;
}

function tagListControl(p, value) {
  const tags = Array.isArray(value) ? value.filter((s) => typeof s === 'string' && s.length) : [];
  const chips = el('div', { class: 'nvx-taglist' });
  const input = el('input', {
    class: 'input nvx-tag-input',
    type: 'text',
    placeholder: t('camera.param.addEntryPlaceholder'),
  });
  const add = () => {
    const v = input.value.trim();
    if (!v) return;
    if (tags.includes(v)) { input.value = ''; return; }
    tags.push(v);
    input.value = '';
    render();
  };
  const addBtn = el('button', { class: 'btn btn-ghost', type: 'button', title: t('camera.param.addEntry') }, [t('camera.param.add')]);
  addBtn.addEventListener('click', add);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      add();
    }
  });

  function render() {
    chips.replaceChildren();
    if (!tags.length) {
      chips.append(el('span', { class: 'nvx-hint' }, [t('camera.param.noEntries')]));
      return;
    }
    for (const tag of tags) {
      const chip = el('span', { class: 'nvx-tag-chip' }, [tag]);
      const rm = el('button', { class: 'nvx-tag-rm', type: 'button', title: t('camera.param.removeTag', { tag }) }, ['×']);
      rm.addEventListener('click', () => {
        const i = tags.indexOf(tag);
        if (i >= 0) tags.splice(i, 1);
        render();
      });
      chip.append(rm);
      chips.append(chip);
    }
  }
  render();

  const node = el('div', { class: 'nvx-tag-editor' }, [chips, el('div', { class: 'nvx-tag-row' }, [input, addBtn])]);
  return {
    node,
    get: () => tags.slice(),
  };
}

/**
 * Build one control per ParamSpec of the family.
 * Returns { node, collect(), validate() } — collect() returns a params object
 * holding only provided values (omitted keys fall back to server defaults);
 * validate() runs the registry-mirroring checks on the collected values.
 */
export function renderParamControls(spec, initialParams = {}) {
  const specs = (spec && Array.isArray(spec.params)) ? spec.params : [];
  const initial = (initialParams && typeof initialParams === 'object') ? initialParams : {};
  const controls = []; // { p, get }
  const node = el('div', { class: 'nvx-params-grid' });

  for (const p of specs) {
    const provided = Object.prototype.hasOwnProperty.call(initial, p.key) && initial[p.key] !== null;
    const value = provided ? initial[p.key] : p.default;
    let control = null;

    if (p.kind === 'enum') {
      const sel = el('select', { class: 'input' });
      const choices = Array.isArray(p.choices) ? p.choices : [];
      for (const c of choices) sel.append(el('option', { value: String(c) }, [String(c)]));
      sel.value = String(choices.some((c) => String(c) === String(value)) ? value : (choices.length ? choices[0] : ''));
      /* map the selected string back to the raw choice (choices may be numbers) */
      control = {
        node: sel,
        get: () => {
          const raw = sel.value;
          const match = choices.find((c) => String(c) === raw);
          return match === undefined ? raw : match;
        },
      };
    } else if (p.kind === 'bool') {
      const box = el('input', { type: 'checkbox' });
      box.checked = value === true;
      const row = el('label', { class: 'nvx-check-row' }, [
        el('span', { class: 'nvx-switch' }, [box, el('span', { class: 'nvx-switch-ui' })]),
      ]);
      control = { node: row, get: () => box.checked };
    } else if (p.kind === 'int' || p.kind === 'float' || p.kind === 'seconds') {
      const input = numberControl(p, provided ? value : undefined);
      control = { node: input, get: () => input.value };
    } else if (p.kind === 'str') {
      const input = el('input', { class: 'input', type: 'text', maxlength: '120' });
      if (provided && typeof value === 'string') input.value = value;
      else if (!provided && typeof p.default === 'string') input.value = p.default;
      control = { node: input, get: () => input.value };
    } else if (p.kind === 'str_list') {
      control = tagListControl(p, provided ? value : (Array.isArray(p.default) ? p.default : []));
    } else {
      continue; // unknown kind: skip (server validates)
    }

    const field = el('div', { class: 'nvx-field nvx-param' }, [
      paramLabel(p),
      control.node,
    ]);
    if (p.help) field.append(el('div', { class: 'nvx-hint' }, [p.help]));
    node.append(field);
    controls.push({ p, get: control.get, provided });
  }

  /** Collected params: numeric inputs parse blanks as "not provided" so the
      evaluator default applies; bools/enums always carry a concrete value. */
  function collect() {
    const params = {};
    for (const c of controls) {
      const raw = c.get();
      const kind = c.p.kind;
      if (kind === 'int' || kind === 'float' || kind === 'seconds') {
        if (typeof raw !== 'string' || !raw.trim()) continue; // blank = default
        const n = Number(raw);
        if (!Number.isFinite(n)) continue;
        params[c.p.key] = n;
      } else if (kind === 'str') {
        if (typeof raw !== 'string' || !raw.trim()) {
          if (c.provided) params[c.p.key] = ''; // let the server flag it
          continue;
        }
        params[c.p.key] = raw.trim();
      } else if (kind === 'str_list') {
        const list = Array.isArray(raw) ? raw : [];
        if (list.length) params[c.p.key] = list;
        else if (c.provided || c.p.required) params[c.p.key] = [];
      } else {
        params[c.p.key] = raw; // enum / bool
      }
    }
    return params;
  }

  function validate() {
    return validateParams(spec, collect());
  }

  return { node, collect, validate };
}
