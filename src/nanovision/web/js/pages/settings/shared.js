/* NanoVision web — shared helpers for the Settings sections.
   Keep this module free of page-level state; sections own their DOM and
   cleanup via their destroy() export. */

import { el, icon, statusDot } from '../../ui.js';
import { getLocale, t } from '../../i18n.js';

/** Inject css/settings.css once (unique link id). */
export function ensureSettingsStyles() {
  if (typeof document === 'undefined') return;
  if (document.getElementById('nvx-settings-css')) return;
  const link = document.createElement('link');
  link.id = 'nvx-settings-css';
  link.rel = 'stylesheet';
  link.href = '/static/css/settings.css';
  document.head.append(link);
}

export function errText(err) {
  return (err && (err.message || err.code)) || t('settings.common.failed');
}

/** Localized number formatter (locale from i18n). */
export function fmtNumber(value, maximumFractionDigits = 1) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  try {
    return new Intl.NumberFormat(getLocale() === 'zh' ? 'zh-CN' : 'en-US', {
      maximumFractionDigits,
    }).format(n);
  } catch {
    return String(n);
  }
}

/** Human-friendly byte size (B / KB / MB / GB / TB). */
export function humanBytes(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  let x = v;
  while (x >= 1024 && i < units.length - 1) {
    x /= 1024;
    i += 1;
  }
  const digits = i === 0 || x >= 100 ? 0 : 1;
  return `${fmtNumber(x, digits)} ${units[i]}`;
}

const CAMERA_STATES = ['online', 'offline', 'connecting', 'disabled', 'error'];

/** Localized camera status label with server-string fallback. */
export function cameraStatusLabel(stateName) {
  const s = String(stateName || 'offline');
  if (CAMERA_STATES.includes(s)) return t(`settings.cameraStatus.${s}`);
  return s;
}

export function statusDotSafe(stateName) {
  try {
    return statusDot(stateName);
  } catch {
    return el('span', { class: 'nvs-status-dot-fallback' }, ['·']);
  }
}

export function revHeaders(resource) {
  if (resource && resource.revision != null) {
    return { headers: { 'If-Match': `"${resource.revision}"` } };
  }
  return undefined;
}

export function field(labelText, control, hint) {
  const wrap = el('div', { class: 'nvs-field' }, [
    el('label', { class: 'nvs-label' }, [labelText]),
    control,
  ]);
  if (hint) wrap.append(el('div', { class: 'nvs-hint' }, [hint]));
  return wrap;
}

export function textField(labelText, value, placeholder, opts = {}) {
  const inp = el('input', {
    class: 'input',
    type: opts.type || 'text',
    placeholder: placeholder || '',
    autocomplete: opts.autocomplete || 'off',
  });
  inp.value = value || '';
  return { node: field(labelText, inp, opts.hint), input: inp };
}

export function passField(labelText, placeholder, opts = {}) {
  const inp = el('input', {
    class: 'input',
    type: 'password',
    placeholder: placeholder || '',
    autocomplete: 'new-password',
  });
  return { node: field(labelText, inp, opts.hint), input: inp };
}

export function selectField(labelText, options, value, opts = {}) {
  const sel = el('select', { class: 'input', 'aria-label': opts.ariaLabel || labelText });
  for (const [v, label] of options) sel.append(el('option', { value: String(v) }, [label]));
  sel.value = String(value);
  return { node: field(labelText, sel, opts.hint), input: sel };
}

export function rangeField(labelText, min, max, step, value, format) {
  const input = el('input', {
    class: 'input',
    type: 'range',
    min: String(min),
    max: String(max),
    step: String(step),
    'aria-label': labelText,
  });
  input.value = String(value);
  const val = el('span', { class: 'nvs-range-val' }, [format(value)]);
  input.addEventListener('input', () => { val.textContent = format(parseFloat(input.value)); });
  const row = el('div', { class: 'nvs-range-row' }, [input, val]);
  return { node: field(labelText, row), input };
}

export function fieldRow(labelText, control, hint) {
  const wrap = el('div', { class: 'nvs-field' }, [
    el('label', { class: 'nvs-label' }, [labelText]),
    control,
  ]);
  if (hint) wrap.append(el('div', { class: 'nvs-hint' }, [hint]));
  return wrap;
}

/** Panel/card with a localized title, optional icon and refresh button. */
export function card(titleText, iconName, refreshFn) {
  const head = el('div', { class: 'nvs-card-head' }, [
    iconName ? icon(iconName, 16) : null,
    el('span', {}, [titleText]),
  ].filter(Boolean));
  if (refreshFn) {
    const b = el('button', {
      class: 'btn btn-icon',
      type: 'button',
      title: t('settings.common.refresh'),
      'aria-label': t('settings.common.refresh'),
    }, [icon('refresh', 15)]);
    b.addEventListener('click', refreshFn);
    head.append(b);
  }
  return el('div', { class: 'panel nvs-card' }, [head]);
}

export function kvRow(key, value) {
  return el('div', { class: 'nvs-kv' }, [
    el('span', { class: 'nvs-k' }, [key]),
    el('span', { class: 'nvs-v' }, [value === null || value === undefined || value === '' ? '—' : String(value)]),
  ]);
}

export function sectionNote(text) {
  return el('div', { class: 'nvs-note' }, [text]);
}

export function emptyState(iconName, titleText, subText, action) {
  const box = el('div', { class: 'panel empty-state nvs-empty' }, [
    el('span', { class: 'empty-icon' }, [icon(iconName, 30)]),
    el('div', {}, [titleText]),
    subText ? el('div', { class: 'nvs-sub' }, [subText]) : null,
    action || null,
  ].filter(Boolean));
  return box;
}

export function loadingBlock(rows = 3) {
  const box = el('div', {});
  for (let i = 0; i < rows; i += 1) box.append(el('div', { class: 'skeleton nvs-skel-row' }));
  return box;
}
