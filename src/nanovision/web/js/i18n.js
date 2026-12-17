// NanoVision lightweight i18n core (vanilla ES module, no framework).
// Flat-key dictionaries live in ./locales/<lang>/<namespace>.js and are merged
// here. Language preference: 'auto' (follow navigator.language) | 'zh' | 'en';
// persisted in localStorage["nv_lang"]. Changing it updates <html lang> and
// dispatches a window "nv:locale-changed" event (main.js re-renders the route).

import enCommon from './locales/en/common.js';
import enLive from './locales/en/live.js';
import enCamera from './locales/en/camera.js';
import enAlerts from './locales/en/alerts.js';
import enSettings from './locales/en/settings.js';
import zhCommon from './locales/zh/common.js';
import zhLive from './locales/zh/live.js';
import zhCamera from './locales/zh/camera.js';
import zhAlerts from './locales/zh/alerts.js';
import zhSettings from './locales/zh/settings.js';

const DICTS = {
  en: { ...enCommon, ...enLive, ...enCamera, ...enAlerts, ...enSettings },
  zh: { ...zhCommon, ...zhLive, ...zhCamera, ...zhAlerts, ...zhSettings },
};

const LS_KEY = 'nv_lang';
const PREFS = ['auto', 'zh', 'en'];

function readPref() {
  try {
    const raw = localStorage.getItem(LS_KEY);
    return PREFS.includes(raw) ? raw : 'auto';
  } catch {
    return 'auto';
  }
}

let pref = readPref();
const listeners = new Set();

/** Resolve the effective locale ('zh' | 'en') from the stored preference. */
export function resolveLocale() {
  if (pref === 'zh' || pref === 'en') return pref;
  try {
    const nav = typeof navigator !== 'undefined' ? navigator : null;
    const langs = (nav && Array.isArray(nav.languages) && nav.languages.length)
      ? nav.languages
      : [nav && nav.language ? nav.language : 'en'];
    for (const raw of langs) {
      const lang = String(raw || '').toLowerCase();
      if (lang.startsWith('zh')) return 'zh';
      if (lang.startsWith('en')) return 'en';
    }
  } catch {
    // Fall through to English.
  }
  return 'en';
}

/** Stored preference: 'auto' | 'zh' | 'en'. */
export function getLocalePref() {
  return pref;
}

/** Effective locale: 'zh' | 'en'. */
export function getLocale() {
  return resolveLocale();
}

/** Apply the effective locale to <html lang>. */
export function applyDocumentLang() {
  try {
    document.documentElement.lang = resolveLocale() === 'zh' ? 'zh-CN' : 'en';
  } catch {
    // Non-browser environment — ignore.
  }
}

/** Persist a preference and notify listeners when the effective locale changes. */
export function setLocale(next) {
  const value = PREFS.includes(next) ? next : 'auto';
  const before = resolveLocale();
  pref = value;
  try {
    localStorage.setItem(LS_KEY, value);
  } catch {
    // localStorage unavailable — keep the in-memory preference.
  }
  applyDocumentLang();
  const after = resolveLocale();
  if (after !== before) {
    for (const fn of listeners) {
      try {
        fn(after, value);
      } catch (err) {
        console.error('[i18n] listener error', err);
      }
    }
    try {
      window.dispatchEvent(new CustomEvent('nv:locale-changed', { detail: { locale: after, pref: value } }));
    } catch {
      // Ignore.
    }
  }
  return after;
}

/** Subscribe to effective-locale changes; returns an unsubscribe function. */
export function onLocaleChange(fn) {
  if (typeof fn !== 'function') return () => {};
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

/**
 * Translate a flat key with optional {name} interpolation.
 * Falls back to English, then to the key itself so missing keys stay visible.
 */
export function t(key, vars = null) {
  if (key === null || key === undefined) return '';
  const k = String(key);
  const loc = resolveLocale();
  const dict = DICTS[loc] || DICTS.en;
  let value = dict[k];
  if (value === undefined) value = DICTS.en[k];
  if (value === undefined) value = k;
  if (!vars || typeof value !== 'string') return value;
  return value.replace(/\{(\w+)\}/g, (match, name) => (
    Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : match
  ));
}

/** True when a key exists in either dictionary (useful for optional labels). */
export function hasKey(key) {
  return DICTS.en[key] !== undefined || DICTS.zh[key] !== undefined;
}

applyDocumentLang();
