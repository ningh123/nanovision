/* NanoVision web — Settings page (#/settings).
   Internal left sub-nav with five sections (?tab=):
     cameras  Cameras (table / add / edit / delete cascade)
     rules    Rules & Templates (+ capability packs subsection)
     storage  Storage & Data (usage, automatic + manual cleanup)
     system   System & Health
     prefs    Preferences & Access

   Deep links preserved: ?tab=cameras&add=1, ?tab=rules&new=1&template=<id>,
   ?tab=rules&packs=1. */

import { el, icon as uiIcon } from '../ui.js';
import { t } from '../i18n.js';
import { ensureSettingsStyles } from './settings/shared.js';
import * as camerasSection from './settings/cameras.js';
import * as rulesSection from './settings/rules.js';
import * as storageSection from './settings/storage.js';
import * as systemSection from './settings/system.js';
import * as prefsSection from './settings/prefs.js';

export let title = t('settings.title');

const SECTIONS = [
  { id: 'cameras', labelKey: 'settings.nav.cameras', icon: 'cameras', mod: camerasSection },
  { id: 'rules', labelKey: 'settings.nav.rules', icon: 'rules', mod: rulesSection },
  { id: 'storage', labelKey: 'settings.nav.storage', icon: 'box', mod: storageSection },
  { id: 'system', labelKey: 'settings.nav.system', icon: 'activity', mod: systemSection },
  { id: 'prefs', labelKey: 'settings.nav.prefs', icon: 'settings', mod: prefsSection },
];

let rootEl = null;
let navEl = null;
let contentEl = null;
let navItems = new Map();
let currentTab = 'cameras';
let currentSection = null;
let destroyed = false;

/* ------------------------------------------------------------- helpers ---- */

function tabParam(params) {
  const raw = params && typeof params.get === 'function' ? params.get('tab') : null;
  return SECTIONS.some((s) => s.id === raw) ? raw : 'cameras';
}

function sectionById(id) {
  return SECTIONS.find((s) => s.id === id) || SECTIONS[0];
}

function setActiveNav() {
  for (const [id, item] of navItems) {
    const active = id === currentTab;
    item.classList.toggle('active', active);
    if (active) item.setAttribute('aria-current', 'page');
    else item.removeAttribute('aria-current');
  }
}

function syncHashForTab() {
  try {
    const next = `#/settings?tab=${currentTab}`;
    if (location.hash !== next) {
      history.replaceState(null, '', `${location.pathname}${location.search}${next}`);
    }
  } catch {
    /* replaceState unavailable — tab still works in memory */
  }
}

function destroySection() {
  if (currentSection && typeof currentSection.destroy === 'function') {
    try { currentSection.destroy(); } catch (err) { console.error('[settings] section destroy failed', err); }
  }
  currentSection = null;
}

function renderSection(params) {
  if (!contentEl || destroyed) return;
  destroySection();
  const section = sectionById(currentTab);
  currentSection = section.mod;
  const host = el('div', { class: 'nvs-section-host' });
  contentEl.replaceChildren(host);
  try {
    section.mod.render(host, params || new URLSearchParams());
  } catch (err) {
    console.error('[settings] section render failed', err);
    host.replaceChildren(el('div', { class: 'panel empty-state nvs-empty' }, [
      uiIcon('warning', 26),
      el('div', {}, [t('settings.common.failed')]),
      el('div', { class: 'nvs-sub' }, [String((err && err.message) || err)]),
    ]));
  }
}

function switchTab(tab) {
  if (tab === currentTab) return;
  currentTab = tab;
  setActiveNav();
  syncHashForTab();
  renderSection(new URLSearchParams(`tab=${tab}`));
}

/* --------------------------------------------------------------- shell ---- */

function buildShell() {
  title = t('settings.title');
  navItems = new Map();
  navEl = el('nav', { class: 'nvs-subnav', 'aria-label': t('settings.navAria') });
  for (const sec of SECTIONS) {
    const item = el('a', {
      class: 'nvs-subnav-item',
      href: `#/settings?tab=${sec.id}`,
    }, [
      uiIcon(sec.icon, 17),
      el('span', {}, [t(sec.labelKey)]),
    ]);
    item.addEventListener('click', (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
      e.preventDefault();
      switchTab(sec.id);
    });
    navItems.set(sec.id, item);
    navEl.append(item);
  }

  contentEl = el('div', { class: 'nvs-content' });
  rootEl = el('div', { class: 'nvs-page' }, [
    el('div', { class: 'nvs-layout' }, [navEl, contentEl]),
  ]);
}

/* --------------------------------------------------------- router API ---- */

export function render(container, params = null) {
  ensureSettingsStyles();
  destroyed = false;
  const q = params && typeof params.has === 'function' ? params : new URLSearchParams();
  currentTab = tabParam(q);
  buildShell();
  if (container) container.replaceChildren(rootEl);
  setActiveNav();
  renderSection(q);
}

/** Router hook: hash changed while Settings is already mounted. */
export function onRouteParams(params) {
  if (destroyed || !rootEl || !params || typeof params.has !== 'function') return;
  const nextTab = tabParam(params);
  if (nextTab !== currentTab) {
    currentTab = nextTab;
    setActiveNav();
    renderSection(params);
    return;
  }
  setActiveNav();
  if (currentSection && typeof currentSection.onParams === 'function') {
    try {
      currentSection.onParams(params);
    } catch (err) {
      console.error('[settings] onParams failed', err);
    }
  }
}

export function destroy() {
  destroyed = true;
  destroySection();
  rootEl = null;
  navEl = null;
  contentEl = null;
  navItems = new Map();
  currentTab = 'cameras';
}
