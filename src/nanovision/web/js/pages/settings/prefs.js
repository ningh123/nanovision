/* NanoVision web — Settings › Preferences & Access section.
   Language preference (i18n getLocalePref/setLocale), shared alarm sound
   preference (state.alarmSound — same key as the Live topbar), API token and
   about. */

import { el, toast } from '../../ui.js';
import { state, setState } from '../../state.js';
import { getLocalePref, setLocale, t } from '../../i18n.js';
import { ensureSettingsStyles, card, kvRow } from './shared.js';

let hostEl = null;
let destroyed = false;

/* ------------------------------------------------------------- helpers ---- */

function beep() {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) {
    toast(t('settings.prefs.webaudioUnavailable'), 'error');
    return;
  }
  let ctx;
  try {
    ctx = new Ctx();
  } catch {
    toast(t('settings.prefs.audioStartFailed'), 'error');
    return;
  }
  const t0 = ctx.currentTime;
  for (const [freq, dt] of [[880, 0], [660, 0.18]]) {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.0001, t0 + dt);
    gain.gain.exponentialRampToValueAtTime(0.18, t0 + dt + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, t0 + dt + 0.16);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(t0 + dt);
    osc.stop(t0 + dt + 0.2);
  }
  setTimeout(() => {
    ctx.close().catch(() => { /* already closed */ });
  }, 600);
}

/* ------------------------------------------------------------- cards ---- */

function languageCard() {
  const panel = card(t('settings.prefs.language'), 'settings');
  const sel = el('select', {
    class: 'input',
    title: t('settings.prefs.language'),
    'aria-label': t('settings.prefs.langAria'),
  });
  for (const [value, label] of [
    ['auto', t('settings.prefs.langAuto')],
    ['zh', t('settings.prefs.langZh')],
    ['en', t('settings.prefs.langEn')],
  ]) {
    sel.append(el('option', { value }, [label]));
  }
  sel.value = getLocalePref();
  sel.addEventListener('change', () => {
    setLocale(sel.value);
    toast(t('settings.prefs.langChanged'), 'success', 2500);
  });
  panel.append(
    el('div', { class: 'nvs-field' }, [
      el('label', { class: 'nvs-label' }, [t('settings.prefs.language')]),
      sel,
      el('div', { class: 'nvs-hint' }, [t('settings.prefs.languageHint')]),
    ]),
  );
  return panel;
}

function alarmCard() {
  const panel = card(t('settings.prefs.alarms'), 'bell');

  /* alarm sound (state.alarmSound persisted by state.js) */
  const soundInput = el('input', { type: 'checkbox' });
  soundInput.checked = !!(state && state.alarmSound);
  soundInput.addEventListener('change', () => {
    setState({ alarmSound: soundInput.checked });
    toast(soundInput.checked
      ? t('settings.prefs.alarmSoundEnabled')
      : t('settings.prefs.alarmSoundMuted'), 'info');
  });
  const soundSw = el('label', { class: 'nvs-check-row' }, [
    el('span', { class: 'nvs-switch' }, [soundInput, el('span', { class: 'nvs-switch-ui' })]),
    el('span', {}, [t('settings.prefs.alarmSound')]),
  ]);

  const previewBtn = el('button', { class: 'btn btn-ghost', type: 'button' }, [t('settings.prefs.previewBeep')]);
  previewBtn.addEventListener('click', beep);

  panel.append(
    soundSw,
    el('div', { class: 'nvs-row-actions' }, [previewBtn]),
    el('div', { class: 'nvs-note' }, [t('settings.prefs.autoResolveNote')]),
  );
  return panel;
}

function accessCard() {
  const panel = card(t('settings.prefs.access'), 'settings');
  const tokenInp = el('input', {
    class: 'input',
    type: 'password',
    placeholder: t('settings.prefs.tokenPlaceholder'),
    autocomplete: 'off',
    'aria-label': t('settings.prefs.tokenPlaceholder'),
  });
  tokenInp.value = (state && state.token) || '';

  const saveBtn = el('button', { class: 'btn btn-primary', type: 'button' }, [t('settings.prefs.saveToken')]);
  saveBtn.addEventListener('click', () => {
    const v = tokenInp.value.trim();
    if (v) {
      setState({ token: v });
      toast(t('settings.prefs.tokenSaved'), 'success');
    } else {
      setState({ token: '' });
      toast(t('settings.prefs.tokenCleared'), 'info');
    }
  });

  panel.append(
    el('div', { class: 'nvs-field' }, [tokenInp]),
    el('div', { class: 'nvs-row-actions' }, [saveBtn]),
    el('div', { class: 'nvs-note' }, [t('settings.prefs.tokenNote')]),
  );
  return panel;
}

function aboutCard() {
  const panel = card(t('settings.prefs.about'), 'live');
  const version = (state && state.system && state.system.version) || '—';
  panel.append(
    el('div', { class: 'nvs-sub' }, [t('settings.system.aboutText')]),
    kvRow(t('settings.system.kv.version'), version),
  );
  return panel;
}

/* --------------------------------------------------------------- page ---- */

function buildRoot() {
  const head = el('div', { class: 'nvs-section-head' }, [
    el('div', {}, [
      el('h2', { class: 'nvs-h2' }, [t('settings.prefs.heading')]),
      el('div', { class: 'nvs-sub' }, [t('settings.prefs.subtitle')]),
    ]),
  ]);
  return el('div', { class: 'nvs-section nvs-prefs' }, [
    head,
    el('div', { class: 'nvs-prefs-grid' }, [
      languageCard(),
      alarmCard(),
      accessCard(),
    ]),
  ]);
}

export function render(host) {
  ensureSettingsStyles();
  destroyed = false;
  hostEl = host;
  host.replaceChildren(buildRoot());
}

export function destroy() {
  destroyed = true;
  hostEl = null;
}
