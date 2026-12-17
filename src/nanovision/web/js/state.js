// NanoVision frontend state: minimal reactive store.
// Usage: import { state, setState, subscribe, persist } from './state.js';
// setState(patch) shallow-merges into `state` and notifies subscribers for
// every key present in the patch (values are NOT compared — pass a fresh
// reference, e.g. a copied Map, when mutating in place). subscribe() does not
// invoke the callback immediately; read `state` directly for the current value.

function lsGet(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

const LS_KEYS = {
  token: 'nv_token',
  wallLayout: 'nv_wall_layout',
  alarmSound: 'nv_alarm_sound',
};

export const state = {
  cameras: [],                    // serialized camera objects (see GET /cameras)
  rules: [],                      // serialized rule objects (see GET /rules)
  openEvents: new Map(),          // event id -> Event.to_api() (state === 'open')
  selectedCamera: null,           // camera id focused on the live wall
  wallLayout: lsGet(LS_KEYS.wallLayout) || 'auto', // 'auto' | '1' | '4' | '9' | '16'
  paused: false,                  // live wall paused (streams stopped)
  alarmSound: lsGet(LS_KEYS.alarmSound) === '1',
  token: lsGet(LS_KEYS.token) || '',
  system: null,                   // GET /system/info payload (polled)
  connected: false,               // websocket connected
  wsStatus: 'closed',             // 'open' | 'reconnecting' | 'closed'
  booted: false,                  // initial REST fetch attempted at least once
  booting: false,                 // initial REST fetch in flight
  bootError: null,                // initial REST fetch failure message (or null)
};

const subs = new Map(); // key -> Set<fn>

function safeCall(fn, ...args) {
  try {
    fn(...args);
  } catch (err) {
    // A broken subscriber must never take down the notify loop.
    console.error('[state] subscriber error', err);
  }
}

function notify(key) {
  const set = subs.get(key);
  if (set) for (const fn of set) safeCall(fn, state[key], state);
  const wild = subs.get('*');
  if (wild) for (const fn of wild) safeCall(fn, state);
}

/** Shallow-merge `patch` into state and notify subscribers of patched keys. */
export function setState(patch = {}) {
  const keys = Object.keys(patch);
  Object.assign(state, patch);
  for (const key of keys) notify(key);
  const wild = subs.get('*');
  if (wild) for (const fn of wild) safeCall(fn, state);
  if (keys.some((k) => k === 'wallLayout' || k === 'alarmSound' || k === 'token')) persist();
  return state;
}

/** Subscribe to changes of `key` ('*' for all). Returns an unsubscribe fn. */
export function subscribe(key, fn) {
  if (!key || typeof fn !== 'function') return () => {};
  let set = subs.get(key);
  if (!set) {
    set = new Set();
    subs.set(key, set);
  }
  set.add(fn);
  return () => {
    set.delete(fn);
  };
}

/** Persist user preferences (token, wall layout, alarm sound). */
export function persist() {
  try {
    localStorage.setItem(LS_KEYS.token, state.token || '');
    localStorage.setItem(LS_KEYS.wallLayout, state.wallLayout || 'auto');
    localStorage.setItem(LS_KEYS.alarmSound, state.alarmSound ? '1' : '0');
  } catch {
    // localStorage unavailable (private mode etc.) — non-fatal.
  }
}
