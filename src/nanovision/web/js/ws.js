// NanoVision WebSocket client for /api/v1/ws.
// Protocol (docs/SPEC.md §5): every message is {"v":1,"type":"...","ts":...}.
// Auto-reconnects with exponential backoff (1s → 10s cap), sends a heartbeat
// ping every 30s and forces a reconnect if the connection looks stale.

import { state, setState } from './state.js';

// Extra listeners beyond the handlers passed to connectWs(). Pages can use
// WS.on('stream.stats', fn) without touching the global handlers map.
const listeners = new Map(); // type -> Set<fn> ('*' = all types)

export const WS = {
  /** Subscribe to server messages of `type` ('*' for all). Returns unsubscriber. */
  on(type, fn) {
    if (!type || typeof fn !== 'function') return () => {};
    let set = listeners.get(type);
    if (!set) {
      set = new Set();
      listeners.set(type, set);
    }
    set.add(fn);
    return () => {
      set.delete(fn);
    };
  },

  emit(type, msg) {
    const set = listeners.get(type);
    if (set) for (const fn of set) safeCall(fn, msg);
    const wild = listeners.get('*');
    if (wild) for (const fn of wild) safeCall(fn, type, msg);
  },

  /** True while the client intends to stay connected. */
  get active() {
    return !stopped;
  },
};

let sock = null;
let handlers = {};
let stopped = true;
let attempts = 0;
let reconnectTimer = null;
let heartbeatTimer = null;
let lastPong = 0;

function safeCall(fn, ...args) {
  try {
    fn(...args);
  } catch (err) {
    console.error('[ws] handler error', err);
  }
}

function status(next) {
  setState({ connected: next === 'open', wsStatus: next });
  if (typeof handlers.onStatus === 'function') safeCall(handlers.onStatus, next);
}

function wsUrl() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const token = state.token ? `?token=${encodeURIComponent(state.token)}` : '';
  return `${proto}://${location.host}/api/v1/ws${token}`;
}

function open() {
  if (stopped) return;
  let s;
  try {
    s = new WebSocket(wsUrl());
  } catch {
    scheduleReconnect();
    return;
  }
  sock = s;

  s.onopen = () => {
    attempts = 0;
    lastPong = Date.now();
    status('open');
    if (heartbeatTimer === null) {
      heartbeatTimer = setInterval(heartbeat, 30000);
    }
    // Subscribe to the default topic set plus "metrics" (tile live counters +
    // dashboard widgets). Servers without the metrics topic fall back to all
    // known topics, so sending this is safe during the rollout.
    try {
      s.send(JSON.stringify({ type: 'subscribe', topics: ['events', 'cameras', 'detections', 'metrics'] }));
    } catch {
      // Link dropped immediately — reconnect logic handles it.
    }
  };

  s.onmessage = (e) => {
    lastPong = Date.now();
    let msg;
    try {
      msg = JSON.parse(e.data);
    } catch {
      return; // Malformed frame — ignore.
    }
    if (!msg || typeof msg !== 'object' || typeof msg.type !== 'string') return;
    if (msg.type === 'pong') return;
    WS.emit(msg.type, msg);
    if (typeof handlers[msg.type] === 'function') safeCall(handlers[msg.type], msg);
    if (typeof handlers.onMessage === 'function') safeCall(handlers.onMessage, msg);
  };

  s.onclose = () => {
    if (sock === s) sock = null;
    status(stopped ? 'closed' : 'reconnecting');
    if (!stopped) scheduleReconnect();
  };

  s.onerror = () => {
    try {
      s.close();
    } catch {
      // Already closing.
    }
  };
}

function heartbeat() {
  if (!sock || sock.readyState !== WebSocket.OPEN) return;
  // No pong (or any frame) for over 65s → the link is half-dead; force close
  // so onclose schedules a fresh connection.
  if (Date.now() - lastPong > 65000) {
    try {
      sock.close();
    } catch {
      // Ignore.
    }
    return;
  }
  try {
    sock.send(JSON.stringify({ type: 'ping' }));
  } catch {
    // Send failure → onclose will fire.
  }
}

function scheduleReconnect() {
  clearTimeout(reconnectTimer);
  const delay = Math.min(10000, 1000 * Math.pow(2, Math.min(attempts, 4)));
  attempts += 1;
  reconnectTimer = setTimeout(open, delay);
}

function close() {
  stopped = true;
  clearTimeout(reconnectTimer);
  if (heartbeatTimer !== null) {
    clearInterval(heartbeatTimer);
    heartbeatTimer = null;
  }
  if (sock) {
    try {
      sock.close();
    } catch {
      // Ignore.
    }
    sock = null;
  }
  status('closed');
}

/**
 * Connect and dispatch server messages.
 * @param {Object} h handlers keyed by message type ('hello', 'event.created',
 *   'event.updated', 'camera.status', 'detections', 'stream.stats') plus
 *   optional onMessage(msg) and onStatus('open'|'reconnecting'|'closed').
 * @returns {{close: Function}} handle to disconnect.
 */
export function connectWs(h = {}) {
  handlers = h || {};
  stopped = false;
  attempts = 0;
  open();
  return { close };
}

/**
 * Force an immediate reconnect (user CTA). Resets the backoff and skips the
 * remaining reconnect delay; a healthy open socket is left untouched.
 */
export function reconnectNow() {
  if (stopped) return;
  if (sock && sock.readyState === WebSocket.OPEN) return;
  attempts = 0;
  clearTimeout(reconnectTimer);
  open();
}
