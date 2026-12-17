// NanoVision REST client for /api/v1.
// Errors are thrown as ApiError{code, message, status, details} parsed from the
// backend error envelope {"error": {"code", "message", "details"}}.

import { state } from './state.js';

export class ApiError extends Error {
  /**
   * @param {string} code machine-readable error code (e.g. 'not_found')
   * @param {string} message human-readable message
   * @param {number} status HTTP status code (0 for network failures)
   * @param {object|null} details optional details object from the envelope
   */
  constructor(code, message, status = 0, details = null) {
    super(message);
    this.name = 'ApiError';
    this.code = code || 'unknown_error';
    this.message = message || 'Request failed';
    this.status = status;
    this.details = details;
  }
}

/**
 * Perform a request against /api/v1. `path` starts with '/'.
 * `opts.headers` carries extra headers (e.g. { 'If-Match': '"12"' } revision
 * guards passed by pages as api.patch(path, body, revHeaders(resource))).
 * Returns parsed JSON (null for 204). Throws ApiError on failure.
 */
export async function api(method, path, body = null, opts = null) {
  const headers = {};
  if (opts && typeof opts === 'object' && opts.headers) {
    for (const [k, v] of Object.entries(opts.headers)) {
      if (v !== undefined && v !== null) headers[k] = String(v);
    }
  }
  if (body !== null && body !== undefined) headers['Content-Type'] = 'application/json';
  if (state.token) headers['Authorization'] = `Bearer ${state.token}`;

  let res;
  try {
    res = await fetch('/api/v1' + path, {
      method,
      headers,
      body: body === null || body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (err) {
    throw new ApiError('network_error', err && err.message ? err.message : 'Network request failed', 0);
  }

  if (res.status === 204) return null;

  let data = null;
  try {
    data = await res.json();
  } catch {
    // Non-JSON body — leave data null.
  }

  if (!res.ok) {
    const env = data && data.error ? data.error : {};
    throw new ApiError(
      env.code || 'http_error',
      env.message || res.statusText || `HTTP ${res.status}`,
      res.status,
      env.details || null,
    );
  }
  return data;
}

api.get = (path, opts) => api('GET', path, null, opts);
api.post = (path, body, opts) => api('POST', path, body === undefined ? {} : body, opts);
api.patch = (path, body, opts) => api('PATCH', path, body === undefined ? {} : body, opts);
api.del = (path, opts) => api('DELETE', path, null, opts);

/**
 * Build a URL for media endpoints (MJPEG streams, JPEG snapshots) under
 * /api/v1. Appends `?token=` so <img> tags work when auth is enabled
 * (Bearer headers cannot be set on img src).
 * Query params must be passed via `params`; a query string embedded in `path`
 * (legacy call sites) is merged into the same query string.
 */
export function mediaUrl(path, params = {}) {
  let p = String(path || '');
  const merged = { ...params };
  const qi = p.indexOf('?');
  if (qi >= 0) {
    const legacy = new URLSearchParams(p.slice(qi + 1));
    p = p.slice(0, qi);
    for (const [k, v] of legacy.entries()) {
      if (!(k in merged)) merged[k] = v;
    }
  }
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(merged)) {
    if (v !== undefined && v !== null) q.set(k, String(v));
  }
  if (state.token) q.set('token', state.token);
  const qs = q.toString();
  return `/api/v1${p}${qs ? '?' + qs : ''}`;
}
