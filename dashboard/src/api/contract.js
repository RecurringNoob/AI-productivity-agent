/**
 * Everything the UI assumes about the backend's JSON lives here, in pure functions, so the
 * assumptions are in one place and are unit-tested (see contract.test.js).
 *
 * The backend is the source of truth: see /openapi.json. The original version of this
 * dashboard guessed these shapes instead, which silently produced an empty pending queue and
 * blank metrics against the real API.
 */

/** GET /agent/pending → { pending: [...], count }. A bare array is accepted too. */
export function normalizePending(data) {
  const list = Array.isArray(data) ? data : data?.pending;
  return Array.isArray(list) ? list : [];
}

/** GET /metrics → flat counters. Missing or invalid counters become 0, never "NaN". */
export function normalizeMetrics(data) {
  if (!data || typeof data !== 'object') return null;
  const n = (v) => (Number.isFinite(v) ? v : 0);
  return {
    awaiting:  n(data.pending_requires_review),
    confirmed: n(data.pending_confirmed),
    cancelled: n(data.pending_cancelled),
    failed:    n(data.pending_failed),
    expired:   n(data.pending_expired),
    events:    n(data.events_total),
  };
}

/**
 * Human-readable message for a non-2xx response.
 * Our errors are {detail: "text"}; FastAPI's own validation errors are {detail: [{msg, ...}]}.
 */
export function errorMessage(status, body) {
  const detail = body?.detail;
  if (typeof detail === 'string' && detail) return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail.map((e) => e?.msg ?? JSON.stringify(e)).join('; ');
  }
  if (status === 401) return 'Invalid or missing API key.';
  return `Request failed (${status})`;
}

/** Request headers; the key header is only sent when a key was entered. */
export function buildHeaders(apiKey) {
  const headers = { 'Content-Type': 'application/json' };
  if (apiKey) headers['X-API-Key'] = apiKey;
  return headers;
}

/**
 * Held emails are described as "[FLAGGED: sig_a, sig_b] meeting request …" by the backend.
 * Split that into structured parts so the UI can make the warning impossible to miss.
 */
export function parseDescription(description) {
  const text = typeof description === 'string' ? description : '';
  const match = /^\[FLAGGED:\s*([^\]]*)\]\s*([\s\S]*)$/.exec(text);
  if (!match) return { flagged: false, signals: [], text };
  const signals = match[1].split(',').map((s) => s.trim()).filter(Boolean);
  return { flagged: true, signals, text: match[2] };
}

/** The viewer's IANA zone, so "tomorrow at 2pm" in an email means the viewer's tomorrow. */
export function browserTimeZone() {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || undefined;
  } catch {
    return undefined;
  }
}
