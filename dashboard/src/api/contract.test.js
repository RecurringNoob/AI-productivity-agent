import { describe, expect, it } from 'vitest';
import {
  browserTimeZone,
  buildHeaders,
  errorMessage,
  normalizeMetrics,
  normalizePending,
  parseDescription,
} from './contract';

describe('normalizePending', () => {
  it('unwraps the real response shape {pending, count}', () => {
    const items = [{ id: 'a' }, { id: 'b' }];
    expect(normalizePending({ pending: items, count: 2 })).toEqual(items);
  });

  it('still accepts a bare array', () => {
    expect(normalizePending([{ id: 'a' }])).toEqual([{ id: 'a' }]);
  });

  it.each([null, undefined, {}, { pending: 'nope' }, 42, 'x'])('returns [] for %j', (bad) => {
    expect(normalizePending(bad)).toEqual([]);
  });
});

describe('normalizeMetrics', () => {
  it('maps the backend counters', () => {
    expect(
      normalizeMetrics({
        pending_requires_review: 3, pending_confirmed: 5, pending_cancelled: 2,
        pending_failed: 1, pending_expired: 4, events_total: 9,
      }),
    ).toEqual({ awaiting: 3, confirmed: 5, cancelled: 2, failed: 1, expired: 4, events: 9 });
  });

  it('treats missing or invalid counters as 0 rather than NaN', () => {
    expect(normalizeMetrics({ pending_requires_review: 'x', events_total: null })).toEqual({
      awaiting: 0, confirmed: 0, cancelled: 0, failed: 0, expired: 0, events: 0,
    });
  });

  it('returns null when there is no usable body', () => {
    expect(normalizeMetrics(null)).toBeNull();
    expect(normalizeMetrics('oops')).toBeNull();
  });
});

describe('errorMessage', () => {
  it('uses a string detail (our own errors, e.g. the 409 slot conflict)', () => {
    expect(errorMessage(409, { detail: "Slot is no longer available: it now conflicts with 'Dentist'." }))
      .toBe("Slot is no longer available: it now conflicts with 'Dentist'.");
  });

  it('joins FastAPI validation errors', () => {
    const body = { detail: [{ msg: 'Value error, bad zone' }, { msg: 'field required' }] };
    expect(errorMessage(422, body)).toBe('Value error, bad zone; field required');
  });

  it('explains a 401 even when the body is empty', () => {
    expect(errorMessage(401, null)).toBe('Invalid or missing API key.');
  });

  it('falls back to the status code', () => {
    expect(errorMessage(502, undefined)).toBe('Request failed (502)');
  });
});

describe('buildHeaders', () => {
  it('omits the key header when no key was entered', () => {
    expect(buildHeaders('')).toEqual({ 'Content-Type': 'application/json' });
  });

  it('sends X-API-Key when one was entered', () => {
    expect(buildHeaders('s3cret')['X-API-Key']).toBe('s3cret');
  });
});

describe('parseDescription', () => {
  it('extracts the injection signals from a flagged hold', () => {
    const d = "[FLAGGED: override_instructions, persona_change] meeting request 'X' on 2027-01-01 10:30 UTC";
    expect(parseDescription(d)).toEqual({
      flagged: true,
      signals: ['override_instructions', 'persona_change'],
      text: "meeting request 'X' on 2027-01-01 10:30 UTC",
    });
  });

  it('leaves ordinary descriptions alone', () => {
    expect(parseDescription('Delete spam email (id=mail-3)')).toEqual({
      flagged: false, signals: [], text: 'Delete spam email (id=mail-3)',
    });
  });

  it('tolerates non-string input', () => {
    expect(parseDescription(undefined)).toEqual({ flagged: false, signals: [], text: '' });
  });
});

describe('browserTimeZone', () => {
  it('returns an IANA-looking zone (or undefined)', () => {
    const tz = browserTimeZone();
    expect(tz === undefined || /^[A-Za-z_]+(\/[A-Za-z_+\-0-9]+)*$/.test(tz)).toBe(true);
  });
});
