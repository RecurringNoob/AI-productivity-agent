import { useState, useEffect, useRef, useCallback } from 'react';
import {
  browserTimeZone,
  buildHeaders,
  errorMessage,
  normalizeMetrics,
  normalizePending,
} from '../api/contract';

const DEFAULT_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000';
const POLL_MS = 10_000;

class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

export function useAgentAPI() {
  const [baseUrl, setBaseUrl] = useState(DEFAULT_URL);
  const [connected, setConnected] = useState(false);
  const [health, setHealth] = useState('unknown'); // 'online' | 'offline' | 'unknown'
  const [metrics, setMetrics] = useState(null);
  const [pendingActions, setPendingActions] = useState([]);
  const [processing, setProcessing] = useState(false);
  const [responses, setResponses] = useState([]);
  const [activity, setActivity] = useState([]);

  // Connection settings live in a ref so the pollers always use the latest ones
  // without being re-created (and without stale closures).
  const conn = useRef({ baseUrl: DEFAULT_URL, apiKey: '' });
  const activityId = useRef(0);

  const addActivity = useCallback((text, color = 'var(--cyan)') => {
    const entry = {
      id: ++activityId.current,
      text,
      color,
      time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
    };
    setActivity((prev) => [entry, ...prev].slice(0, 10));
  }, []);

  /** One place for URL, auth header, JSON parsing and error text. */
  const request = useCallback(async (path, { method = 'GET', body, timeout = 15_000 } = {}) => {
    const { baseUrl: url, apiKey } = conn.current;
    const res = await fetch(`${url}${path}`, {
      method,
      headers: buildHeaders(apiKey),
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: AbortSignal.timeout(timeout),
    });
    let data = null;
    try { data = await res.json(); } catch { /* empty or non-JSON body */ }
    if (!res.ok) throw new ApiError(errorMessage(res.status, data), res.status);
    return data;
  }, []);

  /** Pull everything the panels show. Any failure marks the backend offline. */
  const refresh = useCallback(async () => {
    try {
      const [, m, p] = await Promise.all([
        request('/health', { timeout: 5_000 }),
        request('/metrics'),
        request('/agent/pending'),
      ]);
      setHealth('online');
      setMetrics(normalizeMetrics(m));
      setPendingActions(normalizePending(p));
      return { ok: true };
    } catch (e) {
      setHealth(e instanceof ApiError ? 'online' : 'offline'); // an HTTP error means it is up
      return { ok: false, error: e.message, status: e.status };
    }
  }, [request]);

  const connect = useCallback(async (url, apiKey = '') => {
    const cleanUrl = (url || DEFAULT_URL).trim().replace(/\/+$/, '');
    conn.current = { baseUrl: cleanUrl, apiKey: apiKey.trim() };
    setBaseUrl(cleanUrl);
    setHealth('unknown');

    const result = await refresh();
    if (result.ok) {
      setConnected(true);
      addActivity('Backend connected', 'var(--green)');
      return { ok: true };
    }
    setConnected(false);
    // /health is open; a 401 here means the server is up but wants a key.
    const needsKey = result.status === 401;
    return {
      ok: false,
      error: needsKey ? 'The server requires an API key.' : 'Cannot reach backend. Check the URL.',
    };
  }, [refresh, addActivity]);

  useEffect(() => {
    if (!connected) return undefined;
    const id = setInterval(refresh, POLL_MS);
    return () => clearInterval(id);
  }, [connected, refresh]);

  const runAgent = useCallback(async (userInput) => {
    if (!connected || processing) return { ok: false, error: 'Not ready' };
    setProcessing(true);
    addActivity(`Dispatched: "${userInput.slice(0, 40)}${userInput.length > 40 ? '…' : ''}"`, 'var(--cyan)');
    const start = Date.now();
    try {
      const data = await request('/agent/run', {
        method: 'POST',
        body: { user_input: userInput, user_timezone: browserTimeZone() },
        timeout: 60_000, // the model can take a while
      });
      const entry = {
        id: `resp-${Date.now()}`,
        query: userInput,
        response: data.response,
        agentUsed: data.agent_used,
        pendingId: data.pending_action_id,
        latency: Date.now() - start,
        timestamp: new Date(),
      };
      setResponses((prev) => [...prev, entry]);
      if (data.pending_action_id) {
        addActivity(`Staged for review: ${data.pending_action_id.slice(0, 8)}…`, 'var(--amber)');
      }
      refresh();
      return { ok: true, data: entry };
    } catch (e) {
      addActivity(`Error: ${e.message}`, 'var(--red)');
      return { ok: false, error: e.message };
    } finally {
      setProcessing(false);
    }
  }, [connected, processing, request, addActivity, refresh]);

  const resolveAction = useCallback(async (id, decision) => {
    const short = `${id.slice(0, 8)}…`;
    try {
      await request(`/agent/confirm/${id}`, { method: 'POST', body: { decision } });
      addActivity(
        `Action ${short} ${decision === 'confirm' ? 'confirmed' : 'cancelled'}`,
        decision === 'confirm' ? 'var(--green)' : 'var(--red)',
      );
      refresh();
      return { ok: true };
    } catch (e) {
      // 404/409/410 mean the action is no longer pending (e.g. the slot was taken while it
      // waited); refresh so the stale card goes away instead of sitting there.
      addActivity(`Could not resolve ${short}: ${e.message}`, 'var(--red)');
      refresh();
      return { ok: false, error: e.message, status: e.status };
    }
  }, [request, addActivity, refresh]);

  return {
    baseUrl, setBaseUrl,
    connected, health,
    metrics,
    pendingActions,
    processing,
    responses,
    activity,
    connect,
    runAgent,
    resolveAction,
  };
}
