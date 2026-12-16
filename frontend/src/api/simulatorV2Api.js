import axios from 'axios';

const http = axios.create({
  baseURL: '/api/simulator/v2',
  timeout: 15000,
  headers: {
    'X-ADSL-Role': 'operator',
    'X-ADSL-Actor': 'SIMULATOR_OPERATOR',
  },
});

let _simSession = null;

export function setSimulatorSession(sess) {
  _simSession = sess || null;
  if (_simSession?.token) {
    http.defaults.headers.common.Authorization = `Bearer ${_simSession.token}`;
    http.defaults.headers.common['X-ADSL-Role'] = _simSession.role || 'operator';
    http.defaults.headers.common['X-ADSL-Actor'] = _simSession.actor || 'SIMULATOR_OPERATOR';
  } else {
    delete http.defaults.headers.common.Authorization;
    http.defaults.headers.common['X-ADSL-Role'] = 'operator';
    http.defaults.headers.common['X-ADSL-Actor'] = 'SIMULATOR_OPERATOR';
  }
}

export function extractErrorMessage(err) {
  return (
    err?.response?.data?.error?.message ||
    err?.response?.data?.detail ||
    err?.message ||
    'Request failed'
  );
}

export const fetchDashboardSnapshot = (limit = 40) =>
  http.get('/dashboard', { params: { limit } }).then((r) => r.data);

export const fetchTransactionDetail = (txId) =>
  http.get(`/transactions/${encodeURIComponent(txId)}/detail`).then((r) => r.data);

export const fetchSampleAccounts = (limitPerBank = 8) =>
  http.get('/accounts/sample', { params: { limit_per_bank: limitPerBank } }).then((r) => r.data);

export const previewPair = (params) => http.get('/preview', { params }).then((r) => r.data);

export const submitManualTx = (payload) => http.post('/manual/submit', payload).then((r) => r.data);

export const createManualChain = (hops) => http.post('/manual/chain', { hops }).then((r) => r.data);

export const stepManualChain = (chainId) =>
  http.post(`/manual/chain/${encodeURIComponent(chainId)}/step`).then((r) => r.data);

export const startAutomated = (config) => http.post('/automated/start', config).then((r) => r.data);
export const pauseAutomated = () => http.post('/automated/pause').then((r) => r.data);
export const resumeAutomated = () => http.post('/automated/resume').then((r) => r.data);
export const stopAutomated = () => http.post('/automated/stop').then((r) => r.data);
export const setAutomatedSpeed = (speed) => http.post('/automated/speed', { speed }).then((r) => r.data);

export const listScenarios = () => http.get('/scenarios').then((r) => r.data);
export const runScenario = (payload) => http.post('/scenario/run', payload).then((r) => r.data);
export const runMixed = (payload) => http.post('/mixed/run', payload).then((r) => r.data);
export const replayRun = (runId) => http.post(`/replay/${encodeURIComponent(runId)}`).then((r) => r.data);
export const fetchRunDetails = (runId) => http.get(`/runs/${encodeURIComponent(runId)}`).then((r) => r.data);

export const releaseHold = (senderBank, transactionId) =>
  http.post('/holds/release', { sender_bank: senderBank, transaction_id: transactionId, actor: 'CONTROL_SERVICE' }).then((r) => r.data);

export const refundHold = (senderBank, transactionId) =>
  http.post('/holds/refund', { sender_bank: senderBank, transaction_id: transactionId, actor: 'CONTROL_SERVICE' }).then((r) => r.data);

/**
 * Opens a live WebSocket stream to /api/simulator/v2/ws with automatic SSE (/api/simulator/v2/stream) fallback.
 */
export function connectTelemetryStream({ onSnapshot, onStatus, onError }) {
  let closed = false;
  let ws = null;
  let es = null;
  let retryTimer = null;

  const startSSE = () => {
    if (closed || es) return;
    onStatus?.('reconnecting', 'SSE FALLBACK');
    try {
      es = new EventSource('/api/simulator/v2/stream');
      es.addEventListener('snapshot', (ev) => {
        if (closed) return;
        try {
          onSnapshot?.(JSON.parse(ev.data));
          onStatus?.('connected', 'LIVE SSE');
        } catch {
          // ignore malformed frame
        }
      });
      es.onerror = () => {
        if (closed) return;
        onStatus?.('error', 'STREAM OFFLINE');
        onError?.('Live WebSocket & SSE streams lost connection.');
        es?.close();
        es = null;
        retryTimer = setTimeout(startWS, 2500);
      };
    } catch (e) {
      onStatus?.('error', 'STREAM ERROR');
      onError?.(e?.message || 'Unable to connect SSE fallback');
    }
  };

  const startWS = () => {
    if (closed) return;
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/api/simulator/v2/ws`;
    let openedOnce = false;

    try {
      ws = new WebSocket(wsUrl);
      ws.onopen = () => {
        if (closed) return;
        openedOnce = true;
        onStatus?.('connected', 'LIVE WS');
        onError?.(null);
      };
      ws.onmessage = (ev) => {
        if (closed) return;
        try {
          onSnapshot?.(JSON.parse(ev.data));
        } catch {
          // ignore malformed frame
        }
      };
      ws.onerror = () => {
        if (closed) return;
        if (!openedOnce) {
          ws?.close();
          ws = null;
          startSSE();
        }
      };
      ws.onclose = () => {
        if (closed) return;
        ws = null;
        if (!openedOnce) {
          startSSE();
        } else {
          onStatus?.('reconnecting', 'RECONNECTING');
          retryTimer = setTimeout(startWS, 2000);
        }
      };
    } catch {
      startSSE();
    }
  };

  startWS();

  return () => {
    closed = true;
    if (retryTimer) clearTimeout(retryTimer);
    try { ws?.close(); } catch {}
    try { es?.close(); } catch {}
  };
}
