let _opsSession = null;

export function setOpsSession(sess) {
  _opsSession = sess || null;
}

function buildHeaders(role = 'bank-admin', bank = '', hasJson = true) {
  const effRole = _opsSession?.role || role || 'bank-admin';
  const effActor = _opsSession?.actor || `OPS_${String(effRole).toUpperCase().replace(/[^A-Z0-9_]/g, '_')}`;
  const effBank = bank || _opsSession?.bank_scope || '';
  const headers = {
    'X-ADSL-Role': effRole,
    'X-ADSL-Actor': effActor,
  };
  if (_opsSession?.token) headers.Authorization = `Bearer ${_opsSession.token}`;
  if (effBank) headers['X-ADSL-Bank'] = effBank;
  if (hasJson) headers['Content-Type'] = 'application/json';
  return headers;
}

function withQuery(path, params) {
  if (!params) return path;
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== '') qs.set(k, String(v));
  });
  const s = qs.toString();
  return s ? `${path}?${s}` : path;
}

async function requestJson(method, path, { role = 'operator', bank = '', params, body } = {}) {
  const url = withQuery(path, params);
  const res = await fetch(url, {
    method,
    headers: buildHeaders(role, bank, body !== undefined),
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const msg = data?.error?.message || data?.detail || `HTTP ${res.status}`;
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data;
}

export function extractError(err) {
  return err?.message || 'Request failed';
}

export const opsApi = {
  getOverview: (role, edgeLimit = 140, bank = '') =>
    requestJson('GET', '/api/ops/overview', {
      role,
      bank,
      params: { edge_limit: edgeLimit, bank: bank || undefined },
    }),

  getCaseDetail: (role, subjectKey, bankHint) =>
    requestJson('GET', `/api/ops/cases/${encodeURIComponent(subjectKey)}`, {
      role,
      params: bankHint ? { bank_hint: bankHint } : undefined,
    }),

  getLearningProgress: (role) => requestJson('GET', '/api/ops/learning-progress', { role }),

  releaseHold: (role, bank, txId) =>
    requestJson('POST', `/api/safety/holds/${bank}/${encodeURIComponent(txId)}/release`, {
      role,
      bank,
      body: { actor: 'CONTROL_SERVICE', reason: 'Approved release from ADSL Ops Console' },
    }),

  refundHold: (role, bank, txId) =>
    requestJson('POST', `/api/safety/holds/${bank}/${encodeURIComponent(txId)}/refund`, {
      role,
      bank,
      body: { actor: 'CONTROL_SERVICE', reason: 'Refunded hold from ADSL Ops Console' },
    }),

  runAgentInvestigate: (role, payload) =>
    requestJson('POST', '/api/agent/v2/investigate', { role, body: payload }),

  askAdsl: (role, payload) =>
    requestJson('POST', '/api/agent/v2/ask', { role, body: payload }),

  listReports: (role, bank = '') =>
    requestJson('GET', '/api/ops/reports', {
      role,
      bank,
      params: { bank: bank || undefined, limit: 80 },
    }),

  generateSignedReport: (role, payload) =>
    requestJson('POST', '/api/ops/reports/generate', { role, body: payload }),

  revealReportKey: (role, reportId, password) =>
    requestJson('POST', `/api/ops/reports/${encodeURIComponent(reportId)}/reveal-key`, {
      role,
      body: { password },
    }),

  verifyAndViewReport: (role, reportId, accessKey) =>
    requestJson('POST', `/api/ops/reports/${encodeURIComponent(reportId)}/verify-view`, {
      role,
      body: { access_key: accessKey },
    }),

  verifyReport: (role, payload) =>
    requestJson('POST', '/report/verify', { role, body: payload }),

  shareReportToPortal: (role, reportId, portalNotes = '') =>
    requestJson('POST', `/api/ops/reports/${encodeURIComponent(reportId)}/share`, {
      role,
      body: { portal_notes: portalNotes },
    }),

  downloadDraftPdf: async (role, payload) => {
    const res = await fetch('/api/agent/v2/dossier/pdf', {
      method: 'POST',
      headers: buildHeaders(role, '', true),
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    return { data: blob };
  },

  getReviewQueue: (role, bank = '') =>
    requestJson('GET', '/api/review-learning/queue', {
      role,
      bank,
      params: { status: 'PENDING', bank: bank || undefined, limit: 50 },
    }),

  submitReview: (role, payload) =>
    requestJson('POST', '/api/review-learning/submit', { role, body: payload }),

  triggerDriftCheck: (role) =>
    requestJson('POST', '/api/review-learning/drift/check', { role, params: { auto_retrain: true } }),

  rollbackBankModel: (role, modelName) =>
    requestJson('POST', '/api/bank-models/rollback', { role, body: { model_name: modelName, actor: 'OPS_SETTINGS' } }),

  getRestrictedAuditLogs: (role, limit = 50) =>
    requestJson('GET', '/api/security/audit-logs', { role, params: { limit } }),

  listEvidenceRequests: (role, bank = '') =>
    requestJson('GET', '/api/ops/evidence-requests', { role, bank, params: bank ? { bank } : undefined }),

  answerEvidenceRequest: (role, bank, requestId, answerNotes) =>
    requestJson('POST', `/api/security/evidence-requests/${encodeURIComponent(requestId)}/answer`, {
      role,
      bank,
      body: { answer_notes: answerNotes, status: 'FULFILLED' },
    }),
};
