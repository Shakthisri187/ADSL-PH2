function buildHeaders(role = 'investigator', bank = '', hasJson = true) {
  const headers = {
    'X-ADSL-Role': role,
    'X-ADSL-Actor': `PORTAL_${String(role).toUpperCase().replace(/[^A-Z0-9_]/g, '_')}`,
  };
  if (bank && role === 'bank-admin') headers['X-ADSL-Bank'] = bank;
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

async function reqJson(method, path, { role = 'investigator', bank = '', params, body } = {}) {
  const res = await fetch(withQuery(path, params), {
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
    const err = new Error(data?.error?.message || data?.detail || `HTTP ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export const extractPortalError = (err) => err?.message || 'Request failed';

export const portalApi = {
  listCases: (role, bank = '', sharedOnly = false) =>
    reqJson('GET', '/api/portal/cases', {
      role,
      bank,
      params: { shared_only: sharedOnly, bank: bank || undefined, limit: 80 },
    }),

  getDossier: (role, bank, caseId) =>
    reqJson('GET', `/api/portal/cases/${encodeURIComponent(caseId)}/dossier`, { role, bank }),

  getNotifications: (role, bank = '') =>
    reqJson('GET', '/api/portal/notifications', { role, bank, params: { limit: 30 } }),

  verifyReport: (role, payload) =>
    reqJson('POST', '/report/verify', { role, body: payload }),

  verifyBundle: (role, artifactId, payload) =>
    reqJson('POST', '/api/security/bundles/verify', {
      role,
      body: { artifact_id: artifactId, payload },
    }),

  createEvidenceRequest: (role, bank, payload) =>
    reqJson('POST', '/api/security/evidence-requests', { role, bank, body: payload }),

  answerEvidenceRequest: (role, bank, requestId, payload) =>
    reqJson('POST', `/api/security/evidence-requests/${encodeURIComponent(requestId)}/answer`, {
      role,
      bank,
      body: payload,
    }),

  listEvidenceRequests: (role, bank, caseId) =>
    reqJson('GET', '/api/security/evidence-requests', {
      role,
      bank,
      params: caseId ? { case_id: caseId } : undefined,
    }),

  downloadPdf: async (role, bank, accountId, caseId, txId) => {
    const res = await fetch('/api/agent/v2/dossier/pdf', {
      method: 'POST',
      headers: buildHeaders(role, bank, true),
      body: JSON.stringify({
        bank,
        account_id: accountId,
        case_id: caseId,
        transaction_id: txId,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.blob();
  },
};
