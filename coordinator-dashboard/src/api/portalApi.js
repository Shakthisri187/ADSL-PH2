let _portalSession = null;

export function setPortalSession(sess) {
  _portalSession = sess || null;
}

function buildHeaders(role = 'investigator', bank = '', hasJson = true, extraHeaders = {}) {
  const effRole = _portalSession?.role || role || 'investigator';
  const effActor = _portalSession?.actor || `PORTAL_${String(effRole).toUpperCase().replace(/[^A-Z0-9_]/g, '_')}`;
  const headers = {
    'X-ADSL-Role': effRole,
    'X-ADSL-Actor': effActor,
    ...extraHeaders,
  };
  if (_portalSession?.token) headers.Authorization = `Bearer ${_portalSession.token}`;
  if (bank && effRole === 'bank-admin') headers['X-ADSL-Bank'] = bank;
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

async function reqJson(method, path, { role = 'investigator', bank = '', params, body, headers = {} } = {}) {
  const res = await fetch(withQuery(path, params), {
    method,
    headers: buildHeaders(role, bank, body !== undefined, headers),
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
  listCases: (role, bank = '', sharedOnly = true) =>
    reqJson('GET', '/api/portal/cases', {
      role,
      bank,
      params: { shared_only: sharedOnly, bank: bank || undefined, limit: 80 },
    }),

  getDossier: (role, bank, caseId) =>
    reqJson('GET', `/api/portal/cases/${encodeURIComponent(caseId)}/dossier`, { role, bank }),

  getNotifications: (role, bank = '') =>
    reqJson('GET', '/api/portal/notifications', { role, bank, params: { limit: 30 } }),

  verifyUnlockReport: (role, reportId, accessKey) =>
    reqJson('POST', `/api/portal/reports/${encodeURIComponent(reportId)}/verify-unlock`, {
      role,
      body: { access_key: accessKey },
    }),

  submitDecision: (role, reportId, payload) =>
    reqJson('POST', `/api/portal/reports/${encodeURIComponent(reportId)}/submit-decision`, {
      role,
      body: payload,
    }),

  downloadUnlockedPdf: async (role, reportId, accessKey) => {
    const res = await fetch(`/api/portal/reports/${encodeURIComponent(reportId)}/pdf`, {
      method: 'GET',
      headers: buildHeaders(role, '', false, { 'X-Report-Access-Key': accessKey }),
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const d = await res.json();
        msg = d?.error?.message || d?.detail || msg;
      } catch {
        // ignore parse errors
      }
      throw new Error(msg);
    }
    return await res.blob();
  },

  verifyBundle: (role, artifactId, payload) =>
    reqJson('POST', '/api/security/bundles/verify', {
      role,
      body: { artifact_id: artifactId, payload },
    }),

  createEvidenceRequest: (role, bank, payload) =>
    reqJson('POST', '/api/security/evidence-requests', { role, bank, body: payload }),

  listEvidenceRequests: (role, bank, caseId) =>
    reqJson('GET', '/api/security/evidence-requests', {
      role,
      bank,
      params: caseId ? { case_id: caseId } : undefined,
    }),
};
