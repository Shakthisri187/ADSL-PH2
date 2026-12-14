const BASE = '/api/coordinator';
const NET_BASE = '/api/network';

async function fetchJSON(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export const coordinatorApi = {
  getLive: (bank = 'ALL', limit = 60) =>
    fetchJSON(`${BASE}/live?bank=${bank}&limit=${limit}`),

  getDecisions: (params = {}) => {
    const q = new URLSearchParams();
    if (params.bank && params.bank !== 'ALL') q.set('bank', params.bank);
    if (params.decision) q.set('decision', params.decision);
    if (params.risk_level) q.set('risk_level', params.risk_level);
    if (params.transaction_id) q.set('transaction_id', params.transaction_id);
    if (params.coordination_id) q.set('coordination_id', params.coordination_id);
    q.set('limit', params.limit || 100);
    q.set('offset', params.offset || 0);
    return fetchJSON(`${BASE}/decisions?${q}`);
  },

  getDetail: (coordinationId) =>
    fetchJSON(`${BASE}/decisions/${coordinationId}`),

  getSummary: (bank = 'ALL') =>
    fetchJSON(`${BASE}/summary?bank=${bank}`),

  getConfig: () =>
    fetchJSON(`${BASE}/config`),

  health: () =>
    fetchJSON(`${BASE}/health`),

  // ── Network Monitoring, Provenance & Investigation APIs ────────────────────
  getMonitoredEntities: (limit = 60) =>
    fetchJSON(`${NET_BASE}/monitored?limit=${limit}`),

  getSubgraph: (accountId, depth = 2) =>
    fetchJSON(`${NET_BASE}/subgraph/${accountId}?depth=${depth}`),

  getChains: (accountId, depth = 3) =>
    fetchJSON(`${NET_BASE}/chains/${accountId}?depth=${depth}`),

  getProvenance: (accountId, maxHops = 3) =>
    fetchJSON(`${NET_BASE}/provenance/${accountId}?max_hops=${maxHops}`),

  getRiskPropagation: (accountId, directRisk = 0, behavRisk = 0) =>
    fetchJSON(`${NET_BASE}/propagation/${accountId}?direct_risk=${directRisk}&behav_risk=${behavRisk}`),

  getLiens: (params = {}) => {
    const q = new URLSearchParams();
    if (params.status && params.status !== 'ALL') q.set('status', params.status);
    if (params.bank && params.bank !== 'ALL') q.set('bank', params.bank);
    if (params.search) q.set('search', params.search);
    if (params.limit) q.set('limit', params.limit || 150);
    return fetchJSON(`${NET_BASE}/liens?${q}`);
  },

  getLienHistory: (params = {}) => {
    const q = new URLSearchParams();
    if (params.status && params.status !== 'ALL') q.set('status', params.status);
    if (params.bank && params.bank !== 'ALL') q.set('bank', params.bank);
    if (params.search) q.set('search', params.search);
    if (params.limit) q.set('limit', params.limit || 150);
    return fetchJSON(`${NET_BASE}/liens/history?${q}`);
  },

  releaseLien: (lienId, investigatorId, reason) =>
    fetchJSON(`${NET_BASE}/liens/${lienId}/release`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ investigator_id: investigatorId, reason }),
    }),

  getGNNRepresentation: () =>
    fetchJSON(`${NET_BASE}/gnn-representation`),

  // ── ADSL Central & Mule Network APIs ──────────────────────────────────────
  getMuleNetworks: () =>
    fetchJSON(`/api/adsl/mule-networks`),

  getMuleNetworkDetail: (networkId) =>
    fetchJSON(`/api/adsl/mule-networks/${networkId}`),

  getUnderReview: () =>
    fetchJSON(`/api/adsl/under-review`),

  executeReviewAction: (transactionId, action, investigatorId = 'COMPLIANCE_OFFICER_01', notes = '') =>
    fetchJSON(`/api/adsl/review/${transactionId}/action`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, investigator_id: investigatorId, notes }),
    }),

  executeAccountAction: (accountId, action, bank = 'SBI', investigatorId = 'COMPLIANCE_OFFICER_01', notes = '') =>
    fetchJSON(`/api/adsl/account/${accountId}/action`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, bank, investigator_id: investigatorId, notes }),
    }),

  getMonitoringCases: (status) =>
    fetchJSON(`/adsl/monitoring-cases${status ? `?status=${status}` : ''}`),

  getRlDecisions: (limit = 50) =>
    fetchJSON(`/adsl/rl-decisions?limit=${limit}`),

  getAdslTransactions: (limit = 60) =>
    fetchJSON(`/api/adsl/transactions?limit=${limit}`),

  getTransactionGraph: (transactionId) =>
    fetchJSON(`/api/adsl/transaction-graph/${transactionId}`),

  triggerMuleSinkFlow: () =>
    fetchJSON(`/api/adsl/simulate/mule-sink`, { method: 'POST' }),

  // ── Unsupervised Novelty Detection (EdgeGAE) APIs ─────────────────────────
  getNoveltyAssessment: (accountId, refresh = false) =>
    fetchJSON(`/api/adsl/novelty/account/${encodeURIComponent(accountId)}${refresh ? '?refresh=true' : ''}`),

  getNoveltyFlagged: (limit = 50, anomalousOnly = false) =>
    fetchJSON(`/api/adsl/novelty/flagged?limit=${limit}&anomalous_only=${anomalousOnly}`),

  // ── Unified ADSL OPT + EdgeGAE API ────────────────────────────────────────
  getUnifiedAssessment: (accountId) =>
    fetchJSON(`/api/adsl/unified/account/${encodeURIComponent(accountId)}`),

  // ── Phase II Multi-Agent Investigation, Memory & Forensic PDF APIs ─────────
  getPhase2Status: () =>
    fetchJSON(`/api/investigations/status`),

  startInvestigation: (accountId, bank = null, transactionId = null, forceNew = false) =>
    fetchJSON(`/api/investigations/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        account_id: accountId,
        bank,
        transaction_id: transactionId,
        trigger_source: 'SOC_DASHBOARD',
        force_new: forceNew,
      }),
    }),

  listInvestigations: (bank = 'ALL', status = 'ALL', limit = 30) =>
    fetchJSON(`/api/investigations?bank=${encodeURIComponent(bank)}&status=${encodeURIComponent(status)}&limit=${limit}`),

  getInvestigation: (caseId) =>
    fetchJSON(`/api/investigations/${encodeURIComponent(caseId)}`),

  recordInvestigationOutcome: (caseId, humanStatus, reviewerId = 'COMPLIANCE_OFFICER_01', notes = '') =>
    fetchJSON(`/api/investigations/${encodeURIComponent(caseId)}/outcome`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        human_status: humanStatus,
        reviewer_id: reviewerId,
        notes,
      }),
    }),

  getSimilarCases: (caseId, topK = 5) =>
    fetchJSON(`/api/investigations/${encodeURIComponent(caseId)}/similar?top_k=${topK}`),

  generateForensicReport: (caseId) =>
    fetchJSON(`/api/investigations/${encodeURIComponent(caseId)}/report`, {
      method: 'POST',
    }),

  getLatestForensicReport: (caseId) =>
    fetchJSON(`/api/investigations/${encodeURIComponent(caseId)}/report`),

  approveForensicReport: (caseId, approvedBy = 'COMPLIANCE_OFFICER_01', notes = '') =>
    fetchJSON(`/api/investigations/${encodeURIComponent(caseId)}/report/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ approved_by: approvedBy, notes }),
    }),

  getForensicPdfUrl: (caseId) =>
    `/api/investigations/${encodeURIComponent(caseId)}/report/pdf`,

  askInvestigationAssistant: (caseId, question) =>
    fetchJSON(`/api/investigations/${encodeURIComponent(caseId)}/assistant`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    }),

  // ── Master Phase II v1 APIs (Red Team vs Blue Team, Reviews, Learning, RL, Bank Reports) ──
  v1RedTeamStart: (payload) =>
    fetchJSON(`/api/v1/red-team/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v1RedTeamPause: () => fetchJSON(`/api/v1/red-team/pause`, { method: 'POST' }),
  v1RedTeamResume: () => fetchJSON(`/api/v1/red-team/resume`, { method: 'POST' }),
  v1RedTeamStop: () => fetchJSON(`/api/v1/red-team/stop`, { method: 'POST' }),
  v1RedTeamStatus: () => fetchJSON(`/api/v1/red-team/status`),
  v1RedTeamHistory: (limit = 50) => fetchJSON(`/api/v1/red-team/history?limit=${limit}`),
  v1RedTeamScenarios: () => fetchJSON(`/api/v1/red-team/scenarios`),

  v1GetTransactions: (limit = 50, bankScope = 'CONSORTIUM') =>
    fetchJSON(`/api/v1/transactions?limit=${limit}`, { headers: { 'X-Bank-Scope': bankScope } }),

  v1GetInvestigations: (status = 'ALL', limit = 50, bankScope = 'CONSORTIUM') =>
    fetchJSON(`/api/v1/investigations?status=${encodeURIComponent(status)}&limit=${limit}`, {
      headers: { 'X-Bank-Scope': bankScope },
    }),
  v1GetInvestigationDetail: (invId, bankScope = 'CONSORTIUM') =>
    fetchJSON(`/api/v1/investigations/${encodeURIComponent(invId)}`, {
      headers: { 'X-Bank-Scope': bankScope },
    }),

  v1SubmitReview: (payload) =>
    fetchJSON(`/api/v1/reviews`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  v1GetPendingReviews: (limit = 40) => fetchJSON(`/api/v1/reviews/pending?limit=${limit}`),
  v1GetReviewHistory: (limit = 50) => fetchJSON(`/api/v1/reviews/history?limit=${limit}`),

  v1GetLearningStatus: () => fetchJSON(`/api/v1/learning/status`),
  v1RetrainModel: (autoPromote = false, runSync = true) =>
    fetchJSON(`/api/v1/learning/retrain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ auto_promote_if_better: autoPromote, run_sync: runSync }),
    }),
  v1PromoteModel: (modelVersion, action = 'PROMOTE') =>
    fetchJSON(`/api/v1/learning/promote-model`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_version: modelVersion, action }),
    }),
  v1EvaluateRL: (episodes = 30) => fetchJSON(`/api/v1/rl/evaluate?episodes=${episodes}`, { method: 'POST' }),

  v1ApplyAction: (payload, bankScope = 'CONSORTIUM') =>
    fetchJSON(`/api/v1/actions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Bank-Scope': bankScope },
      body: JSON.stringify(payload),
    }),
  v1GenerateReport: (investigationId, bankScope = 'CONSORTIUM') =>
    fetchJSON(`/api/v1/reports/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Bank-Scope': bankScope },
      body: JSON.stringify({ investigation_id: investigationId, bank_scope: bankScope }),
    }),
  v1GetReports: (bankScope = 'CONSORTIUM', limit = 30) =>
    fetchJSON(`/api/v1/reports?limit=${limit}`, { headers: { 'X-Bank-Scope': bankScope } }),
  v1GetReportDetail: (reportId, bankScope = 'CONSORTIUM') =>
    fetchJSON(`/api/v1/reports/${encodeURIComponent(reportId)}`, { headers: { 'X-Bank-Scope': bankScope } }),
  v1GetReportPdfUrl: (reportId) => `/api/v1/reports/${encodeURIComponent(reportId)}/pdf`,
};



