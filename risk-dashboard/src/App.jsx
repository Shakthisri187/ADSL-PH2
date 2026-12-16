import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { SocLoginGate, SocShell, clearStoredSession, getStoredSession } from '@adsl/ui';
import { extractError, opsApi, setOpsSession } from './api/opsApi.js';
import { CytoscapeGraphPanel } from './components/CytoscapeGraphPanel.jsx';
import { LearningProgressStrip } from './components/LearningProgressStrip.jsx';
import { OpsInspectorTabs } from './components/OpsInspectorTabs.jsx';
import { SettingsDrawer } from './components/SettingsDrawer.jsx';

function OpsWorkspace({ session, onLogout }) {
  const role = session.role;
  const bankScope = session.bank_scope || 'SBI';
  const [overview, setOverview] = useState(null);
  const [learning, setLearning] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const [selection, setSelection] = useState(null);
  const [caseDetail, setCaseDetail] = useState(null);
  const [caseLoading, setCaseLoading] = useState(false);
  const [caseError, setCaseError] = useState(null);
  const [settingsOpen, setSettingsOpen] = useState(false);

  // Graph scope modes: 'single' (1 active case), 'multi' (checked cases), 'entire' (full bank network)
  const [graphMode, setGraphMode] = useState('single');
  const [checkedCaseIds, setCheckedCaseIds] = useState([]);

  const fetchOverview = useCallback(async () => {
    try {
      const [ov, lp] = await Promise.all([
        opsApi.getOverview(role, 160, bankScope),
        opsApi.getLearningProgress(role),
      ]);
      setOverview(ov);
      setLearning(lp);
      setError(null);
    } catch (err) {
      setError(extractError(err));
    } finally {
      setLoading(false);
    }
  }, [role, bankScope]);

  const loadSelection = useCallback(
    async (sel, switchToSingle = false) => {
      if (!sel?.subjectKey) return;
      setSelection(sel);
      if (switchToSingle) {
        setGraphMode('single');
      }
      setCaseLoading(true);
      setCaseError(null);
      try {
        const det = await opsApi.getCaseDetail(role, sel.subjectKey, sel.bankHint || bankScope);
        setCaseDetail(det);
      } catch (err) {
        setCaseError(extractError(err));
      } finally {
        setCaseLoading(false);
      }
    },
    [role, bankScope]
  );

  // Auto-select top bank-scoped case on first load so graph & tabs open cleanly on a single case
  useEffect(() => {
    const cases = overview?.cases || [];
    if (!selection && cases.length > 0) {
      const first = cases[0];
      loadSelection(
        {
          subjectKey: first.case_id,
          accountToken: first.subject_token,
          bankHint: first.primary_bank,
          transactionId: first.trigger_transaction_id,
        },
        true
      );
    } else if (!selection && overview && cases.length === 0 && graphMode === 'single') {
      setGraphMode('entire');
    }
  }, [overview, selection, loadSelection, graphMode]);

  useEffect(() => {
    fetchOverview();
    const t = setInterval(fetchOverview, 6000);
    return () => clearInterval(t);
  }, [fetchOverview]);

  const refreshAll = useCallback(() => {
    fetchOverview();
    if (selection) loadSelection(selection, false);
  }, [fetchOverview, loadSelection, selection]);

  const handleToggleCaseCheck = useCallback((caseId) => {
    setCheckedCaseIds((prev) =>
      prev.includes(caseId) ? prev.filter((id) => id !== caseId) : [...prev, caseId]
    );
  }, []);

  const casesList = overview?.cases || [];

  const activeCaseObj = useMemo(() => {
    const cid = caseDetail?.case?.case_id || selection?.subjectKey;
    const tok = caseDetail?.subject_token || selection?.accountToken;
    return (
      casesList.find((c) => c.case_id === cid) ||
      casesList.find((c) => c.subject_token === tok) ||
      null
    );
  }, [casesList, caseDetail, selection]);

  // Filter full bank graph down to active case, checked cases, or entire bank network
  const displayedGraph = useMemo(() => {
    const raw = overview?.graph;
    if (!raw) return null;
    if (graphMode === 'entire') return raw;

    let allowedTokens = new Set();
    if (graphMode === 'multi') {
      const targets = casesList.filter((c) => checkedCaseIds.includes(c.case_id));
      const sourceList = targets.length > 0 ? targets : activeCaseObj ? [activeCaseObj] : [];
      sourceList.forEach((c) => {
        (c.subgraph_tokens || [c.subject_token]).forEach((t) => allowedTokens.add(t));
      });
    } else {
      if (activeCaseObj) {
        (activeCaseObj.subgraph_tokens || [activeCaseObj.subject_token]).forEach((t) =>
          allowedTokens.add(t)
        );
      } else if (selection?.accountToken) {
        allowedTokens.add(selection.accountToken);
        (raw.edges || []).forEach((e) => {
          if (e.source === selection.accountToken || e.target === selection.accountToken) {
            allowedTokens.add(e.source);
            allowedTokens.add(e.target);
          }
        });
      }
    }

    if (allowedTokens.size === 0) return raw;
    const nodes = (raw.nodes || []).filter((n) => allowedTokens.has(n.id));
    const edges = (raw.edges || []).filter(
      (e) => allowedTokens.has(e.source) && allowedTokens.has(e.target)
    );
    return { ...raw, nodes, edges };
  }, [overview?.graph, graphMode, casesList, checkedCaseIds, activeCaseObj, selection]);

  const kpis = useMemo(() => {
    const k = overview?.kpis || {};
    return [
      {
        label: 'Active Rings',
        value: Number(k.active_rings || 0),
        sub: `${bankScope} suspicious / shadow`,
        tone: Number(k.active_rings || 0) > 0 ? 'red' : 'green',
      },
      {
        label: 'Accounts Under Lien',
        value: Number(k.accounts_under_lien || 0),
        sub: `${bankScope} HELD / WATCH / SHADOW`,
        tone: Number(k.accounts_under_lien || 0) > 0 ? 'amber' : 'green',
      },
      {
        label: 'Funds Protected',
        value: `INR ${Number(k.funds_protected_inr || 0).toLocaleString()}`,
        sub: `${bankScope} escrow + refunded`,
        tone: 'green',
      },
      {
        label: 'Honeypot Sessions',
        value: Number(k.honeypot_sessions || 0),
        sub: `${bankScope} shadow-trapped`,
        tone: Number(k.honeypot_sessions || 0) > 0 ? 'red' : 'green',
      },
      {
        label: 'Pending Reviews',
        value: Number(k.pending_reviews || 0),
        sub: `${bankScope} open cases awaiting review`,
        tone: Number(k.pending_reviews || 0) > 0 ? 'amber' : 'green',
      },
    ];
  }, [overview, bankScope]);

  return (
    <SocShell
      title="ADSL Ops Console"
      streamStatus={error ? 'error' : 'connected'}
      streamLabel={error ? 'API ERROR' : `LIVE OPS · ${bankScope}`}
      kpis={kpis}
      rightSlot={
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span className="soc-chip soc-chip--green soc-mono">
            BANK-ADMIN &middot; {bankScope}
          </span>
          <button type="button" className="soc-btn" onClick={() => setSettingsOpen(true)}>
            Settings
          </button>
          <button type="button" className="soc-btn soc-btn--red" onClick={onLogout}>
            Sign Out
          </button>
        </div>
      }
    >
      <div className="d2-root">
        <div className="d2-main-split">
          <CytoscapeGraphPanel
            graph={displayedGraph}
            loading={loading}
            error={error}
            selectedKey={caseDetail?.subject_token || selection?.accountToken || ''}
            graphMode={graphMode}
            selectedCaseLabel={activeCaseObj?.case_id || caseDetail?.account_id || ''}
            checkedCount={checkedCaseIds.length}
            onChangeGraphMode={setGraphMode}
            onSelectSubject={(sel) => loadSelection(sel, false)}
            onRefresh={refreshAll}
          />

          <OpsInspectorTabs
            role={role}
            bankScope={bankScope}
            casesList={casesList}
            checkedCaseIds={checkedCaseIds}
            graphMode={graphMode}
            selection={selection}
            caseDetail={caseDetail}
            caseLoading={caseLoading}
            caseError={caseError}
            onToggleCheckCase={handleToggleCaseCheck}
            onChangeGraphMode={setGraphMode}
            onSelectCaseKey={(sel) => loadSelection(sel, true)}
            onRefreshAll={refreshAll}
          />
        </div>

        <LearningProgressStrip learning={learning} />
      </div>

      <SettingsDrawer
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        role={role}
        learning={learning}
        onRefreshLearning={fetchOverview}
      />
    </SocShell>
  );
}

export default function App() {
  const [session, setSession] = useState(() => {
    const s = getStoredSession('ops');
    if (s) setOpsSession(s);
    return s;
  });

  const handleAuth = (sess) => {
    setOpsSession(sess);
    setSession(sess);
  };

  const handleLogout = () => {
    clearStoredSession('ops');
    setOpsSession(null);
    setSession(null);
  };

  if (!session) {
    return (
      <SocLoginGate
        title="ADSL Ops Console"
        dashboard="ops"
        allowedRoleLabel="Bank Admin Only"
        defaultUsername="bank-admin"
        showBankSelect
        credentialHint="Bank Admin login: bank-admin / adsl-bank-2026 (select SBI / AXIS / IOB bank scope above)"
        onAuthenticated={handleAuth}
      />
    );
  }

  return <OpsWorkspace session={session} onLogout={handleLogout} />;
}
