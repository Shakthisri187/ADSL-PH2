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

  const fetchOverview = useCallback(async () => {
    try {
      const [ov, lp] = await Promise.all([
        opsApi.getOverview(role, 140),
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
  }, [role]);

  const loadSelection = useCallback(
    async (sel) => {
      if (!sel?.subjectKey) return;
      setSelection(sel);
      setCaseLoading(true);
      setCaseError(null);
      try {
        const det = await opsApi.getCaseDetail(role, sel.subjectKey, sel.bankHint);
        setCaseDetail(det);
      } catch (err) {
        setCaseError(extractError(err));
      } finally {
        setCaseLoading(false);
      }
    },
    [role]
  );

  useEffect(() => {
    fetchOverview();
    const t = setInterval(fetchOverview, 6000);
    return () => clearInterval(t);
  }, [fetchOverview]);

  const refreshAll = useCallback(() => {
    fetchOverview();
    if (selection) loadSelection(selection);
  }, [fetchOverview, loadSelection, selection]);

  const kpis = useMemo(() => {
    const k = overview?.kpis || {};
    return [
      {
        label: 'Active Rings',
        value: Number(k.active_rings || 0),
        sub: 'Suspicious / shadow components',
        tone: Number(k.active_rings || 0) > 0 ? 'red' : 'green',
      },
      {
        label: 'Accounts Under Lien',
        value: Number(k.accounts_under_lien || 0),
        sub: 'HELD / WATCH / SHADOW',
        tone: Number(k.accounts_under_lien || 0) > 0 ? 'amber' : 'green',
      },
      {
        label: 'Funds Protected',
        value: `INR ${Number(k.funds_protected_inr || 0).toLocaleString()}`,
        sub: 'Held in suspense + refunded',
        tone: 'green',
      },
      {
        label: 'Honeypot Sessions',
        value: Number(k.honeypot_sessions || 0),
        sub: 'Illusory shadow-trapped accounts',
        tone: Number(k.honeypot_sessions || 0) > 0 ? 'red' : 'green',
      },
      {
        label: 'Pending Reviews',
        value: Number(k.pending_reviews || 0),
        sub: 'Open cases awaiting analyst',
        tone: Number(k.pending_reviews || 0) > 0 ? 'amber' : 'green',
      },
    ];
  }, [overview]);

  return (
    <SocShell
      title="ADSL Ops Console"
      streamStatus={error ? 'error' : 'connected'}
      streamLabel={error ? 'API ERROR' : 'LIVE OPS'}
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
            graph={overview?.graph}
            loading={loading}
            error={error}
            selectedKey={selection?.accountToken || ''}
            onSelectSubject={loadSelection}
            onRefresh={refreshAll}
          />

          <OpsInspectorTabs
            role={role}
            bankScope={bankScope}
            selection={selection}
            caseDetail={caseDetail}
            caseLoading={caseLoading}
            caseError={caseError}
            onSelectCaseKey={loadSelection}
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
        credentialHint="Bank Admin login: bank-admin / adsl-bank-2026 (or sbi-admin, axis-admin, iob-admin)"
        onAuthenticated={handleAuth}
      />
    );
  }

  return <OpsWorkspace session={session} onLogout={handleLogout} />;
}
