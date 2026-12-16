import React, { useMemo, useState } from 'react';
import { SocLoginGate, SocShell, clearStoredSession, getStoredSession } from '@adsl/ui';
import { setSimulatorSession } from './api/simulatorV2Api.js';
import { ControlRail } from './components/ControlRail.jsx';
import { LiveFeedPanel } from './components/LiveFeedPanel.jsx';
import { TransactionDetailDrawer } from './components/TransactionDetailDrawer.jsx';
import { useTelemetryStream } from './hooks/useTelemetryStream.js';

function SimulatorWorkspace({ session, onLogout }) {
  const { snapshot, loading, error, streamState, refresh, reconnect } = useTelemetryStream();
  const [selectedTxId, setSelectedTxId] = useState(null);

  const kpis = useMemo(() => {
    const k = snapshot?.kpis || {};
    const avgMs = Number(k.avg_latency_ms || 0);
    const heldPct = Number(k.pct_held || 0);
    const lienInr = Number(k.funds_in_lien_inr || 0);

    return [
      {
        label: 'Txns / Sec',
        value: Number(k.txns_per_sec || 0).toFixed(2),
        sub: `${k.total_recent || 0} recent evaluations`,
        tone: 'green',
      },
      {
        label: 'Allowed vs Held',
        value: `${Number(k.pct_allowed || 0).toFixed(1)}% / ${heldPct.toFixed(1)}%`,
        sub: 'ALLOW vs WATCH/LIEN/HONEYPOT',
        tone: heldPct > 35 ? 'red' : heldPct > 15 ? 'amber' : 'green',
      },
      {
        label: 'Avg Latency',
        value: `${avgMs.toFixed(1)} ms`,
        sub: '6-stage coordinator budget < 200 ms',
        tone: avgMs > 180 ? 'red' : avgMs > 120 ? 'amber' : 'green',
      },
      {
        label: 'Funds in Lien',
        value: `INR ${lienInr.toLocaleString()}`,
        sub: `${k.active_holds_count || 0} active holds in escrow`,
        tone: lienInr > 0 ? 'amber' : 'green',
      },
    ];
  }, [snapshot]);

  return (
    <SocShell
      title="ADSL Simulator Console"
      streamStatus={streamState.status}
      streamLabel={streamState.label}
      kpis={kpis}
      rightSlot={
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span className="soc-chip soc-chip--green soc-mono">
            {String(session.role).toUpperCase()}
          </span>
          <button type="button" className="soc-btn" onClick={reconnect}>
            Reconnect Stream
          </button>
          <button type="button" className="soc-btn soc-btn--red" onClick={onLogout}>
            Sign Out
          </button>
        </div>
      }
    >
      <ControlRail automatedStatus={snapshot?.automated_status} onRefresh={refresh} />

      <LiveFeedPanel
        feed={snapshot?.feed || []}
        loading={loading}
        error={error}
        selectedTxId={selectedTxId}
        onSelectTx={(txId) => setSelectedTxId(txId)}
        onRetry={refresh}
      />

      <TransactionDetailDrawer
        transactionId={selectedTxId}
        onClose={() => setSelectedTxId(null)}
        onActionComplete={refresh}
      />
    </SocShell>
  );
}

export default function App() {
  const [session, setSession] = useState(() => {
    const s = getStoredSession('simulator');
    if (s) setSimulatorSession(s);
    return s;
  });

  const handleAuth = (sess) => {
    setSimulatorSession(sess);
    setSession(sess);
  };

  const handleLogout = () => {
    clearStoredSession('simulator');
    setSimulatorSession(null);
    setSession(null);
  };

  if (!session) {
    return (
      <SocLoginGate
        title="ADSL Simulator Console"
        dashboard="simulator"
        allowedRoleLabel="Operator / Bank Admin"
        defaultUsername="operator"
        credentialHint="Role login: operator / adsl-op-2026"
        onAuthenticated={handleAuth}
      />
    );
  }

  return <SimulatorWorkspace session={session} onLogout={handleLogout} />;
}
