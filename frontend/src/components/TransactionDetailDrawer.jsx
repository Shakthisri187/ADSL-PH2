import React, { useEffect, useState } from 'react';
import {
  ActionChip,
  BeliefBadge,
  ErrorBanner,
  LoadingState,
  RiskGaugeBar,
  SideDrawer,
} from '@adsl/ui';
import {
  extractErrorMessage,
  fetchTransactionDetail,
  refundHold,
  releaseHold,
} from '../api/simulatorV2Api.js';

function BaselineColumn({ title, base }) {
  if (!base || !base.found) {
    return (
      <div className="d1-panel-box">
        <div className="soc-section-label" style={{ marginBottom: 0 }}>{title}</div>
        <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>Baseline unavailable</div>
      </div>
    );
  }
  return (
    <div className="d1-panel-box">
      <div className="soc-section-label" style={{ marginBottom: 0 }}>
        {title} ({base.bank})
      </div>
      <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text)' }}>
        {base.account_id} &middot; {base.persona}
      </div>
      <div className="d1-kv-grid soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
        <div>Bal: INR {Number(base.current_balance || 0).toLocaleString()}</div>
        <div>Held: INR {Number(base.held_balance || 0).toLocaleString()}</div>
        <div>Avg Tx: INR {Number(base.rolling_avg_amount || 0).toLocaleString()}</div>
        <div>24h Cnt: {base.tx_count_24h}</div>
        <div>Fan In/Out: {base.fan_in_unique}/{base.fan_out_unique}</div>
        <div>Cross-Bank: {(Number(base.cross_bank_ratio || 0) * 100).toFixed(0)}%</div>
      </div>
    </div>
  );
}

export function TransactionDetailDrawer({ transactionId, onClose, onActionComplete }) {
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const load = async () => {
    if (!transactionId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetchTransactionDetail(transactionId);
      setDetail(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [transactionId]);

  const handleHoldAction = async (kind) => {
    if (!detail) return;
    setBusy(true);
    setError(null);
    try {
      if (kind === 'release') {
        await releaseHold(detail.source_bank, detail.transaction_id);
      } else {
        await refundHold(detail.source_bank, detail.transaction_id);
      }
      await load();
      onActionComplete?.();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const canResolveHold =
    detail && ['HELD', 'HELD_WATCH', 'HELD_SHADOW'].includes(String(detail.lifecycle_state || '').toUpperCase());

  return (
    <SideDrawer
      open={Boolean(transactionId)}
      title={String(transactionId || '').replace(/^TXN_(?:AUTO|SIM|ATK|RT|LIVE|MAN|SCEN|MIXED)_/, 'TXN_')}
      subtitle={detail ? `${detail.source_bank} -> ${detail.destination_bank} | INR ${Number(detail.amount || 0).toLocaleString()}` : ''}
      headerExtra={
        detail ? (
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <ActionChip action={detail.policy_action} />
            <ActionChip action={detail.lifecycle_state} />
            <span className="soc-chip" style={{ borderColor: 'var(--soc-border-strong)', color: 'var(--soc-text-secondary)' }}>
              {detail.meta_conformal_label}
            </span>
          </div>
        ) : null
      }
      onClose={onClose}
    >
      {error && <ErrorBanner error={error} onRetry={load} />}
      {loading && <LoadingState message="Loading forensic detail..." />}

      {detail && !loading && (
        <>
          {/* 1. Top 3 Contributing Signals */}
          <div>
            <div className="soc-section-label">Top 3 Contributing Signals</div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {(detail.top_3_signals || []).map((sig, idx) => (
                <div key={sig.signal} className="d1-panel-box" style={{ gap: 4 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                    <span style={{ fontWeight: 600 }}>#{idx + 1} {sig.signal}</span>
                    <span className="soc-mono" style={{ color: 'var(--soc-text-muted)' }}>{sig.detail}</span>
                  </div>
                  <RiskGaugeBar score={sig.score} />
                </div>
              ))}
            </div>
          </div>

          {/* 2. Bayesian Belief & Confidence Badge */}
          <div>
            <div className="soc-section-label">Belief &amp; Confidence Badge</div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <BeliefBadge
                label={`Sender (${detail.source_bank})`}
                belief={detail.belief_badge?.sender_belief}
                confidence={detail.belief_badge?.sender_confidence}
                role={detail.belief_badge?.sender_role}
              />
              <BeliefBadge
                label={`Receiver (${detail.destination_bank})`}
                belief={detail.belief_badge?.receiver_belief}
                confidence={detail.belief_badge?.receiver_confidence}
                role={detail.belief_badge?.receiver_role}
              />
            </div>
          </div>

          {/* 3. Sender & Receiver Baselines */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div className="soc-section-label" style={{ marginBottom: 0 }}>Account Baselines</div>
            <BaselineColumn title="Sender Baseline" base={detail.sender_baseline} />
            <BaselineColumn title="Receiver Baseline" base={detail.receiver_baseline} />
          </div>

          {/* Hold Lifecycle Operator Actions when applicable */}
          {canResolveHold && (
            <div className="d1-panel-box">
              <div className="soc-section-label" style={{ marginBottom: 0 }}>Hold Resolution Control</div>
              <div style={{ display: 'flex', gap: 8 }}>
                <button type="button" className="soc-btn soc-btn--green" style={{ flex: 1 }} disabled={busy} onClick={() => handleHoldAction('release')}>
                  Release to Receiver
                </button>
                <button type="button" className="soc-btn soc-btn--red" style={{ flex: 1 }} disabled={busy} onClick={() => handleHoldAction('refund')}>
                  Refund to Sender
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </SideDrawer>
  );
}
