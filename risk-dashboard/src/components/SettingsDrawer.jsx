import React, { useEffect, useState } from 'react';
import { ActionChip, ErrorBanner, SideDrawer } from '@adsl/ui';
import { extractError, opsApi } from '../api/opsApi.js';

export function SettingsDrawer({ open, onClose, role, learning, onRefreshLearning }) {
  const [auditData, setAuditData] = useState(null);
  const [auditErr, setAuditErr] = useState(null);
  const [busy, setBusy] = useState(false);
  const [actionMsg, setActionMsg] = useState(null);

  const loadAudit = async () => {
    if (!open) return;
    setAuditErr(null);
    try {
      const res = await opsApi.getRestrictedAuditLogs(role, 25);
      setAuditData(res);
    } catch (err) {
      setAuditData(null);
      setAuditErr(extractError(err));
    }
  };

  useEffect(() => {
    loadAudit();
  }, [open, role]);

  const handleRollback = async (modelName) => {
    setBusy(true);
    setActionMsg(null);
    try {
      const res = await opsApi.rollbackBankModel(role, modelName);
      setActionMsg(`Rolled back ${modelName} -> ${res.model_version || 'previous active'}`);
      onRefreshLearning?.();
    } catch (err) {
      setAuditErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleDriftCheck = async () => {
    setBusy(true);
    setActionMsg(null);
    try {
      const res = await opsApi.triggerDriftCheck(role);
      setActionMsg(`Evidently drift check: drifted_cols=${res.drifted_columns_count}, retrained=${String(res.triggered_retrain)}`);
      onRefreshLearning?.();
    } catch (err) {
      setAuditErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const bankComp = learning?.bank_comparison || [];
  const driftRuns = learning?.drift_runs || [];
  const policyStatus = learning?.policy_status || {};

  return (
    <SideDrawer
      open={open}
      title="OPS SETTINGS & GOVERNANCE"
      subtitle={`Active RBAC Role: ${role}`}
      onClose={onClose}
    >
      {actionMsg && (
        <div className="soc-chip soc-chip--green" style={{ padding: '7px 10px' }}>
          {actionMsg}
        </div>
      )}

      {/* 1. Model Versions & Metrics per Bank */}
      <div className="d2-box">
        <div className="soc-section-label" style={{ marginBottom: 0 }}>Per-Bank Model Versions &amp; Hashes</div>
        {bankComp.map((m) => (
          <div
            key={m.bank}
            style={{
              padding: '7px 8px',
              background: 'var(--soc-bg)',
              border: '1px solid var(--soc-border)',
              borderRadius: 'var(--soc-radius-sm)',
              display: 'flex',
              flexDirection: 'column',
              gap: 4,
            }}
          >
            <div className="d2-kv-row">
              <span className="soc-mono" style={{ fontWeight: 600 }}>{m.bank} &middot; {m.model_version}</span>
              <button type="button" className="soc-btn" disabled={busy} onClick={() => handleRollback(m.model_name)}>
                Rollback
              </button>
            </div>
            <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)' }}>
              {m.model_family} | AUC={m.roc_auc}% | F1={m.f1}% | Brier={m.brier_score}
            </div>
            <div className="soc-mono" style={{ fontSize: 10, color: 'var(--soc-text-muted)' }}>
              sha256={m.artifact_hash?.slice(0, 24)}...
            </div>
          </div>
        ))}
      </div>

      {/* 2. Drift Monitoring */}
      <div className="d2-box">
        <div className="d2-kv-row">
          <span className="soc-section-label" style={{ marginBottom: 0 }}>Evidently Drift Detection</span>
          <button type="button" className="soc-btn soc-btn--amber" disabled={busy} onClick={handleDriftCheck}>
            Run Drift Check
          </button>
        </div>
        {driftRuns.length === 0 ? (
          <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>No drift runs logged yet.</div>
        ) : (
          driftRuns.slice(0, 4).map((d) => (
            <div key={d.drift_id} className="d2-kv-row soc-mono" style={{ fontSize: 11 }}>
              <span>{d.drift_id} (cols={d.drifted_columns_count})</span>
              <ActionChip action={d.dataset_drift_detected ? 'LIEN' : 'ALLOW'} label={d.dataset_drift_detected ? 'DRIFT' : 'STABLE'} />
            </div>
          ))
        )}
      </div>

      {/* 3. Policy Status */}
      <div className="d2-box">
        <div className="soc-section-label" style={{ marginBottom: 0 }}>RL Action Policy</div>
        <div className="soc-mono" style={{ fontSize: 11.5 }}>
          Mode: <strong>{String(policyStatus.mode || 'bandit').toUpperCase()}</strong> &middot; Experiences: {policyStatus.experiences_recorded || 0}
        </div>
        <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)' }}>
          {JSON.stringify(policyStatus.bandit_counts || {})}
        </div>
      </div>

      {/* 4. Restricted Audit Log (top-authority only) */}
      <div className="d2-box">
        <div className="d2-kv-row">
          <span className="soc-section-label" style={{ marginBottom: 0 }}>Restricted Audit Log (Top-Authority)</span>
          <button type="button" className="soc-btn" onClick={loadAudit}>Verify</button>
        </div>
        {auditErr ? (
          <ErrorBanner error={`Restricted: ${auditErr}`} />
        ) : auditData ? (
          <>
            <div className="d2-kv-row soc-mono" style={{ fontSize: 11 }}>
              <span>Entries: {auditData.total_entries}</span>
              <ActionChip action={auditData.valid ? 'ALLOW' : 'LIEN'} label={auditData.valid ? 'CHAIN VALID' : 'TAMPERED'} />
            </div>
            <div style={{ maxHeight: 180, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 }}>
              {(auditData.entries || []).slice(0, 12).map((e) => (
                <div key={e.audit_id} className="soc-mono" style={{ fontSize: 10.5, borderBottom: '1px solid var(--soc-border)', paddingBottom: 4 }}>
                  <div>#{e.audit_id} {e.action} ({e.actor_role})</div>
                  <div style={{ color: 'var(--soc-text-muted)' }}>hash={e.entry_hash?.slice(0, 16)}...</div>
                </div>
              ))}
            </div>
          </>
        ) : null}
      </div>
    </SideDrawer>
  );
}
