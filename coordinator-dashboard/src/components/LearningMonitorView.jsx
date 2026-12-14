import React, { useState, useEffect, useCallback } from 'react';
import { coordinatorApi } from '../api';
import { RefreshCw, Play } from 'lucide-react';

export function LearningMonitorView() {
  const [status, setStatus] = useState(null);
  const [rlEval, setRlEval] = useState(null);
  const [retrainResult, setRetrainResult] = useState(null);
  const [busy, setBusy] = useState(false);

  const loadAll = useCallback(async () => {
    try {
      const res = await coordinatorApi.v1GetLearningStatus();
      setStatus(res);
    } catch (e) {
      console.error(e);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const handleRetrain = async () => {
    setBusy(true);
    try {
      const res = await coordinatorApi.v1RetrainModel(false, true);
      setRetrainResult(res);
      await loadAll();
    } finally {
      setBusy(false);
    }
  };

  const handleEvalRL = async () => {
    setBusy(true);
    try {
      const res = await coordinatorApi.v1EvaluateRL(30);
      setRlEval(res);
      await loadAll();
    } finally {
      setBusy(false);
    }
  };

  const handlePromote = async (ver, action) => {
    await coordinatorApi.v1PromoteModel(ver, action);
    await loadAll();
  };

  return (
    <div style={{ padding: '20px 28px', display: 'flex', flexDirection: 'column', gap: 16, maxWidth: 1460, margin: '0 auto', color: '#E2E8F0' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: 10 }}>
        <div>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#F1F5F9', margin: 0 }}>Learning &amp; Model Monitoring</h2>
          <div style={{ fontSize: '0.74rem', color: '#94A3B8', marginTop: 2 }}>
            Verified human-feedback datasets, leakage-free held-out evaluation gates, model promotion/rollback, and Q-learning RL performance
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button disabled={busy} onClick={handleRetrain} style={btnStyle('#2563EB')}>
            <Play size={12} /> Evaluate &amp; Retrain Candidate
          </button>
          <button disabled={busy} onClick={handleEvalRL} style={btnStyle('#1E293B')}>
            <Play size={12} /> Evaluate RL vs Baseline
          </button>
          <button onClick={loadAll} style={btnStyle('#1E293B')}>
            <RefreshCw size={12} /> Refresh
          </button>
        </div>
      </div>

      {retrainResult && (
        <div className="mono" style={{ ...panelStyle, fontSize: '0.73rem', color: '#93C5FD' }}>
          Retrain Status: {retrainResult.status} {retrainResult.gate_reason ? `| ${retrainResult.gate_reason}` : `| ${retrainResult.message || ''}`}
        </div>
      )}
      {rlEval && (
        <div className="mono" style={{ ...panelStyle, fontSize: '0.73rem', color: '#6EE7B7' }}>
          RL Q-Policy Eval ({rlEval.episodes_evaluated} episodes): RL Avg Reward={rlEval.rl_avg_reward} vs Baseline={rlEval.baseline_avg_reward} (Gain={rlEval.improvement}) | Learned Q-States={rlEval.q_states_learned}
        </div>
      )}

      {/* Active Model & Dataset Counts */}
      {status && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
          <div style={panelStyle}>
            <div style={secHeader}>Active Production Model</div>
            <div className="mono" style={{ fontSize: '0.8rem', fontWeight: 700, marginBottom: 6 }}>{status.active_model_version}</div>
            <div className="mono" style={{ fontSize: '0.72rem', color: '#94A3B8' }}>
              Precision: {status.active_model_metrics?.precision ?? 'N/A'} | Recall: {status.active_model_metrics?.recall ?? 'N/A'} | F1: {status.active_model_metrics?.f1 ?? 'N/A'} | Brier: {status.active_model_metrics?.brier_score ?? 'N/A'}
            </div>
            {status.active_model_metrics?.experimental_cold_start && (
              <div style={{ fontSize: '0.7rem', color: '#FBBF24', marginTop: 4 }}>
                Experimental cold-start baseline — accumulate verified human reviews to promote retrained versions.
              </div>
            )}
          </div>

          <div style={panelStyle}>
            <div style={secHeader}>Verified Feedback Dataset Counts</div>
            <div className="mono" style={{ fontSize: '0.75rem', display: 'flex', gap: 16, flexWrap: 'wrap' }}>
              <span>HUMAN_REVIEWED: {status.dataset_counts?.HUMAN_REVIEWED || 0}</span>
              <span>CONFIRMED_GROUND_TRUTH: {status.dataset_counts?.CONFIRMED_GROUND_TRUTH || 0}</span>
              <span>DISPUTED (Excluded): {status.dataset_counts?.DISPUTED || 0}</span>
              <span>INCONCLUSIVE (Excluded): {status.dataset_counts?.INCONCLUSIVE || 0}</span>
            </div>
          </div>
        </div>
      )}

      {/* Model Versions & Promotion Gate Table */}
      <div style={panelStyle}>
        <div style={secHeader}>Model Versions &amp; Rollback Control</div>
        <table style={tblStyle}>
          <thead>
            <tr style={thRowStyle}>
              <th style={thStyle}>Version</th>
              <th style={thStyle}>Dataset</th>
              <th style={thStyle}>Status</th>
              <th style={thStyle}>F1 / Precision / Recall</th>
              <th style={thStyle}>Brier</th>
              <th style={thStyle}>Control</th>
            </tr>
          </thead>
          <tbody>
            {(status?.model_versions || []).map((m) => (
              <tr key={m.model_version} style={trStyle}>
                <td className="mono" style={tdStyle}>{m.model_version}</td>
                <td className="mono" style={tdStyle}>{m.dataset_version}</td>
                <td className="mono" style={{ ...tdStyle, color: m.status === 'ACTIVE' ? '#34D399' : '#94A3B8' }}>{m.status}</td>
                <td className="mono" style={tdStyle}>{m.metrics?.f1 ?? '–'} / {m.metrics?.precision ?? '–'} / {m.metrics?.recall ?? '–'}</td>
                <td className="mono" style={tdStyle}>{m.metrics?.brier_score ?? '–'}</td>
                <td style={tdStyle}>
                  {m.status !== 'ACTIVE' && (
                    <button onClick={() => handlePromote(m.model_version, m.status === 'ROLLED_BACK' ? 'ROLLBACK' : 'PROMOTE')} style={btnStyle('#1E293B')}>
                      {m.status === 'ROLLED_BACK' ? 'Rollback to Version' : 'Promote'}
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Evaluation Runs & RL Snapshots */}
      <div style={{ display: 'grid', gridTemplateColumns: '1.25fr 1fr', gap: 14 }}>
        <div style={panelStyle}>
          <div style={secHeader}>Held-Out Evaluation History</div>
          <table style={tblStyle}>
            <thead>
              <tr style={thRowStyle}>
                <th style={thStyle}>Candidate</th>
                <th style={thStyle}>F1</th>
                <th style={thStyle}>ROC-AUC</th>
                <th style={thStyle}>PR-AUC</th>
                <th style={thStyle}>Gate</th>
              </tr>
            </thead>
            <tbody>
              {(status?.evaluation_runs || []).map((e) => (
                <tr key={e.eval_id} style={trStyle}>
                  <td className="mono" style={tdStyle}>{e.candidate_version}</td>
                  <td className="mono" style={tdStyle}>{e.f1}</td>
                  <td className="mono" style={tdStyle}>{e.roc_auc ?? 'N/A'}</td>
                  <td className="mono" style={tdStyle}>{e.pr_auc ?? 'N/A'}</td>
                  <td className="mono" style={{ ...tdStyle, color: e.passed_promotion_gate ? '#34D399' : '#F87171' }}>
                    {e.passed_promotion_gate ? 'PASSED' : 'REJECTED'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div style={panelStyle}>
          <div style={secHeader}>Q-Learning RL Policy Snapshots</div>
          <table style={tblStyle}>
            <thead>
              <tr style={thRowStyle}>
                <th style={thStyle}>Policy</th>
                <th style={thStyle}>Episodes</th>
                <th style={thStyle}>RL Avg</th>
                <th style={thStyle}>Baseline</th>
              </tr>
            </thead>
            <tbody>
              {(status?.rl_snapshots || []).map((r) => (
                <tr key={r.policy_version} style={trStyle}>
                  <td className="mono" style={tdStyle}>{r.policy_version}</td>
                  <td className="mono" style={tdStyle}>{r.episodes_trained}</td>
                  <td className="mono" style={tdStyle}>{r.avg_episode_reward.toFixed(3)}</td>
                  <td className="mono" style={tdStyle}>{r.baseline_avg_reward.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

const panelStyle = { background: '#090D14', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 6, padding: '14px 16px' };
const btnStyle = (bg) => ({ padding: '5px 10px', background: bg, border: '1px solid rgba(255,255,255,0.14)', borderRadius: 4, color: '#F1F5F9', fontSize: '0.73rem', fontWeight: 600, cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 5 });
const secHeader = { fontSize: '0.73rem', fontWeight: 700, color: '#94A3B8', textTransform: 'uppercase', marginBottom: 8 };
const tblStyle = { width: '100%', borderCollapse: 'collapse', fontSize: '0.71rem' };
const thRowStyle = { borderBottom: '1px solid rgba(255,255,255,0.08)', color: '#64748B', textAlign: 'left' };
const thStyle = { padding: '5px 6px' };
const trStyle = { borderBottom: '1px solid rgba(255,255,255,0.04)' };
const tdStyle = { padding: '5px 6px', color: '#CBD5E1' };
