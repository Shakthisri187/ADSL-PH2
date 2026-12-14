import React, { useState, useEffect, useCallback } from 'react';
import { coordinatorApi } from '../api';
import { RefreshCw, Shield } from 'lucide-react';

export function BlueTeamCenterView() {
  const [bankScope, setBankScope] = useState('CONSORTIUM');
  const [investigations, setInvestigations] = useState([]);
  const [transactions, setTransactions] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [detail, setDetail] = useState(null);
  const [actionType, setActionType] = useState('MONITOR');
  const [actionReason, setActionReason] = useState('');
  const [actionMsg, setActionMsg] = useState('');

  const loadList = useCallback(async () => {
    try {
      const [invRes, txRes] = await Promise.all([
        coordinatorApi.v1GetInvestigations('ALL', 50, bankScope),
        coordinatorApi.v1GetTransactions(40, bankScope),
      ]);
      const list = invRes.investigations || [];
      setInvestigations(list);
      setTransactions(txRes.transactions || []);
      if (!selectedId && list.length > 0) {
        setSelectedId(list[0].investigation_id);
      }
    } catch (e) {
      console.error(e);
    }
  }, [bankScope, selectedId]);

  useEffect(() => {
    loadList();
    const timer = setInterval(loadList, 3000);
    return () => clearInterval(timer);
  }, [loadList]);

  useEffect(() => {
    if (!selectedId) return;
    coordinatorApi.v1GetInvestigationDetail(selectedId, bankScope)
      .then((r) => setDetail(r.investigation))
      .catch(() => setDetail(null));
  }, [selectedId, bankScope]);

  const handleAction = async () => {
    if (!detail || !actionReason.trim()) return;
    try {
      const res = await coordinatorApi.v1ApplyAction({
        investigation_id: detail.investigation_id,
        action_type: actionType,
        reason: actionReason.trim(),
        authorized_by: 'COMPLIANCE_OFFICER_01',
      }, bankScope);
      setActionMsg(`Applied ${res.action_type} (${res.action_id}) [Simulated]`);
      setActionReason('');
    } catch (e) {
      setActionMsg(`Action error: ${e.message}`);
    }
  };

  return (
    <div style={{ padding: '20px 28px', display: 'flex', flexDirection: 'column', gap: 16, maxWidth: 1460, margin: '0 auto', color: '#E2E8F0' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: 10 }}>
        <div>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#F1F5F9', margin: 0 }}>Blue Team Investigation Center</h2>
          <div style={{ fontSize: '0.74rem', color: '#94A3B8', marginTop: 2 }}>
            Learning-based multi-bank investigations with calibrated uncertainty, 7 collaborative agents, GATv2, and tokenized cross-bank graph
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <span style={{ fontSize: '0.72rem', color: '#94A3B8' }}>Viewer Scope:</span>
          <select value={bankScope} onChange={(e) => { setBankScope(e.target.value); setSelectedId(null); }} style={inpStyle}>
            <option value="CONSORTIUM">Consortium (Tokenized)</option>
            <option value="SBI">SBI Scope</option>
            <option value="AXIS">AXIS Scope</option>
            <option value="IOB">IOB Scope</option>
          </select>
          <button onClick={loadList} style={btnStyle}><RefreshCw size={12} /> Refresh</button>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.35fr', gap: 14 }}>
        {/* Left: Investigations & Incoming Canonical Feed */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={panelStyle}>
            <div style={secHeader}>Active &amp; Completed Investigations ({investigations.length})</div>
            <div style={{ maxHeight: 300, overflowY: 'auto' }}>
              <table style={tblStyle}>
                <thead>
                  <tr style={thRowStyle}>
                    <th style={thStyle}>Inv ID</th>
                    <th style={thStyle}>Token</th>
                    <th style={thStyle}>Calibrated P</th>
                    <th style={thStyle}>Uncertainty</th>
                    <th style={thStyle}>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {investigations.map((inv) => (
                    <tr
                      key={inv.investigation_id}
                      onClick={() => setSelectedId(inv.investigation_id)}
                      style={{ ...trStyle, cursor: 'pointer', background: selectedId === inv.investigation_id ? 'rgba(59,130,246,0.12)' : 'transparent' }}
                    >
                      <td className="mono" style={tdStyle}>{inv.investigation_id}</td>
                      <td className="mono" style={tdStyle}>{inv.subject_token}</td>
                      <td className="mono" style={tdStyle}>{inv.calibrated_probability != null ? inv.calibrated_probability.toFixed(3) : '–'}</td>
                      <td className="mono" style={tdStyle}>{inv.uncertainty_score != null ? inv.uncertainty_score.toFixed(2) : '–'}</td>
                      <td className="mono" style={tdStyle}>{inv.status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div style={panelStyle}>
            <div style={secHeader}>Canonical Ingested Transactions ({transactions.length})</div>
            <div style={{ maxHeight: 240, overflowY: 'auto' }}>
              <table style={tblStyle}>
                <thead>
                  <tr style={thRowStyle}>
                    <th style={thStyle}>Tx ID</th>
                    <th style={thStyle}>Route</th>
                    <th style={thStyle}>Amt</th>
                    <th style={thStyle}>Local Score Metadata</th>
                  </tr>
                </thead>
                <tbody>
                  {transactions.map((t) => (
                    <tr key={t.transaction_id} style={trStyle}>
                      <td className="mono" style={tdStyle}>{t.transaction_id}</td>
                      <td className="mono" style={tdStyle}>{t.source_bank}→{t.destination_bank}</td>
                      <td className="mono" style={tdStyle}>₹{Number(t.amount).toLocaleString('en-IN')}</td>
                      <td className="mono" style={tdStyle}>
                        {t.original_score_metadata?.source_bank}: {t.original_score_metadata?.original_score ?? 'N/A'} ({t.original_score_metadata?.score_range})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Right: Selected Investigation Evidence Explorer */}
        <div style={panelStyle}>
          {!detail ? (
            <div style={{ fontSize: '0.78rem', color: '#94A3B8', padding: 20 }}>
              Select an investigation (or run a Red Team simulation) to inspect 7-agent evidence, GATv2, RL actions, and tokenized graph context.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid rgba(255,255,255,0.06)', paddingBottom: 8 }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 700, fontSize: '0.88rem' }}>
                    <Shield size={14} color="#60A5FA" />
                    <span className="mono">{detail.investigation_id}</span>
                    <span style={{ color: '#94A3B8', fontSize: '0.74rem' }}>({detail.subject_account_ref})</span>
                  </div>
                  <div style={{ fontSize: '0.72rem', color: '#94A3B8', marginTop: 2 }}>
                    Finding: <strong>{detail.predicted_finding}</strong> • Disposition: <strong>{detail.recommended_disposition}</strong> • Model: <span className="mono">{detail.model_version}</span>
                  </div>
                </div>
                <div className="mono" style={{ textAlign: 'right', fontSize: '0.73rem' }}>
                  <div>Calibrated Prob: <strong>{Number(detail.calibrated_probability || 0).toFixed(3)}</strong></div>
                  <div style={{ color: '#94A3B8' }}>Uncertainty: {Number(detail.uncertainty_score || 0).toFixed(3)}</div>
                </div>
              </div>

              {/* 7 Agent Outputs */}
              <div>
                <div style={secHeader}>7-Agent Collaborative Executions</div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 200, overflowY: 'auto' }}>
                  {(detail.agent_executions || []).map((a, idx) => (
                    <div key={idx} style={{ background: '#0E1420', border: '1px solid rgba(255,255,255,0.06)', borderRadius: 4, padding: '6px 10px', fontSize: '0.72rem' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 600 }}>
                        <span>{a.agent_name}</span>
                        <span className="mono" style={{ color: '#64748B' }}>{a.execution_ms}ms | {a.model_used}</span>
                      </div>
                      <div style={{ color: '#94A3B8', marginTop: 2 }}>
                        {a.structured_output?.summary || a.structured_output?.narrative?.summary || `Audit: ${a.structured_output?.audit_status || 'Done'}`}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Evidence Explorer (Observed Facts vs Model Predictions vs Conflicts/Gaps) */}
              <div>
                <div style={secHeader}>Evidence Explorer ({(detail.evidence_items || []).length} items)</div>
                <div style={{ maxHeight: 160, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 }}>
                  {(detail.evidence_items || []).map((ev) => (
                    <div key={ev.evidence_id} style={{ background: '#04060A', border: '1px solid rgba(255,255,255,0.06)', borderRadius: 4, padding: '5px 8px', fontSize: '0.71rem' }}>
                      <span className="mono" style={{ color: ev.evidence_kind === 'OBSERVED_FACT' ? '#34D399' : (ev.evidence_kind === 'CONTRADICTORY_EVIDENCE' ? '#F87171' : '#60A5FA'), fontWeight: 700 }}>
                        [{ev.evidence_kind}]
                      </span>{' '}
                      <span style={{ color: '#CBD5E1' }}>{ev.description}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Graph Snapshot & RL */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, fontSize: '0.72rem', background: '#0E1420', padding: '8px 10px', borderRadius: 4 }}>
                <div>
                  <div style={{ color: '#64748B' }}>Cross-Bank Graph Snapshot</div>
                  <div className="mono">
                    Nodes: {detail.graph_snapshot?.node_count || 0} | Edges: {detail.graph_snapshot?.edge_count || 0} | Cross-Bank: {detail.graph_snapshot?.cross_bank_edge_count || 0}
                  </div>
                </div>
                <div>
                  <div style={{ color: '#64748B' }}>GATv2 &amp; RL Lead Action</div>
                  <div className="mono">
                    GATv2: {detail.gnn_classification} | RL: {detail.rl_recommended_action}
                  </div>
                </div>
              </div>

              {/* Authorized Simulated Defensive Action */}
              <div style={{ display: 'flex', gap: 8, alignItems: 'center', borderTop: '1px solid rgba(255,255,255,0.06)', paddingTop: 10 }}>
                <select value={actionType} onChange={(e) => setActionType(e.target.value)} style={inpStyle}>
                  <option value="MONITOR">MONITOR (Simulated)</option>
                  <option value="SHADOW_LIEN">SHADOW_LIEN (Simulated)</option>
                  <option value="HONEYPOT_DIVERSION">HONEYPOT_DIVERSION (Simulated)</option>
                  <option value="ESCALATE">ESCALATE</option>
                  <option value="RELEASE">RELEASE</option>
                </select>
                <input
                  type="text"
                  placeholder="Authorization reason (required)..."
                  value={actionReason}
                  onChange={(e) => setActionReason(e.target.value)}
                  style={{ ...inpStyle, flex: 2 }}
                />
                <button onClick={handleAction} style={btnStyle}>Authorize Action</button>
              </div>
              {actionMsg && <div className="mono" style={{ fontSize: '0.71rem', color: '#93C5FD' }}>{actionMsg}</div>}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

const panelStyle = { background: '#090D14', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 6, padding: '14px 16px' };
const inpStyle = { padding: '5px 8px', background: '#04060A', border: '1px solid rgba(255,255,255,0.12)', borderRadius: 4, color: '#F1F5F9', fontSize: '0.74rem' };
const btnStyle = { padding: '5px 10px', background: '#1E293B', border: '1px solid rgba(255,255,255,0.14)', borderRadius: 4, color: '#F1F5F9', fontSize: '0.73rem', fontWeight: 600, cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 5, whiteSpace: 'nowrap' };
const secHeader = { fontSize: '0.73rem', fontWeight: 700, color: '#94A3B8', textTransform: 'uppercase', marginBottom: 8 };
const tblStyle = { width: '100%', borderCollapse: 'collapse', fontSize: '0.71rem' };
const thRowStyle = { borderBottom: '1px solid rgba(255,255,255,0.08)', color: '#64748B', textAlign: 'left' };
const thStyle = { padding: '5px 6px' };
const trStyle = { borderBottom: '1px solid rgba(255,255,255,0.04)' };
const tdStyle = { padding: '5px 6px', color: '#CBD5E1' };
