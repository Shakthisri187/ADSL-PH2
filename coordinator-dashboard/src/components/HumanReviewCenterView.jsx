import React, { useState, useEffect, useCallback } from 'react';
import { coordinatorApi } from '../api';
import { RefreshCw, CheckCircle2 } from 'lucide-react';

const DECISIONS = [
  { code: 'CONFIRMED_MULE', label: 'Confirmed Money Mule' },
  { code: 'CONFIRMED_SUSPICIOUS', label: 'Confirmed Suspicious (Mule Unconfirmed)' },
  { code: 'GENUINE', label: 'Genuine / Legitimate Activity' },
  { code: 'INCONCLUSIVE', label: 'Inconclusive' },
  { code: 'INSUFFICIENT_EVIDENCE', label: 'Insufficient Evidence' },
  { code: 'REQUIRES_FURTHER_INVESTIGATION', label: 'Requires Further Investigation' },
];

export function HumanReviewCenterView() {
  const [pending, setPending] = useState([]);
  const [history, setHistory] = useState([]);
  const [selected, setSelected] = useState(null);
  const [analystId, setAnalystId] = useState('SOC_ANALYST_01');
  const [decision, setDecision] = useState('CONFIRMED_SUSPICIOUS');
  const [explanation, setExplanation] = useState('');
  const [corrected, setCorrected] = useState('');
  const [msg, setMsg] = useState('');

  const loadData = useCallback(async () => {
    try {
      const [pRes, hRes] = await Promise.all([
        coordinatorApi.v1GetPendingReviews(40),
        coordinatorApi.v1GetReviewHistory(40),
      ]);
      const pList = pRes.pending_reviews || [];
      setPending(pList);
      setHistory(hRes.reviews || []);
      if (!selected && pList.length > 0) setSelected(pList[0]);
    } catch (e) {
      console.error(e);
    }
  }, [selected]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const handleSubmit = async () => {
    if (!selected) return;
    setMsg('');
    try {
      const res = await coordinatorApi.v1SubmitReview({
        investigation_id: selected.investigation_id,
        analyst_id: analystId,
        human_decision: decision,
        explanation,
        corrected_interpretation: corrected,
      });
      setMsg(`Review ${res.review_id} recorded (${res.adjudication_status}). Dataset eligible: ${String(res.dataset_sample_eligible)}.`);
      setExplanation('');
      setCorrected('');
      setSelected(null);
      await loadData();
    } catch (e) {
      setMsg(`Error: ${e.message}`);
    }
  };

  return (
    <div style={{ padding: '20px 28px', display: 'flex', flexDirection: 'column', gap: 16, maxWidth: 1460, margin: '0 auto', color: '#E2E8F0' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: 10 }}>
        <div>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#F1F5F9', margin: 0 }}>Human Review Center</h2>
          <div style={{ fontSize: '0.74rem', color: '#94A3B8', marginTop: 2 }}>
            Analyst adjudication feeds verified labels into Blue Team dataset versioning, RL rewards, and Red Team observable feedback
          </div>
        </div>
        <button onClick={loadData} style={btnStyle}><RefreshCw size={12} /> Refresh</button>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.15fr', gap: 14 }}>
        {/* Pending Investigations */}
        <div style={panelStyle}>
          <div style={secHeader}>Pending Investigations ({pending.length})</div>
          <div style={{ maxHeight: 340, overflowY: 'auto' }}>
            <table style={tblStyle}>
              <thead>
                <tr style={thRowStyle}>
                  <th style={thStyle}>Investigation</th>
                  <th style={thStyle}>Bank</th>
                  <th style={thStyle}>Finding</th>
                  <th style={thStyle}>Prob / Unc</th>
                  <th style={thStyle}>Status</th>
                </tr>
              </thead>
              <tbody>
                {pending.map((p) => (
                  <tr
                    key={p.investigation_id}
                    onClick={() => setSelected(p)}
                    style={{ ...trStyle, cursor: 'pointer', background: selected?.investigation_id === p.investigation_id ? 'rgba(59,130,246,0.12)' : 'transparent' }}
                  >
                    <td className="mono" style={tdStyle}>{p.investigation_id}</td>
                    <td className="mono" style={tdStyle}>{p.primary_bank}</td>
                    <td style={tdStyle}>{p.predicted_finding}</td>
                    <td className="mono" style={tdStyle}>{Number(p.calibrated_probability || 0).toFixed(2)} / {Number(p.uncertainty_score || 0).toFixed(2)}</td>
                    <td className="mono" style={tdStyle}>{p.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Review Form */}
        <div style={panelStyle}>
          <div style={secHeader}>Analyst Adjudication</div>
          {!selected ? (
            <div style={{ fontSize: '0.76rem', color: '#94A3B8' }}>Select a pending investigation from the queue to review.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, fontSize: '0.75rem' }}>
              <div style={{ background: '#0E1420', padding: '8px 10px', borderRadius: 4 }}>
                <div>Target: <span className="mono">{selected.investigation_id}</span> • Tx: <span className="mono">{selected.transaction_id}</span></div>
                <div style={{ color: '#94A3B8', marginTop: 2 }}>
                  Model Output: {selected.predicted_finding} (prob={Number(selected.calibrated_probability || 0).toFixed(3)}, GATv2={selected.gnn_classification})
                </div>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                <div>
                  <label style={lblStyle}>Analyst ID</label>
                  <input value={analystId} onChange={(e) => setAnalystId(e.target.value)} style={inpStyle} />
                </div>
                <div>
                  <label style={lblStyle}>Human Decision</label>
                  <select value={decision} onChange={(e) => setDecision(e.target.value)} style={inpStyle}>
                    {DECISIONS.map((d) => <option key={d.code} value={d.code}>{d.label}</option>)}
                  </select>
                </div>
              </div>
              <div>
                <label style={lblStyle}>Evidence Explanation</label>
                <textarea rows={2} value={explanation} onChange={(e) => setExplanation(e.target.value)} placeholder="Explain supporting transaction/graph evidence..." style={inpStyle} />
              </div>
              <div>
                <label style={lblStyle}>Corrected Interpretation (optional)</label>
                <input value={corrected} onChange={(e) => setCorrected(e.target.value)} placeholder="Note if model over/under-predicted..." style={inpStyle} />
              </div>
              <button onClick={handleSubmit} style={{ ...btnStyle, background: '#2563EB', justifyContent: 'center' }}>
                <CheckCircle2 size={13} /> Submit Human Review
              </button>
              {msg && <div className="mono" style={{ fontSize: '0.72rem', color: '#93C5FD' }}>{msg}</div>}
            </div>
          )}
        </div>
      </div>

      {/* Review History */}
      <div style={panelStyle}>
        <div style={secHeader}>Human Review History ({history.length})</div>
        <div style={{ maxHeight: 240, overflowY: 'auto' }}>
          <table style={tblStyle}>
            <thead>
              <tr style={thRowStyle}>
                <th style={thStyle}>Review ID</th>
                <th style={thStyle}>Investigation</th>
                <th style={thStyle}>Analyst</th>
                <th style={thStyle}>Human Decision</th>
                <th style={thStyle}>Previous Prediction</th>
                <th style={thStyle}>Adjudication</th>
                <th style={thStyle}>Explanation</th>
              </tr>
            </thead>
            <tbody>
              {history.map((r) => (
                <tr key={r.review_id} style={trStyle}>
                  <td className="mono" style={tdStyle}>{r.review_id}</td>
                  <td className="mono" style={tdStyle}>{r.investigation_id}</td>
                  <td className="mono" style={tdStyle}>{r.analyst_id}</td>
                  <td className="mono" style={tdStyle}>{r.human_decision}</td>
                  <td className="mono" style={tdStyle}>{r.previous_model_output?.predicted_finding} ({Number(r.previous_model_output?.calibrated_probability || 0).toFixed(2)})</td>
                  <td className="mono" style={{ ...tdStyle, color: r.adjudication_status === 'CONFLICT_PENDING_ADJUDICATION' ? '#FBBF24' : '#34D399' }}>{r.adjudication_status}</td>
                  <td style={tdStyle}>{r.explanation}</td>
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
const lblStyle = { display: 'block', fontSize: '0.68rem', color: '#94A3B8', marginBottom: 4 };
const inpStyle = { width: '100%', padding: '5px 8px', background: '#04060A', border: '1px solid rgba(255,255,255,0.12)', borderRadius: 4, color: '#F1F5F9', fontSize: '0.74rem' };
const btnStyle = { padding: '5px 10px', background: '#1E293B', border: '1px solid rgba(255,255,255,0.14)', borderRadius: 4, color: '#F1F5F9', fontSize: '0.73rem', fontWeight: 600, cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 5 };
const secHeader = { fontSize: '0.73rem', fontWeight: 700, color: '#94A3B8', textTransform: 'uppercase', marginBottom: 8 };
const tblStyle = { width: '100%', borderCollapse: 'collapse', fontSize: '0.71rem' };
const thRowStyle = { borderBottom: '1px solid rgba(255,255,255,0.08)', color: '#64748B', textAlign: 'left' };
const thStyle = { padding: '5px 6px' };
const trStyle = { borderBottom: '1px solid rgba(255,255,255,0.04)' };
const tdStyle = { padding: '5px 6px', color: '#CBD5E1' };
