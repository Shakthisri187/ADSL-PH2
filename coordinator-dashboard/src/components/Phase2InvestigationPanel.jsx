import React, { useState, useEffect, useCallback } from 'react';
import { coordinatorApi } from '../api';
import {
  ChevronDown,
  ChevronRight,
  FileText,
  Download,
  CheckCircle2,
  AlertTriangle,
  RefreshCw,
  Send,
  History,
  Shield,
} from 'lucide-react';

const AGENT_LABELS = {
  transaction_analyst: '1. Transaction Analyst Agent',
  graph_investigator: '2. Graph Investigator Agent',
  behaviour_analyst: '3. Behaviour Analyst Agent',
  evidence_auditor: '4. Evidence Auditor Agent',
  lead_investigator: '5. Lead Investigator Agent',
};

const QUICK_QUESTIONS = [
  'Why was this account flagged?',
  'What transaction pattern caused concern?',
  'Which connected accounts were investigated?',
  'What evidence is still missing?',
  'Are there similar historical investigations?',
];

export function Phase2InvestigationPanel({ accountId, bank, transactionId }) {
  const [caseData, setCaseData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [expandedAgents, setExpandedAgents] = useState({ lead_investigator: true, evidence_auditor: true });

  // Human review state
  const [reviewNotes, setReviewNotes] = useState('');
  const [reviewSaving, setReviewSaving] = useState(false);

  // Forensic report state
  const [reportData, setReportData] = useState(null);
  const [showReportPreview, setShowReportPreview] = useState(false);
  const [reportLoading, setReportLoading] = useState(false);

  // Inline assistant state
  const [question, setQuestion] = useState('');
  const [qaLoading, setQaLoading] = useState(false);
  const [qaHistory, setQaHistory] = useState([]);

  const runOrLoadInvestigation = useCallback(async (forceNew = false) => {
    if (!accountId) return;
    setLoading(true);
    setError('');
    try {
      const res = await coordinatorApi.startInvestigation(accountId, bank, transactionId, forceNew);
      if (res?.case) {
        setCaseData(res.case);
        setQaHistory([]);
        if (res.case.latest_report) {
          try {
            const rptRes = await coordinatorApi.getLatestForensicReport(res.case.case_id);
            setReportData(rptRes?.report || null);
          } catch {
            setReportData(null);
          }
        } else {
          setReportData(null);
        }
      }
    } catch (err) {
      setError(`Investigation error: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }, [accountId, bank, transactionId]);

  useEffect(() => {
    if (accountId) {
      runOrLoadInvestigation(false);
    }
  }, [accountId, runOrLoadInvestigation]);

  const toggleAgent = (name) => {
    setExpandedAgents((prev) => ({ ...prev, [name]: !prev[name] }));
  };

  const handleRecordOutcome = async (status) => {
    if (!caseData?.case_id) return;
    setReviewSaving(true);
    try {
      const res = await coordinatorApi.recordInvestigationOutcome(
        caseData.case_id,
        status,
        'COMPLIANCE_OFFICER_01',
        reviewNotes || `Reviewed via SOC console (${status})`
      );
      if (res?.case) setCaseData(res.case);
    } catch (err) {
      setError(`Review update failed: ${err.message}`);
    } finally {
      setReviewSaving(false);
    }
  };

  const handleGenerateReport = async () => {
    if (!caseData?.case_id) return;
    setReportLoading(true);
    setError('');
    try {
      const res = await coordinatorApi.generateForensicReport(caseData.case_id);
      if (res?.report) {
        setReportData(res.report);
        setShowReportPreview(true);
        const refreshed = await coordinatorApi.getInvestigation(caseData.case_id);
        if (refreshed?.case) setCaseData(refreshed.case);
      }
    } catch (err) {
      setError(`Report generation failed: ${err.message}`);
    } finally {
      setReportLoading(false);
    }
  };

  const handleApproveReport = async () => {
    if (!caseData?.case_id) return;
    setReportLoading(true);
    try {
      const res = await coordinatorApi.approveForensicReport(
        caseData.case_id,
        'COMPLIANCE_OFFICER_01',
        'Approved by SOC Lead'
      );
      if (res?.report) {
        setReportData(res.report);
      }
    } catch (err) {
      setError(`Report approval failed: ${err.message}`);
    } finally {
      setReportLoading(false);
    }
  };

  const handleAsk = async (qText) => {
    const clean = (qText ?? question).trim();
    if (!clean || !caseData?.case_id) return;
    setQaLoading(true);
    try {
      const ans = await coordinatorApi.askInvestigationAssistant(caseData.case_id, clean);
      setQaHistory((prev) => [...prev, ans]);
      if (!qText) setQuestion('');
    } catch (err) {
      setError(`Assistant error: ${err.message}`);
    } finally {
      setQaLoading(false);
    }
  };

  if (!accountId) return null;

  const findings = caseData?.agent_findings || [];
  const lead = caseData?.lead_summary || {};
  const auditFinding = findings.find((f) => f.agent_name === 'evidence_auditor')?.structured_findings || {};
  const similarCases = caseData?.similar_cases || [];
  const sections = reportData?.report_payload?.sections || null;

  return (
    <div style={{
      background: '#090D14',
      border: '1px solid rgba(255,255,255,0.08)',
      borderRadius: 6,
      padding: '16px 18px',
      display: 'flex',
      flexDirection: 'column',
      gap: 14,
      color: '#E2E8F0',
    }}>
      {/* Header Row */}
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        flexWrap: 'wrap',
        gap: 10,
        borderBottom: '1px solid rgba(255,255,255,0.08)',
        paddingBottom: 10,
      }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Shield size={15} color="#94A3B8" />
            <span style={{ fontSize: '0.88rem', fontWeight: 700, color: '#F1F5F9' }}>
              Multi-Agent Investigation &amp; Forensic Dossier
            </span>
            {caseData && (
              <span className="mono" style={{ fontSize: '0.72rem', color: '#94A3B8', padding: '2px 6px', background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 4 }}>
                {caseData.case_id}
              </span>
            )}
          </div>
          <div style={{ fontSize: '0.72rem', color: '#64748B', marginTop: 3 }}>
            Target: <span className="mono" style={{ color: '#CBD5E1' }}>{accountId}</span> ({bank || caseData?.bank || 'N/A'})
            {caseData ? ` • Audit: ${caseData.audit_status} • Iterations: ${caseData.iteration_count} • Review: ${caseData.human_review_status}` : ''}
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            onClick={() => runOrLoadInvestigation(true)}
            disabled={loading}
            style={{
              padding: '5px 10px',
              fontSize: '0.74rem',
              fontWeight: 600,
              background: '#1E293B',
              border: '1px solid rgba(255,255,255,0.14)',
              color: '#E2E8F0',
              borderRadius: 4,
              cursor: loading ? 'not-allowed' : 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              gap: 5,
            }}
          >
            <RefreshCw size={12} />
            {loading ? 'Running Agents...' : 'Re-run Investigation'}
          </button>
        </div>
      </div>

      {error && (
        <div style={{ fontSize: '0.75rem', color: '#FCA5A5', background: 'rgba(239,68,68,0.1)', border: '1px solid rgba(239,68,68,0.3)', padding: '6px 10px', borderRadius: 4 }}>
          {error}
        </div>
      )}

      {loading && !caseData && (
        <div style={{ fontSize: '0.78rem', color: '#94A3B8', padding: '10px 0' }}>
          Executing 5-agent workflow (Transaction Analyst, Graph Investigator, Behaviour Analyst, Evidence Auditor, Lead Investigator)...
        </div>
      )}

      {caseData && (
        <>
          {/* Compact Preserved Model Metrics Strip */}
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(5, minmax(0, 1fr))',
            gap: 8,
            background: '#0E1420',
            border: '1px solid rgba(255,255,255,0.06)',
            borderRadius: 4,
            padding: '8px 12px',
            fontSize: '0.72rem',
          }}>
            <div>
              <div style={{ color: '#64748B' }}>XGBoost Peak</div>
              <div className="mono" style={{ fontWeight: 700, color: '#F1F5F9' }}>{Number(caseData.xgboost_score || 0).toFixed(1)} / 100</div>
            </div>
            <div>
              <div style={{ color: '#64748B' }}>Behaviour Profile</div>
              <div className="mono" style={{ fontWeight: 700, color: '#F1F5F9' }}>{Number(caseData.behaviour_score || 0).toFixed(1)} / 100</div>
            </div>
            <div>
              <div style={{ color: '#64748B' }}>GATv2 Class</div>
              <div className="mono" style={{ fontWeight: 700, color: '#F1F5F9' }}>
                {caseData.gnn_classification} ({(Number(caseData.gnn_mule_probability || 0) * 100).toFixed(1)}%)
              </div>
            </div>
            <div>
              <div style={{ color: '#64748B' }}>RL Q-Learning</div>
              <div className="mono" style={{ fontWeight: 700, color: '#F1F5F9' }}>{caseData.rl_action}</div>
            </div>
            <div>
              <div style={{ color: '#64748B' }}>Suspicion Tier</div>
              <div className="mono" style={{ fontWeight: 700, color: lead.suspicion_tier === 'CRITICAL' || lead.suspicion_tier === 'HIGH' ? '#F87171' : '#FBBF24' }}>
                {lead.suspicion_tier || 'MEDIUM'} (Unconfirmed)
              </div>
            </div>
          </div>

          {/* Agent Workflow Timeline (Compact Expandable Rows) */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ fontSize: '0.72rem', fontWeight: 700, color: '#94A3B8', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Agent Findings &amp; Evidence Audit
            </div>

            {findings.map((f, idx) => {
              const isOpen = !!expandedAgents[f.agent_name];
              const sf = f.structured_findings || {};
              return (
                <div
                  key={`${f.agent_name}-${f.iteration}-${idx}`}
                  style={{
                    background: '#0E1420',
                    border: '1px solid rgba(255,255,255,0.07)',
                    borderRadius: 4,
                  }}
                >
                  <button
                    onClick={() => toggleAgent(f.agent_name)}
                    style={{
                      width: '100%',
                      padding: '8px 12px',
                      background: 'transparent',
                      border: 'none',
                      color: '#E2E8F0',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      cursor: 'pointer',
                      fontSize: '0.76rem',
                      fontWeight: 600,
                      textAlign: 'left',
                    }}
                  >
                    <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      {isOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                      <span>{AGENT_LABELS[f.agent_name] || f.agent_name}</span>
                      <span style={{ fontSize: '0.68rem', color: '#64748B' }}>iter {f.iteration}</span>
                    </span>
                    <span className="mono" style={{ fontSize: '0.68rem', color: '#64748B' }}>
                      {f.execution_ms}ms | {f.model_used}
                    </span>
                  </button>

                  {isOpen && (
                    <div style={{ padding: '0 12px 10px 28px', fontSize: '0.74rem', color: '#CBD5E1', lineHeight: 1.45, borderTop: '1px solid rgba(255,255,255,0.05)' }}>
                      <div style={{ marginTop: 8 }}>
                        {sf.summary || sf.case_assessment || sf.audit_notes}
                      </div>

                      {sf.fund_movement_patterns?.length > 0 && (
                        <ul style={{ margin: '6px 0 0 16px', padding: 0, color: '#94A3B8' }}>
                          {sf.fund_movement_patterns.map((p, i) => <li key={i}>{p}</li>)}
                        </ul>
                      )}

                      {sf.graph_evidence?.length > 0 && (
                        <ul style={{ margin: '6px 0 0 16px', padding: 0, color: '#94A3B8' }}>
                          {sf.graph_evidence.map((g, i) => <li key={i}>{g}</li>)}
                        </ul>
                      )}

                      {sf.behavioural_deviations?.length > 0 && (
                        <ul style={{ margin: '6px 0 0 16px', padding: 0, color: '#94A3B8' }}>
                          {sf.behavioural_deviations.map((b, i) => <li key={i}>{b}</li>)}
                        </ul>
                      )}

                      {f.agent_name === 'evidence_auditor' && (
                        <div style={{ marginTop: 6, display: 'flex', flexDirection: 'column', gap: 4 }}>
                          {sf.conflicting_findings?.length > 0 && (
                            <div style={{ color: '#FBBF24' }}>
                              Conflicts: {sf.conflicting_findings.join(' | ')}
                            </div>
                          )}
                          {sf.missing_information?.length > 0 && (
                            <div style={{ color: '#94A3B8' }}>
                              Gaps: {sf.missing_information.join(' | ')}
                            </div>
                          )}
                          {sf.unsupported_claims?.length > 0 && (
                            <div style={{ color: '#F87171' }}>
                              Unsupported Claims Flagged: {sf.unsupported_claims.join(' | ')}
                            </div>
                          )}
                        </div>
                      )}

                      {f.agent_name === 'lead_investigator' && (
                        <div style={{ marginTop: 6, color: '#94A3B8' }}>
                          <div><strong>Recommended Next Step:</strong> {sf.recommended_next_step}</div>
                          {sf.model_vs_fact_distinction && (
                            <div style={{ marginTop: 3, fontSize: '0.7rem', color: '#64748B' }}>
                              {sf.model_vs_fact_distinction}
                            </div>
                          )}
                        </div>
                      )}

                      {f.evidence_refs?.length > 0 && (
                        <div className="mono" style={{ marginTop: 6, fontSize: '0.68rem', color: '#64748B' }}>
                          Refs: {f.evidence_refs.slice(0, 6).join(', ')}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* Human Review Adjudication Bar */}
          <div style={{
            background: '#0E1420',
            border: '1px solid rgba(255,255,255,0.07)',
            borderRadius: 4,
            padding: '10px 12px',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: 8,
            justifyContent: 'space-between',
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flex: 1, minWidth: 220 }}>
              <span style={{ fontSize: '0.72rem', fontWeight: 700, color: '#94A3B8', whiteSpace: 'nowrap' }}>
                Human Review ({caseData.human_review_status}):
              </span>
              <input
                type="text"
                placeholder="Reviewer audit note..."
                value={reviewNotes}
                onChange={(e) => setReviewNotes(e.target.value)}
                style={{
                  flex: 1,
                  padding: '4px 8px',
                  fontSize: '0.74rem',
                  background: '#04060A',
                  border: '1px solid rgba(255,255,255,0.1)',
                  borderRadius: 4,
                  color: '#E2E8F0',
                }}
              />
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {[
                ['CONFIRMED_SUSPICIOUS', 'Confirm Suspicious'],
                ['ESCALATED', 'Escalate'],
                ['FALSE_POSITIVE', 'False Positive'],
                ['CLEARED', 'Clear'],
              ].map(([code, label]) => (
                <button
                  key={code}
                  disabled={reviewSaving}
                  onClick={() => handleRecordOutcome(code)}
                  style={{
                    padding: '4px 8px',
                    fontSize: '0.7rem',
                    fontWeight: 600,
                    borderRadius: 4,
                    border: '1px solid rgba(255,255,255,0.14)',
                    background: caseData.human_review_status === code ? '#1E293B' : 'transparent',
                    color: '#E2E8F0',
                    cursor: 'pointer',
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {/* Fraud Intelligence Memory Panel */}
          <div style={{
            background: '#0E1420',
            border: '1px solid rgba(255,255,255,0.07)',
            borderRadius: 4,
            padding: '10px 12px',
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.72rem', fontWeight: 700, color: '#94A3B8', textTransform: 'uppercase' }}>
                <History size={13} />
                <span>Fraud Intelligence Memory ({similarCases.length} similar historical cases)</span>
              </div>
              <span style={{ fontSize: '0.67rem', color: '#64748B' }}>
                Pattern similarity is contextual only — not proof of a shared network
              </span>
            </div>

            {similarCases.length === 0 ? (
              <div style={{ fontSize: '0.73rem', color: '#64748B' }}>
                No prior completed investigations matched in PostgreSQL memory yet. This case has been indexed for future comparisons.
              </div>
            ) : (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.72rem' }}>
                  <thead>
                    <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.08)', color: '#64748B', textAlign: 'left' }}>
                      <th style={{ padding: '4px 6px' }}>Case</th>
                      <th style={{ padding: '4px 6px' }}>Account</th>
                      <th style={{ padding: '4px 6px' }}>Similarity</th>
                      <th style={{ padding: '4px 6px' }}>Shared Characteristics</th>
                      <th style={{ padding: '4px 6px' }}>Differences</th>
                      <th style={{ padding: '4px 6px' }}>Outcome</th>
                    </tr>
                  </thead>
                  <tbody>
                    {similarCases.map((sim) => (
                      <tr key={sim.memory_id} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                        <td className="mono" style={{ padding: '5px 6px', color: '#CBD5E1' }}>{sim.similar_case_id}</td>
                        <td className="mono" style={{ padding: '5px 6px', color: '#94A3B8' }}>{sim.bank} {sim.masked_account_id}</td>
                        <td className="mono" style={{ padding: '5px 6px', fontWeight: 700, color: '#E2E8F0' }}>{sim.similarity_percent}%</td>
                        <td style={{ padding: '5px 6px', color: '#94A3B8' }}>{(sim.shared_characteristics || []).slice(0, 2).join('; ')}</td>
                        <td style={{ padding: '5px 6px', color: '#64748B' }}>{(sim.key_differences || []).slice(0, 2).join('; ')}</td>
                        <td className="mono" style={{ padding: '5px 6px', color: '#CBD5E1' }}>{sim.human_review_status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Forensic Report Actions + Preview */}
          <div style={{
            background: '#0E1420',
            border: '1px solid rgba(255,255,255,0.07)',
            borderRadius: 4,
            padding: '10px 12px',
            display: 'flex',
            flexDirection: 'column',
            gap: 10,
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.74rem', fontWeight: 700, color: '#E2E8F0' }}>
                <FileText size={14} color="#94A3B8" />
                <span>Forensic Investigation Dossier (14 Sections)</span>
                {reportData && (
                  <span className="mono" style={{ fontSize: '0.68rem', color: reportData.status === 'APPROVED' ? '#34D399' : '#FBBF24', padding: '1px 6px', border: '1px solid rgba(255,255,255,0.1)', borderRadius: 4 }}>
                    v{reportData.version} • {reportData.status}
                  </span>
                )}
              </div>

              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                <button
                  onClick={handleGenerateReport}
                  disabled={reportLoading}
                  style={{
                    padding: '5px 10px',
                    fontSize: '0.72rem',
                    fontWeight: 600,
                    background: '#1E293B',
                    border: '1px solid rgba(255,255,255,0.14)',
                    color: '#E2E8F0',
                    borderRadius: 4,
                    cursor: 'pointer',
                  }}
                >
                  {reportData ? 'Regenerate Draft' : 'Generate Report'}
                </button>

                {reportData && (
                  <button
                    onClick={() => setShowReportPreview((p) => !p)}
                    style={{
                      padding: '5px 10px',
                      fontSize: '0.72rem',
                      fontWeight: 600,
                      background: 'transparent',
                      border: '1px solid rgba(255,255,255,0.14)',
                      color: '#CBD5E1',
                      borderRadius: 4,
                      cursor: 'pointer',
                    }}
                  >
                    {showReportPreview ? 'Hide Preview' : 'Preview Report'}
                  </button>
                )}

                {reportData && reportData.status !== 'APPROVED' && (
                  <button
                    onClick={handleApproveReport}
                    disabled={reportLoading}
                    style={{
                      padding: '5px 10px',
                      fontSize: '0.72rem',
                      fontWeight: 600,
                      background: 'rgba(16,185,129,0.12)',
                      border: '1px solid rgba(16,185,129,0.35)',
                      color: '#6EE7B7',
                      borderRadius: 4,
                      cursor: 'pointer',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 4,
                    }}
                  >
                    <CheckCircle2 size={12} />
                    Approve Report
                  </button>
                )}

                <a
                  href={coordinatorApi.getForensicPdfUrl(caseData.case_id)}
                  target="_blank"
                  rel="noreferrer"
                  style={{
                    padding: '5px 10px',
                    fontSize: '0.72rem',
                    fontWeight: 600,
                    background: '#2563EB',
                    color: '#FFFFFF',
                    borderRadius: 4,
                    textDecoration: 'none',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 4,
                  }}
                >
                  <Download size={12} />
                  Download PDF
                </a>
              </div>
            </div>

            {showReportPreview && sections && (
              <div style={{
                background: '#04060A',
                border: '1px solid rgba(255,255,255,0.08)',
                borderRadius: 4,
                padding: '12px 14px',
                maxHeight: 340,
                overflowY: 'auto',
                fontSize: '0.73rem',
                lineHeight: 1.5,
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}>
                <div><strong>1. Case Status:</strong> {sections['1_case_identification_and_status']?.case_id} ({sections['1_case_identification_and_status']?.investigation_status})</div>
                <div><strong>2. Executive Summary [AI-Assisted]:</strong> {sections['2_executive_summary']?.ai_assisted_summary}</div>
                <div><strong>3. Account [Verified]:</strong> {sections['3_suspicious_account_information']?.account_id} • {sections['3_suspicious_account_information']?.bank} • Bal: ₹{Number(sections['3_suspicious_account_information']?.current_balance_inr || 0).toLocaleString('en-IN')}</div>
                <div><strong>4. Timeline [Verified]:</strong> {(sections['4_transaction_timeline'] || []).length} transactions logged</div>
                <div><strong>5. Tx Patterns [AI-Assisted]:</strong> {sections['5_incoming_and_outgoing_patterns']?.ai_interpretation?.summary}</div>
                <div><strong>6. Graph &amp; Connections [Verified + AI]:</strong> {sections['6_graph_relationships_and_connections']?.verified_graph_metrics?.subgraph_node_count} nodes, {sections['6_graph_relationships_and_connections']?.verified_graph_metrics?.subgraph_edge_count} edges</div>
                <div><strong>7. XGBoost [Original Model]:</strong> Max {Number(sections['7_existing_xgboost_findings']?.max_xgboost_risk_score || 0).toFixed(1)}/100</div>
                <div><strong>8. GATv2 [Original Model]:</strong> {sections['8_existing_gatv2_findings']?.classification} ({(Number(sections['8_existing_gatv2_findings']?.mule_probability || 0) * 100).toFixed(1)}%)</div>
                <div><strong>9. Q-Learning [Original RL]:</strong> {sections['9_q_learning_investigation_path']?.primary_rl_action}</div>
                <div><strong>10. Historical Memory:</strong> {(sections['10_historical_investigation_similarities']?.similar_cases || []).length} linked cases</div>
                <div><strong>11. Supporting Evidence:</strong> {(sections['11_evidence_supporting_suspicion']?.key_evidence_points || []).join(' | ')}</div>
                <div><strong>12. Gaps &amp; Conflicts:</strong> {(sections['12_evidence_gaps_and_conflicts']?.conflicting_findings || []).concat(sections['12_evidence_gaps_and_conflicts']?.missing_information || []).join(' | ') || 'None'}</div>
                <div><strong>13. Suggested Next Steps:</strong> {sections['13_suggested_next_steps']?.recommended_next_step}</div>
                <div><strong>14. Approval Status:</strong> {sections['14_human_review_and_approval_status']?.report_approval_status} ({sections['14_human_review_and_approval_status']?.human_review_status})</div>
              </div>
            )}
          </div>

          {/* Inline Case Investigation Assistant (Document-Bound, Non-Floating) */}
          <div style={{
            background: '#0E1420',
            border: '1px solid rgba(255,255,255,0.07)',
            borderRadius: 4,
            padding: '10px 12px',
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
          }}>
            <div style={{ fontSize: '0.72rem', fontWeight: 700, color: '#94A3B8', textTransform: 'uppercase' }}>
              Case Evidence Assistant (Grounded in Case Records &amp; Fraud Memory)
            </div>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
              {QUICK_QUESTIONS.map((q) => (
                <button
                  key={q}
                  onClick={() => handleAsk(q)}
                  disabled={qaLoading}
                  style={{
                    padding: '3px 7px',
                    fontSize: '0.68rem',
                    background: 'rgba(255,255,255,0.03)',
                    border: '1px solid rgba(255,255,255,0.09)',
                    color: '#94A3B8',
                    borderRadius: 4,
                    cursor: 'pointer',
                  }}
                >
                  {q}
                </button>
              ))}
            </div>

            <div style={{ display: 'flex', gap: 6 }}>
              <input
                type="text"
                placeholder="Ask a question grounded in this case's evidence..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => { if (e.key === 'Enter') handleAsk(); }}
                style={{
                  flex: 1,
                  padding: '6px 10px',
                  fontSize: '0.75rem',
                  background: '#04060A',
                  border: '1px solid rgba(255,255,255,0.1)',
                  borderRadius: 4,
                  color: '#E2E8F0',
                }}
              />
              <button
                onClick={() => handleAsk()}
                disabled={qaLoading || !question.trim()}
                style={{
                  padding: '6px 12px',
                  fontSize: '0.73rem',
                  fontWeight: 600,
                  background: '#1E293B',
                  border: '1px solid rgba(255,255,255,0.14)',
                  color: '#E2E8F0',
                  borderRadius: 4,
                  cursor: 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 4,
                }}
              >
                <Send size={12} />
                {qaLoading ? 'Answering...' : 'Ask'}
              </button>
            </div>

            {qaHistory.length > 0 && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 2 }}>
                {qaHistory.map((item, idx) => (
                  <div key={idx} style={{ background: '#04060A', border: '1px solid rgba(255,255,255,0.06)', borderRadius: 4, padding: '7px 10px', fontSize: '0.73rem' }}>
                    <div style={{ color: '#94A3B8', fontWeight: 600 }}>Q: {item.question}</div>
                    <div style={{ color: '#E2E8F0', marginTop: 3 }}>{item.answer}</div>
                    <div className="mono" style={{ color: '#64748B', fontSize: '0.66rem', marginTop: 4 }}>
                      Grounded: {String(item.grounded_in_evidence)} | Citations: {(item.evidence_citations || []).join(', ') || 'None'}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {auditFinding.unsupported_claims?.length > 0 && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.72rem', color: '#F87171' }}>
              <AlertTriangle size={13} />
              <span>Evidence Auditor flagged unsupported claims — review Section 12 before approving dossier.</span>
            </div>
          )}
        </>
      )}
    </div>
  );
}
