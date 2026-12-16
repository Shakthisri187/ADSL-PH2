import React, { useEffect, useState } from 'react';
import { ActionChip, BeliefBadge, EmptyState, ErrorBanner, LoadingState, RiskGaugeBar } from '@adsl/ui';
import { extractError, opsApi } from '../api/opsApi.js';

const TABS = [
  { id: 'case', label: 'Case' },
  { id: 'agent', label: 'Agent' },
  { id: 'ask', label: 'Ask ADSL' },
  { id: 'report', label: 'Report' },
  { id: 'review', label: 'Review' },
];

function formatTimer(sec) {
  const s = Math.max(0, Number(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

export function OpsInspectorTabs({
  role,
  bankScope,
  selection,
  caseDetail,
  caseLoading,
  caseError,
  onSelectCaseKey,
  onRefreshAll,
}) {
  const [activeTab, setActiveTab] = useState('case');
  const [busy, setBusy] = useState(false);
  const [actionErr, setActionErr] = useState(null);
  const [actionMsg, setActionMsg] = useState(null);

  // Live 1s ticker for hold timers
  const [tickOffset, setTickOffset] = useState(0);
  useEffect(() => {
    setTickOffset(0);
    const id = setInterval(() => setTickOffset((t) => t + 1), 1000);
    return () => clearInterval(id);
  }, [caseDetail]);

  // Agent & Ask ADSL state
  const [agentOut, setAgentOut] = useState(null);
  const [chatQuestion, setChatQuestion] = useState('Why was this account flagged and are there similar historical cases?');
  const [chatHistory, setChatHistory] = useState([]);

  // Report state
  const [generatedReport, setGeneratedReport] = useState(null);
  const [verifyResult, setVerifyResult] = useState(null);
  const [issuedHashcode, setIssuedHashcode] = useState(null);

  // Incoming Evidence Requests state (Bank Admin response workflow)
  const [evRequests, setEvRequests] = useState([]);
  const [evAnswers, setEvAnswers] = useState({});

  // Review state
  const [reviewQueue, setReviewQueue] = useState([]);
  const [reviewLabel, setReviewLabel] = useState('FRAUD');
  const [reviewComment, setReviewComment] = useState('');
  const [reviewReceipt, setReviewReceipt] = useState(null);

  const loadQueue = async () => {
    try {
      const q = await opsApi.getReviewQueue(role);
      setReviewQueue(q.queue || []);
    } catch {
      // ignore if queue unavailable
    }
  };

  const loadEvRequests = async () => {
    try {
      const r = await opsApi.listEvidenceRequests(role, bankScope || '');
      setEvRequests(r.requests || []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    if (activeTab === 'review') {
      loadQueue();
    }
    if (activeTab === 'report') {
      loadEvRequests();
    }
  }, [activeTab, role, bankScope]);

  useEffect(() => {
    setActionErr(null);
    setActionMsg(null);
    setVerifyResult(null);
  }, [selection?.subjectKey, activeTab]);

  const effectiveBank = caseDetail?.bank || selection?.bankHint || 'SBI';
  const effectiveAccountId = caseDetail?.account_id || '';
  const effectiveCaseId = caseDetail?.case?.case_id || null;
  const effectiveTxId = caseDetail?.case?.trigger_transaction_id || selection?.transactionId || null;

  const handleHoldResolution = async (kind, txId) => {
    setBusy(true);
    setActionErr(null);
    setActionMsg(null);
    try {
      if (kind === 'release') {
        await opsApi.releaseHold(role, effectiveBank, txId);
        setActionMsg(`Released hold ${txId} to receiver.`);
      } else {
        await opsApi.refundHold(role, effectiveBank, txId);
        setActionMsg(`Refunded hold ${txId} to sender.`);
      }
      onRefreshAll?.();
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRunAgent = async () => {
    if (!effectiveAccountId) {
      setActionErr('Select an account node in the graph first to invoke the read-only LangGraph agent.');
      return;
    }
    setBusy(true);
    setActionErr(null);
    try {
      const out = await opsApi.runAgentInvestigate(role, {
        bank: effectiveBank,
        account_id: effectiveAccountId,
        case_id: effectiveCaseId,
        transaction_id: effectiveTxId,
        question: 'Explain why the current coordinator policy action was selected and assess network ring evidence.',
      });
      setAgentOut(out);
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleAskAdsl = async (e) => {
    e.preventDefault();
    if (!effectiveAccountId || !chatQuestion.trim()) return;
    setBusy(true);
    setActionErr(null);
    try {
      const q = chatQuestion.trim();
      const out = await opsApi.askAdsl(role, {
        bank: effectiveBank,
        account_id: effectiveAccountId,
        case_id: effectiveCaseId,
        transaction_id: effectiveTxId,
        question: q,
      });
      setChatHistory((prev) => [{ q, res: out }, ...prev]);
      setChatQuestion('');
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleGenerateReport = async () => {
    const key = effectiveCaseId || effectiveTxId || caseDetail?.subject_token || effectiveAccountId;
    if (!key) {
      setActionErr('Select a node or case first to generate a signed report.');
      return;
    }
    setBusy(true);
    setActionErr(null);
    setActionMsg(null);
    try {
      const out = await opsApi.generateSignedReport(role, {
        case_id: effectiveCaseId,
        transaction_id: effectiveTxId,
        account_token: caseDetail?.subject_token,
        account_id: effectiveAccountId || undefined,
        bank: effectiveBank,
      });
      setGeneratedReport(out);
      if (out.verification_hashcode) {
        setIssuedHashcode({ report_id: out.report_id, hashcode: out.verification_hashcode });
      }
      setActionMsg(`Generated, signed & sealed ${out.report_id}`);
      onRefreshAll?.();
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleVerifyReport = async (repId, payload = null) => {
    setBusy(true);
    setActionErr(null);
    try {
      const res = await opsApi.verifyReport(role, {
        report_id: repId,
        report_payload: payload || undefined,
      });
      setVerifyResult(res);
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleShareToPortal = async (repId) => {
    setBusy(true);
    setActionErr(null);
    setActionMsg(null);
    try {
      const res = await opsApi.shareReportToPortal(role, repId, 'Shared from ADSL Ops Console');
      setGeneratedReport((prev) => (prev && prev.report_id === repId ? { ...prev, status: res.status } : prev));
      if (res.verification_hashcode) {
        setIssuedHashcode({ report_id: repId, hashcode: res.verification_hashcode });
      }
      setActionMsg(`Shared sealed ${repId} to Evidence Portal (${res.shared_at}). Convey verification hashcode to Investigator.`);
      onRefreshAll?.();
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadPdf = async () => {
    if (!effectiveAccountId) return;
    setBusy(true);
    setActionErr(null);
    try {
      const resp = await opsApi.downloadDraftPdf(role, {
        bank: effectiveBank,
        account_id: effectiveAccountId,
        case_id: effectiveCaseId,
        transaction_id: effectiveTxId,
      });
      const url = URL.createObjectURL(new Blob([resp.data], { type: 'application/pdf' }));
      const a = document.createElement('a');
      a.href = url;
      a.download = `adsl_dossier_${effectiveAccountId}.pdf`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSubmitReview = async (e) => {
    e.preventDefault();
    const targetCaseId = effectiveCaseId || reviewQueue[0]?.case_id;
    if (!targetCaseId) {
      setActionErr('No open case selected for review.');
      return;
    }
    setBusy(true);
    setActionErr(null);
    try {
      const res = await opsApi.submitReview(role, {
        case_id: targetCaseId,
        label: reviewLabel,
        comment: reviewComment,
        run_online_update: true,
      });
      setReviewReceipt(res);
      setReviewComment('');
      await loadQueue();
      onRefreshAll?.();
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const activeHolds = (caseDetail?.lien_holds || []).filter((h) =>
    ['HELD', 'HELD_WATCH', 'HELD_SHADOW'].includes(h.status)
  );
  const allReports = [
    ...(generatedReport ? [generatedReport] : []),
    ...((caseDetail?.reports || []).filter((r) => r.report_id !== generatedReport?.report_id)),
  ];

  return (
    <aside className="d2-right-pane" aria-label="Operations case & investigation inspector">
      <div className="d2-tabs" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={activeTab === t.id}
            className={`d2-tab ${activeTab === t.id ? 'd2-tab--active' : ''}`}
            onClick={() => setActiveTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>

      <div className="d2-right-body">
        {actionErr && <ErrorBanner error={actionErr} onRetry={() => setActionErr(null)} />}
        {caseError && <ErrorBanner error={caseError} onRetry={() => onRefreshAll?.()} />}
        {actionMsg && (
          <div className="soc-chip soc-chip--green" style={{ padding: '7px 10px', justifyContent: 'space-between' }}>
            <span>{actionMsg}</span>
          </div>
        )}

        {caseLoading && <LoadingState message="Loading network node / case details..." />}

        {/* TAB 1: CASE */}
        {activeTab === 'case' && !caseLoading && (
          <>
            {!caseDetail ? (
              <EmptyState
                title="Select a node or edge in the network graph"
                detail="Inspect funds in lien, active hold timers, release/refund controls, and honeypot trap telemetry."
              />
            ) : (
              <>
                <div className="d2-box">
                  <div className="d2-kv-row">
                    <span className="soc-mono" style={{ fontWeight: 600 }}>
                      {effectiveCaseId || caseDetail.subject_token}
                    </span>
                    <ActionChip action={caseDetail.case?.policy_action || (activeHolds[0]?.hold_type) || 'ALLOW'} />
                  </div>
                  <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
                    Bank: {effectiveBank} &middot; Account: {effectiveAccountId || caseDetail.subject_token}
                  </div>
                  {caseDetail.belief && (
                    <BeliefBadge
                      label={`${effectiveBank} Subject`}
                      belief={caseDetail.belief.belief}
                      confidence={caseDetail.belief.confidence}
                      role={caseDetail.belief.predicted_role}
                    />
                  )}
                </div>

                {/* Funds in Lien & Escrow */}
                <div className="d2-box">
                  <div className="soc-section-label" style={{ marginBottom: 0 }}>Funds in Lien &amp; Escrow</div>
                  <div className="d2-kv-row soc-mono">
                    <span>Available: INR {Number(caseDetail.balances?.real_available_balance || 0).toLocaleString()}</span>
                    <span style={{ color: 'var(--soc-amber)' }}>Held Escrow: INR {Number(caseDetail.balances?.held_balance || 0).toLocaleString()}</span>
                  </div>
                  <div className="d2-kv-row soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
                    <span>Watch Credit: INR {Number(caseDetail.balances?.watch_credited_balance || 0).toLocaleString()}</span>
                    <span style={{ color: 'var(--soc-red)' }}>HP Illusory: INR {Number(caseDetail.balances?.honeypot_illusory_balance || 0).toLocaleString()}</span>
                  </div>
                </div>

                {/* Timers & Release / Refund Controls */}
                <div className="d2-box">
                  <div className="soc-section-label" style={{ marginBottom: 0 }}>
                    Holds &amp; Timers ({caseDetail.lien_holds?.length || 0})
                  </div>
                  {(caseDetail.lien_holds || []).length === 0 ? (
                    <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>No holds attached to this account.</div>
                  ) : (
                    caseDetail.lien_holds.map((h) => {
                      const rem = Math.max(0, Number(h.seconds_remaining || 0) - tickOffset);
                      const isActive = ['HELD', 'HELD_WATCH', 'HELD_SHADOW'].includes(h.status);
                      return (
                        <div
                          key={h.hold_id}
                          style={{
                            padding: '8px',
                            background: 'var(--soc-bg)',
                            border: '1px solid var(--soc-border)',
                            borderRadius: 'var(--soc-radius-sm)',
                            display: 'flex',
                            flexDirection: 'column',
                            gap: 6,
                          }}
                        >
                          <div className="d2-kv-row">
                            <span className="soc-mono" style={{ fontSize: 11 }}>{h.hold_id} ({h.hold_type})</span>
                            <ActionChip action={h.status} />
                          </div>
                          <div className="d2-kv-row soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
                            <span>INR {Number(h.amount || 0).toLocaleString()}</span>
                            <span style={{ color: isActive ? 'var(--soc-amber)' : 'var(--soc-text-muted)' }}>
                              {isActive ? `TTL ${formatTimer(rem)}` : 'Resolved'}
                            </span>
                          </div>
                          {isActive && (
                            <div style={{ display: 'flex', gap: 6 }}>
                              <button
                                type="button"
                                className="soc-btn soc-btn--green"
                                style={{ flex: 1 }}
                                disabled={busy}
                                onClick={() => handleHoldResolution('release', h.transaction_id)}
                              >
                                Release
                              </button>
                              <button
                                type="button"
                                className="soc-btn soc-btn--red"
                                style={{ flex: 1 }}
                                disabled={busy}
                                onClick={() => handleHoldResolution('refund', h.transaction_id)}
                              >
                                Refund
                              </button>
                            </div>
                          )}
                        </div>
                      );
                    })
                  )}
                </div>

                {/* Honeypot Status */}
                <div className="d2-box">
                  <div className="soc-section-label" style={{ marginBottom: 0 }}>
                    Honeypot Trap Status ({caseDetail.honeypot_sessions?.length || 0})
                  </div>
                  {(caseDetail.honeypot_sessions || []).length === 0 ? (
                    <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>No shadow honeypot sessions active.</div>
                  ) : (
                    caseDetail.honeypot_sessions.map((hp) => (
                      <div key={hp.session_id} className="d2-kv-row soc-mono" style={{ fontSize: 11 }}>
                        <span>{hp.session_id} &middot; {hp.shadow_tx_count} shadow hops</span>
                        <ActionChip action={hp.is_active ? 'HONEYPOT' : 'SETTLED'} label={hp.is_active ? 'TRAPPED' : 'CLOSED'} />
                      </div>
                    ))
                  )}
                </div>
              </>
            )}
          </>
        )}

        {/* TAB 2: AGENT */}
        {activeTab === 'agent' && (
          <>
            <div className="d2-box">
              <div className="d2-kv-row">
                <span className="soc-section-label" style={{ marginBottom: 0 }}>Read-Only LangGraph Investigator</span>
                <button type="button" className="soc-btn soc-btn--green" disabled={busy || !effectiveAccountId} onClick={handleRunAgent}>
                  {busy ? 'Investigating...' : 'Run Agent Analysis'}
                </button>
              </div>
              <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-muted)' }}>
                Target: {effectiveBank}:{effectiveAccountId || '(select node)'}
              </div>
            </div>

            {agentOut && (
              <>
                <div className="d2-box">
                  <div className="d2-kv-row">
                    <span className="soc-section-label" style={{ marginBottom: 0 }}>Decision &amp; Reasoning</span>
                    <span className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
                      LLM={agentOut.llm_mode}
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--soc-text)' }}>{agentOut.decision_reasoning}</div>
                  <div className="soc-chip soc-chip--amber" style={{ alignSelf: 'flex-start' }}>
                    Next: {agentOut.recommended_human_action}
                  </div>
                </div>

                {(agentOut.topology_matches || []).length > 0 && (
                  <div className="d2-box">
                    <div className="soc-section-label" style={{ marginBottom: 0 }}>FAISS Ring Topology Matches</div>
                    {agentOut.topology_matches.map((tm) => (
                      <div key={tm.ring_id} className="d2-kv-row soc-mono" style={{ fontSize: 11 }}>
                        <span>{tm.label || tm.ring_id}</span>
                        <RiskGaugeBar score={tm.similarity} />
                      </div>
                    ))}
                  </div>
                )}

                {(agentOut.cited_typologies || []).length > 0 && (
                  <div className="d2-box">
                    <div className="soc-section-label" style={{ marginBottom: 0 }}>Matched Typologies &amp; Gaps</div>
                    <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-amber)' }}>
                      Typologies: {agentOut.cited_typologies.join(', ')}
                    </div>
                    {(agentOut.evidence_gaps || []).map((g) => (
                      <div key={g} style={{ fontSize: 11, color: 'var(--soc-text-muted)' }}>&bull; {g}</div>
                    ))}
                  </div>
                )}
              </>
            )}
          </>
        )}

        {/* TAB 3: ASK ADSL */}
        {activeTab === 'ask' && (
          <>
            <form className="d2-box" onSubmit={handleAskAdsl}>
              <div className="soc-section-label" style={{ marginBottom: 0 }}>Ask ADSL (RAG + Case Citations)</div>
              <textarea
                rows={3}
                className="soc-input"
                value={chatQuestion}
                onChange={(e) => setChatQuestion(e.target.value)}
                placeholder="Ask why an account was flagged or query similar historical rings..."
              />
              <button type="submit" className="soc-btn soc-btn--green" disabled={busy || !effectiveAccountId}>
                {busy ? 'Querying RAG...' : 'Ask Grounded Assistant'}
              </button>
            </form>

            {chatHistory.map((item, idx) => (
              <div key={idx} className="d2-box">
                <div style={{ fontWeight: 600, fontSize: 12, color: 'var(--soc-amber)' }}>Q: {item.q}</div>
                <div style={{ fontSize: 12, color: 'var(--soc-text)' }}>{item.res.answer_to_question}</div>
                {(item.res.cited_case_ids || []).length > 0 && (
                  <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-green)' }}>
                    Citations: {item.res.cited_case_ids.join(', ')}
                  </div>
                )}
                {(item.res.rag_matches || []).slice(0, 3).map((m) => (
                  <div key={m.doc_id} className="d2-kv-row soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)' }}>
                    <span>{m.doc_id} ({m.source_type})</span>
                    <span>sim={(Number(m.similarity || 0) * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            ))}
          </>
        )}

        {/* TAB 4: REPORT */}
        {activeTab === 'report' && (
          <>
            <div className="d2-box">
              <div className="soc-section-label" style={{ marginBottom: 0 }}>Sealed Forensic Dossier (Ed25519 + Hashcode Lock)</div>
              <button type="button" className="soc-btn soc-btn--green" disabled={busy} onClick={handleGenerateReport}>
                Generate, Sign &amp; Seal Report
              </button>
              <div style={{ fontSize: 11, color: 'var(--soc-text-muted)' }}>
                Reports are encrypted with their SHA-256 verification hashcode and cannot be opened without conveying it to the Investigator.
              </div>
            </div>

            {issuedHashcode && (
              <div className="d2-box" style={{ borderColor: 'var(--soc-amber-border)' }}>
                <div className="d2-kv-row">
                  <span className="soc-section-label" style={{ marginBottom: 0, color: 'var(--soc-amber)' }}>
                    Convey Verification Hashcode ({issuedHashcode.report_id})
                  </span>
                  <button
                    type="button"
                    className="soc-btn soc-btn--amber"
                    onClick={() => navigator.clipboard?.writeText(issuedHashcode.hashcode)}
                  >
                    Copy Key
                  </button>
                </div>
                <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text)', wordBreak: 'break-all', background: 'var(--soc-bg)', padding: '6px 8px', borderRadius: 'var(--soc-radius-sm)' }}>
                  {issuedHashcode.hashcode}
                </div>
              </div>
            )}

            {verifyResult && (
              <div className="d2-box" style={{ borderColor: verifyResult.valid ? 'var(--soc-green-border)' : 'var(--soc-red-border)' }}>
                <div className="d2-kv-row">
                  <span className="soc-mono" style={{ fontWeight: 600 }}>Verify {verifyResult.artifact_id}</span>
                  <ActionChip action={verifyResult.valid ? 'ALLOW' : 'LIEN'} label={verifyResult.valid ? 'SIGNATURE VALID' : 'INVALID'} />
                </div>
                <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)', wordBreak: 'break-all' }}>
                  key={verifyResult.key_id} &middot; payload_sha256={verifyResult.payload_sha256?.slice(0, 18)}...
                </div>
              </div>
            )}

            {allReports.length === 0 ? (
              <EmptyState title="No reports generated for this case" detail="Click Generate, Sign & Seal above to create a locked forensic dossier." />
            ) : (
              allReports.map((rep) => {
                const sigId = rep.signature?.signature_id || rep.signature_id;
                const shortH = rep.short_hash || (rep.payload_sha256 ? `${rep.payload_sha256.slice(0, 4)}…${rep.payload_sha256.slice(-4)}` : 'LOCKED');
                return (
                  <div key={rep.report_id} className="d2-box">
                    <div className="d2-kv-row">
                      <span className="soc-mono" style={{ fontWeight: 600 }}>{rep.report_id}</span>
                      <ActionChip action={rep.shared_to_portal || rep.status === 'SHARED' ? 'SETTLED' : 'WATCH'} label={rep.status} />
                    </div>
                    <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)', wordBreak: 'break-all' }}>
                      sig={sigId || 'UNSIGNED'} &middot; hash={shortH}
                    </div>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <button
                        type="button"
                        className="soc-btn soc-btn--amber"
                        style={{ flex: 1 }}
                        disabled={busy || !sigId}
                        onClick={() => handleShareToPortal(rep.report_id)}
                      >
                        {rep.shared_to_portal || rep.status === 'SHARED' ? 'Re-Share & Get Key' : 'Share to Portal & Get Key'}
                      </button>
                    </div>
                  </div>
                );
              })
            )}

            {/* Bank Admin: Respond to Incoming Investigator Evidence Requests */}
            <div className="d2-box">
              <div className="d2-kv-row">
                <span className="soc-section-label" style={{ marginBottom: 0 }}>
                  Investigator Evidence Requests ({evRequests.length})
                </span>
                <button type="button" className="soc-btn" onClick={loadEvRequests}>Refresh</button>
              </div>
              {evRequests.length === 0 ? (
                <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>No evidence requests for {bankScope || 'bank'}.</div>
              ) : (
                evRequests.slice(0, 6).map((req) => (
                  <div key={req.request_id} style={{ padding: '7px 8px', background: 'var(--soc-bg)', border: '1px solid var(--soc-border)', borderRadius: 'var(--soc-radius-sm)', display: 'flex', flexDirection: 'column', gap: 5 }}>
                    <div className="d2-kv-row soc-mono" style={{ fontSize: 11 }}>
                      <span>{req.request_id} ({req.case_id})</span>
                      <ActionChip action={req.status === 'FULFILLED' ? 'SETTLED' : 'WATCH'} label={req.status} />
                    </div>
                    <div style={{ fontSize: 11.5, color: 'var(--soc-text-secondary)' }}>{req.question_notes}</div>
                    {req.status === 'PENDING' ? (
                      <div style={{ display: 'flex', gap: 6 }}>
                        <input
                          className="soc-input"
                          placeholder="Bank-admin evidence findings..."
                          value={evAnswers[req.request_id] || ''}
                          onChange={(e) => setEvAnswers((p) => ({ ...p, [req.request_id]: e.target.value }))}
                        />
                        <button
                          type="button"
                          className="soc-btn soc-btn--green"
                          disabled={busy}
                          onClick={async () => {
                            const notes = evAnswers[req.request_id] || 'Verified by Bank Admin';
                            setBusy(true);
                            try {
                              await opsApi.answerEvidenceRequest(role, req.target_bank, req.request_id, notes);
                              await loadEvRequests();
                              setActionMsg(`Fulfilled evidence request ${req.request_id}.`);
                            } catch (err) {
                              setActionErr(extractError(err));
                            } finally {
                              setBusy(false);
                            }
                          }}
                        >
                          Fulfill
                        </button>
                      </div>
                    ) : (
                      <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
                        Answered: {req.answer_notes}
                      </div>
                    )}
                  </div>
                ))
              )}
            </div>
          </>
        )}

        {/* TAB 5: REVIEW */}
        {activeTab === 'review' && (
          <>
            <form className="d2-box" onSubmit={handleSubmitReview}>
              <div className="soc-section-label" style={{ marginBottom: 0 }}>
                Analyst Review &amp; Learning Feedback
              </div>
              <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
                Case: {effectiveCaseId || reviewQueue[0]?.case_id || 'Select a case below'}
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 6 }}>
                {['FRAUD', 'GENUINE', 'UNSURE'].map((lbl) => (
                  <button
                    key={lbl}
                    type="button"
                    className={`soc-btn ${
                      reviewLabel === lbl
                        ? lbl === 'FRAUD'
                          ? 'soc-btn--red'
                          : lbl === 'GENUINE'
                            ? 'soc-btn--green'
                            : 'soc-btn--amber'
                        : ''
                    }`}
                    onClick={() => setReviewLabel(lbl)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>

              <textarea
                rows={3}
                className="soc-input"
                value={reviewComment}
                onChange={(e) => setReviewComment(e.target.value)}
                placeholder="Analyst rationale (stored in case memory & high-weight replay buffer)..."
              />
              <button type="submit" className="soc-btn soc-btn--green" disabled={busy}>
                {busy ? 'Submitting & Training...' : 'Submit Decision & Update Models'}
              </button>
            </form>

            {reviewReceipt && (
              <div className="d2-box" style={{ borderColor: 'var(--soc-green-border)' }}>
                <div className="d2-kv-row soc-mono">
                  <span>Reward Delta: {Number(reviewReceipt.policy_reward || 0).toFixed(2)}</span>
                  <ActionChip action={reviewReceipt.case_status === 'REVIEWED' ? 'SETTLED' : 'WATCH'} label={reviewReceipt.case_status} />
                </div>
                <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
                  mistake={String(reviewReceipt.is_mistake)} &middot; bank_gate={reviewReceipt.online_update?.bank_gate?.decision || 'N/A'}
                </div>
              </div>
            )}

            <div className="d2-box">
              <div className="soc-section-label" style={{ marginBottom: 0 }}>
                Pending Review Queue ({reviewQueue.length})
              </div>
              {reviewQueue.length === 0 ? (
                <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>No open cases in queue.</div>
              ) : (
                reviewQueue.slice(0, 8).map((q) => (
                  <div
                    key={q.case_id}
                    onClick={() => onSelectCaseKey?.({ subjectKey: q.case_id, bankHint: q.primary_bank, transactionId: q.trigger_transaction_id })}
                    style={{
                      padding: '6px 8px',
                      border: '1px solid var(--soc-border)',
                      borderRadius: 'var(--soc-radius-sm)',
                      cursor: 'pointer',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                    }}
                  >
                    <div className="soc-mono" style={{ fontSize: 11 }}>
                      <div>{q.case_id}</div>
                      <div style={{ color: 'var(--soc-text-muted)' }}>{q.primary_bank} &middot; INR {Number(q.impact_amount || 0).toLocaleString()}</div>
                    </div>
                    <ActionChip action={q.policy_action} />
                  </div>
                ))
              )}
            </div>
          </>
        )}
      </div>
    </aside>
  );
}
