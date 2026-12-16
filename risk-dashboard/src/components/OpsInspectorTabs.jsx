import React, { useEffect, useRef, useState } from 'react';
import { ActionChip, BeliefBadge, EmptyState, ErrorBanner, LoadingState, RiskGaugeBar } from '@adsl/ui';
import { extractError, opsApi } from '../api/opsApi.js';

const TABS = [
  { id: 'case', label: 'Cases' },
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
  casesList = [],
  checkedCaseIds = [],
  graphMode = 'single',
  selection,
  caseDetail,
  caseLoading,
  caseError,
  onToggleCheckCase,
  onChangeGraphMode,
  onSelectCaseKey,
  onRefreshAll,
}) {
  const [activeTab, setActiveTab] = useState('case');
  const [caseSearch, setCaseSearch] = useState('');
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

  // Report state (generated-reports list, masked keys + 15s password-gated Reveal, & view preview)
  const [generatedReport, setGeneratedReport] = useState(null);
  const [bankReports, setBankReports] = useState([]);
  const [viewKeys, setViewKeys] = useState({});
  const [viewedReport, setViewedReport] = useState(null);
  const [revealPromptId, setRevealPromptId] = useState(null);
  const [revealPassword, setRevealPassword] = useState('');
  const [revealErr, setRevealErr] = useState(null);
  const [revealedKeys, setRevealedKeys] = useState({});
  const [nowMs, setNowMs] = useState(() => Date.now());
  const previewIframeRef = useRef(null);

  // Incoming Evidence Requests state (Bank Admin response workflow)
  const [evRequests, setEvRequests] = useState([]);
  const [evAnswers, setEvAnswers] = useState({});

  // Review state
  const [reviewQueue, setReviewQueue] = useState([]);
  const [reviewCaseId, setReviewCaseId] = useState('');
  const [reviewLabel, setReviewLabel] = useState('FRAUD');
  const [reviewComment, setReviewComment] = useState('');
  const [reviewReceipt, setReviewReceipt] = useState(null);

  const effectiveBank = caseDetail?.bank || selection?.bankHint || bankScope || 'SBI';
  const effectiveAccountId = caseDetail?.account_id || '';
  const effectiveCaseId = caseDetail?.case?.case_id || null;
  const effectiveTxId = caseDetail?.case?.trigger_transaction_id || selection?.transactionId || null;

  const loadQueue = async () => {
    try {
      const q = await opsApi.getReviewQueue(role, bankScope || '');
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

  const loadBankReports = async () => {
    try {
      const r = await opsApi.listReports(role, bankScope || '');
      setBankReports(r.reports || []);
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
      loadBankReports();
    }
  }, [activeTab, role, bankScope]);

  // 15-second auto-expiry countdown ticker for revealed report access keys
  useEffect(() => {
    const activeIds = Object.keys(revealedKeys);
    if (activeIds.length === 0) return undefined;
    const t = setInterval(() => {
      const ts = Date.now();
      setNowMs(ts);
      setRevealedKeys((prev) => {
        let changed = false;
        const next = {};
        for (const [rid, entry] of Object.entries(prev)) {
          if (entry && entry.expiresAt > ts) {
            next[rid] = entry;
          } else {
            changed = true;
          }
        }
        return changed ? next : prev;
      });
    }, 500);
    return () => clearInterval(t);
  }, [revealedKeys]);

  // Keep Review case dropdown synced with active selected case from CASES tab
  useEffect(() => {
    if (effectiveCaseId) {
      setReviewCaseId(effectiveCaseId);
    } else if (!reviewCaseId && (reviewQueue[0]?.case_id || casesList[0]?.case_id)) {
      setReviewCaseId(reviewQueue[0]?.case_id || casesList[0]?.case_id || '');
    }
  }, [effectiveCaseId, reviewQueue, casesList, reviewCaseId]);

  useEffect(() => {
    setActionErr(null);
    setActionMsg(null);
  }, [selection?.subjectKey, activeTab]);

  useEffect(() => {
    setAgentOut(null);
    setViewedReport(null);
    setGeneratedReport(null);
  }, [effectiveCaseId, effectiveAccountId]);

  const selectCaseObj = (c) => {
    if (!c) return;
    onSelectCaseKey?.({
      subjectKey: c.case_id,
      accountToken: c.subject_token,
      bankHint: c.primary_bank,
      transactionId: c.trigger_transaction_id,
    });
  };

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
    const acc = effectiveAccountId || casesList[0]?.account_id;
    const bank = effectiveAccountId ? effectiveBank : (casesList[0]?.primary_bank || bankScope || 'SBI');
    if (!acc) {
      setActionErr('Select a case from Cases first to run the 5-agent investigation.');
      return;
    }
    setBusy(true);
    setActionErr(null);
    try {
      const out = await opsApi.runAgentInvestigate(role, {
        bank,
        account_id: acc,
        case_id: effectiveCaseId,
        transaction_id: effectiveTxId,
        question: 'Run full 5-agent investigation: explain transaction velocity, ring graph evidence, behavioural deviation, provenance audit, and recommended next human step.',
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
    const acc = effectiveAccountId || casesList[0]?.account_id || `${bankScope}-00001`;
    const bank = effectiveAccountId ? effectiveBank : (casesList[0]?.primary_bank || bankScope || 'SBI');
    const q = chatQuestion.trim();
    if (!q) return;
    setBusy(true);
    setActionErr(null);
    try {
      const out = await opsApi.askAdsl(role, {
        bank,
        account_id: acc,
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
      setActionErr('Select a case from Cases first to generate a signed report.');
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
      setActionMsg(
        `Generated, signed & sealed ${out.report_id} (${out.access_key_masked || 'MASKED'}). Click Reveal + confirm password to view the access key for 15s.`
      );
      await loadBankReports();
      onRefreshAll?.();
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleConfirmRevealKey = async (e, repId) => {
    e.preventDefault();
    if (!revealPassword) return;
    setBusy(true);
    setActionErr(null);
    setRevealErr(null);
    try {
      const res = await opsApi.revealReportKey(role, repId, revealPassword);
      const ttlMs = (Number(res.ttl_seconds || 15)) * 1000;
      setNowMs(Date.now());
      setRevealedKeys((prev) => ({
        ...prev,
        [repId]: { key: res.access_key, expiresAt: Date.now() + ttlMs },
      }));
      setRevealPassword('');
      setRevealErr(null);
      setRevealPromptId(null);
    } catch (err) {
      const msg = extractError(err);
      setRevealErr(msg);
      setActionErr(msg);
    } finally {
      setBusy(false);
    }
  };

  const handleVerifyAndViewReport = async (repId) => {
    const key = String(viewKeys[repId] || '').replace(/\s+/g, '');
    if (!key) {
      setActionErr(`Enter the report access key for ${repId} to preview.`);
      return;
    }
    setBusy(true);
    setActionErr(null);
    try {
      const res = await opsApi.verifyAndViewReport(role, repId, key);
      setViewedReport(res);
      setActionMsg(`Access key verified for ${repId}. Signed dossier opened below.`);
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
      setGeneratedReport((prev) => (prev && prev.report_id === repId ? { ...prev, status: res.status, shared_to_portal: true } : prev));
      setActionMsg(`Shared sealed ${repId} to Evidence Portal (${res.access_key_masked || ''}). Reveal & convey the access key to the Investigator.`);
      await loadBankReports();
      onRefreshAll?.();
    } catch (err) {
      setActionErr(extractError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSubmitReview = async (e) => {
    e.preventDefault();
    const targetCaseId = reviewCaseId || effectiveCaseId || reviewQueue[0]?.case_id;
    if (!targetCaseId) {
      setActionErr('Select a case to review first.');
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
      setActionMsg(`Submitted ${reviewLabel} decision for ${targetCaseId} and updated learning models.`);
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
  const seenRepIds = new Set();
  const allReports = [];
  for (const r of [
    ...(generatedReport ? [generatedReport] : []),
    ...(caseDetail?.reports || []),
    ...bankReports,
  ]) {
    if (!r?.report_id || String(r.report_id).startsWith('DRFT_') || seenRepIds.has(r.report_id)) continue;
    seenRepIds.add(r.report_id);
    allReports.push(r);
  }

  const filteredCasesList = casesList.filter((c) => {
    const q = caseSearch.trim().toLowerCase();
    if (!q) return true;
    return (
      String(c.case_id || '').toLowerCase().includes(q) ||
      String(c.account_id || '').toLowerCase().includes(q) ||
      String(c.trigger_transaction_id || '').toLowerCase().includes(q) ||
      String(c.policy_action || '').toLowerCase().includes(q) ||
      String(c.status || '').toLowerCase().includes(q)
    );
  });

  // Merge bank-scoped cases + reviewQueue for the Review selector so operator can review any case
  const reviewableCases = casesList.length > 0 ? casesList : reviewQueue;
  const selectedReviewCase = reviewableCases.find((c) => c.case_id === reviewCaseId) || null;

  const analysis = agentOut?.analysis || agentOut || {};
  const multiAgents = agentOut?.multi_agent_findings || [];
  const topoMatches = agentOut?.evidence?.topology_matches || agentOut?.topology_matches || [];
  const evGaps = agentOut?.evidence_gaps || [];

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

        {/* TAB 1: CASES (List + Isolated Case Detail) */}
        {activeTab === 'case' && (
          <>
            <div className="d2-box">
              <div className="d2-kv-row" style={{ flexWrap: 'wrap', gap: 6 }}>
                <span className="soc-section-label" style={{ marginBottom: 0 }}>
                  {bankScope} Cases ({casesList.length})
                </span>
                <div style={{ display: 'flex', gap: 4 }}>
                  <button
                    type="button"
                    className={`soc-btn ${graphMode === 'multi' ? 'soc-btn--green' : ''}`}
                    disabled={checkedCaseIds.length === 0}
                    onClick={() => onChangeGraphMode?.('multi')}
                    title="Plot checked cases together"
                  >
                    Plot Checked ({checkedCaseIds.length})
                  </button>
                  <button
                    type="button"
                    className={`soc-btn ${graphMode === 'entire' ? 'soc-btn--amber' : ''}`}
                    onClick={() => onChangeGraphMode?.('entire')}
                  >
                    Entire Network
                  </button>
                </div>
              </div>

              <div style={{ display: 'flex', gap: 6 }}>
                <input
                  type="text"
                  className="soc-input soc-input--mono"
                  placeholder="Search CASE ID, account, TX ID, or status..."
                  value={caseSearch}
                  onChange={(e) => setCaseSearch(e.target.value)}
                />
                {caseSearch && (
                  <button type="button" className="soc-btn" onClick={() => setCaseSearch('')}>
                    Clear
                  </button>
                )}
              </div>

              {filteredCasesList.length === 0 ? (
                <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>
                  {casesList.length === 0
                    ? `No cases recorded yet for ${bankScope}. Run a held/suspicious transaction in Simulator Console.`
                    : `No ${bankScope} cases matched "${caseSearch}".`}
                </div>
              ) : (
                <div style={{ maxHeight: 205, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 5 }}>
                  {filteredCasesList.map((c) => {
                    const isSelected = effectiveCaseId === c.case_id;
                    const isChecked = checkedCaseIds.includes(c.case_id);
                    return (
                      <div
                        key={c.case_id}
                        style={{
                          padding: '6px 8px',
                          background: isSelected ? 'var(--soc-surface-alt)' : 'var(--soc-bg)',
                          border: `1px solid ${isSelected ? 'var(--soc-green)' : 'var(--soc-border)'}`,
                          borderRadius: 'var(--soc-radius-sm)',
                          display: 'flex',
                          alignItems: 'center',
                          gap: 8,
                        }}
                      >
                        <input
                          type="checkbox"
                          checked={isChecked}
                          onChange={() => onToggleCheckCase?.(c.case_id)}
                          aria-label={`Include ${c.case_id} in multi-case graph`}
                          style={{ cursor: 'pointer' }}
                        />
                        <button
                          type="button"
                          onClick={() => selectCaseObj(c)}
                          style={{
                            flex: 1,
                            background: 'transparent',
                            border: 'none',
                            padding: 0,
                            textAlign: 'left',
                            cursor: 'pointer',
                            color: 'inherit',
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            gap: 6,
                          }}
                        >
                          <div className="soc-mono" style={{ fontSize: 11 }}>
                            <div style={{ fontWeight: isSelected ? 700 : 500, color: 'var(--soc-text)', display: 'flex', alignItems: 'center', gap: 6 }}>
                              <span>{c.case_id}</span>
                              {c.has_investigator_decision && (
                                <span style={{ fontSize: 9.5, padding: '1px 5px', borderRadius: 4, background: 'var(--soc-green-bg)', color: 'var(--soc-green)', border: '1px solid var(--soc-green-border)' }}>
                                  DECISION RETURNED
                                </span>
                              )}
                            </div>
                            <div style={{ fontSize: 10, color: 'var(--soc-text-muted)' }}>
                              {c.account_id || c.primary_bank} &middot; INR {Number(c.impact_amount || 0).toLocaleString()} &middot; {c.status}
                            </div>
                          </div>
                          <ActionChip action={c.policy_action || 'WATCH'} />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {caseLoading ? (
              <LoadingState message="Loading case details..." />
            ) : !caseDetail ? (
              <EmptyState
                title="Select a case above"
                detail="Click any case to isolate its graph network, inspect funds in lien, active hold timers, and honeypot telemetry."
              />
            ) : (
              <>
                <div className="d2-box">
                  <div className="d2-kv-row">
                    <span className="soc-mono" style={{ fontWeight: 600 }}>
                      {effectiveCaseId || caseDetail.subject_token}
                    </span>
                    <ActionChip action={caseDetail.case?.policy_action || activeHolds[0]?.hold_type || 'ALLOW'} />
                  </div>
                  <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
                    Bank: {effectiveBank} &middot; Account: {effectiveAccountId || caseDetail.subject_token}
                    {caseDetail.case?.status ? ` · Status: ${caseDetail.case.status}` : ''}
                  </div>
                  {caseDetail.belief && (
                    <BeliefBadge
                      label={`${effectiveBank} Subject`}
                      belief={caseDetail.belief.belief}
                      confidence={caseDetail.belief.confidence}
                      role={caseDetail.belief.predicted_role}
                    />
                  )}
                  <div style={{ display: 'flex', gap: 6, marginTop: 4 }}>
                    <button type="button" className="soc-btn" style={{ flex: 1 }} onClick={() => setActiveTab('agent')}>
                      5-Agent Analysis
                    </button>
                    <button type="button" className="soc-btn soc-btn--green" style={{ flex: 1 }} onClick={() => setActiveTab('report')}>
                      Generate Report
                    </button>
                    <button type="button" className="soc-btn soc-btn--amber" style={{ flex: 1 }} onClick={() => setActiveTab('review')}>
                      Review Case
                    </button>
                  </div>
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

                {/* Holds & Release/Refund */}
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

        {/* TAB 2: AGENT (5-Agent Multi-Agent Analysis) */}
        {activeTab === 'agent' && (
          <>
            <div className="d2-box">
              <div className="d2-kv-row">
                <span className="soc-section-label" style={{ marginBottom: 0 }}>5-Agent Collaborative Investigation</span>
                <button type="button" className="soc-btn soc-btn--green" disabled={busy || !effectiveAccountId} onClick={handleRunAgent}>
                  {busy ? 'Investigating...' : 'Run 5-Agent Analysis'}
                </button>
              </div>
              <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-muted)' }}>
                Case: {effectiveCaseId || 'None'} &middot; Target: {effectiveBank}:{effectiveAccountId || '(select case)'}
              </div>
            </div>

            {agentOut && (
              <>
                <div className="d2-box">
                  <div className="d2-kv-row">
                    <span className="soc-section-label" style={{ marginBottom: 0 }}>Lead Decision &amp; Reasoning</span>
                    <span className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-green)' }}>
                      LLM={analysis.llm_mode || 'deterministic'}
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--soc-text)', lineHeight: 1.45 }}>
                    {analysis.decision_reasoning || 'No reasoning returned.'}
                  </div>
                  {analysis.recommended_human_action && (
                    <div className="soc-chip soc-chip--amber" style={{ alignSelf: 'flex-start' }}>
                      Next: {analysis.recommended_human_action}
                    </div>
                  )}
                </div>

                {multiAgents.length > 0 && (
                  <div className="d2-box">
                    <div className="soc-section-label" style={{ marginBottom: 0 }}>
                      Specialist Agent Findings ({multiAgents.length}/5)
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                      {multiAgents.map((ag, idx) => (
                        <div
                          key={ag.agent_name}
                          style={{
                            padding: '8px',
                            background: 'var(--soc-bg)',
                            border: '1px solid var(--soc-border)',
                            borderRadius: 'var(--soc-radius-sm)',
                            display: 'flex',
                            flexDirection: 'column',
                            gap: 4,
                          }}
                        >
                          <div className="d2-kv-row">
                            <span className="soc-mono" style={{ fontSize: 11, fontWeight: 700 }}>
                              {idx + 1}. {ag.agent_name}
                            </span>
                            <span className="soc-mono" style={{ fontSize: 10, color: ag.status === 'GAPS_NOTED' ? 'var(--soc-amber)' : 'var(--soc-green)' }}>
                              {ag.status} &middot; conf {(Number(ag.confidence || 0) * 100).toFixed(0)}%
                            </span>
                          </div>
                          <div style={{ fontSize: 11, color: 'var(--soc-text-muted)' }}>{ag.role}</div>
                          <div style={{ fontSize: 11.5, color: 'var(--soc-text)', lineHeight: 1.4 }}>{ag.summary}</div>
                          {(ag.key_evidence || []).length > 0 && (
                            <div className="soc-mono" style={{ fontSize: 10, color: 'var(--soc-text-secondary)' }}>
                              Evidence: {ag.key_evidence.join(' | ')}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {topoMatches.length > 0 && (
                  <div className="d2-box">
                    <div className="soc-section-label" style={{ marginBottom: 0 }}>FAISS Ring Topology Matches</div>
                    {topoMatches.map((tm) => (
                      <div key={tm.ring_id} className="d2-kv-row soc-mono" style={{ fontSize: 11 }}>
                        <span>{tm.label || tm.ring_id}</span>
                        <RiskGaugeBar score={tm.similarity} />
                      </div>
                    ))}
                  </div>
                )}

                {((analysis.cited_typologies || []).length > 0 || evGaps.length > 0) && (
                  <div className="d2-box">
                    <div className="soc-section-label" style={{ marginBottom: 0 }}>Matched Typologies &amp; Gaps</div>
                    {(analysis.cited_typologies || []).length > 0 && (
                      <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-amber)' }}>
                        Typologies: {analysis.cited_typologies.join(', ')}
                      </div>
                    )}
                    {evGaps.map((g) => (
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
              <div className="soc-section-label" style={{ marginBottom: 0 }}>Ask ADSL (Case &amp; Project Grounded Only)</div>
              <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
                Context: {effectiveCaseId || effectiveAccountId || bankScope}
              </div>
              <textarea
                rows={3}
                className="soc-input"
                value={chatQuestion}
                onChange={(e) => setChatQuestion(e.target.value)}
                placeholder="Ask why an account was flagged, transaction patterns, or similar cases..."
              />
              <button type="submit" className="soc-btn soc-btn--green" disabled={busy || !chatQuestion.trim()}>
                {busy ? 'Querying RAG...' : 'Ask Grounded Assistant'}
              </button>
            </form>

            {chatHistory.map((item, idx) => {
              const resAna = item.res?.analysis || item.res || {};
              const resEv = item.res?.evidence || {};
              const outOfScope = Boolean(item.res?.out_of_scope);
              const ansText = resAna.answer_to_question || resAna.decision_reasoning || 'No response generated.';
              const cited = resAna.cited_case_ids || [];
              const ragList = resEv.rag_matches || [];
              return (
                <div
                  key={idx}
                  className="d2-box"
                  style={outOfScope ? { borderColor: 'var(--soc-amber-border)' } : undefined}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <div style={{ fontWeight: 600, fontSize: 12, color: 'var(--soc-amber)' }}>Q: {item.q}</div>
                    {outOfScope && <ActionChip action="WATCH" label="OUT OF SCOPE" />}
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--soc-text)', lineHeight: 1.45 }}>{ansText}</div>
                  {cited.length > 0 && (
                    <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-green)' }}>
                      Citations: {cited.join(', ')}
                    </div>
                  )}
                  {ragList.slice(0, 3).map((m) => (
                    <div key={m.doc_id} className="d2-kv-row soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)' }}>
                      <span>{m.doc_id} ({m.source_type})</span>
                      <span>sim={(Number(m.similarity || 0) * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              );
            })}
          </>
        )}

        {/* TAB 4: REPORT (Generate + Generated Reports List w/ Masked Keys & 15s Password Reveal + Preview + Share) */}
        {activeTab === 'report' && (
          <>
            <div className="d2-box">
              <div className="soc-section-label" style={{ marginBottom: 0 }}>Sealed Forensic Dossier (Ed25519 + Random Access Key)</div>
              <div className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
                Selected Case: {effectiveCaseId || '(Select a case under Cases tab)'}
              </div>
              <button type="button" className="soc-btn soc-btn--green" disabled={busy || !effectiveCaseId} onClick={handleGenerateReport}>
                Generate, Sign &amp; Seal Report
              </button>
              <div style={{ fontSize: 11, color: 'var(--soc-text-muted)' }}>
                Each report receives a cryptographically random 16-character access key (stored masked). Password re-entry reveals it for 15 seconds.
              </div>
            </div>

            {viewedReport && viewedReport.html_dossier && (
              <div className="d2-box" style={{ borderColor: 'var(--soc-green-border)' }}>
                <div className="d2-kv-row" style={{ flexWrap: 'wrap', gap: 6 }}>
                  <span className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-green)' }}>
                    Unlocked {viewedReport.report_id} &middot; Ed25519 Verified ({viewedReport.short_hash})
                  </span>
                  <div style={{ display: 'flex', gap: 5 }}>
                    <button
                      type="button"
                      className="soc-btn"
                      onClick={() => {
                        const w = previewIframeRef.current?.contentWindow;
                        if (w) {
                          w.focus();
                          w.print();
                        }
                      }}
                    >
                      Print / PDF
                    </button>
                    <button type="button" className="soc-btn soc-btn--red" onClick={() => setViewedReport(null)}>
                      Close
                    </button>
                  </div>
                </div>
                {viewedReport.investigator_decision && (
                  <div style={{ padding: '8px 10px', background: 'var(--soc-bg)', border: '1px solid var(--soc-green-border)', borderRadius: 'var(--soc-radius-sm)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                    <div className="d2-kv-row soc-mono" style={{ fontSize: 11 }}>
                      <span style={{ color: 'var(--soc-green)', fontWeight: 700 }}>
                        INVESTIGATOR DECISION RETURNED: {viewedReport.investigator_decision.choice}
                      </span>
                      <span style={{ color: 'var(--soc-text-muted)' }}>{viewedReport.investigator_decision.reviewed_at}</span>
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--soc-text)' }}>{viewedReport.investigator_decision.reason}</div>
                    <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)' }}>
                      Reviewed by: {viewedReport.investigator_decision.reviewed_by} &middot; Sig: {viewedReport.investigator_decision.signature_ref}
                    </div>
                  </div>
                )}
                <iframe
                  ref={previewIframeRef}
                  title={`Ops Dossier Preview ${viewedReport.report_id}`}
                  srcDoc={viewedReport.html_dossier}
                  style={{
                    width: '100%',
                    height: 460,
                    border: '1px solid var(--soc-border-strong)',
                    borderRadius: 'var(--soc-radius-sm)',
                    background: '#ffffff',
                  }}
                />
              </div>
            )}

            <div className="d2-kv-row" style={{ padding: '0 2px' }}>
              <span className="soc-section-label" style={{ marginBottom: 0 }}>
                Generated Reports ({allReports.length})
              </span>
              <button type="button" className="soc-btn" onClick={loadBankReports}>
                Refresh List
              </button>
            </div>

            {allReports.length === 0 ? (
              <EmptyState title="No reports generated yet" detail="Select a case and click Generate, Sign & Seal above." />
            ) : (
              allReports.map((rep) => {
                const sigId = rep.signature?.signature_id || rep.signature_id;
                const revEntry = revealedKeys[rep.report_id];
                const secsLeft = revEntry ? Math.max(0, Math.ceil((revEntry.expiresAt - nowMs) / 1000)) : 0;
                const isRevealed = Boolean(revEntry && secsLeft > 0);
                const maskedDisplay = rep.access_key_masked || '••••-••••-••••-LOCK';
                const isCurrentCase = rep.case_id && effectiveCaseId && rep.case_id === effectiveCaseId;
                return (
                  <div
                    key={rep.report_id}
                    className="d2-box"
                    style={isCurrentCase ? { borderColor: 'var(--soc-green-border)' } : undefined}
                  >
                    <div className="d2-kv-row">
                      <span className="soc-mono" style={{ fontWeight: 600 }}>
                        {rep.report_id} {rep.case_id ? `(${rep.case_id})` : ''}
                      </span>
                      <ActionChip
                        action={rep.decision_returned || rep.status === 'INVESTIGATOR_SUBMITTED' || rep.shared_to_portal || rep.status === 'SHARED' ? 'SETTLED' : 'WATCH'}
                        label={rep.decision_returned || rep.status === 'INVESTIGATOR_SUBMITTED' ? 'DECISION RETURNED' : rep.status}
                      />
                    </div>
                    <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)', wordBreak: 'break-all' }}>
                      sig={sigId || 'UNSIGNED'} &middot; integrity={rep.short_hash || 'N/A'}
                    </div>

                    {/* Access Key Row: Masked by default (••••-••••-••••-XXXX), 15s Reveal with Admin Password */}
                    <div
                      style={{
                        padding: '6px 8px',
                        background: 'var(--soc-bg)',
                        border: `1px solid ${isRevealed ? 'var(--soc-amber-border)' : 'var(--soc-border)'}`,
                        borderRadius: 'var(--soc-radius-sm)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 6,
                      }}
                    >
                      <div className="d2-kv-row soc-mono" style={{ fontSize: 11.5 }}>
                        <span>
                          Key:{' '}
                          <strong style={{ color: isRevealed ? 'var(--soc-amber)' : 'var(--soc-text)' }}>
                            {isRevealed ? revEntry.key : maskedDisplay}
                          </strong>
                        </span>
                        <div style={{ display: 'flex', gap: 5, alignItems: 'center' }}>
                          {isRevealed ? (
                            <>
                              <span style={{ fontSize: 10.5, color: 'var(--soc-amber)' }}>{secsLeft}s</span>
                              <button
                                type="button"
                                className="soc-btn"
                                onClick={() => setViewKeys((p) => ({ ...p, [rep.report_id]: revEntry.key }))}
                              >
                                Use
                              </button>
                              <button
                                type="button"
                                className="soc-btn soc-btn--amber"
                                onClick={() => navigator.clipboard?.writeText(revEntry.key)}
                              >
                                Copy
                              </button>
                              <button
                                type="button"
                                className="soc-btn"
                                onClick={() =>
                                  setRevealedKeys((prev) => {
                                    const n = { ...prev };
                                    delete n[rep.report_id];
                                    return n;
                                  })
                                }
                              >
                                Hide
                              </button>
                            </>
                          ) : (
                            <button
                              type="button"
                              className="soc-btn soc-btn--amber"
                              onClick={() => {
                                setRevealPromptId(revealPromptId === rep.report_id ? null : rep.report_id);
                                setRevealPassword('');
                                setRevealErr(null);
                              }}
                            >
                              Reveal
                            </button>
                          )}
                        </div>
                      </div>

                      {revealPromptId === rep.report_id && !isRevealed && (
                        <>
                          <form onSubmit={(e) => handleConfirmRevealKey(e, rep.report_id)} style={{ display: 'flex', gap: 6 }}>
                            <input
                              type="password"
                              className="soc-input soc-input--mono"
                              placeholder="Re-enter Bank Admin password..."
                              value={revealPassword}
                              onChange={(e) => setRevealPassword(e.target.value)}
                              required
                            />
                            <button type="submit" className="soc-btn soc-btn--green" disabled={busy || !revealPassword}>
                              Confirm (15s)
                            </button>
                          </form>
                          {revealErr && (
                            <div style={{ fontSize: 11, color: 'var(--soc-red)', fontFamily: 'var(--soc-font-mono)' }}>
                              {revealErr}
                            </div>
                          )}
                        </>
                      )}
                    </div>

                    <div style={{ display: 'flex', gap: 6 }}>
                      <input
                        type="text"
                        className="soc-input soc-input--mono"
                        placeholder="Enter access key (XXXX-XXXX-XXXX-XXXX) to view..."
                        value={viewKeys[rep.report_id] || ''}
                        onChange={(e) => setViewKeys((p) => ({ ...p, [rep.report_id]: e.target.value }))}
                      />
                      <button
                        type="button"
                        className="soc-btn soc-btn--green"
                        disabled={busy || !(viewKeys[rep.report_id] || '').trim()}
                        onClick={() => handleVerifyAndViewReport(rep.report_id)}
                      >
                        View
                      </button>
                    </div>
                    <button
                      type="button"
                      className="soc-btn soc-btn--amber"
                      disabled={busy || !sigId}
                      onClick={() => handleShareToPortal(rep.report_id)}
                    >
                      {rep.shared_to_portal || rep.status === 'SHARED' || rep.status === 'INVESTIGATOR_SUBMITTED'
                        ? 'Re-Share to Evidence Portal'
                        : 'Share to Evidence Portal'}
                    </button>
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
                Analyst Review &amp; Learning Feedback ({bankScope})
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                <label className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
                  Select Case ID to Review
                </label>
                <select
                  className="soc-select soc-mono"
                  value={reviewCaseId}
                  onChange={(e) => {
                    const nextCid = e.target.value;
                    setReviewCaseId(nextCid);
                    const matched = reviewableCases.find((c) => c.case_id === nextCid);
                    if (matched) selectCaseObj(matched);
                  }}
                >
                  <option value="">-- Choose a case --</option>
                  {reviewableCases.map((c) => (
                    <option key={c.case_id} value={c.case_id}>
                      {c.case_id} · {c.policy_action} · {c.status} · INR {Number(c.impact_amount || 0).toLocaleString()}
                    </option>
                  ))}
                </select>
              </div>

              {selectedReviewCase && (
                <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)', background: 'var(--soc-bg)', padding: '6px 8px', borderRadius: 'var(--soc-radius-sm)' }}>
                  {selectedReviewCase.case_id} &middot; Account: {selectedReviewCase.account_id || selectedReviewCase.primary_bank} &middot; Status: {selectedReviewCase.status}
                </div>
              )}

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
              <button type="submit" className="soc-btn soc-btn--green" disabled={busy || !reviewCaseId}>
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
                <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>No open cases in {bankScope} review queue.</div>
              ) : (
                reviewQueue.slice(0, 12).map((q) => (
                  <div
                    key={q.case_id}
                    onClick={() => {
                      setReviewCaseId(q.case_id);
                      selectCaseObj(q);
                    }}
                    style={{
                      padding: '6px 8px',
                      background: reviewCaseId === q.case_id ? 'var(--soc-surface-alt)' : 'transparent',
                      border: `1px solid ${reviewCaseId === q.case_id ? 'var(--soc-green)' : 'var(--soc-border)'}`,
                      borderRadius: 'var(--soc-radius-sm)',
                      cursor: 'pointer',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                    }}
                  >
                    <div className="soc-mono" style={{ fontSize: 11 }}>
                      <div>{q.case_id}</div>
                      <div style={{ color: 'var(--soc-text-muted)' }}>
                        {q.primary_bank} &middot; {q.status} &middot; INR {Number(q.impact_amount || 0).toLocaleString()}
                      </div>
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
