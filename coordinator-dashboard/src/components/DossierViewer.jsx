import React, { useEffect, useRef, useState } from 'react';
import { ActionChip, EmptyState, ErrorBanner, LoadingState } from '@adsl/ui';
import { extractPortalError, portalApi } from '../api/portalApi.js';

const DECISION_OPTIONS = [
  { id: 'CONFIRMED_MULE', label: 'Confirmed mule activity', tone: 'red' },
  { id: 'GENUINE_RELEASE', label: 'Genuine customer, release funds', tone: 'green' },
  { id: 'NEEDS_MORE_EVIDENCE', label: 'Need more evidence', tone: 'amber' },
];

export function DossierViewer({ role, dossier, loading, error, onRefresh }) {
  const [hashInput, setHashInput] = useState('');
  const [selectedReportId, setSelectedReportId] = useState('');
  const [unlockedMap, setUnlockedMap] = useState({});
  const [busy, setBusy] = useState(false);
  const [actionErr, setActionErr] = useState(null);
  const [actionMsg, setActionMsg] = useState(null);
  const iframeRef = useRef(null);

  // Editable Investigator Decision state (filled & submitted back to Ops Admin)
  const [decChoice, setDecChoice] = useState('NEEDS_MORE_EVIDENCE');
  const [decReason, setDecReason] = useState('');
  const [decReviewedBy, setDecReviewedBy] = useState('INVESTIGATOR_01');
  const [decSigRef, setDecSigRef] = useState('INVESTIGATOR_01');

  const reports = dossier?.reports || [];

  useEffect(() => {
    setHashInput('');
    setActionErr(null);
    setActionMsg(null);
    setSelectedReportId(reports[0]?.report_id || '');
  }, [dossier?.case?.case_id, reports[0]?.report_id]);

  const caseObj = dossier?.case;
  const primaryReport = reports.find((r) => r.report_id === selectedReportId) || reports[0] || null;
  const requests = dossier?.evidence_requests || [];
  const unlocked = primaryReport ? unlockedMap[primaryReport.report_id] : null;
  const isSigValid = Boolean(unlocked?.signature_verification?.valid);

  // Populate editable decision fields from existing returned decision if unlocked
  useEffect(() => {
    const existing = unlocked?.investigator_decision;
    if (existing) {
      if (existing.choice) setDecChoice(existing.choice);
      setDecReason(existing.reason || '');
      if (existing.reviewed_by) setDecReviewedBy(existing.reviewed_by);
      if (existing.signature_ref) setDecSigRef(existing.signature_ref);
    } else {
      setDecReason('');
    }
  }, [unlocked?.report_id, unlocked?.investigator_decision]);

  const handleVerifyUnlock = async (e) => {
    e.preventDefault();
    const cleaned = hashInput.replace(/\s+/g, '');
    if (!primaryReport || !cleaned) return;
    setBusy(true);
    setActionErr(null);
    setActionMsg(null);
    try {
      const res = await portalApi.verifyUnlockReport(role, primaryReport.report_id, cleaned);
      setUnlockedMap((prev) => ({
        ...prev,
        [primaryReport.report_id]: { ...res, hashcode: cleaned },
      }));
    } catch (err) {
      setActionErr(extractPortalError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSubmitDecision = async (e) => {
    e.preventDefault();
    if (!primaryReport || !unlocked?.hashcode) return;
    if (!decReason.trim()) {
      setActionErr('Enter the decision rationale before submitting back to Ops Admin.');
      return;
    }
    setBusy(true);
    setActionErr(null);
    setActionMsg(null);
    try {
      const res = await portalApi.submitDecision(role, primaryReport.report_id, {
        hashcode: unlocked.hashcode,
        choice: decChoice,
        reason: decReason.trim(),
        reviewed_by: decReviewedBy.trim() || 'INVESTIGATOR_01',
        signature_ref: decSigRef.trim() || decReviewedBy.trim() || 'INVESTIGATOR_01',
      });
      setUnlockedMap((prev) => ({
        ...prev,
        [primaryReport.report_id]: {
          ...prev[primaryReport.report_id],
          ...res,
          hashcode: unlocked.hashcode,
        },
      }));
      setActionMsg(
        `Decision submitted & re-sealed on ${primaryReport.report_id}. Ops Bank Admin can now view your updated dossier using the same key.`
      );
      onRefresh?.();
    } catch (err) {
      setActionErr(extractPortalError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleLock = () => {
    if (!primaryReport) return;
    setUnlockedMap((prev) => {
      const next = { ...prev };
      delete next[primaryReport.report_id];
      return next;
    });
    setHashInput('');
    setActionMsg(null);
  };

  const handlePrint = () => {
    const win = iframeRef.current?.contentWindow;
    if (win) {
      win.focus();
      win.print();
    }
  };

  const handleDownloadPdf = async () => {
    if (!primaryReport || !unlocked?.hashcode) return;
    setBusy(true);
    setActionErr(null);
    try {
      const blob = await portalApi.downloadUnlockedPdf(role, primaryReport.report_id, unlocked.hashcode);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${caseObj?.case_id || 'case'}_${primaryReport.report_id}.pdf`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setActionErr(extractPortalError(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="d3-col-center" aria-label="Shared forensic evidence dossier">
      <div className="d3-pane-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>Case Dossier</span>
          {caseObj && (
            <span className="soc-mono" style={{ fontSize: 12, fontWeight: 700, color: 'var(--soc-text)' }}>
              {caseObj.case_id}
            </span>
          )}
        </div>
        {primaryReport && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            {reports.length > 1 && (
              <select
                className="soc-select soc-mono"
                style={{ width: 'auto', fontSize: 11, padding: '3px 8px' }}
                value={primaryReport.report_id}
                onChange={(e) => {
                  setSelectedReportId(e.target.value);
                  setHashInput('');
                  setActionErr(null);
                  setActionMsg(null);
                }}
              >
                {reports.map((rep) => (
                  <option key={rep.report_id} value={rep.report_id}>
                    {rep.report_id} ({rep.status})
                  </option>
                ))}
              </select>
            )}
            <ActionChip
              action={isSigValid ? 'SETTLED' : 'LIEN'}
              label={isSigValid ? 'SIGNATURE VERIFIED' : 'LOCKED · KEY REQUIRED'}
            />
            {unlocked && (
              <>
                <button type="button" className="soc-btn" onClick={handlePrint}>
                  Print / Save PDF
                </button>
                <button type="button" className="soc-btn soc-btn--green" disabled={busy} onClick={handleDownloadPdf}>
                  Download PDF
                </button>
                <button type="button" className="soc-btn soc-btn--red" onClick={handleLock}>
                  Lock
                </button>
              </>
            )}
          </div>
        )}
      </div>

      <div className="d3-scroll">
        {error && <ErrorBanner error={error} onRetry={onRefresh} />}
        {actionErr && <ErrorBanner error={actionErr} onRetry={() => setActionErr(null)} />}
        {actionMsg && (
          <div className="soc-chip soc-chip--green" style={{ padding: '8px 10px' }}>
            {actionMsg}
          </div>
        )}

        {loading ? (
          <LoadingState message="Loading encrypted dossier metadata..." />
        ) : !dossier || !caseObj ? (
          <EmptyState
            title="Select a shared case on the left"
            detail="Click any shared case to enter its SHA-256 verification hashcode and view or complete the dossier decision."
          />
        ) : !primaryReport ? (
          <EmptyState
            title="No signed report published for this case yet"
            detail="A Bank Admin must generate, sign, and share a sealed dossier from the ADSL Ops Console."
          />
        ) : !unlocked ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <form
              className="d3-box"
              onSubmit={handleVerifyUnlock}
              style={{ borderColor: 'var(--soc-amber-border)' }}
            >
              <div className="d3-kv-row">
                <span className="soc-section-label" style={{ marginBottom: 0, color: 'var(--soc-amber)' }}>
                  Enter Key to Verify &amp; View Report
                </span>
                <span className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-muted)' }}>
                  {primaryReport.report_id} &middot; {primaryReport.shared_to_portal ? `Shared by ${primaryReport.shared_by || 'Bank Admin'}` : primaryReport.status}
                </span>
              </div>

              <div style={{ fontSize: 12.5, color: 'var(--soc-text-secondary)', lineHeight: 1.5 }}>
                Enter the 64-character SHA-256 verification hashcode conveyed by Bank Admin to decrypt, verify Ed25519 authenticity, and view or submit the investigation decision.
              </div>

              <div style={{ display: 'flex', gap: 8 }}>
                <input
                  type="text"
                  className="soc-input soc-input--mono"
                  placeholder="Paste verification hashcode key..."
                  value={hashInput}
                  onChange={(e) => setHashInput(e.target.value)}
                  required
                />
                <button type="submit" className="soc-btn soc-btn--green" disabled={busy || !hashInput.trim()}>
                  {busy ? 'Verifying...' : 'Verify & Open Report'}
                </button>
              </div>
            </form>

            {requests.filter((r) => r.bundle_signature_id).length > 0 && (
              <div className="d3-box">
                <div className="soc-section-label" style={{ marginBottom: 0 }}>
                  Supplemental Bank-Admin Evidence Bundles ({requests.filter((r) => r.bundle_signature_id).length})
                </div>
                {requests
                  .filter((r) => r.bundle_signature_id)
                  .map((r) => {
                    const bValid = Boolean(r.bundle_verification?.valid);
                    return (
                      <div key={r.request_id} style={{ padding: '8px 10px', background: 'var(--soc-bg)', border: `1px solid ${bValid ? 'var(--soc-green-border)' : 'var(--soc-red-border)'}`, borderRadius: 'var(--soc-radius-sm)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                        <div className="d3-kv-row soc-mono" style={{ fontSize: 11 }}>
                          <span>{r.request_id} ({r.target_bank})</span>
                          <ActionChip action={bValid ? 'SETTLED' : 'LIEN'} label={bValid ? 'BUNDLE VERIFIED' : 'SIG MISMATCH'} />
                        </div>
                        <div style={{ fontSize: 12, color: 'var(--soc-text)' }}>{r.answer_notes}</div>
                      </div>
                    );
                  })}
              </div>
            )}
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div
              className="soc-mono"
              style={{
                padding: '7px 11px',
                background: 'var(--soc-surface-alt)',
                border: '1px solid var(--soc-green-border)',
                borderRadius: 'var(--soc-radius-sm)',
                fontSize: 11,
                color: 'var(--soc-green)',
                display: 'flex',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: 6,
              }}
            >
              <span>Ed25519 Signature Verified &middot; {primaryReport.report_id}</span>
              <span>Hash {unlocked.short_hash}</span>
            </div>

            {unlocked.html_dossier ? (
              <iframe
                ref={iframeRef}
                title={`ADSL Case Dossier ${caseObj.case_id}`}
                srcDoc={unlocked.html_dossier}
                style={{
                  width: '100%',
                  height: '62vh',
                  border: '1px solid var(--soc-border-strong)',
                  borderRadius: 'var(--soc-radius-sm)',
                  background: '#ffffff',
                }}
              />
            ) : (
              <EmptyState title="Report decrypted" detail="No HTML layout present on this legacy report; download PDF above." />
            )}

            {/* Editable Investigator Decision Box submitted back to Ops Admin under the same key */}
            <form
              className="d3-box"
              onSubmit={handleSubmitDecision}
              style={{ borderColor: unlocked.investigator_decision ? 'var(--soc-green-border)' : 'var(--soc-amber-border)' }}
            >
              <div className="d3-kv-row">
                <span className="soc-section-label" style={{ marginBottom: 0 }}>
                  Investigator Decision Box (Submit Back to Ops Admin)
                </span>
                {unlocked.investigator_decision && (
                  <ActionChip action="SETTLED" label="SUBMITTED TO OPS" />
                )}
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 6 }}>
                {DECISION_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`soc-btn ${decChoice === opt.id ? `soc-btn--${opt.tone}` : ''}`}
                    onClick={() => setDecChoice(opt.id)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              <textarea
                rows={2}
                className="soc-input"
                placeholder="Enter investigation decision reason and supporting findings..."
                value={decReason}
                onChange={(e) => setDecReason(e.target.value)}
                required
              />

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                <input
                  type="text"
                  className="soc-input soc-input--mono"
                  placeholder="Reviewed by (e.g. INVESTIGATOR_01)"
                  value={decReviewedBy}
                  onChange={(e) => setDecReviewedBy(e.target.value)}
                />
                <input
                  type="text"
                  className="soc-input soc-input--mono"
                  placeholder="Signature / Ref"
                  value={decSigRef}
                  onChange={(e) => setDecSigRef(e.target.value)}
                />
              </div>

              <button type="submit" className="soc-btn soc-btn--green" disabled={busy || !decReason.trim()}>
                {busy
                  ? 'Sealing & Submitting...'
                  : unlocked.investigator_decision
                    ? 'Update & Re-Submit Decision to Ops Admin'
                    : 'Submit Investigator Decision to Ops Admin'}
              </button>
            </form>
          </div>
        )}
      </div>
    </section>
  );
}
