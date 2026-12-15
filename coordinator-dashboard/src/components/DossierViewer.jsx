import React, { useEffect, useState } from 'react';
import { ActionChip, BeliefBadge, EmptyState, ErrorBanner, LoadingState } from '@adsl/ui';
import { extractPortalError, portalApi } from '../api/portalApi.js';

export function DossierViewer({ role, bank, dossier, loading, error, onRefresh }) {
  const [verifyOverride, setVerifyOverride] = useState(null);
  const [busy, setBusy] = useState(false);
  const [actionErr, setActionErr] = useState(null);

  useEffect(() => {
    setVerifyOverride(null);
    setActionErr(null);
  }, [dossier?.case?.case_id]);

  const caseObj = dossier?.case;
  const reports = dossier?.reports || [];
  const primaryReport = reports[0] || null;
  const timeline = dossier?.timeline || [];
  const acct = dossier?.account_history || {};
  const reviews = dossier?.reviews || [];
  const requests = dossier?.evidence_requests || [];

  const sigCheck = verifyOverride || primaryReport?.signature_verification || null;
  const isSigValid = Boolean(sigCheck?.valid);

  const handleReVerify = async () => {
    if (!primaryReport) return;
    setBusy(true);
    setActionErr(null);
    try {
      const res = await portalApi.verifyReport(role, {
        report_id: primaryReport.report_id,
        case_id: caseObj.case_id,
      });
      setVerifyOverride(res);
    } catch (err) {
      setActionErr(extractPortalError(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="d3-col-center" aria-label="Read-only forensic evidence dossier">
      <div className="d3-pane-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>Forensic Dossier (Read-Only)</span>
          {caseObj && (
            <span className="soc-mono" style={{ fontSize: 11.5, color: 'var(--soc-text)' }}>
              {caseObj.case_id}
            </span>
          )}
        </div>
        {primaryReport && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <ActionChip
              action={isSigValid ? 'SETTLED' : primaryReport.signature_id ? 'LIEN' : 'WATCH'}
              label={
                isSigValid
                  ? 'SIGNATURE VERIFIED'
                  : primaryReport.signature_id
                    ? 'SIGNATURE INVALID'
                    : 'UNSIGNED DRAFT'
              }
            />
            {primaryReport.signature_id && (
              <button type="button" className="soc-btn" disabled={busy} onClick={handleReVerify}>
                Re-Verify Ed25519
              </button>
            )}
          </div>
        )}
      </div>

      <div className="d3-scroll">
        {error && <ErrorBanner error={error} onRetry={onRefresh} />}
        {actionErr && <ErrorBanner error={actionErr} onRetry={() => setActionErr(null)} />}

        {loading ? (
          <LoadingState message="Verifying Ed25519 dossier & assembling tokenized evidence..." />
        ) : !dossier || !caseObj ? (
          <EmptyState
            title="Select a case dossier on the left"
            detail="Review verified Ed25519 signatures, cross-bank fund-movement timelines, account histories, and bank-admin evidence."
          />
        ) : (
          <>
            {/* 1. Executive Summary + Signature Banner */}
            <div className="d3-box">
              <div className="d3-kv-row">
                <span className="soc-section-label" style={{ marginBottom: 0 }}>1. Case Summary &amp; Provenance</span>
                <div style={{ display: 'flex', gap: 6 }}>
                  <ActionChip action={caseObj.policy_action} />
                  <ActionChip action={caseObj.status === 'REVIEWED' ? 'SETTLED' : 'WATCH'} label={caseObj.status} />
                </div>
              </div>

              <BeliefBadge
                label={`${caseObj.primary_bank} Subject (${caseObj.subject_token})`}
                belief={caseObj.belief}
                confidence={caseObj.belief_confidence}
                role={caseObj.predicted_role}
              />

              <div className="d3-kv-grid soc-mono" style={{ color: 'var(--soc-text-secondary)' }}>
                <div>Conformal: <strong style={{ color: 'var(--soc-text)' }}>{caseObj.conformal_label}</strong></div>
                <div>Impact: <strong style={{ color: 'var(--soc-text)' }}>INR {Number(caseObj.impact_amount || 0).toLocaleString()}</strong></div>
                <div>Trigger Tx: <strong style={{ color: 'var(--soc-text)' }}>{caseObj.trigger_transaction_id || 'N/A'}</strong></div>
                <div>Evidence Cnt: <strong style={{ color: 'var(--soc-text)' }}>{caseObj.evidence_count}</strong></div>
              </div>

              {primaryReport && (
                <div
                  style={{
                    padding: '8px 10px',
                    background: 'var(--soc-bg)',
                    border: `1px solid ${isSigValid ? 'var(--soc-green-border)' : 'var(--soc-amber-border)'}`,
                    borderRadius: 'var(--soc-radius-sm)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 4,
                  }}
                >
                  <div className="d3-kv-row soc-mono" style={{ fontSize: 11 }}>
                    <span>
                      Report {primaryReport.report_id} ({primaryReport.shared_to_portal ? `Shared by ${primaryReport.shared_by || 'OPS'}` : primaryReport.status})
                    </span>
                    <ActionChip
                      action={isSigValid ? 'SETTLED' : 'WATCH'}
                      label={isSigValid ? 'SIGNATURE VERIFIED' : 'UNVERIFIED'}
                    />
                  </div>
                  <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)', wordBreak: 'break-all' }}>
                    key={primaryReport.signing_key_id || sigCheck?.key_id || 'N/A'} &middot; payload_sha256={primaryReport.payload_sha256?.slice(0, 24) || 'N/A'}...
                    {primaryReport.model_version_hashes?.composite_sha256 && (
                      <> &middot; models_sha256={primaryReport.model_version_hashes.composite_sha256.slice(0, 16)}...</>
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* 2. Fund-Movement Timeline */}
            <div className="d3-box">
              <div className="soc-section-label" style={{ marginBottom: 0 }}>
                2. Fund-Movement Timeline ({timeline.length} tokenized hops)
              </div>
              {timeline.length === 0 ? (
                <div style={{ fontSize: 12, color: 'var(--soc-text-muted)' }}>No cross-bank or shadow hops recorded yet.</div>
              ) : (
                <div style={{ overflowX: 'auto' }}>
                  <table className="soc-table">
                    <thead>
                      <tr>
                        <th>Tx ID</th>
                        <th>Route</th>
                        <th>Tokens</th>
                        <th>Amount</th>
                        <th>State</th>
                      </tr>
                    </thead>
                    <tbody>
                      {timeline.map((t, idx) => (
                        <tr key={`${t.transaction_id}-${idx}`}>
                          <td className="soc-mono" style={{ fontSize: 11 }}>
                            <div>{t.transaction_id}</div>
                            <div style={{ fontSize: 10, color: 'var(--soc-text-muted)' }}>{String(t.timestamp || '').slice(0, 19)}</div>
                          </td>
                          <td className="soc-mono">{t.source_bank} &rarr; {t.destination_bank}</td>
                          <td className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)' }}>
                            {t.sender_token?.slice(0, 10)} &rarr; {t.receiver_token?.slice(0, 10)}
                          </td>
                          <td className="soc-mono">INR {Number(t.amount || 0).toLocaleString()}</td>
                          <td>
                            <ActionChip
                              action={t.is_shadow ? 'HONEYPOT' : t.lifecycle_state}
                              label={t.is_shadow ? 'SHADOW HOP' : t.lifecycle_state}
                            />
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* 3. Account History, Holds & Reviews */}
            <div className="d3-box">
              <div className="soc-section-label" style={{ marginBottom: 0 }}>
                3. Account History &amp; Safety Actions ({acct.bank || caseObj.primary_bank})
              </div>
              {acct.profile && Object.keys(acct.profile).length > 0 ? (
                <div className="d3-kv-grid soc-mono" style={{ color: 'var(--soc-text-secondary)' }}>
                  <div>Persona: <strong style={{ color: 'var(--soc-text)' }}>{acct.profile.persona}</strong></div>
                  <div>KYC: <strong style={{ color: 'var(--soc-text)' }}>{acct.profile.kyc_tier}</strong></div>
                  <div>Avail: <strong style={{ color: 'var(--soc-text)' }}>INR {Number(acct.profile.current_balance || 0).toLocaleString()}</strong></div>
                  <div>Held: <strong style={{ color: 'var(--soc-amber)' }}>INR {Number(acct.profile.held_balance || 0).toLocaleString()}</strong></div>
                  <div>Total/24h Tx: <strong style={{ color: 'var(--soc-text)' }}>{acct.profile.tx_count_total}/{acct.profile.tx_count_24h}</strong></div>
                  <div>Fan In/Out: <strong style={{ color: 'var(--soc-text)' }}>{acct.profile.fan_in_unique}/{acct.profile.fan_out_unique}</strong></div>
                </div>
              ) : (
                <div style={{ fontSize: 11.5, color: 'var(--soc-text-muted)' }}>Bank baseline stats unavailable.</div>
              )}

              {(acct.holds || []).length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 5, marginTop: 4 }}>
                  <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--soc-text-secondary)' }}>Recorded Holds</div>
                  {acct.holds.map((h) => (
                    <div key={h.hold_id} className="d3-kv-row soc-mono" style={{ fontSize: 11 }}>
                      <span>{h.hold_id} ({h.hold_type}) &middot; INR {Number(h.amount || 0).toLocaleString()}</span>
                      <ActionChip action={h.status} />
                    </div>
                  ))}
                </div>
              )}

              {reviews.length > 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 5, marginTop: 4 }}>
                  <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--soc-text-secondary)' }}>Human Review History</div>
                  {reviews.map((rv) => (
                    <div key={rv.review_id} className="d3-kv-row soc-mono" style={{ fontSize: 11 }}>
                      <span>{rv.analyst_id}: {rv.notes || '(no comment)'}</span>
                      <ActionChip action={rv.decision === 'GENUINE' ? 'ALLOW' : rv.decision === 'FRAUD' ? 'LIEN' : 'WATCH'} label={rv.decision} />
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* 4. Fulfilled Signed Evidence Bundles */}
            <div className="d3-box">
              <div className="soc-section-label" style={{ marginBottom: 0 }}>
                4. Verified Bank-Admin Evidence Bundles ({requests.filter((r) => r.status === 'FULFILLED').length})
              </div>
              {requests.filter((r) => r.bundle_signature_id).length === 0 ? (
                <div style={{ fontSize: 12, color: 'var(--soc-text-muted)' }}>
                  No signed bank-admin evidence bundles received yet. Use the right panel to request additional evidence.
                </div>
              ) : (
                requests
                  .filter((r) => r.bundle_signature_id)
                  .map((r) => {
                    const bValid = Boolean(r.bundle_verification?.valid);
                    return (
                      <div
                        key={r.request_id}
                        style={{
                          padding: '8px 10px',
                          background: 'var(--soc-bg)',
                          border: `1px solid ${bValid ? 'var(--soc-green-border)' : 'var(--soc-red-border)'}`,
                          borderRadius: 'var(--soc-radius-sm)',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: 5,
                        }}
                      >
                        <div className="d3-kv-row soc-mono" style={{ fontSize: 11 }}>
                          <span>{r.request_id} ({r.target_bank})</span>
                          <ActionChip action={bValid ? 'SETTLED' : 'LIEN'} label={bValid ? 'SIGNATURE VERIFIED' : 'SIG MISMATCH'} />
                        </div>
                        <div style={{ fontSize: 12, color: 'var(--soc-text)' }}>{r.answer_notes}</div>
                        <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
                          sig={r.bundle_signature_id} &middot; answered_by={r.answered_by}
                        </div>
                      </div>
                    );
                  })
              )}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
