import React, { useState } from 'react';
import { ActionChip, EmptyState, ErrorBanner } from '@adsl/ui';
import { extractPortalError, portalApi } from '../api/portalApi.js';

const EVIDENCE_TYPES = [
  'ACCOUNT_HISTORY_AND_HOLDS',
  'DEVICE_AND_IP_PROVENANCE',
  'BENEFICIARY_KYC_SUMMARY',
  'SOURCE_OF_FUNDS_VERIFICATION',
];

export function EvidenceRequestPanel({ role, adminBank, selectedCase, requests = [], onChanged }) {
  const [targetBank, setTargetBank] = useState(selectedCase?.primary_bank || 'SBI');
  const [evidenceType, setEvidenceType] = useState(EVIDENCE_TYPES[0]);
  const [questionNotes, setQuestionNotes] = useState('');
  const [answerNotesById, setAnswerNotesById] = useState({});
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [msg, setMsg] = useState(null);

  const effBank = selectedCase?.primary_bank || targetBank;
  const isInvestigator = role === 'investigator';
  const isBankAdmin = role === 'bank-admin';

  const handleAsk = async (e) => {
    e.preventDefault();
    if (!selectedCase?.case_id) {
      setErr('Select a case first to ask for additional evidence.');
      return;
    }
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const res = await portalApi.createEvidenceRequest(role, adminBank, {
        case_id: selectedCase.case_id,
        target_bank: effBank,
        target_token: selectedCase.subject_token,
        evidence_type: evidenceType,
        question_notes: questionNotes || `Requesting ${evidenceType} verification for ${selectedCase.case_id}`,
      });
      setMsg(`Submitted ${res.request_id} to ${res.target_bank} bank-admin.`);
      setQuestionNotes('');
      onChanged?.();
    } catch (error) {
      setErr(extractPortalError(error));
    } finally {
      setBusy(false);
    }
  };

  const handleAnswer = async (reqItem) => {
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const notes = answerNotesById[reqItem.request_id] || `Bank-admin verified and attached signed evidence bundle for ${reqItem.request_id}.`;
      const res = await portalApi.answerEvidenceRequest(role, adminBank, reqItem.request_id, {
        answer_notes: notes,
        status: 'FULFILLED',
      });
      setMsg(`Fulfilled ${res.request_id} & signed ${res.signature?.signature_id}`);
      onChanged?.();
    } catch (error) {
      setErr(extractPortalError(error));
    } finally {
      setBusy(false);
    }
  };

  return (
    <aside className="d3-col-right" aria-label="Evidence request workflow panel">
      <div className="d3-pane-header">
        <span className="soc-section-label" style={{ marginBottom: 0 }}>Evidence Requests</span>
        <span className="soc-mono" style={{ fontSize: 10.5, color: isInvestigator ? 'var(--soc-green)' : 'var(--soc-amber)' }}>
          {isInvestigator ? 'READ-ONLY INVESTIGATOR' : `${role.toUpperCase()}`}
        </span>
      </div>

      <div className="d3-scroll">
        {err && <ErrorBanner error={err} onRetry={() => setErr(null)} />}
        {msg && <div className="soc-chip soc-chip--green" style={{ padding: '7px 10px' }}>{msg}</div>}

        {/* Ask Bank-Admin Form (Investigator workflow) */}
        <form className="d3-box" onSubmit={handleAsk}>
          <div className="d3-kv-row">
            <span className="soc-section-label" style={{ marginBottom: 0 }}>Ask Bank-Admin for Evidence</span>
            {!isInvestigator && (
              <span className="soc-mono" style={{ fontSize: 10, color: 'var(--soc-amber)' }}>
                Requires investigator
              </span>
            )}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '92px 1fr', gap: 6 }}>
            <select
              className="soc-select"
              value={effBank}
              onChange={(e) => setTargetBank(e.target.value)}
            >
              <option value="SBI">SBI</option>
              <option value="AXIS">AXIS</option>
              <option value="IOB">IOB</option>
            </select>
            <select
              className="soc-select"
              value={evidenceType}
              onChange={(e) => setEvidenceType(e.target.value)}
            >
              {EVIDENCE_TYPES.map((t) => (
                <option key={t} value={t}>{t}</option>
              ))}
            </select>
          </div>

          <textarea
            rows={2}
            className="soc-input"
            value={questionNotes}
            onChange={(e) => setQuestionNotes(e.target.value)}
            placeholder="What specific evidence is needed from the bank-admin?"
          />

          <button type="submit" className="soc-btn soc-btn--green" disabled={busy || !selectedCase}>
            {busy ? 'Sending Request...' : `Request Evidence from ${effBank}`}
          </button>
        </form>

        {/* Requests Status Feed */}
        <div className="d3-box">
          <div className="soc-section-label" style={{ marginBottom: 0 }}>
            Request Status ({requests.length})
          </div>

          {requests.length === 0 ? (
            <EmptyState
              title="No evidence requests for this case"
              detail="As an investigator, ask the target bank-admin above to supply signed bank-local records."
            />
          ) : (
            requests.map((r) => {
              const toneAction = r.status === 'FULFILLED' ? 'SETTLED' : r.status === 'REJECTED' ? 'LIEN' : 'WATCH';
              const canAnswer = isBankAdmin && r.status === 'PENDING';
              return (
                <div
                  key={r.request_id}
                  style={{
                    padding: '8px 10px',
                    background: 'var(--soc-bg)',
                    border: '1px solid var(--soc-border)',
                    borderRadius: 'var(--soc-radius-sm)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 6,
                  }}
                >
                  <div className="d3-kv-row">
                    <span className="soc-mono" style={{ fontWeight: 600, fontSize: 11 }}>{r.request_id} &middot; {r.target_bank}</span>
                    <ActionChip action={toneAction} label={r.status} />
                  </div>
                  <div className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)' }}>
                    {r.evidence_type} &middot; by {r.requested_by}
                  </div>
                  <div style={{ fontSize: 11.5, color: 'var(--soc-text)' }}>Q: {r.question_notes}</div>

                  {r.status === 'FULFILLED' && (
                    <div style={{ fontSize: 11.5, color: 'var(--soc-green)' }}>
                      A ({r.answered_by}): {r.answer_notes}
                    </div>
                  )}

                  {canAnswer && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 5, marginTop: 4 }}>
                      <input
                        className="soc-input"
                        placeholder={`Bank-admin (${adminBank}) answer note...`}
                        value={answerNotesById[r.request_id] || ''}
                        onChange={(e) => setAnswerNotesById((prev) => ({ ...prev, [r.request_id]: e.target.value }))}
                      />
                      <button
                        type="button"
                        className="soc-btn soc-btn--amber"
                        disabled={busy}
                        onClick={() => handleAnswer(r)}
                      >
                        Answer &amp; Sign Bundle ({adminBank})
                      </button>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>
    </aside>
  );
}
