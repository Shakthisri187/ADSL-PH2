import React, { useMemo, useState } from 'react';
import { ActionChip, EmptyState, ErrorBanner, LoadingState, RiskGaugeBar } from '@adsl/ui';

export function PortalCaseList({
  cases = [],
  loading,
  error,
  selectedCaseId,
  sharedOnly,
  onToggleSharedOnly,
  onSelectCase,
  onRetry,
}) {
  const [bankFilter, setBankFilter] = useState('ALL');
  const [search, setSearch] = useState('');

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return cases.filter((c) => {
      if (sharedOnly && !c.shared_to_portal) return false;
      if (bankFilter !== 'ALL' && c.primary_bank !== bankFilter) return false;
      if (q && !c.case_id.toLowerCase().includes(q) && !String(c.subject_token || '').toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [cases, sharedOnly, bankFilter, search]);

  return (
    <aside className="d3-col-left" aria-label="Investigation case list">
      <div className="d3-pane-header">
        <span className="soc-section-label" style={{ marginBottom: 0 }}>
          Cases ({filtered.length})
        </span>
        <button
          type="button"
          className={`soc-btn ${sharedOnly ? 'soc-btn--green' : ''}`}
          onClick={() => onToggleSharedOnly?.(!sharedOnly)}
          style={{ padding: '4px 8px', fontSize: 11 }}
        >
          {sharedOnly ? 'Shared Only' : 'All Cases'}
        </button>
      </div>

      <div style={{ padding: '8px 10px', borderBottom: '1px solid var(--soc-border)', display: 'flex', gap: 6 }}>
        <input
          className="soc-input soc-input--mono"
          placeholder="Filter case ID / token..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
        <select
          className="soc-select"
          style={{ width: 88 }}
          value={bankFilter}
          onChange={(e) => setBankFilter(e.target.value)}
        >
          <option value="ALL">ALL</option>
          <option value="SBI">SBI</option>
          <option value="AXIS">AXIS</option>
          <option value="IOB">IOB</option>
        </select>
      </div>

      <div className="d3-scroll" style={{ padding: '10px' }}>
        {error && <ErrorBanner error={error} onRetry={onRetry} />}
        {loading && cases.length === 0 ? (
          <LoadingState message="Loading portal cases..." />
        ) : filtered.length === 0 ? (
          <EmptyState
            title="No portal cases found"
            detail={sharedOnly ? 'Toggle All Cases or share a signed dossier from the Ops Console.' : 'No cases recorded yet.'}
          />
        ) : (
          filtered.map((c) => {
            const active = c.case_id === selectedCaseId;
            return (
              <div
                key={c.case_id}
                className={`d3-case-item ${active ? 'd3-case-item--active' : ''}`}
                onClick={() => onSelectCase?.(c.case_id)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => e.key === 'Enter' && onSelectCase?.(c.case_id)}
              >
                <div className="d3-kv-row">
                  <span className="soc-mono" style={{ fontWeight: 600, fontSize: 11.5 }}>{c.case_id}</span>
                  <ActionChip
                    action={c.shared_to_portal ? 'SETTLED' : c.policy_action || 'WATCH'}
                    label={c.shared_to_portal ? 'SHARED' : c.status}
                  />
                </div>
                <div className="d3-kv-row soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-secondary)' }}>
                  <span>{c.primary_bank} &middot; {c.subject_token?.slice(0, 12)}</span>
                  <span style={{ color: c.signature_id ? 'var(--soc-green)' : 'var(--soc-amber)' }}>
                    {c.signature_id ? 'Ed25519 SIGNED' : 'UNSIGNED'}
                  </span>
                </div>
                <RiskGaugeBar score={c.belief} />
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
