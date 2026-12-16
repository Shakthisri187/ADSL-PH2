import React, { useMemo, useState } from 'react';
import { ActionChip, EmptyState, ErrorBanner, LoadingState, RiskGaugeBar } from '@adsl/ui';

export function LiveFeedPanel({
  feed = [],
  loading,
  error,
  selectedTxId,
  onSelectTx,
  onRetry,
}) {
  const [bankFilter, setBankFilter] = useState('ALL');
  const [actionFilter, setActionFilter] = useState('ALL');

  const filtered = useMemo(() => {
    return feed.filter((row) => {
      if (bankFilter !== 'ALL' && row.source_bank !== bankFilter && row.destination_bank !== bankFilter) {
        return false;
      }
      if (actionFilter === 'HELD') {
        return ['WATCH', 'CHALLENGE', 'LIEN', 'HONEYPOT'].includes(row.policy_action);
      }
      if (actionFilter !== 'ALL' && row.policy_action !== actionFilter) {
        return false;
      }
      return true;
    });
  }, [feed, bankFilter, actionFilter]);

  return (
    <section className="d1-center" aria-label="Live transaction decision feed">
      <div className="d1-feed-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>
            Live Transaction Feed
          </span>
          <span className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-muted)' }}>
            ({filtered.length} rows)
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <select
            className="soc-select"
            style={{ width: 110 }}
            value={bankFilter}
            onChange={(e) => setBankFilter(e.target.value)}
            aria-label="Filter by bank"
          >
            <option value="ALL">All Banks</option>
            <option value="SBI">SBI</option>
            <option value="AXIS">AXIS</option>
            <option value="IOB">IOB</option>
          </select>

          <select
            className="soc-select"
            style={{ width: 130 }}
            value={actionFilter}
            onChange={(e) => setActionFilter(e.target.value)}
            aria-label="Filter by decision"
          >
            <option value="ALL">All Actions</option>
            <option value="ALLOW">ALLOW</option>
            <option value="HELD">HELD (Watch/Lien/HP)</option>
            <option value="WATCH">WATCH</option>
            <option value="LIEN">LIEN</option>
            <option value="HONEYPOT">HONEYPOT</option>
          </select>

          <button type="button" className="soc-btn" onClick={onRetry}>
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div style={{ padding: '10px 14px' }}>
          <ErrorBanner error={error} onRetry={onRetry} />
        </div>
      )}

      <div className="d1-feed-scroll">
        {loading && feed.length === 0 ? (
          <LoadingState message="Subscribing to real-time WebSocket / SSE telemetry..." />
        ) : filtered.length === 0 ? (
          <EmptyState
            title="No matching transactions"
            detail="Submit a transaction, start Automated mode, or run a Scenario from the left control rail."
          />
        ) : (
          <table className="soc-table">
            <thead>
              <tr>
                <th>Tx ID</th>
                <th>Route</th>
                <th>Parties (Tokenized)</th>
                <th>Amount</th>
                <th>Risk Gauge</th>
                <th>Action</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((row) => {
                const isSelected = row.transaction_id === selectedTxId;
                return (
                  <tr
                    key={row.transaction_id}
                    className={isSelected ? 'soc-row-selected' : ''}
                    onClick={() => onSelectTx?.(row.transaction_id)}
                  >
                    <td className="soc-mono" style={{ color: 'var(--soc-text)' }}>
                      <div>{String(row.transaction_id || '').replace(/^TXN_(?:AUTO|SIM|ATK|RT|LIVE|MAN|SCEN|MIXED)_/, 'TXN_')}</div>
                      <div style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
                        {row.created_at ? row.created_at.slice(11, 19) : ''}
                      </div>
                    </td>
                    <td className="soc-mono" style={{ color: 'var(--soc-text-secondary)' }}>
                      {row.source_bank} &rarr; {row.destination_bank}
                      {row.chain_hop_index > 0 && (
                        <div style={{ fontSize: 10.5, color: 'var(--soc-amber)' }}>
                          hop #{row.chain_hop_index}
                        </div>
                      )}
                    </td>
                    <td className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
                      <div>{row.sender_token?.slice(0, 14)}</div>
                      <div style={{ color: 'var(--soc-text-muted)' }}>&rarr; {row.receiver_token?.slice(0, 14)}</div>
                    </td>
                    <td className="soc-mono" style={{ fontWeight: 600 }}>
                      INR {Number(row.amount || 0).toLocaleString()}
                    </td>
                    <td>
                      <RiskGaugeBar score={row.risk_score} />
                    </td>
                    <td>
                      <ActionChip action={row.policy_action} />
                    </td>
                    <td className="soc-mono" style={{ color: 'var(--soc-text-secondary)' }}>
                      {Number(row.total_latency_ms || 0).toFixed(1)} ms
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
}
