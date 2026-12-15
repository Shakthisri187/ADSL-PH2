import React from 'react';

export function LoadingState({ message = 'Connecting to telemetry stream...' }) {
  return (
    <div className="soc-state-box" role="status">
      <div className="soc-mono" style={{ fontSize: 12, color: 'var(--soc-amber)' }}>
        [SYNC] {message}
      </div>
    </div>
  );
}

export function EmptyState({ title = 'No records observed', detail = 'Waiting for incoming events.' }) {
  return (
    <div className="soc-state-box">
      <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--soc-text)' }}>{title}</div>
      <div style={{ fontSize: 12, color: 'var(--soc-text-muted)' }}>{detail}</div>
    </div>
  );
}

export function ErrorBanner({ error, onRetry }) {
  if (!error) return null;
  return (
    <div className="soc-error-banner" role="alert">
      <span>{String(error)}</span>
      {onRetry && (
        <button type="button" className="soc-btn soc-btn--red" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}
