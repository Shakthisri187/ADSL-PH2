import React from 'react';
import { KpiStrip } from './KpiStrip.jsx';

export function SocShell({
  title,
  question,
  streamStatus = 'connected', // 'connected' | 'reconnecting' | 'error'
  streamLabel,
  rightSlot,
  kpis = [],
  children,
}) {
  const dotTone = streamStatus === 'connected' ? 'green' : streamStatus === 'reconnecting' ? 'amber' : 'red';
  const defaultStreamLabel =
    streamStatus === 'connected' ? 'LIVE STREAM' : streamStatus === 'reconnecting' ? 'RECONNECTING' : 'DISCONNECTED';

  return (
    <div className="soc-shell">
      <header className="soc-topbar">
        <div className="soc-brand">
          <span className="soc-brand-title">{title}</span>
          {question && <span className="soc-brand-question">{question}</span>}
        </div>
        <div className="soc-topbar-right">
          {rightSlot}
          <span className="soc-chip soc-chip--green" style={{ borderColor: 'var(--soc-border-strong)', background: 'var(--soc-surface-alt)', color: 'var(--soc-text-secondary)' }}>
            <span className={`soc-status-dot soc-status-dot--${dotTone}`} />
            {streamLabel || defaultStreamLabel}
          </span>
        </div>
      </header>

      {kpis.length > 0 && <KpiStrip items={kpis} />}

      <main className="soc-body">{children}</main>
    </div>
  );
}
