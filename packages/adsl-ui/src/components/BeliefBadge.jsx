import React from 'react';

function roleTone(role, belief) {
  const r = String(role || 'normal').toLowerCase();
  if (r === 'mule' || Number(belief || 0) >= 0.7) return 'red';
  if (r === 'unwitting' || r === 'victim' || Number(belief || 0) >= 0.35) return 'amber';
  return 'green';
}

export function BeliefBadge({ label = 'Subject', belief = 0.05, confidence = 0.0, role = 'normal' }) {
  const tone = roleTone(role, belief);
  const pPct = (Math.max(0, Math.min(1, Number(belief || 0))) * 100).toFixed(1);
  const cPct = (Math.max(0, Math.min(1, Number(confidence || 0))) * 100).toFixed(0);

  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 10,
        padding: '8px 10px',
        background: 'var(--soc-surface-alt)',
        border: '1px solid var(--soc-border)',
        borderRadius: 'var(--soc-radius-sm)',
      }}
    >
      <div>
        <div style={{ fontSize: 11, color: 'var(--soc-text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
          {label}
        </div>
        <div className="soc-mono" style={{ fontSize: 12, color: 'var(--soc-text)', marginTop: 2 }}>
          P(mule)={pPct}% &middot; conf={cPct}%
        </div>
      </div>
      <span className={`soc-chip soc-chip--${tone}`}>{String(role || 'normal').toUpperCase()}</span>
    </div>
  );
}
