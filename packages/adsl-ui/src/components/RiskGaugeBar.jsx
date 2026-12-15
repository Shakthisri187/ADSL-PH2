import React from 'react';

export function riskTone(score) {
  const v = Number(score || 0);
  if (v >= 0.7) return 'red';
  if (v >= 0.35) return 'amber';
  return 'green';
}

export function RiskGaugeBar({ score, showPercent = true }) {
  const clamped = Math.max(0, Math.min(1, Number(score || 0)));
  const pct = (clamped * 100).toFixed(1);
  const tone = riskTone(clamped);

  return (
    <div className="soc-gauge" title={`Score: ${pct}%`}>
      <div className="soc-gauge-track">
        <div className={`soc-gauge-fill soc-gauge-fill--${tone}`} style={{ width: `${pct}%` }} />
      </div>
      {showPercent && <span className="soc-gauge-pct">{pct}%</span>}
    </div>
  );
}
