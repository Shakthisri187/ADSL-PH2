import React from 'react';

export function KpiStrip({ items = [] }) {
  return (
    <section className="soc-kpi-strip" aria-label="Key telemetry indicators">
      {items.map((item) => {
        const toneClass = item.tone ? `soc-kpi-value--${item.tone}` : '';
        return (
          <div key={item.label} className="soc-kpi-cell">
            <span className="soc-kpi-label">{item.label}</span>
            <span className={`soc-kpi-value ${toneClass}`}>{item.value}</span>
            {item.sub && <span className="soc-kpi-sub">{item.sub}</span>}
          </div>
        );
      })}
    </section>
  );
}
