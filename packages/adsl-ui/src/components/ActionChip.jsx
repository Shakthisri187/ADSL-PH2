import React from 'react';

const ACTION_TONE = {
  ALLOW: 'green',
  SETTLED: 'green',
  CONFIDENT_GENUINE: 'green',
  RELEASED: 'green',
  RELEASED_TO_RECEIVER: 'green',
  WATCH: 'amber',
  CHALLENGE: 'amber',
  HELD_WATCH: 'amber',
  UNCERTAIN: 'amber',
  MONITORED: 'amber',
  LIEN: 'red',
  HONEYPOT: 'red',
  HELD: 'red',
  HELD_SHADOW: 'red',
  FROZEN: 'red',
  CONFIDENT_FRAUD: 'red',
};

export function actionTone(action) {
  const key = String(action || '').trim().toUpperCase();
  return ACTION_TONE[key] || 'amber';
}

export function ActionChip({ action, label }) {
  const text = label || String(action || 'UNKNOWN').toUpperCase();
  const tone = actionTone(action);
  return <span className={`soc-chip soc-chip--${tone}`}>{text}</span>;
}
