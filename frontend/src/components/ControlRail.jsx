import React, { useState } from 'react';
import { AutomatedModePanel } from './AutomatedModePanel.jsx';
import { ManualModePanel } from './ManualModePanel.jsx';
import { ScenarioModePanel } from './ScenarioModePanel.jsx';

const TABS = [
  { id: 'manual', label: 'Manual' },
  { id: 'automated', label: 'Automated' },
  { id: 'scenario', label: 'Scenario' },
];

export function ControlRail({ automatedStatus, onRefresh }) {
  const [activeTab, setActiveTab] = useState('manual');

  return (
    <aside className="d1-rail" aria-label="Simulator mode controls">
      <div className="d1-tabs" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={activeTab === t.id}
            className={`d1-tab ${activeTab === t.id ? 'd1-tab--active' : ''}`}
            onClick={() => setActiveTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>

      <div className="d1-rail-body">
        {activeTab === 'manual' && <ManualModePanel onTxSubmitted={() => onRefresh?.()} />}
        {activeTab === 'automated' && (
          <AutomatedModePanel automatedStatus={automatedStatus} onStatusChanged={() => onRefresh?.()} />
        )}
        {activeTab === 'scenario' && <ScenarioModePanel onRunCompleted={() => onRefresh?.()} />}
      </div>
    </aside>
  );
}
