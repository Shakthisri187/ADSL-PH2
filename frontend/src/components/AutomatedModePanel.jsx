import React, { useState } from 'react';
import { ErrorBanner } from '@adsl/ui';
import {
  extractErrorMessage,
  pauseAutomated,
  resumeAutomated,
  setAutomatedSpeed,
  startAutomated,
  stopAutomated,
} from '../api/simulatorV2Api.js';

export function AutomatedModePanel({ automatedStatus, onStatusChanged }) {
  const [ratePerSec, setRatePerSec] = useState(2.0);
  const [speed, setSpeed] = useState(1.0);
  const [sbiWeight, setSbiWeight] = useState(45);
  const [axisWeight, setAxisWeight] = useState(35);
  const [iobWeight, setIobWeight] = useState(20);
  const [hardNegRatio, setHardNegRatio] = useState(0.15);
  const [noiseRatio, setNoiseRatio] = useState(0.08);
  const [seed, setSeed] = useState(2026);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const running = Boolean(automatedStatus?.running);
  const paused = Boolean(automatedStatus?.paused);
  const stats = automatedStatus?.stats || { generated: 0, hard_negatives: 0, noise: 0, settled: 0, held: 0 };

  const normalizeMix = () => {
    const total = Math.max(1, Number(sbiWeight) + Number(axisWeight) + Number(iobWeight));
    return {
      SBI: Number((sbiWeight / total).toFixed(2)),
      AXIS: Number((axisWeight / total).toFixed(2)),
      IOB: Number((iobWeight / total).toFixed(2)),
    };
  };

  const runAction = async (fn) => {
    setBusy(true);
    setError(null);
    try {
      await fn();
      onStatusChanged?.();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSpeedChange = async (val) => {
    const next = Number(val);
    setSpeed(next);
    if (running) {
      try {
        await setAutomatedSpeed(next);
        onStatusChanged?.();
      } catch (err) {
        setError(extractErrorMessage(err));
      }
    }
  };

  return (
    <>
      <ErrorBanner error={error} onRetry={() => setError(null)} />

      <div className="d1-panel-box">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>Background Traffic Engine</span>
          <span className={`soc-chip soc-chip--${running ? (paused ? 'amber' : 'green') : 'red'}`}>
            {running ? (paused ? 'PAUSED' : 'RUNNING') : 'STOPPED'}
          </span>
        </div>

        <div className="d1-field-row">
          <div className="d1-field-group">
            <label className="d1-label">
              <span>Rate (tx/s)</span>
              <span className="soc-mono">{ratePerSec}</span>
            </label>
            <input
              type="range"
              min="0.5"
              max="10"
              step="0.5"
              value={ratePerSec}
              onChange={(e) => setRatePerSec(Number(e.target.value))}
            />
          </div>
          <div className="d1-field-group">
            <label className="d1-label">
              <span>Speed</span>
              <span className="soc-mono">{speed}x</span>
            </label>
            <input
              type="range"
              min="0.5"
              max="10"
              step="0.5"
              value={speed}
              onChange={(e) => handleSpeedChange(e.target.value)}
            />
          </div>
        </div>

        <div className="d1-field-group">
          <label className="d1-label"><span>SBI Mix</span><span className="soc-mono">{sbiWeight}%</span></label>
          <input type="range" min="0" max="100" value={sbiWeight} onChange={(e) => setSbiWeight(Number(e.target.value))} />
        </div>
        <div className="d1-field-group">
          <label className="d1-label"><span>AXIS Mix</span><span className="soc-mono">{axisWeight}%</span></label>
          <input type="range" min="0" max="100" value={axisWeight} onChange={(e) => setAxisWeight(Number(e.target.value))} />
        </div>
        <div className="d1-field-group">
          <label className="d1-label"><span>IOB Mix</span><span className="soc-mono">{iobWeight}%</span></label>
          <input type="range" min="0" max="100" value={iobWeight} onChange={(e) => setIobWeight(Number(e.target.value))} />
        </div>

        <div className="d1-field-row">
          <div className="d1-field-group">
            <label className="d1-label">Hard Neg Ratio</label>
            <input type="number" min="0" max="0.5" step="0.05" className="soc-input soc-input--mono" value={hardNegRatio} onChange={(e) => setHardNegRatio(Number(e.target.value))} />
          </div>
          <div className="d1-field-group">
            <label className="d1-label">Seed</label>
            <input type="number" className="soc-input soc-input--mono" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
          </div>
        </div>

        <div style={{ display: 'flex', gap: 6, marginTop: 4 }}>
          {!running ? (
            <button
              type="button"
              className="soc-btn soc-btn--green"
              style={{ flex: 1 }}
              disabled={busy}
              onClick={() =>
                runAction(() =>
                  startAutomated({
                    seed,
                    rate_per_sec: ratePerSec,
                    speed,
                    bank_mix: normalizeMix(),
                    hard_negative_ratio: hardNegRatio,
                    noise_ratio: noiseRatio,
                  })
                )
              }
            >
              Start Automated
            </button>
          ) : (
            <>
              <button
                type="button"
                className="soc-btn soc-btn--amber"
                style={{ flex: 1 }}
                disabled={busy}
                onClick={() => runAction(() => (paused ? resumeAutomated() : pauseAutomated()))}
              >
                {paused ? 'Resume' : 'Pause'}
              </button>
              <button
                type="button"
                className="soc-btn soc-btn--red"
                style={{ flex: 1 }}
                disabled={busy}
                onClick={() => runAction(() => stopAutomated())}
              >
                Stop
              </button>
            </>
          )}
        </div>
      </div>

      <div className="d1-panel-box">
        <div className="soc-section-label" style={{ marginBottom: 0 }}>Run Telemetry Counters</div>
        <div className="d1-kv-grid soc-mono">
          <div>Generated: <strong>{stats.generated}</strong></div>
          <div>Hard Neg: <strong>{stats.hard_negatives}</strong></div>
          <div style={{ color: 'var(--soc-green)' }}>Settled: <strong>{stats.settled}</strong></div>
          <div style={{ color: 'var(--soc-amber)' }}>Held: <strong>{stats.held}</strong></div>
        </div>
      </div>
    </>
  );
}
