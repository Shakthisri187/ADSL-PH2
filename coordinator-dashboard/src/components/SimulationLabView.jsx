import React, { useState, useEffect, useCallback } from 'react';
import { coordinatorApi } from '../api';
import { Play, Pause, Square, RefreshCw } from 'lucide-react';

export function SimulationLabView() {
  const [mode, setMode] = useState('AUTONOMOUS');
  const [banks, setBanks] = useState(['SBI', 'AXIS', 'IOB']);
  const [numAccounts, setNumAccounts] = useState(16);
  const [numTx, setNumTx] = useState(10);
  const [durationSec, setDurationSec] = useState(120);
  const [speedMs, setSpeedMs] = useState(120);
  const [suspRatio, setSuspRatio] = useState(0.45);
  const [crossBank, setCrossBank] = useState(true);
  const [connectedBanks, setConnectedBanks] = useState(3);
  const [seed, setSeed] = useState(42);
  const [selectedScenarios, setSelectedScenarios] = useState([]);

  const [scenarios, setScenarios] = useState([]);
  const [status, setStatus] = useState(null);
  const [history, setHistory] = useState({ sessions: [], transactions: [], feedback_history: [], policies: [] });
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');

  const loadAll = useCallback(async () => {
    try {
      const [st, hist, sc] = await Promise.all([
        coordinatorApi.v1RedTeamStatus(),
        coordinatorApi.v1RedTeamHistory(40),
        coordinatorApi.v1RedTeamScenarios(),
      ]);
      setStatus(st);
      setHistory(hist);
      setScenarios(sc.scenarios || []);
    } catch (e) {
      setErr(e.message);
    }
  }, []);

  useEffect(() => {
    loadAll();
    const timer = setInterval(loadAll, 2500);
    return () => clearInterval(timer);
  }, [loadAll]);

  const toggleBank = (b) => {
    setBanks((prev) => (prev.includes(b) ? (prev.length > 1 ? prev.filter((x) => x !== b) : prev) : [...prev, b]));
  };

  const toggleScenario = (code) => {
    setSelectedScenarios((prev) => (prev.includes(code) ? prev.filter((x) => x !== code) : [...prev, code]));
  };

  const handleStart = async () => {
    setBusy(true);
    setErr('');
    try {
      await coordinatorApi.v1RedTeamStart({
        mode,
        banks,
        num_accounts: Number(numAccounts),
        num_transactions: Number(numTx),
        duration_seconds: Number(durationSec),
        speed_ms: Number(speedMs),
        scenario_types: selectedScenarios.length ? selectedScenarios : null,
        suspicious_ratio: Number(suspRatio),
        cross_bank_enabled: crossBank,
        connected_banks: Number(connectedBanks),
        seed: Number(seed),
        run_sync: false,
      });
      await loadAll();
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  };

  const latest = status?.latest_session;

  return (
    <div style={{ padding: '20px 28px', display: 'flex', flexDirection: 'column', gap: 16, maxWidth: 1460, margin: '0 auto', color: '#E2E8F0' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid rgba(255,255,255,0.08)', paddingBottom: 10 }}>
        <div>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700, color: '#F1F5F9', margin: 0 }}>Red Team Simulation Lab</h2>
          <div style={{ fontSize: '0.74rem', color: '#94A3B8', marginTop: 2 }}>
            Independent adversarial synthetic generator (Manual &amp; Autonomous) adapting from observable outcomes only
          </div>
        </div>
        <button onClick={loadAll} style={btnStyle('#1E293B')}>
          <RefreshCw size={12} /> Refresh
        </button>
      </div>

      {err && <div style={errBox}>{err}</div>}

      {/* Configuration & Controls */}
      <div style={panelStyle}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 10, fontSize: '0.74rem' }}>
          <div>
            <label style={lblStyle}>Mode</label>
            <select value={mode} onChange={(e) => setMode(e.target.value)} style={inpStyle}>
              <option value="AUTONOMOUS">Autonomous (Adaptive)</option>
              <option value="MANUAL">Manual (Controlled)</option>
            </select>
          </div>
          <div>
            <label style={lblStyle}>Accounts</label>
            <input type="number" min={4} max={200} value={numAccounts} onChange={(e) => setNumAccounts(e.target.value)} style={inpStyle} />
          </div>
          <div>
            <label style={lblStyle}>Transactions</label>
            <input type="number" min={1} max={300} value={numTx} onChange={(e) => setNumTx(e.target.value)} style={inpStyle} />
          </div>
          <div>
            <label style={lblStyle}>Duration (s)</label>
            <input type="number" min={5} max={1800} value={durationSec} onChange={(e) => setDurationSec(e.target.value)} style={inpStyle} />
          </div>
          <div>
            <label style={lblStyle}>Speed Delay (ms)</label>
            <input type="number" min={0} max={5000} value={speedMs} onChange={(e) => setSpeedMs(e.target.value)} style={inpStyle} />
          </div>
          <div>
            <label style={lblStyle}>Suspicious Ratio ({Math.round(suspRatio * 100)}%)</label>
            <input type="range" min={0.1} max={0.9} step={0.05} value={suspRatio} onChange={(e) => setSuspRatio(e.target.value)} style={{ width: '100%' }} />
          </div>
          <div>
            <label style={lblStyle}>Connected Banks</label>
            <select value={connectedBanks} onChange={(e) => setConnectedBanks(e.target.value)} style={inpStyle}>
              <option value={1}>1 Bank</option>
              <option value={2}>2 Banks</option>
              <option value={3}>3 Banks</option>
            </select>
          </div>
          <div>
            <label style={lblStyle}>Random Seed</label>
            <input type="number" value={seed} onChange={(e) => setSeed(e.target.value)} style={inpStyle} />
          </div>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'center', marginTop: 12, fontSize: '0.73rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <span style={{ color: '#94A3B8' }}>Banks:</span>
            {['SBI', 'AXIS', 'IOB'].map((b) => (
              <button key={b} onClick={() => toggleBank(b)} style={chipStyle(banks.includes(b))}>{b}</button>
            ))}
          </div>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#CBD5E1', cursor: 'pointer' }}>
            <input type="checkbox" checked={crossBank} onChange={(e) => setCrossBank(e.target.checked)} />
            Cross-bank transfers enabled
          </label>
          <div style={{ marginLeft: 'auto', display: 'flex', gap: 8 }}>
            <button disabled={busy} onClick={handleStart} style={btnStyle('#2563EB')}>
              <Play size={12} /> Start Simulation
            </button>
            <button onClick={() => coordinatorApi.v1RedTeamPause().then(loadAll)} style={btnStyle('#1E293B')}>
              <Pause size={12} /> Pause
            </button>
            <button onClick={() => coordinatorApi.v1RedTeamResume().then(loadAll)} style={btnStyle('#1E293B')}>
              <Play size={12} /> Resume
            </button>
            <button onClick={() => coordinatorApi.v1RedTeamStop().then(loadAll)} style={btnStyle('#7F1D1D')}>
              <Square size={12} /> Stop
            </button>
          </div>
        </div>

        {/* Scenario Types Filter */}
        <div style={{ marginTop: 10, paddingTop: 10, borderTop: '1px solid rgba(255,255,255,0.06)' }}>
          <div style={{ fontSize: '0.7rem', color: '#94A3B8', marginBottom: 6 }}>
            Scenario Selection (leave empty for all 14 families):
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
            {scenarios.map((s) => (
              <button key={s.code} onClick={() => toggleScenario(s.code)} style={chipStyle(selectedScenarios.includes(s.code))}>
                {s.code} ({s.category})
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Latest Session Progress */}
      {latest && (
        <div style={{ ...panelStyle, display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.76rem' }}>
          <div>
            Session <span className="mono" style={{ fontWeight: 700 }}>{latest.session_id}</span> • Mode: <strong>{latest.mode}</strong> • Status: <strong>{latest.status}</strong> • Seed: <span className="mono">{latest.seed}</span>
          </div>
          <div className="mono">
            Progress: {latest.generated_count} / {latest.target_count} transactions
          </div>
        </div>
      )}

      {/* Live Generated Transactions & Adaptive Scenario Weights */}
      <div style={{ display: 'grid', gridTemplateColumns: '1.35fr 1fr', gap: 14 }}>
        <div style={panelStyle}>
          <div style={secHeader}>Red Team Synthetic Stream (Ground Truth Isolated)</div>
          <div style={{ overflowX: 'auto', maxHeight: 360 }}>
            <table style={tblStyle}>
              <thead>
                <tr style={thRowStyle}>
                  <th style={thStyle}>Tx ID</th>
                  <th style={thStyle}>Route</th>
                  <th style={thStyle}>Amount</th>
                  <th style={thStyle}>Scenario</th>
                  <th style={thStyle}>Ground Truth</th>
                  <th style={thStyle}>Observable Outcome</th>
                </tr>
              </thead>
              <tbody>
                {(history.transactions || []).map((t) => (
                  <tr key={t.transaction_id} style={trStyle}>
                    <td className="mono" style={tdStyle}>{t.transaction_id}</td>
                    <td className="mono" style={tdStyle}>{t.sender_bank} → {t.receiver_bank}</td>
                    <td className="mono" style={tdStyle}>₹{Number(t.amount).toLocaleString('en-IN')}</td>
                    <td style={tdStyle}>{t.scenario_code}</td>
                    <td className="mono" style={{ ...tdStyle, color: t.ground_truth_is_suspicious ? '#F87171' : '#34D399' }}>
                      {t.ground_truth_is_suspicious ? 'SUSPICIOUS' : 'GENUINE'}{t.is_hard_example ? ' (HARD)' : ''}
                    </td>
                    <td className="mono" style={tdStyle}>{t.observable_outcome}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div style={panelStyle}>
          <div style={secHeader}>Red Team Adaptive Bandit Policy</div>
          <div style={{ overflowX: 'auto', maxHeight: 360 }}>
            <table style={tblStyle}>
              <thead>
                <tr style={thRowStyle}>
                  <th style={thStyle}>Scenario</th>
                  <th style={thStyle}>Att</th>
                  <th style={thStyle}>Det</th>
                  <th style={thStyle}>Miss</th>
                  <th style={thStyle}>FP</th>
                  <th style={thStyle}>Weight</th>
                </tr>
              </thead>
              <tbody>
                {(history.policies || []).map((p) => (
                  <tr key={p.scenario_code} style={trStyle}>
                    <td style={tdStyle}>{p.scenario_code}</td>
                    <td className="mono" style={tdStyle}>{p.attempts}</td>
                    <td className="mono" style={tdStyle}>{p.detected_count}</td>
                    <td className="mono" style={tdStyle}>{p.missed_count}</td>
                    <td className="mono" style={tdStyle}>{p.false_positive_count}</td>
                    <td className="mono" style={tdStyle}>{p.bandit_weight}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}

const panelStyle = { background: '#090D14', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 6, padding: '14px 16px' };
const lblStyle = { display: 'block', fontSize: '0.68rem', color: '#94A3B8', marginBottom: 4 };
const inpStyle = { width: '100%', padding: '5px 8px', background: '#04060A', border: '1px solid rgba(255,255,255,0.12)', borderRadius: 4, color: '#F1F5F9', fontSize: '0.75rem' };
const btnStyle = (bg) => ({ padding: '5px 10px', background: bg, border: '1px solid rgba(255,255,255,0.14)', borderRadius: 4, color: '#F1F5F9', fontSize: '0.73rem', fontWeight: 600, cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 5 });
const chipStyle = (active) => ({ padding: '3px 7px', borderRadius: 4, border: active ? '1px solid #3B82F6' : '1px solid rgba(255,255,255,0.1)', background: active ? 'rgba(59,130,246,0.18)' : '#0E1420', color: active ? '#93C5FD' : '#94A3B8', fontSize: '0.68rem', cursor: 'pointer' });
const secHeader = { fontSize: '0.74rem', fontWeight: 700, color: '#94A3B8', textTransform: 'uppercase', marginBottom: 8 };
const errBox = { padding: '8px 12px', background: 'rgba(239,68,68,0.1)', border: '1px solid rgba(239,68,68,0.3)', borderRadius: 4, color: '#FCA5A5', fontSize: '0.75rem' };
const tblStyle = { width: '100%', borderCollapse: 'collapse', fontSize: '0.71rem' };
const thRowStyle = { borderBottom: '1px solid rgba(255,255,255,0.08)', color: '#64748B', textAlign: 'left' };
const thStyle = { padding: '5px 6px', fontWeight: 700 };
const trStyle = { borderBottom: '1px solid rgba(255,255,255,0.04)' };
const tdStyle = { padding: '5px 6px', color: '#CBD5E1' };
