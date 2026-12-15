import React, { useEffect, useState } from 'react';
import { ActionChip, ErrorBanner } from '@adsl/ui';
import {
  extractErrorMessage,
  fetchRunDetails,
  listScenarios,
  replayRun,
  runMixed,
  runScenario,
} from '../api/simulatorV2Api.js';

export function ScenarioModePanel({ onRunCompleted }) {
  const [scenarios, setScenarios] = useState([]);
  const [scenarioId, setScenarioId] = useState('');
  const [policyType, setPolicyType] = useState('bandit');
  const [seed, setSeed] = useState(101);
  const [amount, setAmount] = useState(45000);
  const [chainLength, setChainLength] = useState(3);
  const [numMules, setNumMules] = useState(2);

  const [lastRun, setLastRun] = useState(null);
  const [attackerLog, setAttackerLog] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let mounted = true;
    listScenarios()
      .then((res) => {
        if (!mounted) return;
        const list = res.scenarios || [];
        setScenarios(list);
        if (list[0]) {
          setScenarioId(list[0].scenario_id);
          const p = list[0].parameters || {};
          if (p.amount) setAmount(p.amount);
          if (p.chain_length) setChainLength(p.chain_length);
          if (p.num_mules) setNumMules(p.num_mules);
        }
      })
      .catch((err) => mounted && setError(extractErrorMessage(err)));
    return () => {
      mounted = false;
    };
  }, []);

  const handleSelectScenario = (id) => {
    setScenarioId(id);
    const found = scenarios.find((s) => s.scenario_id === id);
    const p = found?.parameters || {};
    if (p.amount) setAmount(p.amount);
    if (p.chain_length) setChainLength(p.chain_length);
    if (p.num_mules) setNumMules(p.num_mules);
  };

  const loadRunDecisions = async (runId) => {
    try {
      const detail = await fetchRunDetails(runId);
      setAttackerLog(detail.attacker_decisions || []);
    } catch {
      // fallback cleanly if run summary already returned decisions
    }
  };

  const handleRunScenario = async () => {
    if (!scenarioId) return;
    setBusy(true);
    setError(null);
    try {
      const res = await runScenario({
        scenario_id: scenarioId,
        policy_type: policyType,
        seed: Number(seed),
        param_overrides: {
          amount: Number(amount),
          chain_length: Number(chainLength),
          num_mules: Number(numMules),
        },
      });
      setLastRun(res);
      if (res.decisions) {
        setAttackerLog(res.decisions);
      } else if (res.run_id) {
        await loadRunDecisions(res.run_id);
      }
      onRunCompleted?.();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const handleRunMixed = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await runMixed({
        benign_count: 8,
        scenario_ids: scenarioId ? [scenarioId] : undefined,
        policy_type: policyType,
        seed: Number(seed),
      });
      const firstAttack = res.attacker_results?.[0];
      if (firstAttack) {
        setLastRun(firstAttack);
        setAttackerLog(firstAttack.decisions || []);
        if (!firstAttack.decisions && firstAttack.run_id) {
          await loadRunDecisions(firstAttack.run_id);
        }
      }
      onRunCompleted?.();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const handleReplay = async () => {
    if (!lastRun?.run_id) return;
    setBusy(true);
    setError(null);
    try {
      const res = await replayRun(lastRun.run_id);
      setLastRun(res);
      if (res.decisions) setAttackerLog(res.decisions);
      onRunCompleted?.();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <ErrorBanner error={error} onRetry={() => setError(null)} />

      <div className="d1-panel-box">
        <div className="soc-section-label" style={{ marginBottom: 0 }}>Adversarial Scenario (YAML)</div>

        <div className="d1-field-group">
          <label className="d1-label">Scenario Definition</label>
          <select className="soc-select" value={scenarioId} onChange={(e) => handleSelectScenario(e.target.value)}>
            {scenarios.map((s) => (
              <option key={s.scenario_id} value={s.scenario_id}>
                {s.name || s.scenario_id}
              </option>
            ))}
          </select>
        </div>

        <div className="d1-field-row">
          <div className="d1-field-group">
            <label className="d1-label">Attacker Policy</label>
            <select className="soc-select" value={policyType} onChange={(e) => setPolicyType(e.target.value)}>
              <option value="scripted">Scripted FSM</option>
              <option value="random">Random Params</option>
              <option value="bandit">Adaptive Bandit</option>
            </select>
          </div>
          <div className="d1-field-group">
            <label className="d1-label">Seed</label>
            <input type="number" className="soc-input soc-input--mono" value={seed} onChange={(e) => setSeed(e.target.value)} />
          </div>
        </div>

        <div className="d1-field-row">
          <div className="d1-field-group">
            <label className="d1-label">Amount (INR)</label>
            <input type="number" min={100} className="soc-input soc-input--mono" value={amount} onChange={(e) => setAmount(e.target.value)} />
          </div>
          <div className="d1-field-group">
            <label className="d1-label">Chain Hops</label>
            <input type="number" min={1} max={8} className="soc-input soc-input--mono" value={chainLength} onChange={(e) => setChainLength(e.target.value)} />
          </div>
        </div>

        <div className="d1-field-group">
          <label className="d1-label">Mules Recruited</label>
          <input type="number" min={1} max={10} className="soc-input soc-input--mono" value={numMules} onChange={(e) => setNumMules(e.target.value)} />
        </div>

        <div style={{ display: 'flex', gap: 6, marginTop: 4 }}>
          <button type="button" className="soc-btn soc-btn--red" style={{ flex: 1 }} disabled={busy || !scenarioId} onClick={handleRunScenario}>
            {busy ? 'Running...' : 'Run Scenario'}
          </button>
          <button type="button" className="soc-btn soc-btn--amber" style={{ flex: 1 }} disabled={busy || !scenarioId} onClick={handleRunMixed}>
            Run Mixed
          </button>
        </div>

        {lastRun?.run_id && (
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 4 }}>
            <span className="soc-mono" style={{ fontSize: 11, color: 'var(--soc-text-secondary)' }}>
              {lastRun.run_id}
            </span>
            <button type="button" className="soc-btn" onClick={handleReplay} disabled={busy}>
              Replay Seed
            </button>
          </div>
        )}
      </div>

      {/* Live Attacker Adaptation Log */}
      <div className="d1-panel-box" style={{ padding: 0, overflow: 'hidden' }}>
        <div style={{ padding: '8px 11px', borderBottom: '1px solid var(--soc-border)' }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>
            Attacker Adaptation Log ({attackerLog.length})
          </span>
        </div>
        {attackerLog.length === 0 ? (
          <div style={{ padding: 12, fontSize: 11.5, color: 'var(--soc-text-muted)' }}>
            Execute a scenario to observe state transitions (retry, split smaller, switch route, or abort on hold).
          </div>
        ) : (
          <div style={{ maxHeight: 240, overflowY: 'auto' }}>
            {attackerLog.map((entry, idx) => (
              <div key={`${entry.transaction_id || idx}-${entry.step_idx}`} className="d1-log-line">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="soc-mono" style={{ fontWeight: 600, color: 'var(--soc-text)' }}>
                    step #{entry.step_idx} &middot; {entry.fsm_state} &rarr; {entry.action_chosen}
                  </span>
                  <ActionChip
                    action={entry.observable_outcome === 'completed' ? 'ALLOW' : entry.observable_outcome === 'pending' ? 'WATCH' : 'LIEN'}
                    label={String(entry.observable_outcome || 'UNKNOWN').toUpperCase()}
                  />
                </div>
                <div className="soc-mono" style={{ color: 'var(--soc-text-muted)' }}>
                  tx={entry.transaction_id || 'N/A'} &middot; r={Number(entry.reward || 0).toFixed(2)}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  );
}
