import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export function LearningProgressStrip({ learning }) {
  const rewardData = learning?.reward_series || [];
  const shadowData = learning?.shadow_accuracy || [];
  const bankComp = learning?.bank_comparison || [];

  // Merge reward trajectory + latest shadow accuracy points onto shared step display when present
  const chartSeries = rewardData.map((r, i) => ({
    step: r.step,
    avg_reward: r.avg_reward,
    reward: r.reward,
    shadow_acc: shadowData[i]?.accuracy ?? (shadowData.length > 0 ? shadowData[shadowData.length - 1].accuracy : null),
  }));

  return (
    <section className="d2-bottom-strip" aria-label="Learning progress and bank model comparison">
      <div className="d2-chart-panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>
            RL Policy Avg Reward &amp; Shadow Accuracy (%) Over Time
          </span>
          <span className="soc-mono" style={{ fontSize: 10.5, color: 'var(--soc-text-muted)' }}>
            {rewardData.length} episodes &middot; {shadowData.length} eval gates
          </span>
        </div>
        <div style={{ flex: 1, minHeight: 145 }}>
          {chartSeries.length === 0 ? (
            <div style={{ paddingTop: 42, textAlign: 'center', color: 'var(--soc-text-muted)', fontSize: 12 }}>
              No policy reward episodes logged yet.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartSeries} margin={{ top: 6, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#1e2733" strokeDasharray="3 3" />
                <XAxis dataKey="step" stroke="#667085" tick={{ fontSize: 10 }} />
                <YAxis yAxisId="left" stroke="#10b981" tick={{ fontSize: 10 }} />
                <YAxis yAxisId="right" orientation="right" domain={[0, 100]} stroke="#f59e0b" tick={{ fontSize: 10 }} />
                <Tooltip
                  contentStyle={{ background: '#0e131a', border: '1px solid #2d394a', fontSize: 11 }}
                  labelStyle={{ color: '#e6ebf2' }}
                />
                <Legend wrapperStyle={{ fontSize: 10.5 }} />
                <Line yAxisId="left" type="monotone" dataKey="avg_reward" name="Avg Policy Reward" stroke="#10b981" dot={false} strokeWidth={2} />
                <Line yAxisId="right" type="monotone" dataKey="shadow_acc" name="Shadow Accuracy %" stroke="#f59e0b" dot={false} strokeWidth={1.8} connectNulls />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      <div className="d2-chart-panel">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
          <span className="soc-section-label" style={{ marginBottom: 0 }}>
            Per-Bank Learned Model Comparison (SBI GRU vs AXIS Transformer vs IOB Autoencoder)
          </span>
        </div>
        <div style={{ flex: 1, minHeight: 145 }}>
          {bankComp.length === 0 ? (
            <div style={{ paddingTop: 42, textAlign: 'center', color: 'var(--soc-text-muted)', fontSize: 12 }}>
              No active bank models registered in model_registry.
            </div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={bankComp} margin={{ top: 6, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#1e2733" strokeDasharray="3 3" />
                <XAxis dataKey="bank" stroke="#667085" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} stroke="#667085" tick={{ fontSize: 10 }} />
                <Tooltip
                  contentStyle={{ background: '#0e131a', border: '1px solid #2d394a', fontSize: 11 }}
                  labelStyle={{ color: '#e6ebf2' }}
                />
                <Legend wrapperStyle={{ fontSize: 10.5 }} />
                <Bar dataKey="roc_auc" name="ROC-AUC %" fill="#10b981" radius={[3, 3, 0, 0]} />
                <Bar dataKey="f1" name="F1 Score %" fill="#f59e0b" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>
    </section>
  );
}
