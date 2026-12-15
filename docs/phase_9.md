# Phase 9 — Shared Dark SOC UI Package (`@adsl/ui`) & Refactored Simulator Console (Dashboard 1)

**Status:** Complete (3/3 Phase 9 tests passing, all 3 Vite 6 + React 18.3 frontends build cleanly)  
**Scope:** Introduce a shared Dark SOC UI component & design-token package (`packages/adsl-ui`) reused across all three Vite frontends, and refactor the Simulator Console (`frontend/`, port `5173`) into Dashboard 1 (*"What is happening?"*) backed by live WebSocket/SSE telemetry.

---

## 1. Shared UI Package (`packages/adsl-ui/`)

| File | Responsibility |
| --- | --- |
| `packages/adsl-ui/package.json` | Package manifest (`@adsl/ui`) aliased in `frontend`, `risk-dashboard`, and `coordinator-dashboard` `vite.config.js` |
| `packages/adsl-ui/src/tokens.css` | Dark SOC palette (`#080b0f` / `#0e131a`), strictly green (`#10b981`), amber (`#f59e0b`), and red (`#ef4444`) accents only, `Inter` UI font + `JetBrains Mono` monospace telemetry (`soc-mono`) |
| `packages/adsl-ui/src/components/SocShell.jsx` | Top SOC status bar (title, single-question subtitle, live stream indicator dot, KPI strip slot) |
| `packages/adsl-ui/src/components/KpiStrip.jsx` | Compact 4–5 cell tabular telemetry strip |
| `packages/adsl-ui/src/components/SideDrawer.jsx` | Right inspection drawer with close control and monotonic ID header |
| `packages/adsl-ui/src/components/ActionChip.jsx` | Semantic status chip (`ALLOW`/`SETTLED` green, `WATCH`/`CHALLENGE` amber, `LIEN`/`HONEYPOT` red) |
| `packages/adsl-ui/src/components/RiskGaugeBar.jsx` | Inline horizontal risk gauge bar (`0–100%`) |
| `packages/adsl-ui/src/components/BeliefBadge.jsx` | Sequential Bayesian `P(mule)` + confidence + inferred role badge |
| `packages/adsl-ui/src/components/StatePanel.jsx` | `LoadingState`, `EmptyState`, and retryable `ErrorBanner` |

---

## 2. Dashboard 1 (`frontend/` — "What is happening?")

- **Layer 1 (KPI Strip):** `Txns / Sec`, `Allowed vs Held (%)`, `Avg Latency (ms)`, and `Funds in Lien (INR + active holds)`.
- **Left Control Rail (3 Mode Tabs):**
  - **Manual (`ManualModePanel.jsx`):** Account picker, baseline preview (`GET /api/simulator/v2/preview`), single transaction submit (`POST /api/simulator/v2/manual/submit`), plus multi-hop Chain Stepper (`A -> B -> C`, `createManualChain` + `stepManualChain`).
  - **Automated (`AutomatedModePanel.jsx`):** Start / Pause / Resume / Stop, live `rate_per_sec` & `speed` sliders, `SBI` / `AXIS` / `IOB` bank mix sliders, hard-negative ratio, and live run counters.
  - **Scenario (`ScenarioModePanel.jsx`):** Loads versioned YAML scenarios (`GET /api/simulator/v2/scenarios`), edits `amount`, `chain_length`, `num_mules`, `seed`, and `policy_type` (`scripted`/`random`/`bandit`), triggers `Run Scenario` / `Run Mixed` / `Replay Seed`, and displays the live **Attacker Adaptation Log**.
- **Layer 2 (Center Feed — `LiveFeedPanel.jsx`):** Live transaction table via WebSocket (`ws://.../api/simulator/v2/ws`) with automatic SSE (`GET /api/simulator/v2/stream`) fallback, bank & action filters, inline `RiskGaugeBar`, `ActionChip`, latency `ms`, and `LoadingState` / `EmptyState` / `ErrorBanner`.
- **Layer 3 (Right Drawer — `TransactionDetailDrawer.jsx`):** Displays **Top 3 Contributing Signals**, sender & receiver **Belief & Confidence Badges**, side-by-side **Account Baselines**, and `Release` / `Refund` controls for active holds (`GET /api/simulator/v2/transactions/{transaction_id}/detail`).

---

## 3. Verification

- `npm run build` passes cleanly in `frontend` (915 ms), `risk-dashboard` (1.85 s), and `coordinator-dashboard` (2.03 s).
- `tests/test_phase9_simulator_ui_and_telemetry.py` passes (3/3): snapshot & drawer detail, SSE (`?once=true`) + WebSocket `/api/simulator/v2/ws` streaming, and `@adsl/ui` tokens/alias wiring.
