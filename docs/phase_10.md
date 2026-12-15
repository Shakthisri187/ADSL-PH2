# Phase 10 — Refactored ADSL Ops Console (`risk-dashboard/`, Dashboard 2)

**Status:** Complete (2/2 Phase 10 tests passing, `risk-dashboard` builds cleanly with Vite 6 + React 18.3.1)  
**Scope:** Refactor `risk-dashboard/` (port `5174`, `"Which networks are dangerous and what did we do?"`) onto the shared `@adsl/ui` Dark SOC package with Cytoscape.js network ring visualization, a 5-tab right operations inspector, a Recharts learning-progress bottom strip, and a governance Settings drawer.

---

## 1. Backend Ops Endpoints (`backend/coordinator_v2/ops_routes.py`)

Mounted on `backend/risk_api.py` (port `8001`) and `backend/coordinator_api.py` (port `8002`) alongside Phase 3–8 routers, plus additive `backend/migrations/central/009_phase10_ops_dashboard.sql` (`shared_to_portal`, `shared_at`, `shared_by` on `CENTRAL.reports`):

| Endpoint | Purpose |
| --- | --- |
| `GET /api/ops/overview` | Computes the 5 KPIs (`active_rings`, `accounts_under_lien`, `funds_protected_inr`, `honeypot_sessions`, `pending_reviews`) and chronological Cytoscape graph (`cross_bank_edges`, active `lien_holds` joined with `transactions`, and `shadow_edges`) |
| `GET /api/ops/cases/{subject_key}` | Resolves `case_id` / `account_token` / `transaction_id` to `BeliefBadge` state, real/held/watch/honeypot escrow balances, `lien_holds` with live `seconds_remaining` expiry countdowns, `honeypot_sessions`, reviews, and reports |
| `GET /api/ops/learning-progress` | Reads `coordinator_policy_experiences`, `shadow_model_evaluations`, `drift_detection_runs`, `model_registry` (`SBI`, `AXIS`, `IOB` metrics & hashes), and `GLOBAL_POLICY_MANAGER` status |
| `POST /api/ops/reports/generate` | Generates a 14-section dossier, renders ReportLab PDF bytes, signs with Ed25519 (`sign_report`), and persists signature + `model_version_hashes` in `CENTRAL.reports` |
| `POST /api/ops/reports/{report_id}/share` | Publishes an Ed25519-signed report to the Evidence Portal (`status='SHARED'`, `shared_to_portal=TRUE`), enforcing RBAC (403 for `investigator`) and logging `REPORT_SHARED_TO_PORTAL` |

---

## 2. Refactored `risk-dashboard/` Architecture (`@adsl/ui` + Cytoscape + Recharts)

- **Shell & 5-KPI Strip (`risk-dashboard/src/App.jsx`):** Uses `<SocShell>` with question *"Which networks are dangerous and what did we do?"*, role selector (`operator`, `bank-admin`, `investigator`, `top-authority`), Settings trigger, and 5 KPI cells (`Active Rings`, `Accounts Under Lien`, `Funds Protected`, `Honeypot Sessions`, `Pending Reviews`).
- **Main 60% (`CytoscapeGraphPanel.jsx`):** Interactive Cytoscape.js graph encoding learned belief by node color (green/amber/red), bank ownership by shape (`SBI` circle, `AXIS` diamond, `IOB` rounded square), honeypot ring marker (red double border halo), dashed amber edges for lien-held flows, dotted crimson vee arrows for `shadow_edges`, and a **Time Slider** (`Replay Ring`) to replay ring expansion chronologically.
- **Right 40% (`OpsInspectorTabs.jsx` — 5 Tabs):**
  - `Case`: Summary, funds in lien/escrow, ticking TTL hold timers, Release/Refund controls, and honeypot session telemetry.
  - `Agent`: Triggers read-only Phase 7 LangGraph investigation (`decision_reasoning`, `recommended_human_action`, evidence gaps, FAISS ring topology matches).
  - `Ask ADSL`: Grounded analyst Q&A with `[case:...]` citations and FAISS RAG matches.
  - `Report`: Generate & Sign, Ed25519 Verify (`/report/verify`), Share to Portal, and Draft PDF download.
  - `Review`: Open review queue + `FRAUD` / `GENUINE` / `UNSURE` adjudication + comment submission triggering replay & shadow evaluation.
- **Bottom Strip (`LearningProgressStrip.jsx`):** Recharts charts showing RL average policy reward & shadow evaluation accuracy over time alongside active `SBI` (GRU) vs `AXIS` (Transformer) vs `IOB` (Autoencoder) `ROC-AUC` & `F1` comparisons.
- **Settings Drawer (`SettingsDrawer.jsx`):** Per-bank model versions & SHA-256 hashes with rollback, Evidently drift check trigger, RL policy counters, and role-restricted `audit_log` view (`top-authority` verified / 403 enforced otherwise).

---

## 3. Verification

- `npm run build` in `risk-dashboard/`: builds cleanly (`457` modules, `4.68 s`).
- `tests/test_phase10_ops_dashboard.py`: 2/2 tests pass covering KPI/Cytoscape graph construction (lien dashed & shadow flows), case detail timers, learning progress telemetry, report generation/signing/verification/sharing, RBAC enforcement, and pinned `React 18.3.1` + `Vite 6.1.0` + `cytoscape` + `recharts`.
