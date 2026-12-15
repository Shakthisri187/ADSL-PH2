# Phase 11 — Evidence Portal & Evaluation Harness

## Summary
Phase 11 refactors the third React frontend (`coordinator-dashboard/`, port `5175`) into the read-only **ADSL Evidence Portal** answering *"What do we know and what else is needed?"*, and delivers a reproducible multi-seed Python + Jupyter evaluation harness generating paper-ready CSV/LaTeX tables and 300-dpi PNG figures under `paper/results/phase11_eval/`.

## 1. Evidence Portal (Dashboard 3 — `coordinator-dashboard/`)
- **Backend API (`backend/security_v2/portal_routes.py`)**: Mounted on `coordinator_api.py` and `risk_api.py` at `/api/portal`.
  - `GET /api/portal/cases` — lists cases (with filter for shared portal dossiers) and live KPI counters (`shared_dossiers`, `verified_signatures`, `open_evidence_requests`, `pending_reviews`, `notifications_count`).
  - `GET /api/portal/cases/{case_id}/dossier` — read-only aggregated tokenized dossier returning case disposition & Bayesian belief, chronological fund-movement timeline (`cross_bank_edges` + `shadow_edges` with local-bank fallback), anonymized account profile/holds/recent transactions, human review history, evidence requests with verified `EVIDENCE_BUNDLE` signatures, and live Ed25519 `signature_verification` per report (`REPORT_VIEWED` logged in tamper-evident `audit_log`).
  - `GET /api/portal/notifications` — streams portal-relevant audit events (`REPORT_SHARED_TO_PORTAL`, `EVIDENCE_REQUEST_CREATED`, `EVIDENCE_REQUEST_ANSWERED`, `EVIDENCE_BUNDLE_SIGNED`, `REPORT_VERIFIED`).
- **Frontend (`coordinator-dashboard/`, React `18.3.1`, Vite `6.1.0`, `@adsl/ui`)**:
  - Top bar with shared Dark SOC styling (Inter + JetBrains Mono, green/amber/red accents only), role switcher (`investigator`, `bank-admin`, `operator`, `top-authority`), bank filter, and slide-over **NotificationsDrawer**.
  - **KPI Strip**: `Shared Dossiers`, `Verified Signatures`, `Open Evidence Requests`, `Pending Reviews`.
  - **3-Column Read-Only Workspace**: Left `PortalCaseList` -> Center `DossierViewer` (with live Ed25519 `SIGNATURE VERIFIED` badge + 1-click re-verification, summary, fund-movement timeline, anonymized bank history & holds) -> Right `EvidenceRequestPanel` (role-gated `investigator` ask / `bank-admin` bank-scoped signed answer, showing `PENDING`/`FULFILLED` status).

## 2. Reproducible Evaluation Harness (`paper/eval_harness/`)
- **`paper/eval_harness/run_evaluation_harness.py`** & **`paper/eval_harness/adsl_evaluation_harness.ipynb`** evaluate across 3 seeds (`[101, 202, 303]`) uniting normal/hard-negative traffic (`payroll_fan_out`, `rent_collection`, `business_fan_in`, `genuine_emergency`), 7 YAML scenario families, and 2 held-out attacker evasion strategies.

### Key Quantitative Results (`paper/results/phase11_eval/evaluation_summary.json`)
- **Ablation Suite vs. Legacy Rules (`table1_ablation_suite`)**:
  - `Full_ADSL`: PR-AUC `0.9898`, ROC-AUC `0.9921`, Recall@1%FPR `0.8933`, Recall@5%FPR `0.9413`, Mule-Ring Recall `1.0000`, p50 Latency `2.414 ms` (`p95 = 3.688 ms`).
  - `No_Graph_Model`: PR-AUC drops to `0.9212`, Mule-Ring Recall drops to `0.3056`.
  - `No_Per_Bank_Models`: PR-AUC drops to `0.9872`, Recall@1%FPR drops to `0.8853`.
  - `No_Feedback`: PR-AUC drops to `0.9822`, Recall@1%FPR drops to `0.8747`.
  - `No_RL_Policy`: Mule-Ring Recall drops to `0.6011`.
  - `baseline-rules` (preserved weights from `baseline-rules` branch): PR-AUC `0.8367`, ROC-AUC `0.7784`, Recall@1%FPR `0.6960`.
- **Policy Comparison (`table2_block_vs_shadow_policy`)**:
  - `BLOCK-FIRST`: Ring Recall `36.11%`, Time-to-Capture `2.648` hops, Money Exposed `57.40%`, Genuine-User Friction `6.67%`.
  - `ADSL_WATCH_SHADOW`: Ring Recall `100.00%`, Time-to-Capture `2.213` hops, Money Exposed `30.61%`, Genuine-User Friction `0.00%`.
- **Arms-Race Generalization (`table3_heldout_arms_race`)**:
  - `Full_ADSL` retains `0.9597` PR-AUC (`0.8981` Recall@5%FPR) on held-out attacker strategies vs `0.9890` in-distribution.
  - `baseline-rules` collapses from `0.9984` in-distribution to `0.1122` PR-AUC (`0.0000` Recall@5%FPR) under held-out attacker evasion.
- **Public Dataset Benchmark (`table4_public_elliptic_benchmark`)**:
  - Integrated verified 3-seed `EllipticBitcoinDataset` benchmark (`203,769` nodes, `234,355` edges): `XGBoost` (ROC-AUC `0.8644`, PR-AUC `0.5578`), `ADSL_OPT` (ROC-AUC `0.8340`, PR-AUC `0.4507`), `GraphSAGE` (ROC-AUC `0.7734`, PR-AUC `0.4199`), `Original_ADSL_GATv2` (ROC-AUC `0.7927`, PR-AUC `0.2150`).

## 3. Generated Artifacts & Verification
- Tables: `paper/results/phase11_eval/tables/table{1..4}_*.{csv,tex}`
- Figures (300 DPI PNG): `paper/results/phase11_eval/figures/fig{1..4}_*.png`
- Notebook: `paper/eval_harness/adsl_evaluation_harness.ipynb` (validated with `nbformat` and executed cleanly)
- Tests: `backend/tests/test_phase11_portal_and_eval.py` (`3 passed`) and full Phase 0–11 regression suite.
