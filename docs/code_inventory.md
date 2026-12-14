# ADSL Code Inventory & Refactor Audit (`docs/code_inventory.md`)

Generated before Phase 0 code modifications (on top of Phase 1 `adsl_core` + schema foundation). Every file path, line citation, and status reflects direct repository inspection.

---

## 1. Baseline Runtime Status (Verified Pre-Refactor)

| Component | Entry Point | Default Port | Status | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Simulator & Transaction API | `backend/main.py` (`uvicorn main:app`) | `8000` | Working (HTTP 200 `/docs`) | Includes risk, coordinator, xgboost, gnn, investigations, api_v1 routers |
| Bank Risk Monitoring API | `backend/risk_api.py` (`uvicorn risk_api:app`) | `8001` | Working (HTTP 200 `/docs`) | Duplicates several routers from `main.py`; binds `0.0.0.0` in `__main__` |
| Coordinator & ADSL API | `backend/coordinator_api.py` (`uvicorn coordinator_api:app`) | `8002` | Working (HTTP 200 `/docs`) | Houses `/adsl/*` and `/api/v1/*` Phase II routes |
| Live Simulator UI | `frontend/` (`npm run dev`) | `5173` | Working (HTTP 200) | React `^18.3.1`, Vite `^6.1.0` |
| Bank Risk Dashboard UI | `risk-dashboard/` (`npm run dev`) | `5174` | Working (HTTP 200) | React `^19.2.8`, Vite `^8.2.2` (needs pinning to 18.3 / 6) |
| Coordinator / ADSL Dashboard UI | `coordinator-dashboard/` (`npm run dev`) | `5175` | Working (HTTP 200) | React `^19.2.8`, Vite `^8.2.2` (needs pinning to 18.3 / 6) |
| Combined Launcher | `start_all.ps1` / `start_all.bat` | All 6 above | Partially consistent | `.bat` does not delegate cleanly to `.ps1`; missing `--host 127.0.0.1` |

---

## 2. Complete Module & Folder Inventory

| Module / Folder | Purpose & Contents | Works Now? | Verdict | Rationale |
| :--- | :--- | :---: | :---: | :--- |
| `backend/adsl_core/` | Phase 1 shared config, DB pools, structured JSON logging, schemas, HMAC signing, hash-chained audit, double-entry ledger | Yes (6/6 pytest) | **KEEP** | Target shared infrastructure; add `errors.py` and `/health` middleware in Phase 0 |
| `backend/migrations/` | Plain SQL additive migrations (`bank/001_*.sql`, `central/001_*.sql`) tracked via `schema_migrations` | Yes | **KEEP** | Canonical SQL migration path going forward |
| `backend/main.py` | Simulator FastAPI app (Port 8000) | Yes | **REFACTOR** | Migrate to `adsl_core` (logging, request ID, `/health`, error handlers, localhost binding) |
| `backend/risk_api.py` | Bank-level Risk FastAPI app (Port 8001) | Yes | **REFACTOR** | Migrate to `adsl_core`; consolidate toward 3 bank service instances per Master architecture |
| `backend/coordinator_api.py` | Coordinator & ADSL FastAPI app (Port 8002) | Yes | **REFACTOR** | Migrate to `adsl_core`; replace `@app.on_event` deprecated hook with lifespan |
| `backend/adapters/` | Bank adapters (`SBIAdapter`, `AXISAdapter`, `IOBAdapter`), canonical model, HMAC tokenization (`tokenization.py`) | Yes | **REFACTOR** | Preserves separate bank schemas; keep adapters and align with `adsl_core` |
| `backend/api_v1/` | Phase II REST endpoints (`/api/v1/red-team/*`, `/transactions/*`, `/investigations/*`, `/reviews/*`, `/learning/*`, `/reports/*`) | Yes | **REFACTOR** | Good typed route structure; migrate DB/logging/errors to `adsl_core` and remove any rule leakage |
| `backend/blue_team/` | Phase II investigation engine, 7 specialist agents, ML classifier, RL investigation agent, human review learning pipeline, ReportLab PDFs | Yes | **REFACTOR** | Uses Gemini direct client instead of unified `LLMClient` (Ollama default + Gemini optional); migrate DB to `adsl_core` |
| `backend/red_team/` | Adaptive adversarial scenario engine & bandit policy (`engine.py`, `policy.py`, `scenarios.py`) | Yes | **REFACTOR** | Solid Python simulation foundation; migrate DB connections to `adsl_core` and integrate persona generator |
| `backend/simulator/` | Account manager, balance manager, `lifecycle_pipeline.py`, `persona_generator.py`, `normal_transaction_generator.py`, `patterns_heldout.py`, etc. | Yes | **REFACTOR** | Keep `persona_generator.py` & `patterns_heldout.py`; remove rule-based thresholds inside `lifecycle_pipeline.py`; deprecate duplicate files |
| `backend/risk_engine/` | 8 rule-based heuristic calculators (`calculators.py`), linear/nonlinear booster (`aggregator.py`), static `account_risk_profile.py` | Yes (legacy rules) | **REWRITE** | Pure hand-coded rule-based scoring (`amount_risk`, `velocity_risk`, `timing_risk`, etc.). Preserve on `baseline-rules`; replace in live path with learned features/models |
| `backend/coordinator/` | Multi-bank consensus (`decision_engine.py`, `adsl_service.py`, `config.py`), SQLite `coordinator.db`, `monitoring_manager.py`, `mule_network_manager.py` | Yes | **REWRITE** | Uses hardcoded `DECISION_THRESHOLDS`, `SYNERGY_RULES`, score cutoffs `30/50/60/85/95`, and SQLite store instead of PG central tables |
| `backend/network_monitoring/` | NetworkX graph engine, `fund_provenance.py`, `lien_layer.py`, rule-based `ppo_decision_engine.py` & `rl_investigation_engine.py` | Yes | **REFACTOR / REWRITE** | Keep `graph_engine.py` & `fund_provenance.py`; `ppo_decision_engine.py` & `rl_investigation_engine.py` are actually hardcoded `if/else` rules (`REWRITE`) |
| `backend/xgboost_risk/` | XGBoost regressor + rule thresholds (`config.py`, `predictor.py`, `combination_engine.py`, `autonomous_learner.py`) | Yes | **REFACTOR** | Master rule: keep XGBoost only as an **ablation baseline**; remove `score_to_risk_level`/`score_to_decision` rule cutoffs from live path |
| `backend/gnn_detection/` & `backend/gnn_detection_v3/` | PyTorch Geometric GATv2 & Edge-GATv2 models, trainers, dataset builders, explainability | Yes | **REFACTOR** | Keep GNN model logic; remove `GNN_TRIGGER_SCORE_THRESHOLD = 31.0` & `LABEL_THRESHOLDS` rule-derived labels (`gnn_detection/config.py`) |
| `backend/adsl_opt/` & `backend/novelty/` | Unified EdgeGAE novelty detector (`unified_model.py`, `unified_predictor.py`) & unsupervised baselines (`LOF`, `IF`, `OCSVM`, `AE`, `GAE`) | Yes | **REFACTOR** | Good learned anomaly/novelty pipeline; replace fixed `>= 65.0 / >= 38.0` label cutoffs in `unified_predictor.py` with calibrated posteriors |
| `backend/investigations/` | Earlier LangGraph + Gemini + PG investigation/memory/PDF module alongside `blue_team/` | Yes | **REFACTOR** | Consolidate overlap with `backend/blue_team/` and route LLM calls through single `LLMClient` adapter |
| `backend/phase2/` | Master Phase II PostgreSQL DDL (`schema.py`, `migrate_phase2_master.py`) | Yes | **REFACTOR** | Consolidate DDL into `backend/migrations/central/*.sql` tracked by `adsl_core.db` |
| `backend/database/` | `create_databases.py`, `populate_databases.py`, `migrate_and_seed.py`, `apply_phase1_migrations.py`, `db_connection.py` | Yes | **KEEP / REFACTOR** | Keep `apply_phase1_migrations.py`; legacy `populate_databases.py` superseded by `simulator/persona_generator.py` |
| `backend/scripts/` | 24 ad-hoc setup/fix/verify scripts (`fix_data.py`, `fix_feedback.py`, `fix_transactions.py`, etc.) | Mixed | **REFACTOR / DELETE** | Keep `verify_databases.py`; deprecate one-off repair scripts once migrations cover schema |
| `backend/tests/` | 7 active test modules + 4 broken legacy `app.services.*` test modules | 34 pass / 2 fail / 4 error | **REFACTOR / DELETE** | Fix 2 Starlette `.routes` assertions; mark 4 `app.services` dead tests for `DELETE`; add test DB fixtures |
| `backend/test_flagged.py`, `backend/test_local_graph.py`, `test_apis.py` | Ad-hoc top-level scripts using `requests` against hardcoded ports | Unmanaged | **DELETE** | Move coverage into proper `pytest` tests |
| `frontend/` | React 18.3 + Vite 6 Live Transaction Simulator Console | Yes | **REFACTOR** | Standardize naming (`Simulator Console`), add Tailwind/Recharts/Cytoscape where needed, pin exact `18.3.1` & `6.1.0` |
| `risk-dashboard/` | Bank-Level Risk Dashboard (React 19.2.8 + Vite 8.2.2) | Yes | **REFACTOR** | Downgrade & pin React `18.3.1` and Vite `6.1.0`; align naming (`ADSL Ops` / Bank console) |
| `coordinator-dashboard/` | Coordinator & Phase II Console (React 19.2.8 + Vite 8.2.2) + stray `test_*.py` | Yes | **REFACTOR** | Downgrade & pin React `18.3.1` and Vite `6.1.0`; remove/move stray `test_*.py`; keep Evidence Portal / ADSL Ops views |
| `paper/` | Benchmark scripts, figures, LaTeX tables, experiment runners | Yes | **KEEP** | Research paper reproduction scripts; keep isolated from runtime |

---

## 3. Duplicates & Dead Code

### Duplicates
1. **PostgreSQL Connection Helpers (3 copies prior to Phase 1):**
   - `backend/database/db_connection.py` (now migrated to `adsl_core.config`)
   - `backend/simulator/db.py` (lines 15–40: manual `load_dotenv` + `psycopg2.connect`) — **REFACTOR** to `adsl_core.db`
   - `backend/simulator/db_connection.py` (lines 19–45: duplicate `get_bank_connection`) — **DELETE** after migrating callers to `adsl_core.db`
2. **Behaviour History Updaters (2 copies):**
   - `backend/simulator/behaviour_history_updater.py` vs `backend/simulator/behaviour_updater.py` (lines 1–271) — **DELETE** duplicate once Phase 2+ routes use `account_behavior_profile` / single updater.
3. **Transaction Execution Engines (2 copies):**
   - `backend/simulator/transaction_engine.py` vs `backend/simulator/lifecycle_pipeline.py` — duplicate risk/coordinator execution paths.
4. **Investigation Orchestrators (2 parallel modules):**
   - `backend/investigations/` (`agents.py`, `graph_workflow.py`, `memory_service.py`, `report_service.py`) vs `backend/blue_team/` (`agents.py`, `investigation_engine.py`, `actions_and_reports.py`). Both query Postgres directly and call `google-genai` independently.
5. **FastAPI Router Mounting Across 3 Apps:**
   - `main.py`, `risk_api.py`, and `coordinator_api.py` re-mount overlapping routers (`risk_router`, `coordinator_router`, `gnn_router`, `network_router`, `investigations_router`).

### Dead / Broken Code
1. **`backend/tests/test_api.py` (lines 1–86), `test_scenarios.py` (lines 1–28), `test_simulation_clock.py` (lines 1–25), `test_topology_generator.py` (lines 1–87):** Import removed SQLAlchemy `app.main`, `app.database`, `app.services.*` and missing `pytest_asyncio` (`ModuleNotFoundError`). Verdict: **DELETE**.
2. **`backend/adsl.db` (SQLite):** Legacy SQLAlchemy database corresponding to the removed `app.*` backend. Verdict: **DELETE** once confirmed unused.
3. **`coordinator-dashboard/test_graph_api.py`, `test_multi_graphs.py`, `test_requests.py`:** Stray ad-hoc scripts inside a frontend directory. Verdict: **DELETE**.
4. **`backend/test_flagged.py` (lines 1–12), `backend/test_local_graph.py` (lines 1–23), `test_apis.py`:** Manual print scripts outside `tests/`. Verdict: **DELETE**.
5. **One-off repair scripts (`backend/scripts/fix_data.py`, `fix_feedback.py`, `fix_transactions.py`):** Ad-hoc historical patches. Verdict: **DELETE** / archive check before final cleanup.

---

## 4. Hardcoded Risk Thresholds & Rule-Based Risk Logic (Exact File & Line Numbers)

All items below violate the Master target ("NO hand-coded risk thresholds, rule-based risk scores, or static risk levels in the final live path") and are preserved on branch `baseline-rules` while scheduled for `REWRITE`/`REFACTOR`:

| File | Exact Lines | Rule / Hardcoded Threshold Description | Target Verdict |
| :--- | :--- | :--- | :---: |
| `backend/risk_engine/calculators.py` | L9–L300+ (`L9, L56, L97, L135, L170, L202, L237, L266`) | 8 hand-crafted heuristic rule functions (`calculate_amount_risk`, `velocity_risk`, `behaviour_deviation_risk`, `device_risk`, `location_risk`, `counterparty_risk`, `timing_risk`, `network_pattern_risk`) | **REWRITE** |
| `backend/risk_engine/aggregator.py` | L20–L31, L34–L42, L96–L125 | Fixed `RISK_WEIGHTS` sum (`0.18, 0.18, 0.14, 0.17, 0.12, 0.08, 0.08, 0.05`), `score_to_level` (`<=30 / <=55 / <=75`), hardcoded synergy multiplier (`>=50`, `>=70`, `>=80`, `*1.5`) | **REWRITE** |
| `backend/coordinator/config.py` | L10–L16, L26–L33, L36–L67 | `DECISION_THRESHOLDS` (`30 / 50 / 85 / 95`), `COORDINATOR_WEIGHTS` (`0.50 / 0.50`), `SYNERGY_RULES` (`80 / 60 / 40`), `score_to_risk_level`, `score_to_decision` | **REWRITE** |
| `backend/coordinator/decision_engine.py` | L39–L58, L84–L90 | Hardcoded `if/elif` synergy escalation (`s_score >= 80.0 and r_score >= 80.0`) & `xgb_score >= 65.0` cutoff | **REWRITE** |
| `backend/coordinator/adsl_service.py` | L238, L328–L332, L351–L405, L420 | Fixed tiered processing: `<= ALLOW_THRESHOLD and sender_risk_score < 70`, `> 60.0 or gnn_mule_prob >= 0.40 -> HONEYPOT`, `<= 30.0 -> genuine_receiver` | **REWRITE** |
| `backend/coordinator/monitoring_manager.py` | L166–L175 | Hardcoded rule escalation (`new_risk_score > 60.0 -> HONEYPOT`) and genuine resolution (`new_risk_score <= 30.0`) | **REWRITE** |
| `backend/coordinator/mule_network_manager.py` | L441–L447 | Fixed risk bucket cutoffs (`r_score >= 80.0`, `>= 50.0`) | **REWRITE** |
| `backend/network_monitoring/config.py` | L67–L83, L92–L105 | `ALLOW_THRESHOLD=30.0`, `MONITOR_THRESHOLD=50.0`, `REVIEW_THRESHOLD=70.0`, `RESTRICT_THRESHOLD=85.0`, `FREEZE_THRESHOLD=95.0`, `DECISION_TO_STATUS`, fixed `network_escalation_score_threshold=72.0` | **REWRITE** |
| `backend/network_monitoring/ppo_decision_engine.py` | L90–L104 | Disguised "PPO Engine": `if/elif` rule thresholds (`combined_risk_score >= 95.0`, `>= 85.0`, `>= 65.0`, `>= 35.0`) instead of a trained policy | **REWRITE** |
| `backend/network_monitoring/rl_investigation_engine.py` | L145–L176 | Hardcoded `if/elif` thresholds (`network_risk_score >= 85.0`, `max_mule_probability >= 0.82`, `< 40.0`, `>= 50.0`) | **REWRITE** |
| `backend/gnn_detection/config.py` | L72–L90, L94–L110 | `GNN_RISK_THRESHOLDS` (`30/60/80`), `risk_score_to_level`, `COMBINED_RISK_WEIGHTS` (`0.30/0.40/0.30`), `GNN_TRIGGER_SCORE_THRESHOLD = 31.0`, `LABEL_THRESHOLDS` (rule-based auto-labeling) | **REFACTOR** |
| `backend/gnn_detection/explainability.py` | L147–L153 | Fixed level formatting (`gnn_risk_score >= 81`, `>= 61`) | **REFACTOR** |
| `backend/xgboost_risk/config.py` | L28–L76 | `LOW_MAX=30.0`, `MEDIUM_MAX=60.0`, `HIGH_MIN=60.1`, `FLAG_THRESHOLDS`, `score_to_risk_level`, `score_to_decision` | **REFACTOR** (ablation only) |
| `backend/xgboost_risk/predictor.py` | L127–L145, L189–L211, L257 | Hardcoded rule fallbacks & score cutoffs (`risk_score <= 30.0`, `>= 60.0`, `turnover_ratio <= 0.35`, `amt_vs_avg >= 2.0`) | **REFACTOR** |
| `backend/simulator/lifecycle_pipeline.py` | L291, L306, L326–L329, L402, L441 | Hardcoded cutoffs gating GNN, honeypot, and genuine-receiver boundary (`effective_score > 60.0`, `> 30.0`, `r_risk_score <= 30.0`) | **REFACTOR** |
| `backend/simulator/transaction_engine.py` | L317–L324 | Legacy threshold rules (`comb_score >= 65.0`, `>= 35.0`) | **DELETE / REWRITE** |
| `backend/adsl_opt/unified_predictor.py` | L336–L344 | Static score cutoffs (`unified_score >= 65.0`, `>= 38.0`) | **REFACTOR** |
| `backend/investigations/agents.py` | L474 | Conflict heuristic cutoff (`beh_score < 30.0`, `max_xgb >= 65.0`) | **REFACTOR** |
