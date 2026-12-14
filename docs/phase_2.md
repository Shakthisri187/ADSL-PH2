# Phase 2: Unified Blinded Simulator & Adaptive Attacker State Machine

## 1. Unified Lifecycle & Blinding Pipeline ([submission_pipeline.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/simulator/submission_pipeline.py))
All three simulator modes (**Manual**, **Automated**, and **Scenario / Attacker**) share `UnifiedSubmissionPipeline.submit_transaction(...)` enforcing:
- **Exact Lifecycle:** `RECEIVED` → `SCORING` → (`ALLOW` → `SETTLED` | `WATCH` → `HELD_WATCH` | `LIEN` → `HELD` | `HONEYPOT` → `HELD_SHADOW`) → `RELEASED` / `REFUNDED`.
- **Delayed Settlement Guarantee:** Receivers are credited for real **only** upon `ALLOW → SETTLED` or explicit `RELEASED`. During `WATCH`, `LIEN`, or `HONEYPOT` holds, sender funds move atomically from `AVAILABLE` to `HOLD_ESCROW` via balanced double-entry `ledger_entries`, while receiver balances stay untouched.
- **Zero Label Leakage:** `build_sanitized_scoring_payload` strips and blocks any ground-truth / scenario / role keys before invoking `scoring_callback`.
- **Sender / Attacker Blinding:** External callers and attacker FSMs see only `SenderObservableOutcome` (`completed | pending | processing | refunded`) — never internal risk scores, hold types, or dispositions.

---

## 2. Three Modes + Mixed Execution ([unified_orchestrator.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/simulator/unified_orchestrator.py), [v2_routes.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/simulator/v2_routes.py))
1. **Manual Mode (`/api/simulator/v2/manual/*` & `/preview`):**
   - Preview sender & receiver customer KYC, persona, devices, and rolling `account_behavior_profile`.
   - Submit single transactions or step through persistent multi-hop chains (`A → B`, then `B → C`) hop-by-hop while watching live decisions.
2. **Automated Mode (`/api/simulator/v2/automated/*`):**
   - Generates background traffic from persona distributions + Indian time-of-day curves (`TIME_OF_DAY_CURVE`), with configurable rate, bank mix, noise ratio, hard-negative ratio (`PAYROLL_FANOUT`, `RENT_COLLECTION`, `BUSINESS_FANIN`, `GENUINE_LARGE_EMERGENCY`), and `start/pause/resume/stop/speed` controls.
3. **Scenario / Attacker Mode ([attacker.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/simulator/attacker.py), [scenario_loader.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/simulator/scenario_loader.py)) & Mixed Mode:**
   - Added 7 versioned (`v1.0`) YAML scenario specs in `backend/simulator/scenarios/`:
     `smurfing_fan_out`, `layered_cross_bank_chain`, `circular_round_tripping`, `mule_herd` (dormant/new account recruitment), `account_takeover_burst`, `scam_push_rapid_onward`, `rapid_cash_out`.
   - Adaptive Attacker FSM reacts when a hop returns `"pending"`: chooses `retry`, `slow_down`, `split_smaller`, `switch_route`, `drop_mule`, or `abort` via pluggable policies (`scripted`, `random_parameter`, or UCB1 `bandit`).
   - Records every decision & observable outcome in central PostgreSQL tables (`simulator_runs`, `attacker_decisions`, `manual_chains` added by [002_phase2_simulator.sql](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/migrations/central/002_phase2_simulator.sql)), writes ground-truth labels strictly into `ground_truth`, and supports deterministic seed-based replay (`/replay/{run_id}`).

---

## 3. Verification Results
- Ran `pytest tests/test_phase2_simulator.py tests/test_phase1_schema_and_generator.py tests/test_phase0_baseline.py -v --tb=short`.
