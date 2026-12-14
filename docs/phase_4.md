# Phase 4: Refactored Money-Safety Layer (LIEN, WATCH, HONEYPOT & Immutable Transitions)

## 1. Summary
Refactored legacy in-memory lien and inline escrow logic into a centralized, PostgreSQL-backed, double-entry money-safety architecture inside `backend/safety_layer/` with internal suspense accounts, credit-with-lien `WATCH` exposure caps, illusory `HONEYPOT` shadow-ledger routing across banks, and an append-only database-enforced immutable transition log.

---

## 2. Database Migrations
1. [002_phase4_money_safety.sql](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/migrations/bank/002_phase4_money_safety.sql) (applied to `sbi_db`, `axis_db`, `iob_db`, and `adsl_test_db`):
   - Extended `ledger_entries_ledger_bucket_check` with `INTERNAL_SUSPENSE` and `SHADOW_LEDGER`.
   - Added non-negative safety balance & lock columns on `accounts`: `watch_credited_balance`, `honeypot_illusory_balance`, `is_honeypot_trapped`, `account_lien_blocked`.
   - Extended `lien_holds` with `suspense_account_id`, `receiver_bank`, `receiver_account_id`, `hold_scope`, `max_exposure_cap`, `watch_duration_seconds`, `blocks_withdrawal`, `blocks_transfer`, `control_owner`.
   - Added `shadow_ledger_entries` for isolated attacker onward telemetry.
   - Added `safety_state_transitions` with `BEFORE UPDATE OR DELETE` trigger (`prevent_safety_transition_mutation`) enforcing row-level immutability.
2. [004_phase4_safety_transitions.sql](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/migrations/central/004_phase4_safety_transitions.sql) (applied to central `postgres` and `adsl_test_db`):
   - Extended `shadow_edges` with `edge_kind`, `parent_transaction_id`, `is_cross_bank`.
   - Added central `safety_state_transitions` mirror with immutability trigger (`prevent_central_safety_transition_mutation`).

---

## 3. Core Mechanisms Implemented (`backend/safety_layer/`)

### A. LIEN (`HELD`, `RELEASED_TO_RECEIVER`, `REFUNDED_TO_SENDER`, `EXPIRED_REFUND`)
- Moves held funds via atomic double-entry (`DEBIT AVAILABLE`, `CREDIT INTERNAL_SUSPENSE`) into per-bank system suspense accounts (`SUSPENSE_SBI`, `SUSPENSE_AXIS`, `SUSPENSE_IOB`).
- Enforces both withdrawal (`withdraw_funds`) and transfer (`submit_transaction`) blocking on held exposure and account-level lien locks (`account_lien_blocked`).
- Enforces exclusive authority in `MoneySafetyControlService`: non-control actors attempting `release_to_receiver` or `refund_to_sender` raise `AuthorizationError` (`HTTP 403`).
- Expired holds default automatically to `EXPIRED_REFUND` via double-entry reversal back into sender `AVAILABLE` balance.

### B. WATCH (`HELD_WATCH` Credit-with-Lien + Exposure Cap + Learned Duration)
- Moves real funds to internal suspense while crediting `accounts.watch_credited_balance` on the receiver so the receiver observes `displayed_balance = real_available_balance + watch_credited_balance`.
- `withdrawable_balance` remains strictly `real_available_balance`; attempts by the receiver to withdraw or transfer against watch-locked funds are blocked (`ValidationError`).
- Supports configurable policy `watch_duration_seconds` bounded within `[1, 86400]`s and enforces a hard `max_watch_exposure_cap` (default `500_000`), fail-safe escalating excess watch requests to strict `LIEN` (`HELD`).
- Reversal/expiry (`EXPIRED_REFUND`, `REFUNDED_TO_SENDER`) reverses receiver `watch_credited_balance` and refunds sender via suspense double-entry.

### C. HONEYPOT (`HELD_SHADOW` → `SHADOW_ROUTED` + Cross-Bank Ring Extension)
- Diverted transfers place real sender funds into `SUSPENSE_{BANK}` while incrementing receiver `honeypot_illusory_balance` and setting `is_honeypot_trapped = TRUE` (real `current_balance` never increases).
- Any onward transfer or ATM withdrawal attempted from a trapped account is intercepted by `MoneySafetyControlService.check_outflow_or_trap` and routed via `route_onward_to_shadow_ledger` into `shadow_ledger_entries` and central `shadow_edges` with timestamps (`SHADOW_ONWARD`), extending `get_extended_ring_graph` and `GLOBAL_NETWORK_GRAPH` across banks (`SBI ↔ AXIS ↔ IOB`) with **zero real balance mutation**.

---

## 4. Integration & Verification
- Integrated into [ledger.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/adsl_core/ledger.py), [submission_pipeline.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/simulator/submission_pipeline.py), [lien_layer.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/network_monitoring/lien_layer.py), [main.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/main.py) (port `8000`), and [coordinator_api.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/coordinator_api.py) (port `8002`).
- Verified across Phases 0–4:
  ```powershell
  .\venv\Scripts\pytest.exe tests\test_phase4_money_safety.py tests\test_phase3_bank_models.py tests\test_phase2_simulator.py tests\test_phase1_schema_and_generator.py tests\test_phase0_baseline.py -v --tb=short
  ```
  Result: **`26 passed, 1 warning in 19.57s`** (including double-entry conservation across every transition, timeout `EXPIRED_REFUND` refunds, blocked LIEN/WATCH withdrawals & transfers, control-service exclusivity, zero real balance mutation under cross-bank shadow routing, 3-bank cycle discovery in `shadow_edges`, and DB-trigger immutability enforcement on `safety_state_transitions`).
