# Phase 1: Additive Multi-Bank Schemas, `adsl_core`, Safety Invariants & Persona Data Generator

## 1. Shared Core (`backend/adsl_core/`)
Introduced a shared, zero-ORM Python package for common infrastructure:
- `adsl_core/config.py`: Unified `ADSLSettings` reading `backend/.env` (database DSNs, HMAC tokenization secret, LLM provider settings).
- `adsl_core/db.py`: `psycopg2.pool.ThreadedConnectionPool` registry (`SBI`, `AXIS`, `IOB`, `CENTRAL`) and idempotent plain SQL migration runner tracked via `schema_migrations`.
- `adsl_core/logging.py`: Structured JSON logging with `contextvars` `request_id` correlation.
- `adsl_core/signing.py`: Deterministic HMAC-SHA256 account tokenization (`TOK_{BANK}_{12HEX}`) and canonical SHA-256 hashing.
- `adsl_core/audit.py`: Tamper-evident hash-chained `audit_log` writer (`pg_advisory_xact_lock` serialized) and full-chain integrity verifier (`verify_audit_chain`).
- `adsl_core/schemas.py`: Typed Pydantic v2 models for bank entities, central governance tables, and ground truth.
- `adsl_core/ledger.py`: Double-entry settlement (`SUM(DEBIT) == SUM(CREDIT)`), non-negative balance enforcement, hold placement (`LIEN` / `WATCH` / `HONEYPOT`), TTL hold expiration defaulting to refund (`expire_due_holds_to_refund`), and incremental `account_behavior_profile` rolling updates.

Migrated `backend/database/db_connection.py` and `backend/adapters/tokenization.py` to delegate to `adsl_core`.

---

## 2. Additive SQL Migrations (Non-Destructive)
Applied via `backend/database/apply_phase1_migrations.py`:
- **Per-bank migration (`backend/migrations/bank/001_phase1_bank_schema.sql`):**
  - Preserved all 11 existing tables and 1,000 existing accounts + historical transactions per bank.
  - Added tables: `customers`, `devices`, `account_behavior_profile`, `lien_holds`, `ledger_entries`, `honeypot_sessions`, `schema_migrations`.
  - Extended `accounts` (`customer_id`, `persona`, `kyc_tier`, `held_balance >= 0`, `is_dormant`, `opened_at`, `last_activity_at`) and `transactions` (`channel`, `ts`, `counterpart_token`, `device_id`, `lifecycle_state`, `correlation_id`, `persona_scenario`, `seed_tag`).
- **Central migration (`backend/migrations/central/001_phase1_central_schema.sql`):**
  - Added `cross_bank_edges` (HMAC-SHA256 tokenized), `shadow_edges`, `cases`, `reviews`, `model_registry`, `audit_log`, `reports`, `evidence_requests`, and strictly separated `ground_truth` table (never read during model inference).

---

## 3. Seeded 6-Month Persona Data Generator (`backend/simulator/persona_generator.py`)
Generated reproducible 180-day history (`seed=20261214`, `seed_tag="P1_SEED_20261214"`) across 6 personas (`salaried`, `student`, `merchant`, `pensioner`, `freelancer`, `small_business`) with seasonality (salary days 1–5, weekends, festival spikes), recurring payees, emergency spikes, dormant/new accounts, and hard negatives (`PAYROLL_FANOUT`, `RENT_COLLECTION`, `BUSINESS_FANIN`, `GENUINE_LARGE_EMERGENCY`):

| Bank | Character Profile | Total Accounts (`+P1`) | Salaried/Pensioner Share | Business/Merchant Share | New Account Share | Avg Amount (INR) | UPI Share | Cash-Like Share | Balanced `ledger_entries` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SBI` | Large retail, salaried/pension, frequent low-value | 1,140 (`+140`, 13 dormant) | 62.86% | 10.71% | 7.86% | 5,727.76 | 55.04% | 4.90% | 36,112 |
| `AXIS` | Young urban digital, high UPI, bursty, many new | 1,095 (`+95`, 6 dormant) | 29.47% | 17.89% | 44.21% | 6,898.81 | 84.36% | 1.15% | 24,806 |
| `IOB` | Regional, smaller volume, merchant/cash heavy | 1,065 (`+65`, 6 dormant) | 27.69% | 64.62% | 9.23% | 49,039.20 | 21.91% | 31.60% | 14,064 |

- Central DB: `13,860` HMAC-tokenized `cross_bank_edges`; `ground_truth` holds `23,586` routine genuine, `330` hard-negative genuine, and `15` synthetic mule records; `audit_log` hash chain verified intact.

---

## 4. Verification Results
- Ran `pytest tests/test_phase1_schema_and_generator.py -v --tb=short`: **6 passed in 0.64s** covering schema preservation, double-entry conservation & non-negative balances, live settlement + `account_behavior_profile` rolling updates + hold-timeout default refund, SHA-256 audit log tamper detection, inter-bank character differentiation, hard-negative/ground-truth isolation, and seed determinism.
