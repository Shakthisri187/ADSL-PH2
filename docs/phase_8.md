# Phase 8 — Hash-Chained Audit Log, Ed25519 Signing, RBAC & Evidence-Request Workflow

**Status:** Complete (4/4 Phase 8 tests passing, full Phases 0–8 suite verified)  
**Scope:** Harden ADSL with a trigger-enforced SHA-256 hash-chained audit log across all accesses, decisions, safety actions, labels, and report views; Ed25519 signing & `/report/verify` for reports, model assessments, evidence bundles, and model-version hashes; 4-role RBAC (`operator`, `bank-admin`, `investigator`, `top-authority`); and the investigator → bank-admin evidence-request workflow.

---

## 1. Key Deliverables

| Component | Path | Responsibility |
| --- | --- | --- |
| Central SQL Migration | `backend/migrations/central/008_phase8_security_audit_ed25519.sql` | Adds `trg_prevent_audit_log_mutation` (`BEFORE UPDATE OR DELETE` trigger on `CENTRAL.audit_log`), `actor_role` column, `signing_keys`, `signed_artifacts`, signature/model-hash columns on `reports` & `coordinator_v2_decisions`, and workflow extensions on `evidence_requests` |
| RBAC Context & Guards | `backend/adsl_core/rbac.py` | Implements `operator`, `bank-admin`, `investigator` (strict read-only except read/verify/asking evidence requests), and `top-authority` (exclusive full `audit_log` access & verification); logs `RBAC_ACCESS_DENIED` to `CENTRAL.audit_log` on any HTTP 403 violation |
| Hash-Chained Audit Extension | `backend/adsl_core/audit.py` | Records `actor_role`, exposes `verify_audit_log_status()` (hash chain recomputation + trigger active check) and `fetch_audit_log_entries()` |
| HTTP Middleware Wiring | `backend/adsl_core/http.py` | Binds `X-ADSL-Role` / `X-ADSL-Actor` / `X-ADSL-Bank`, enforces route-level RBAC cleanly, and writes `REPORT_VIEWED` / `API_ACCESS_*` audit entries |
| Ed25519 Signer & Verifier | `backend/security_v2/ed25519_signer.py` | Generates/loads Ed25519 keypair (`ADSL_ED25519_PRIVATE_KEY_PEM` or gitignored `backend/.keys/adsl_ed25519_private.pem`), stores public key in `signing_keys`, snapshots `collect_model_version_hashes()`, signs `REPORT` / `MODEL_ASSESSMENT` / `EVIDENCE_BUNDLE`, and fails verification on any single-byte modification |
| Evidence-Request Workflow | `backend/security_v2/evidence_workflow.py` | `create_evidence_request` (`investigator` only) and `answer_evidence_request` (bank-scoped `bank-admin` only -> gathers anonymized bank facts + signed `EVIDENCE_BUNDLE` + full audit trail) |
| API Routers | `backend/security_v2/api_routes.py` | Exposes `POST /report/verify`, `/api/security/report/verify`, `/assessments/sign`, `/assessments/verify`, `/bundles/verify`, `/model-hashes`, `/public-key`, `/audit-logs`, `/audit-logs/verify`, and `/evidence-requests/*` across services |
| Integration Hooks | `coordinator_v2/orchestrator.py`, `investigations_v2/agent_graph.py`, `investigations/report_service.py`, `learning_review/review_service.py` | Automatically signs persisted coordinator model assessments (with model-version hashes), draft PDF dossiers, Phase 6 extended reports, and legacy forensic reports |

---

## 2. Role Permissions Matrix

| Capability | `operator` | `bank-admin` | `investigator` | `top-authority` |
| --- | :---: | :---: | :---: | :---: |
| Run simulator, scoring & operational workflows | Yes | Yes | No (403) | Read-only oversight |
| Read cases, graphs, reports, agent queries & `/report/verify` | Yes | Yes | Yes (read-only) | Yes |
| Mutate holds (`/api/safety/...`), submit labels, or sign reports | Yes | Yes | **No (403)** | Read/Approve |
| Approve forensic reports (`/report/approve`) | No (403) | Yes | No (403) | Yes |
| Create evidence requests (`POST /api/security/evidence-requests`) | No (403) | No (403) | **Yes** | No (403) |
| Answer evidence requests (`POST .../answer`) | No (403) | **Yes (bank-scoped)** | No (403) | No (403) |
| Full `audit_log` view & `/audit-logs/verify` | No (403) | No (403) | No (403) | **Yes** |

---

## 3. Verification (`tests/test_phase8_security_audit_ed25519.py`)

- `test_tampering_log_row_breaks_verification` — Verifies DB trigger rejects `UPDATE` on `audit_log`; simulates out-of-band storage tamper (`DISABLE TRIGGER` -> 1-byte payload change -> `ENABLE TRIGGER`) and confirms both `verify_audit_chain` and `/api/security/audit-logs/verify` detect the exact `audit_id` mismatch.
- `test_rbac_roles_enforced_strictly` — Confirms non-`top-authority` access to `/api/security/audit-logs*` returns 403 + `RBAC_ACCESS_DENIED`; confirms `investigator` is blocked (403) from all mutating endpoints; confirms `operator` cannot approve reports or answer evidence requests.
- `test_ed25519_single_byte_tampering_breaks_verification` — Verifies Ed25519 signatures + embedded `model_version_hashes` on `MODEL_ASSESSMENT`, ReportLab PDF dossier (`/report/verify`), and extended JSON report; proves flipping 1 byte in JSON payload, PDF bytes, signature, or `composite_sha256` immediately breaks verification.
- `test_evidence_request_workflow_and_full_audit_coverage` — End-to-end `investigator` asks -> cross-bank/investigator answers rejected (403) -> matching `bank-admin` answers with signed `EVIDENCE_BUNDLE` -> 1-byte bundle tamper detected -> `top-authority` confirms all lifecycle, safety, review, signing, access, and denial actions in `audit_log`.
