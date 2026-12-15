# Phase 7 — Read-Only LangGraph Investigator Agent, Local FAISS RAG & Topology Matching

**Status:** Complete (6/6 Phase 7 tests passing, 0 regressions across Phases 0–6)  
**Scope:** Refactor LangGraph investigator reasoning onto a single unified `LLMClient` adapter (Ollama default, Gemini via env var), enforce strict read-only tool guardrails outside the real-time transaction path, index reviewed cases and fraud-typology documents in local FAISS RAG, support FAISS nearest-neighbor ring topology matching, and export ReportLab draft forensic dossiers.

---

## 1. Key Deliverables

| Component | Path | Responsibility |
| --- | --- | --- |
| Unified LLM Adapter | `backend/adsl_core/llm.py` | `LLMClient` & `GLOBAL_LLM_CLIENT`: Ollama by default (`ADSL_LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`), Gemini optional (`ADSL_LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, `GEMINI_MODEL`), Pydantic structured output validation, offline evidence-grounded fallback |
| Legacy Adapter Shim | `backend/investigations/llm_client.py` | Routes legacy `GeminiClient` / `GLOBAL_GEMINI_CLIENT` calls through `adsl_core.llm.GLOBAL_LLM_CLIENT` without breaking existing `investigations/agents.py` or `investigations/report_service.py` |
| Fraud Typology Corpus | `backend/data/fraud_typologies/` | 5 structured Markdown typology guides (`01_smurfing_fan_out.md`, `02_layered_cross_bank_mule_chain.md`, `03_circular_round_tripping.md`, `04_mule_herd_dormant_reactivation.md`, `05_unwitting_vs_witting_mule.md`) |
| Local FAISS RAG Index | `backend/investigations_v2/rag_store.py` | `LocalFaissRAGIndex` using `faiss.IndexFlatIP` over L2-normalized dense TF-IDF (`ngram_range=(1,2)`, `max_features=384`) indexing `CENTRAL.review_case_memory` and `backend/data/fraud_typologies/*.md` |
| Ring Topology Matcher | `backend/investigations_v2/topology_matcher.py` | `compute_topology_embedding` (16-dim structural + Laplacian spectral vector) + `RingTopologyMatcher` (`faiss.IndexFlatIP(16)`) matching canonical archetypes and observed rings in `CENTRAL.shadow_edges` / `CENTRAL.cross_bank_edges` |
| Read-Only Tool Executor | `backend/investigations_v2/agent_tools.py` | `AgentToolExecutor` exposing strictly 5 read-only tools (`query_ego_subgraph`, `query_account_history`, `query_safety_status`, `run_scorer`, `retrieve_similar_cases`); rejects write tools and SQL mutations with `AuthorizationError` (HTTP 403) + `AGENT_WRITE_REJECTED` audit log |
| LangGraph V2 Workflow | `backend/investigations_v2/agent_graph.py` | `ADSLInvestigatorAgent` compiled `StateGraph` (`gather_tools -> rag_topology -> synthesize`) outputting `InvestigatorAnalysisOutput` with explicit `[case:CASE_...]` citations + `export_draft_dossier_pdf` reusing `investigations.pdf_generator.render_forensic_pdf_bytes` |
| API Router | `backend/investigations_v2/api_routes.py` | Mounted on `backend/coordinator_api.py` and `backend/main.py` at `/api/agent/v2/*` (`/llm/status`, `/investigate`, `/ask`, `/dossier/pdf`, `/rag/search`, `/topology/similar`, `/tools/execute`) |
| Dependencies | `backend/requirements.txt` | Added `faiss-cpu==1.16.1` |

---

## 2. Hard Isolation & Safety Guarantees

1. **Never in Real-Time Path:** `submission_pipeline.py`, `coordinator_v2/orchestrator.py`, `coordinator_v2/policy_engine.py`, `ml_banks/predictor.py`, and `safety_layer/control_service.py` never import `investigations`, `investigations_v2`, or `adsl_core.llm`.
2. **Dry-Run Scorer Only:** `run_scorer` invokes `PHASE5_COORDINATOR.evaluate_transaction(..., persist_decision=False)`, producing live bank, temporal graph, meta-learner, Bayesian belief, and RL policy outputs without writing to `coordinator_v2_decisions`, `coordinator_policy_experiences`, `account_bayesian_beliefs`, `lien_holds`, `ledger_entries`, or `shadow_edges`.
3. **Strict Write Rejection:** Any attempt to call write tools (`release_lien`, `refund_lien`, `update_ledger`, `freeze_account`, etc.) or pass SQL DML/DDL raises `AuthorizationError` (HTTP 403) and records an immutable `AGENT_WRITE_REJECTED` event in `CENTRAL.audit_log`.

---

## 3. Verification (`tests/test_phase7_investigator_agent.py`)

- `test_llm_client_ollama_default_and_gemini_env_switch` — Verifies Ollama default and dynamic `ADSL_LLM_PROVIDER=gemini` switch via `GET /api/agent/v2/llm/status`.
- `test_agent_never_imported_in_realtime_path` — AST import scan across all real-time scoring, coordinator, and safety modules confirms zero agent/LLM coupling.
- `test_write_operations_strictly_rejected` — Verifies write tool names and SQL mutation payloads return HTTP 403 and persist `AGENT_WRITE_REJECTED` audit records.
- `test_rag_cites_retrieved_cases_and_no_realtime_db_writes` — Seeds a reviewed case in `CENTRAL.review_case_memory`, runs `/api/agent/v2/ask`, confirms `[case:...]` citations appear in the response, and asserts zero DB rows were modified by `run_scorer`.
- `test_topology_matching_finds_similar_rings` — Tests FAISS `IndexFlatIP(16)` ring similarity against canonical 3-bank cycles (`RING_ARCH_3BANK_CYCLE`) and Smurfing fan-out patterns (`RING_ARCH_SMURF_FUNNEL`).
- `test_agent_v2_routes_and_reportlab_draft_pdf` — Exercises `/investigate`, `/rag/search`, `/topology/similar`, and `/dossier/pdf` (`%PDF` header from `render_forensic_pdf_bytes`).
