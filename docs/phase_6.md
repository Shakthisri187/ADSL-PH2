# Phase 6: Uncertainty-Prioritized Review Queue, Case Memory, Evidently Drift & Shadow-Gated Online Learning

## 1. Summary
Implemented closed-loop human-in-the-loop review, anonymized case memory retrieval, replay-buffered mistake-oversampled online learning, **Evidently 0.7.23** drift-triggered retraining, and shadow evaluation with automatic regression blocking inside [learning_review](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/learning_review/).

---

## 2. Database Migration ([006_phase6_review_online_learning.sql](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/migrations/central/006_phase6_review_online_learning.sql))
- Extended `CENTRAL.cases` with `uncertainty_score`, `impact_amount`, `priority_score`, `conformal_label`, `policy_action`, and `predicted_role` (indexed for descending priority ordering).
- Extended `CENTRAL.reviews` with `is_mistake`, `policy_reward`, and `sample_weight`.
- Added `online_replay_buffer` (storing `(bank_seq, bank_sum, meta_vec, graph_vec)` snapshots, `sample_weight`, `is_mistake`, and replay counters).
- Added `review_case_memory` (anonymized reviewed cases + structural `descriptor_vector` for similarity retrieval without raw PII).
- Added `drift_detection_runs` and `shadow_model_evaluations` (`PROMOTED | BLOCKED_REGRESSION | ROLLED_BACK`).

---

## 3. Capabilities Implemented

### A. Uncertainty- and Impact-Ordered Review Queue & Extended Reports ([review_service.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/learning_review/review_service.py))
- **Prioritization**: `priority_score = 0.60 * uncertainty_score + 0.40 * impact_score`, where conformal `UNCERTAIN` items and borderline probabilities (`p ~ 0.5`) receive highest uncertainty boost multiplied against financial + cumulative chain impact. Queue queries return `ORDER BY priority_score DESC, uncertainty_score DESC, impact_amount DESC`.
- **Reviewer Feedback (`FRAUD | GENUINE | UNSURE` + comment)**:
  - **(a) Weighted Model Fine-Tuning (`8.0x` on mistakes, `4.5x` otherwise)**: Captures transaction tensors into `online_replay_buffer` and updates copies of the sending bank neural model (`SBIGRU` / `AXISTransformerTCN` / `IOBAutoencoder`), `TemporalTGNRoleNet`, and `StackingMetaLearner` + MAPIE calibrators.
  - **(b) Policy Reward & Bayesian Belief**: Assigns **large negative reward (`-15.0` for `LIEN`/`WATCH`/`CHALLENGE`; `-25.0` for `HONEYPOT`)** when a held/trapped account is labeled `GENUINE`, updating `LinUCBContextualBandit`, `coordinator_policy_experiences`, and sequential `Beta(alpha, beta)` beliefs.
  - **(c) Case Memory**: Stores anonymized outcome summary and descriptor vector into `review_case_memory`, retrievable via `retrieve_similar_review_cases` using cosine similarity.
- **Extended Reporting**: `generate_extended_case_report` merges coordinator 6-stage/latency telemetry, safety transitions, Bayesian beliefs, human review feedback, retrieved similar cases, and shadow evaluations.

### B. Online Learning, Mistake Oversampling, Drift Trigger & Shadow Gate ([online_learner.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/learning_review/online_learner.py), [drift_detector.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/learning_review/drift_detector.py))
- **Replay Buffer & Mistake Oversampling**: Combines recent baseline anchors with confirmed feedback and honeypot outcomes, oversampling `is_mistake = TRUE` samples **4x** per update batch.
- **Evidently Drift Detection**: Runs `evidently.presets.DataDriftPreset` across `[amount, bank_prob, graph_risk, anomaly_signal, meta_prob]`; detected shifts automatically trigger `run_online_update_cycle`.
- **Versioned Shadow Evaluation & Regression Gate**: Evaluates candidate bank, graph, and meta models against live champions (`roc_auc`, `f1`, `brier_score`) on held-out shadow sets; blocks promotion (`BLOCKED_REGRESSION`) whenever a candidate degrades beyond tolerance, leaving live champions intact in `model_registry`.

---

## 4. API & Verification
- Mounted `/api/review-learning/*` onto [coordinator_api.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/coordinator_api.py) (`8002`) and [main.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/main.py) (`8000`).
- Verified in [test_phase6_review_learning.py](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/tests/test_phase6_review_learning.py):
  - Uncertainty + impact queue ordering
  - Policy wrong-hold genuine penalty (`<= -15.0`) & anonymized case memory retrieval
  - Controlled mistake correction visibly shifting the next prediction probability in the corrected direction
  - Regression blocking when candidate performance degrades
  - Evidently `DataDriftPreset` shift detection triggering online retraining & honeypot outcome feedback
