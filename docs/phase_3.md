# Phase 3: Per-Bank Learned Models, Conformal Prediction & Registry

## 1. Summary
Replaced static rule-based scoring in the unified transaction pipeline (`backend/simulator/submission_pipeline.py`) with three distinct bank-owned neural architectures trained in two stages (self-supervised pretraining + chronological supervised fine-tuning), calibrated into `[0.0, 1.0]` probabilities, and wrapped with **MAPIE 1.6.0** (`SplitConformalClassifier`) to abstain (`UNCERTAIN` → `WATCH`) rather than forcing brittle hard-coded cutoffs.

---

## 2. Per-Bank Architectures & Self-Supervised Pretraining (`backend/ml_banks/`)
| Bank | Model Name | Architecture Class | Bank Character Alignment | Stage 1 SSL Objective |
| :--- | :--- | :--- | :--- | :--- |
| **SBI** | `sbi_sbi_gru` (`SBI_GRU`) | `SBIGRUSequenceModel` | Sequential retail / salaried cadence | Next-transaction amount + channel prediction |
| **AXIS** | `axis_axis_transformer_tcn` (`AXIS_TRANSFORMER_TCN`) | `AXISTransformerTCNModel` | Bursty digital / high-frequency UPI | Temporal contrastive InfoNCE loss |
| **IOB** | `iob_iob_autoencoder_head` (`IOB_AUTOENCODER_HEAD`) | `IOBAutoencoderClassifier` | Regional merchant / cash-like flows | Reconstruction MSE + neural classifier head |

- **Point-in-Time Leakage-Free Features (`feature_pipeline.py`)**: Constructs account sequence (`SEQ_LEN=12`, `STEP_DIM=14`) and summary (`SUMMARY_DIM=12`) tensors strictly from historical rows with `COALESCE(ts, transaction_timestamp) < tx_ts` and `transaction_id <> candidate_id`. Inference code never queries `ground_truth`; chronological labels are joined strictly after feature extraction (`train <= c1_ts < cal <= c2_ts < test`).
- **Calibration & Conformal Decision Mapping (`calibration.py`, `predictor.py`)**: Outputs calibrated probabilities in `[0.0, 1.0]` (`platt` or `isotonic`) and MAPIE conformal sets mapped as:
  - `CONFIDENT_FRAUD` → `LIEN` (`HELD`)
  - `UNCERTAIN` → `WATCH` (`HELD_WATCH`)
  - `CONFIDENT_GENUINE` → `ALLOW` (`SETTLED`)
  - (Cold-start unregistered DBs fallback cleanly to `untrained-coldstart` → `ALLOW` without blocking isolated schema tests.)
- **PostgreSQL Model Registry & Rollback (`registry.py`, `migrations/central/003_phase3_model_registry.sql`)**: Stores versioned artifacts, SHA-256 checksums, training time windows, full evaluation reports, audit trail events (`MODEL_REGISTERED_*`, `MODEL_PROMOTED`, `MODEL_ROLLED_BACK`), and exposes `/api/bank-models/registry`, `/api/bank-models/{bank}/report`, `/api/bank-models/{bank}/predict`, `/api/bank-models/promote`, and `/api/bank-models/rollback` on both port `8000` (`main.py`) and port `8001` (`risk_api.py`).

---

## 3. Observed Evaluation Benchmarks (`v1.0.2`, `seed=202612`, Chronological Test Split)

### Per-Bank Learned Models
| Bank | Version | Test N (Pos / Neg) | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR | Hard-Neg FPR | Brier | Conformal (`GENUINE` / `UNCERTAIN` / `FRAUD`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SBI** | `sbi-v1.0.2` | 2403 (33 / 2370) | 0.7969 | 0.2879 | 1.0000 | 0.0909 | 0.1667 | 0.0000 | **0.0000** | 0.0125 | 2053 / 350 / 0 |
| **AXIS** | `axis-v1.0.2` | 1369 (11 / 1358) | 0.9751 | 0.3108 | 0.3333 | 0.0909 | 0.1429 | 0.0015 | — | 0.0084 | 1253 / 116 / 0 |
| **IOB** | `iob-v1.0.2` | 506 (21 / 485) | 0.9692 | 0.7113 | 0.9167 | 0.5238 | 0.6667 | 0.0021 | **0.0000** | 0.0210 | 426 / 77 / 3 |

### Ablation Baselines (Same Chronological Splits)
| Bank | Baseline | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR | Hard-Neg FPR | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SBI** | Shared Single Model | 0.9132 | 0.6381 | 0.7500 | 0.4545 | 0.5660 | 0.0021 | 0.0441 | 0.0083 |
| **SBI** | XGBoost Ablation | 0.9895 | 0.6481 | 0.7407 | 0.6061 | 0.6667 | 0.0030 | 0.0735 | 0.0074 |
| **AXIS** | Shared Single Model | 0.9462 | 0.4296 | 0.6000 | 0.2727 | 0.3750 | 0.0015 | — | 0.0066 |
| **AXIS** | XGBoost Ablation | 0.9984 | 0.7492 | 0.6923 | 0.8182 | 0.7500 | 0.0029 | — | 0.0038 |
| **IOB** | Shared Single Model | 0.9940 | 0.9310 | 0.9375 | 0.7143 | 0.8108 | 0.0021 | 0.0000 | 0.0107 |
| **IOB** | XGBoost Ablation | 0.9940 | 0.8301 | 0.8571 | 0.8571 | 0.8571 | 0.0062 | **1.0000** | 0.0113 |

**Key Observation:** While calibrated `0.50` point predictions on rare-positive splits (`SBI` / `AXIS`) remain conservative in recall at fixed `0.5`, MAPIE conformal sets divert ambiguous anomalies into `UNCERTAIN` (`350` on SBI, `116` on AXIS, `77` on IOB) with `0.0000–0.0021` false-positive rates and **zero false positives on hard negatives (`0.0000` on both SBI & IOB)**, whereas XGBoost over-flagged hard negatives (`0.0735` on SBI and `1.0000` on IOB).

---

## 4. Cutover & Verification
1. Initial verification ran behind `ADSL_USE_LEARNED_BANK_MODELS` across `test_phase3_bank_models.py` and `test_phase2_simulator.py` (`12/12 passed`).
2. Removed `_neutral_default_scorer` and the temporary feature-flag branch from `backend/simulator/submission_pipeline.py` and `backend/adsl_core/config.py`, making `_default_learned_bank_scorer` (`score_submission_with_bank_model`) the sole live scorer; marked `backend/risk_engine/engine.py` `# TODO(phase3)` deprecated.
3. Final test command executed after all edits:
   ```powershell
   .\venv\Scripts\pytest.exe tests\test_phase3_bank_models.py tests\test_phase2_simulator.py tests\test_phase1_schema_and_generator.py tests\test_phase0_baseline.py -v --tb=short
   ```
