# Temporal & Graph Leakage Audit (`dataset_builder.py` & `patterns.py`)

**Audit Date:** 2026-11-22  
**Primary Sources:**
- `backend/gnn_detection/dataset_builder.py` (lines 59–120, 484–680, 871–1054)
- `backend/gnn_detection/graph_features.py` (lines 129–190, 435–750)
- `backend/simulator/patterns.py` (lines 65–139)
- `backend/scripts/run_paper_phase1_phase2.py` (lines 105–216)
- `backend/scripts/run_opt_finetune_winner.py` (lines 58–315)

---

## 1. Temporal Boundary & Feature Isolation Audit (Investigation B)

| Check | Implementation Details (`File:Line`) | Finding | Classification |
|---|---|---|---|
| **B.1 Chronological Transaction Ordering** | `_extract_chronological_transactions()` (`dataset_builder.py:59-120`) validates unique `transaction_id` and sorts deterministically by `(timestamp_dt, transaction_id, sender, receiver)`. | Clean chronological ordering. | `NO LEAKAGE FOUND` |
| **B.2 Prediction-Time Feature Graph Cutoff** | `_build_rolling_temporal_splits()` (`dataset_builder.py:529-566`) slices `train_ctx_txs = tx_list[:n55]`, `val_ctx_txs = tx_list[:n70]`, `test_ctx_txs = tx_list[:n85]` and builds `g_feat_train`, `g_feat_val`, `g_feat_test` strictly from pre-cutoff transactions. | No post-cutoff transactions (`>55%`, `>70%`, `>85%`) exist in `g_feat`. | `NO LEAKAGE FOUND` |
| **B.3 Point-in-Time Risk Score Hydration** | `_hydrate_snapshot_risk_scores()` (`dataset_builder.py:298-396`) filters DB assessments by `tx_id in eligible_tx_ids` AND `assessment_ts <= cutoff_ts`. (In 5-seed synthetic runs, `hydrate_risk=False`, so `risk_score=0.0`.) | Strictly bounded by `cutoff_ts`. | `NO LEAKAGE FOUND` |
| **B.4 Normalization & Scaler Boundaries** | `compute_training_norm_params(g_feat_train)` (`dataset_builder.py:965`, `graph_features.py:129-190`) computes `max_degree`, `max_in_degree`, `max_out_degree`, `max_tx_count`, and `p99_amount` exclusively on `g_feat_train` (`<=55%`) and freezes them for `val_data` and `test_data`. | Zero validation/test leakage in feature scaling. | `NO LEAKAGE FOUND` |

---

## 2. Graph Construction & Transductive Entity Overlap Audit (Investigation C)

### C.1–C.2 Message-Passing Graph Structure (`NO LEAKAGE FOUND` for Future Edges)
- `train_data.edge_index` is built from `g_feat_train` (`T[0:55%]`).
- `val_data.edge_index` is built from `g_feat_val` (`T[0:70%]`).
- `test_data.edge_index` is built from `g_feat_test` (`T[0:85%]`).
- Test-window transactions (`T[85%:100%]`) are **never** included in `test_data.edge_index` or `test_data.edge_attr`; they are used only to construct `g_out_test` (`T[0:100%]`) for `test_labels = generate_labels(g_out_test)` and to identify `test_obs_accounts`.

### C.3–C.5 Cumulative Graph Overlap & Persistent Static MULE Entities (`CONFIRMED LEAKAGE`)
- **How `eval_mask` is Defined (`dataset_builder.py:591-609`):**
  - `train_eval_nodes = train_obs_accounts & train_feat_nodes` (accounts active in `T[55%:70%]` that existed by `55%`).
  - `val_eval_nodes = val_obs_accounts & val_feat_nodes` (accounts active in `T[70%:85%]` that existed by `70%`).
  - `test_eval_nodes = test_obs_accounts & test_feat_nodes` (accounts active in `T[85%:100%]` that existed by `85%`).
- **Why This Creates Severe Entity & Label Overlap:**
  1. **Cumulative Outcome Graphs:** `g_out_train` (`T[0:70%]`) $\subset$ `g_out_val` (`T[0:85%]`) $\subset$ `g_out_test` (`T[0:100%]`). Because `generate_labels()` uses cumulative degree (`in_deg >= 9`, `out_deg >= 12`), cycle participation (`SCC >= 2`), and cumulative rapid/split flags, **once an account becomes a `MULE` at `t = 55%` or `t = 70%`, its label is permanently `MULE` in all later cumulative snapshots**.
  2. **Simulator Cluster Reuse (`backend/simulator/patterns.py:65-89`):** `NetworkPatternGenerator._initialize_clusters()` selects **8 fixed clusters of 9 accounts (`72` accounts out of `1,800`)** at initialization and triggers laundering patterns (`step % 14 == 0` in `run_paper_phase1_phase2.py:164`) exclusively inside those 8 clusters throughout `T[0:100%]`. Because those same ~72 accounts are continuously active in every window (`T[0:55%]`, `T[55%:70%]`, `T[70%:85%]`, `T[85%:100%]`), they appear in **`train_eval_nodes`, `val_eval_nodes`, AND `test_eval_nodes`**.

### Measured Entity & MULE Overlap Across the 5 Benchmark Data Seeds

| Data Seed | Test Eval Nodes | % of Test Eval Nodes in `g_feat_train` | % of Test Eval Nodes in `train_eval_nodes` | Test MULE Count (`t=100%`) | Already MULE at Prediction Cutoff (`t=85%`) | Already Labeled MULE in `train_eval_nodes` (`t=70%`) | Already Labeled MULE in `val_eval_nodes` (`t=85%`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **101** | 658 | 89.82% | 36.32% | 42 | **38 (90.48%)** | **23 (54.76%)** | **35 (83.33%)** |
| **202** | 648 | 89.04% | 40.43% | 45 | **36 (80.00%)** | **25 (55.56%)** | **36 (80.00%)** |
| **303** | 673 | 90.34% | 38.78% | 43 | **35 (81.40%)** | **28 (65.12%)** | **32 (74.42%)** |
| **404** | 689 | 88.97% | 35.70% | 44 | **37 (84.09%)** | **26 (59.09%)** | **33 (75.00%)** |
| **505** | 667 | 89.81% | 40.48% | 46 | **33 (71.74%)** | **20 (43.48%)** | **29 (63.04%)** |
| **5-Seed Mean** | **667.0** | **89.60%** | **38.34%** | **44.0** | **35.8 (81.54%)** | **24.4 (55.60%)** | **33.0 (75.16%)** |

- **Answer to Investigation C.5:** The primary `test_data.eval_mask` evaluation **does not measure future transaction prediction, nor does it measure inductive detection of new fraud rings**. For **`81.54%`** of test MULEs, it measures **static classification of accounts that had already crossed the deterministic `generate_labels()` thresholds prior to the test cutoff (`t = 85%`)**, and for **`75.16%`** (val) / **`55.60%`** (train) of test MULEs, it evaluates the **exact same account nodes** that were already labeled `MULE` in the training/validation supervision masks.

---

## 3. Fine-Tuning Provenance Audit (Investigation E)

1. **Stage 1–3 Selection (`NO LEAKAGE FOUND`):** `run_opt_stage1.py`, `run_opt_stage2.py`, and `run_opt_stage3.py` evaluated exclusivamente on `val_data.eval_mask` and selected `S1_LS02 + S2_CTRL + S3_CTRL`.
2. **Stage 4 Frozen Evaluation (`stage4_results.json`):** Evaluated on `test_data.eval_mask`, yielding `0.8026` Macro F1 and `0.8794` MULE F1 (`ADSL_OPT_FINAL`), behind `XGBoost_Node_Edge` (`0.8118` Macro F1, `0.8861` MULE F1).
3. **Post-Stage-4 Fine-Tuning (`run_opt_finetune_winner.py` — `CONFIRMED LEAKAGE` / Protocol Violation):**
   - Executed *after* observing Stage 4 test results on the same 5×3 benchmark (`DATA_SEEDS = [101, 202, 303, 404, 505]`).
   - Added `x_norm` and `ego_mlp(x_norm)` directly to the final classification head (`jk = torch.cat([x_norm, ego_h, h1, h2, h3, ep], dim=-1)` at `run_opt_finetune_winner.py:169`), which allowed the linear head to directly threshold the node's own un-smoothed `degree_centrality` (`PR-AUC = 0.9567`), `in_degree`, `out_degree`, `short_dwell_count`, and `has_cycle` without neighbor over-smoothing.
   - Changed the validation threshold selection rule from $F_{1.5}$ to `_select_balanced_theta_on_val` (`0.45 * val_macro_f1 + 0.55 * val_mule_f1` with `val_mule_recall >= 0.90`, lines 173–197), raising test MULE Precision from `0.8149` to `0.8315` and test MULE F1 to `0.8940`.
