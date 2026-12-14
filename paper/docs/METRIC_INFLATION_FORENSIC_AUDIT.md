# Forensic Audit of ADSL OPT Metric Inflation (`0.894` MULE F1 / `0.951` PR-AUC)

**Audit Date:** 2026-11-22  
**Mode:** Strictly Read-Only Forensic Investigation (zero models, datasets, or checkpoints modified).  
**Subject:** `ADSL_OPT_PURE_GNN_FT` (`BiDirSkipRichPoolGATv2`, reported `0.8940` MULE F1, `0.9513` PR-AUC, `0.9970` ROC-AUC in `backend/models/adsl_opt_optimization/stage4_final_evaluation/finetuned_results.json`).

---

## Executive Summary & Verdict

The reported **`0.8940` MULE F1** and **`0.9513` PR-AUC** (as well as `0.8861` MULE F1 for `XGBoost_Node_Edge` and `0.9021` PR-AUC for unsupervised `IsolationForest`) are **artificially inflated by four structural properties of the synthetic benchmark and fine-tuning sequence**:

1. **`CONFIRMED LEAKAGE` — Deterministic Feature–Label Circularity (`generate_labels()`):**
   - Ground-truth labels (`backend/gnn_detection/labels.py` lines 30–145) are deterministic boolean threshold rules over `in_degree`, `out_degree`, `short_dwell_count`, `amount_split_flag`, and `has_cycle` (`SCC >= 2`), all of which are directly provided in the 22-D node feature vector `x` (`backend/gnn_detection/graph_features.py` lines 475–612).
   - **Empirical proof:** Simply running `generate_labels(g_feat_test)` on the **pre-cutoff test feature graph (`t = 85%`) with zero machine learning** predicts the `t = 100%` test MULE labels with **Precision = `0.9890`, Recall = `0.8154`, and MULE F1 = `0.8926`** (within `0.0014` of `ADSL_OPT_PURE_GNN_FT`'s `0.8940`).

2. **`CONFIRMED LEAKAGE` — Single-Feature Bimodal Degree Separation From Simulator Cluster Reuse:**
   - `NetworkPatternGenerator._initialize_clusters()` (`backend/simulator/patterns.py` lines 65–89) pre-selects **8 static clusters (`~72` accounts out of `1,800`)** and routes all fraud patterns repeatedly through those same accounts across the entire timeline.
   - **Empirical proof:** A **single scalar feature (`idx=13`, `degree_centrality`) alone** achieves **`ROC-AUC = 0.9977` and `PR-AUC = 0.9567`** on `test_data.eval_mask`—**higher** than `ADSL_OPT_PURE_GNN_FT` (`0.9970` ROC-AUC, `0.9513` PR-AUC).

3. **`CONFIRMED LEAKAGE` — Transductive Entity & Label Overlap Across Train, Validation, and Test Splits:**
   - While transaction timestamps are strictly chronological (`55% / 70% / 85% / 100%`), all splits operate on the **same 1,800 accounts**, and cumulative labels are nearly monotonic.
   - **Empirical proof:** Across the 5 data seeds, **`81.54%` of test MULEs were already labeled `MULE` at `t = 85%` (`g_feat_test`)**, **`75.16%` were the exact same account entities labeled `MULE` in `val_eval_nodes`**, and **`55.60%` were the exact same account entities labeled `MULE` in `train_eval_nodes`**.

4. **`CONFIRMED LEAKAGE` — Post-Test Architectural & Objective Fine-Tuning (`Investigation E`):**
   - `ADSL_OPT_PURE_GNN_FT` (`backend/scripts/run_opt_finetune_winner.py`) was designed and executed *after* inspecting the frozen Stage 4 test results (`stage4_results.json`, where `ADSL_OPT_FINAL` scored `0.8794` MULE F1 vs. `XGBoost_Node_Edge`'s `0.8861`).
   - Adding the un-smoothed raw-feature bypass (`jk = torch.cat([x_norm, ego_h, h1, h2, h3, ep])` at `run_opt_finetune_winner.py` line 169) allowed the GNN classification head to bypass neighbor message-passing smoothing and directly threshold the node's own degree features.

---

## Classification of All Investigated Mechanisms

| Investigation Area | Finding | Classification | Severity | Primary Source Location |
|---|---|---|---|---|
| **A.1–A.5** | `generate_labels()` boolean topology rules directly encoded in `x[:, [2..10, 13..15, 21]]` | `CONFIRMED LEAKAGE` | **CRITICAL** | `backend/gnn_detection/labels.py:30-145`, `graph_features.py:475-612` |
| **A.4 / D.5** | Unmasked `cross_bank_tx_count` (`idx=11`, `ROC-AUC = 0.9934`) and `pagerank_score` (`idx=16`, `ROC-AUC = 0.9142`) leak degree in A3-C | `CONFIRMED LEAKAGE` | **CRITICAL** | `backend/scripts/run_v3_a3_experiment.py:76-81`, `graph_features.py:553,569` |
| **B.1–B.5** | Prediction-time transaction slicing (`55%/70%/85%`) and training-only `norm_params` (`compute_training_norm_params`) | `NO LEAKAGE FOUND` | **VERIFIED CLEAN** | `backend/gnn_detection/dataset_builder.py:484-590,965` |
| **C.1–C.2** | Exclusion of post-cutoff (`>85%`) transactions from `g_feat_test` message passing | `NO LEAKAGE FOUND` | **VERIFIED CLEAN** | `backend/gnn_detection/dataset_builder.py:543-566` |
| **C.3–C.5** | Transductive account overlap (`55.6%` of test MULEs in train MULEs; `81.5%` already MULE at `t=85%`) & static 8-cluster reuse | `CONFIRMED LEAKAGE` | **CRITICAL** | `backend/gnn_detection/dataset_builder.py:591-609`, `simulator/patterns.py:65-89` |
| **D.1–D.4** | Single feature `degree_centrality` (`idx=13`) achieves `0.9977` ROC-AUC / `0.9567` PR-AUC; `generate_labels(g_feat_test)` achieves `0.8926` F1 | `CONFIRMED LEAKAGE` | **CRITICAL** | `backend/gnn_detection/graph_features.py:561`, `labels.py:85-145` |
| **E.1–E.3** | `run_opt_finetune_winner.py` (`BiDirSkipRichPoolGATv2`) created after observing Stage 4 test scores | `CONFIRMED LEAKAGE` | **MAJOR** | `backend/scripts/run_opt_finetune_winner.py:58-215` |

---

## Detailed Investigation Findings

### Investigation A: Label Generation & Rule Reconstruction
- **Exact Code:** `backend/gnn_detection/labels.py` (`_detect_cycle_nodes` lines 30–39, `_detect_rapid_forward_nodes` lines 42–50, `_detect_amount_split_nodes` lines 53–82, `generate_labels` lines 85–145) and `backend/gnn_detection/config.py` (`LABEL_THRESHOLDS` lines 95–107).
- **Exact `MULE` (`label = 2`) Assignment Rules (`labels.py` lines 113–129):**
  An account node $v$ is assigned `MULE (2)` if **any** of the following 5 deterministic conditions holds on the cumulative outcome graph:
  1. `in_deg >= 9` (`fan_in_min_degree`) **AND** `out_deg >= 12` (`fan_out_min_degree`) **AND** `v in rapid_nodes` (`dwell_time_seconds <= 120s`)
  2. `in_deg >= 12` (`fan_in_min_degree + 3`) **AND** `out_deg >= 16` (`fan_out_min_degree + 4`)
  3. `v in cycle_nodes` (belongs to any strongly connected component of size $\ge 2$)
  4. `v in split_nodes` (`max_in >= 2000` and `>= 2` outflows summing to `50%–120%` of `max_in`) **AND** `out_deg >= 12`
  5. `v in rapid_nodes` **AND** `in_deg >= 9`
- **Reconstruction Without Learning Fraud Behaviour:** Because `in_degree` (`x[:, 14]`), `out_degree` (`x[:, 15]`), `short_dwell_count` (`x[:, 9]`), `amount_split_flag` (`x[:, 10]`), and `has_cycle` (`x[:, 21]`) are computed by the exact same graph traversal rules on `g_feat`, any classifier with access to `x` can reconstruct `generate_labels(g_feat)` directly. Since `81.54%` of test MULEs have already satisfied these cumulative rules by `t = 85%`, predicting `generate_labels(g_feat_test)` alone yields **`0.9890` Precision, `0.8154` Recall, and `0.8926` MULE F1**.

### Investigation B: Temporal Leakage Audit
- **Transaction Slicing (`NO LEAKAGE FOUND`):** In `backend/gnn_detection/dataset_builder.py` lines 498–566, `_extract_chronological_transactions()` sorts all transactions by `(timestamp_dt, transaction_id, sender, receiver)` and constructs `g_feat_train` (`T[0:55%]`), `g_feat_val` (`T[0:70%]`), and `g_feat_test` (`T[0:85%]`) from scratch via `_build_graph_from_transactions()`. No post-cutoff transactions (`>55%`, `>70%`, `>85%`) enter `g_feat`.
- **Scaler & Normalization (`NO LEAKAGE FOUND`):** `compute_training_norm_params(g_feat_train)` (`dataset_builder.py` line 965, `graph_features.py` lines 129–190) fits `max_degree`, `max_in_degree`, `max_out_degree`, `max_tx_count`, and `p99_amount` strictly on `g_feat_train` (`<=55%`) and applies them frozen to validation and test graphs.
- **Null/Dead Features on Synthetic Benchmark:** When `hydrate_risk=False` (`run_paper_phase1_phase2.py` line 616), `behavioural_risk_score` (`x[:, 0]`), `is_monitored` (`x[:, 12]`), and `risk_propagation_score` (`x[:, 17]`) are identically `0.0` (`ROC-AUC = 0.5000`) across all nodes.

### Investigation C: Graph & Entity Leakage Audit
- **What the Benchmark Actually Measures:** In `dataset_builder.py` lines 591–609, `test_eval_nodes = test_obs_accounts & test_feat_nodes` (any existing account that executes at least one transaction in `T[85%:100%]`).
- **Cumulative Label Persistence & Entity Overlap (`CONFIRMED LEAKAGE`):**
  Across the 5 benchmark data seeds (`[101, 202, 303, 404, 505]`):
  - **`89.60%`** of `test_eval_nodes` are already present in `g_feat_train` (`t <= 55%`), and **`38.34%`** are in `train_eval_nodes`.
  - **`81.54%`** of test MULEs (`38/42`, `36/45`, `35/43`, `37/44`, `33/46`) were **already labeled `MULE` at `t = 85%`** (`test_pre_labels`). Only `18.46%` (`4–13` nodes per seed) are genuine transition MULEs.
  - **`55.60%`** of test MULEs were already labeled `MULE` in `train_eval_nodes` (`t = 55%–70%`), and **`75.16%`** were already labeled `MULE` in `val_eval_nodes` (`t = 70%–85%`).
  - Therefore, the benchmark primarily measures **re-identification of persistent static high-degree cluster accounts** already seen and labeled as `MULE` during training and validation, rather than inductive detection of unseen fraud rings.

### Investigation D: Label Predictability & A3-C Leakage Analysis
- **Single-Feature Predictability on `test_data.eval_mask` (5-Seed Mean):**
  - `degree_centrality` (`idx=13`): **`ROC-AUC = 0.9977`, `PR-AUC = 0.9567`** (exceeds every GNN and XGBoost model!).
  - `total_tx_count` (`idx=2`): **`ROC-AUC = 0.9961`, `PR-AUC = 0.9229`**.
  - `sent_count` (`idx=3`): **`ROC-AUC = 0.9929`, `PR-AUC = 0.8849`**.
  - `out_degree` (`idx=15`): **`ROC-AUC = 0.9920`, `PR-AUC = 0.8835`**.
  - `cross_bank_tx_count` (`idx=11`, **NOT removed in A3-C**): **`ROC-AUC = 0.9934`, `PR-AUC = 0.8504`**.
- **Simple Probe Classifiers vs. ADSL OPT:**
  - Depth-4 Decision Tree on **only the 5 direct rule features** (`idx=[7, 10, 14, 15, 21]`): **`ROC-AUC = 0.9895`, `PR-AUC = 0.8520`, `MULE F1 = 0.8633`** (at default `0.50` threshold).
  - Random Forest on the **9 non-A3-C node features** (`idx=[0, 1, 11, 12, 16, 17, 18, 19, 20]`, no graph message passing): **`ROC-AUC = 0.9939`, `PR-AUC = 0.8843`, `MULE F1 = 0.8221`**.
- **Why A3-C (`0.8614–0.8671` MULE F1) Did Not Eliminate Circularity:**
  `A3_CONFIGS["A3-C"]` (`backend/scripts/run_v3_a3_experiment.py` lines 76–81) removes `drop_node_indices = [2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 21]`, but leaves **`cross_bank_tx_count` (`idx=11`, `ROC-AUC = 0.9934`, `PR-AUC = 0.8504`)** and **`pagerank_score` (`idx=16`, `ROC-AUC = 0.9142`)** unmasked, plus all 10 edge features (`norm_dwell` `ROC-AUC = 0.7362`, `rapid_fwd` `0.6609`, `tx_risk_est` `0.6567`) and `edge_index` (from which GNN sum/mean/gate layers trivially recover node degree).

### Investigation E: Fine-Tuning Provenance (`ADSL_OPT_PURE_GNN_FT`)
- **History:**
  1. Stages 1–3 selected `S1_LS02 + S2_CTRL + S3_CTRL` strictly on `val_data.eval_mask`.
  2. In Stage 4 (`stage4_results.json`), the frozen model (`ADSL_OPT_FINAL`) achieved `0.8026` Macro F1 and `0.8794` MULE F1 on `test_data.eval_mask`, trailing `XGBoost_Node_Edge` (`0.8118` Macro F1, `0.8861` MULE F1).
  3. After inspecting those Stage 4 test scores, `backend/scripts/run_opt_finetune_winner.py` was written and executed on the **same 5×3 benchmark splits** (`DATA_SEEDS = [101, 202, 303, 404, 505]`), introducing `BiDirSkipRichPoolGATv2` (concatenating `x_norm` and `ego_mlp(x_norm)` directly into the final classifier head, line 169), Top-3 validation SWA (lines 222–237), and a modified validation threshold objective `_select_balanced_theta_on_val` (`0.45 * val_macro_f1 + 0.55 * val_mule_f1` with `val_mule_recall >= 0.90`, lines 173–197).
- **Assessment (`CONFIRMED LEAKAGE` — Post-Test Model Selection):** While the 5×3 train/val/test graph tensors themselves were not altered and $\theta$ was grid-searched on `val_data.eval_mask`, the architectural change (`x_norm` skip bypass) and modified threshold objective were introduced **specifically to beat `XGBoost_Node_Edge`'s known test score (`0.8861`)** on the same benchmark. Furthermore, the reason the `x_norm` skip bypass increased MULE F1 from `0.8794` to `0.8940` (`PR-AUC 0.9513`) is that it exposed un-smoothed `degree_centrality` (`PR-AUC = 0.9567`), `in_degree`, and `out_degree` directly to the final classification head.
