# ADSL OPT — Balanced Optimization & Independent Benchmark Plan

**Created:** 2026-11-21  
**Workspace:** `backend/models/adsl_opt_optimization/` (strictly isolated from `backend/models/`, PostgreSQL DBs, and `paper/`).

---

## PART 0 — Baseline Inventory & Preservation

### 1. Codebase & Artifact Inventory
- **Model Architecture:** `backend/adsl_opt/model_opt.py` (`BiDirGatedEdgeGATv2`, 3-layer bidirectional edge-gated GATv2 + JK concatenation + incident edge pooling).
- **Baselines:** `backend/gnn_detection/model.py` (`GATv2MuleDetector`, `GraphSAGEMuleDetector`, `EdgeGATv2MuleDetectorV2`), `backend/scripts/run_benchmark_v2.py` (`GCNMuleDetectorV2Baseline`, `GATStaticMuleDetectorV2Baseline`, `XGBoost_Node`, `XGBoost_Node_Edge`, `extract_aligned_incident_edge_features`).
- **Dataset & Feature Pipeline:** `backend/gnn_detection/config.py` (22 node features, 10 edge features, C4-C splits `55%/70%/85%/100%`), `backend/gnn_detection/graph_features.py`, `backend/gnn_detection/dataset_builder.py`, `backend/gnn_detection/labels.py` (`generate_labels()`).
- **Threshold Calibration:** `backend/scripts/run_adsl_opt_benchmark.py` (`_select_mule_theta_on_val(..., beta=1.5)` on validation `eval_mask` only).
- **Protected Artifacts (Untouched):**
  - PostgreSQL databases (`SBI`, `AXIS`, `IOB`) and `backend/coordinator/coordinator.db`
  - `backend/models/` V1, V2, V3 (`e1`, `e2`, `e3`, `a3`), `c4c_benchmarks/`, `final_optimization/`, and `adsl_opt/`
  - `paper/` tables, results, and `main.tex`

### 2. Verified Baseline Targets (`paper/results/phase2_benchmark_5x3.json`)
| Model | Macro F1 | MULE F1 | MULE Prec. | MULE Rec. | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **ADSL OPT (Baseline)** | 0.8003 | 0.8717 | 0.8149 | 0.9436 | 0.9466 | 0.9968 |
| **XGBoost Node+Edge** | 0.8118 | 0.8861 | 0.8422 | 0.9358 | 0.9347 | 0.9963 |

---

## PART 1 — Validation & Data-Leakage Audit

1. **Chronological Boundaries:** Verified in `backend/gnn_detection/dataset_builder.py` (`build_dataset`). Transactions are sorted strictly by `(timestamp_dt, transaction_id, sender, receiver)` and sliced cumulatively at `55%` (train features) / `70%` (train labels & val features) / `85%` (val labels & test features) / `100%` (test labels).
2. **Training-Only Normalization:** `compute_training_norm_params()` fits feature mean/std exclusively on `g_feat_train` (`<= 55%` cutoff) and applies frozen parameters to `val_data`, `test_data`, and `aug_data`.
3. **Validation-Only Model & Threshold Selection:** Early stopping and checkpoint selection use `val_data.eval_mask`; $F_{1.5}$ threshold $\theta$ is selected exclusively on `val_data.eval_mask`. Test data is never touched during Stages 1–3.
4. **No Target-Derived Edge Features / Hidden Labels:** Verified in `graph_features.py` that edge features (`amount`, `log_amount`, `velocity`, `norm_dwell`, `is_cross_bank`, `channel`, `rapid_fwd`, etc.) and node features are computed strictly from `g_feat` (`<= cutoff_ts`).
5. **Label Circularity Documentation:** `generate_labels()` uses topological rules (`in_degree`, `out_degree`, `short_dwell_count`, `amount_split_flag`, `has_cycle`) overlapping with 13 of 22 node features. These are retained for the primary C4-C benchmark (where all baselines share the same 22 node features) and separately stress-tested via A3-C in Stage 4.
6. **Edge Feature Parity Observation:** `XGBoost_Node_Edge` receives 40 split-local incident edge aggregation features (`extract_aligned_incident_edge_features`), whereas `ADSL OPT` only receives raw 22 node + 10 edge features. Stage 2 will investigate causally valid edge/temporal features and incident edge summaries.

---

## Optimization Roadmap
- **Stage 1 (`stage1_loss_optimization`):** Focal $\gamma$, label smoothing, class weighting (effective-number, class-balanced, class-specific alpha), LR, weight decay, dropout, and scheduler (`CosineAnnealingLR` vs. `ReduceLROnPlateau`).
- **Stage 2 (`stage2_feature_optimization`):** Causal edge features, causal temporal rolling features (`1h`, `6h`, `24h`, decay, inter-tx gap), and causal incident edge aggregations.
- **Stage 3 (`stage3_architecture_optimization`):** Bidirectional fusion, attention heads (`2,4,8`), hidden dims (`32,64,96`), edge-conditioned attention, and lightweight GRU temporal hybrid.
- **Stage 4 (`stage4_final_evaluation`):** Frozen evaluation on 5 original data seeds × 3 model seeds, 3 unseen data seeds × 3 model seeds, unseen topology stress test, A3-C stress test, and Elliptic public benchmark, with `n=5` data-seed-level statistical inference.
