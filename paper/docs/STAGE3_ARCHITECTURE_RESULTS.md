# Stage 3: Architecture Optimization Results

**Source JSON:** [`backend/models/adsl_opt_optimization/stage3_architecture_optimization/stage3_results.json`](file:///c:/Users/prasu/OneDrive/Projects/FinalYr/backend/models/adsl_opt_optimization/stage3_architecture_optimization/stage3_results.json)  
**Frozen Upstream Configs:** `S1_LS02` + `S2_CTRL` (`22` node features, `10` edge features)  
**Evaluation Scope:** Validation split (`val_data.eval_mask`) ONLY across all 5 independent data seeds `[101, 202, 303, 404, 505]` (`model_seed=42`).  
**Total Duration:** `2153.0s` (~35.9 minutes across 7 architectures × 5 data seeds = 35 runs).

---

## Ranked Validation Results

| Rank | Experiment ID | Architecture Variant | Val Macro F1 | Val MULE F1 | Val PR-AUC | Balanced Score | Verdict |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | **`S3_CTRL`** | **`BiDirGatedEdgeGATv2` (`h=64, heads=(4,2,1), edge_emb=16`)** | **0.8210** | **0.9007** | 0.9487 | **0.8872** | **Retained** |
| 2 | `S3_HEADS_2` | `FlexBiDirEdgeGATv2` (`h=64, heads=(2,2,1)`) | 0.8075 | 0.8823 | 0.9376 | 0.8727 | Rejected |
| 3 | `S3_TEMPORAL_GRU` | `FlexBiDirEdgeGATv2` + MLP edge + GRU stream | 0.8029 | 0.8765 | **0.9490** | 0.8725 | Rejected |
| 4 | `S3_MLP_EDGE_GATE` | `FlexBiDirEdgeGATv2` + 2-layer MLP edge gate | 0.8069 | 0.8758 | 0.9442 | 0.8722 | Rejected |
| 5 | `S3_H96` | `FlexBiDirEdgeGATv2` (`h=96, heads=(4,2,1)`) | 0.8039 | 0.8736 | 0.9297 | 0.8660 | Rejected |
| 6 | `S3_HEADS_8` | `FlexBiDirEdgeGATv2` (`h=64, heads=(8,4,2)`) | 0.7988 | 0.8676 | 0.9410 | 0.8655 | Rejected |
| 7 | `S3_H32` | `FlexBiDirEdgeGATv2` (`h=32, heads=(4,2,1)`) | 0.7954 | 0.8662 | 0.9258 | 0.8593 | Rejected |

## Key Observations
- **`S3_CTRL` (`BiDirGatedEdgeGATv2`)** outperformed every modified capacity (`h=32`, `h=96`), head-count (`(2,2,1)`, `(8,4,2)`), MLP-edge, and GRU-hybrid variant on balanced validation score (`0.8872`), Macro F1 (`0.8210`), and MULE F1 (`0.9007`).
- While `S3_TEMPORAL_GRU` achieved a marginal `+0.0003` gain in `val_pr_auc` (`0.9490` vs. `0.9487`), it suffered `-0.0181` Macro F1 and `-0.0242` MULE F1, confirming that added sequence-stream complexity overfits on `1,800`-node graphs.
- **Frozen Final Candidate for Stage 4:** `S1_LS02` + `S2_CTRL` + `S3_CTRL`.
