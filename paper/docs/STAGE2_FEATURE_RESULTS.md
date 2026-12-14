# Stage 2: Feature Optimization Results

**Source JSON:** [`backend/models/adsl_opt_optimization/stage2_feature_optimization/stage2_results.json`](file:///c:/Users/prasu/OneDrive/Projects/FinalYr/backend/models/adsl_opt_optimization/stage2_feature_optimization/stage2_results.json)  
**Stage 1 Base Config:** `S1_LS02` (`focal gamma=1.0, sp=0.35, label_smoothing=0.02, lr=0.0025, wd=3e-4, dropout=0.30, cosine`)  
**Evaluation Scope:** Validation split (`val_data.eval_mask`) ONLY across all 5 independent data seeds `[101, 202, 303, 404, 505]` (`model_seed=42`).  
**Total Duration:** `2038.9s` (~34.0 minutes across 7 experiments × 5 data seeds = 35 runs).

---

## Ranked Validation Results

| Rank | Experiment ID | Feature Dimensions (Node / Edge) | Val Macro F1 | Val MULE F1 | Val PR-AUC | Balanced Score | Verdict |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | **`S2_CTRL`** | **22 / 10 (Original)** | **0.8210** | **0.9007** | **0.9487** | **0.8872** | **Retained** |
| 2 | `S2_EDGE_CAUSAL` | 22 / 16 (+6 causal edge features) | 0.8041 | 0.8730 | 0.9275 | 0.8652 | Rejected |
| 3 | `S2_INCIDENT_AGG` | 38 / 10 (+16 split-local edge aggs) | 0.7998 | 0.8736 | 0.9263 | 0.8636 | Rejected |
| 4 | `S2_TEMP_PLUS_AGG` | 44 / 10 (+6 temporal + 16 aggs) | 0.7795 | 0.8448 | 0.9010 | 0.8388 | Rejected |
| 5 | `S2_EDGE_PLUS_TEMP` | 28 / 16 (+6 edge + 6 temporal) | 0.7749 | 0.8448 | 0.8904 | 0.8340 | Rejected |
| 6 | `S2_FULL_ABC` | 44 / 16 (all three families) | 0.7776 | 0.8456 | 0.8740 | 0.8303 | Rejected |
| 7 | `S2_NODE_TEMPORAL` | 28 / 10 (+6 rolling temporal) | 0.7725 | 0.8304 | 0.8510 | 0.8163 | Rejected |

## Key Observations
- **Why Extra Features Hurt Validation Generalization:**
  1. Rolling temporal window counts (`1h`, `6h`, `24h` relative to `cutoff_ts`) and `decay_1h` experience distribution shift between the `55%` training horizon and `70%` validation horizon.
  2. Appending 16 incident edge aggregations (`S2_INCIDENT_AGG`) or 6 edge features (`S2_EDGE_CAUSAL`) dilutes the input `LayerNorm` and linear projection on `1,800`-node graphs, whereas `BiDirGatedEdgeGATv2` already performs learned edge-embedding pooling internally.
- Following Part 3 selection rules, **none** of the candidate feature additions improved validation performance, so **`S2_CTRL` (22 node + 10 edge features)** is retained for Stage 3.
