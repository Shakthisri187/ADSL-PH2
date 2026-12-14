# Stage 1: Loss Function & Training Optimization Results

**Source JSON:** [`backend/models/adsl_opt_optimization/stage1_loss_optimization/stage1_results.json`](file:///c:/Users/prasu/OneDrive/Projects/FinalYr/backend/models/adsl_opt_optimization/stage1_loss_optimization/stage1_results.json)  
**Evaluation Scope:** Validation split (`val_data.eval_mask`) ONLY across all 5 independent data seeds `[101, 202, 303, 404, 505]` (`model_seed=42`). Test data was untouched.  
**Total Duration:** `4827.3s` (~80.5 minutes across 20 experiments × 5 data seeds = 100 runs).

---

## Ranked Validation Results

| Rank | Experiment ID | Key Change vs. Control | Val Macro F1 | Val MULE F1 | Val MULE P | Val MULE R | Val PR-AUC | Balanced Score | Duration (s) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`S1_LS02`** | **Label smoothing `0.02`** | **0.8210** | **0.9007** | **0.886** | **0.919** | **0.9487** | **0.8872** | 241.76 |
| 2 | `S1_CTRL` | Baseline (`focal g=1.0, sp=0.35, ls=0.0, lr=0.0025, do=0.30`) | 0.8183 | 0.8979 | 0.885 | 0.914 | 0.9474 | 0.8849 | 314.31 |
| 3 | `S1_WD1E4` | `wd=1e-4` | 0.8183 | 0.8979 | 0.885 | 0.914 | 0.9474 | 0.8849 | 209.80 |
| 4 | `S1_WD1E3` | `wd=1e-3` | 0.8183 | 0.8979 | 0.885 | 0.914 | 0.9474 | 0.8849 | 194.76 |
| 5 | `S1_PLATEAU` | `ReduceLROnPlateau` | 0.8175 | 0.8943 | 0.874 | 0.919 | 0.9476 | 0.8834 | 191.68 |
| 6 | `S1_DO40` | `dropout=0.40` | 0.8155 | 0.8943 | 0.855 | 0.938 | 0.9489 | 0.8831 | 221.86 |
| 7 | `S1_LR003` | `lr=0.003` | 0.8153 | 0.8940 | 0.859 | 0.933 | 0.9493 | 0.8830 | 213.22 |
| 8 | `S1_G05` | Focal `gamma=0.5` | 0.8140 | 0.8904 | 0.856 | 0.934 | 0.9484 | 0.8811 | 235.01 |
| 9 | `S1_G15` | Focal `gamma=1.5` | 0.8155 | 0.8894 | 0.853 | 0.932 | 0.9468 | 0.8808 | 277.16 |
| 10 | `S1_MULE125` | `1.25x` MULE class boost | 0.8118 | 0.8893 | 0.851 | 0.939 | 0.9488 | 0.8800 | 217.82 |
| 11 | `S1_EFF99` | Effective-number (`beta=0.99`) | 0.8141 | 0.8894 | 0.855 | 0.929 | 0.9451 | 0.8798 | 238.80 |
| 12 | `S1_DO50` | `dropout=0.50` | 0.8131 | 0.8869 | 0.839 | 0.944 | 0.9456 | 0.8787 | 224.03 |
| 13 | `S1_CE35` | Cross-Entropy (`sp=0.35`) | 0.8125 | 0.8834 | 0.847 | 0.928 | 0.9495 | 0.8784 | 220.65 |
| 14 | `S1_LS05` | Label smoothing `0.05` | 0.8106 | 0.8842 | 0.835 | 0.949 | 0.9497 | 0.8781 | 274.73 |
| 15 | `S1_G20` | Focal `gamma=2.0` | 0.8107 | 0.8870 | 0.846 | 0.939 | 0.9428 | 0.8770 | 230.52 |
| 16 | `S1_DO20` | `dropout=0.20` | 0.8082 | 0.8811 | 0.840 | 0.935 | 0.9447 | 0.8747 | 203.60 |
| 17 | `S1_LR001` | `lr=0.001` | 0.8094 | 0.8833 | 0.842 | 0.933 | 0.9403 | 0.8745 | 288.95 |
| 18 | `S1_EFF999` | Effective-number (`beta=0.999`) | 0.8007 | 0.8751 | 0.799 | 0.969 | **0.9547** | 0.8729 | 232.79 |
| 19 | `S1_CE50` | Cross-Entropy (`sp=0.50`) | 0.8057 | 0.8718 | 0.841 | 0.911 | 0.9434 | 0.8701 | 271.15 |
| 20 | `S1_LR0003` | `lr=0.0003` | 0.7948 | 0.8583 | 0.782 | 0.954 | 0.9135 | 0.8526 | 316.44 |

## Key Observations
- **`S1_LS02` (`label_smoothing=0.02`)** improved every primary balanced metric simultaneously over `S1_CTRL`: Macro F1 (`+0.0027`), MULE F1 (`+0.0028`), MULE Precision (`+0.001`), MULE Recall (`+0.005`), and PR-AUC (`+0.0013`).
- **`S1_EFF999`** achieved the highest raw PR-AUC (`0.9547`) and MULE Recall (`0.969`), but severely degraded MULE Precision (`0.799`) and Macro F1 (`0.8007`), so it was rejected by the balanced selection rule.
- **`lr=0.0003`** underfit within the 150-epoch/patience-35 budget (`0.7948` Macro F1).
- Selected **`S1_LS02`** for Stage 2.
