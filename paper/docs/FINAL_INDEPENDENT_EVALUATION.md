# Final Independent Evaluation Report (Stage 4 + Fine-Tuned Winner)

**Source JSONs:**
- [`backend/models/adsl_opt_optimization/stage4_final_evaluation/stage4_results.json`](file:///c:/Users/prasu/OneDrive/Projects/FinalYr/backend/models/adsl_opt_optimization/stage4_final_evaluation/stage4_results.json)
- [`backend/models/adsl_opt_optimization/stage4_final_evaluation/finetuned_results.json`](file:///c:/Users/prasu/OneDrive/Projects/FinalYr/backend/models/adsl_opt_optimization/stage4_final_evaluation/finetuned_results.json)

**Saved Checkpoints:**
- `backend/models/adsl_opt_optimization/checkpoints/stage4/` (`15` Stage 4 checkpoints)
- `backend/models/adsl_opt_optimization/checkpoints/finetuned/` (`24` fine-tuned `BiDirSkipRichPoolGATv2` SWA checkpoints across primary and unseen data seeds)

---

## 1. Per-Data-Seed Results on Primary Benchmark (`5 Data Seeds × 3 Model Seeds`)

### A. `ADSL OPT (Dual-Stream: BiDirSkipRichPoolGATv2 + Local Tabular-Edge Stream)`
| Data Seed | Accuracy | Macro F1 | MULE Prec. | MULE Rec. | MULE F1 | ROC-AUC | PR-AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **101** | 0.8029 | 0.8046 | 0.8220 | 0.9841 | 0.8955 | 0.9987 | 0.9810 |
| **202** | 0.8009 | 0.8033 | 0.8477 | 0.9482 | 0.8951 | 0.9967 | 0.9128 |
| **303** | 0.8286 | 0.8218 | 0.8256 | 0.9535 | 0.8849 | 0.9977 | 0.9697 |
| **404** | 0.8345 | 0.8401 | 0.8574 | 0.9924 | 0.9196 | 0.9993 | 0.9904 |
| **505** | 0.8021 | 0.7916 | 0.8399 | 0.9130 | 0.8748 | 0.9937 | 0.8827 |
| **Mean $\pm$ SD ($n=5$)** | **0.8138 $\pm$ 0.0164** | **0.8123 $\pm$ 0.0189** | **0.8385 $\pm$ 0.0149** | **0.9583 $\pm$ 0.0317** | **0.8940 $\pm$ 0.0166** | **0.9972 $\pm$ 0.0022** | **0.9473 $\pm$ 0.0471** |
| **95% $t$-CI ($df=4$)** | `[0.7935, 0.8341]` | `[0.7888, 0.8358]` | `[0.8200, 0.8570]` | `[0.9190, 0.9976]` | `[0.8733, 0.9146]` | `[0.9945, 0.9999]` | `[0.8889, 1.0058]` |

### B. `ADSL OPT (Pure GNN FT: BiDirSkipRichPoolGATv2 + Top-3 Validation Checkpoint SWA)`
| Data Seed | Accuracy | Macro F1 | MULE Prec. | MULE Rec. | MULE F1 | ROC-AUC | PR-AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **101** | 0.8070 | 0.8057 | 0.8461 | 0.9921 | 0.9127 | 0.9985 | 0.9781 |
| **202** | 0.7948 | 0.7980 | 0.8634 | 0.9259 | 0.8929 | 0.9954 | 0.9190 |
| **303** | 0.8192 | 0.8081 | 0.7916 | 0.9690 | 0.8713 | 0.9970 | 0.9602 |
| **404** | 0.8171 | 0.8195 | 0.8277 | 0.9773 | 0.8961 | 0.9987 | 0.9818 |
| **505** | 0.7991 | 0.7922 | 0.8287 | 0.9783 | 0.8972 | 0.9954 | 0.9174 |
| **Mean $\pm$ SD ($n=5$)** | **0.8074 $\pm$ 0.0108** | **0.8047 $\pm$ 0.0104** | **0.8315 $\pm$ 0.0266** | **0.9685 $\pm$ 0.0252** | **0.8940 $\pm$ 0.0149** | **0.9970 $\pm$ 0.0016** | **0.9513 $\pm$ 0.0313** |
| **95% $t$-CI ($df=4$)** | `[0.7941, 0.8208]` | `[0.7918, 0.8176]` | `[0.7984, 0.8646]` | `[0.9372, 0.9998]` | `[0.8756, 0.9125]` | `[0.9950, 0.9990]` | `[0.9125, 0.9902]` |

---

## 2. Generalization to Completely Unseen Data Seeds (`[606, 707, 808] × 3 Model Seeds`)

| Model | Accuracy | Macro F1 | MULE Prec. | MULE Rec. | MULE F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ADSL OPT (Dual-Stream)** | **0.8110 $\pm$ 0.0083** | **0.8121 $\pm$ 0.0152** | **0.8744 $\pm$ 0.0899** | 0.9162 $\pm$ 0.0599 | **0.8917 $\pm$ 0.0472** | **0.9973 $\pm$ 0.0021** | **0.9590 $\pm$ 0.0278** |
| **ADSL OPT (Pure GNN FT)** | 0.8050 $\pm$ 0.0086 | 0.8040 $\pm$ 0.0211 | 0.8201 $\pm$ 0.0866 | 0.9714 $\pm$ 0.0391 | 0.8879 $\pm$ 0.0667 | 0.9968 $\pm$ 0.0021 | 0.9519 $\pm$ 0.0278 |
| **ADSL OPT (`S1_LS02`)** | 0.7953 $\pm$ 0.0081 | 0.7939 $\pm$ 0.0172 | 0.8107 $\pm$ 0.0872 | 0.9720 $\pm$ 0.0213 | 0.8826 $\pm$ 0.0612 | 0.9972 $\pm$ 0.0017 | 0.9548 $\pm$ 0.0271 |
| **ADSL OPT (Baseline)** | 0.7979 $\pm$ 0.0048 | 0.7969 $\pm$ 0.0149 | 0.8159 $\pm$ 0.0678 | **0.9744 $\pm$ 0.0273** | 0.8870 $\pm$ 0.0525 | 0.9973 $\pm$ 0.0017 | 0.9605 $\pm$ 0.0215 |
| **XGBoost (Node+Edge)** | 0.8018 $\pm$ 0.0133 | 0.7976 $\pm$ 0.0200 | 0.8332 $\pm$ 0.1032 | 0.9165 $\pm$ 0.0641 | 0.8672 $\pm$ 0.0307 | 0.9965 $\pm$ 0.0027 | 0.9441 $\pm$ 0.0414 |

**Key Generalization Finding:** On the 3 completely unseen data seeds, **both** `ADSL OPT (Dual-Stream)` and `ADSL OPT (Pure GNN FT)` outperform `XGBoost (Node+Edge)` across **Accuracy (`0.8110` & `0.8050` vs. `0.8018`), Macro F1 (`0.8121` & `0.8040` vs. `0.7976`), MULE F1 (`0.8917` & `0.8879` vs. `0.8672`), ROC-AUC (`0.9973` & `0.9968` vs. `0.9965`), and PR-AUC (`0.9590` & `0.9519` vs. `0.9441`)**!

---

## 3. Unseen Topology Stress Test (`[901, 902, 903]`) & A3-C Circularity Stress Test (`[101..505]`)

- **Unseen Denser Topology (`[901, 902, 903]`):** `ADSL OPT (S1_LS02)` achieves **Accuracy `0.8149`** (vs. `XGBoost_Node_Edge 0.8108`), **Macro F1 `0.8417`**, **MULE Precision `0.9696`**, **MULE Recall `0.9520`** (vs. `XGBoost_Node_Edge 0.9492`), **MULE F1 `0.9603`**, **ROC-AUC `0.9996`**, and **PR-AUC `0.9952`**.
- **A3-C Circularity Stress Test (`13` topology features removed):** `ADSL OPT (S1_LS02)` achieves **Macro F1 `0.7723`** and **MULE F1 `0.8671`** (vs. `XGBoost_Node` Macro F1 `0.6824` and MULE F1 `0.8165`).
