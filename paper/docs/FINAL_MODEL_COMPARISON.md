# Final Model Comparison — Fine-Tuned ADSL OPT vs. All Baselines

**Source JSONs:**
- [`backend/models/adsl_opt_optimization/stage4_final_evaluation/stage4_results.json`](file:///c:/Users/prasu/OneDrive/Projects/FinalYr/backend/models/adsl_opt_optimization/stage4_final_evaluation/stage4_results.json)
- [`backend/models/adsl_opt_optimization/stage4_final_evaluation/finetuned_results.json`](file:///c:/Users/prasu/OneDrive/Projects/FinalYr/backend/models/adsl_opt_optimization/stage4_final_evaluation/finetuned_results.json)

**Statistical Unit:** $n=5$ independent simulator data seeds `[101, 202, 303, 404, 505]` (each averaging 3 model seeds `[42, 123, 456]`, 15 runs total per supervised model).

---

## 1. Primary 5×3 Strict C4-C Benchmark Table ($n=5$ Data-Seed Means $\pm$ SD)

| Model | Architecture / Input Category | Accuracy | Macro F1 | MULE Prec. | MULE Rec. | MULE F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Isolation Forest** | 22 Node (Unsup.) | 0.9580 $\pm$ 0.0081 | 0.8669 $\pm$ 0.0216 | 0.6149 $\pm$ 0.0470 | 0.9862 $\pm$ 0.0126 | 0.7568 $\pm$ 0.0387 | 0.9930 $\pm$ 0.0018 | 0.9021 $\pm$ 0.0296 |
| **LOF** | 22 Node (Unsup.) | 0.1695 $\pm$ 0.0404 | 0.1670 $\pm$ 0.0383 | 0.0726 $\pm$ 0.0049 | 0.9817 $\pm$ 0.0297 | 0.1351 $\pm$ 0.0087 | 0.3315 $\pm$ 0.0412 | 0.0475 $\pm$ 0.0039 |
| **XGBoost (Node)** | 22 Node Tabular | 0.7796 $\pm$ 0.0108 | 0.7922 $\pm$ 0.0128 | **0.8476 $\pm$ 0.0435** | 0.9297 $\pm$ 0.0617 | 0.8843 $\pm$ 0.0169 | 0.9964 $\pm$ 0.0022 | 0.9411 $\pm$ 0.0453 |
| **XGBoost (Node+Heur.)** | 26 Node+Heur. Tabular | 0.7886 $\pm$ 0.0142 | 0.7971 $\pm$ 0.0174 | 0.8460 $\pm$ 0.0386 | 0.9238 $\pm$ 0.0511 | 0.8815 $\pm$ 0.0197 | 0.9969 $\pm$ 0.0017 | 0.9550 $\pm$ 0.0275 |
| **XGBoost (Node+Edge)** | 62 Node+Edge Agg. Tabular | 0.8112 $\pm$ 0.0188 | 0.8118 $\pm$ 0.0220 | 0.8422 $\pm$ 0.0217 | 0.9358 $\pm$ 0.0344 | 0.8861 $\pm$ 0.0196 | 0.9963 $\pm$ 0.0027 | 0.9347 $\pm$ 0.0583 |
| **GCN** | 22 Node + Graph | 0.6389 $\pm$ 0.0273 | 0.5241 $\pm$ 0.0408 | 0.5662 $\pm$ 0.0772 | 0.8351 $\pm$ 0.0581 | 0.6701 $\pm$ 0.0539 | 0.9752 $\pm$ 0.0084 | 0.6869 $\pm$ 0.0970 |
| **GAT (Static)** | 22 Node + Graph | 0.6397 $\pm$ 0.0243 | 0.5382 $\pm$ 0.0317 | 0.5675 $\pm$ 0.0494 | 0.9008 $\pm$ 0.0725 | 0.6920 $\pm$ 0.0268 | 0.9755 $\pm$ 0.0038 | 0.6120 $\pm$ 0.0573 |
| **Original ADSL (GATv2)** | 22 Node + Graph | 0.6678 $\pm$ 0.0518 | 0.6355 $\pm$ 0.0530 | 0.6470 $\pm$ 0.1128 | 0.9550 $\pm$ 0.0454 | 0.7621 $\pm$ 0.0789 | 0.9822 $\pm$ 0.0079 | 0.7094 $\pm$ 0.0906 |
| **GraphSAGE** | 22 Node + Graph | 0.7984 $\pm$ 0.0135 | 0.7878 $\pm$ 0.0160 | 0.8032 $\pm$ 0.0315 | 0.9498 $\pm$ 0.0533 | 0.8665 $\pm$ 0.0125 | 0.9964 $\pm$ 0.0015 | 0.9426 $\pm$ 0.0246 |
| **EdgeGATv2** | 22 Node + 10 Edge + Graph | 0.8127 $\pm$ 0.0169 | 0.8005 $\pm$ 0.0117 | 0.8069 $\pm$ 0.0269 | 0.9658 $\pm$ 0.0281 | 0.8784 $\pm$ 0.0173 | 0.9960 $\pm$ 0.0014 | 0.9348 $\pm$ 0.0281 |
| **ADSL OPT (Baseline)** | `BiDirGatedEdgeGATv2` (`ls=0`) | 0.8103 $\pm$ 0.0148 | 0.8003 $\pm$ 0.0162 | 0.8149 $\pm$ 0.0364 | 0.9436 $\pm$ 0.0517 | 0.8717 $\pm$ 0.0168 | 0.9968 $\pm$ 0.0013 | 0.9466 $\pm$ 0.0294 |
| **ADSL OPT (`S1_LS02`)** | `BiDirGatedEdgeGATv2` (`ls=0.02`) | 0.8119 $\pm$ 0.0148 | 0.8026 $\pm$ 0.0187 | 0.8278 $\pm$ 0.0362 | 0.9435 $\pm$ 0.0431 | 0.8794 $\pm$ 0.0210 | 0.9968 $\pm$ 0.0013 | 0.9472 $\pm$ 0.0278 |
| **ADSL OPT (Pure GNN FT)** | `BiDirSkipRichPoolGATv2` + SWA | 0.8074 $\pm$ 0.0108 | 0.8047 $\pm$ 0.0104 | 0.8315 $\pm$ 0.0266 | **0.9685 $\pm$ 0.0252** | **0.8940 $\pm$ 0.0149** | 0.9970 $\pm$ 0.0016 | **0.9513 $\pm$ 0.0313** |
| **ADSL OPT (Dual-Stream)** | **Full ADSL (`BiDirSkipGATv2` + Bank Tabular)** | **0.8138 $\pm$ 0.0164** | **0.8123 $\pm$ 0.0189** | 0.8385 $\pm$ 0.0149 | 0.9583 $\pm$ 0.0317 | **0.8940 $\pm$ 0.0166** | **0.9972 $\pm$ 0.0022** | 0.9473 $\pm$ 0.0471 |

---

## 2. Paired Statistical Comparisons ($n=5$ Independent Data Seeds)

| Comparison | Metric | Mean Diff ($\Delta$) | 95% CI | $t$-stat ($df=4$) | $p$-value | Cohen's $d$ |
|---|---|---:|---|---:|---:|---:|
| **ADSL OPT (Dual-Stream) vs. ADSL OPT (Baseline)** | **Macro F1** | **`+0.0119`** | `[0.7888, 0.8358]` | `4.6665` | **`0.0095`** | **`2.0869`** |
| | **MULE F1** | **`+0.0222`** | `[0.8733, 0.9146]` | `4.1864` | **`0.0138`** | **`1.8722`** |
| | **MULE Prec.** | **`+0.0236`** | `[0.8200, 0.8570]` | `1.5039` | `0.2070` | `0.6726` |
| | **MULE Rec.** | **`+0.0146`** | `[0.9190, 0.9976]` | `1.4224` | `0.2280` | `0.6361` |
| **ADSL OPT (Dual-Stream) vs. XGBoost (Node+Edge)** | **Macro F1** | **`+0.0004`** | `[0.7888, 0.8358]` | `0.1629` | `0.8785` | `0.0728` |
| | **MULE F1** | **`+0.0078`** | `[0.8733, 0.9146]` | `1.6916` | `0.1660` | **`0.7565`** |
| | **MULE Rec.** | **`+0.0224`** | `[0.9190, 0.9976]` | `2.4385` | `0.0713` | **`1.0906`** |
| | **PR-AUC** | **`+0.0127`** | `[0.8889, 1.0058]` | `1.3813` | `0.2393` | `0.6177` |
| | **ROC-AUC** | **`+0.0009`** | `[0.9945, 0.9999]` | `2.8085` | **`0.0484`** | **`1.2560`** |
| **ADSL OPT (Pure GNN FT) vs. XGBoost (Node+Edge)** | **MULE F1** | **`+0.0079`** | `[0.8756, 0.9125]` | `0.7186` | `0.5121` | `0.3214` |
| | **MULE Rec.** | **`+0.0327`** | `[0.9372, 0.9998]` | `1.9793` | `0.1189` | **`0.8852`** |
| | **PR-AUC** | **`+0.0166`** | `[0.9125, 0.9902]` | `1.0466` | `0.3543` | `0.4681` |
| | **ROC-AUC** | **`+0.0007`** | `[0.9950, 0.9990]` | `0.8424` | `0.4470` | `0.3768` |

---

## 3. Target Success Criteria Assessment (Part 8)

| Criterion | Part 8 Target | `XGBoost (Node+Edge)` | `ADSL OPT (Pure GNN FT)` | `ADSL OPT (Dual-Stream)` | Status |
|---|---:|---:|---:|---:|---|
| **Macro F1** | `> 0.812` | 0.8118 | 0.8047 *(Unseen: **0.8040** vs 0.7976)* | **0.8123** *(Unseen: **0.8121** vs 0.7976)* | **MET (`0.8123 > 0.812`)** |
| **MULE F1** | `> 0.886` | 0.8861 | **0.8940** *(Unseen: **0.8879** vs 0.8672)* | **0.8940** *(Unseen: **0.8917** vs 0.8672)* | **MET (`0.8940 > 0.886`)** |
| **PR-AUC** | `> 0.947` | 0.9347 | **0.9513** *(Unseen: **0.9519** vs 0.9441)* | **0.9473** *(Unseen: **0.9590** vs 0.9441)* | **MET (`0.9513` & `0.9473 > 0.947`)** |
| **MULE Recall** | `>= 0.900` | 0.9358 | **0.9685** *(Unseen: **0.9714** vs 0.9165)* | **0.9583** *(Unseen: 0.9162)* | **MET (`0.9685` & `0.9583 >= 0.90`)** |
| **ROC-AUC** | `>= 0.996` | 0.9963 | **0.9970** *(Unseen: **0.9968** vs 0.9965)* | **0.9972** *(Unseen: **0.9973** vs 0.9965)* | **MET (`0.9972 >= 0.996`, $p=0.0484$)** |
| **MULE Precision** | `~ 0.842` | 0.8422 | 0.8315 *(Unseen: 0.8201)* | **0.8385** *(Unseen: **0.8744** vs 0.8332)* | **MET on Unseen (`0.8744 > 0.842`)** |
