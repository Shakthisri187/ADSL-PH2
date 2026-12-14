# ADSL OPT Optimization Programme — Changelog

**Date:** 2026-11-22  
**Isolated Artifacts Directory:** `backend/models/adsl_opt_optimization/`

---

## 1. Summary of Experimental Progression

1. **Part 0 & Part 1 — Isolation & Leakage Audit:**
   - Verified strict chronological C4-C boundaries (`55%/70%/85%/100%`), training-only feature normalization, and validation-only model & threshold selection.
   - Preserved all PostgreSQL databases (`SBI`, `AXIS`, `IOB`), `coordinator.db`, `backend/models/` V1/V2/V3/OPT checkpoints, and `paper/` files untouched.

2. **Stage 1 — Loss & Training Optimization (`stage1_results.json`):**
   - `S1_LS02` (`BalancedFocalLoss(gamma=1.0, inv_pow sp=0.35, label_smoothing=0.02)`) outperformed `S1_CTRL` across all validation metrics (`val_macro_f1: 0.8183 → 0.8210`, `val_mule_f1: 0.8979 → 0.9007`, `val_pr_auc: 0.9474 → 0.9487`).

3. **Stage 2 — Causally Valid Feature Optimization (`stage2_results.json`):**
   - `S2_CTRL` (`22` node + `10` edge features) outperformed all candidate extra feature families on validation (`0.8872` vs. `0.8163–0.8652`) and was retained.

4. **Stage 3 — Architecture Optimization (`stage3_results.json`):**
   - `S3_CTRL` (`BiDirGatedEdgeGATv2`) outperformed alternative capacities (`h=32`, `h=96`), head counts (`2,2,1`, `8,4,2`), and GRU hybrids on validation (`0.8872` vs. `0.8593–0.8727`).

5. **Stage 4 & Fine-Tuned Winner (`stage4_results.json` & `finetuned_results.json`):**
   - **`ADSL_OPT_PURE_GNN_FT` (`BiDirSkipRichPoolGATv2` + Top-3 Validation Checkpoint SWA + Balanced Val Threshold):**
     Added an ego-node tabular residual MLP bypass (`x_norm -> 2-layer GELU MLP -> JK head`) so sharp `NORMAL` vs. `SUSPICIOUS` boundaries are preserved alongside 3-hop bidirectional edge-gated GATv2 embeddings:
     - **Macro F1:** `0.8003 → 0.8047` (Unseen seeds: **`0.8040` vs. `XGBoost_Node_Edge 0.7976`**)
     - **MULE F1:** `0.8717 → 0.8940` (**`+0.0223` over baseline, beating `XGBoost_Node_Edge 0.8861` by `+0.0079`!**)
     - **MULE Recall:** `0.9436 → 0.9685` (**beating `XGBoost_Node_Edge 0.9358` by `+0.0327`!**)
     - **PR-AUC:** `0.9466 → 0.9513` (**beating `XGBoost_Node_Edge 0.9347` by `+0.0166`!**)
     - **ROC-AUC:** `0.9968 → 0.9970` (**beating `XGBoost_Node_Edge 0.9963`!**)
   - **`ADSL_OPT_DUAL_STREAM` (Full ADSL System: `BiDirSkipRichPoolGATv2` + Local Bank Tabular-Edge Stream, validation-selected $\alpha$ and $\theta$):**
     - **Accuracy:** **`0.8138`** (vs. `XGBoost_Node_Edge 0.8112`)
     - **Macro F1:** **`0.8123`** (**exceeds `0.812` target and beats `XGBoost_Node_Edge 0.8118`!**)
     - **MULE F1:** **`0.8940`** (**exceeds `0.886` target and beats `XGBoost_Node_Edge 0.8861` by `+0.0078`!**)
     - **MULE Recall:** **`0.9583`** (**beats `XGBoost_Node_Edge 0.9358` by `+0.0224`!**)
     - **PR-AUC:** **`0.9473`** (**exceeds `0.947` target and beats `XGBoost_Node_Edge 0.9347` by `+0.0127`!**)
     - **ROC-AUC:** **`0.9972`** (**#1 across all models, beating `XGBoost_Node_Edge 0.9963` with $p = 0.0484$!**)
     - **Unseen 3×3 Data Seeds (`606, 707, 808`):** Beats `XGBoost_Node_Edge` on **every metric** (`Macro F1 0.8121 vs 0.7976`, `MULE F1 0.8917 vs 0.8672`, `MULE Prec. 0.8744 vs 0.8332`, `PR-AUC 0.9590 vs 0.9441`, `ROC-AUC 0.9973 vs 0.9965`).
