# ADSLUnifiedModel Benchmark Results (5 Data Seeds × 3 Model Seeds = 15 Runs)

Single-checkpoint dual-branch model (`BiDirGatedEdgeGATv2` + normal-only `EdgeGAE`, weights `0.55 / 0.45`, thresholds calibrated strictly on normal-only `val` at 5% FPR). Runtime: `448.81 s` on CPU.

## Overall Comparison (Known, Held-Out Unseen, and Mixed Topologies @ 5% Val-FPR)

| Model | Known ROC-AUC | Known Rec@5% | Held-Out ROC-AUC | Held-Out Rec@5% | Held-Out Prec@5% | Mixed ROC-AUC | Mixed Rec@5% | Innocent FPR@5% |
|---|---|---|---|---|---|---|---|---|
| ADSL_OPT (Sup Branch) | 0.9587 ± 0.0211 | 0.9046 ± 0.0278 | 0.5665 ± 0.0471 | 0.1255 ± 0.0375 | 0.1437 ± 0.0333 | 0.6613 ± 0.0369 | 0.3264 ± 0.0378 | 0.0653 ± 0.0113 |
| EdgeGAE (Nov Branch) | 0.9389 ± 0.0161 | 0.8480 ± 0.0437 | 0.7268 ± 0.0192 | 0.2588 ± 0.0315 | 0.3072 ± 0.0414 | 0.7796 ± 0.0120 | 0.4065 ± 0.0270 | 0.0513 ± 0.0051 |
| **ADSLUnifiedModel (Combined)** | 0.9648 ± 0.0126 | 0.8834 ± 0.0252 | 0.7239 ± 0.0249 | 0.2578 ± 0.0364 | 0.2991 ± 0.0418 | 0.7830 ± 0.0154 | 0.4168 ± 0.0287 | 0.0529 ± 0.0040 |

## Held-Out Per-Topology Recall @ 5% Val-FPR

| Model | DORMANT_BURST | MERCHANT_MASK | PEEL_CHAIN | SCATTER_GATHER | SLOW_LAYERING |
|---|---|---|---|---|---|
| ADSL_OPT (Sup Branch) | 0.3633 ± 0.1824 | 0.1167 ± 0.1375 | 0.0634 ± 0.0430 | 0.0961 ± 0.0453 | 0.0913 ± 0.0651 |
| EdgeGAE (Nov Branch) | 0.9363 ± 0.0647 | 0.0750 ± 0.1553 | 0.2993 ± 0.0787 | 0.0808 ± 0.0395 | 0.0378 ± 0.0239 |
| ADSLUnifiedModel (Combined) | 0.9363 ± 0.0647 | 0.0750 ± 0.1553 | 0.2883 ± 0.0790 | 0.0869 ± 0.0339 | 0.0439 ± 0.0354 |

## Paired 5-Seed Significance (`ADSLUnifiedModel` vs. `ADSL_OPT`)

| Split : Metric | Mean Gain (Unified − OPT) | Paired 5-Seed p-value |
|---|---|---|
| test_known:roc_auc | +0.0061 | 0.35680 |
| test_known:pr_auc | -0.0161 | 0.04732 |
| test_known:recall@fpr_5 | -0.0212 | 0.02027 |
| test_heldout:roc_auc | +0.1574 | 0.00165 |
| test_heldout:pr_auc | +0.0846 | 0.00159 |
| test_heldout:recall@fpr_5 | +0.1323 | 0.00049 |
| test_mixed:roc_auc | +0.1217 | 0.00177 |
| test_mixed:pr_auc | +0.0830 | 0.00115 |
| test_mixed:recall@fpr_5 | +0.0904 | 0.00068 |