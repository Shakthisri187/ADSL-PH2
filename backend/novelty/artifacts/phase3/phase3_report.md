# Phase 3: Supervised vs. Novelty vs. Combined Fusion

5 data seeds × 3 model seeds (15 runs per variant). Supervised models (`XGBoost`, `ADSL_OPT`) were trained on `normal + known` topologies only (never seeing held-out topologies). `EdgeGAE` was trained strictly on normal-only traffic. All thresholds were set on normal-only `val` active accounts at 5% FPR (and 1% FPR).

## Run metadata

```json
{
  "command": "python -m novelty.scripts.phase3_fusion --data-seeds 101 202 303 404 505 --model-seeds 42 123 456",
  "data_seeds": [
    101,
    202,
    303,
    404,
    505
  ],
  "model_seeds": [
    42,
    123,
    456
  ],
  "total_seconds": 547.43,
  "environment": {
    "python": "3.12.7",
    "platform": "Windows-11-10.0.26300-SP0",
    "torch": "2.11.0+cpu",
    "cuda_available": false
  }
}
```

## Known vs. Held-Out Comparison @ 5% Normal Val-FPR

| Variant | Known ROC-AUC | Known Rec@5% | Known Prec@5% | Held-Out ROC-AUC | Held-Out Rec@5% | Held-Out Prec@5% | Innocent FPR@5% |
|---|---|---|---|---|---|---|---|
| XGBoost (Sup) | 0.9441 ± 0.0227 | 0.8655 ± 0.0359 | 0.2767 ± 0.0339 | 0.5567 ± 0.0371 | 0.1095 ± 0.0330 | 0.1398 ± 0.0348 | 0.0587 ± 0.0094 |
| ADSL_OPT (Sup) | 0.9587 ± 0.0211 | 0.9046 ± 0.0278 | 0.2394 ± 0.0260 | 0.5665 ± 0.0471 | 0.1255 ± 0.0375 | 0.1437 ± 0.0333 | 0.0653 ± 0.0113 |
| Sup_Blend (XGB+OPT) | 0.9584 ± 0.0219 | 0.8946 ± 0.0161 | 0.2704 ± 0.0339 | 0.5574 ± 0.0422 | 0.1167 ± 0.0286 | 0.1441 ± 0.0326 | 0.0611 ± 0.0094 |
| EdgeGAE (Novelty) | 0.9389 ± 0.0161 | 0.8480 ± 0.0437 | 0.3038 ± 0.0255 | 0.7268 ± 0.0192 | 0.2588 ± 0.0315 | 0.3072 ± 0.0414 | 0.0513 ± 0.0051 |
| Fusion_OR_matched | 0.9638 ± 0.0129 | 0.8817 ± 0.0251 | 0.3167 ± 0.0220 | 0.6765 ± 0.0456 | 0.1889 ± 0.0262 | 0.2523 ± 0.0391 | 0.0493 ± 0.0047 |
| Fusion_OR_union | 0.9580 ± 0.0206 | 0.8946 ± 0.0161 | 0.2023 ± 0.0222 | 0.6663 ± 0.0386 | 0.2997 ± 0.0411 | 0.2266 ± 0.0353 | 0.0901 ± 0.0096 |
| Fusion_Blend | 0.9663 ± 0.0129 | 0.8817 ± 0.0251 | 0.2839 ± 0.0307 | 0.7174 ± 0.0237 | 0.2200 ± 0.0469 | 0.2505 ± 0.0620 | 0.0583 ± 0.0081 |
| Fusion_ExtraFeat | 0.9478 ± 0.0185 | 0.8620 ± 0.0363 | 0.2725 ± 0.0418 | 0.6129 ± 0.0383 | 0.1607 ± 0.0571 | 0.1927 ± 0.0526 | 0.0591 ± 0.0157 |

## Held-Out Per-Topology Recall @ 5% Val-FPR

| Variant | DORMANT_BURST | MERCHANT_MASK | PEEL_CHAIN | SCATTER_GATHER | SLOW_LAYERING |
|---|---|---|---|---|---|
| XGBoost (Sup) | 0.3259 ± 0.1627 | 0.0500 ± 0.0791 | 0.0692 ± 0.0314 | 0.0836 ± 0.0386 | 0.0705 ± 0.0446 |
| ADSL_OPT (Sup) | 0.3633 ± 0.1824 | 0.1167 ± 0.1375 | 0.0634 ± 0.0430 | 0.0961 ± 0.0453 | 0.0913 ± 0.0651 |
| Sup_Blend (XGB+OPT) | 0.3416 ± 0.1506 | 0.0500 ± 0.0791 | 0.0711 ± 0.0315 | 0.0920 ± 0.0466 | 0.0791 ± 0.0426 |
| EdgeGAE (Novelty) | 0.9363 ± 0.0647 | 0.0750 ± 0.1553 | 0.2993 ± 0.0787 | 0.0808 ± 0.0395 | 0.0378 ± 0.0239 |
| Fusion_OR_matched | 0.7908 ± 0.0965 | 0.0500 ± 0.1035 | 0.1453 ± 0.0441 | 0.0724 ± 0.0387 | 0.0403 ± 0.0215 |
| Fusion_OR_union | 0.9363 ± 0.0647 | 0.1000 ± 0.1717 | 0.3304 ± 0.0674 | 0.1461 ± 0.0508 | 0.0910 ± 0.0410 |
| Fusion_Blend | 0.8489 ± 0.1014 | 0.0500 ± 0.1035 | 0.2171 ± 0.0876 | 0.0744 ± 0.0343 | 0.0452 ± 0.0121 |
| Fusion_ExtraFeat | 0.4112 ± 0.1733 | 0.0667 ± 0.0800 | 0.1829 ± 0.1121 | 0.0967 ± 0.0396 | 0.0823 ± 0.0450 |

## False-Positive Impact on Innocent Lookalikes @ 5% Val-FPR

| Variant | FAMILY | PAYROLL | SHOP |
|---|---|---|---|
| XGBoost (Sup) | 0.0511 ± 0.0349 | 0.2000 ± 0.2619 | 0.3944 ± 0.2260 |
| ADSL_OPT (Sup) | 0.0399 ± 0.0245 | 0.2267 ± 0.2374 | 0.2444 ± 0.3864 |
| Sup_Blend (XGB+OPT) | 0.0454 ± 0.0360 | 0.2000 ± 0.2619 | 0.3889 ± 0.2264 |
| EdgeGAE (Novelty) | 0.0268 ± 0.0164 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Fusion_OR_matched | 0.0261 ± 0.0239 | 1.0000 ± 0.0000 | 0.9944 ± 0.0215 |
| Fusion_OR_union | 0.0594 ± 0.0319 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Fusion_Blend | 0.0305 ± 0.0272 | 1.0000 ± 0.0000 | 0.9944 ± 0.0215 |
| Fusion_ExtraFeat | 0.0390 ± 0.0248 | 0.2267 ± 0.2915 | 0.5556 ± 0.2307 |
