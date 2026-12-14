# Phase 4: Pattern Discovery — Clustering of Novelty-Flagged Embeddings

EdgeGAE trained strictly on normal-only `train` (`0–55%`); flagged accounts on `test_mixed` at 5% normal-only val-FPR clustered using HDBSCAN and K-Means (k=6).

## Summary Metrics across 5 Seeds

| Clustering Method | NMI (mean ± std) | ARI (mean) |
|---|---|---|
| HDBSCAN | 0.3292 ± 0.0805 | 0.1438 |
| K-Means (k=6) | 0.3095 ± 0.0456 | 0.1360 |

## Representative Cluster Breakdown (Seed 101 — HDBSCAN)

| Cluster | Size | Avg Deg | Fan-In | Fan-Out | Avg Dwell (s) | Cross-Bank | Dominant Group | Purity | Top 3 Groups |
|---|---|---|---|---|---|---|---|---|---|
| NOISE (-1) | 32 | 19.84 | 11.56 | 8.28 | 288262.0 | 0.589 | heldout:DORMANT_BURST | 0.28 | heldout:DORMANT_BURST(9), normal:ORDINARY(7), heldout:PEEL_CHAIN(3) |
| C0 | 8 | 10.62 | 3.25 | 7.38 | 324511.3 | 0.608 | known:MULTI_HOP_CHAIN | 0.38 | known:MULTI_HOP_CHAIN(3), heldout:DORMANT_BURST(2), lookalike:FAMILY(1) |
| C1 | 19 | 10.16 | 3.79 | 6.37 | 450730.6 | 0.394 | normal:ORDINARY | 0.42 | normal:ORDINARY(8), heldout:DORMANT_BURST(5), known:DIAMOND_SPLIT_MERGE(3) |
| C2 | 37 | 90.81 | 66.76 | 24.05 | 118005.8 | 0.641 | normal:ORDINARY | 0.57 | normal:ORDINARY(21), lookalike:PAYROLL(5), known:RAPID_FORWARDING(2) |
| C3 | 8 | 306.25 | 288.0 | 18.25 | 17155.2 | 0.635 | lookalike:SHOP | 0.88 | lookalike:SHOP(7), heldout:PEEL_CHAIN(1) |
| C4 | 9 | 157.78 | 142.33 | 15.44 | 200258.5 | 0.56 | lookalike:SHOP | 0.44 | lookalike:SHOP(4), known:MULTI_HOP_CHAIN(1), known:MULE_DISPERSION_AND_SINK(1) |

## Representative Cluster Breakdown (Seed 101 — K-Means (k=6))

| Cluster | Size | Avg Deg | Fan-In | Fan-Out | Avg Dwell (s) | Cross-Bank | Dominant Group | Purity | Top 3 Groups |
|---|---|---|---|---|---|---|---|---|---|
| C0 | 6 | 7.67 | 2.83 | 4.83 | 174188.1 | 0.567 | heldout:DORMANT_BURST | 0.50 | heldout:DORMANT_BURST(3), normal:ORDINARY(3) |
| C1 | 41 | 83.24 | 60.78 | 22.46 | 147691.8 | 0.636 | normal:ORDINARY | 0.54 | normal:ORDINARY(22), lookalike:PAYROLL(5), known:RAPID_FORWARDING(3) |
| C2 | 20 | 10.05 | 3.7 | 6.35 | 456999.2 | 0.41 | normal:ORDINARY | 0.40 | normal:ORDINARY(8), heldout:DORMANT_BURST(6), known:DIAMOND_SPLIT_MERGE(3) |
| C3 | 5 | 6.6 | 3.2 | 3.4 | 218063.8 | 0.641 | heldout:DORMANT_BURST | 0.60 | heldout:DORMANT_BURST(3), heldout:SCATTER_GATHER(1), heldout:PEEL_CHAIN(1) |
| C4 | 30 | 143.93 | 129.27 | 14.67 | 192991.6 | 0.582 | lookalike:SHOP | 0.40 | lookalike:SHOP(12), known:MULTI_HOP_CHAIN(3), heldout:PEEL_CHAIN(3) |
| C5 | 11 | 12.0 | 4.18 | 7.82 | 318126.9 | 0.612 | known:MULTI_HOP_CHAIN | 0.27 | known:MULTI_HOP_CHAIN(3), heldout:DORMANT_BURST(3), normal:ORDINARY(2) |
