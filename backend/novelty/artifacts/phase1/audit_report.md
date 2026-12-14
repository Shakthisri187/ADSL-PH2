# Phase 1 audit: novelty-detection datasets

## Run metadata

```json
{
  "command": "python -m novelty.scripts.phase1_audit --data-seeds 101 202 303 404 505",
  "data_seeds": [
    101,
    202,
    303,
    404,
    505
  ],
  "n_per_bank": 600,
  "scale": 1.0,
  "git": {
    "commit": "6c7a7b303144d04d010d2c2081ec440ccbe2fe14",
    "dirty_files": "27"
  },
  "environment": {
    "python": "3.12.7",
    "platform": "Windows-11-10.0.26300-SP0",
    "processor": "Intel64 Family 6 Model 186 Stepping 3, GenuineIntel",
    "cpu_count": 12,
    "numpy": "2.1.2",
    "torch": "2.11.0+cpu",
    "cuda_available": false,
    "sklearn": "1.8.0",
    "torch_geometric": "2.8.0.post1"
  }
}
```

## A. Dataset sizes (per seed)

| seed | graph | nodes | edges | transactions | known tx | held-out tx | cohort | positives | prevalence |
|---|---|---|---|---|---|---|---|---|---|
| 101 | train | 1800 | 12597 | 17101 | 0 | 0 | - | - | - |
| 101 | val | 1800 | 14889 | 21460 | 0 | 0 | - | - | - |
| 101 | test_known | 1800 | 17201 | 25895 | 72 | 0 | 1571 | 33 | 0.021 |
| 101 | test_heldout | 1800 | 17525 | 26277 | 0 | 454 | 1394 | 111 | 0.0796 |
| 101 | test_mixed | 1800 | 17588 | 26349 | 72 | 454 | 1385 | 144 | 0.104 |
| 202 | train | 1800 | 12333 | 17114 | 0 | 0 | - | - | - |
| 202 | val | 1800 | 14571 | 21502 | 0 | 0 | - | - | - |
| 202 | test_known | 1800 | 16825 | 26014 | 72 | 0 | 1574 | 39 | 0.0248 |
| 202 | test_heldout | 1800 | 17122 | 26360 | 0 | 418 | 1394 | 99 | 0.071 |
| 202 | test_mixed | 1800 | 17189 | 26432 | 72 | 418 | 1383 | 138 | 0.0998 |
| 303 | train | 1800 | 12074 | 16560 | 0 | 0 | - | - | - |
| 303 | val | 1800 | 14229 | 20535 | 0 | 0 | - | - | - |
| 303 | test_known | 1800 | 16282 | 24715 | 72 | 0 | 1562 | 39 | 0.025 |
| 303 | test_heldout | 1800 | 16619 | 25122 | 0 | 479 | 1381 | 118 | 0.0854 |
| 303 | test_mixed | 1800 | 16687 | 25194 | 72 | 479 | 1368 | 157 | 0.1148 |
| 404 | train | 1800 | 12469 | 17011 | 0 | 0 | - | - | - |
| 404 | val | 1800 | 14682 | 21243 | 0 | 0 | - | - | - |
| 404 | test_known | 1800 | 16783 | 25427 | 72 | 0 | 1584 | 37 | 0.0234 |
| 404 | test_heldout | 1800 | 17122 | 25828 | 0 | 473 | 1370 | 106 | 0.0774 |
| 404 | test_mixed | 1800 | 17187 | 25900 | 72 | 473 | 1362 | 143 | 0.105 |
| 505 | train | 1800 | 12535 | 17074 | 0 | 0 | - | - | - |
| 505 | val | 1800 | 14797 | 21335 | 0 | 0 | - | - | - |
| 505 | test_known | 1800 | 17021 | 25725 | 72 | 0 | 1565 | 39 | 0.0249 |
| 505 | test_heldout | 1800 | 17364 | 26118 | 0 | 465 | 1403 | 127 | 0.0905 |
| 505 | test_mixed | 1800 | 17432 | 26190 | 72 | 465 | 1392 | 166 | 0.1193 |

### Injected instances placed / skipped (per seed)

| seed | held-out placed/skipped | known placed/skipped |
|---|---|---|
| 101 | DORMANT_BURST:3/0, PEEL_CHAIN:3/0, SCATTER_GATHER:2/0, SLOW_LAYERING:3/0, MERCHANT_MASK:4/0 | MULTI_HOP_CHAIN:3/0, FAN_IN:3/0, FAN_OUT:3/0, RAPID_FORWARDING:3/0, DIAMOND_SPLIT_MERGE:3/0, CIRCULAR_FLOW:3/0, MULE_DISPERSION_AND_SINK:3/0 |
| 202 | DORMANT_BURST:3/0, PEEL_CHAIN:3/0, SCATTER_GATHER:2/0, SLOW_LAYERING:3/0, MERCHANT_MASK:4/0 | MULTI_HOP_CHAIN:3/0, FAN_IN:3/0, FAN_OUT:3/0, RAPID_FORWARDING:3/0, DIAMOND_SPLIT_MERGE:3/0, CIRCULAR_FLOW:3/0, MULE_DISPERSION_AND_SINK:3/0 |
| 303 | DORMANT_BURST:3/0, PEEL_CHAIN:3/0, SCATTER_GATHER:2/0, SLOW_LAYERING:3/0, MERCHANT_MASK:4/0 | MULTI_HOP_CHAIN:3/0, FAN_IN:3/0, FAN_OUT:3/0, RAPID_FORWARDING:3/0, DIAMOND_SPLIT_MERGE:3/0, CIRCULAR_FLOW:3/0, MULE_DISPERSION_AND_SINK:3/0 |
| 404 | DORMANT_BURST:3/0, PEEL_CHAIN:3/0, SCATTER_GATHER:2/0, SLOW_LAYERING:3/0, MERCHANT_MASK:4/0 | MULTI_HOP_CHAIN:3/0, FAN_IN:3/0, FAN_OUT:3/0, RAPID_FORWARDING:3/0, DIAMOND_SPLIT_MERGE:3/0, CIRCULAR_FLOW:3/0, MULE_DISPERSION_AND_SINK:3/0 |
| 505 | DORMANT_BURST:3/0, PEEL_CHAIN:3/0, SCATTER_GATHER:2/0, SLOW_LAYERING:3/0, MERCHANT_MASK:4/0 | MULTI_HOP_CHAIN:3/0, FAN_IN:3/0, FAN_OUT:3/0, RAPID_FORWARDING:3/0, DIAMOND_SPLIT_MERGE:3/0, CIRCULAR_FLOW:3/0, MULE_DISPERSION_AND_SINK:3/0 |

### Steps falling after the test cutoff (truncated), per seed

None.

## B. Normal-only guarantee (re-checked on built graphs)

| seed | train tx | train non-normal | val tx | val non-normal |
|---|---|---|---|---|
| 101 | 17101 | 0 | 21460 | 0 |
| 202 | 17114 | 0 | 21502 | 0 |
| 303 | 16560 | 0 | 20535 | 0 |
| 404 | 17011 | 0 | 21243 | 0 |
| 505 | 17074 | 0 | 21335 | 0 |

## C. Rule visibility: what `labels.py` says about each topology (test_mixed graph)

Share of ground-truth accounts that the existing rules label NORMAL / SUSPICIOUS / MULE. Per-seed rates are averaged (mean ± sample std over seeds); `n` is the pooled account count.

| group | n | NORMAL | SUSPICIOUS | MULE | flagged (SUSP+MULE) |
|---|---|---|---|---|---|
| NEG lookalike:LOOKALIKE_FAMILY | 539 | 0.017 ± 0.008 | 0.684 ± 0.042 | 0.299 ± 0.037 | 0.983 ± 0.008 |
| NEG lookalike:LOOKALIKE_PAYROLL | 25 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| NEG lookalike:LOOKALIKE_SHOP | 60 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| NEG ordinary normal | 5518 | 0.024 ± 0.004 | 0.708 ± 0.010 | 0.268 ± 0.011 | 0.976 ± 0.004 |
| heldout:DORMANT_BURST | 82 | 0.145 ± 0.077 | 0.734 ± 0.052 | 0.121 ± 0.071 | 0.855 ± 0.077 |
| heldout:MERCHANT_MASK | 40 | 0.000 ± 0.000 | 0.425 ± 0.112 | 0.575 ± 0.112 | 1.000 ± 0.000 |
| heldout:PEEL_CHAIN | 162 | 0.007 ± 0.015 | 0.694 ± 0.120 | 0.300 ± 0.106 | 0.993 ± 0.015 |
| heldout:SCATTER_GATHER | 158 | 0.007 ± 0.015 | 0.668 ± 0.089 | 0.326 ± 0.090 | 0.993 ± 0.015 |
| heldout:SLOW_LAYERING | 119 | 0.017 ± 0.024 | 0.551 ± 0.087 | 0.432 ± 0.107 | 0.983 ± 0.024 |
| known:CIRCULAR_FLOW | 22 | 0.000 ± 0.000 | 0.419 ± 0.177 | 0.581 ± 0.177 | 1.000 ± 0.000 |
| known:DIAMOND_SPLIT_MERGE | 32 | 0.000 ± 0.000 | 0.401 ± 0.219 | 0.599 ± 0.219 | 1.000 ± 0.000 |
| known:FAN_IN | 15 | 0.000 ± 0.000 | 0.467 ± 0.298 | 0.533 ± 0.298 | 1.000 ± 0.000 |
| known:FAN_OUT | 41 | 0.000 ± 0.000 | 0.537 ± 0.180 | 0.463 ± 0.180 | 1.000 ± 0.000 |
| known:MULE_DISPERSION_AND_SINK | 19 | 0.000 ± 0.000 | 0.273 ± 0.186 | 0.727 ± 0.186 | 1.000 ± 0.000 |
| known:MULTI_HOP_CHAIN | 36 | 0.000 ± 0.000 | 0.369 ± 0.193 | 0.631 ± 0.193 | 1.000 ± 0.000 |
| known:RAPID_FORWARDING | 22 | 0.000 ± 0.000 | 0.490 ± 0.201 | 0.510 ± 0.201 | 1.000 ± 0.000 |

### Rule labels on the normal-only TRAIN graph (every node is normal by construction)

| seed | NORMAL | SUSPICIOUS | MULE | lookalike hubs (label counts) |
|---|---|---|---|---|
| 101 | 214 | 1326 | 260 | SHOP={'MULE': 12}; PAYROLL={'MULE': 5}; FAMILY={'SUSPICIOUS': 94, 'NORMAL': 10, 'MULE': 8} |
| 202 | 240 | 1303 | 257 | SHOP={'MULE': 11, 'SUSPICIOUS': 1}; PAYROLL={'MULE': 5}; FAMILY={'SUSPICIOUS': 98, 'NORMAL': 5, 'MULE': 8} |
| 303 | 237 | 1308 | 255 | SHOP={'MULE': 12}; PAYROLL={'MULE': 5}; FAMILY={'SUSPICIOUS': 90, 'MULE': 14, 'NORMAL': 10} |
| 404 | 247 | 1293 | 260 | SHOP={'MULE': 12}; PAYROLL={'MULE': 5}; FAMILY={'SUSPICIOUS': 80, 'MULE': 13, 'NORMAL': 12} |
| 505 | 223 | 1302 | 275 | SHOP={'MULE': 12}; PAYROLL={'MULE': 5}; FAMILY={'SUSPICIOUS': 89, 'NORMAL': 10, 'MULE': 11} |

## D. Node feature audit (training graph; mean over seeds)

`SMD` = (mean of injected positives − mean of ordinary normal accounts) / std of normal accounts, on the test_mixed graph with training-fitted normalisation. Labels are used for auditing only.

| feature | label-defining (13) | train mean | train std | zero frac | constant? | SMD known | SMD held-out |
|---|---|---|---|---|---|---|---|
| behavioural_risk_score |  | 0.0000 | 0.0000 | 1.00 | CONSTANT | +0.00 | +0.00 |
| avg_tx_amount |  | 0.7345 | 0.0962 | 0.00 |  | -0.06 | +0.17 |
| total_tx_count | yes | 0.0376 | 0.0594 | 0.00 |  | +0.09 | +0.06 |
| sent_count | yes | 0.0376 | 0.0372 | 0.01 |  | +0.05 | -0.04 |
| received_count | yes | 0.0366 | 0.0870 | 0.06 |  | +0.06 | +0.10 |
| unique_sender_count | yes | 0.3914 | 0.3012 | 0.06 |  | +0.39 | +0.21 |
| unique_recipient_count | yes | 0.6128 | 0.2706 | 0.01 |  | +0.18 | -0.11 |
| fan_in_score | yes | 0.0175 | 0.0549 | 0.06 |  | +0.09 | +0.12 |
| fan_out_score | yes | 0.0949 | 0.0677 | 0.01 |  | +0.16 | -0.01 |
| short_dwell_count | yes | 0.0040 | 0.0295 | 0.98 |  | +8.33 | +0.32 |
| amount_split_flag | yes | 0.8886 | 0.3146 | 0.11 |  | +0.15 | -0.09 |
| cross_bank_tx_count |  | 0.5533 | 0.3143 | 0.03 |  | +0.44 | +0.12 |
| is_monitored |  | 0.0000 | 0.0000 | 1.00 | CONSTANT | +0.00 | +0.00 |
| degree_centrality | yes | 0.0077 | 0.0131 | 0.00 |  | +0.15 | +0.09 |
| in_degree | yes | 0.0170 | 0.0532 | 0.06 |  | +0.10 | +0.12 |
| out_degree | yes | 0.0170 | 0.0121 | 0.01 |  | +0.16 | -0.01 |
| pagerank_score |  | 0.0276 | 0.0600 | 0.00 |  | +0.03 | +0.04 |
| risk_propagation_score |  | 0.0000 | 0.0000 | 1.00 | CONSTANT | +0.00 | +0.00 |
| bank_sbi |  | 0.3333 | 0.4714 | 0.67 |  | +0.22 | -0.02 |
| bank_axis |  | 0.3333 | 0.4714 | 0.67 |  | -0.07 | -0.01 |
| bank_iob |  | 0.3333 | 0.4714 | 0.67 |  | -0.15 | +0.03 |
| has_cycle | yes | 0.9139 | 0.2804 | 0.09 |  | +0.13 | +0.13 |

### Edge features (training graph; mean over seeds)

| feature | mean | std | zero frac | constant? |
|---|---|---|---|---|
| norm_amt | 0.6809 | 0.1775 | 0.00 |  |
| norm_dwell | 0.9808 | 0.1136 | 0.00 |  |
| is_cross | 0.5515 | 0.4973 | 0.45 |  |
| type_upi | 0.5115 | 0.4998 | 0.49 |  |
| type_imps | 0.1771 | 0.3817 | 0.82 |  |
| type_neft | 0.1449 | 0.3520 | 0.86 |  |
| tx_risk_est | 0.6810 | 0.1776 | 0.00 |  |
| rapid_fwd | 0.0006 | 0.0252 | 1.00 |  |
| recip_new | 1.0000 | 0.0000 | 0.00 | CONSTANT |
| hour_norm | 0.6064 | 0.2176 | 0.01 |  |

### Timings (seconds)

| seed | dataset build | build + audit |
|---|---|---|
| 101 | 5.86 | 8.74 |
| 202 | 5.93 | 8.78 |
| 303 | 5.59 | 8.04 |
| 404 | 5.81 | 8.44 |
| 505 | 5.57 | 8.95 |
