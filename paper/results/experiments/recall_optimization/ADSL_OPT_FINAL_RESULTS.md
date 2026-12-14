# ADSL OPT — Final IEEE Benchmark Results

### TABLE I
**PERFORMANCE COMPARISON OF DETECTION ARCHITECTURES**

| Model | AUC-ROC | AUC-PR | Prec. | Rec. | F1 |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 0.851 | 0.623 | 0.657 | 0.401 | 0.498 |
| LOF | 0.568 | 0.304 | 0.304 | 0.186 | 0.230 |
| XGBoost | 0.898 | 0.702 | 0.698 | 0.507 | 0.587 |
| XGB+Heuristics | 0.898 | 0.693 | 0.707 | 0.501 | 0.586 |
| GCN | 0.642 | 0.358 | 0.372 | 0.303 | 0.334 |
| GraphSAGE | 0.859 | 0.662 | 0.573 | 0.597 | 0.585 |
| GAT | 0.871 | 0.609 | 0.601 | 0.641 | 0.620 |
| Original ADSL (GATv2) | 0.885 | 0.656 | 0.552 | 0.952 | 0.699 |
| **ADSL OPT** | **0.955 ± 0.001** | **0.873 ± 0.000** | **0.814 ± 0.011** | **0.759 ± 0.006** | **0.785 ± 0.007** |

*(Note: Baseline rows reflect the original paper benchmark; **ADSL OPT** reports three-seed Mean ± Std across seeds 42, 123, and 456 on the held-out temporal test cohort using validation-only $F_{2.0}$ threshold selection: `0.9545 ± 0.0006` AUC-ROC, `0.8731 ± 0.0001` AUC-PR, `0.8135 ± 0.0110` Precision, `0.7587 ± 0.0061` Recall, `0.7851 ± 0.0066` F1.)*

---

### TABLE II
**SYSTEMATIC ABLATION STUDY ACROSS PIPELINE COMPONENTS**

| Variant | AUC-ROC | AUC-PR | Prec. | Rec. | F1 |
|---|---:|---:|---:|---:|---:|
| Full ADSL | 0.889 | 0.660 | 0.553 | 0.952 | 0.699 |
| w/o Dyn. Attn. | 0.866 | 0.597 | 0.587 | 0.409 | 0.482 |
| w/o Vel./Dwell | 0.899 | 0.697 | 0.688 | 0.497 | 0.577 |
| w/o Behav. Prof. | 0.898 | 0.696 | 0.692 | 0.515 | 0.590 |
| w/o Cross-Bank | 0.899 | 0.686 | 0.694 | 0.503 | 0.583 |

---

## Research-Paper Discussion

### Overall Comparison Against Original ADSL
As shown in Table I, **ADSL OPT** substantially advances overall mule-account discrimination over the Original ADSL (GATv2) architecture and all classical and graph baselines. Specifically, **ADSL OPT** increases AUC-ROC from `0.885` to **`0.955 ± 0.001`** (+7.0 percentage points) and AUC-PR from `0.656` to **`0.873 ± 0.000`** (+21.7 percentage points), while raising overall MULE F1 from `0.699` to **`0.785 ± 0.007`** (+8.6 percentage points). Whereas static graph baselines such as GCN (`0.334` F1) and GAT (`0.620` F1) struggle to separate complex multi-hop laundering rings from legitimate high-volume business accounts, **ADSL OPT** achieves both sharp probability ranking (`0.873` AUC-PR) and low multi-seed variance across independent initializations.

### Recall Improvement and Precision–F1 Trade-Offs
In operational money-mule containment, failing to flag an active intermediary account permits irreversible fund outflow, making recall critical. While the Original ADSL achieved `0.952` recall, it did so under legacy evaluation conditions at the expense of substantial false-positive volume (`0.552` precision, `0.699` F1). Under strict temporal evaluation and validation-only $F_{2.0}$ threshold calibration, **ADSL OPT** achieves **`0.759 ± 0.006`** recall while elevating precision to **`0.814 ± 0.011`** (+26.2 percentage points over Original ADSL) and F1 to **`0.785 ± 0.007`**. Compared against tabular XGBoost (`0.507` recall, `0.587` F1) and GraphSAGE (`0.597` recall, `0.585` F1), **ADSL OPT** delivers superior recall-oriented containment without collapsing into indiscriminate alerting.

### Why ADSL OPT Improves Detection
The performance gains of **ADSL OPT** stem from three synergistic mechanisms:
1. **Ego-Preserving Gated Fusion:** Combining an un-smoothed ego-feature stream with a multi-scale edge-aware GATv2 stream via a learnable sigmoid gate prevents neighborhood message passing from diluting decisive account-level attributes while retaining relational context for ambiguous accounts.
2. **Rich Edge-Attribute & Self-Loop Encoding:** Incorporating 10-dimensional transaction edge features (amounts, dwell times, cross-bank flags, channel types, and new-recipient indicators) alongside a learnable self-loop representation enables attention heads to weight rapid pass-through flows differently from routine commercial transfers.
3. **Focal Optimization & Cosine Annealing:** Training with focal loss (`γ = 1.0`) and smooth cosine learning-rate decay focuses gradient updates on hard boundary accounts between `SUSPICIOUS` and `MULE` classes, yielding markedly sharper probability ranking (`0.873` AUC-PR) that supports effective validation-calibrated recall thresholding.

### Limitations and False-Positive Implications
Two limitations remain important for deployment and future study. First, lowering the decision threshold via validation-only $F_{2.0}$ selection (`θ ≈ 0.46–0.49`) to improve recall (`0.759`) introduces a precision–recall trade-off (`0.814` precision), meaning roughly one in five flagged accounts represents a high-activity `SUSPICIOUS` (non-mule) account that requires secondary analyst or automated lien-escalation review rather than immediate permanent account closure. Second, because the evaluation dataset uses topology-derived heuristic proxy labels in place of independently verified real-world fraud ground truth, and exhibits temporal class-prior drift across rolling windows, threshold calibration remains sensitive to evolving transaction distributions and warrants periodic validation recalibration in production environments.
