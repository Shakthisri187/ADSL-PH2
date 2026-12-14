# Issues Identified in Proposed Paper Draft (`paper/main.tex` & Supporting Scripts)

This document catalogs every discrepancy, methodological flaw, and citation/statistical issue found during the independent audit of `paper/main.tex`, `paper/references.bib`, `paper/tables/*.tex`, and `backend/scripts/run_paper_*.py`.

---

## Summary by Severity

| # | Issue | Severity | File / Line |
|---|---|---|---|
| 1 | Ablation baseline (`0.8567 / 0.9934`) run on `n_steps=4500`, main benchmark (`0.8003 / 0.9466`) on `n_steps=2800` | **CRITICAL** | `run_paper_phase1_phase2.py:615` vs `run_paper_phase3_to_5.py:433` |
| 2 | Lien simulation uses hardcoded `0.85` / `0.04` probabilities instead of ADSL OPT predictions | **CRITICAL** | `run_paper_phase3_to_5.py:374-417`, `main.tex:92` |
| 3 | Coordinator edge ablation leaks label-topology features, yields identical synergy AUC, and drops `F1@0.50` | **CRITICAL** | `run_paper_phase3_to_5.py:152-204`, `main.tex:81` |
| 4 | RL audit environment transitions use ground-truth `is_mule` label | **MAJOR** | `run_paper_phase3_to_5.py:289,315,337`, `main.tex:87` |
| 5 | Reported 15-run mean PR-AUC (`0.9466`) and ROC-AUC (`0.9968`) lie outside stated 95% pooled bootstrap CIs | **MAJOR** | `main.tex:62`, `run_paper_phase1_phase2.py:595-602` |
| 6 | Incomplete BibTeX entries (`duan2024catgnn` missing arXiv ID/authors; `cui2025fraudgnnrl` missing volume/DOI) | **MAJOR** | `paper/references.bib:70-82` |
| 7 | Standard deviations and paired t-tests treat `5×3=15` runs as independent despite shared test graphs per data seed | **MINOR** | `run_paper_phase1_phase2.py:704-727`, `main.tex:62` |
| 8 | A3-C circularity wording overstates independence given remaining 10 edge features and `edge_index` | **MINOR** | `main.tex:76` |

---

## Detailed Issue Log

### Issue 1: Ablation vs. Main Benchmark Dataset Mismatch
- **Severity:** `CRITICAL`
- **Exact File & Line:** `backend/scripts/run_paper_phase1_phase2.py` line 615; `backend/scripts/run_paper_phase3_to_5.py` line 433; `paper/main.tex` line 81; `paper/tables/table_ablations.tex` line 10.
- **Draft Claim:** Presents `Full ADSL OPT` in Table V (`Macro F1 = 0.857 ± 0.010`, `PR-AUC = 0.993 ± 0.005`) as an ablation of the main benchmark `ADSL OPT` in Table II (`Macro F1 = 0.800 ± 0.018`, `PR-AUC = 0.947 ± 0.030`).
- **Actual Evidence:** `run_paper_phase1_phase2.py` line 615 calls `generate_synthetic_graph(ds_seed, n_steps=2800)` (`~3,195` edges, `~50-53` MULEs), while `run_paper_phase3_to_5.py` line 433 calls `generate_synthetic_graph(ds_seed, n_steps=4500)` (`~4,997` edges, `~67-70` MULEs).
- **Recommended Correction:** Re-run Phase 3 ablations with `n_steps=2800` so both tables reflect the exact same graphs.

### Issue 2: Hardcoded Monte Carlo Lien Simulation Presented as Model Operating-Point Evaluation
- **Severity:** `CRITICAL`
- **Exact File & Line:** `backend/scripts/run_paper_phase3_to_5.py` lines 374–417 (`run_lien_simulation`); `paper/main.tex` line 92.
- **Draft Claim:** *"Evaluating `ControlledFundsLienLayer` on held-out test-split transactions across 5 data seeds at the operating point yields $85.97\% \pm 1.20\%$ mule transaction volume protected, $3.53\% \pm 0.25\%$ innocent volume locked, and a $3.57\% \pm 0.26\%$ false-lien rate."*
- **Actual Evidence:** `run_lien_simulation()` never evaluates `ADSL OPT` or its validation threshold; it checks ground-truth `y_test` and draws `rng.random() < 0.85` and `rng.random() < 0.04` with random amounts `rng.randint(5000, 80000)`. `2.0 h` and `24.0 h` are hardcoded constants.
- **Recommended Correction:** Evaluate `ControlledFundsLienLayer` using actual `ADSL OPT` test-split predictions at the validation $F_{1.5}$ threshold, or remove these synthetic percentages.

### Issue 3: Cross-Bank Coordinator Ablation Target Leakage & Misleading Explanation
- **Severity:** `CRITICAL`
- **Exact File & Line:** `backend/scripts/run_paper_phase3_to_5.py` lines 152–204 (`eval_coordinator_synergy_ablation`); `paper/main.tex` line 81; `paper/tables/table_ablations.tex` lines 16–19.
- **Draft Claim:** Claims cross-bank sharing raises edge-level ROC-AUC from `0.9096` to `0.9985` and explains identical synergy vs. linear numbers as *"because the simulated threshold scores saturate at 0.50."*
- **Actual Evidence:** `local_risk` uses normalized `test_data.x[:, [2, 3, 7, 15]]` (topological features used by `generate_labels()`), leaking label structure. Furthermore, `F1@0.50` actually *drops* from `0.297` (`wo_cross_bank_coord`) to `0.101` (`full_coordinator_synergy`), because `0.5*(s + r)` lowers scores below `50.0`.
- **Recommended Correction:** Evaluate coordinator fusion using isolated per-bank model scores and validation-calibrated thresholds, or remove this ablation.

### Issue 4: RL Audit Environment Uses Ground-Truth `is_mule` in State Transitions
- **Severity:** `MAJOR`
- **Exact File & Line:** `backend/scripts/run_paper_phase3_to_5.py` lines 241–252, 289, 315, 321, 337; `paper/main.tex` line 87.
- **Draft Claim:** Reports held-out test-split RL generalization (`0.9234` escalation F1 at `1.22` mean hops).
- **Actual Evidence:** While train/test node splits are separated, the environment's simulated hop transitions (`risk += 10.0 if ep["is_mule"] else -6.0`) and `m_prob` directly condition on the ground-truth `ep["is_mule"]` label, and `Deployed_Heuristic_RL` receives `ep["is_genuine"]`.
- **Recommended Correction:** Compute RL step transitions from observable graph neighborhood statistics / GNN scores rather than `ep["is_mule"]`.

### Issue 5: Bootstrap 95% CI Mismatch Against Reported Means
- **Severity:** `MAJOR`
- **Exact File & Line:** `paper/main.tex` line 62; `backend/scripts/run_paper_phase1_phase2.py` lines 595–602, 690–700.
- **Draft Claim:** *"PR-AUC among all GNNs ($0.9466 \pm 0.0300$, 95\% pooled bootstrap CI $[0.9015, 0.9420]$) and ROC-AUC ($0.9968 \pm 0.0013$, 95\% CI $[0.9948, 0.9967]$)"*.
- **Actual Evidence:** `0.9466` is outside `[0.9015, 0.9420]`, and `0.9968` is outside `[0.9948, 0.9967]`, because the CI was computed on pooled uncalibrated predictions (whose pooled AP is `0.9220`).
- **Recommended Correction:** Report CIs around the same estimator as the point estimate (either per-run bootstrap CI around `0.9466`, or explicitly report pooled AP `0.9220` with `[0.9015, 0.9420]`).

### Issue 6: Incomplete Bibliography Entries
- **Severity:** `MAJOR`
- **Exact File & Line:** `paper/references.bib` lines 70–82.
- **Actual Evidence:** `duan2024catgnn` has `author = {Duan, Yifan and others}` and `journal = {arXiv preprint}` with no arXiv ID; `cui2025fraudgnnrl` has no volume, article number, or DOI.
- **Recommended Correction:** Complete both BibTeX entries with exact author lists, arXiv ID (`duan2024catgnn`), and IEEE OJCS volume/pages/DOI (`cui2025fraudgnnrl`).

### Issue 7: Pooled `n=15` Variance & Significance Assumption
- **Severity:** `MINOR`
- **Exact File & Line:** `backend/scripts/run_paper_phase1_phase2.py` lines 682–727; `paper/main.tex` line 62.
- **Actual Evidence:** SDs and paired t-tests treat `5 data seeds × 3 model seeds = 15` runs as independent, though the 3 model seeds per data seed share the same test graph.
- **Recommended Correction:** Note this explicitly in the caption/text and/or also report `n=5` data-seed-aggregated paired comparisons.

### Issue 8: A3-C Stress-Test Wording
- **Severity:** `MINOR`
- **Exact File & Line:** `paper/main.tex` line 76.
- **Actual Evidence:** Remaining 9 node features (`burst_tx_count`, `cross_bank_tx_count`, `risk_score`), all 10 edge features (`norm_dwell`, `rapid_fwd`, `tx_risk_est`), and `edge_index` remain available to message passing.
- **Recommended Correction:** Phrase A3-C strictly as a feature-masking stress test rather than proof of label independence.
