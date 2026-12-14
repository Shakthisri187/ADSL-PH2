# Required Corrections Before Final Paper Submission

All items below must be completed in order before finalizing `paper/main.tex` for IEEE submission.

---

## 1. Mandatory Re-Runs / Code Fixes (CRITICAL)

1. **Unify Synthetic Graph Size Between Main Benchmark and Ablations (`CRITICAL`)**
   - **Problem:** `run_paper_phase1_phase2.py` (line 615) uses `n_steps=2800`, while `run_paper_phase3_to_5.py` (line 433) uses `n_steps=4500`, causing the `0.8003` vs. `0.8567` Macro F1 discrepancy.
   - **Action:** Set `n_steps=2800` in `run_paper_phase3_to_5.py` (matching Phase 2) and re-run Phase 3 ablations, then regenerate `paper/tables/table_ablations.tex`.

2. **Replace Hardcoded Lien Simulation With Model-Driven Evaluation (`CRITICAL`)**
   - **Problem:** `run_lien_simulation()` (`run_paper_phase3_to_5.py` lines 374–417) uses hardcoded `0.85` / `0.04` random draws instead of ADSL OPT predictions.
   - **Action:** Pass `ADSL OPT`'s test-split probabilities and validation-selected $\theta$ into `run_lien_simulation()` to compute real mule volume protected, innocent volume locked, and false-lien rate at the operating point (or remove quantitative lien percentages from `paper/main.tex` Section V-B).

3. **Fix or Remove Cross-Bank Coordinator Edge Ablation (`CRITICAL`)**
   - **Problem:** `eval_coordinator_synergy_ablation()` (`run_paper_phase3_to_5.py` lines 152–204) leaks topological label features into `local_risk`, has identical synergy/linear metrics, and misexplains the `F1@0.50` drop (`0.297 -> 0.101`).
   - **Action:** Replace `local_risk` with bank-isolated model predictions and use validation-calibrated thresholds, or remove the 3 coordinator rows from `table_ablations.tex` and rewrite `main.tex` line 81.

---

## 2. Statistical & Experimental Fixes (MAJOR)

4. **Remove Ground-Truth `is_mule` From RL Environment Transitions (`MAJOR`)**
   - **Problem:** `run_rl_audit()` (`run_paper_phase3_to_5.py` lines 289, 315, 337) updates `risk` and `m_prob` using `ep["is_mule"]`.
   - **Action:** Drive RL hop transitions from actual k-hop graph neighbor features / GNN probabilities on `train_data` and `test_data` without touching `y` inside transitions.

5. **Fix Bootstrap 95% CI vs. Mean Mismatch (`MAJOR`)**
   - **Problem:** `paper/main.tex` line 62 places `0.9466` outside `[0.9015, 0.9420]` and `0.9968` outside `[0.9948, 0.9967]`.
   - **Action:** Either compute bootstrap CIs over the 15 per-run AUCs (or 5 data-seed means), or explicitly report pooled AP `0.9220` alongside `[0.9015, 0.9420]`.

6. **Complete Incomplete BibTeX Entries (`MAJOR`)**
   - **Problem:** `duan2024catgnn` lacks arXiv ID and full author list; `cui2025fraudgnnrl` lacks volume/article number/DOI in `paper/references.bib` lines 70–82.
   - **Action:** Look up and fill in the exact arXiv ID for CaT-GNN and volume/pages/DOI for FraudGNN-RL.

---

## 3. Manuscript Clarity & Nuance (MINOR)

7. **Clarify `n=15` Paired Test Scope (`MINOR`)**
   - State explicitly in `paper/main.tex` Section IV-A that the 15 (`5×3`) runs share 5 underlying test graphs, and optionally include `n=5` data-seed-level p-values.

8. **Soften A3-C Circularity Claim (`MINOR`)**
   - In `paper/main.tex` line 76, note explicitly that A3-C is a feature-masking stress test (not proof of complete label independence) because 9 node features, 10 edge features, and `edge_index` remain active.

9. **Note Elliptic Double-Standardization (`MINOR`)**
   - In `paper/main.tex` Section VI, note that PyG's `EllipticBitcoinDataset` features are standardized and additionally z-scored on the training split (`steps 1–34`).

10. **Final Automated Check & Compilation**
    - After re-running corrected scripts and regenerating `paper/tables/*.tex`, re-run `python paper\scripts\verify_paper_numbers.py` and compile `paper/main.tex` in LaTeX (`IEEEtran`) to verify the 6-page limit.
