# Final ADSL Paper Verification Report

**Audit Date:** 2026-11-21  
**Scope:** Independent, read-only verification of `paper/main.tex`, `paper/references.bib`, `paper/tables/*.tex`, `paper/results/*.json`, and experiment scripts (`backend/scripts/run_paper_phase1_phase2.py`, `backend/scripts/run_paper_phase3_to_5.py`, `backend/scripts/run_public_elliptic_benchmark.py`, `backend/network_monitoring/rl_investigation_engine.py`, `backend/network_monitoring/lien_layer.py`, `backend/coordinator/models.py`).  
**Compliance:** No models were modified or retrained; no PostgreSQL databases or experiment artifacts were modified; `paper/main.tex` was not edited.

---

## Executive Verdict

**VERDICT: NOT READY — ADDITIONAL VERIFICATION REQUIRED**

While the Phase 2 multi-seed benchmark (`5 data seeds × 3 model seeds`), A3-C feature-masking stress test, and Elliptic temporal benchmark (`phase7_elliptic.json`) are backed by genuine, reproducible JSON outputs, **three CRITICAL and five MAJOR methodological/reporting issues** must be resolved before submission:
1. **CRITICAL — Ablation Dataset Mismatch (`n_steps=2800` vs. `4500`):** Phase 2 (`run_paper_phase1_phase2.py` line 615) evaluated on `n_steps=2800` (~3,195 edges, ~50–53 MULEs), whereas Phase 3 ablations (`run_paper_phase3_to_5.py` line 433) evaluated on `n_steps=4500` (~4,997 edges, ~67–70 MULEs). This explains the `0.8567` vs. `0.8003` Macro F1 and `0.9934` vs. `0.9466` PR-AUC discrepancy.
2. **CRITICAL — Hardcoded Lien Simulation:** `run_lien_simulation()` (`run_paper_phase3_to_5.py` lines 374–417) does not use ADSL OPT predictions or its validation threshold; it draws random numbers against hardcoded probabilities (`0.85` TPR, `0.04` FPR) and hardcoded lock hours (`2.0 h`, `24.0 h`).
3. **CRITICAL — Coordinator Ablation Target Leakage & Broken F1@0.50:** `eval_coordinator_synergy_ablation()` (`run_paper_phase3_to_5.py` lines 152–204) constructs `local_risk` from normalized topological features directly tied to `generate_labels()`, `full_coordinator_synergy` and `wo_synergy_multiplier` produce identical metrics (`0.9985` ROC-AUC, `0.9957` PR-AUC, `0.1009` F1@0.50), and `F1@0.50` drops below `wo_cross_bank_coord` (`0.101` vs. `0.297`).
4. **MAJOR — RL Audit Ground-Truth Leakage:** In `run_rl_audit()` (`run_paper_phase3_to_5.py` lines 228–371), environment transitions (`risk`, `m_prob`) depend on ground-truth `ep["is_mule"]`, and `Deployed_Heuristic_RL` receives ground-truth `ep["is_genuine"]`.
5. **MAJOR — Pooled Bootstrap CI vs. Per-Run Mean Mismatch:** In `paper/main.tex` line 62, the 15-run mean PR-AUC (`0.9466`) and ROC-AUC (`0.9968`) fall outside their stated 95% pooled bootstrap CIs (`[0.9015, 0.9420]` and `[0.9948, 0.9967]`).

---

## Detailed Verification by Section

### 1. Main Benchmark (`phase2_benchmark_5x3.json`, `paper/main.tex` lines 57–74, `table_main_benchmark.tex`, `table_operating_points.tex`)
- **Severity:** `VERIFIED` (metrics, seeds, significance tests, operating points) / `MAJOR` (pooled CI mismatch & pooled-run SD/t-test independence assumption).
- **Exact File & Line:** `backend/scripts/run_paper_phase1_phase2.py` lines 42–43 (`DATA_SEEDS = [101, 202, 303, 404, 505]`, `MODEL_SEEDS = [42, 123, 456]`), lines 595–602 (`bootstrap_ci`), lines 704–727 (`stats.ttest_rel`, `stats.wilcoxon`); `paper/main.tex` line 62.
- **Draft Claim:** ADSL OPT achieves PR-AUC `0.9466 ± 0.0300` (95% CI `[0.9015, 0.9420]`), ROC-AUC `0.9968 ± 0.0013` (95% CI `[0.9948, 0.9967]`), MULE Recall `0.9436 ± 0.0651`, Macro F1 `0.8003 ± 0.0179`, highest `Recall@Precision=0.70` (`1.000`) and `Recall@Precision=0.80` (`0.985`) across all 11 models, and significant paired gains over Original ADSL GATv2 (`+0.2372` PR-AUC, `p=1.68e-6`; `+0.1649` Macro F1, `p=5.01e-7`) and GraphSAGE (`+0.0126` Macro F1, `p=0.0049`).
- **Actual Evidence:**
  - Independent recalculation from `raw_runs` in `phase2_benchmark_5x3.json` matches every reported mean, std, paired t-statistic, and p-value to 4 decimal places.
  - Standard deviations and paired t-tests are computed over **all 15 runs** (`5 data seeds × 3 model seeds`, `ddof=1`), not aggregated per 5 data seeds (e.g., for `ADSL_OPT` Macro F1, 15-run SD is `0.0179`, whereas 5-data-seed-mean SD is `0.0162`).
  - Operating points across all 11 models confirm `ADSL_OPT` is highest on `rec_at_prec_70_mean` (`1.0000`) and `rec_at_prec_80_mean` (`0.9849`), while `XGBoost_Node_Heuristics` leads `prec_at_rec_80_mean` (`0.9463` vs. `0.9194`) and `XGBoost_Node_Edge` leads `prec_at_rec_90_mean` (`0.8880` vs. `0.8760`).
  - **Mismatch:** `bootstrap_ci_95` (`[0.9015, 0.9420]` for PR-AUC, `[0.9948, 0.9967]` for ROC-AUC) was computed on **pooled uncalibrated probabilities** across all 15 runs (pooled AP = `0.9220`), so the 15-run mean (`0.9466`) falls outside the reported CI.
- **Recommended Correction:** Report bootstrap CIs computed over the per-run metrics (or clearly report pooled AP `0.9220` alongside its pooled CI `[0.9015, 0.9420]`), and explicitly state that SDs and paired tests treat the `15` (`5×3`) runs as paired observations (or additionally report `n=5` data-seed-level paired tests).

### 2. Ablation Discrepancy (`0.8567 / 0.9934` vs. `0.8003 / 0.9466`)
- **Severity:** `CRITICAL`
- **Exact File & Line:** `backend/scripts/run_paper_phase1_phase2.py` line 615 vs. `backend/scripts/run_paper_phase3_to_5.py` line 433.
- **Draft Claim:** `paper/main.tex` line 81 and Table V (`table_ablations.tex`) present `Full ADSL OPT` (`Macro F1 = 0.8567 ± 0.0099`, `PR-AUC = 0.9934 ± 0.0055`) as the ablation baseline for the main benchmark (`Macro F1 = 0.8003 ± 0.0179`, `PR-AUC = 0.9466 ± 0.0300`) without noting any dataset difference.
- **Actual Evidence:**
  - Both scripts use the same `DATA_SEEDS = [101, 202, 303, 404, 505]`, `MODEL_SEEDS = [42, 123, 456]`, `BiDirGatedEdgeGATv2`, focal loss (`gamma=1.0, smoothing_power=0.35`), `eval_mask`, and `_select_mule_theta_on_val(..., beta=1.5)`.
  - **Root Cause:** `run_paper_phase1_phase2.py` line 615 explicitly overrides the default and calls `generate_synthetic_graph(ds_seed, n_steps=2800)` (`1800` nodes, `3,180–3,201` edges, `50–53` MULEs per graph), whereas `run_paper_phase3_to_5.py` line 433 calls `generate_synthetic_graph(ds_seed, n_steps=4500)` (`1800` nodes, `4,987–5,011` edges, `67–70` MULEs per graph).
- **Recommended Correction:** Re-run Phase 3 ablations on the exact `n_steps=2800` graphs used in Phase 2 (or re-run Phase 2 on `n_steps=4500`) so Table II and Table V share an identical dataset, and never compare numbers across mismatched graph densities.

### 3. Label Circularity (`A3-C` Stress Test)
- **Severity:** `VERIFIED` (numbers & 13 features) / `MINOR` (wording nuance on remaining signals).
- **Exact File & Line:** `backend/scripts/run_v3_a3_experiment.py` lines 76–81 (`A3_CONFIGS["A3-C"]`), `backend/scripts/run_paper_phase1_phase2.py` lines 756–775, `backend/gnn_detection/labels.py`, `paper/main.tex` line 76.
- **Actual Evidence:**
  - Exact 13 dropped node features verified: `total_tx_count`, `sent_count`, `received_count`, `unique_sender_count`, `unique_recipient_count`, `fan_in_score`, `fan_out_score`, `short_dwell_count`, `amount_split_flag`, `degree_centrality`, `in_degree`, `out_degree`, `has_cycle`.
  - Reported numbers match `phase2_benchmark_5x3.json` (`ADSL_OPT`: Macro F1 `0.7699`, MULE F1 `0.8614`, PR-AUC `0.8899`; `EdgeGATv2`: `0.6315`, `0.8557`; `XGBoost_Node`: `0.6824`, `0.8165`).
  - However, 9 node features remain (e.g., `burst_tx_count`, `cross_bank_tx_count`, `risk_score`) along with all **10 edge features** (`norm_dwell`, `rapid_fwd`, `tx_risk_est`, etc.) and the raw graph connectivity `edge_index`, which allows message passing to partially reconstruct degree and dwell signals.
- **Recommended Correction:** Keep framing A3-C strictly as a feature-masking stress test (replace "confirms that bidirectional message passing... capture structural laundering patterns beyond direct degree memorization" with softer stress-test wording noting that edge features and `edge_index` remain active).

### 4. RL Agent Audit (`rl_investigation_engine.py`, `run_rl_audit`)
- **Severity:** `MAJOR`
- **Exact File & Line:** `backend/network_monitoring/rl_investigation_engine.py` lines 73–197; `backend/scripts/run_paper_phase3_to_5.py` lines 228–371; `paper/main.tex` line 87.
- **Actual Evidence:**
  - Train/test node separation is respected (`train_data.eval_mask` vs. `test_data.eval_mask`), and all 6 actions, 8-D state space, discretization `R{0..4}_H{0..4}_E{0..2}`, `alpha=0.1`, `gamma=0.95`, `400` episodes, and rewards (`+12`, `-10`, `+15`, `-8`, `+5`, `-6`, `-1.5`) match the code.
  - **However:** (i) In `run_rl_audit()` lines 289 and 315/337, the simulated environment transitions (`risk += 10.0 if ep["is_mule"] else -6.0`, `m_prob += 0.15 if ep["is_mule"] and hops >= 2 else -0.05`) use the **ground-truth label `ep["is_mule"]`**; (ii) `Deployed_Heuristic_RL` receives `ep["is_genuine"] and risk < 65.0` (ground truth, which `main.tex` partially discloses); (iii) `Static_3Hop` and `Always_Expand` already serve as threshold-based baselines (`risk >= 55.0`), and `RLInvestigationAgent` in production is itself a rule/threshold-based policy.
- **Recommended Correction:** Replace ground-truth-conditioned simulated transitions in `run_rl_audit()` with observable subgraph expansion features (actual k-hop neighbor risk/GNN probabilities on the graph) before making quantitative RL escalation claims.

### 5. Cross-Bank Coordinator Evaluation (`eval_coordinator_synergy_ablation`)
- **Severity:** `CRITICAL`
- **Exact File & Line:** `backend/scripts/run_paper_phase3_to_5.py` lines 152–204; `paper/tables/table_ablations.tex` lines 16–19; `paper/main.tex` line 81.
- **Actual Evidence:**
  - `local_risk` is computed from normalized `test_data.x[:, [2, 3, 7, 15]]` (`total_tx_count`, `sent_count`, `short_dwell_count`, `burst_tx_count`), which directly overlap with `generate_labels()` rules used to define `is_mule_edge = (y_test[u] == LABEL_MULE or y_test[v] == LABEL_MULE)`.
  - `full_coordinator_synergy` and `wo_synergy_multiplier` produce **identical** numbers (`ROC-AUC = 0.9985`, `PR-AUC = 0.9957`, `F1@0.50 = 0.1009`), and `F1@0.50` is **lower** (`0.101`) than `wo_cross_bank_coord` (`0.297`).
  - `main.tex` line 81 misstates the reason as *"because the simulated threshold scores saturate at 0.50"*—in fact, `F1@0.50` drops because `0.5*(s_score + r_score)` pulls scores *below* `50.0` (reducing recall at threshold `0.50`), and the synergy multiplier rarely triggers above `0.50` or leaves rankings unchanged.
- **Recommended Correction:** Remove or re-run the coordinator ablation using actual bank-isolated model predictions (not topological label features) and calibrated thresholds rather than `0.50`, and correct the explanation in `main.tex`.

### 6. Lien Simulation & Privacy (`run_lien_simulation`, `coordinator/models.py`)
- **Severity:** `CRITICAL` (lien simulation) / `VERIFIED` (privacy code audit).
- **Exact File & Line:** `backend/scripts/run_paper_phase3_to_5.py` lines 374–417; `backend/coordinator/models.py` lines 11–42; `paper/main.tex` lines 92, 95.
- **Actual Evidence:**
  - **Lien Simulation:** `run_lien_simulation()` iterates over `test_data.edge_index` and checks ground truth `is_mule`, then draws `rng.random() < 0.85` (for mule edges) and `rng.random() < 0.04` (for non-mule edges) with synthetic amounts `rng.randint(5000, 80000)`. It **never runs ADSL OPT** and **never uses the validation operating threshold**. The `2.0 h` and `24.0 h` lock times are hardcoded constants.
  - **Privacy:** `BankRiskShareResponse` (`coordinator/models.py` lines 26–41) indeed transmits only `transaction_id`, `bank_name`, `transaction_side`, `masked_account_id`, `local_risk_score`, `risk_level`, `top_risk_indicators`, `assessment_timestamp`, and optional `xgboost_risk_score`, `combined_risk_score`, `flagged`. `mask_account_id()` (lines 11–23) implements **suffix masking** (`BANK-***123`), with **zero keyed hashing**. `main.tex` line 95 accurately and honestly documents this.
- **Recommended Correction:** Replace `run_lien_simulation()` with an evaluation driven by actual `ADSL OPT` test predictions at the validation-selected $F_{1.5}$ threshold (or remove quantitative lien recovery/false-lien numbers from the paper).

### 7. Elliptic Benchmark (`run_public_elliptic_benchmark.py`, `phase7_elliptic.json`)
- **Severity:** `VERIFIED` (counts, split, unit edges, recalculated metrics, illicit-node terminology) / `MINOR` (double-standardization note).
- **Exact File & Line:** `backend/scripts/run_public_elliptic_benchmark.py` lines 88–114; `paper/results/phase7_elliptic.json`; `paper/main.tex` line 98; `paper/tables/table_elliptic.tex`.
- **Actual Evidence:**
  - Dataset stats verified: `203,769` nodes, `234,355` edges, `165` node features (`data.x.shape[1]`), temporal split train `1–34` (`29,894` labeled, `3,462` illicit), val `35–41` (`7,829` labeled, `675` illicit), test `42–49` (`8,841` labeled, `408` illicit).
  - Unit 1-D edge vectors (`torch.ones((edges, 1))`) verified.
  - Recalculated `XGBoost` (`0.8644` ROC-AUC, `0.5578` PR-AUC), `ADSL_OPT` (`0.8340`, `0.4507`), `GraphSAGE` (`0.7734`, `0.4199`), and `Original_ADSL_GATv2` (`0.7927`, `0.2150`) match `phase7_elliptic.json` and `table_elliptic.tex` exactly.
  - Paper consistently uses "illicit" (`Illicit Prec.`, `Illicit Rec.`, `Illicit F1`) rather than "money-mule".
  - Minor note: PyG `EllipticBitcoinDataset` features are already standardized, and `run_public_elliptic_benchmark.py` applies an additional train-split z-score normalization (valid, non-leaky, worth noting).

### 8. References & 6-Page Layout (`references.bib`, `main.tex`)
- **Severity:** `MAJOR` (incomplete `duan2024catgnn` & `cui2025fraudgnnrl` citations) / `MINOR` (6-page IEEEtran layout tight but feasible).
- **Exact File & Line:** `paper/references.bib` lines 70–82; `paper/main.tex` lines 1–108.
- **Actual Evidence:**
  - `duan2024catgnn` lists `author = {Duan, Yifan and others}` and `journal = {arXiv preprint}` with no arXiv ID (`eprint`) and no co-author names.
  - `cui2025fraudgnnrl` lists `IEEE Open Journal of the Computer Society`, `year = {2025}` with no volume, pages, or DOI.
  - All other 10 references (`brody2022gatv2`, `velickovic2018gat`, `kipf2017gcn`, `hamilton2017graphsage`, `chen2016xgboost`, `lin2017focal`, `xu2018jknet`, `weber2019elliptic`, `altman2023amlworld`, `naseri2026qcowrie`) are accurate.
  - Layout: `main.tex` is 108 lines with 7 compact tables (2 double-column `table*`, 5 single-column `table`), 1 figure (`pr_curves.png`), and 12 references; this fits comfortably within a standard 6-page `IEEEtran` conference paper without shrinking fonts.
