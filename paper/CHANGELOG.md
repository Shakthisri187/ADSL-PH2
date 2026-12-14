# ADSL Research Paper — Scientific Verification Changelog

This file records every metric change, protocol correction, and methodological update made to ensure full scientific defensibility and reproducibility. Every number in `paper/main.tex` and `paper/tables/*.tex` is programmatically generated from `paper/results/*.json`.

## 1. Evaluation Protocol Corrections
- **Dropped Legacy Leaky Rows (`F1 = 0.699` / `Rec = 0.952`):** Removed legacy V1 non-temporal numbers from the main comparison table. All architectures (`Isolation Forest`, `LOF`, `XGBoost` variants, `GCN`, `GraphSAGE`, `GAT`, `EdgeGATv2`, `Original ADSL GATv2`, and `ADSL OPT`) are now evaluated under the identical strict C4-C chronological split (`55% / 70% / 85% / 100%`) with training-only normalization and validation-only $F_{1.5}$ threshold selection.
- **Multi-Graph Generalization (`5 Data Seeds × 3 Model Seeds`):** Replaced single-graph 3-seed runs with 5 independent simulator data seeds (`[101, 202, 303, 404, 505]`) × 3 model seeds (`[42, 123, 456]`) = 15 runs per stochastic model (5 runs for deterministic `Isolation Forest` / `LOF`).
- **Transition-Cohort Precision & Positive Counts:** Explicitly logged exact pooled transition-cohort MULE positive counts (`123` total MULE instances across 15 runs; e.g., `ADSL OPT`: `TP=95`, `FP=11`, Transition MULE Precision `0.8681 ± 0.1830`, Recall `0.7831 ± 0.2403`) rather than reporting single-seed `1.000` artifacts.

## 2. Dataset & Label Circularity Audit
- **Live DB Class-Prior Shift Documented:** `NORMAL` share shifts from `36.83%` (train, `727/1974`) → `26.40%` (val, `607/2299`) → `15.05%` (test, `344/2285`), with `71.71%` cross-bank edge share across `2,997` nodes and `16,266` directed edges (`19,669` transactions).
- **A3-C Label Circularity Stress Test:** Removed all 13 node features directly referenced by `generate_labels()`. `ADSL OPT` retained Macro F1 `0.7699` and MULE F1 `0.8614` (PR-AUC `0.8899`), outperforming `EdgeGATv2` (Macro F1 `0.6315`) and `XGBoost_Node` (Macro F1 `0.6824`, MULE F1 `0.8165`).

## 3. RL Investigation Engine Audit
- **Codebase Audit Finding:** `RLInvestigationAgent` in `backend/network_monitoring/rl_investigation_engine.py` initializes a Q-table (`alpha=0.1, gamma=0.95`) over an 8-D state space and 6 discrete actions, but the deployed decision method executes deterministic rule-augmented heuristics without online Q-table updates.
- **Strict Train/Test RL Evaluation:** Trained an actual tabular Q-learning agent strictly on train-split node trajectories (`400` episodes, $\epsilon: 1.0 \to 0.05$) and evaluated on held-out test-split trajectories across `5 × 3` runs: Escalation Precision `0.9097`, Recall `0.9573`, F1 `0.9234`, Innocent False-Freeze Rate `0.0027`, Mean Hops `1.22` (vs. Static 3-Hop: Precision `0.3837`, F1 `0.5537`, False-Freeze `0.0537`, `3.00` hops).

## 4. Controlled Lien & Public Benchmark Additions
- **Controlled Lien Simulation:** Added test-split transaction simulation reporting `85.97% ± 1.20%` mule funds protected, `3.53% ± 0.25%` innocent funds locked, and `3.57% ± 0.26%` false-lien rate (explicitly marked as simulation-derived).
- **Public Elliptic Bitcoin Benchmark:** Evaluated on PyG `EllipticBitcoinDataset` (train steps 1–34, val 35–41, test 42–49; 3 seeds): `ADSL OPT` achieved ROC-AUC `0.8340 ± 0.0319` and PR-AUC `0.4507 ± 0.0321` (vs. `Original ADSL GATv2` ROC-AUC `0.7927`, PR-AUC `0.2150`; `GraphSAGE` ROC-AUC `0.7734`, PR-AUC `0.4199`; `XGBoost` ROC-AUC `0.8644`, PR-AUC `0.5578`).

## 5. Privacy & Bibliographic Corrections
- **Privacy Threat Model:** Clarified that `mask_account_id()` performs suffix masking (`BANK-***XXX`) rather than cryptographic hashing, and that the system provides *privacy-aware* risk-indicator sharing without a formal differential privacy guarantee; recommended keyed HMAC-SHA256 for production deployment.
- **References Verified:** Corrected CaT-GNN (Duan et al., 2024), FraudGNN-RL (Cui et al., 2025), and Q-Cowrie (Var Naseri et al., IJIS 25(2), 2026); added foundational citations (Brody et al. 2022, Chen & Guestrin 2016, Kipf & Welling 2017, Hamilton et al. 2017, Veličković et al. 2018, Lin et al. 2017, Xu et al. 2018, Weber et al. 2019, Altman et al. 2023); removed unverified citations.
