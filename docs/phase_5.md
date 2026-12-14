# Phase 5: Learned Coordinator, Temporal Graph (TGNMemory+GATv2), Bayesian Beliefs & RL Policy

## 1. Summary
Replaced static rule-based coordinator scoring and decision logic with a **6-stage, sub-200 ms learned coordinator pipeline** ([coordinator_v2](file:///c:/Users/shakt/Downloads/phase2fraud-main/phase2fraud-main/backend/coordinator_v2/)) persisted in PostgreSQL (`005_phase5_coordinator.sql`).

---

## 2. Six-Stage Pre-Settlement Pipeline (`< 200 ms` Target)
1. **Stage 1 — Sending Bank Calibrated Conformal Model**: Queries only the sending bank's Phase 3 model (`SBI_GRU`, `AXIS_TRANSFORMER_TCN`, or `IOB_AUTOENCODER_HEAD`) for `bank_prob` and MAPIE conformal label.
2. **Stage 2 — 2-to-3 Hop Ego-Subgraph Pull (`ego_subgraph.py`)**: Executes an indexed recursive CTE over `CENTRAL.cross_bank_edges UNION ALL CENTRAL.shadow_edges` (capped at `128` edges) and links upstream chain hops (`A -> B -> C -> D`).
3. **Stage 3 — Temporal Graph Model (`temporal_graph_model.py`)**:
   - **Primary**: PyTorch Geometric `TGNMemory` (`IdentityMessage` + `LastAggregator`) + 2-layer edge-aware `GATv2Conv` (reusing `EdgeGATv2MuleDetectorV2` LayerNorm residual attention pattern). Pretrained self-supervised via temporal contrastive link reconstruction, fine-tuned to output `graph_risk` and 4-class account roles (`mule`, `victim`, `unwitting`, `normal`), paired with a fast subgraph topology anomaly signal (`[0, 1]`).
   - **Lightweight Fallback**: `FallbackGRUGATv2RoleNet` (`GRUCell` memory + 2-layer `GATv2Conv`) exposing the identical interface (`ADSL_TGN_FALLBACK_GRU`).
4. **Stage 4 — Stacking Meta-Learner + MAPIE Conformal Calibration (`meta_learner.py`)**: Combines bank probability, conformal confidence, `graph_risk`, `anomaly_signal`, cross-bank indicator, shadow ratio, and chain position into one calibrated `meta_prob` and MAPIE `meta_conformal_label` (`CONFIDENT_FRAUD`, `CONFIDENT_GENUINE`, `UNCERTAIN`).
5. **Stage 5 — Sequential Bayesian Per-Account Belief (`bayesian_belief.py`)**: Updates conjugate `Beta(alpha, beta)` mule belief and closed-form confidence in `CENTRAL.account_bayesian_beliefs` from transaction, device match, honeypot shadow observations, and analyst labels.
6. **Stage 6 — RL Action Policy & Cumulative Chain Scoring (`policy_engine.py`)**:
   - Trained `LinUCBContextualBandit` first, then `stable-baselines3` **`PPO`** on `ADSLDefenseEnv` over 5 actions (`ALLOW`, `CHALLENGE`, `WATCH`, `LIEN`, `HONEYPOT`).
   - Enforces role/confidence safety gates: `HONEYPOT` permitted **only** for `role='mule'` with `CONFIDENT_FRAUD`; `unwitting` accounts receive `LIEN + verification` / `CHALLENGE` only; innocent accounts (`normal`, `victim`) are **never honeypotted**.
   - Risk level (`CRITICAL`, `HIGH`, `ELEVATED`, `MONITORED`, `MINIMAL`, `UNCERTAIN`) derives strictly from `(policy_action, meta_conformal_label)` without numeric thresholds.
   - Scores every individual hop AND cumulative discounted noisy-OR chain risk along `A -> B -> C -> D`.

---

## 3. Observed Training Metrics & Latency Report

### Offline Policy Training (`trainer.py`, `seed=202612`)
- **Self-Supervised `TGNMemory` Link Contrastive Loss**: `1.3932`; **Role/Risk Loss**: `2.0492`
- **`LinUCBContextualBandit` Mean Reward (last 300 steps)**: `3.2620`
- **`stable-baselines3` PPO Mean Eval Reward (400 held-out episodes)**: **`4.4093`**
- **PPO Innocent Honeypot Rate**: **`0 / 273` (`0.0%`)**; **PPO Mule Interception Rate**: **`1.0000` (`100%`)**

### Observed Per-Stage Pre-Settlement Latency (`test_all_6_stages_under_200ms_latency_report`, Warm CPU Runs)
| Stage | Latency Range (ms) |
| :--- | :---: |
| Stage 1: Bank Model | `2.97 – 3.58 ms` (`63.0 ms` cold) |
| Stage 2: Ego-Subgraph (2–3 hop CTE) | `4.48 – 7.66 ms` |
| Stage 3: TGNMemory + GATv2 | `5.92 – 7.13 ms` |
| Stage 4: Stacking Meta + MAPIE | `0.20 – 0.32 ms` |
| Stage 5: Bayesian Belief Update | `1.65 – 2.76 ms` |
| Stage 6: PPO Policy + Chain Score | `0.92 – 1.38 ms` |
| **Total End-to-End (Warm)** | **`17.44 – 22.05 ms`** (`< 200 ms` target) |

---

## 4. Cutover & Verification
- Removed the temporary `ADSL_USE_PHASE5_COORDINATOR` feature flag from `adsl_core/config.py` and `simulator/submission_pipeline.py`; marked legacy rule coordinator components `# TODO` deprecated.
- Verified with `pytest`: **`32 passed`** across Phases 0–5 (`test_phase5_coordinator.py` through `test_phase0_baseline.py`).
