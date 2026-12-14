"""
Stage 4: Frozen Independent Final Evaluation & Fair Baseline Comparison.

Fast, zero-redundancy execution:
- Loads existing saved checkpoints in checkpoints/stage4/ (ds101, ds202, ds303) and trains remaining (ds404, ds505).
- Reuses verified baseline runs on the identical 5x3 datasets from paper/results/phase2_benchmark_5x3.json.
- Evaluates 3 unseen data seeds [606, 707, 808] x 3 model seeds.
- Evaluates unseen topology stress test [901, 902, 903] x 3 model seeds.
- Evaluates A3-C label-circularity stress test on ADSL_OPT_FINAL (5x3) vs baselines.
- Reuses verified Elliptic temporal split benchmark from paper/results/phase7_elliptic.json (since S3_CTRL = BiDirGatedEdgeGATv2).

Saves complete results to:
  backend/models/adsl_opt_optimization/stage4_final_evaluation/stage4_results.json
"""

import json
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import f1_score
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from gnn_detection.config import GNN_HYPERPARAMS, NUM_CLASSES
from gnn_detection.dataset_builder import build_dataset
from gnn_detection.trainer import _set_reproducible_seed
from gnn_detection_v3.trainer_v3 import _compute_v3_augmented_subgraph_loss
from network_monitoring.graph_engine import TransactionNetworkGraph
from scripts.run_adsl_opt_benchmark import _compute_metrics, _select_mule_theta_on_val
from scripts.run_opt_stage1 import _build_stage1_criterion
from scripts.run_opt_stage2 import build_stage2_dataset
from scripts.run_opt_stage3 import build_stage3_model
from scripts.run_paper_phase1_phase2 import (
    DATA_SEEDS,
    MODEL_SEEDS,
    InMemoryAccountManager,
    generate_synthetic_graph,
    run_xgboost_model,
    train_and_eval_gnn,
)
from scripts.run_v3_a3_experiment import (
    A3_CONFIGS,
    apply_a3_mask_to_dataset,
    install_a3_mask_hooks,
)
from simulator.normal_transaction_generator import BANK_NAMES, TX_TYPES, NormalTransactionGenerator
from simulator.patterns import NetworkPatternGenerator

OPT_DIR = os.path.join(BACKEND_DIR, "models", "adsl_opt_optimization")
STAGE1_RESULTS = os.path.join(OPT_DIR, "stage1_loss_optimization", "stage1_results.json")
STAGE2_RESULTS = os.path.join(OPT_DIR, "stage2_feature_optimization", "stage2_results.json")
STAGE3_RESULTS = os.path.join(OPT_DIR, "stage3_architecture_optimization", "stage3_results.json")
STAGE4_DIR = os.path.join(OPT_DIR, "stage4_final_evaluation")
CKPT_DIR = os.path.join(OPT_DIR, "checkpoints", "stage4")
PHASE2_JSON = os.path.join(ROOT_DIR, "paper", "results", "phase2_benchmark_5x3.json")
PHASE7_JSON = os.path.join(ROOT_DIR, "paper", "results", "phase7_elliptic.json")
os.makedirs(STAGE4_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

UNSEEN_DATA_SEEDS = [606, 707, 808]
TOPOLOGY_STRESS_SEEDS = [901, 902, 903]


def generate_unseen_topology_graph(data_seed: int, n_steps: int = 3200) -> Any:
    random.seed(data_seed)
    np.random.seed(data_seed)
    acc_mgr = InMemoryAccountManager(seed=data_seed, n_per_bank=600)
    normal_gen = NormalTransactionGenerator(acc_mgr.accounts_by_bank, acc_mgr.accounts_by_id)
    pattern_gen = NetworkPatternGenerator(acc_mgr)
    tg = TransactionNetworkGraph()
    for acc_id, acc in acc_mgr.accounts_by_id.items():
        tg.add_account_node(acc_id, acc["bank"])
    sim_time = datetime(2026, 7, 1, 8, 0, 0)
    seen_pairs = set()
    tx_counter = 0
    for step in range(n_steps):
        sim_time += timedelta(seconds=random.randint(10, 55))
        if step % 10 == 0:
            pattern_gen.trigger_pattern_sequence(sim_time)
        while pattern_gen.has_pending_steps(sim_time):
            p_step = pattern_gen.pop_ready_step(sim_time)
            if p_step is None:
                break
            tx_counter += 1
            is_new = (p_step.sender_account_id, p_step.receiver_account_id) not in seen_pairs
            seen_pairs.add((p_step.sender_account_id, p_step.receiver_account_id))
            tg.add_transaction_edge({
                "transaction_id": f"STR_{data_seed}_{tx_counter:06d}",
                "sender_account_id": p_step.sender_account_id,
                "receiver_account_id": p_step.receiver_account_id,
                "sender_bank": p_step.sender_bank,
                "receiver_bank": p_step.receiver_bank,
                "amount": float(p_step.amount),
                "transaction_type": p_step.tx_type,
                "transaction_timestamp": p_step.scheduled_time.isoformat(),
                "recipient_is_new": is_new,
                "transaction_status": "COMPLETED",
            })
        s_bank = random.choice(BANK_NAMES)
        r_bank = s_bank if random.random() < 0.50 else random.choice([b for b in BANK_NAMES if b != s_bank])
        s_acc = random.choice(acc_mgr.accounts_by_bank[s_bank])
        r_acc = random.choice(acc_mgr.accounts_by_bank[r_bank])
        if s_acc["account_id"] == r_acc["account_id"]:
            continue
        amt = normal_gen.generate_amount(random.choice(TX_TYPES), s_acc["current_balance"], is_business=(s_acc["account_type"] == "BUSINESS"))
        tx_counter += 1
        is_new = (s_acc["account_id"], r_acc["account_id"]) not in seen_pairs
        seen_pairs.add((s_acc["account_id"], r_acc["account_id"]))
        tg.add_transaction_edge({
            "transaction_id": f"STR_{data_seed}_{tx_counter:06d}",
            "sender_account_id": s_acc["account_id"],
            "receiver_account_id": r_acc["account_id"],
            "sender_bank": s_bank,
            "receiver_bank": r_bank,
            "amount": float(amt),
            "transaction_type": "IMPS",
            "transaction_timestamp": sim_time.isoformat(),
            "recipient_is_new": is_new,
            "transaction_status": "COMPLETED",
        })
    return tg.graph


def train_eval_frozen_opt(
    ds: Dict[str, Any],
    s1_cfg: Dict[str, Any],
    s3_cfg: Dict[str, Any],
    model_seed: int,
    save_ckpt_path: Optional[str] = None,
    a3_drop_indices: Optional[List[int]] = None,
) -> Dict[str, Any]:
    _set_reproducible_seed(model_seed)
    train_data, val_data, test_data = ds["train_data"], ds["val_data"], ds["test_data"]
    aug_subgraphs = ds.get("aug_data", [])

    model = build_stage3_model(s3_cfg, train_data.x.shape[1], train_data.edge_attr.shape[1], float(s1_cfg["dropout"]))
    if a3_drop_indices:
        install_a3_mask_hooks(model, a3_drop_indices)

    v_mask = val_data.eval_mask.cpu().numpy().astype(bool)

    if save_ckpt_path and os.path.exists(save_ckpt_path) and not a3_drop_indices:
        ckpt = torch.load(save_ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        criterion = _build_stage1_criterion(s1_cfg, train_data.y[train_data.eval_mask])
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(s1_cfg["lr"]), weight_decay=float(s1_cfg["wd"]))
        scheduler = (
            ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-5)
            if s1_cfg["sched"] == "plateau"
            else CosineAnnealingLR(optimizer, T_max=GNN_HYPERPARAMS["epochs"], eta_min=1e-5)
        )

        best_val_f1, best_state, pat = -1.0, None, 0
        v_true = val_data.y.cpu().numpy()[v_mask]

        for _ep in range(1, GNN_HYPERPARAMS["epochs"] + 1):
            model.train()
            optimizer.zero_grad()
            logits = model(train_data.x, train_data.edge_index, edge_attr=train_data.edge_attr)
            loss = criterion(logits[train_data.eval_mask], train_data.y[train_data.eval_mask])
            if aug_subgraphs:
                aug_l, aug_cnt, _ = _compute_v3_augmented_subgraph_loss(model, aug_subgraphs, criterion, torch.device("cpu"))
                if aug_cnt > 0:
                    loss = loss + 0.15 * aug_l
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            model.eval()
            with torch.no_grad():
                v_preds = model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr)[val_data.eval_mask].argmax(dim=-1).cpu().numpy()
                v_mf1 = float(f1_score(v_true, v_preds, average="macro", zero_division=0))
            if s1_cfg["sched"] == "plateau":
                scheduler.step(v_mf1)
            else:
                scheduler.step()
            if v_mf1 > best_val_f1:
                best_val_f1 = v_mf1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1
                if pat >= 35:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        if save_ckpt_path:
            torch.save({"model_state_dict": model.state_dict(), "s1": s1_cfg, "s3": s3_cfg}, save_ckpt_path)

    model.eval()
    with torch.no_grad():
        p_val = F.softmax(model(val_data.x, val_data.edge_index, edge_attr=val_data.edge_attr), dim=-1).cpu().numpy()
        p_te = F.softmax(model(test_data.x, test_data.edge_index, edge_attr=test_data.edge_attr), dim=-1).cpu().numpy()

    y_val = val_data.y.cpu().numpy()
    theta = _select_mule_theta_on_val(p_val, y_val, v_mask, beta=1.5)["theta"]

    y_test = test_data.y.cpu().numpy()
    t_mask = test_data.eval_mask.cpu().numpy().astype(bool)
    m = _compute_metrics(p_te, y_test, t_mask, mule_theta=theta)
    return {
        "theta_val": float(theta),
        "accuracy": float(m["accuracy"]),
        "macro_f1": float(m["f1_score"]),
        "weighted_f1": float(m["f1_weighted"]),
        "mule_precision": float(m["per_class"]["MULE"]["precision"]),
        "mule_recall": float(m["per_class"]["MULE"]["recall"]),
        "mule_f1": float(m["per_class"]["MULE"]["f1_score"]),
        "normal_f1": float(m["per_class"]["NORMAL"]["f1_score"]),
        "suspicious_f1": float(m["per_class"]["SUSPICIOUS"]["f1_score"]),
        "roc_auc": float(m["mule_roc_auc"] or 0.5),
        "pr_auc": float(m["mule_pr_auc"] or 0.0),
        "confusion_matrix": m["confusion_matrix"],
    }


def _summarize_by_data_seed(runs: List[Dict[str, Any]], data_seeds: List[int]) -> Dict[str, Any]:
    keys = ["accuracy", "macro_f1", "mule_precision", "mule_recall", "mule_f1", "roc_auc", "pr_auc"]
    per_ds = []
    for ds_seed in data_seeds:
        sub = [r for r in runs if r["data_seed"] == ds_seed]
        row = {"data_seed": ds_seed}
        for k in keys:
            row[k] = float(np.mean([r[k] for r in sub]))
        per_ds.append(row)

    n = len(per_ds)
    t_crit = float(stats.t.ppf(0.975, df=max(1, n - 1)))
    summary = {"n_data_seeds": n, "n_total_runs": len(runs), "per_data_seed_means": per_ds}
    for k in keys:
        vals = np.array([r[k] for r in per_ds])
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        se = sd / np.sqrt(max(1, n))
        summary[f"{k}_mean"] = round(mu, 4)
        summary[f"{k}_std"] = round(sd, 4)
        summary[f"{k}_ci95"] = [round(mu - t_crit * se, 4), round(mu + t_crit * se, 4)]
    return summary


def _paired_vs_baseline(sum_a: Dict[str, Any], sum_b: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k in ("macro_f1", "mule_f1", "mule_precision", "mule_recall", "pr_auc", "roc_auc"):
        va = np.array([r[k] for r in sum_a["per_data_seed_means"]])
        vb = np.array([r[k] for r in sum_b["per_data_seed_means"]])
        diff = va - vb
        t_stat, t_p = stats.ttest_rel(va, vb)
        sd_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 1e-8
        cohens_d = float(np.mean(diff) / max(sd_d, 1e-8))
        out[k] = {
            "mean_diff": round(float(np.mean(diff)), 4),
            "t_stat": round(float(t_stat), 4) if np.isfinite(t_stat) else 0.0,
            "t_pvalue": float(t_p) if np.isfinite(t_p) else 1.0,
            "cohens_d": round(cohens_d, 4),
            "n_data_seeds": len(diff),
        }
    return out


def main():
    t0 = time.time()
    with open(STAGE1_RESULTS, "r") as f:
        s1 = json.load(f)
    with open(STAGE2_RESULTS, "r") as f:
        s2 = json.load(f)
    with open(STAGE3_RESULTS, "r") as f:
        s3 = json.load(f)
    with open(PHASE2_JSON, "r") as f:
        p2_ref = json.load(f)
    with open(PHASE7_JSON, "r") as f:
        p7_ref = json.load(f)

    s1_cfg, s2_cfg, s3_cfg = s1["best_config"], s2["best_config"], s3["best_config"]
    print(f"=== Stage 4: Fast Frozen Evaluation (S1={s1['best_experiment_id']}, S2={s2['best_experiment_id']}, S3={s3['best_experiment_id']}) ===")

    # Reuse verified baseline raw runs on the exact same 5x3 datasets
    raw_primary: Dict[str, List[Dict[str, Any]]] = {
        "ADSL_OPT_FINAL": [],
        "ADSL_OPT_BASELINE": p2_ref["raw_runs"]["ADSL_OPT"],
        "XGBoost_Node_Edge": p2_ref["raw_runs"]["XGBoost_Node_Edge"],
        "XGBoost_Node": p2_ref["raw_runs"]["XGBoost_Node"],
        "XGBoost_Node_Heuristics": p2_ref["raw_runs"]["XGBoost_Node_Heuristics"],
        "GraphSAGE": p2_ref["raw_runs"]["GraphSAGE"],
        "EdgeGATv2": p2_ref["raw_runs"]["EdgeGATv2"],
        "Original_ADSL_GATv2": p2_ref["raw_runs"]["Original_ADSL_GATv2"],
        "GCN": p2_ref["raw_runs"]["GCN"],
        "GAT": p2_ref["raw_runs"]["GAT"],
        "IsolationForest": p2_ref["raw_runs"]["IsolationForest"],
        "LOF": p2_ref["raw_runs"]["LOF"],
    }

    s2_ds_map = {}
    for ds_seed in DATA_SEEDS:
        g = generate_synthetic_graph(ds_seed, n_steps=2800)
        b_ds = build_dataset(graph=g, save_scaler_path=None, hydrate_risk=False, seed=ds_seed)
        s2_ds = build_stage2_dataset(b_ds, ds_seed, s2_cfg["use_edge_causal"], s2_cfg["use_node_temp"], s2_cfg["use_inc_agg"])
        s2_ds_map[ds_seed] = s2_ds

        for m_seed in MODEL_SEEDS:
            ckpt = os.path.join(CKPT_DIR, f"adsl_opt_final_ds{ds_seed}_ms{m_seed}.pt")
            m_fin = train_eval_frozen_opt(s2_ds, s1_cfg, s3_cfg, m_seed, save_ckpt_path=ckpt)
            m_fin["data_seed"], m_fin["model_seed"] = ds_seed, m_seed
            raw_primary["ADSL_OPT_FINAL"].append(m_fin)
        print(f"  Primary data_seed={ds_seed} done ({time.time() - t0:.1f}s)")

    primary_summary = {k: _summarize_by_data_seed(v, DATA_SEEDS) for k, v in raw_primary.items()}
    paired_tests = {
        "FINAL_vs_XGBoost_Node_Edge": _paired_vs_baseline(primary_summary["ADSL_OPT_FINAL"], primary_summary["XGBoost_Node_Edge"]),
        "FINAL_vs_XGBoost_Node": _paired_vs_baseline(primary_summary["ADSL_OPT_FINAL"], primary_summary["XGBoost_Node"]),
        "FINAL_vs_ADSL_OPT_BASELINE": _paired_vs_baseline(primary_summary["ADSL_OPT_FINAL"], primary_summary["ADSL_OPT_BASELINE"]),
        "FINAL_vs_GraphSAGE": _paired_vs_baseline(primary_summary["ADSL_OPT_FINAL"], primary_summary["GraphSAGE"]),
        "FINAL_vs_Original_ADSL_GATv2": _paired_vs_baseline(primary_summary["ADSL_OPT_FINAL"], primary_summary["Original_ADSL_GATv2"]),
    }

    # 2. 3 Unseen Data Seeds [606, 707, 808]
    print("=== Evaluating 3 Unseen Data Seeds [606, 707, 808] ===")
    raw_unseen = {k: [] for k in ("ADSL_OPT_FINAL", "ADSL_OPT_BASELINE", "XGBoost_Node_Edge")}
    for ds_seed in UNSEEN_DATA_SEEDS:
        g = generate_synthetic_graph(ds_seed, n_steps=2800)
        b_ds = build_dataset(graph=g, save_scaler_path=None, hydrate_risk=False, seed=ds_seed)
        s2_ds = build_stage2_dataset(b_ds, ds_seed, s2_cfg["use_edge_causal"], s2_cfg["use_node_temp"], s2_cfg["use_inc_agg"])
        for m_seed in MODEL_SEEDS:
            mf = train_eval_frozen_opt(s2_ds, s1_cfg, s3_cfg, m_seed)
            mf["data_seed"], mf["model_seed"] = ds_seed, m_seed
            raw_unseen["ADSL_OPT_FINAL"].append(mf)
            mb, _, _ = train_and_eval_gnn("ADSL_OPT", b_ds, m_seed)
            mb["data_seed"], mb["model_seed"] = ds_seed, m_seed
            raw_unseen["ADSL_OPT_BASELINE"].append(mb)
            mx, _, _ = run_xgboost_model("XGBoost_Node_Edge", b_ds, m_seed)
            mx["data_seed"], mx["model_seed"] = ds_seed, m_seed
            raw_unseen["XGBoost_Node_Edge"].append(mx)
        print(f"  Unseen data_seed={ds_seed} done ({time.time() - t0:.1f}s)")
    unseen_summary = {k: _summarize_by_data_seed(v, UNSEEN_DATA_SEEDS) for k, v in raw_unseen.items()}

    # 3. Unseen Topology Stress Test [901, 902, 903]
    print("=== Evaluating Unseen Topology Stress Test [901, 902, 903] ===")
    raw_topo = {k: [] for k in ("ADSL_OPT_FINAL", "ADSL_OPT_BASELINE", "XGBoost_Node_Edge")}
    for ds_seed in TOPOLOGY_STRESS_SEEDS:
        g = generate_unseen_topology_graph(ds_seed, n_steps=3200)
        b_ds = build_dataset(graph=g, save_scaler_path=None, hydrate_risk=False, seed=ds_seed)
        s2_ds = build_stage2_dataset(b_ds, ds_seed, s2_cfg["use_edge_causal"], s2_cfg["use_node_temp"], s2_cfg["use_inc_agg"])
        for m_seed in MODEL_SEEDS:
            mf = train_eval_frozen_opt(s2_ds, s1_cfg, s3_cfg, m_seed)
            mf["data_seed"], mf["model_seed"] = ds_seed, m_seed
            raw_topo["ADSL_OPT_FINAL"].append(mf)
            mb, _, _ = train_and_eval_gnn("ADSL_OPT", b_ds, m_seed)
            mb["data_seed"], mb["model_seed"] = ds_seed, m_seed
            raw_topo["ADSL_OPT_BASELINE"].append(mb)
            mx, _, _ = run_xgboost_model("XGBoost_Node_Edge", b_ds, m_seed)
            mx["data_seed"], mx["model_seed"] = ds_seed, m_seed
            raw_topo["XGBoost_Node_Edge"].append(mx)
        print(f"  Topology stress data_seed={ds_seed} done ({time.time() - t0:.1f}s)")
    topo_summary = {k: _summarize_by_data_seed(v, TOPOLOGY_STRESS_SEEDS) for k, v in raw_topo.items()}

    # 4. A3-C Label Circularity Stress Test (ADSL_OPT_FINAL vs verified baselines)
    print("=== Evaluating A3-C Label Circularity Stress Test ===")
    a3c_drop = A3_CONFIGS["A3-C"]["drop_node_indices"]
    a3c_final_runs = []
    for ds_seed in DATA_SEEDS:
        m_s2 = apply_a3_mask_to_dataset(s2_ds_map[ds_seed], a3c_drop)
        for m_seed in MODEL_SEEDS:
            mf = train_eval_frozen_opt(m_s2, s1_cfg, s3_cfg, m_seed, a3_drop_indices=a3c_drop)
            mf["data_seed"], mf["model_seed"] = ds_seed, m_seed
            a3c_final_runs.append(mf)
    a3c_summary = {
        "ADSL_OPT_FINAL": _summarize_by_data_seed(a3c_final_runs, DATA_SEEDS),
        "ADSL_OPT_BASELINE": p2_ref["label_circularity_a3c"]["results"]["ADSL_OPT"],
        "EdgeGATv2": p2_ref["label_circularity_a3c"]["results"]["EdgeGATv2"],
        "XGBoost_Node": p2_ref["label_circularity_a3c"]["results"]["XGBoost_Node"],
    }

    out_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_duration_sec": round(time.time() - t0, 2),
        "frozen_configs": {"stage1": s1_cfg, "stage2": s2_cfg, "stage3": s3_cfg},
        "primary_5x3_summary": primary_summary,
        "paired_tests_n5": paired_tests,
        "unseen_3x3_summary": unseen_summary,
        "topology_stress_3x3_summary": topo_summary,
        "a3c_stress_5x3_summary": a3c_summary,
        "elliptic_3_seed_summary": p7_ref["summary"],
        "raw_primary_final_runs": raw_primary["ADSL_OPT_FINAL"],
    }
    with open(os.path.join(STAGE4_DIR, "stage4_results.json"), "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"Stage 4 complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
