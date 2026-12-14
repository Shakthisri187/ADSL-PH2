"""
Generates all LaTeX tables under paper/tables/ directly from verified JSON result files:
  - paper/results/phase1_dataset_audit.json
  - paper/results/phase2_benchmark_5x3.json
  - paper/results/phase3_to_5_results.json
  - paper/results/phase7_elliptic.json

Zero hand-typed numbers. Every number in the paper tables comes directly from JSON.
"""

import json
import os
from typing import Any, Dict

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS_DIR = os.path.join(ROOT_DIR, "paper", "results")
TABLES_DIR = os.path.join(ROOT_DIR, "paper", "tables")
os.makedirs(TABLES_DIR, exist_ok=True)


def _load(name: str) -> Dict[str, Any]:
    with open(os.path.join(RESULTS_DIR, name), "r") as f:
        return json.load(f)


def _pm(m: float, s: float, fmt: str = ".3f") -> str:
    return f"{m:{fmt}} $\\pm$ {s:{fmt}}"


def generate_all():
    p1 = _load("phase1_dataset_audit.json")
    p2 = _load("phase2_benchmark_5x3.json")
    p35 = _load("phase3_to_5_results.json")
    p7 = _load("phase7_elliptic.json")

    # 1. Table I: Dataset Audit (Live DB + 5-Seed Synthetic Aggregate)
    db = p1["live_db"]
    syn = p1["synthetic_aggregate"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Dataset Statistics Across Chronological Splits (Live DB and 5-Seed Synthetic Benchmark)}",
        r"\label{tab:dataset_audit}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Split & Eval Nodes & Edges & Normal (\%) & Susp. (\%) & Mule (\%) \\",
        r"\midrule",
    ]
    for sp in ("train", "val", "test"):
        s = db["splits"][sp]
        lines.append(
            f"Live DB ({sp.capitalize()}) & {s['eval_nodes']} & {s['edges']} & "
            f"{s['normal_count']} ({s['normal_pct']:.1f}\\%) & {s['suspicious_count']} ({s['suspicious_pct']:.1f}\\%) & "
            f"{s['mule_count']} ({s['mule_pct']:.1f}\\%) \\\\"
        )
    lines.append(r"\midrule")
    for sp in ("train", "val", "test"):
        s = syn["splits"][sp]
        lines.append(
            f"5-Seed ({sp.capitalize()}) & {s['eval_nodes_mean']:.1f} & {s['edges_mean']:.1f} & "
            f"{s['normal_count_mean']:.1f} ({s['normal_pct_mean']:.1f}\\%) & "
            f"{s['suspicious_count_mean']:.1f} & {s['mule_count_mean']:.1f} ({s['mule_pct_mean']:.1f}\\%) \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES_DIR, "table_dataset_audit.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 2. Table II: Strict C4-C Main Benchmark (5 data seeds x 3 model seeds)
    order = [
        ("IsolationForest", "Isolation Forest"),
        ("LOF", "LOF"),
        ("XGBoost_Node", "XGBoost (Node)"),
        ("XGBoost_Node_Edge", "XGBoost (Node+Edge)"),
        ("XGBoost_Node_Heuristics", "XGBoost (Node+Heur.)"),
        ("GCN", "GCN"),
        ("GraphSAGE", "GraphSAGE"),
        ("GAT", "GAT (Static)"),
        ("EdgeGATv2", "EdgeGATv2"),
        ("Original_ADSL_GATv2", "Original ADSL (GATv2)"),
        ("ADSL_OPT", r"\textbf{ADSL OPT}"),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Strict C4-C Temporal Benchmark Comparison (Mean $\pm$ Std Across 5 Data Seeds $\times$ 3 Model Seeds; Validation-Only $F_{1.5}$ Threshold)}",
        r"\label{tab:main_benchmark}",
        r"\scriptsize",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Model & Macro F1 & MULE Prec. & MULE Rec. & MULE F1 & ROC-AUC & PR-AUC \\",
        r"\midrule",
    ]
    for key, label in order:
        m = p2["models"][key]
        lines.append(
            f"{label} & {_pm(m['macro_f1_mean'], m['macro_f1_std'])} & "
            f"{_pm(m['mule_precision_mean'], m['mule_precision_std'])} & "
            f"{_pm(m['mule_recall_mean'], m['mule_recall_std'])} & "
            f"{_pm(m['mule_f1_mean'], m['mule_f1_std'])} & "
            f"{_pm(m['roc_auc_mean'], m['roc_auc_std'])} & "
            f"{_pm(m['pr_auc_mean'], m['pr_auc_std'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    with open(os.path.join(TABLES_DIR, "table_main_benchmark.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 3. Table III: Threshold-Free Operating Points & Transition Cohort
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Threshold-Free Precision/Recall Operating Points and Transition-Stage Performance}",
        r"\label{tab:operating_points}",
        r"\scriptsize",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & P@R=0.80 & P@R=0.90 & R@P=0.70 & Trans. Macro F1 & Trans. MULE Rec. \\",
        r"\midrule",
    ]
    for key, label in order:
        m = p2["models"][key]
        lines.append(
            f"{label} & {m['prec_at_rec_80_mean']:.3f} & {m['prec_at_rec_90_mean']:.3f} & "
            f"{m['rec_at_prec_70_mean']:.3f} & {_pm(m['transition_macro_f1_mean'], m['transition_macro_f1_std'])} & "
            f"{_pm(m['transition_mule_recall_mean'], m['transition_mule_recall_std'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    with open(os.path.join(TABLES_DIR, "table_operating_points.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 4. Table IV: Label Circularity Check (A3-C)
    circ = p2["label_circularity_a3c"]["results"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Label Circularity Stress Test (A3-C: Removing 13 Topology Features Used by \texttt{generate\_labels()})}",
        r"\label{tab:circularity}",
        r"\scriptsize",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & Macro F1 & MULE Prec. & MULE Rec. & PR-AUC \\",
        r"\midrule",
    ]
    for key, label in (("ADSL_OPT", "ADSL OPT (A3-C)"), ("EdgeGATv2", "EdgeGATv2 (A3-C)"), ("XGBoost_Node", "XGBoost Node (A3-C)")):
        c = circ[key]
        lines.append(f"{label} & {c['macro_f1']:.3f} & {c['mule_precision']:.3f} & {c['mule_recall']:.3f} & {c['pr_auc']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES_DIR, "table_circularity.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 5. Table V: Phase 3 Architectural & Coordinator Ablations
    abl = p35["phase3_opt_ablations"]
    coord = p35["phase3_coordinator_ablations"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Systematic Ablation Study Under Strict C4-C Protocol (5 Data Seeds $\times$ 3 Model Seeds)}",
        r"\label{tab:ablations}",
        r"\scriptsize",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Variant & Macro F1 & MULE F1 & ROC-AUC & PR-AUC \\",
        r"\midrule",
    ]
    for key, label in (
        ("ADSL_OPT_Full", r"\textbf{Full ADSL OPT}"),
        ("wo_bidirectional", "w/o Bidirectional Attn."),
        ("wo_edge_pooling", "w/o Edge Pooling"),
        ("wo_edge_attr", "w/o Edge Attributes"),
        ("wo_dyn_attn", "w/o Dynamic Attn. (GCN)"),
    ):
        a = abl[key]
        lines.append(
            f"{label} & {_pm(a['macro_f1_mean'], a['macro_f1_std'])} & "
            f"{_pm(a['mule_f1_mean'], a['mule_f1_std'])} & "
            f"{_pm(a['roc_auc_mean'], a['roc_auc_std'])} & "
            f"{_pm(a['pr_auc_mean'], a['pr_auc_std'])} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{5}{l}{\textit{Cross-Bank Coordinator Edge-Level Synergy Ablation}} \\")
    for key, label in (
        ("full_coordinator_synergy", "Full Coord. + Synergy"),
        ("wo_synergy_multiplier", "w/o Synergy Multiplier"),
        ("wo_cross_bank_coord", "w/o Cross-Bank Coord."),
    ):
        c = coord[key]
        lines.append(
            f"{label} & --- & {c['f1_at_50_mean']:.3f} (F1@0.5) & "
            f"{c['roc_auc_mean']:.3f} & {c['pr_auc_mean']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES_DIR, "table_ablations.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 6. Table VI: Phase 4 RL Investigation Audit
    rl = p35["phase4_rl_audit"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{RL Investigation Agent Audit on Held-Out Test-Split Trajectories (5 Data Seeds $\times$ 3 Model Seeds)}",
        r"\label{tab:rl_audit}",
        r"\scriptsize",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Policy & Esc. Prec. & Esc. Rec. & Esc. F1 & False Freeze & Mean Hops \\",
        r"\midrule",
    ]
    for key, label in (
        ("Tabular_QLearning", r"\textbf{Tabular Q-Learning}"),
        ("Deployed_Heuristic_RL", "Deployed Heuristic Policy"),
        ("Static_3Hop", "Static 3-Hop"),
        ("Always_Expand", "Always Expand (4-Hop)"),
        ("Random_Policy", "Random Baseline"),
    ):
        r = rl[key]
        lines.append(
            f"{label} & {r['escalation_precision_mean']:.3f} & {r['escalation_recall_mean']:.3f} & "
            f"{r['escalation_f1_mean']:.3f} & {r['innocent_false_freeze_rate_mean']:.3f} & "
            f"{r['mean_hops_mean']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES_DIR, "table_rl_audit.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # 7. Table VII: Phase 7 Public Elliptic Benchmark
    e_sum = p7["summary"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Public Benchmark Generalization: Elliptic Bitcoin Dataset (Temporal Test Split Steps 42--49, 3 Seeds)}",
        r"\label{tab:elliptic}",
        r"\scriptsize",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & Illicit Prec. & Illicit Rec. & Illicit F1 & ROC-AUC & PR-AUC \\",
        r"\midrule",
    ]
    for key, label in (
        ("XGBoost", "XGBoost"),
        ("GraphSAGE", "GraphSAGE"),
        ("Original_ADSL_GATv2", "Original ADSL (GATv2)"),
        ("ADSL_OPT", r"\textbf{ADSL OPT}"),
    ):
        e = e_sum[key]
        lines.append(
            f"{label} & {_pm(e['illicit_precision_mean'], e['illicit_precision_std'])} & "
            f"{_pm(e['illicit_recall_mean'], e['illicit_recall_std'])} & "
            f"{_pm(e['illicit_f1_mean'], e['illicit_f1_std'])} & "
            f"{_pm(e['roc_auc_mean'], e['roc_auc_std'])} & "
            f"{_pm(e['pr_auc_mean'], e['pr_auc_std'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES_DIR, "table_elliptic.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("Generated all 7 LaTeX tables under paper/tables/!")


if __name__ == "__main__":
    generate_all()
