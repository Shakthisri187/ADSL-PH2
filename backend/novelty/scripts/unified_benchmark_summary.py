"""
Unified Benchmark Report: Combines ALL Novelty Models, Combined Fusion Variants,
and ADSL OPT (BiDirGatedEdgeGATv2) side-by-side from verified 5x3 run artifacts.

Sources (all 5 data seeds [101, 202, 303, 404, 505] x 3 model seeds [42, 123, 456]):
  1. backend/novelty/artifacts/phase2/phase2_results.json   (Unsupervised novelty models)
  2. backend/novelty/artifacts/phase3/phase3_results.json   (ADSL OPT, XGBoost, Fusion on same splits)
  3. paper/results/phase2_benchmark_5x3.json                (Original 11-model ADSL OPT C4-C benchmark)

Run from backend/:
    python -m novelty.scripts.unified_benchmark_summary
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ROOT_DIR = BACKEND_DIR.parent

P2_PATH = BACKEND_DIR / "novelty" / "artifacts" / "phase2" / "phase2_results.json"
P3_PATH = BACKEND_DIR / "novelty" / "artifacts" / "phase3" / "phase3_results.json"
OPT_PATH = ROOT_DIR / "paper" / "results" / "phase2_benchmark_5x3.json"
OUT_MD = BACKEND_DIR / "novelty" / "artifacts" / "unified_benchmark_report.md"


def md_table(headers: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def fmt_agg(d: Dict[str, Any], key: str) -> str:
    if key not in d:
        return "n/a"
    return f"{d[key]['mean']:.4f} ± {d[key]['std']:.4f}"


def fmt_opt(d: Dict[str, Any], key: str) -> str:
    mk, sk = f"{key}_mean", f"{key}_std"
    if mk not in d:
        return "n/a"
    return f"{d[mk]:.4f} ± {d[sk]:.4f}"


def build_report() -> str:
    p2 = json.loads(P2_PATH.read_text(encoding="utf-8"))
    p3 = json.loads(P3_PATH.read_text(encoding="utf-8"))
    opt = json.loads(OPT_PATH.read_text(encoding="utf-8"))

    L: List[str] = [
        "# Unified Benchmark Results: Novelty Models + Fusion + ADSL OPT",
        "",
        "All numbers below come directly from executed **5 data seeds (`101–505`) × 3 model seeds (`42, 123, 456`)** JSON artifacts.",
        "",
        "---",
        "",
        "## 1. Unified Head-to-Head on the 56-Day Known + Held-Out World (`full22`, @ 5% Normal Val-FPR)",
        "",
        "Every model below was evaluated on the **exact same 56-day `test_known` and `test_heldout` graphs** with innocent lookalikes (`SHOP`, `PAYROLL`, `FAMILY`).",
        "- **Unsupervised Novelty Models:** trained ONLY on normal traffic (`0–55%`), never seeing any mule.",
        "- **Supervised Models (`XGBoost`, `ADSL OPT`, `Sup_Blend`):** trained on `normal + 7 known templates`, never seeing held-out topologies.",
        "- **Combined Fusion:** pairs Supervised (`XGBoost + ADSL OPT`) with Unsupervised `EdgeGAE`.",
        "",
    ]

    # Combine Phase 2 (unsupervised) + Phase 3 (supervised + fusion)
    rows_main: List[List[Any]] = []
    p2_full = p2["summary"]["full22"]
    for m in ("IsolationForest", "LOF", "FeatureAE", "EdgeDGI_Mahalanobis", "EdgeDGI_kNN", "EdgeGAE"):
        tk = p2_full[m]["test_known"]
        th = p2_full[m]["test_heldout"]
        rows_main.append([
            f"{m} *(Novelty)*",
            fmt_agg(tk, "roc_auc"), fmt_agg(tk, "pr_auc"), fmt_agg(tk, "recall@fpr_5"),
            fmt_agg(th, "roc_auc"), fmt_agg(th, "pr_auc"), fmt_agg(th, "recall@fpr_5"),
            fmt_agg(th, "precision@fpr_5"), fmt_agg(th, "actual_fpr@fpr_5"),
        ])

    p3_sum = p3["summary"]
    for v in (
        "XGBoost (Sup)",
        "ADSL_OPT (Sup)",
        "Sup_Blend (XGB+OPT)",
        "Fusion_OR_matched",
        "Fusion_OR_union",
        "Fusion_Blend",
        "Fusion_ExtraFeat",
    ):
        tk = p3_sum[v]["test_known"]
        th = p3_sum[v]["test_heldout"]
        rows_main.append([
            f"**{v}**" if v in ("ADSL_OPT (Sup)", "Fusion_Blend", "Fusion_OR_union") else v,
            fmt_agg(tk, "roc_auc"), fmt_agg(tk, "pr_auc"), fmt_agg(tk, "recall@fpr_5"),
            fmt_agg(th, "roc_auc"), fmt_agg(th, "pr_auc"), fmt_agg(th, "recall@fpr_5"),
            fmt_agg(th, "precision@fpr_5"), fmt_agg(th, "actual_fpr@fpr_5"),
        ])

    L.append(md_table(
        [
            "Model / Variant",
            "Known ROC-AUC", "Known PR-AUC", "Known Rec@5%",
            "Held-Out ROC-AUC", "Held-Out PR-AUC", "Held-Out Rec@5%",
            "Held-Out Prec@5%", "Innocent FPR@5%",
        ],
        rows_main,
    ))
    L += [
        "",
        "---",
        "",
        "## 2. Original ADSL OPT C4-C 11-Model Benchmark (`paper/results/phase2_benchmark_5x3.json`)",
        "",
        "Chronological `55%/70%/85%/100%` rolling splits on the original 3-bank C4-C benchmark (5 data seeds × 3 model seeds = 15 runs; `IsolationForest`/`LOF` = 5 deterministic runs).",
        "",
    ]

    opt_order = [
        "ADSL_OPT",
        "EdgeGATv2",
        "Original_ADSL_GATv2",
        "GraphSAGE",
        "GAT",
        "GCN",
        "XGBoost_Node_Heuristics",
        "XGBoost_Node_Edge",
        "XGBoost_Node",
        "IsolationForest",
        "LOF",
    ]
    rows_opt: List[List[Any]] = []
    for m in opt_order:
        if m not in opt["models"]:
            continue
        d = opt["models"][m]
        rows_opt.append([
            f"**{m}**" if m == "ADSL_OPT" else m,
            d["n_runs"],
            fmt_opt(d, "roc_auc"),
            fmt_opt(d, "pr_auc"),
            fmt_opt(d, "mule_f1"),
            fmt_opt(d, "mule_recall"),
            fmt_opt(d, "mule_precision"),
            fmt_opt(d, "macro_f1"),
        ])

    L.append(md_table(
        ["Model", "Runs", "ROC-AUC", "PR-AUC", "MULE F1", "MULE Recall", "MULE Precision", "Macro F1"],
        rows_opt,
    ))
    L.append("")
    return "\n".join(L)


def main() -> None:
    md = build_report()
    OUT_MD.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
