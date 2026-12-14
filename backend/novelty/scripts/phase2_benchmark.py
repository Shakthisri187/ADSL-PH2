"""
Phase 2 benchmark: unsupervised & self-supervised novelty models trained ONLY
on normal traffic across 5 data seeds x 3 model seeds.

Reproduce (from backend/):
    python -m novelty.scripts.phase2_benchmark \
        --data-seeds 101 202 303 404 505 \
        --model-seeds 42 123 456 \
        --feature-sets full22 no_rule9 full22_temporal
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from novelty.dataset_gen import DatasetConfig, build_dataset  # noqa: E402
from novelty.evaluation import (  # noqa: E402
    aggregate_runs,
    evaluate_edge_scores,
    evaluate_node_scores,
    select_val_thresholds,
)
from novelty.features import FEATURE_SETS, build_feature_bundle  # noqa: E402
from novelty.models import (  # noqa: E402
    EdgeDGIScorer,
    EdgeGAEScorer,
    FeatureAutoencoderScorer,
    IsolationForestScorer,
    LOFScorer,
)
from novelty.world import BackgroundConfig  # noqa: E402

ARTIFACT_DIR = Path(BACKEND_DIR) / "novelty" / "artifacts" / "phase2"

MODEL_ORDER = [
    "IsolationForest",
    "LOF",
    "FeatureAE",
    "EdgeGAE",
    "EdgeDGI_Mahalanobis",
    "EdgeDGI_kNN",
]

METRIC_KEYS = [
    "roc_auc",
    "pr_auc",
    "recall@fpr_1",
    "precision@fpr_1",
    "actual_fpr@fpr_1",
    "recall@fpr_5",
    "precision@fpr_5",
    "actual_fpr@fpr_5",
]


def md_table(headers: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def fmt_ms(agg: Dict[str, Dict[str, float]], key: str) -> str:
    if key not in agg:
        return "n/a"
    return f"{agg[key]['mean']:.4f} ± {agg[key]['std']:.4f}"


def env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    try:
        import sklearn, torch_geometric
        info["sklearn"] = sklearn.__version__
        info["torch_geometric"] = torch_geometric.__version__
    except Exception:
        pass
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=BACKEND_DIR, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass
    return info


def evaluate_scores_on_splits(
    val_scores: np.ndarray,
    known_scores: np.ndarray,
    heldout_scores: np.ndarray,
    bundle: Dict[str, Any],
    known_rows: List[Dict[str, Any]],
    heldout_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    thrs = select_val_thresholds(val_scores, bundle["val"].active_mask, fpr_targets=(0.01, 0.05))
    return {
        "thresholds": thrs,
        "test_known": evaluate_node_scores(known_scores, bundle["test_known"].id_to_idx, known_rows, thrs),
        "test_heldout": evaluate_node_scores(heldout_scores, bundle["test_heldout"].id_to_idx, heldout_rows, thrs),
    }


def run_benchmark(
    data_seeds: List[int],
    model_seeds: List[int],
    feature_sets: List[str],
    n_per_bank: int = 600,
    scale: float = 1.0,
    epochs: int = 90,
) -> Dict[str, Any]:
    t_start = time.time()
    cfg = DatasetConfig(n_per_bank=n_per_bank, background=BackgroundConfig(scale=scale))

    # runs[feature_set][model_name] -> list of per-run dicts
    runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        fs: {m: [] for m in MODEL_ORDER} for fs in feature_sets
    }
    edge_runs: Dict[str, List[Dict[str, Any]]] = {fs: [] for fs in feature_sets}

    for d_seed in data_seeds:
        t_ds = time.time()
        print(f"[phase2] building dataset seed={d_seed} ...", flush=True)
        ds = build_dataset(d_seed, cfg)
        known_rows = ds.eval_rows("test_known")
        heldout_rows = ds.eval_rows("test_heldout")
        print(f"[phase2] seed={d_seed} built in {time.time() - t_ds:.2f}s", flush=True)

        for fs in feature_sets:
            t_fs = time.time()
            bundle = build_feature_bundle(ds, fs)
            tr, va = bundle["train"], bundle["val"]
            te_k, te_h = bundle["test_known"], bundle["test_heldout"]

            # LOF is deterministic (no random_state); fit once per (data_seed, feature_set)
            lof = LOFScorer(seed=model_seeds[0]).fit(tr, va)
            lof_eval = evaluate_scores_on_splits(
                lof.score_nodes(va), lof.score_nodes(te_k), lof.score_nodes(te_h),
                bundle, known_rows, heldout_rows,
            )

            for m_seed in model_seeds:
                # 1. Isolation Forest
                iso = IsolationForestScorer(seed=m_seed).fit(tr, va)
                iso_eval = evaluate_scores_on_splits(
                    iso.score_nodes(va), iso.score_nodes(te_k), iso.score_nodes(te_h),
                    bundle, known_rows, heldout_rows,
                )
                runs[fs]["IsolationForest"].append({"data_seed": d_seed, "model_seed": m_seed, **iso_eval})

                # 2. LOF (deterministic result recorded per data_seed x model_seed; note determinism in report)
                if m_seed == model_seeds[0]:
                    runs[fs]["LOF"].append({"data_seed": d_seed, "model_seed": m_seed, **lof_eval})

                # 3. Feature Autoencoder
                ae = FeatureAutoencoderScorer(seed=m_seed, epochs=epochs).fit(tr, va)
                ae_eval = evaluate_scores_on_splits(
                    ae.score_nodes(va), ae.score_nodes(te_k), ae.score_nodes(te_h),
                    bundle, known_rows, heldout_rows,
                )
                runs[fs]["FeatureAE"].append({"data_seed": d_seed, "model_seed": m_seed, **ae_eval})

                # 4. Edge-Aware Graph Autoencoder (node + edge scoring)
                gae = EdgeGAEScorer(seed=m_seed, epochs=epochs).fit(tr, va)
                gae_eval = evaluate_scores_on_splits(
                    gae.score_nodes(va), gae.score_nodes(te_k), gae.score_nodes(te_h),
                    bundle, known_rows, heldout_rows,
                )
                runs[fs]["EdgeGAE"].append({"data_seed": d_seed, "model_seed": m_seed, **gae_eval})
                edge_runs[fs].append({
                    "data_seed": d_seed,
                    "model_seed": m_seed,
                    "test_known": evaluate_edge_scores(
                        gae.score_edges(te_k), te_k.edge_index, te_k.node_ids, ds.graphs["test_known"], "K"
                    ),
                    "test_heldout": evaluate_edge_scores(
                        gae.score_edges(te_h), te_h.edge_index, te_h.node_ids, ds.graphs["test_heldout"], "H"
                    ),
                })

                # 5. EdgeDGI (Mahalanobis + kNN heads from the same self-supervised encoder)
                dgi = EdgeDGIScorer(seed=m_seed, epochs=epochs).fit(tr, va)
                dgi_mah = evaluate_scores_on_splits(
                    dgi.score_nodes_mahalanobis(va),
                    dgi.score_nodes_mahalanobis(te_k),
                    dgi.score_nodes_mahalanobis(te_h),
                    bundle, known_rows, heldout_rows,
                )
                dgi_knn = evaluate_scores_on_splits(
                    dgi.score_nodes_knn(va),
                    dgi.score_nodes_knn(te_k),
                    dgi.score_nodes_knn(te_h),
                    bundle, known_rows, heldout_rows,
                )
                runs[fs]["EdgeDGI_Mahalanobis"].append({"data_seed": d_seed, "model_seed": m_seed, **dgi_mah})
                runs[fs]["EdgeDGI_kNN"].append({"data_seed": d_seed, "model_seed": m_seed, **dgi_knn})

            print(f"[phase2]   seed={d_seed} fs={fs} done in {time.time() - t_fs:.1f}s", flush=True)

    # Aggregate results
    summary: Dict[str, Any] = {}
    for fs in feature_sets:
        summary[fs] = {}
        for m in MODEL_ORDER:
            m_runs = runs[fs][m]
            summary[fs][m] = {
                "n_runs": len(m_runs),
                "test_known": aggregate_runs([r["test_known"] for r in m_runs], METRIC_KEYS),
                "test_heldout": aggregate_runs([r["test_heldout"] for r in m_runs], METRIC_KEYS),
                "heldout_per_topology_recall@fpr_5": _agg_nested(
                    [r["test_heldout"]["per_topology_recall@fpr_5"] for r in m_runs]
                ),
                "heldout_lookalike_fpr@fpr_5": _agg_nested(
                    [r["test_heldout"]["lookalike_fpr@fpr_5"] for r in m_runs]
                ),
            }
        summary[fs]["EdgeGAE_edge_level"] = {
            "test_known": aggregate_runs([r["test_known"] for r in edge_runs[fs]], ["edge_roc_auc", "edge_pr_auc"]),
            "test_heldout": aggregate_runs([r["test_heldout"] for r in edge_runs[fs]], ["edge_roc_auc", "edge_pr_auc"]),
        }

    meta = {
        "command": "python -m novelty.scripts.phase2_benchmark " + " ".join(sys.argv[1:]),
        "data_seeds": data_seeds,
        "model_seeds": model_seeds,
        "feature_sets": feature_sets,
        "n_per_bank": n_per_bank,
        "scale": scale,
        "epochs": epochs,
        "total_seconds": round(time.time() - t_start, 2),
        "environment": env_info(),
    }
    return {"meta": meta, "summary": summary, "runs": runs, "edge_runs": edge_runs}


def _agg_nested(dicts: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = sorted({k for d in dicts for k in d})
    return aggregate_runs(dicts, keys)


def render_report(payload: Dict[str, Any]) -> str:
    meta = payload["meta"]
    summary = payload["summary"]
    L: List[str] = [
        "# Phase 2 Benchmark: Unsupervised & Self-Supervised Novelty Models",
        "",
        "All models were trained strictly on normal-only `train` graphs (`0–55%`), with scalers "
        "fitted on `train` only and 1%/5% FPR thresholds chosen strictly on normal-only `val` "
        "graphs (`0–70%`). Mule labels were used only for test evaluation. "
        "`LOF` is deterministic (5 runs across the 5 data seeds); all other models ran across "
        f"{len(meta['data_seeds'])} data seeds × {len(meta['model_seeds'])} model seeds "
        f"({len(meta['data_seeds']) * len(meta['model_seeds'])} runs).",
        "",
        "## Run metadata",
        "",
        "```json",
        json.dumps(meta, indent=2),
        "```",
        "",
    ]

    for fs in meta["feature_sets"]:
        tag = {
            "full22": "Primary — All 22 canonical node features (+ 10 edge features)",
            "no_rule9": "Primary Ablation — 13 label-defining features removed (9 node + 10 edge features)",
            "full22_temporal": "Secondary (Q2) — 22 canonical + 5 generic temporal/flow features (+ 10 edge features)",
        }.get(fs, fs)
        L += [f"## Feature Set: `{fs}` ({tag})", ""]

        for split, title in (("test_known", "Known Topologies (7 templates)"), ("test_heldout", "Held-Out Unseen Topologies (5 topologies)")):
            L += [f"### {title}", ""]
            hdr = ["Model", "ROC-AUC", "PR-AUC", "Rec@1%FPR", "Prec@1%FPR", "Rec@5%FPR", "Prec@5%FPR", "Act.FPR@5%"]
            rows = []
            for m in MODEL_ORDER:
                agg = summary[fs][m][split]
                rows.append([
                    m,
                    fmt_ms(agg, "roc_auc"),
                    fmt_ms(agg, "pr_auc"),
                    fmt_ms(agg, "recall@fpr_1"),
                    fmt_ms(agg, "precision@fpr_1"),
                    fmt_ms(agg, "recall@fpr_5"),
                    fmt_ms(agg, "precision@fpr_5"),
                    fmt_ms(agg, "actual_fpr@fpr_5"),
                ])
            L += [md_table(hdr, rows), ""]

        # Per-topology recall@5%FPR on held-out
        topos = sorted({
            k for m in MODEL_ORDER for k in summary[fs][m]["heldout_per_topology_recall@fpr_5"]
        })
        if topos:
            L += ["### Held-Out Per-Topology Recall @ 5% Val-FPR", ""]
            hdr = ["Model"] + topos
            rows = []
            for m in MODEL_ORDER:
                d = summary[fs][m]["heldout_per_topology_recall@fpr_5"]
                rows.append([m] + [fmt_ms(d, t) for t in topos])
            L += [md_table(hdr, rows), ""]

        # Lookalike FPR@5%FPR on held-out
        looks = sorted({
            k for m in MODEL_ORDER for k in summary[fs][m]["heldout_lookalike_fpr@fpr_5"]
        })
        if looks:
            L += ["### Innocent Lookalike False-Positive Rate @ 5% Val-FPR", ""]
            hdr = ["Model"] + [k.replace("LOOKALIKE_", "") for k in looks]
            rows = []
            for m in MODEL_ORDER:
                d = summary[fs][m]["heldout_lookalike_fpr@fpr_5"]
                rows.append([m] + [fmt_ms(d, k) for k in looks])
            L += [md_table(hdr, rows), ""]

        # EdgeGAE edge-level scores
        eg = summary[fs]["EdgeGAE_edge_level"]
        L += [
            "### EdgeGAE Edge-Level Anomaly Scoring",
            "",
            md_table(
                ["Split", "Edge ROC-AUC", "Edge PR-AUC"],
                [
                    ["test_known", fmt_ms(eg["test_known"], "edge_roc_auc"), fmt_ms(eg["test_known"], "edge_pr_auc")],
                    ["test_heldout", fmt_ms(eg["test_heldout"], "edge_roc_auc"), fmt_ms(eg["test_heldout"], "edge_pr_auc")],
                ],
            ),
            "",
        ]

    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    ap.add_argument("--n-per-bank", type=int, default=600)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=90)
    args = ap.parse_args()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = run_benchmark(
        data_seeds=args.data_seeds,
        model_seeds=args.model_seeds,
        feature_sets=args.feature_sets,
        n_per_bank=args.n_per_bank,
        scale=args.scale,
        epochs=args.epochs,
    )
    (ARTIFACT_DIR / "phase2_results.json").write_text(json.dumps(payload, indent=2, default=str))
    md = render_report(payload)
    (ARTIFACT_DIR / "phase2_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
