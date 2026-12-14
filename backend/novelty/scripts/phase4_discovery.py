"""
Phase 4: Pattern Discovery via Clustering of Novelty-Flagged Embeddings.

Trains EdgeGAE strictly on normal-only `train` (0-55%), flags anomalous accounts
on `test_mixed` (known + held-out + innocent lookalikes) at the 5% normal-only
validation FPR threshold, extracts their 16-D EdgeGAE embeddings, and clusters
them using:
  1. sklearn.cluster.HDBSCAN (density-based, discovers cluster count automatically)
  2. sklearn.cluster.KMeans  (fixed k=6 partition)

For every cluster, reports:
  - size
  - avg degree, avg fan-in, avg fan-out
  - avg dwell time (seconds, over valid outgoing edges)
  - avg cross-bank edge ratio
  - dominant injected topology & purity (checking whether unseen topologies
    form their own distinct clusters)

Reproduce (from backend/):
    python -m novelty.scripts.phase4_discovery --data-seeds 101 202 303 404 505 --model-seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np  # noqa: E402
from sklearn.cluster import HDBSCAN, KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from novelty.dataset_gen import DatasetConfig, build_dataset  # noqa: E402
from novelty.evaluation import select_val_thresholds  # noqa: E402
from novelty.features import build_feature_bundle  # noqa: E402
from novelty.models import EdgeGAEScorer  # noqa: E402
from novelty.world import BackgroundConfig  # noqa: E402

ARTIFACT_DIR = Path(BACKEND_DIR) / "novelty" / "artifacts" / "phase4"


def md_table(headers: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _node_stats(graph: Any, acc: str) -> Dict[str, float]:
    in_deg = float(graph.in_degree(acc))
    out_deg = float(graph.out_degree(acc))
    deg = in_deg + out_deg
    dwells: List[float] = []
    cross_cnt = 0
    tot_edges = 0
    for _, _, d in graph.out_edges(acc, data=True):
        tot_edges += 1
        if d.get("is_cross_bank"):
            cross_cnt += 1
        dw = float(d.get("min_dwell_time_seconds", -1.0))
        if dw >= 0.0:
            dwells.append(dw)
    for _, _, d in graph.in_edges(acc, data=True):
        tot_edges += 1
        if d.get("is_cross_bank"):
            cross_cnt += 1
    avg_dwell = float(np.mean(dwells)) if dwells else -1.0
    cross_ratio = cross_cnt / max(1, tot_edges)
    return {
        "degree": deg,
        "fan_in": in_deg,
        "fan_out": out_deg,
        "dwell_s": avg_dwell,
        "cross_bank_ratio": cross_ratio,
    }


def _row_label(row: Dict[str, Any]) -> str:
    if row["y"] == 1:
        return f"{row['family']}:{row['topology']}"
    if row["is_lookalike"]:
        return f"lookalike:{row['lookalike_kind'].replace('LOOKALIKE_', '')}"
    return "normal:ORDINARY"


def _summarize_clusters(
    labels: np.ndarray,
    flagged_rows: List[Dict[str, Any]],
    graph: Any,
) -> Dict[str, Any]:
    gt_labels = [_row_label(r) for r in flagged_rows]
    # Compute ARI/NMI on non-noise points
    non_noise = labels != -1
    if non_noise.sum() >= 2 and len(set(labels[non_noise])) >= 2:
        nmi = float(normalized_mutual_info_score(
            [gt_labels[i] for i in range(len(gt_labels)) if non_noise[i]],
            labels[non_noise],
        ))
        ari = float(adjusted_rand_score(
            [gt_labels[i] for i in range(len(gt_labels)) if non_noise[i]],
            labels[non_noise],
        ))
    else:
        nmi, ari = 0.0, 0.0

    clusters = []
    for cid in sorted(set(int(c) for c in labels)):
        idxs = [i for i, c in enumerate(labels) if int(c) == cid]
        stats = [_node_stats(graph, flagged_rows[i]["account_id"]) for i in idxs]
        valid_dwells = [s["dwell_s"] for s in stats if s["dwell_s"] >= 0.0]
        cnt = Counter(gt_labels[i] for i in idxs)
        top_lbl, top_cnt = cnt.most_common(1)[0]
        purity = top_cnt / max(1, len(idxs))
        top3 = ", ".join(f"{k}({v})" for k, v in cnt.most_common(3))
        clusters.append({
            "cluster_id": cid,
            "size": len(idxs),
            "avg_degree": round(float(np.mean([s["degree"] for s in stats])), 2),
            "avg_fan_in": round(float(np.mean([s["fan_in"] for s in stats])), 2),
            "avg_fan_out": round(float(np.mean([s["fan_out"] for s in stats])), 2),
            "avg_dwell_s": round(float(np.mean(valid_dwells)), 1) if valid_dwells else -1.0,
            "cross_bank_ratio": round(float(np.mean([s["cross_bank_ratio"] for s in stats])), 3),
            "dominant_group": top_lbl,
            "purity": round(float(purity), 3),
            "top_groups": top3,
            "counts": dict(cnt),
        })
    return {
        "n_flagged": len(flagged_rows),
        "n_clusters": sum(1 for c in clusters if c["cluster_id"] != -1),
        "noise_count": sum(c["size"] for c in clusters if c["cluster_id"] == -1),
        "nmi": round(nmi, 4),
        "ari": round(ari, 4),
        "clusters": clusters,
    }


def run_phase4(
    data_seeds: List[int],
    model_seed: int = 42,
    n_per_bank: int = 600,
    scale: float = 1.0,
    epochs: int = 75,
    kmeans_k: int = 6,
) -> Dict[str, Any]:
    t0 = time.time()
    cfg = DatasetConfig(n_per_bank=n_per_bank, background=BackgroundConfig(scale=scale))
    per_seed: List[Dict[str, Any]] = []

    for d_seed in data_seeds:
        print(f"[phase4] seed={d_seed} ...", flush=True)
        ds = build_dataset(d_seed, cfg)
        bundle = build_feature_bundle(ds, "full22")
        tr, va, te_m = bundle["train"], bundle["val"], bundle["test_mixed"]

        gae = EdgeGAEScorer(seed=model_seed, epochs=epochs).fit(tr, va)
        va_scores = gae.score_nodes(va)
        thrs = select_val_thresholds(va_scores, va.active_mask, fpr_targets=(0.05,))
        thr_5 = thrs["fpr_5"]

        te_scores = gae.score_nodes(te_m)
        te_emb = gae.encode(te_m)
        rows = ds.eval_rows("test_mixed")
        flagged_rows = [r for r in rows if te_scores[te_m.id_to_idx[r["account_id"]]] > thr_5]
        flagged_idxs = [te_m.id_to_idx[r["account_id"]] for r in flagged_rows]
        z_flag = StandardScaler().fit_transform(te_emb[flagged_idxs])

        # 1. HDBSCAN
        hdb = HDBSCAN(min_cluster_size=max(5, len(flagged_rows) // 25), min_samples=4)
        hdb_labels = hdb.fit_predict(z_flag)
        hdb_summary = _summarize_clusters(hdb_labels, flagged_rows, ds.graphs["test_mixed"])

        # 2. K-Means
        k = min(kmeans_k, max(2, len(flagged_rows) // 5))
        km = KMeans(n_clusters=k, random_state=model_seed, n_init=10)
        km_labels = km.fit_predict(z_flag)
        km_summary = _summarize_clusters(km_labels, flagged_rows, ds.graphs["test_mixed"])

        per_seed.append({
            "data_seed": d_seed,
            "model_seed": model_seed,
            "n_flagged": len(flagged_rows),
            "hdbscan": hdb_summary,
            "kmeans": km_summary,
        })
        print(
            f"[phase4] seed={d_seed}: flagged={len(flagged_rows)}, "
            f"HDBSCAN clusters={hdb_summary['n_clusters']} (NMI={hdb_summary['nmi']:.3f}), "
            f"KMeans(k={k}) NMI={km_summary['nmi']:.3f}",
            flush=True,
        )

    agg = {
        "hdbscan_nmi_mean": round(float(np.mean([s["hdbscan"]["nmi"] for s in per_seed])), 4),
        "hdbscan_nmi_std": round(float(np.std([s["hdbscan"]["nmi"] for s in per_seed], ddof=1)), 4) if len(per_seed) > 1 else 0.0,
        "hdbscan_ari_mean": round(float(np.mean([s["hdbscan"]["ari"] for s in per_seed])), 4),
        "kmeans_nmi_mean": round(float(np.mean([s["kmeans"]["nmi"] for s in per_seed])), 4),
        "kmeans_nmi_std": round(float(np.std([s["kmeans"]["nmi"] for s in per_seed], ddof=1)), 4) if len(per_seed) > 1 else 0.0,
        "kmeans_ari_mean": round(float(np.mean([s["kmeans"]["ari"] for s in per_seed])), 4),
    }

    return {
        "meta": {
            "command": "python -m novelty.scripts.phase4_discovery " + " ".join(sys.argv[1:]),
            "data_seeds": data_seeds,
            "model_seed": model_seed,
            "kmeans_k": kmeans_k,
            "total_seconds": round(time.time() - t0, 2),
        },
        "aggregate": agg,
        "per_seed": per_seed,
    }


def render_report(payload: Dict[str, Any]) -> str:
    meta = payload["meta"]
    agg = payload["aggregate"]
    L = [
        "# Phase 4: Pattern Discovery — Clustering of Novelty-Flagged Embeddings",
        "",
        f"EdgeGAE trained strictly on normal-only `train` (`0–55%`); flagged accounts on "
        f"`test_mixed` at 5% normal-only val-FPR clustered using HDBSCAN and K-Means (k={meta['kmeans_k']}).",
        "",
        "## Summary Metrics across 5 Seeds",
        "",
        md_table(
            ["Clustering Method", "NMI (mean ± std)", "ARI (mean)"],
            [
                ["HDBSCAN", f"{agg['hdbscan_nmi_mean']:.4f} ± {agg['hdbscan_nmi_std']:.4f}", f"{agg['hdbscan_ari_mean']:.4f}"],
                [f"K-Means (k={meta['kmeans_k']})", f"{agg['kmeans_nmi_mean']:.4f} ± {agg['kmeans_nmi_std']:.4f}", f"{agg['kmeans_ari_mean']:.4f}"],
            ],
        ),
        "",
    ]
    # Detailed cluster table for seed 101 (representative)
    s0 = payload["per_seed"][0]
    for method, key in (("HDBSCAN", "hdbscan"), (f"K-Means (k={meta['kmeans_k']})", "kmeans")):
        L += [f"## Representative Cluster Breakdown (Seed {s0['data_seed']} — {method})", ""]
        hdr = ["Cluster", "Size", "Avg Deg", "Fan-In", "Fan-Out", "Avg Dwell (s)", "Cross-Bank", "Dominant Group", "Purity", "Top 3 Groups"]
        rows = [
            [
                "NOISE (-1)" if c["cluster_id"] == -1 else f"C{c['cluster_id']}",
                c["size"], c["avg_degree"], c["avg_fan_in"], c["avg_fan_out"],
                c["avg_dwell_s"], c["cross_bank_ratio"],
                c["dominant_group"], f"{c['purity']:.2f}", c["top_groups"],
            ]
            for c in s0[key]["clusters"]
        ]
        L += [md_table(hdr, rows), ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    ap.add_argument("--model-seed", type=int, default=42)
    ap.add_argument("--kmeans-k", type=int, default=6)
    args = ap.parse_args()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = run_phase4(data_seeds=args.data_seeds, model_seed=args.model_seed, kmeans_k=args.kmeans_k)
    (ARTIFACT_DIR / "phase4_results.json").write_text(json.dumps(payload, indent=2, default=str))
    md = render_report(payload)
    (ARTIFACT_DIR / "phase4_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
