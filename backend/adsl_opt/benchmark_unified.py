"""
5x3 Benchmark for ADSLUnifiedModel (BiDirGatedEdgeGATv2 + EdgeGAE in one model).

Evaluates in a SINGLE unified forward pass across 5 data seeds x 3 model seeds:
  1. ADSL OPT (Supervised branch alone)
  2. EdgeGAE  (Unsupervised normal-only novelty branch alone)
  3. ADSLUnifiedModel (0.55 * z_sup + 0.45 * z_nov, calibrated on normal-only val)

Run from backend/:
    python -m adsl_opt.benchmark_unified --data-seeds 101 202 303 404 505 --model-seeds 42 123 456
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

from gnn_detection.config import EDGE_FEATURE_DIM, NODE_FEATURE_DIM  # noqa: E402
from gnn_detection.graph_features import (  # noqa: E402
    build_pyg_tensors_from_graph,
    compute_training_norm_params,
)
from novelty.dataset_gen import DatasetConfig, build_dataset  # noqa: E402
from novelty.evaluation import aggregate_runs, evaluate_node_scores, select_val_thresholds  # noqa: E402
from novelty.features import SafeStandardScaler, build_feature_bundle  # noqa: E402
from novelty.models import EdgeGAEScorer, set_model_seed  # noqa: E402
from novelty.scripts.phase3_fusion import (  # noqa: E402
    _build_supervised_train_val,
    _extract_sup_tensors,
    _train_adsl_opt,
)

from .unified_model import ADSLUnifiedModel  # noqa: E402
from .unified_predictor import FUSION_WEIGHT_NOV, FUSION_WEIGHT_SUP  # noqa: E402

OUT_DIR = BACKEND_DIR / "novelty" / "artifacts" / "unified"
MODELS = ["ADSL_OPT (Sup Branch)", "EdgeGAE (Nov Branch)", "ADSLUnifiedModel (Combined)"]
METRICS = ["roc_auc", "pr_auc", "recall@fpr_5", "precision@fpr_5", "actual_fpr@fpr_5", "recall@fpr_1", "precision@fpr_1"]


def md_table(headers: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def fmt_ms(d: Dict[str, Any], k: str) -> str:
    return f"{d[k]['mean']:.4f} ± {d[k]['std']:.4f}" if k in d else "n/a"


@torch.no_grad()
def _score_unified(
    model: ADSLUnifiedModel,
    tensors: Any,
    comp_stats: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    x, ei, ea = tensors.to_torch(torch.device("cpu"))
    out = model.forward_unified(x, ei, ea)
    sup = out["sup_mule_prob"].cpu().numpy().astype(np.float64)
    nm, ns = comp_stats["node"]
    im, is_ = comp_stats["inc"]
    n_err = out["nov_node_err"].cpu().numpy().astype(np.float64)
    i_err = out["nov_inc_edge_err"].cpu().numpy().astype(np.float64)
    nov = 0.5 * ((n_err - nm) / ns) + 0.5 * ((i_err - im) / is_)
    return {"sup": sup, "nov": nov}


def run_benchmark(data_seeds: List[int], model_seeds: List[int], epochs: int = 75) -> Dict[str, Any]:
    t0 = time.time()
    cfg = DatasetConfig()
    runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MODELS}

    for d_seed in data_seeds:
        t_ds = time.time()
        print(f"[unified_bench] seed={d_seed} ...", flush=True)
        ds = build_dataset(d_seed, cfg)
        bundle = build_feature_bundle(ds, "full22")
        tr, va = bundle["train"], bundle["val"]
        te_k, te_h, te_m = bundle["test_known"], bundle["test_heldout"], bundle["test_mixed"]
        rows_k = ds.eval_rows("test_known")
        rows_h = ds.eval_rows("test_heldout")
        rows_m = ds.eval_rows("test_mixed")

        g_tr_sup, y_tr_sup, g_va_sup, y_va_sup = _build_supervised_train_val(ds, d_seed)
        norm_params = compute_training_norm_params(ds.graphs["train"])
        x_scaler = SafeStandardScaler().fit(tr.x_raw[tr.active_mask])
        raw_ea = np.array(
            build_pyg_tensors_from_graph(ds.graphs["train"], norm_params=norm_params, canonical_order=True)["edge_attr"],
            dtype=np.float32,
        )
        e_scaler = SafeStandardScaler().fit(raw_ea)
        tr_sup_tup, va_sup_tup = _extract_sup_tensors(g_tr_sup, g_va_sup, norm_params, x_scaler, e_scaler)

        for m_seed in model_seeds:
            set_model_seed(m_seed)
            gae = EdgeGAEScorer(seed=m_seed, epochs=epochs).fit(tr, va)
            assert gae.net is not None
            opt_net = _train_adsl_opt(tr_sup_tup, y_tr_sup, va_sup_tup, y_va_sup, seed=m_seed, epochs=epochs)

            unified = ADSLUnifiedModel(
                node_feature_dim=NODE_FEATURE_DIM,
                edge_feature_dim=EDGE_FEATURE_DIM,
                nov_hidden_dim=gae.hidden_dim,
                nov_latent_dim=gae.latent_dim,
            )
            unified.supervised_head.load_state_dict(opt_net.state_dict())
            unified.novelty_head.load_state_dict(gae.net.state_dict())
            unified.freeze_novelty_branch()
            unified.eval()

            # Single forward pass per graph
            sc_va = _score_unified(unified, va, gae._comp_stats)
            sc_k = _score_unified(unified, te_k, gae._comp_stats)
            sc_h = _score_unified(unified, te_h, gae._comp_stats)
            sc_m = _score_unified(unified, te_m, gae._comp_stats)

            m_va = va.active_mask
            sup_mu, sup_sd = float(sc_va["sup"][m_va].mean()), max(1e-6, float(sc_va["sup"][m_va].std()))
            nov_mu, nov_sd = float(sc_va["nov"][m_va].mean()), max(1e-6, float(sc_va["nov"][m_va].std()))

            def _fuse(sc: Dict[str, np.ndarray]) -> np.ndarray:
                return FUSION_WEIGHT_SUP * ((sc["sup"] - sup_mu) / sup_sd) + FUSION_WEIGHT_NOV * ((sc["nov"] - nov_mu) / nov_sd)

            variants = {
                "ADSL_OPT (Sup Branch)": (sc_va["sup"], sc_k["sup"], sc_h["sup"], sc_m["sup"]),
                "EdgeGAE (Nov Branch)": (sc_va["nov"], sc_k["nov"], sc_h["nov"], sc_m["nov"]),
                "ADSLUnifiedModel (Combined)": (_fuse(sc_va), _fuse(sc_k), _fuse(sc_h), _fuse(sc_m)),
            }
            for vname, (sv, sk, sh, sm) in variants.items():
                thrs = select_val_thresholds(sv, m_va, fpr_targets=(0.01, 0.05))
                runs[vname].append({
                    "data_seed": d_seed,
                    "model_seed": m_seed,
                    "test_known": evaluate_node_scores(sk, te_k.id_to_idx, rows_k, thrs),
                    "test_heldout": evaluate_node_scores(sh, te_h.id_to_idx, rows_h, thrs),
                    "test_mixed": evaluate_node_scores(sm, te_m.id_to_idx, rows_m, thrs),
                })

        print(f"[unified_bench] seed={d_seed} done in {time.time() - t_ds:.1f}s", flush=True)

    summary = {}
    for m in MODELS:
        mr = runs[m]
        summary[m] = {
            "n_runs": len(mr),
            "test_known": aggregate_runs([r["test_known"] for r in mr], METRICS),
            "test_heldout": aggregate_runs([r["test_heldout"] for r in mr], METRICS),
            "test_mixed": aggregate_runs([r["test_mixed"] for r in mr], METRICS),
            "heldout_per_topology_recall@fpr_5": aggregate_runs(
                [r["test_heldout"]["per_topology_recall@fpr_5"] for r in mr],
                sorted(mr[0]["test_heldout"]["per_topology_recall@fpr_5"].keys()),
            ),
        }

    # Paired 5-seed significance tests: ADSLUnifiedModel vs ADSL_OPT
    paired = {}
    for sp in ("test_known", "test_heldout", "test_mixed"):
        for k in ("roc_auc", "pr_auc", "recall@fpr_5"):
            a5 = np.array([np.mean([r[sp][k] for r in runs["ADSLUnifiedModel (Combined)"] if r["data_seed"] == d]) for d in data_seeds])
            b5 = np.array([np.mean([r[sp][k] for r in runs["ADSL_OPT (Sup Branch)"] if r["data_seed"] == d]) for d in data_seeds])
            _, p5 = stats.ttest_rel(a5, b5)
            paired[f"{sp}:{k}"] = {"delta": round(float((a5 - b5).mean()), 4), "p_5seed": round(float(p5), 5)}

    return {
        "meta": {
            "command": "python -m adsl_opt.benchmark_unified " + " ".join(sys.argv[1:]),
            "data_seeds": data_seeds,
            "model_seeds": model_seeds,
            "epochs": epochs,
            "fusion_weights": {"supervised": FUSION_WEIGHT_SUP, "novelty": FUSION_WEIGHT_NOV},
            "total_seconds": round(time.time() - t0, 2),
        },
        "summary": summary,
        "paired_vs_opt_5seed": paired,
        "runs": runs,
    }


def render_md(payload: Dict[str, Any]) -> str:
    s = payload["summary"]
    L = [
        "# ADSLUnifiedModel Benchmark Results (5 Data Seeds × 3 Model Seeds = 15 Runs)",
        "",
        f"Single-checkpoint dual-branch model (`BiDirGatedEdgeGATv2` + normal-only `EdgeGAE`, "
        f"weights `0.55 / 0.45`, thresholds calibrated strictly on normal-only `val` at 5% FPR). "
        f"Runtime: `{payload['meta']['total_seconds']} s` on CPU.",
        "",
        "## Overall Comparison (Known, Held-Out Unseen, and Mixed Topologies @ 5% Val-FPR)",
        "",
    ]
    rows = []
    for m in MODELS:
        tk, th, tm = s[m]["test_known"], s[m]["test_heldout"], s[m]["test_mixed"]
        rows.append([
            f"**{m}**" if "Unified" in m else m,
            fmt_ms(tk, "roc_auc"), fmt_ms(tk, "recall@fpr_5"),
            fmt_ms(th, "roc_auc"), fmt_ms(th, "recall@fpr_5"), fmt_ms(th, "precision@fpr_5"),
            fmt_ms(tm, "roc_auc"), fmt_ms(tm, "recall@fpr_5"), fmt_ms(th, "actual_fpr@fpr_5"),
        ])
    L.append(md_table(
        ["Model", "Known ROC-AUC", "Known Rec@5%", "Held-Out ROC-AUC", "Held-Out Rec@5%", "Held-Out Prec@5%", "Mixed ROC-AUC", "Mixed Rec@5%", "Innocent FPR@5%"],
        rows,
    ))
    L += ["", "## Held-Out Per-Topology Recall @ 5% Val-FPR", ""]
    topos = sorted(s[MODELS[0]]["heldout_per_topology_recall@fpr_5"].keys())
    L.append(md_table(
        ["Model"] + topos,
        [[m] + [fmt_ms(s[m]["heldout_per_topology_recall@fpr_5"], t) for t in topos] for m in MODELS],
    ))
    L += ["", "## Paired 5-Seed Significance (`ADSLUnifiedModel` vs. `ADSL_OPT`)", ""]
    L.append(md_table(
        ["Split : Metric", "Mean Gain (Unified − OPT)", "Paired 5-Seed p-value"],
        [[k, f"{v['delta']:+.4f}", f"{v['p_5seed']:.5f}"] for k, v in payload["paired_vs_opt_5seed"].items()],
    ))
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[42, 123, 456])
    ap.add_argument("--epochs", type=int, default=75)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = run_benchmark(args.data_seeds, args.model_seeds, args.epochs)
    (OUT_DIR / "unified_model_benchmark.json").write_text(json.dumps(payload, indent=2, default=str))
    md = render_md(payload)
    (OUT_DIR / "unified_model_benchmark.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
