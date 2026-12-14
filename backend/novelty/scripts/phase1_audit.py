"""
Phase 1 audit for the novelty-detection datasets.

Reproduce (from backend/):
    python -m novelty.scripts.phase1_audit --data-seeds 101 202 303 404 505

What it reports (all computed, nothing hard-coded):
  A. dataset sizes, evaluation cohorts, positives, prevalence, injected-instance counts
  B. normal-only guarantee re-checked on the built graphs
  C. RULE VISIBILITY: how the existing rule labeller (gnn_detection.labels.generate_labels)
     treats the injected mule accounts of every topology (known and held-out), and the
     innocent lookalikes. This tests the "held-out" claim empirically.
  D. FEATURE AUDIT: the 22 node features on the training graph (mean/std/zero-fraction,
     constant or not) and the standardised mean difference of each feature between
     injected positives and normal accounts (evaluation use of labels only).

Mule labels are used here for AUDITING only; nothing is trained in Phase 1.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import numpy as np  # noqa: E402

from gnn_detection.config import NODE_FEATURE_NAMES, EDGE_FEATURE_NAMES  # noqa: E402
from gnn_detection.graph_features import (  # noqa: E402
    build_pyg_tensors_from_graph,
    compute_training_norm_params,
)
from gnn_detection.labels import generate_labels  # noqa: E402

from novelty.dataset_gen import DatasetConfig, build_dataset  # noqa: E402
from novelty.world import BackgroundConfig  # noqa: E402

LABEL_DEFINING_13 = [
    "total_tx_count", "sent_count", "received_count", "unique_sender_count",
    "unique_recipient_count", "fan_in_score", "fan_out_score", "short_dwell_count",
    "amount_split_flag", "degree_centrality", "in_degree", "out_degree", "has_cycle",
]
LABEL_NAMES = {0: "NORMAL", 1: "SUSPICIOUS", 2: "MULE"}
ARTIFACT_DIR = Path(BACKEND_DIR) / "novelty" / "artifacts" / "phase1"


def md_table(headers: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def mean_std(vals: List[float]) -> str:
    a = np.array(vals, dtype=float)
    if len(a) == 0:
        return "n/a"
    if len(a) == 1:
        return f"{a[0]:.3f}"
    return f"{a.mean():.3f} ± {a.std(ddof=1):.3f}"


def git_info() -> Dict[str, str]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=BACKEND_DIR, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return "n/a"
    return {"commit": run("rev-parse", "HEAD"), "dirty_files": str(len(run("status", "--porcelain").splitlines()))}


def env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(), "numpy": np.__version__,
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    try:
        import sklearn
        info["sklearn"] = sklearn.__version__
    except Exception:
        pass
    try:
        import torch_geometric
        info["torch_geometric"] = torch_geometric.__version__
    except Exception:
        pass
    return info


def audit_seed(seed: int, cfg: DatasetConfig, save_graphs: bool) -> Dict[str, Any]:
    t0 = time.time()
    ds = build_dataset(seed, cfg)
    build_s = time.time() - t0
    ds.save(ARTIFACT_DIR / f"seed_{seed}", save_graphs=save_graphs)
    res: Dict[str, Any] = {"seed": seed, "build_seconds": round(build_s, 2), "manifest": ds.manifest}

    # ── A. sizes / positives ────────────────────────────────────────────────
    sizes = {}
    for g in ("test_known", "test_heldout", "test_mixed"):
        rows = ds.eval_rows(g)
        pos = [r for r in rows if r["y"] == 1]
        by_topo = Counter(r["topology"] for r in pos)
        sizes[g] = {
            "cohort": len(rows), "positives": len(pos),
            "prevalence": round(len(pos) / max(1, len(rows)), 4),
            "lookalike_in_cohort": sum(1 for r in rows if r["is_lookalike"]),
            "positives_by_topology": dict(by_topo),
        }
    res["sizes"] = sizes

    # ── B. normal-only re-check on the built graphs ─────────────────────────
    chk = {}
    for name in ("train", "val"):
        ids = [rec["transaction_id"] for _, _, d in ds.graphs[name].edges(data=True) for rec in d["tx_records"]]
        chk[name] = {"transactions": len(ids), "non_normal_ids": sum(1 for i in ids if not i.startswith("N"))}
    res["normal_only"] = chk

    # ── C. rule visibility (existing rule labeller) ─────────────────────────
    g_mixed = ds.graphs["test_mixed"]
    lab_mixed = generate_labels(g_mixed)
    vis: Dict[str, Counter] = defaultdict(Counter)
    for r in ds.eval_rows("test_mixed"):
        lab = lab_mixed.get(r["account_id"], 0)
        if r["y"] == 1:
            key = f"{r['family']}:{r['topology']}"
        elif r["is_lookalike"]:
            key = f"NEG lookalike:{r['lookalike_kind']}"
        else:
            key = "NEG ordinary normal"
        vis[key][LABEL_NAMES[lab]] += 1
    res["rule_visibility_test_mixed"] = {k: dict(v) for k, v in vis.items()}

    lab_train = generate_labels(ds.graphs["train"])
    tr = Counter(LABEL_NAMES[v] for v in lab_train.values())
    tr_look: Dict[str, Counter] = defaultdict(Counter)
    for r in ds.truth:
        if r["family"] == "lookalike":
            tr_look[r["topology"]][LABEL_NAMES[lab_train.get(r["account_id"], 0)]] += 1
    res["rule_labels_on_normal_only_train_graph"] = {
        "all_nodes": dict(tr), "lookalike_hubs": {k: dict(v) for k, v in tr_look.items()},
    }

    # ── D. feature audit ────────────────────────────────────────────────────
    norm = compute_training_norm_params(ds.graphs["train"])
    t_tr = build_pyg_tensors_from_graph(ds.graphs["train"], norm_params=norm, canonical_order=True)
    x_tr = np.array(t_tr["x"], dtype=float)
    e_tr = np.array(t_tr["edge_attr"], dtype=float)
    t_mx = build_pyg_tensors_from_graph(g_mixed, norm_params=norm, canonical_order=True)
    x_mx = np.array(t_mx["x"], dtype=float)
    # node_mapping is idx -> account; invert it
    acc_to_idx = {acc: i for i, acc in t_mx["node_mapping"].items()}
    rows = ds.eval_rows("test_mixed")
    neg = [acc_to_idx[r["account_id"]] for r in rows if r["y"] == 0 and not r["is_lookalike"]]
    smd: Dict[str, List[float]] = {}
    for fam in ("known", "heldout"):
        pos = [acc_to_idx[r["account_id"]] for r in rows if r["y"] == 1 and r["family"] == fam]
        s = []
        for j in range(x_mx.shape[1]):
            sd = x_mx[neg, j].std()
            s.append(float((x_mx[pos, j].mean() - x_mx[neg, j].mean()) / sd) if sd > 1e-9 and pos else 0.0)
        smd[fam] = s
    res["features"] = {
        "node": {
            name: {
                "train_mean": float(x_tr[:, j].mean()), "train_std": float(x_tr[:, j].std()),
                "train_zero_frac": float((x_tr[:, j] == 0).mean()),
                "constant": bool(x_tr[:, j].std() < 1e-9),
                "smd_known": smd["known"][j], "smd_heldout": smd["heldout"][j],
            }
            for j, name in enumerate(NODE_FEATURE_NAMES)
        },
        "edge": {
            name: {"train_mean": float(e_tr[:, j].mean()), "train_std": float(e_tr[:, j].std()),
                   "train_zero_frac": float((e_tr[:, j] == 0).mean()), "constant": bool(e_tr[:, j].std() < 1e-9)}
            for j, name in enumerate(EDGE_FEATURE_NAMES)
        },
        "train_graph": {"nodes": int(x_tr.shape[0]), "edges": int(e_tr.shape[0])},
    }
    res["total_seconds"] = round(time.time() - t0, 2)
    return res


def render_markdown(results: List[Dict[str, Any]], meta: Dict[str, Any]) -> str:
    L: List[str] = ["# Phase 1 audit: novelty-detection datasets", ""]
    L += ["## Run metadata", "", "```json", json.dumps(meta, indent=2), "```", ""]

    # A
    L += ["## A. Dataset sizes (per seed)", ""]
    hdr = ["seed", "graph", "nodes", "edges", "transactions", "known tx", "held-out tx", "cohort", "positives", "prevalence"]
    rows = []
    for r in results:
        for g, m in r["manifest"]["graphs"].items():
            s = r["sizes"].get(g)
            rows.append([r["seed"], g, m["nodes"], m["edges"], m["transactions"], m["injected_known_tx"],
                         m["injected_heldout_tx"], s["cohort"] if s else "-", s["positives"] if s else "-",
                         s["prevalence"] if s else "-"])
    L += [md_table(hdr, rows), ""]

    L += ["### Injected instances placed / skipped (per seed)", ""]
    rows = []
    for r in results:
        hi = r["manifest"]["heldout_injection"]
        ki = r["manifest"]["known_injection"]
        rows.append([r["seed"],
                     ", ".join(f"{k}:{v}/{hi['skipped'][k]}" for k, v in hi["placed"].items()),
                     ", ".join(f"{k}:{v}/{ki['skipped'][k]}" for k, v in ki["placed"].items())])
    L += [md_table(["seed", "held-out placed/skipped", "known placed/skipped"], rows), ""]

    L += ["### Steps falling after the test cutoff (truncated), per seed", ""]
    rows = []
    for r in results:
        for k, v in r["manifest"]["truncation_at_test_cutoff"].items():
            if v["steps_after_cutoff"]:
                rows.append([r["seed"], k, v["steps"], v["steps_after_cutoff"]])
    L += [md_table(["seed", "topology", "steps", "after cutoff"], rows) if rows else "None.", ""]

    # B
    L += ["## B. Normal-only guarantee (re-checked on built graphs)", ""]
    rows = [[r["seed"], r["normal_only"]["train"]["transactions"], r["normal_only"]["train"]["non_normal_ids"],
             r["normal_only"]["val"]["transactions"], r["normal_only"]["val"]["non_normal_ids"]] for r in results]
    L += [md_table(["seed", "train tx", "train non-normal", "val tx", "val non-normal"], rows), ""]

    # C
    L += ["## C. Rule visibility: what `labels.py` says about each topology (test_mixed graph)", "",
          "Share of ground-truth accounts that the existing rules label NORMAL / SUSPICIOUS / MULE. "
          "Per-seed rates are averaged (mean ± sample std over seeds); `n` is the pooled account count.", ""]
    keys = sorted({k for r in results for k in r["rule_visibility_test_mixed"]})
    rows = []
    for k in keys:
        n_tot = 0
        rate_norm, rate_susp, rate_mule, rate_flag = [], [], [], []
        for r in results:
            c = r["rule_visibility_test_mixed"].get(k)
            if not c:
                continue
            n = sum(c.values())
            n_tot += n
            rate_norm.append(c.get("NORMAL", 0) / n)
            rate_susp.append(c.get("SUSPICIOUS", 0) / n)
            rate_mule.append(c.get("MULE", 0) / n)
            rate_flag.append((c.get("SUSPICIOUS", 0) + c.get("MULE", 0)) / n)
        rows.append([k, n_tot, mean_std(rate_norm), mean_std(rate_susp), mean_std(rate_mule), mean_std(rate_flag)])
    L += [md_table(["group", "n", "NORMAL", "SUSPICIOUS", "MULE", "flagged (SUSP+MULE)"], rows), ""]

    L += ["### Rule labels on the normal-only TRAIN graph (every node is normal by construction)", ""]
    rows = []
    for r in results:
        d = r["rule_labels_on_normal_only_train_graph"]
        rows.append([r["seed"], d["all_nodes"].get("NORMAL", 0), d["all_nodes"].get("SUSPICIOUS", 0),
                     d["all_nodes"].get("MULE", 0),
                     "; ".join(f"{k.replace('LOOKALIKE_', '')}={v}" for k, v in d["lookalike_hubs"].items())])
    L += [md_table(["seed", "NORMAL", "SUSPICIOUS", "MULE", "lookalike hubs (label counts)"], rows), ""]

    # D
    L += ["## D. Node feature audit (training graph; mean over seeds)", "",
          "`SMD` = (mean of injected positives − mean of ordinary normal accounts) / std of normal accounts, "
          "on the test_mixed graph with training-fitted normalisation. Labels are used for auditing only.", ""]
    rows = []
    for name in NODE_FEATURE_NAMES:
        f = [r["features"]["node"][name] for r in results]
        rows.append([
            name, "yes" if name in LABEL_DEFINING_13 else "",
            f"{np.mean([x['train_mean'] for x in f]):.4f}", f"{np.mean([x['train_std'] for x in f]):.4f}",
            f"{np.mean([x['train_zero_frac'] for x in f]):.2f}",
            "CONSTANT" if all(x["constant"] for x in f) else "",
            f"{np.mean([x['smd_known'] for x in f]):+.2f}", f"{np.mean([x['smd_heldout'] for x in f]):+.2f}",
        ])
    L += [md_table(["feature", "label-defining (13)", "train mean", "train std", "zero frac", "constant?",
                    "SMD known", "SMD held-out"], rows), ""]

    L += ["### Edge features (training graph; mean over seeds)", ""]
    rows = []
    for name in EDGE_FEATURE_NAMES:
        f = [r["features"]["edge"][name] for r in results]
        rows.append([name, f"{np.mean([x['train_mean'] for x in f]):.4f}", f"{np.mean([x['train_std'] for x in f]):.4f}",
                     f"{np.mean([x['train_zero_frac'] for x in f]):.2f}",
                     "CONSTANT" if all(x["constant"] for x in f) else ""])
    L += [md_table(["feature", "mean", "std", "zero frac", "constant?"], rows), ""]

    L += ["### Timings (seconds)", ""]
    rows = [[r["seed"], r["build_seconds"], r["total_seconds"]] for r in results]
    L += [md_table(["seed", "dataset build", "build + audit"], rows), ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    ap.add_argument("--n-per-bank", type=int, default=600)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplier on background traffic rates")
    ap.add_argument("--save-graphs", action="store_true", help="also pickle the graphs (git-ignored)")
    args = ap.parse_args()

    cfg = DatasetConfig(n_per_bank=args.n_per_bank, background=BackgroundConfig(scale=args.scale))
    meta = {
        "command": "python -m novelty.scripts.phase1_audit " + " ".join(sys.argv[1:]),
        "data_seeds": args.data_seeds, "n_per_bank": args.n_per_bank, "scale": args.scale,
        "git": git_info(), "environment": env_info(),
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for s in args.data_seeds:
        print(f"[phase1_audit] seed {s} ...", flush=True)
        results.append(audit_seed(s, cfg, args.save_graphs))
        print(f"[phase1_audit] seed {s} done in {results[-1]['total_seconds']}s", flush=True)

    (ARTIFACT_DIR / "audit_report.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2, default=str))
    md = render_markdown(results, meta)
    (ARTIFACT_DIR / "audit_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
