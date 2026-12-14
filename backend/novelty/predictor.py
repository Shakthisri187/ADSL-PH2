"""
Production Slow-Path Novelty Predictor (`GLOBAL_NOVELTY_PREDICTOR`).

Runs EdgeGAE (trained strictly on normal-only traffic) over the recent transaction
graph WITHOUT being gated behind the `combined_risk_score >= 31` threshold.

Provides:
  - score_account(account_id, graph=None): real-time novelty score (0-100),
    is_anomalous flag, top contributing features (by actual per-feature
    reconstruction error), and human-readable reasons tied to those features.
  - export_normal_only_checkpoint(seed=101): trains EdgeGAE on normal-only data
    and saves `backend/models/novelty_edge_gae.pt` + metadata JSON.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from gnn_detection.config import EDGE_FEATURE_DIM, NODE_FEATURE_DIM, NODE_FEATURE_NAMES
from gnn_detection.graph_features import (
    build_pyg_tensors_from_graph,
    compute_training_norm_params,
)

from .features import GraphTensors, SafeStandardScaler, build_feature_bundle
from .models import EdgeGAEScorer, _EdgeGAENet

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
NOVELTY_MODEL_PATH = os.path.join(MODELS_DIR, "novelty_edge_gae.pt")
NOVELTY_META_PATH = os.path.join(MODELS_DIR, "novelty_edge_gae_metadata.json")
NOVELTY_MODEL_VERSION = "v1.0.0-edge-gae"

FEATURE_HUMAN_LABELS = {
    "behavioural_risk_score": "Account behavioural risk deviation",
    "avg_tx_amount": "Unusual average transfer amount",
    "total_tx_count": "Atypical total transaction count",
    "sent_count": "Unusual outbound transfer volume",
    "received_count": "Unusual inbound transfer volume",
    "unique_sender_count": "Unusual number of distinct senders (fan-in)",
    "unique_recipient_count": "Unusual number of distinct recipients (fan-out)",
    "fan_in_score": "Elevated fan-in concentration",
    "fan_out_score": "Elevated fan-out dispersion",
    "short_dwell_count": "Rapid pass-through forwarding (short dwell <= 120s)",
    "amount_split_flag": "Inflow-to-multi-outflow amount splitting pattern",
    "cross_bank_tx_count": "Elevated cross-bank transfer ratio",
    "is_monitored": "Account monitoring state shift",
    "degree_centrality": "Abnormal graph degree centrality",
    "in_degree": "Abnormal incoming counterparty degree",
    "out_degree": "Abnormal outgoing counterparty degree",
    "pagerank_score": "Unusual network PageRank centrality",
    "risk_propagation_score": "Elevated upstream risk propagation",
    "bank_sbi": "Cross-bank SBI routing profile",
    "bank_axis": "Cross-bank AXIS routing profile",
    "bank_iob": "Cross-bank IOB routing profile",
    "has_cycle": "Participation in circular fund flow",
}


def export_normal_only_checkpoint(data_seed: int = 101, model_seed: int = 42, epochs: int = 80) -> Dict[str, Any]:
    """
    Trains EdgeGAE STRICTLY on normal-only `train` (0-55%), calibrates 5%/1% FPR
    thresholds on normal-only `val` (0-70%), and saves checkpoint + metadata to
    `backend/models/novelty_edge_gae.{pt,json}`.
    """
    from .dataset_gen import DatasetConfig, build_dataset
    from .evaluation import select_val_thresholds

    os.makedirs(MODELS_DIR, exist_ok=True)
    ds = build_dataset(data_seed, DatasetConfig())
    bundle = build_feature_bundle(ds, "full22")
    tr, va = bundle["train"], bundle["val"]

    scorer = EdgeGAEScorer(seed=model_seed, epochs=epochs).fit(tr, va)
    va_scores = scorer.score_nodes(va)
    thrs = select_val_thresholds(va_scores, va.active_mask, fpr_targets=(0.01, 0.05))

    # Reconstruct training scalers to persist for inference
    norm_params = compute_training_norm_params(ds.graphs["train"])
    x_scaler = SafeStandardScaler().fit(tr.x_raw[tr.active_mask])
    raw_ea = np.array(
        build_pyg_tensors_from_graph(ds.graphs["train"], norm_params=norm_params, canonical_order=True)["edge_attr"],
        dtype=np.float32,
    )
    e_scaler = SafeStandardScaler().fit(raw_ea)

    assert scorer.net is not None
    torch.save(scorer.net.state_dict(), NOVELTY_MODEL_PATH)

    va_act = va_scores[va.active_mask]
    meta = {
        "model_version": NOVELTY_MODEL_VERSION,
        "architecture": "EdgeGAE (2-layer edge-aware GATv2Conv)",
        "trained_on": "normal_only_56d_synthetic",
        "data_seed": data_seed,
        "model_seed": model_seed,
        "node_feature_dim": NODE_FEATURE_DIM,
        "edge_feature_dim": EDGE_FEATURE_DIM,
        "hidden_dim": scorer.hidden_dim,
        "latent_dim": scorer.latent_dim,
        "norm_params": norm_params,
        "x_mean": x_scaler.mean_.tolist(),
        "x_std": x_scaler.std_.tolist(),
        "e_mean": e_scaler.mean_.tolist(),
        "e_std": e_scaler.std_.tolist(),
        "comp_stats": scorer._comp_stats,
        "val_threshold_5pct": float(thrs["fpr_5"]),
        "val_threshold_1pct": float(thrs["fpr_1"]),
        "val_score_median": float(np.median(va_act)),
    }
    with open(NOVELTY_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


class NoveltyPredictor:
    """Thread-safe singleton for slow-path unsupervised EdgeGAE scoring."""

    def __init__(self, model_path: str = NOVELTY_MODEL_PATH, meta_path: str = NOVELTY_META_PATH):
        self._lock = threading.RLock()
        self._model_path = model_path
        self._meta_path = meta_path
        self._net: Optional[_EdgeGAENet] = None
        self._meta: Dict[str, Any] = {}
        self._loaded = False
        self._try_load()

    def _try_load(self) -> None:
        with self._lock:
            if not (os.path.exists(self._model_path) and os.path.exists(self._meta_path)):
                self._loaded = False
                return
            try:
                with open(self._meta_path, "r", encoding="utf-8") as f:
                    self._meta = json.load(f)
                net = _EdgeGAENet(
                    in_dim=int(self._meta["node_feature_dim"]),
                    edge_dim=int(self._meta["edge_feature_dim"]),
                    hidden_dim=int(self._meta.get("hidden_dim", 32)),
                    latent_dim=int(self._meta.get("latent_dim", 16)),
                )
                state = torch.load(self._model_path, map_location="cpu", weights_only=True)
                net.load_state_dict(state)
                net.eval()
                self._net = net
                self._loaded = True
            except Exception as exc:
                print(f"[NoveltyPredictor] Failed to load checkpoint: {exc}")
                self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _raw_to_score_100(self, raw: float) -> float:
        med = float(self._meta.get("val_score_median", 0.0))
        t5 = float(self._meta.get("val_threshold_5pct", 1.5))
        t1 = float(self._meta.get("val_threshold_1pct", 3.0))
        if raw <= med:
            return round(max(0.0, 25.0 * (1.0 / (1.0 + np.exp(-(raw - med))))), 2)
        if raw <= t5:
            frac = (raw - med) / max(1e-6, t5 - med)
            return round(25.0 + 35.0 * frac, 2)  # 25 -> 60 at 5% FPR threshold
        if raw <= t1:
            frac = (raw - t5) / max(1e-6, t1 - t5)
            return round(60.0 + 25.0 * frac, 2)  # 60 -> 85 at 1% FPR threshold
        extra = min(15.0, 15.0 * (raw - t1) / max(1e-6, abs(t1 - t5)))
        return round(min(100.0, 85.0 + extra), 2)

    @torch.no_grad()
    def score_account(
        self,
        account_id: str,
        graph: Optional[Any] = None,
        trigger_tx_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Scores an account on the live/provided NetworkX graph with feature-level explanations."""
        with self._lock:
            if not self._loaded:
                self._try_load()
            bank = account_id.split("-")[0].upper() if "-" in account_id else "SBI"
            if not self._loaded or self._net is None:
                return {
                    "account_id": account_id,
                    "bank": bank,
                    "novelty_score": 0.0,
                    "raw_anomaly_score": 0.0,
                    "risk_level": "LOW",
                    "is_anomalous": False,
                    "model_loaded": False,
                    "model_version": NOVELTY_MODEL_VERSION,
                    "top_contributing_features": [],
                    "reasons": ["Novelty model checkpoint not loaded."],
                    "trigger_transaction_id": trigger_tx_id,
                }

            if graph is None:
                from network_monitoring.graph_engine import GLOBAL_NETWORK_GRAPH
                sub = GLOBAL_NETWORK_GRAPH.get_connected_subgraph(account_id, depth=2)
                g = sub if sub.number_of_nodes() > 0 else GLOBAL_NETWORK_GRAPH.graph
            else:
                g = graph

            if not g.has_node(account_id):
                return {
                    "account_id": account_id,
                    "bank": bank,
                    "novelty_score": 0.0,
                    "raw_anomaly_score": 0.0,
                    "risk_level": "LOW",
                    "is_anomalous": False,
                    "model_loaded": True,
                    "model_version": NOVELTY_MODEL_VERSION,
                    "top_contributing_features": [],
                    "reasons": ["Account not yet present in recent transaction graph."],
                    "trigger_transaction_id": trigger_tx_id,
                }

            norm_params = self._meta["norm_params"]
            t = build_pyg_tensors_from_graph(g, norm_params=norm_params, canonical_order=True)
            node_ids = [t["node_mapping"][i] for i in range(t["num_nodes"])]
            idx = node_ids.index(account_id)

            x_raw = np.array(t["x"], dtype=np.float32)
            x_mean = np.array(self._meta["x_mean"], dtype=np.float32)
            x_std = np.array(self._meta["x_std"], dtype=np.float32)
            x_scaled = np.clip((x_raw - x_mean) / x_std, -10.0, 10.0)

            ei = np.array(t["edge_index"], dtype=np.int64)
            ea_raw = np.array(t["edge_attr"], dtype=np.float32)
            if ea_raw.ndim == 1 or len(ea_raw) == 0:
                ea_scaled = np.zeros((0, EDGE_FEATURE_DIM), dtype=np.float32)
            else:
                e_mean = np.array(self._meta["e_mean"], dtype=np.float32)
                e_std = np.array(self._meta["e_std"], dtype=np.float32)
                ea_scaled = np.clip((ea_raw - e_mean) / e_std, -10.0, 10.0)

            xt = torch.tensor(x_scaled, dtype=torch.float32)
            eit = torch.tensor(ei, dtype=torch.long)
            eat = torch.tensor(ea_scaled, dtype=torch.float32)

            z = self._net.encode(xt, eit, eat)
            x_hat = self._net.decode_nodes(z)
            feat_sq_err = ((x_hat[idx] - xt[idx]) ** 2).cpu().numpy()
            node_err = float(feat_sq_err.mean())

            inc_err = 0.0
            if eit.size(1) > 0:
                e_hat, pos_logits = self._net.decode_edges(z, eit)
                edge_attr_err = ((e_hat - eat) ** 2).mean(dim=1).cpu().numpy()
                link_err = (1.0 - torch.sigmoid(pos_logits)).cpu().numpy()
                edge_tot = edge_attr_err + link_err
                inc_mask = (ei[0] == idx) | (ei[1] == idx)
                if np.any(inc_mask):
                    inc_err = float(edge_tot[inc_mask].mean())

            nm, ns = self._meta["comp_stats"]["node"]
            im, is_ = self._meta["comp_stats"]["inc"]
            raw_score = 0.5 * ((node_err - nm) / ns) + 0.5 * ((inc_err - im) / is_)
            score_100 = self._raw_to_score_100(raw_score)
            t5 = float(self._meta.get("val_threshold_5pct", 1.5))
            is_anom = bool(raw_score > t5)
            risk_level = "HIGH" if score_100 >= 60.0 else ("MEDIUM" if score_100 >= 35.0 else "LOW")

            # Top 5 contributing features by actual per-feature squared reconstruction error
            top_idx = np.argsort(-feat_sq_err)[:5]
            top_feats: List[Dict[str, Any]] = []
            reasons: List[str] = []
            for j in top_idx:
                fname = NODE_FEATURE_NAMES[int(j)]
                err_val = float(feat_sq_err[int(j)])
                if err_val < 0.05:
                    continue
                top_feats.append({
                    "feature": fname,
                    "label": FEATURE_HUMAN_LABELS.get(fname, fname),
                    "reconstruction_error": round(err_val, 4),
                    "raw_value": round(float(x_raw[idx, int(j)]), 4),
                })
                reasons.append(
                    f"{FEATURE_HUMAN_LABELS.get(fname, fname)} (feature={fname}, recon_err={err_val:.2f})"
                )
            if inc_err > im + is_:
                reasons.insert(
                    0,
                    f"Incident transfer-edge anomaly: edge/link reconstruction error {inc_err:.2f} exceeds normal baseline ({im:.2f}).",
                )
            if not reasons:
                reasons = ["Graph & feature profile aligns with normal behavioural baseline."]

            return {
                "account_id": account_id,
                "bank": g.nodes[account_id].get("bank", bank),
                "novelty_score": score_100,
                "raw_anomaly_score": round(float(raw_score), 4),
                "risk_level": risk_level,
                "is_anomalous": is_anom,
                "model_loaded": True,
                "model_version": NOVELTY_MODEL_VERSION,
                "top_contributing_features": top_feats,
                "reasons": reasons[:5],
                "trigger_transaction_id": trigger_tx_id,
            }


GLOBAL_NOVELTY_PREDICTOR = NoveltyPredictor()
