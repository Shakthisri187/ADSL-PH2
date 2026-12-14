"""
Unified Production Predictor (`GLOBAL_UNIFIED_PREDICTOR`) & Checkpoint Exporter
for `ADSLUnifiedModel` (ADSL OPT + EdgeGAE combined in one model & checkpoint).

Saves / loads a SINGLE checkpoint:
  - `backend/models/adsl_unified_opt.pt`
  - `backend/models/adsl_unified_opt_metadata.json`

Training discipline
-------------------
  1. `novelty_head` (EdgeGAE) is trained STRICTLY on normal-only `train` (0-55%)
     and early-stopped on normal-only `val` (0-70%), then FROZEN.
  2. `supervised_head` (BiDirGatedEdgeGATv2) is trained on `train_sup` (normal +
     known templates) and early-stopped on `val_sup`. Held-out topologies are
     never touched.
  3. Fusion calibration stats and 5% / 1% FPR thresholds are fitted strictly on
     normal-only `val` active accounts.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from gnn_detection.config import EDGE_FEATURE_DIM, NODE_FEATURE_DIM, NODE_FEATURE_NAMES
from gnn_detection.graph_features import (
    build_pyg_tensors_from_graph,
    compute_training_norm_params,
)
from novelty.features import SafeStandardScaler, build_feature_bundle
from novelty.models import EdgeGAEScorer, set_model_seed
from novelty.predictor import FEATURE_HUMAN_LABELS

from .unified_model import ADSLUnifiedModel

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
UNIFIED_MODEL_PATH = os.path.join(MODELS_DIR, "adsl_unified_opt.pt")
UNIFIED_META_PATH = os.path.join(MODELS_DIR, "adsl_unified_opt_metadata.json")
UNIFIED_MODEL_VERSION = "v1.0.0-adsl-unified-opt"

FUSION_WEIGHT_SUP = 0.55
FUSION_WEIGHT_NOV = 0.45


def export_unified_checkpoint(
    data_seed: int = 101,
    model_seed: int = 42,
    epochs: int = 75,
) -> Dict[str, Any]:
    """
    Trains both branches of ADSLUnifiedModel cleanly (normal-only EdgeGAE +
    known-pattern BiDirGatedEdgeGATv2), calibrates fusion thresholds on normal-only
    validation data, and writes ONE unified checkpoint + metadata file.
    """
    from novelty.dataset_gen import DatasetConfig, build_dataset
    from novelty.scripts.phase3_fusion import (
        _build_supervised_train_val,
        _extract_sup_tensors,
        _train_adsl_opt,
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    set_model_seed(model_seed)

    ds = build_dataset(data_seed, DatasetConfig())
    bundle = build_feature_bundle(ds, "full22")
    tr, va = bundle["train"], bundle["val"]

    # 1. Train normal-only EdgeGAE branch
    gae = EdgeGAEScorer(seed=model_seed, epochs=epochs).fit(tr, va)
    assert gae.net is not None

    # 2. Train supervised ADSL OPT branch on normal + known patterns (zero held-out)
    g_tr_sup, y_tr_sup, g_va_sup, y_va_sup = _build_supervised_train_val(ds, data_seed)
    norm_params = compute_training_norm_params(ds.graphs["train"])
    x_scaler = SafeStandardScaler().fit(tr.x_raw[tr.active_mask])
    raw_ea = np.array(
        build_pyg_tensors_from_graph(ds.graphs["train"], norm_params=norm_params, canonical_order=True)["edge_attr"],
        dtype=np.float32,
    )
    e_scaler = SafeStandardScaler().fit(raw_ea)
    tr_sup_tup, va_sup_tup = _extract_sup_tensors(g_tr_sup, g_va_sup, norm_params, x_scaler, e_scaler)
    opt_net = _train_adsl_opt(tr_sup_tup, y_tr_sup, va_sup_tup, y_va_sup, seed=model_seed, epochs=epochs)

    # 3. Assemble ONE unified nn.Module and freeze novelty weights
    unified = ADSLUnifiedModel(
        node_feature_dim=NODE_FEATURE_DIM,
        edge_feature_dim=EDGE_FEATURE_DIM,
        sup_hidden_dim=64,
        sup_edge_emb_dim=16,
        sup_num_classes=2,
        nov_hidden_dim=gae.hidden_dim,
        nov_latent_dim=gae.latent_dim,
    )
    unified.supervised_head.load_state_dict(opt_net.state_dict())
    unified.novelty_head.load_state_dict(gae.net.state_dict())
    unified.freeze_novelty_branch()
    unified.eval()

    # 4. Calibrate z-normalization & thresholds STRICTLY on normal-only `val` active nodes
    x_va, ei_va, ea_va = va.to_torch(torch.device("cpu"))
    with torch.no_grad():
        out_va = unified.forward_unified(x_va, ei_va, ea_va)

    sup_va = out_va["sup_mule_prob"].cpu().numpy().astype(np.float64)
    nm, ns = gae._comp_stats["node"]
    im, is_ = gae._comp_stats["inc"]
    nov_n_va = out_va["nov_node_err"].cpu().numpy().astype(np.float64)
    nov_i_va = out_va["nov_inc_edge_err"].cpu().numpy().astype(np.float64)
    nov_va = 0.5 * ((nov_n_va - nm) / ns) + 0.5 * ((nov_i_va - im) / is_)

    m_va = va.active_mask
    sup_mu, sup_sd = float(sup_va[m_va].mean()), max(1e-6, float(sup_va[m_va].std()))
    nov_mu, nov_sd = float(nov_va[m_va].mean()), max(1e-6, float(nov_va[m_va].std()))

    z_sup_va = (sup_va - sup_mu) / sup_sd
    z_nov_va = (nov_va - nov_mu) / nov_sd
    fused_va = FUSION_WEIGHT_SUP * z_sup_va + FUSION_WEIGHT_NOV * z_nov_va

    torch.save(unified.state_dict(), UNIFIED_MODEL_PATH)

    meta = {
        "model_version": UNIFIED_MODEL_VERSION,
        "architecture": "ADSLUnifiedModel (BiDirGatedEdgeGATv2 + EdgeGAE)",
        "data_seed": data_seed,
        "model_seed": model_seed,
        "node_feature_dim": NODE_FEATURE_DIM,
        "edge_feature_dim": EDGE_FEATURE_DIM,
        "sup_hidden_dim": 64,
        "sup_edge_emb_dim": 16,
        "sup_num_classes": 2,
        "nov_hidden_dim": gae.hidden_dim,
        "nov_latent_dim": gae.latent_dim,
        "fusion_weights": {"supervised": FUSION_WEIGHT_SUP, "novelty": FUSION_WEIGHT_NOV},
        "norm_params": norm_params,
        "x_mean": x_scaler.mean_.tolist(),
        "x_std": x_scaler.std_.tolist(),
        "e_mean": e_scaler.mean_.tolist(),
        "e_std": e_scaler.std_.tolist(),
        "nov_comp_stats": gae._comp_stats,
        "sup_val_stats": {"mean": sup_mu, "std": sup_sd},
        "nov_val_stats": {"mean": nov_mu, "std": nov_sd},
        "nov_val_median": float(np.median(nov_va[m_va])),
        "nov_val_thr_5pct": float(np.quantile(nov_va[m_va], 0.95)),
        "nov_val_thr_1pct": float(np.quantile(nov_va[m_va], 0.99)),
        "fused_val_median": float(np.median(fused_va[m_va])),
        "fused_val_thr_5pct": float(np.quantile(fused_va[m_va], 0.95)),
        "fused_val_thr_1pct": float(np.quantile(fused_va[m_va], 0.99)),
    }
    with open(UNIFIED_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def _piecewise_score_100(val: float, med: float, t5: float, t1: float) -> float:
    if val <= med:
        return round(max(0.0, 25.0 * (1.0 / (1.0 + float(np.exp(-(val - med)))))), 2)
    if val <= t5:
        return round(25.0 + 35.0 * (val - med) / max(1e-6, t5 - med), 2)
    if val <= t1:
        return round(60.0 + 25.0 * (val - t5) / max(1e-6, t1 - t5), 2)
    extra = min(15.0, 15.0 * (val - t1) / max(1e-6, abs(t1 - t5)))
    return round(min(100.0, 85.0 + extra), 2)


class UnifiedADSLPredictor:
    """Thread-safe singleton running ADSL OPT + EdgeGAE in one single graph pass."""

    def __init__(self, model_path: str = UNIFIED_MODEL_PATH, meta_path: str = UNIFIED_META_PATH):
        self._lock = threading.RLock()
        self._model_path = model_path
        self._meta_path = meta_path
        self._model: Optional[ADSLUnifiedModel] = None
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
                m = ADSLUnifiedModel(
                    node_feature_dim=int(self._meta["node_feature_dim"]),
                    edge_feature_dim=int(self._meta["edge_feature_dim"]),
                    sup_hidden_dim=int(self._meta.get("sup_hidden_dim", 64)),
                    sup_edge_emb_dim=int(self._meta.get("sup_edge_emb_dim", 16)),
                    sup_num_classes=int(self._meta.get("sup_num_classes", 2)),
                    nov_hidden_dim=int(self._meta.get("nov_hidden_dim", 32)),
                    nov_latent_dim=int(self._meta.get("nov_latent_dim", 16)),
                )
                state = torch.load(self._model_path, map_location="cpu", weights_only=True)
                m.load_state_dict(state)
                m.eval()
                self._model = m
                self._loaded = True
            except Exception as exc:
                print(f"[UnifiedADSLPredictor] Load failed: {exc}")
                self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @torch.no_grad()
    def predict_account(
        self,
        account_id: str,
        graph: Optional[Any] = None,
        trigger_tx_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if not self._loaded:
                self._try_load()
            bank = account_id.split("-")[0].upper() if "-" in account_id else "SBI"
            if not self._loaded or self._model is None:
                return {
                    "account_id": account_id,
                    "bank": bank,
                    "unified_score": 0.0,
                    "supervised_score": 0.0,
                    "supervised_mule_prob": 0.0,
                    "novelty_score": 0.0,
                    "raw_anomaly_score": 0.0,
                    "classification": "UNKNOWN",
                    "risk_level": "LOW",
                    "is_anomalous": False,
                    "gate_ego_weight": 0.5,
                    "model_loaded": False,
                    "model_version": UNIFIED_MODEL_VERSION,
                    "top_contributing_features": [],
                    "reasons": ["Unified model checkpoint not loaded."],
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
                    "unified_score": 0.0,
                    "supervised_score": 0.0,
                    "supervised_mule_prob": 0.0,
                    "novelty_score": 0.0,
                    "raw_anomaly_score": 0.0,
                    "classification": "NORMAL",
                    "risk_level": "LOW",
                    "is_anomalous": False,
                    "gate_ego_weight": 0.5,
                    "model_loaded": True,
                    "model_version": UNIFIED_MODEL_VERSION,
                    "top_contributing_features": [],
                    "reasons": ["Account not yet present in recent transaction graph."],
                    "trigger_transaction_id": trigger_tx_id,
                }

            # Build graph tensors ONCE for both branches
            t = build_pyg_tensors_from_graph(g, norm_params=self._meta["norm_params"], canonical_order=True)
            node_ids = [t["node_mapping"][i] for i in range(t["num_nodes"])]
            idx = node_ids.index(account_id)

            x_raw = np.array(t["x"], dtype=np.float32)
            x_scaled = np.clip(
                (x_raw - np.array(self._meta["x_mean"], dtype=np.float32))
                / np.array(self._meta["x_std"], dtype=np.float32),
                -10.0, 10.0,
            )
            ei = np.array(t["edge_index"], dtype=np.int64)
            ea_raw = np.array(t["edge_attr"], dtype=np.float32)
            if ea_raw.ndim == 1 or len(ea_raw) == 0:
                ea_scaled = np.zeros((0, EDGE_FEATURE_DIM), dtype=np.float32)
            else:
                ea_scaled = np.clip(
                    (ea_raw - np.array(self._meta["e_mean"], dtype=np.float32))
                    / np.array(self._meta["e_std"], dtype=np.float32),
                    -10.0, 10.0,
                )

            out = self._model.forward_unified(
                torch.tensor(x_scaled, dtype=torch.float32),
                torch.tensor(ei, dtype=torch.long),
                torch.tensor(ea_scaled, dtype=torch.float32),
            )

            # Branch 1: Supervised ADSL OPT
            sup_prob = float(out["sup_mule_prob"][idx].item())
            sup_score = round(sup_prob * 100.0, 2)
            gate_w = round(float(out["sup_gate_mean"][idx].item()), 3)

            # Branch 2: Unsupervised EdgeGAE Novelty
            nm, ns = self._meta["nov_comp_stats"]["node"]
            im, is_ = self._meta["nov_comp_stats"]["inc"]
            node_err = float(out["nov_node_err"][idx].item())
            inc_err = float(out["nov_inc_edge_err"][idx].item())
            nov_raw = 0.5 * ((node_err - nm) / ns) + 0.5 * ((inc_err - im) / is_)
            nov_score = _piecewise_score_100(
                nov_raw,
                float(self._meta["nov_val_median"]),
                float(self._meta["nov_val_thr_5pct"]),
                float(self._meta["nov_val_thr_1pct"]),
            )
            is_anom = bool(nov_raw > float(self._meta["nov_val_thr_5pct"]))

            # Unified Fusion Score (calibrated on normal-only val)
            w_sup = float(self._meta["fusion_weights"]["supervised"])
            w_nov = float(self._meta["fusion_weights"]["novelty"])
            z_sup = (sup_prob - float(self._meta["sup_val_stats"]["mean"])) / float(self._meta["sup_val_stats"]["std"])
            z_nov = (nov_raw - float(self._meta["nov_val_stats"]["mean"])) / float(self._meta["nov_val_stats"]["std"])
            fused_raw = w_sup * z_sup + w_nov * z_nov
            unified_score = _piecewise_score_100(
                fused_raw,
                float(self._meta["fused_val_median"]),
                float(self._meta["fused_val_thr_5pct"]),
                float(self._meta["fused_val_thr_1pct"]),
            )
            # Ensure strong single-branch spike is never washed out
            unified_score = round(max(unified_score, 0.85 * sup_score, 0.85 * nov_score), 2)

            if unified_score >= 65.0 or sup_prob >= 0.65:
                classification = "MULE"
                risk_level = "HIGH"
            elif unified_score >= 38.0 or is_anom:
                classification = "SUSPICIOUS"
                risk_level = "MEDIUM"
            else:
                classification = "NORMAL"
                risk_level = "LOW"

            # Explanations tied to real reconstruction error + supervised gate
            feat_sq_err = out["nov_feat_sq_err"][idx].cpu().numpy()
            top_idx = np.argsort(-feat_sq_err)[:5]
            top_feats: List[Dict[str, Any]] = []
            reasons: List[str] = []

            if sup_prob >= 0.50:
                focus = "neighborhood graph structure" if gate_w < 0.5 else "account ego-edge signature"
                reasons.append(
                    f"[ADSL OPT] Known-mule probability {sup_score:.1f}% (driven by {focus}, gate={gate_w:.2f})."
                )
            if inc_err > im + is_:
                reasons.append(
                    f"[EdgeGAE] Incident transfer-edge anomaly (recon_err={inc_err:.2f} vs normal {im:.2f})."
                )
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
                    f"[EdgeGAE] {FEATURE_HUMAN_LABELS.get(fname, fname)} (feature={fname}, recon_err={err_val:.2f})"
                )
            if not reasons:
                reasons = ["Both ADSL OPT (supervised) and EdgeGAE (novelty) match normal baseline."]

            return {
                "account_id": account_id,
                "bank": g.nodes[account_id].get("bank", bank),
                "unified_score": unified_score,
                "supervised_score": sup_score,
                "supervised_mule_prob": round(sup_prob, 4),
                "novelty_score": nov_score,
                "raw_anomaly_score": round(nov_raw, 4),
                "classification": classification,
                "risk_level": risk_level,
                "is_anomalous": is_anom,
                "gate_ego_weight": gate_w,
                "model_loaded": True,
                "model_version": UNIFIED_MODEL_VERSION,
                "top_contributing_features": top_feats,
                "reasons": reasons[:6],
                "trigger_transaction_id": trigger_tx_id,
            }


GLOBAL_UNIFIED_PREDICTOR = UnifiedADSLPredictor()
