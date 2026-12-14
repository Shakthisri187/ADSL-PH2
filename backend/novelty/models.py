"""
Unsupervised and self-supervised novelty-detection models for ADSL.

ALL models in this module are trained STRICTLY on normal-only graphs (G_train),
with early stopping (where applicable) using normal-only validation loss on G_val.
No `.fit()` method accepts labels.

Implemented families
--------------------
  1. IsolationForestScorer      Node-feature baseline (sklearn IsolationForest)
  2. LOFScorer                  Node-feature baseline (sklearn LOF, novelty=True)
  3. FeatureAutoencoderScorer   MLP autoencoder on node features (MSE anomaly score)
  4. EdgeGAEScorer              Edge-aware Graph Autoencoder (GATv2Conv with 10-D
                                edge features); reconstructs nodes, edge attributes,
                                and link structure; scores both nodes and edges
  5. EdgeDGIScorer              Self-supervised Deep Graph Infomax (DGI) with
                                edge-aware GATv2Conv; scores node embeddings via
                                Mahalanobis distance and kNN distance to the normal
                                G_train embedding distribution
"""

from __future__ import annotations

import copy
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import negative_sampling

from .features import GraphTensors


def set_model_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── 1. Isolation Forest ──────────────────────────────────────────────────────

class IsolationForestScorer:
    name = "IsolationForest"

    def __init__(self, seed: int = 42, n_estimators: int = 200):
        self.seed = int(seed)
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination="auto",
            random_state=self.seed,
            n_jobs=1,
        )

    def fit(self, train: GraphTensors, val: Optional[GraphTensors] = None) -> "IsolationForestScorer":
        self.model.fit(train.x[train.active_mask])
        return self

    def score_nodes(self, data: GraphTensors) -> np.ndarray:
        # Negate decision_function so higher = more anomalous
        return (-self.model.decision_function(data.x)).astype(np.float64)


# ── 2. Local Outlier Factor (novelty mode) ───────────────────────────────────

class LOFScorer:
    name = "LOF"

    def __init__(self, seed: int = 42, n_neighbors: int = 20):
        self.seed = int(seed)
        self.model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            novelty=True,
            n_jobs=1,
        )

    def fit(self, train: GraphTensors, val: Optional[GraphTensors] = None) -> "LOFScorer":
        self.model.fit(train.x[train.active_mask])
        return self

    def score_nodes(self, data: GraphTensors) -> np.ndarray:
        return (-self.model.decision_function(data.x)).astype(np.float64)


# ── 3. Feature Autoencoder ───────────────────────────────────────────────────

class _FeatureAENet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 32, latent_dim: int = 12, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


class FeatureAutoencoderScorer:
    name = "FeatureAE"

    def __init__(
        self,
        seed: int = 42,
        hidden_dim: int = 32,
        latent_dim: int = 12,
        epochs: int = 100,
        patience: int = 15,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
    ):
        self.seed = int(seed)
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.patience = patience
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = torch.device("cpu")
        self.net: Optional[_FeatureAENet] = None

    def fit(self, train: GraphTensors, val: Optional[GraphTensors] = None) -> "FeatureAutoencoderScorer":
        set_model_seed(self.seed)
        in_dim = train.x.shape[1]
        self.net = _FeatureAENet(in_dim, self.hidden_dim, min(self.latent_dim, max(4, in_dim - 1))).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        x_tr = torch.tensor(train.x[train.active_mask], dtype=torch.float32, device=self.device)
        x_va = torch.tensor(val.x[val.active_mask], dtype=torch.float32, device=self.device) if val is not None else None

        best_loss = float("inf")
        best_state = copy.deepcopy(self.net.state_dict())
        wait = 0

        for _ in range(self.epochs):
            self.net.train()
            opt.zero_grad()
            x_hat, _ = self.net(x_tr)
            loss = F.mse_loss(x_hat, x_tr)
            loss.backward()
            opt.step()

            if x_va is not None:
                self.net.eval()
                with torch.no_grad():
                    v_hat, _ = self.net(x_va)
                    v_loss = float(F.mse_loss(v_hat, x_va).item())
                if v_loss < best_loss - 1e-5:
                    best_loss = v_loss
                    best_state = copy.deepcopy(self.net.state_dict())
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            else:
                best_state = copy.deepcopy(self.net.state_dict())

        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def encode(self, data: GraphTensors) -> np.ndarray:
        assert self.net is not None
        self.net.eval()
        x = torch.tensor(data.x, dtype=torch.float32, device=self.device)
        _, z = self.net(x)
        return z.cpu().numpy()

    @torch.no_grad()
    def score_nodes(self, data: GraphTensors) -> np.ndarray:
        assert self.net is not None
        self.net.eval()
        x = torch.tensor(data.x, dtype=torch.float32, device=self.device)
        x_hat, _ = self.net(x)
        err = ((x_hat - x) ** 2).mean(dim=1)
        return err.cpu().numpy().astype(np.float64)


# ── Shared 2-layer Edge-Aware GATv2 Encoder ──────────────────────────────────

class _EdgeGATv2Encoder(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden_dim: int = 32, latent_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GATv2Conv(
            in_dim, hidden_dim // 2, heads=2, concat=True,
            dropout=dropout, edge_dim=edge_dim, add_self_loops=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATv2Conv(
            hidden_dim, latent_dim, heads=1, concat=False,
            dropout=dropout, edge_dim=edge_dim, add_self_loops=True,
        )
        self.norm2 = nn.LayerNorm(latent_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index, edge_attr=edge_attr)
        h = F.dropout(F.elu(self.norm1(h)), p=self.dropout, training=self.training)
        z = self.norm2(self.conv2(h, edge_index, edge_attr=edge_attr))
        return z


# ── 4. Edge-Aware Graph Autoencoder (EdgeGAE) ────────────────────────────────

class _EdgeGAENet(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden_dim: int = 32, latent_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.encoder = _EdgeGATv2Encoder(in_dim, edge_dim, hidden_dim, latent_dim, dropout)
        self.node_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, in_dim),
        )
        self.edge_decoder = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, edge_dim),
        )
        self.link_bilinear = nn.Bilinear(latent_dim, latent_dim, 1)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index, edge_attr)

    def decode_nodes(self, z: torch.Tensor) -> torch.Tensor:
        return self.node_decoder(z)

    def decode_edges(self, z: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_u = z[edge_index[0]]
        z_v = z[edge_index[1]]
        e_hat = self.edge_decoder(torch.cat([z_u, z_v], dim=-1))
        link_logits = self.link_bilinear(z_u, z_v).squeeze(-1)
        return e_hat, link_logits


class EdgeGAEScorer:
    """
    Edge-aware Graph Autoencoder using the 22/9 node + 10 edge features.
    Node anomaly score combines standardized node reconstruction error and
    incident-edge reconstruction/link error (stats fitted strictly on G_train).
    """

    name = "EdgeGAE"

    def __init__(
        self,
        seed: int = 42,
        hidden_dim: int = 32,
        latent_dim: int = 16,
        epochs: int = 90,
        patience: int = 15,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
    ):
        self.seed = int(seed)
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.patience = patience
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = torch.device("cpu")
        self.net: Optional[_EdgeGAENet] = None
        self._comp_stats: Dict[str, Tuple[float, float]] = {}

    def _loss(
        self,
        x: torch.Tensor,
        ei: torch.Tensor,
        ea: torch.Tensor,
        active_mask: torch.Tensor,
        neg_ei: torch.Tensor,
    ) -> torch.Tensor:
        assert self.net is not None
        z = self.net.encode(x, ei, ea)
        x_hat = self.net.decode_nodes(z)
        node_loss = F.mse_loss(x_hat[active_mask], x[active_mask])

        e_hat, pos_logits = self.net.decode_edges(z, ei)
        edge_loss = F.mse_loss(e_hat, ea)

        _, neg_logits = self.net.decode_edges(z, neg_ei)
        pos_bce = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        neg_bce = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        link_loss = 0.5 * (pos_bce + neg_bce)

        return node_loss + 0.5 * edge_loss + 0.25 * link_loss

    @torch.no_grad()
    def _raw_components(self, data: GraphTensors) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.net is not None
        self.net.eval()
        x, ei, ea = data.to_torch(self.device)
        z = self.net.encode(x, ei, ea)
        x_hat = self.net.decode_nodes(z)
        node_err = ((x_hat - x) ** 2).mean(dim=1).cpu().numpy().astype(np.float64)

        e_hat, pos_logits = self.net.decode_edges(z, ei)
        edge_attr_err = ((e_hat - ea) ** 2).mean(dim=1).cpu().numpy().astype(np.float64)
        link_err = (1.0 - torch.sigmoid(pos_logits)).cpu().numpy().astype(np.float64)
        edge_total = edge_attr_err + link_err

        # Pool incident edge error (incoming + outgoing) onto each node
        n = x.shape[0]
        inc_sum = np.zeros(n, dtype=np.float64)
        inc_cnt = np.zeros(n, dtype=np.float64)
        src = data.edge_index[0]
        dst = data.edge_index[1]
        np.add.at(inc_sum, src, edge_total)
        np.add.at(inc_cnt, src, 1.0)
        np.add.at(inc_sum, dst, edge_total)
        np.add.at(inc_cnt, dst, 1.0)
        inc_err = np.where(inc_cnt > 0, inc_sum / np.maximum(inc_cnt, 1.0), 0.0)
        return node_err, inc_err, edge_total

    def fit(self, train: GraphTensors, val: Optional[GraphTensors] = None) -> "EdgeGAEScorer":
        set_model_seed(self.seed)
        in_dim = train.x.shape[1]
        edge_dim = train.edge_attr.shape[1]
        self.net = _EdgeGAENet(in_dim, edge_dim, self.hidden_dim, self.latent_dim).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        x_tr, ei_tr, ea_tr = train.to_torch(self.device)
        m_tr = torch.tensor(train.active_mask, dtype=torch.bool, device=self.device)

        if val is not None:
            x_va, ei_va, ea_va = val.to_torch(self.device)
            m_va = torch.tensor(val.active_mask, dtype=torch.bool, device=self.device)
            # Fixed negative edges for deterministic validation early stopping
            neg_va = negative_sampling(ei_va, num_nodes=x_va.size(0), num_neg_samples=ei_va.size(1))
        else:
            x_va = ei_va = ea_va = m_va = neg_va = None

        best_loss = float("inf")
        best_state = copy.deepcopy(self.net.state_dict())
        wait = 0

        for _ in range(self.epochs):
            self.net.train()
            opt.zero_grad()
            neg_tr = negative_sampling(ei_tr, num_nodes=x_tr.size(0), num_neg_samples=ei_tr.size(1))
            loss = self._loss(x_tr, ei_tr, ea_tr, m_tr, neg_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            opt.step()

            if x_va is not None:
                self.net.eval()
                with torch.no_grad():
                    v_loss = float(self._loss(x_va, ei_va, ea_va, m_va, neg_va).item())
                if v_loss < best_loss - 1e-4:
                    best_loss = v_loss
                    best_state = copy.deepcopy(self.net.state_dict())
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            else:
                best_state = copy.deepcopy(self.net.state_dict())

        self.net.load_state_dict(best_state)
        self.net.eval()

        # Fit component standardization strictly on train active nodes
        n_err, i_err, _ = self._raw_components(train)
        n_act = n_err[train.active_mask]
        i_act = i_err[train.active_mask]
        self._comp_stats = {
            "node": (float(n_act.mean()), max(1e-6, float(n_act.std()))),
            "inc": (float(i_act.mean()), max(1e-6, float(i_act.std()))),
        }
        return self

    @torch.no_grad()
    def encode(self, data: GraphTensors) -> np.ndarray:
        assert self.net is not None
        self.net.eval()
        x, ei, ea = data.to_torch(self.device)
        return self.net.encode(x, ei, ea).cpu().numpy()

    def score_nodes(self, data: GraphTensors) -> np.ndarray:
        n_err, i_err, _ = self._raw_components(data)
        nm, ns = self._comp_stats["node"]
        im, is_ = self._comp_stats["inc"]
        return 0.5 * ((n_err - nm) / ns) + 0.5 * ((i_err - im) / is_)

    def score_edges(self, data: GraphTensors) -> np.ndarray:
        _, _, e_err = self._raw_components(data)
        return e_err


# ── 5. Self-Supervised Contrastive Graph Model (EdgeDGI) ─────────────────────

class _EdgeDGINet(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, hidden_dim: int = 32, latent_dim: int = 16, dropout: float = 0.2):
        super().__init__()
        self.encoder = _EdgeGATv2Encoder(in_dim, edge_dim, hidden_dim, latent_dim, dropout)
        self.disc = nn.Bilinear(latent_dim, latent_dim, 1)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index, edge_attr)

    def dgi_loss(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        active_mask: torch.Tensor,
        perm_nodes: torch.Tensor,
        perm_edges: torch.Tensor,
    ) -> torch.Tensor:
        z_pos = self.encode(x, edge_index, edge_attr)
        summary = torch.sigmoid(z_pos[active_mask].mean(dim=0, keepdim=True))

        z_neg = self.encode(x[perm_nodes], edge_index, edge_attr[perm_edges])

        pos_s = summary.expand(int(active_mask.sum().item()), -1)
        pos_logits = self.disc(z_pos[active_mask], pos_s).squeeze(-1)
        neg_logits = self.disc(z_neg[active_mask], pos_s).squeeze(-1)

        loss_pos = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        loss_neg = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        return 0.5 * (loss_pos + loss_neg)


class EdgeDGIScorer:
    """
    Self-supervised Deep Graph Infomax (DGI) with edge-aware GATv2Conv.
    Provides both Mahalanobis and kNN anomaly scores against the G_train normal
    embedding distribution.
    """

    name = "EdgeDGI"

    def __init__(
        self,
        seed: int = 42,
        hidden_dim: int = 32,
        latent_dim: int = 16,
        epochs: int = 90,
        patience: int = 15,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        knn_k: int = 10,
    ):
        self.seed = int(seed)
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.patience = patience
        self.lr = lr
        self.weight_decay = weight_decay
        self.knn_k = knn_k
        self.device = torch.device("cpu")
        self.net: Optional[_EdgeDGINet] = None
        self._mean: Optional[np.ndarray] = None
        self._prec: Optional[np.ndarray] = None
        self._knn: Optional[NearestNeighbors] = None

    def fit(self, train: GraphTensors, val: Optional[GraphTensors] = None) -> "EdgeDGIScorer":
        set_model_seed(self.seed)
        in_dim = train.x.shape[1]
        edge_dim = train.edge_attr.shape[1]
        self.net = _EdgeDGINet(in_dim, edge_dim, self.hidden_dim, self.latent_dim).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        x_tr, ei_tr, ea_tr = train.to_torch(self.device)
        m_tr = torch.tensor(train.active_mask, dtype=torch.bool, device=self.device)

        if val is not None:
            x_va, ei_va, ea_va = val.to_torch(self.device)
            m_va = torch.tensor(val.active_mask, dtype=torch.bool, device=self.device)
            g_val = torch.Generator().manual_seed(self.seed + 999)
            va_perm_n = torch.randperm(x_va.size(0), generator=g_val)
            va_perm_e = torch.randperm(ea_va.size(0), generator=g_val)
        else:
            x_va = ei_va = ea_va = m_va = va_perm_n = va_perm_e = None

        best_loss = float("inf")
        best_state = copy.deepcopy(self.net.state_dict())
        wait = 0

        for _ in range(self.epochs):
            self.net.train()
            opt.zero_grad()
            pn = torch.randperm(x_tr.size(0), device=self.device)
            pe = torch.randperm(ea_tr.size(0), device=self.device)
            loss = self.net.dgi_loss(x_tr, ei_tr, ea_tr, m_tr, pn, pe)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            opt.step()

            if x_va is not None:
                self.net.eval()
                with torch.no_grad():
                    v_loss = float(self.net.dgi_loss(x_va, ei_va, ea_va, m_va, va_perm_n, va_perm_e).item())
                if v_loss < best_loss - 1e-4:
                    best_loss = v_loss
                    best_state = copy.deepcopy(self.net.state_dict())
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            else:
                best_state = copy.deepcopy(self.net.state_dict())

        self.net.load_state_dict(best_state)
        self.net.eval()

        # Fit normal embedding distribution on G_train active nodes
        z_tr = self.encode(train)[train.active_mask]
        lw = LedoitWolf().fit(z_tr)
        self._mean = lw.location_.astype(np.float64)
        self._prec = lw.precision_.astype(np.float64)
        self._knn = NearestNeighbors(n_neighbors=min(self.knn_k, len(z_tr)), metric="euclidean").fit(z_tr)
        return self

    @torch.no_grad()
    def encode(self, data: GraphTensors) -> np.ndarray:
        assert self.net is not None
        self.net.eval()
        x, ei, ea = data.to_torch(self.device)
        return self.net.encode(x, ei, ea).cpu().numpy().astype(np.float64)

    def score_nodes_mahalanobis(self, data: GraphTensors) -> np.ndarray:
        assert self._mean is not None and self._prec is not None
        z = self.encode(data)
        diff = z - self._mean
        dist2 = np.einsum("ij,jk,ik->i", diff, self._prec, diff)
        return np.sqrt(np.maximum(dist2, 0.0)).astype(np.float64)

    def score_nodes_knn(self, data: GraphTensors) -> np.ndarray:
        assert self._knn is not None
        z = self.encode(data)
        dists, _ = self._knn.kneighbors(z)
        return dists.mean(axis=1).astype(np.float64)

    def score_nodes(self, data: GraphTensors) -> np.ndarray:
        return self.score_nodes_mahalanobis(data)
