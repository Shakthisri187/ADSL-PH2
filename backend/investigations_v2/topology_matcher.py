"""
Graph-Embedding Topology Matcher (Phase 7):
Constructs scale-invariant 16-dim structural + spectral embeddings for any NetworkX subgraph
and uses FAISS nearest-neighbor search (`IndexFlatIP`) to retrieve previously seen rings/chains
with similar structure across real + shadow edges.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional

import faiss
import networkx as nx
import numpy as np

from adsl_core.db import get_conn

TOPO_DIM = 16


def compute_topology_embedding(nodes: List[str], edges: List[Dict[str, Any]]) -> np.ndarray:
    """
    Computes an L2-normalized 16-dim topological & spectral graph embedding from directed edges.
    """
    g = nx.DiGraph()
    for n in nodes:
        g.add_node(n)
    shadow_cnt = 0
    xbank_cnt = 0
    for e in edges:
        u = str(e.get("sender_token") or e.get("source") or "")
        v = str(e.get("receiver_token") or e.get("target") or "")
        if not u or not v:
            continue
        g.add_edge(u, v)
        if e.get("is_shadow"):
            shadow_cnt += 1
        if e.get("source_bank") and e.get("destination_bank") and e.get("source_bank") != e.get("destination_bank"):
            xbank_cnt += 1

    n = max(1, g.number_of_nodes())
    m = g.number_of_edges()
    in_degs = [d for _, d in g.in_degree()] or [0]
    out_degs = [d for _, d in g.out_degree()] or [0]
    max_in = max(in_degs)
    max_out = max(out_degs)
    density = nx.density(g) if n > 1 else 0.0
    reciprocity = nx.reciprocity(g) if m > 0 else 0.0
    reciprocity = 0.0 if (reciprocity is None or math.isnan(reciprocity)) else float(reciprocity)

    cycles: List[List[str]] = []
    if m >= 2 and n <= 80:
        for cyc in nx.simple_cycles(g):
            cycles.append(cyc)
            if len(cycles) >= 20:
                break
    has_len2 = 1.0 if any(len(c) == 2 for c in cycles) else 0.0
    has_len3p = 1.0 if any(len(c) >= 3 for c in cycles) else 0.0
    mean_cyc_len = (sum(len(c) for c in cycles) / len(cycles) / 6.0) if cycles else 0.0

    # Top-4 normalized eigenvalues of symmetrized adjacency capture spectral motif structure
    spec = [0.0, 0.0, 0.0, 0.0]
    if n >= 2 and m >= 1 and n <= 80:
        und = g.to_undirected()
        adj = nx.to_numpy_array(und, dtype=np.float64)
        eigs = np.sort(np.linalg.eigvalsh(adj))[::-1]
        max_eig = max(1.0, float(np.max(np.abs(eigs)))) if len(eigs) else 1.0
        for i in range(min(4, len(eigs))):
            spec[i] = float(eigs[i]) / max_eig

    funnel_ratio = float(sum(min(ind, outd) for (_, ind), (_, outd) in zip(g.in_degree(), g.out_degree()))) / max(1.0, float(m))
    vec = np.array(
        [
            min(1.0, math.log1p(n) / 5.0),
            min(1.0, math.log1p(m) / 6.0),
            min(1.0, float(density)),
            min(1.0, float(reciprocity)),
            min(1.0, float(max_in) / 10.0),
            min(1.0, float(max_out) / 10.0),
            min(1.0, len(cycles) / 5.0),
            has_len2,
            has_len3p,
            min(1.0, mean_cyc_len),
            min(1.0, shadow_cnt / max(1.0, float(m))),
            min(1.0, xbank_cnt / max(1.0, float(m))),
            *spec,
        ],
        dtype=np.float32,
    )
    vec[9] = round(min(1.0, 0.5 * vec[9] + 0.5 * funnel_ratio), 6)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec


class RingTopologyMatcher:
    """FAISS IndexFlatIP nearest-neighbor matcher over historical & archetype ring topologies."""

    def __init__(self):
        self._lock = threading.RLock()
        self._items: List[Dict[str, Any]] = []
        self._index: Optional[faiss.IndexFlatIP] = None

    def _archetype_rings(self) -> List[Dict[str, Any]]:
        """Seed structural archetypes for common mule topologies."""
        defs = [
            (
                "RING_ARCH_3BANK_CYCLE",
                "3-Bank Circular Round-Trip Ring (SBI->AXIS->IOB->SBI)",
                ["N1", "N2", "N3"],
                [
                    {"sender_token": "N1", "receiver_token": "N2", "source_bank": "SBI", "destination_bank": "AXIS", "is_shadow": True},
                    {"sender_token": "N2", "receiver_token": "N3", "source_bank": "AXIS", "destination_bank": "IOB", "is_shadow": True},
                    {"sender_token": "N3", "receiver_token": "N1", "source_bank": "IOB", "destination_bank": "SBI", "is_shadow": True},
                ],
            ),
            (
                "RING_ARCH_SMURF_FUNNEL",
                "Smurfing Fan-Out -> Concentrator Ring",
                ["O", "M1", "M2", "M3", "SINK"],
                [
                    {"sender_token": "O", "receiver_token": "M1", "source_bank": "SBI", "destination_bank": "AXIS"},
                    {"sender_token": "O", "receiver_token": "M2", "source_bank": "SBI", "destination_bank": "IOB"},
                    {"sender_token": "O", "receiver_token": "M3", "source_bank": "SBI", "destination_bank": "AXIS"},
                    {"sender_token": "M1", "receiver_token": "SINK", "source_bank": "AXIS", "destination_bank": "IOB"},
                    {"sender_token": "M2", "receiver_token": "SINK", "source_bank": "IOB", "destination_bank": "IOB"},
                    {"sender_token": "M3", "receiver_token": "SINK", "source_bank": "AXIS", "destination_bank": "IOB"},
                ],
            ),
            (
                "RING_ARCH_LAYERED_CHAIN",
                "4-Hop Layered Cross-Bank Mule Chain",
                ["A", "B", "C", "D", "E"],
                [
                    {"sender_token": "A", "receiver_token": "B", "source_bank": "SBI", "destination_bank": "AXIS"},
                    {"sender_token": "B", "receiver_token": "C", "source_bank": "AXIS", "destination_bank": "IOB"},
                    {"sender_token": "C", "receiver_token": "D", "source_bank": "IOB", "destination_bank": "SBI"},
                    {"sender_token": "D", "receiver_token": "E", "source_bank": "SBI", "destination_bank": "AXIS"},
                ],
            ),
        ]
        out = []
        for rid, label, nodes, edges in defs:
            out.append(
                {
                    "ring_id": rid,
                    "label": label,
                    "source": "TOPOLOGY_ARCHETYPE",
                    "case_id": None,
                    "node_count": len(nodes),
                    "edge_count": len(edges),
                    "banks": sorted({e["source_bank"] for e in edges} | {e["destination_bank"] for e in edges}),
                    "embedding": compute_topology_embedding(nodes, edges),
                }
            )
        return out

    def _load_db_rings(self) -> List[Dict[str, Any]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        try:
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT COALESCE(honeypot_session_id, 'SESSION_DEFAULT'),
                               sender_token, receiver_token, source_bank, destination_bank
                        FROM shadow_edges
                        ORDER BY tx_timestamp DESC
                        LIMIT 400
                        """
                    )
                    for sid, st, rt, sb, db in cur.fetchall():
                        grouped.setdefault(f"RING_SHAD_{sid}", []).append(
                            {"sender_token": st, "receiver_token": rt, "source_bank": sb, "destination_bank": db, "is_shadow": True}
                        )
                    cur.execute(
                        """
                        SELECT COALESCE(seed_tag, 'REAL_NET'),
                               sender_token, receiver_token, source_bank, destination_bank
                        FROM cross_bank_edges
                        WHERE seed_tag IS NOT NULL
                        ORDER BY tx_timestamp DESC
                        LIMIT 400
                        """
                    )
                    for tag, st, rt, sb, db in cur.fetchall():
                        grouped.setdefault(f"RING_XB_{tag}", []).append(
                            {"sender_token": st, "receiver_token": rt, "source_bank": sb, "destination_bank": db, "is_shadow": False}
                        )
        except Exception:
            pass

        items = []
        for rid, edges in grouped.items():
            if len(edges) < 2:
                continue
            nodes = sorted({e["sender_token"] for e in edges} | {e["receiver_token"] for e in edges})
            items.append(
                {
                    "ring_id": rid,
                    "label": f"Observed Network ({rid})",
                    "source": "OBSERVED_RING",
                    "case_id": None,
                    "node_count": len(nodes),
                    "edge_count": len(edges),
                    "banks": sorted({e["source_bank"] for e in edges} | {e["destination_bank"] for e in edges}),
                    "embedding": compute_topology_embedding(nodes, edges),
                }
            )
        return items

    def refresh(self) -> int:
        items = self._archetype_rings() + self._load_db_rings()
        mat = np.stack([it["embedding"] for it in items]).astype(np.float32)
        faiss.normalize_L2(mat)
        index = faiss.IndexFlatIP(TOPO_DIM)
        index.add(mat)
        with self._lock:
            self._items = items
            self._index = index
        return len(items)

    def find_similar_rings(
        self,
        nodes: List[str],
        edges: List[Dict[str, Any]],
        *,
        top_k: int = 4,
        refresh_first: bool = True,
    ) -> List[Dict[str, Any]]:
        if refresh_first or self._index is None:
            self.refresh()
        q = compute_topology_embedding(nodes, edges).reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(q)

        with self._lock:
            if not self._items or self._index is None:
                return []
            k = min(len(self._items), top_k)
            scores, idxs = self._index.search(q, k)
            return [
                {
                    "ring_id": self._items[i]["ring_id"],
                    "label": self._items[i]["label"],
                    "source": self._items[i]["source"],
                    "similarity": round(max(0.0, float(sc)), 4),
                    "node_count": self._items[i]["node_count"],
                    "edge_count": self._items[i]["edge_count"],
                    "banks": self._items[i]["banks"],
                }
                for sc, i in zip(scores[0].tolist(), idxs[0].tolist())
                if 0 <= i < len(self._items)
            ]


GLOBAL_TOPOLOGY_MATCHER = RingTopologyMatcher()
