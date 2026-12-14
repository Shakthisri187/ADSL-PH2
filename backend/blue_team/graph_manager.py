"""
Dynamic Incremental Cross-Bank Transaction Graph (NetworkX + GATv2 Bridge).
- Nodes are tokenized cross-bank accounts (TOK_SBI_..., TOK_AXIS_..., TOK_IOB_...).
- Directed edges store amounts, timestamps, channels, and cross-bank metadata.
- Supports incremental updates without rebuilding the full graph per transaction.
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

import networkx as nx

from adapters.canonical import CanonicalTransaction
from adapters.tokenization import tokenize_account_id
from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables
from simulator.db_connection import BANK_NAMES, get_bank_connection


class DynamicCrossBankGraph:
    def __init__(self):
        self._lock = threading.RLock()
        self.graph = nx.DiGraph()
        self._hydrated = False
        self._seen_tx_ids: Set[str] = set()

    def ensure_hydrated(self, limit_per_bank: int = 350) -> None:
        with self._lock:
            if self._hydrated:
                return
            # 1. Load recent transactions from each bank's ledger (tokenized)
            for bank in BANK_NAMES:
                try:
                    conn = get_bank_connection(bank)
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT transaction_id, sender_account_id, sender_bank,
                                   receiver_account_id, receiver_bank, amount,
                                   transaction_timestamp, transaction_type, transaction_status
                            FROM transactions
                            ORDER BY transaction_timestamp DESC
                            LIMIT %s
                            """,
                            (limit_per_bank,),
                        )
                        for r in cur.fetchall():
                            s_tok = tokenize_account_id(r[2], r[1])
                            r_tok = tokenize_account_id(r[4], r[3])
                            self._add_edge_internal(
                                tx_id=r[0],
                                sender_token=s_tok,
                                receiver_token=r_tok,
                                sender_bank=r[2],
                                receiver_bank=r[4],
                                amount=int(r[5]),
                                tx_ts=r[6] or datetime.now(),
                                channel=r[7] or "UPI",
                                status=r[8] or "COMPLETED",
                                sender_ref=r[1],
                                receiver_ref=r[3],
                            )
                    conn.close()
                except Exception:
                    continue

            # 2. Load canonical ingested transactions
            try:
                initialize_master_phase2_tables()
                cconn = get_central_pg_connection()
                with cconn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT transaction_id, sender_token, receiver_token,
                               source_bank, destination_bank, amount,
                               tx_timestamp, channel, tx_status,
                               sender_account_ref, receiver_account_ref
                        FROM canonical_transactions
                        ORDER BY tx_timestamp ASC
                        LIMIT 1500
                        """
                    )
                    for r in cur.fetchall():
                        self._add_edge_internal(
                            tx_id=r[0],
                            sender_token=r[1],
                            receiver_token=r[2],
                            sender_bank=r[3],
                            receiver_bank=r[4],
                            amount=int(r[5]),
                            tx_ts=r[6] or datetime.now(),
                            channel=r[7] or "UPI",
                            status=r[8] or "INGESTED",
                            sender_ref=r[9],
                            receiver_ref=r[10],
                        )
                cconn.close()
            except Exception:
                pass
            self._hydrated = True

    def _add_edge_internal(
        self,
        tx_id: str,
        sender_token: str,
        receiver_token: str,
        sender_bank: str,
        receiver_bank: str,
        amount: int,
        tx_ts: datetime,
        channel: str,
        status: str,
        sender_ref: str = "",
        receiver_ref: str = "",
    ) -> None:
        if tx_id in self._seen_tx_ids:
            return
        self._seen_tx_ids.add(tx_id)

        if not self.graph.has_node(sender_token):
            self.graph.add_node(sender_token, bank=sender_bank, account_ref=sender_ref, tx_count=0, total_out=0, total_in=0, last_in_ts=None)
        if not self.graph.has_node(receiver_token):
            self.graph.add_node(receiver_token, bank=receiver_bank, account_ref=receiver_ref, tx_count=0, total_out=0, total_in=0, last_in_ts=None)

        s_node = self.graph.nodes[sender_token]
        r_node = self.graph.nodes[receiver_token]
        s_node["tx_count"] += 1
        s_node["total_out"] += amount
        r_node["tx_count"] += 1
        r_node["total_in"] += amount

        dwell_sec: Optional[float] = None
        last_in = s_node.get("last_in_ts")
        if isinstance(last_in, datetime) and isinstance(tx_ts, datetime):
            diff = (tx_ts - last_in).total_seconds()
            if diff >= 0:
                dwell_sec = round(diff, 2)
        r_node["last_in_ts"] = tx_ts

        if self.graph.has_edge(sender_token, receiver_token):
            ed = self.graph[sender_token][receiver_token]
            ed["tx_count"] += 1
            ed["total_amount"] += amount
            ed["last_timestamp"] = tx_ts.isoformat()
            ed["transactions"].append({
                "transaction_id": tx_id,
                "amount": amount,
                "timestamp": tx_ts.isoformat(),
                "channel": channel,
                "status": status,
                "dwell_sec": dwell_sec,
            })
            if len(ed["transactions"]) > 50:
                ed["transactions"].pop(0)
        else:
            self.graph.add_edge(
                sender_token,
                receiver_token,
                source_bank=sender_bank,
                dest_bank=receiver_bank,
                is_cross_bank=(sender_bank != receiver_bank),
                tx_count=1,
                total_amount=amount,
                last_timestamp=tx_ts.isoformat(),
                transactions=[{
                    "transaction_id": tx_id,
                    "amount": amount,
                    "timestamp": tx_ts.isoformat(),
                    "channel": channel,
                    "status": status,
                    "dwell_sec": dwell_sec,
                }],
            )

    def add_canonical_transaction(self, can: CanonicalTransaction) -> None:
        self.ensure_hydrated()
        with self._lock:
            self._add_edge_internal(
                tx_id=can.transaction_id,
                sender_token=can.sender_token,
                receiver_token=can.receiver_token,
                sender_bank=can.source_bank,
                receiver_bank=can.destination_bank,
                amount=can.amount,
                tx_ts=can.tx_timestamp,
                channel=can.channel,
                status=can.tx_status,
                sender_ref=can.sender_account_ref,
                receiver_ref=can.receiver_account_ref,
            )

    def extract_subgraph_context(self, center_token: str, depth: int = 2, max_nodes: int = 35) -> Dict[str, Any]:
        self.ensure_hydrated()
        with self._lock:
            if not self.graph.has_node(center_token):
                return {
                    "center_token": center_token,
                    "node_count": 0,
                    "edge_count": 0,
                    "cross_bank_edge_count": 0,
                    "in_degree": 0,
                    "out_degree": 0,
                    "cycle_detected": False,
                    "connected_tokens": [],
                    "cross_bank_paths": [],
                    "nodes": [],
                    "edges": [],
                    "min_dwell_sec": None,
                    "pass_through_ratio": 0.0,
                    "unique_banks": [],
                }

            und = self.graph.to_undirected(as_view=True)
            lengths = nx.single_source_shortest_path_length(und, center_token, cutoff=depth)
            nodes_keep = list(lengths.keys())[:max_nodes]
            sub = self.graph.subgraph(nodes_keep).copy()

            in_deg = int(self.graph.in_degree(center_token))
            out_deg = int(self.graph.out_degree(center_token))
            c_node = self.graph.nodes[center_token]
            total_in = float(c_node.get("total_in", 0) or 0)
            total_out = float(c_node.get("total_out", 0) or 0)
            pass_through = round(min(total_out / total_in, 3.0), 3) if total_in > 0 else 0.0

            cycle_detected = False
            try:
                for scc in nx.strongly_connected_components(sub):
                    if len(scc) >= 2 and center_token in scc:
                        cycle_detected = True
                        break
            except Exception:
                pass

            dwells: List[float] = []
            edges_out: List[Dict[str, Any]] = []
            cross_paths: List[str] = []
            cross_edge_cnt = 0
            banks_seen: Set[str] = set()

            for u, v, d in sub.edges(data=True):
                sb = d.get("source_bank", "UNK")
                db = d.get("dest_bank", "UNK")
                banks_seen.update([sb, db])
                is_cb = bool(d.get("is_cross_bank", sb != db))
                if is_cb:
                    cross_edge_cnt += 1
                    cross_paths.append(f"{u} ({sb}) -> {v} ({db}) | INR {int(d.get('total_amount', 0)):,}")
                for t in d.get("transactions", []):
                    if t.get("dwell_sec") is not None:
                        dwells.append(float(t["dwell_sec"]))
                edges_out.append({
                    "source": u,
                    "target": v,
                    "source_bank": sb,
                    "dest_bank": db,
                    "is_cross_bank": is_cb,
                    "tx_count": int(d.get("tx_count", 1)),
                    "total_amount": int(d.get("total_amount", 0)),
                    "last_timestamp": d.get("last_timestamp"),
                })

            nodes_out = [
                {
                    "token": n,
                    "bank": sub.nodes[n].get("bank", "UNK"),
                    "in_degree": int(sub.in_degree(n)),
                    "out_degree": int(sub.out_degree(n)),
                    "total_in": int(sub.nodes[n].get("total_in", 0)),
                    "total_out": int(sub.nodes[n].get("total_out", 0)),
                }
                for n in sub.nodes()
            ]

            return {
                "center_token": center_token,
                "node_count": sub.number_of_nodes(),
                "edge_count": sub.number_of_edges(),
                "cross_bank_edge_count": cross_edge_cnt,
                "in_degree": in_deg,
                "out_degree": out_deg,
                "cycle_detected": cycle_detected,
                "connected_tokens": [n for n in nodes_keep if n != center_token],
                "cross_bank_paths": cross_paths[:15],
                "nodes": nodes_out,
                "edges": edges_out,
                "min_dwell_sec": min(dwells) if dwells else None,
                "pass_through_ratio": pass_through,
                "unique_banks": sorted(banks_seen),
            }

    def run_gatv2_on_account(self, raw_account_id: str, bank: str, recent_txs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Runs the existing trained EdgeGATv2MuleDetectorV2 on a local TransactionNetworkGraph."""
        try:
            from gnn_detection.predictor import GLOBAL_GNN_PREDICTOR
            from network_monitoring.graph_engine import TransactionNetworkGraph

            if not GLOBAL_GNN_PREDICTOR.is_loaded:
                return {"model_loaded": False, "classification": "UNKNOWN", "mule_probability": None, "explanation": ["GATv2 checkpoint unavailable"]}

            tmp_graph = TransactionNetworkGraph()
            for tx in recent_txs:
                try:
                    tmp_graph.add_transaction_edge(
                        {
                            "transaction_id": tx["transaction_id"],
                            "sender_account_id": tx["sender_account_ref"],
                            "receiver_account_id": tx["receiver_account_ref"],
                            "sender_bank": tx["source_bank"],
                            "receiver_bank": tx["destination_bank"],
                            "amount": int(tx["amount"]),
                            "transaction_timestamp": tx["tx_timestamp"],
                            "recipient_is_new": bool(tx.get("recipient_is_new", False)),
                            "transaction_type": tx.get("channel", "UPI"),
                            "transaction_status": tx.get("tx_status", "INGESTED"),
                        },
                        strict_dedup=True,
                    )
                except Exception:
                    continue

            if tmp_graph.graph.has_node(raw_account_id):
                res = GLOBAL_GNN_PREDICTOR.predict_account(raw_account_id, graph_instance=tmp_graph, depth=2)
                return res
            return {
                "model_loaded": True,
                "classification": "UNCERTAIN",
                "mule_probability": None,
                "gnn_risk_score": None,
                "explanation": ["Insufficient ego-graph edges around target account for GATv2 inference."],
            }
        except Exception as exc:
            return {"model_loaded": False, "classification": "UNKNOWN", "mule_probability": None, "explanation": [f"GATv2 error: {exc}"]}


GLOBAL_DYNAMIC_GRAPH = DynamicCrossBankGraph()
