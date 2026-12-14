"""
Fast 2-to-3 Hop Cross-Bank + Shadow Ego-Subgraph Extractor & Chain Context Loader.
Queries indexed CENTRAL.cross_bank_edges + CENTRAL.shadow_edges + coordinator_v2_decisions
without reading any ground_truth table or uninvolved raw PII.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple

from adsl_core.db import get_conn


def extract_cross_bank_ego_subgraph(
    *,
    sender_token: str,
    receiver_token: str,
    tx_ts: datetime,
    hops: int = 2,
    max_edges: int = 128,
    lookback_days: int = 45,
) -> Dict[str, Any]:
    """
    Pulls a 2-to-3 hop ego-subgraph around (sender_token, receiver_token) from
    cross_bank_edges UNION ALL shadow_edges before settlement, plus upstream chain hops.
    Designed to complete in single-digit milliseconds via indexed recursive CTE.
    """
    depth_limit = max(2, min(3, int(hops)))
    since_ts = tx_ts - timedelta(days=lookback_days)
    chain_since = tx_ts - timedelta(hours=6)

    with get_conn("CENTRAL") as c_conn:
        with c_conn.cursor() as cur:
            cur.execute(
                """
                WITH RECURSIVE all_edges AS (
                    SELECT transaction_id, sender_token, receiver_token,
                           source_bank, destination_bank, amount, channel, tx_timestamp,
                           FALSE AS is_shadow
                    FROM cross_bank_edges
                    WHERE tx_timestamp >= %s AND tx_timestamp <= %s
                    UNION ALL
                    SELECT transaction_id, sender_token, receiver_token,
                           source_bank, destination_bank, amount, channel, tx_timestamp,
                           TRUE AS is_shadow
                    FROM shadow_edges
                    WHERE tx_timestamp >= %s AND tx_timestamp <= %s
                ),
                bfs(node_token, hop_depth) AS (
                    SELECT %s::varchar, 0
                    UNION
                    SELECT %s::varchar, 0
                    UNION
                    SELECT CASE WHEN e.sender_token = b.node_token THEN e.receiver_token ELSE e.sender_token END,
                           b.hop_depth + 1
                    FROM bfs b
                    JOIN all_edges e
                      ON (e.sender_token = b.node_token OR e.receiver_token = b.node_token)
                    WHERE b.hop_depth < %s
                ),
                reached AS (
                    SELECT node_token, MIN(hop_depth) AS min_hop FROM bfs GROUP BY node_token
                )
                SELECT e.transaction_id, e.sender_token, e.receiver_token,
                       e.source_bank, e.destination_bank, e.amount, e.channel, e.tx_timestamp, e.is_shadow
                FROM all_edges e
                WHERE e.sender_token IN (SELECT node_token FROM reached)
                  AND e.receiver_token IN (SELECT node_token FROM reached)
                ORDER BY e.tx_timestamp DESC
                LIMIT %s
                """,
                (since_ts, tx_ts, since_ts, tx_ts, sender_token, receiver_token, depth_limit, max_edges),
            )
            edge_rows = cur.fetchall()

            # Query recent upstream decision hops involving sender_token as an earlier receiver (chain A->B->C->D)
            cur.execute(
                """
                SELECT chain_id, chain_hop_index, transaction_id, hop_score, cumulative_chain_score, sender_token
                FROM coordinator_v2_decisions
                WHERE receiver_token = %s AND created_at >= %s
                ORDER BY created_at DESC LIMIT 5
                """,
                (sender_token, chain_since),
            )
            upstream_rows = cur.fetchall()

    nodes: Set[str] = {sender_token, receiver_token}
    edges: List[Dict[str, Any]] = []
    shadow_count = 0
    cross_bank_count = 0

    for r in edge_rows:
        u, v = r[1], r[2]
        nodes.add(u)
        nodes.add(v)
        is_shad = bool(r[8])
        if is_shad:
            shadow_count += 1
        if r[3] != r[4]:
            cross_bank_count += 1
        edges.append(
            {
                "transaction_id": r[0],
                "sender_token": u,
                "receiver_token": v,
                "source_bank": r[3],
                "destination_bank": r[4],
                "amount": int(r[5]),
                "channel": r[6],
                "tx_timestamp": r[7],
                "is_shadow": is_shad,
            }
        )

    upstream_chain = None
    if upstream_rows:
        up = upstream_rows[0]
        upstream_chain = {
            "chain_id": up[0],
            "prev_hop_index": int(up[1]),
            "prev_transaction_id": up[2],
            "prev_hop_score": float(up[3]),
            "prev_cumulative_score": float(up[4]),
            "upstream_sender_token": up[5],
        }

    return {
        "nodes": sorted(nodes),
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "shadow_edge_count": shadow_count,
        "cross_bank_ratio": round(cross_bank_count / max(1, len(edges)), 4),
        "upstream_chain": upstream_chain,
    }
