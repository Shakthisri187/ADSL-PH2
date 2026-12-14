"""
Graph Feature Extractor for GNN-Based Money Mule Detection.
Extracts 22-dimensional node feature vectors and 10-dimensional edge feature vectors
from the live NetworkX transaction graph.

Extends the existing gnn_preparation.py tensors with richer behavioural and
topological features. Reuses existing graph engine, pattern detector, and
risk propagation modules.
"""

import logging
import math
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import networkx as nx

from .config import (
    EDGE_FEATURE_DIM,
    LABEL_THRESHOLDS,
    NODE_FEATURE_DIM,
    NODE_FEATURE_NAMES,
    SUBGRAPH_CONFIG,
)

logger = logging.getLogger(__name__)


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely converts value to a finite float, returning default on None/bool/NaN/Inf/error."""
    if value is None or isinstance(value, bool):
        return default
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except Exception:
        return default


def _safe_log_norm(value: float, scale: float = 6.0) -> float:
    """Log-normalised value: log10(max(1, value)) / scale → [0, 1]."""
    eff_scale = max(1.0, _safe_float(scale, 6.0))
    val = max(1.0, _safe_float(value, 1.0))
    return round(min(1.0, max(0.0, math.log10(val) / eff_scale)), 5)


def _safe_norm(value: float, divisor: float) -> float:
    """Linear normalised value: value / divisor → [0, 1]."""
    div = _safe_float(divisor, 0.0)
    if div <= 0.0:
        return 0.0
    val = _safe_float(value, 0.0)
    return round(min(1.0, max(0.0, val / div)), 5)


def _parse_dwell(value: Any) -> float:
    """Safely parses dwell_time_seconds without coercing valid 0.0 to -1.0."""
    if value is None or isinstance(value, bool):
        return -1.0
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return -1.0
        return f
    except Exception:
        return -1.0


def _edge_tx_count(edge_data: Dict[str, Any]) -> int:
    """Returns transaction count for an edge using Stage B-2 aggregates or legacy fallback."""
    tx_recs = edge_data.get("tx_records")
    if isinstance(tx_recs, list) and len(tx_recs) > 0:
        return len(tx_recs)
    raw_cnt = _safe_float(edge_data.get("tx_count", 1), 1.0)
    return max(1, int(raw_cnt))


def _edge_total_amount(edge_data: Dict[str, Any]) -> float:
    """Returns total transaction volume on an edge using Stage B-2 aggregates or legacy fallback."""
    if "total_amount" in edge_data and edge_data["total_amount"] is not None:
        return max(0.0, _safe_float(edge_data.get("total_amount", 0.0), 0.0))
    tx_recs = edge_data.get("tx_records")
    if isinstance(tx_recs, list) and len(tx_recs) > 0:
        ordered_recs = sorted(
            tx_recs,
            key=lambda r: (
                str(r.get("transaction_id", "")),
                str(r.get("timestamp", r.get("transaction_timestamp", ""))),
            ),
        )
        return sum(max(0.0, _safe_float(r.get("amount", 0.0), 0.0)) for r in ordered_recs)
    return max(0.0, _safe_float(edge_data.get("amount", 0.0), 0.0))


def _edge_short_dwell_count(edge_data: Dict[str, Any], thresh: float) -> int:
    """Counts transactions on an edge with 0.0 <= dwell_time_seconds <= thresh."""
    tx_recs = edge_data.get("tx_records")
    if isinstance(tx_recs, list) and len(tx_recs) > 0:
        return sum(
            1
            for r in tx_recs
            if 0.0 <= _parse_dwell(r.get("dwell_time_seconds", -1.0)) <= thresh
        )
    raw_dwell = edge_data.get("min_dwell_time_seconds", edge_data.get("dwell_time_seconds", -1.0))
    dwell = _parse_dwell(raw_dwell)
    return 1 if (0.0 <= dwell <= thresh) else 0


def _edge_cross_bank_tx_count(edge_data: Dict[str, Any]) -> int:
    """Counts individual cross-bank transactions on an edge using Stage B-2 history or legacy fallback."""
    tx_recs = edge_data.get("tx_records")
    edge_is_cross = bool(edge_data.get("is_cross_bank", False))
    if isinstance(tx_recs, list) and len(tx_recs) > 0:
        return sum(
            1
            for r in tx_recs
            if bool(r.get("is_cross_bank", edge_is_cross))
        )
    if edge_is_cross:
        return _edge_tx_count(edge_data)
    return 0


def compute_training_norm_params(graph: nx.DiGraph) -> Dict[str, float]:
    """
    Computes frozen feature normalization parameters strictly from a training graph.
    Must be called ONLY on the training split and reused unchanged for validation,
    testing, and live inference.
    """
    nodes = sorted(graph.nodes(), key=str)
    num_nodes = len(nodes)
    if num_nodes == 0:
        return {
            "max_degree": 1.0,
            "max_in_degree": 1.0,
            "max_out_degree": 1.0,
            "max_tx_count": 1.0,
            "max_amount": 1_000_000.0,
            "log_amount_scale": 6.0,
            "num_training_nodes": 1.0,
        }

    max_deg = max((graph.degree(n) for n in nodes), default=1)
    max_in_deg = max((graph.in_degree(n) for n in nodes), default=1)
    max_out_deg = max((graph.out_degree(n) for n in nodes), default=1)

    max_tx_cnt = 1
    for n in nodes:
        in_tx = sum(_edge_tx_count(d) for _, _, d in graph.in_edges(n, data=True))
        out_tx = sum(_edge_tx_count(d) for _, _, d in graph.out_edges(n, data=True))
        if (in_tx + out_tx) > max_tx_cnt:
            max_tx_cnt = in_tx + out_tx

    positive_amounts: List[float] = []
    ordered_edges = sorted(graph.edges(data=True), key=lambda e: (str(e[0]), str(e[1])))
    for _, _, d in ordered_edges:
        tx_recs = d.get("tx_records")
        if isinstance(tx_recs, list) and len(tx_recs) > 0:
            for r in tx_recs:
                amt = _safe_float(r.get("amount", 0.0), 0.0)
                if amt > 0.0:
                    positive_amounts.append(amt)
        else:
            amt = _edge_total_amount(d)
            if amt > 0.0:
                positive_amounts.append(amt)

    if positive_amounts:
        positive_amounts.sort()
        idx_99 = min(len(positive_amounts) - 1, int(0.99 * (len(positive_amounts) - 1)))
        p99_amount = max(10.0, positive_amounts[idx_99])
    else:
        p99_amount = 1_000_000.0

    log_scale = round(max(1.0, math.log10(p99_amount)), 5)

    return {
        "max_degree": float(max(1, max_deg)),
        "max_in_degree": float(max(1, max_in_deg)),
        "max_out_degree": float(max(1, max_out_deg)),
        "max_tx_count": float(max(1, max_tx_cnt)),
        "max_amount": round(float(p99_amount), 2),
        "log_amount_scale": float(log_scale),
        "num_training_nodes": float(max(1, num_nodes)),
    }


def _compute_2hop_propagated_risk(
    graph: nx.DiGraph,
    decay_factor: float = 0.65,
    short_dwell_amplifier: float = 1.45,
    deduplicate_ancestors: bool = False,
) -> Dict[str, float]:
    """
    Computes 2-hop upstream network contextual risk (0.0 to 100.0) for all nodes in graph.

    Modes:
      - deduplicate_ancestors=False (Legacy Compatibility Mode):
        Reproduces calculate_network_risk_propagation() in risk_propagation.py identically:
        reads edge_data.get("dwell_time_seconds", -1.0) at Hop 1 and sums all qualifying
        Hop-1 (> 15.0) and Hop-2 (> 20.0) upstream contributions without deduplication.
      - deduplicate_ancestors=True (Deduplicated Multi-Transaction Mode):
        Reads edge_data.get("min_dwell_time_seconds", edge_data.get("dwell_time_seconds", -1.0))
        at Hop 1 so rapid forwarding on multi-transaction edges is preserved, ignores self-loops,
        and deduplicates upstream ancestors across 2-cycles, shortcut triangles, and parallel
        2-hop diamond paths.
    """
    scores: Dict[str, float] = {}
    decay = _safe_float(decay_factor, 0.65)
    dwell_mult = _safe_float(short_dwell_amplifier, 1.45)

    for account_id in sorted(graph.nodes(), key=str):
        accumulated_contextual_risk = 0.0

        if not deduplicate_ancestors:
            predecessors = sorted(graph.predecessors(account_id), key=str)
            for pred in predecessors:
                edge_data = graph.get_edge_data(pred, account_id) or {}
                pred_node = graph.nodes[pred]

                pred_risk = _safe_float(pred_node.get("risk_score", 0.0), 0.0)
                dwell_sec = _parse_dwell(edge_data.get("dwell_time_seconds", -1.0))

                multiplier = dwell_mult if (0.0 <= dwell_sec <= 60.0) else 1.0
                hop_risk = pred_risk * decay * multiplier

                if hop_risk > 15.0:
                    accumulated_contextual_risk += hop_risk

                for grand_pred in sorted(graph.predecessors(pred), key=str):
                    gp_node = graph.nodes[grand_pred]
                    gp_risk = _safe_float(gp_node.get("risk_score", 0.0), 0.0)
                    gp_hop_risk = gp_risk * (decay ** 2)
                    if gp_hop_risk > 20.0:
                        accumulated_contextual_risk += gp_hop_risk
        else:
            seen_ancestors: Set[str] = {account_id}
            predecessors = sorted(
                (p for p in graph.predecessors(account_id) if p != account_id),
                key=str,
            )
            seen_ancestors.update(predecessors)

            for pred in predecessors:
                edge_data = graph.get_edge_data(pred, account_id) or {}
                pred_node = graph.nodes[pred]

                pred_risk = min(100.0, max(0.0, _safe_float(pred_node.get("risk_score", 0.0), 0.0)))
                raw_dwell = edge_data.get(
                    "min_dwell_time_seconds",
                    edge_data.get("dwell_time_seconds", -1.0),
                )
                dwell_sec = _parse_dwell(raw_dwell)

                multiplier = dwell_mult if (0.0 <= dwell_sec <= 60.0) else 1.0
                hop_risk = pred_risk * decay * multiplier

                if hop_risk > 15.0:
                    accumulated_contextual_risk += hop_risk

                for grand_pred in sorted(graph.predecessors(pred), key=str):
                    if grand_pred in seen_ancestors:
                        continue
                    seen_ancestors.add(grand_pred)
                    gp_node = graph.nodes[grand_pred]
                    gp_risk = min(100.0, max(0.0, _safe_float(gp_node.get("risk_score", 0.0), 0.0)))
                    gp_hop_risk = gp_risk * (decay ** 2)
                    if gp_hop_risk > 20.0:
                        accumulated_contextual_risk += gp_hop_risk

        scores[account_id] = min(100.0, round(accumulated_contextual_risk, 2))

    return scores


def _node_in_bounded_cycle_bfs(
    u: str,
    succ_map: Dict[str, Tuple[str, ...]],
    pred_set_u: Set[str],
    max_cycle_len: int,
) -> bool:
    """
    Deterministic forward shortest-path BFS starting at u up to depth max_cycle_len - 1.
    Visits each vertex at most once at its minimum distance d (1 <= d <= max_cycle_len - 1).
    If any reached vertex v has a directed edge v -> u (v in pred_set_u), then u -> ... -> v -> u
    is a guaranteed directed simple cycle of length d + 1 <= max_cycle_len.
    """
    if max_cycle_len < 2 or not pred_set_u:
        return False

    max_depth = max_cycle_len - 1
    visited: Set[str] = {u}
    queue: deque[Tuple[str, int]] = deque([(u, 0)])

    while queue:
        curr, dist = queue.popleft()
        next_dist = dist + 1
        if next_dist > max_depth:
            continue

        for v in succ_map.get(curr, ()):
            if v in visited:
                continue
            visited.add(v)
            if v in pred_set_u:
                return True
            if next_dist < max_depth:
                queue.append((v, next_dist))

    return False


def _detect_bounded_cycle_nodes(
    graph: nx.DiGraph,
    max_cycle_len: int = 6,
    max_cycles_per_scc: Optional[int] = 5000,
    max_scc_seconds: Optional[float] = 0.50,
    return_diagnostics: bool = False,
    mode: str = "auto",
) -> Union[Set[str], Tuple[Set[str], Dict[str, Any]]]:
    """
    Detects nodes participating in directed simple cycles of length <= max_cycle_len.
    - When mode == 'per_node_bfs' (or mode == 'auto' with max_cycles_per_scc is None and
      max_scc_seconds is None): uses exact, deterministic per-node forward shortest-path BFS
      with zero wall-clock or cycle-count truncation.
    - When mode == 'cycle_enumeration' (or mode == 'auto' with finite max_cycles_per_scc /
      max_scc_seconds budgets for live inference / Stage B-3 safeguard compatibility):
      enforces the per-SCC cycle count and wall-clock time safeguard.
    """
    use_bfs = (mode == "per_node_bfs") or (
        mode == "auto" and max_cycles_per_scc is None and max_scc_seconds is None
    )

    cycle_nodes: Set[str] = set()
    diagnostics: Dict[str, Any] = {
        "mode": "per_node_bfs" if use_bfs else "cycle_enumeration",
        "max_cycle_len": int(max_cycle_len),
        "max_cycles_per_scc": int(max_cycles_per_scc) if max_cycles_per_scc is not None else None,
        "max_scc_seconds": float(max_scc_seconds) if max_scc_seconds is not None else None,
        "sccs_examined": 0,
        "safeguard_triggered_count": 0,
        "safeguard_events": [],
    }

    if max_cycle_len < 1:
        if return_diagnostics:
            return cycle_nodes, diagnostics
        return cycle_nodes

    try:
        cycle_nodes.update(nx.nodes_with_selfloops(graph))
    except Exception:
        pass

    if max_cycle_len == 1:
        if return_diagnostics:
            return cycle_nodes, diagnostics
        return cycle_nodes

    try:
        sccs = sorted(
            (scc for scc in nx.strongly_connected_components(graph) if len(scc) >= 2),
            key=lambda comp: (len(comp), min(str(x) for x in comp)),
        )
        for scc in sccs:
            scc_len = len(scc)
            diagnostics["sccs_examined"] += 1

            if scc_len <= max_cycle_len:
                cycle_nodes.update(scc)
                continue

            if use_bfs:
                succ_map: Dict[str, Tuple[str, ...]] = {
                    x: tuple(sorted((w for w in graph.successors(x) if w in scc and w != x), key=str))
                    for x in scc
                }
                pred_map: Dict[str, Set[str]] = {
                    x: {w for w in graph.predecessors(x) if w in scc and w != x}
                    for x in scc
                }
                for u in sorted(scc, key=str):
                    if u in cycle_nodes:
                        continue
                    if _node_in_bounded_cycle_bfs(u, succ_map, pred_map[u], max_cycle_len):
                        cycle_nodes.add(u)
            else:
                subg = graph.subgraph(scc)
                scc_start = time.perf_counter()
                cycles_checked = 0

                for cyc in nx.simple_cycles(subg, length_bound=max_cycle_len):
                    cycle_nodes.update(cyc)
                    cycles_checked += 1
                    elapsed = time.perf_counter() - scc_start

                    hit_cycles = (
                        max_cycles_per_scc is not None and cycles_checked >= max_cycles_per_scc
                    )
                    hit_time = (
                        max_scc_seconds is not None and elapsed >= max_scc_seconds
                    )
                    if hit_cycles or hit_time:
                        reason = "max_cycles_per_scc" if hit_cycles else "max_scc_seconds"
                        event = {
                            "scc_size": scc_len,
                            "cycles_checked": cycles_checked,
                            "elapsed_sec": round(elapsed, 6),
                            "reason": reason,
                        }
                        diagnostics["safeguard_triggered_count"] += 1
                        diagnostics["safeguard_events"].append(event)
                        logger.warning(
                            "[GNN Features] Bounded cycle enumeration safeguard triggered on SCC "
                            "(size=%d, cycles_checked=%d, elapsed=%.4fs, reason=%s).",
                            scc_len,
                            cycles_checked,
                            elapsed,
                            reason,
                        )
                        break
    except Exception as exc:
        logger.warning("[GNN Features] Bounded cycle detection error: %s", exc)

    if return_diagnostics:
        return cycle_nodes, diagnostics
    return cycle_nodes


def extract_node_features(
    graph: nx.DiGraph,
    account_id: str,
    pagerank_scores: Optional[Dict[str, float]] = None,
    cycle_nodes: Optional[Set[str]] = None,
    max_degree: int = 20,
    max_amount: float = 1_000_000.0,
    norm_params: Optional[Dict[str, float]] = None,
    propagated_risk_scores: Optional[Dict[str, float]] = None,
) -> List[float]:
    """
    Extracts a 22-dimensional feature vector for a single account node.
    Uses the live NetworkX graph and pre-computed optional metrics.

    Returns list of 22 floats in canonical NODE_FEATURE_NAMES order.
    """
    if not graph.has_node(account_id):
        return [0.0] * NODE_FEATURE_DIM

    n_data = graph.nodes[account_id]
    bank = str(n_data.get("bank", "")).upper()

    # Resolve normalization divisors/scales (training-fitted vs fallback)
    if norm_params is not None:
        eff_max_degree = max(1.0, _safe_float(norm_params.get("max_degree", max_degree), float(max_degree)))
        eff_max_tx_count = max(1.0, _safe_float(norm_params.get("max_tx_count", eff_max_degree), eff_max_degree))
        eff_max_in_degree = max(1.0, _safe_float(norm_params.get("max_in_degree", 10.0), 10.0))
        eff_max_out_degree = max(1.0, _safe_float(norm_params.get("max_out_degree", 10.0), 10.0))
        log_amount_scale = max(1.0, _safe_float(norm_params.get("log_amount_scale", 6.0), 6.0))
        denom_nodes = max(1.0, _safe_float(norm_params.get("num_training_nodes", graph.number_of_nodes()), float(graph.number_of_nodes())) - 1.0)
    else:
        eff_max_degree = max(1.0, _safe_float(max_degree, 20.0))
        eff_max_tx_count = eff_max_degree
        eff_max_in_degree = 10.0
        eff_max_out_degree = 10.0
        safe_max_amt = max(10.0, _safe_float(max_amount, 1_000_000.0))
        log_amount_scale = max(1.0, math.log10(safe_max_amt))
        denom_nodes = float(max(1, graph.number_of_nodes() - 1))

    # Graph topology metrics (unique counterparties)
    in_deg = graph.in_degree(account_id)
    out_deg = graph.out_degree(account_id)
    tot_deg = in_deg + out_deg

    # Incoming and outgoing edges with data (sorted canonically for insertion-order invariance)
    in_edges = sorted(graph.in_edges(account_id, data=True), key=lambda e: (str(e[0]), str(e[1])))
    out_edges = sorted(graph.out_edges(account_id, data=True), key=lambda e: (str(e[0]), str(e[1])))

    # Multi-transaction counts across incident edges
    in_tx_count = sum(_edge_tx_count(d) for _, _, d in in_edges)
    out_tx_count = sum(_edge_tx_count(d) for _, _, d in out_edges)
    tot_tx_count = in_tx_count + out_tx_count

    # [0] behavioural_risk_score
    behav_risk = _safe_norm(_safe_float(n_data.get("risk_score", 0.0), 0.0), 100.0)

    # [1] avg_tx_amount — mean over all incident transactions
    total_incident_amount = sum(_edge_total_amount(d) for _, _, d in (in_edges + out_edges))
    avg_amount_raw = total_incident_amount / max(1, tot_tx_count)
    avg_tx_amount = _safe_log_norm(avg_amount_raw, scale=log_amount_scale)

    # [2] total_tx_count (individual transactions)
    total_tx_count = _safe_norm(tot_tx_count, eff_max_tx_count)

    # [3] sent_count (individual outgoing transactions)
    sent_count = _safe_norm(out_tx_count, max(1, int(eff_max_tx_count) // 2))

    # [4] received_count (individual incoming transactions)
    received_count = _safe_norm(in_tx_count, max(1, int(eff_max_tx_count) // 2))

    # [5] unique_sender_count — unique predecessors
    unique_senders = len(set(u for u, _, _ in in_edges))
    unique_sender_count = _safe_norm(unique_senders, 10.0)

    # [6] unique_recipient_count — unique successors
    unique_recipients = len(set(v for _, v, _ in out_edges))
    unique_recipient_count = _safe_norm(unique_recipients, 10.0)

    # [7] fan_in_score
    fan_in_score = _safe_norm(in_deg, eff_max_in_degree)

    # [8] fan_out_score
    fan_out_score = _safe_norm(out_deg, eff_max_out_degree)

    # [9] short_dwell_count — incident transactions where dwell_time <= threshold
    short_dwell_thresh = float(LABEL_THRESHOLDS["short_dwell_seconds"])
    short_dwell_out = sum(_edge_short_dwell_count(d, short_dwell_thresh) for _, _, d in out_edges)
    short_dwell_in = sum(_edge_short_dwell_count(d, short_dwell_thresh) for _, _, d in in_edges)
    short_dwell_count = _safe_norm(short_dwell_out + short_dwell_in, 5.0)

    # [10] amount_split_flag — large inflow then multiple smaller outflows
    amount_split_flag = 0.0
    in_tx_amounts: List[float] = []
    for _, _, d in in_edges:
        tx_recs = d.get("tx_records")
        if isinstance(tx_recs, list) and len(tx_recs) > 0:
            in_tx_amounts.extend(_safe_float(r.get("amount", 0.0), 0.0) for r in tx_recs)
        else:
            in_tx_amounts.append(_safe_float(d.get("amount", 0.0), 0.0))

    out_tx_amounts: List[float] = []
    for _, _, d in out_edges:
        tx_recs = d.get("tx_records")
        if isinstance(tx_recs, list) and len(tx_recs) > 0:
            out_tx_amounts.extend(_safe_float(r.get("amount", 0.0), 0.0) for r in tx_recs)
        else:
            out_tx_amounts.append(_safe_float(d.get("amount", 0.0), 0.0))

    if in_tx_amounts and len(out_tx_amounts) >= 2:
        max_in_amt = max(in_tx_amounts, default=0.0)
        smaller_outs = [a for a in out_tx_amounts if 0.0 < a < max_in_amt]
        if len(smaller_outs) >= 2:
            amount_split_flag = 1.0

    # [11] cross_bank_tx_count — counts individual cross-bank transactions across incident edges
    cross_bank_txs = sum(_edge_cross_bank_tx_count(d) for _, _, d in (in_edges + out_edges))
    cross_bank_tx_count = _safe_norm(cross_bank_txs, 10.0)

    # [12] is_monitored
    is_monitored = 1.0 if n_data.get("is_monitored") else 0.0

    # [13] degree_centrality
    if graph.number_of_nodes() > 1:
        deg_cent = tot_deg / denom_nodes
    else:
        deg_cent = 0.0
    degree_centrality = round(min(1.0, max(0.0, deg_cent)), 5)

    # [14] in_degree (normalised unique incoming counterparties)
    in_degree = _safe_norm(in_deg, eff_max_degree)

    # [15] out_degree (normalised unique outgoing counterparties)
    out_degree = _safe_norm(out_deg, eff_max_degree)

    # [16] pagerank_score
    pagerank_score = 0.0
    if pagerank_scores and account_id in pagerank_scores:
        pagerank_score = round(min(1.0, max(0.0, _safe_float(pagerank_scores[account_id], 0.0) * 50.0)), 5)

    # [17] risk_propagation_score — from pre-computed 2-hop propagation or node data fallback
    if propagated_risk_scores is not None and account_id in propagated_risk_scores:
        raw_prop_risk = _safe_float(propagated_risk_scores[account_id], 0.0)
    else:
        raw_prop_risk = _safe_float(n_data.get("propagated_risk", 0.0), 0.0)
    risk_propagation_score = _safe_norm(raw_prop_risk, 100.0)

    # [18–20] Bank one-hot encoding
    bank_sbi = 1.0 if bank == "SBI" else 0.0
    bank_axis = 1.0 if bank == "AXIS" else 0.0
    bank_iob = 1.0 if bank == "IOB" else 0.0

    # [21] has_cycle — participates in any detected bounded cycle
    has_cycle = 1.0 if (cycle_nodes and account_id in cycle_nodes) else 0.0

    feature_vec = [
        behav_risk,              # [0]
        avg_tx_amount,           # [1]
        total_tx_count,          # [2]
        sent_count,              # [3]
        received_count,          # [4]
        unique_sender_count,     # [5]
        unique_recipient_count,  # [6]
        fan_in_score,            # [7]
        fan_out_score,           # [8]
        short_dwell_count,       # [9]
        amount_split_flag,       # [10]
        cross_bank_tx_count,     # [11]
        is_monitored,            # [12]
        degree_centrality,       # [13]
        in_degree,               # [14]
        out_degree,              # [15]
        pagerank_score,          # [16]
        risk_propagation_score,  # [17]
        bank_sbi,                # [18]
        bank_axis,               # [19]
        bank_iob,                # [20]
        has_cycle,               # [21]
    ]

    assert len(feature_vec) == NODE_FEATURE_DIM, (
        f"Node feature dim mismatch: got {len(feature_vec)}, expected {NODE_FEATURE_DIM}"
    )
    return feature_vec


def extract_edge_features(
    edge_data: dict,
    norm_params: Optional[Dict[str, float]] = None,
) -> List[float]:
    """
    Extracts a 10-dimensional feature vector for a transaction edge.

    Returns list of 10 floats.
    """
    log_amount_scale = 6.0
    if norm_params is not None:
        log_amount_scale = max(1.0, _safe_float(norm_params.get("log_amount_scale", 6.0), 6.0))

    amount = _edge_total_amount(edge_data)
    norm_amt = _safe_log_norm(amount, scale=log_amount_scale)

    raw_dwell = edge_data.get(
        "min_dwell_time_seconds",
        edge_data.get("dwell_time_seconds", -1.0),
    )
    dwell = _parse_dwell(raw_dwell)
    norm_dwell = round(min(1.0, dwell / 3600.0), 5) if dwell >= 0.0 else 1.0

    is_cross = 1.0 if edge_data.get("is_cross_bank") else 0.0

    tx_type = str(edge_data.get("transaction_type", "UPI")).upper()
    type_upi = 1.0 if tx_type == "UPI" else 0.0
    type_imps = 1.0 if tx_type == "IMPS" else 0.0
    type_neft = 1.0 if tx_type == "NEFT" else 0.0

    # [6] transaction risk estimate — fast proxy
    tx_risk_est = round(norm_amt * (1.5 if (0.0 <= dwell < 60.0) else 1.0), 5)
    tx_risk_est = min(1.0, tx_risk_est)

    # [7] rapid_forwarding_flag — dwell < 60s
    rapid_fwd = 1.0 if (0.0 <= dwell < 60.0) else 0.0

    # [8] recipient_is_new
    recip_new = 1.0 if edge_data.get("ever_recipient_is_new", edge_data.get("recipient_is_new")) else 0.0

    # [9] hour_of_day_normalized
    ts = edge_data.get("last_timestamp", edge_data.get("timestamp"))
    hour_norm = 0.5
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts)
        except Exception:
            ts = None
    if isinstance(ts, datetime):
        hour_norm = round(ts.hour / 23.0, 5)

    edge_vec = [
        norm_amt,     # [0]
        norm_dwell,   # [1]
        is_cross,     # [2]
        type_upi,     # [3]
        type_imps,    # [4]
        type_neft,    # [5]
        tx_risk_est,  # [6]
        rapid_fwd,    # [7]
        recip_new,    # [8]
        hour_norm,    # [9]
    ]

    assert len(edge_vec) == EDGE_FEATURE_DIM, (
        f"Edge feature dim mismatch: got {len(edge_vec)}, expected {EDGE_FEATURE_DIM}"
    )
    return edge_vec


def build_pyg_tensors_from_graph(
    graph: nx.DiGraph,
    lock: Optional[threading.RLock] = None,
    norm_params: Optional[Dict[str, float]] = None,
    deduplicate_ancestors: bool = True,
    max_cycle_len: int = 6,
    max_cycles_per_scc: Optional[int] = 5000,
    max_scc_seconds: Optional[float] = 0.50,
    cycle_mode: str = "per_node_bfs",
    canonical_order: bool = False,
) -> Dict[str, Any]:
    """
    Converts a NetworkX DiGraph into PyTorch Geometric-compatible tensors.
    Computes PageRank, bounded cycle nodes, 2-hop propagated risk, and normalization
    parameters once for the full graph, then calls extract_node_features() for each node.

    Returns:
        {
            "x":                 List[List[float]]        shape [N, 22]
            "edge_index":        [List[int], List[int]]   shape [2, E]
            "edge_attr":         List[List[float]]        shape [E, 10]
            "node_mapping":      {idx -> account_id}
            "num_nodes":         int
            "num_edges":         int
            "cycle_nodes":       List[str]
            "pagerank":          Dict[str, float]
            "propagated_risk":   Dict[str, float]
            "norm_mode":         str ("training_fitted" | "graph_local_fallback")
            "norm_params_used":  Dict[str, float]
            "cycle_diagnostics": Dict[str, Any]
        }
    """
    ctx = lock if lock else threading.RLock()

    with ctx:
        nodes = sorted(graph.nodes(), key=str) if canonical_order else list(graph.nodes())
        num_nodes = len(nodes)
        norm_mode = "training_fitted" if norm_params is not None else "graph_local_fallback"

        if num_nodes == 0:
            empty_norm = dict(norm_params) if norm_params is not None else {
                "max_degree": 1.0,
                "max_in_degree": 10.0,
                "max_out_degree": 10.0,
                "max_tx_count": 1.0,
                "max_amount": 1_000_000.0,
                "log_amount_scale": 6.0,
                "num_training_nodes": 1.0,
            }
            return {
                "x": [],
                "edge_index": [[], []],
                "edge_attr": [],
                "node_mapping": {},
                "num_nodes": 0,
                "num_edges": 0,
                "cycle_nodes": [],
                "pagerank": {},
                "propagated_risk": {},
                "norm_mode": norm_mode,
                "norm_params_used": empty_norm,
                "cycle_diagnostics": {
                    "mode": cycle_mode,
                    "max_cycle_len": int(max_cycle_len),
                    "max_cycles_per_scc": int(max_cycles_per_scc) if max_cycles_per_scc is not None else None,
                    "max_scc_seconds": float(max_scc_seconds) if max_scc_seconds is not None else None,
                    "sccs_examined": 0,
                    "safeguard_triggered_count": 0,
                    "safeguard_events": [],
                },
            }

        node_to_idx = {n: i for i, n in enumerate(nodes)}
        idx_to_node = {i: n for n, i in node_to_idx.items()}

        # Pre-compute PageRank once on a canonically ordered topology copy so power-iteration
        # floating-point reductions are invariant to node/edge insertion order.
        try:
            g_canon = nx.DiGraph()
            g_canon.add_nodes_from(sorted(graph.nodes(), key=str))
            g_canon.add_edges_from(sorted(graph.edges(), key=lambda e: (str(e[0]), str(e[1]))))
            pagerank_scores = nx.pagerank(g_canon, alpha=0.85, max_iter=100)
        except Exception:
            pagerank_scores = {}

        # Pre-compute bounded cycle nodes
        cycle_nodes, cycle_diagnostics = _detect_bounded_cycle_nodes(
            graph,
            max_cycle_len=max_cycle_len,
            max_cycles_per_scc=max_cycles_per_scc,
            max_scc_seconds=max_scc_seconds,
            return_diagnostics=True,
            mode=cycle_mode,
        )

        # Pre-compute 2-hop risk propagation scores once
        propagated_risk_scores = _compute_2hop_propagated_risk(
            graph,
            deduplicate_ancestors=deduplicate_ancestors,
        )

        # Resolve normalization parameters (training-fitted vs graph-local fallback)
        if norm_params is not None:
            resolved_norm = {
                "max_degree": max(1.0, _safe_float(norm_params.get("max_degree", 1.0), 1.0)),
                "max_in_degree": max(1.0, _safe_float(norm_params.get("max_in_degree", 10.0), 10.0)),
                "max_out_degree": max(1.0, _safe_float(norm_params.get("max_out_degree", 10.0), 10.0)),
                "max_tx_count": max(1.0, _safe_float(norm_params.get("max_tx_count", 1.0), 1.0)),
                "max_amount": max(10.0, _safe_float(norm_params.get("max_amount", 1_000_000.0), 1_000_000.0)),
                "log_amount_scale": max(1.0, _safe_float(norm_params.get("log_amount_scale", 6.0), 6.0)),
                "num_training_nodes": max(1.0, _safe_float(norm_params.get("num_training_nodes", num_nodes), float(num_nodes))),
            }
            max_degree = int(resolved_norm["max_degree"])
        else:
            local_max_deg = max((graph.degree(n) for n in nodes), default=1)
            local_max_deg = max(local_max_deg, 1)
            local_max_tx = 1
            for n in nodes:
                in_tx = sum(_edge_tx_count(d) for _, _, d in graph.in_edges(n, data=True))
                out_tx = sum(_edge_tx_count(d) for _, _, d in graph.out_edges(n, data=True))
                if (in_tx + out_tx) > local_max_tx:
                    local_max_tx = in_tx + out_tx
            resolved_norm = {
                "max_degree": float(local_max_deg),
                "max_in_degree": 10.0,
                "max_out_degree": 10.0,
                "max_tx_count": float(local_max_tx),
                "max_amount": 1_000_000.0,
                "log_amount_scale": 6.0,
                "num_training_nodes": float(max(1, num_nodes)),
            }
            max_degree = local_max_deg

        # Build node feature matrix
        x_features: List[List[float]] = []
        for account_id in nodes:
            vec = extract_node_features(
                graph=graph,
                account_id=account_id,
                pagerank_scores=pagerank_scores,
                cycle_nodes=cycle_nodes,
                max_degree=max_degree,
                norm_params=resolved_norm,
                propagated_risk_scores=propagated_risk_scores,
            )
            x_features.append(vec)

        # Build edge index and edge attribute matrix
        edge_src: List[int] = []
        edge_dst: List[int] = []
        edge_attrs: List[List[float]] = []

        edges_iter = (
            sorted(graph.edges(data=True), key=lambda e: (str(e[0]), str(e[1])))
            if canonical_order
            else graph.edges(data=True)
        )
        for u, v, e_data in edges_iter:
            if u in node_to_idx and v in node_to_idx:
                edge_src.append(node_to_idx[u])
                edge_dst.append(node_to_idx[v])
                edge_attrs.append(extract_edge_features(e_data, norm_params=resolved_norm))

        return {
            "x": x_features,
            "edge_index": [edge_src, edge_dst],
            "edge_attr": edge_attrs,
            "node_mapping": idx_to_node,
            "num_nodes": num_nodes,
            "num_edges": len(edge_src),
            "cycle_nodes": sorted(cycle_nodes, key=str),
            "pagerank": pagerank_scores,
            "propagated_risk": propagated_risk_scores,
            "norm_mode": norm_mode,
            "norm_params_used": resolved_norm,
            "cycle_diagnostics": cycle_diagnostics,
        }
