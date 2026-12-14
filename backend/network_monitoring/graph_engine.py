"""
Transaction Network Graph Engine.
Builds and maintains a directed multi-bank transaction graph with rich node & edge features,
ready for topological pattern analysis, NetworkX metrics, and future GNN integration.
"""

import logging
import math
import threading
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Set, Optional, Tuple, Any
import networkx as nx

from .config import GRAPH_MONITORING_CONFIG

logger = logging.getLogger(__name__)


def _parse_strict_bool(value: Any, field_name: str = "boolean_field") -> bool:
    """
    Strictly parses boolean values from bool, int (0/1), or canonical strings ('true', 'false', '1', '0').
    Raises ValueError on None, floats, other ints, or ambiguous/unexpected strings.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value == 1:
            return True
        if value == 0:
            return False
        raise ValueError(
            f"Invalid integer value for boolean field '{field_name}': {value!r} (expected 0 or 1)"
        )
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1"):
            return True
        if norm in ("false", "0"):
            return False
        raise ValueError(
            f"Invalid or ambiguous string for boolean field '{field_name}': {value!r} "
            f"(expected 'true', 'false', '1', or '0')"
        )
    raise ValueError(
        f"Unsupported type/value for boolean field '{field_name}': {value!r} "
        f"(type {type(value).__name__})"
    )


def _parse_strict_timestamp(
    ts: Any,
    field_name: str = "transaction_timestamp",
    expected_tz_aware: Optional[bool] = None,
) -> datetime:
    """
    Strictly parses a datetime object or ISO-8601 string.
    Rejects None, empty/malformed strings, non-datetime types, and mixed timezone policies.
    """
    if ts is None or isinstance(ts, bool):
        raise ValueError(f"Null or invalid timestamp for '{field_name}': {ts!r}")

    parsed: Optional[datetime] = None
    if isinstance(ts, datetime):
        parsed = ts
    elif isinstance(ts, str):
        raw = ts.strip()
        if not raw:
            raise ValueError(f"Empty timestamp string for '{field_name}'")
        try:
            parsed = datetime.fromisoformat(raw)
        except Exception as exc:
            raise ValueError(f"Malformed ISO timestamp for '{field_name}': {ts!r}") from exc
    else:
        raise ValueError(
            f"Unsupported timestamp type for '{field_name}': {ts!r} (type {type(ts).__name__})"
        )

    is_aware = (parsed.tzinfo is not None and parsed.tzinfo.utcoffset(parsed) is not None)
    if expected_tz_aware is not None and is_aware != expected_tz_aware:
        raise ValueError(
            f"Timezone policy mismatch for '{field_name}': got tz_aware={is_aware} ({parsed!r}), "
            f"expected tz_aware={expected_tz_aware}"
        )
    return parsed


def _parse_tx_timestamp(ts: Any) -> Optional[datetime]:
    """Safe helper returning parsed datetime or None if unparseable."""
    try:
        return _parse_strict_timestamp(ts)
    except Exception:
        return None


def _validate_and_normalize_tx_record(
    tx_dict: Dict[str, Any],
    expected_tz_aware: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Validates all identity-critical and feature-relevant transaction fields.
    Raises ValueError with diagnostic details on any invalid, null, or contradictory field.
    Never substitutes silent defaults for identity, ordering, or amount fields.
    """
    if not isinstance(tx_dict, dict):
        raise ValueError(f"Transaction record must be a dict, got {type(tx_dict).__name__}")

    raw_tx_id = tx_dict.get("transaction_id")
    if not isinstance(raw_tx_id, str) or not raw_tx_id.strip():
        raise ValueError(f"Invalid or missing transaction_id: {raw_tx_id!r}")
    tx_id = raw_tx_id.strip()

    raw_sender = tx_dict.get("sender_account_id")
    if not isinstance(raw_sender, str) or not raw_sender.strip():
        raise ValueError(f"Invalid or missing sender_account_id on tx {tx_id}: {raw_sender!r}")
    sender_id = raw_sender.strip()

    raw_receiver = tx_dict.get("receiver_account_id")
    if not isinstance(raw_receiver, str) or not raw_receiver.strip():
        raise ValueError(f"Invalid or missing receiver_account_id on tx {tx_id}: {raw_receiver!r}")
    receiver_id = raw_receiver.strip()

    raw_s_bank = tx_dict.get("sender_bank")
    if not isinstance(raw_s_bank, str) or not raw_s_bank.strip():
        raise ValueError(f"Invalid or missing sender_bank on tx {tx_id}: {raw_s_bank!r}")
    sender_bank = raw_s_bank.strip().upper()

    raw_r_bank = tx_dict.get("receiver_bank")
    if not isinstance(raw_r_bank, str) or not raw_r_bank.strip():
        raise ValueError(f"Invalid or missing receiver_bank on tx {tx_id}: {raw_r_bank!r}")
    receiver_bank = raw_r_bank.strip().upper()

    if sender_id == receiver_id and sender_bank == receiver_bank:
        raise ValueError(
            f"Self-loop transaction rejected on tx {tx_id}: sender and receiver are both {sender_id} ({sender_bank})"
        )

    raw_amount = tx_dict.get("amount")
    if raw_amount is None or isinstance(raw_amount, bool):
        raise ValueError(f"Null or boolean amount on tx {tx_id}: {raw_amount!r}")
    try:
        amount = float(raw_amount)
    except Exception as exc:
        raise ValueError(f"Non-numeric amount on tx {tx_id}: {raw_amount!r}") from exc
    if math.isnan(amount) or math.isinf(amount) or amount <= 0.0:
        raise ValueError(f"Non-positive or non-finite amount on tx {tx_id}: {raw_amount!r}")

    raw_ts = tx_dict.get("transaction_timestamp", tx_dict.get("timestamp"))
    ts = _parse_strict_timestamp(
        raw_ts,
        field_name=f"transaction_timestamp (tx {tx_id})",
        expected_tz_aware=expected_tz_aware,
    )

    if "recipient_is_new" in tx_dict:
        recipient_is_new = _parse_strict_bool(
            tx_dict["recipient_is_new"],
            field_name=f"recipient_is_new (tx {tx_id})",
        )
    else:
        recipient_is_new = False

    derived_cross_bank = (sender_bank != receiver_bank)
    if "is_cross_bank" in tx_dict and tx_dict["is_cross_bank"] is not None:
        parsed_cross_bank = _parse_strict_bool(
            tx_dict["is_cross_bank"],
            field_name=f"is_cross_bank (tx {tx_id})",
        )
        if parsed_cross_bank != derived_cross_bank:
            raise ValueError(
                f"Contradictory is_cross_bank on tx {tx_id}: is_cross_bank={parsed_cross_bank} "
                f"but sender_bank={sender_bank!r}, receiver_bank={receiver_bank!r}"
            )
        is_cross_bank = parsed_cross_bank
    else:
        is_cross_bank = derived_cross_bank

    raw_tx_type = tx_dict.get("transaction_type", "UPI")
    if not isinstance(raw_tx_type, str) or not raw_tx_type.strip():
        raise ValueError(f"Invalid transaction_type on tx {tx_id}: {raw_tx_type!r}")
    tx_type = raw_tx_type.strip().upper()

    raw_status = tx_dict.get("transaction_status", tx_dict.get("status", "INITIATED"))
    if not isinstance(raw_status, str) or not raw_status.strip():
        raise ValueError(f"Invalid transaction_status on tx {tx_id}: {raw_status!r}")
    status = raw_status.strip().upper()

    return {
        "transaction_id": tx_id,
        "sender_account_id": sender_id,
        "receiver_account_id": receiver_id,
        "sender_bank": sender_bank,
        "receiver_bank": receiver_bank,
        "amount": amount,
        "timestamp": ts,
        "transaction_type": tx_type,
        "is_cross_bank": is_cross_bank,
        "recipient_is_new": recipient_is_new,
        "status": status,
        "location": str(tx_dict.get("location", "Chennai") or "Chennai"),
        "device_ip": str(tx_dict.get("device_ip", "Mobile") or "Mobile"),
    }


def _compare_duplicate_tx_records(
    existing: Dict[str, Any],
    incoming: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """
    Compares all 10 identity-critical and feature-relevant fields between two records
    sharing the same transaction_id. Returns a dict of mismatched fields (empty if identical).
    """
    mismatches: Dict[str, Dict[str, Any]] = {}
    exact_fields = (
        "sender_account_id",
        "receiver_account_id",
        "sender_bank",
        "receiver_bank",
        "timestamp",
        "status",
        "recipient_is_new",
        "transaction_type",
        "is_cross_bank",
    )
    for field in exact_fields:
        if existing.get(field) != incoming.get(field):
            mismatches[field] = {
                "existing": existing.get(field),
                "incoming": incoming.get(field),
            }

    ex_amt = float(existing.get("amount", 0.0))
    in_amt = float(incoming.get("amount", 0.0))
    if abs(ex_amt - in_amt) > 1e-6:
        mismatches["amount"] = {
            "existing": ex_amt,
            "incoming": in_amt,
        }

    return mismatches


class TransactionNetworkGraph:
    """
    Maintains an in-memory directed multi-bank transaction graph across SBI, AXIS, and IOB.
    Preserves individual transaction records per directed edge while providing a standardized
    aggregated edge schema and backward-compatible legacy attributes.
    """

    def __init__(self, max_history: int = 50000):
        self.max_history = max_history
        self.graph = nx.DiGraph()
        self._lock = threading.RLock()

        # Fast lookup indices & per-edge transaction history
        self.transactions_by_id: Dict[str, Dict[str, Any]] = {}
        self.edge_transactions: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        self.account_latest_inflow: Dict[str, datetime] = {}
        self.monitored_accounts: Set[str] = set()
        self.monitored_transactions: Set[str] = set()

        # Cross-bank deduplication diagnostics
        self.dedup_conflicts: List[Dict[str, Any]] = []
        self.dedup_skipped_count: int = 0

        # Timezone consistency policy (locked on first transaction timestamp)
        self._tz_aware_policy: Optional[bool] = None

        # Topology version counter & metric caches
        self._topology_version: int = 0
        self._pagerank_cache: Dict[Tuple[int, float, int], Dict[str, float]] = {}
        self._cycle_cache: Dict[Tuple[int, str, int], Set[str]] = {}
        self._latest_assessment_keys: Dict[str, Tuple[int, datetime, int, int, str]] = {}

    def add_account_node(self, account_id: str, bank: str, **kwargs):
        """Adds or updates an account node in the network graph."""
        if not isinstance(account_id, str) or not account_id.strip():
            raise ValueError(f"Invalid account_id: {account_id!r}")
        if not isinstance(bank, str) or not bank.strip():
            raise ValueError(f"Invalid bank for account {account_id}: {bank!r}")

        acc_id = account_id.strip()
        bank_norm = bank.strip().upper()
        preserve_max_risk = bool(kwargs.get("preserve_max_risk", True))

        with self._lock:
            if not self.graph.has_node(acc_id):
                self._topology_version += 1
                init_risk = max(0.0, min(100.0, float(kwargs.get("risk_score", 0.0) or 0.0)))
                init_prop = max(0.0, min(100.0, float(kwargs.get("propagated_risk", 0.0) or 0.0)))
                self.graph.add_node(
                    acc_id,
                    account_id=acc_id,
                    bank=bank_norm,
                    account_type=kwargs.get("account_type", "SAVINGS"),
                    home_location=kwargs.get("home_location", "Chennai"),
                    is_monitored=(acc_id in self.monitored_accounts),
                    risk_score=round(init_risk, 2),
                    max_risk_score=round(init_risk, 2),
                    latest_risk_score=round(init_risk, 2),
                    propagated_risk=round(init_prop, 2),
                    created_at=datetime.now(),
                    first_seen=kwargs.get("timestamp", datetime.now()),
                    last_seen=kwargs.get("timestamp", datetime.now()),
                )
            else:
                node = self.graph.nodes[acc_id]
                if "timestamp" in kwargs and kwargs["timestamp"] is not None:
                    node["last_seen"] = kwargs["timestamp"]
                if "risk_score" in kwargs and kwargs["risk_score"] is not None:
                    incoming_risk = max(0.0, min(100.0, float(kwargs["risk_score"])))
                    existing_risk = float(node.get("risk_score", 0.0) or 0.0)
                    existing_max = float(node.get("max_risk_score", existing_risk) or 0.0)
                    node["latest_risk_score"] = round(incoming_risk, 2)
                    node["max_risk_score"] = round(max(existing_max, existing_risk, incoming_risk), 2)
                    if preserve_max_risk:
                        node["risk_score"] = round(max(existing_risk, incoming_risk), 2)
                    else:
                        node["risk_score"] = round(incoming_risk, 2)
                if "propagated_risk" in kwargs and kwargs["propagated_risk"] is not None:
                    incoming_prop = max(0.0, min(100.0, float(kwargs["propagated_risk"])))
                    existing_prop = float(node.get("propagated_risk", 0.0) or 0.0)
                    if preserve_max_risk:
                        node["propagated_risk"] = round(max(existing_prop, incoming_prop), 2)
                    else:
                        node["propagated_risk"] = round(incoming_prop, 2)

    def update_account_risk_score(
        self,
        account_id: str,
        bank: str,
        risk_score: float,
        propagated_risk: Optional[float] = None,
        timestamp: Optional[datetime] = None,
        aggregation: str = "max",
        assessment_sort_key: Optional[Tuple[int, datetime, int, int, str]] = None,
    ) -> float:
        """
        Thread-safely updates an account node's behavioural risk_score (and optional propagated_risk)
        in the live transaction graph.

        Aggregation modes:
          - 'max' (default): Monotonically retains MAX(existing_risk_score, new_risk_score) so a
            higher historical risk assessment is never overwritten by a lower subsequent score.
          - 'point_in_time_latest': Deterministic point-in-time tie-breaker matching
            _hydrate_snapshot_risk_scores() in dataset_builder.py:
            (tx_order, assessment_ts, role_priority, bank_priority, assessment_id).
          - 'overwrite': Explicitly replaces risk_score with the new score.
        Returns the resulting node['risk_score'].
        """
        acc_id = str(account_id or "").strip()
        bank_norm = str(bank or "SBI").strip().upper()
        agg_mode = str(aggregation or "max").strip().lower()
        new_score = round(max(0.0, min(100.0, float(risk_score or 0.0))), 2)

        with self._lock:
            if not self.graph.has_node(acc_id):
                self.add_account_node(
                    acc_id,
                    bank_norm,
                    risk_score=new_score,
                    propagated_risk=propagated_risk if propagated_risk is not None else 0.0,
                    timestamp=timestamp,
                    preserve_max_risk=False,
                )
                if assessment_sort_key is not None:
                    self._latest_assessment_keys[acc_id] = assessment_sort_key
                return float(self.graph.nodes[acc_id]["risk_score"])

            node = self.graph.nodes[acc_id]
            if timestamp is not None:
                node["last_seen"] = timestamp

            existing_risk = float(node.get("risk_score", 0.0) or 0.0)
            existing_max = float(node.get("max_risk_score", existing_risk) or 0.0)
            node["max_risk_score"] = round(max(existing_max, existing_risk, new_score), 2)

            if agg_mode == "max":
                node["latest_risk_score"] = new_score
                node["risk_score"] = round(max(existing_risk, new_score), 2)
            elif agg_mode == "point_in_time_latest":
                prev_key = self._latest_assessment_keys.get(acc_id)
                if assessment_sort_key is None or prev_key is None or assessment_sort_key >= prev_key:
                    if assessment_sort_key is not None:
                        self._latest_assessment_keys[acc_id] = assessment_sort_key
                    node["latest_risk_score"] = new_score
                    node["risk_score"] = new_score
            elif agg_mode == "overwrite":
                node["latest_risk_score"] = new_score
                node["risk_score"] = new_score
            else:
                raise ValueError(f"Unsupported risk_score aggregation mode: {aggregation!r}")

            if propagated_risk is not None:
                new_prop = round(max(0.0, min(100.0, float(propagated_risk))), 2)
                existing_prop = float(node.get("propagated_risk", 0.0) or 0.0)
                if agg_mode == "max":
                    node["propagated_risk"] = round(max(existing_prop, new_prop), 2)
                else:
                    node["propagated_risk"] = new_prop

            return float(node["risk_score"])

    def hydrate_from_databases(
        self,
        conns: Optional[Dict[str, Any]] = None,
        limit_per_bank: int = 10000,
        risk_aggregation: str = "max",
        cutoff_ts: Optional[datetime] = None,
        custom_tx_rows_by_bank: Optional[Dict[str, List[Tuple[Any, ...]]]] = None,
        custom_assessment_rows_by_bank: Optional[Dict[str, List[Tuple[Any, ...]]]] = None,
    ) -> Dict[str, Any]:
        """
        Deterministically hydrates transactions and account behavioural risk_assessments
        from PostgreSQL bank databases (or supplied custom rows for isolated testing)
        under self._lock.

        Supports:
          - risk_aggregation='max' (default): Aggregates MAX(final_risk_score) across all
            eligible historical assessments per account so higher historical risk scores are
            never overwritten by lower subsequent assessments.
          - risk_aggregation='point_in_time_latest': Selects the latest eligible assessment per
            account using the exact deterministic tie-breaker from dataset_builder.py:
            (tx_order[tx_id], assessment_ts, 1 if role == 'SENDER' else 0, BANK_PRIORITY[bank], assessment_id).
        """
        bank_priority = {"SBI": 1, "AXIS": 2, "IOB": 3}
        agg_mode = str(risk_aggregation or "max").strip().lower()
        if agg_mode not in ("max", "point_in_time_latest"):
            raise ValueError(
                f"Invalid risk_aggregation '{risk_aggregation}'; expected 'max' or 'point_in_time_latest'."
            )

        with self._lock:
            tx_rows_by_bank: Dict[str, List[Tuple[Any, ...]]] = {}
            if custom_tx_rows_by_bank is not None:
                tx_rows_by_bank = custom_tx_rows_by_bank
            else:
                try:
                    from simulator.db_connection import BANK_NAMES, get_bank_connection
                    for b_name in BANK_NAMES:
                        conn = conns.get(b_name) if (conns and b_name in conns) else get_bank_connection(b_name)
                        close_after = not (conns and b_name in conns)
                        try:
                            with conn.cursor() as cur:
                                cur.execute(
                                    "SELECT transaction_id, sender_account_id, receiver_account_id, "
                                    "sender_bank, receiver_bank, amount, transaction_type, "
                                    "transaction_timestamp, recipient_is_new, transaction_status "
                                    "FROM transactions ORDER BY transaction_timestamp ASC, transaction_id ASC LIMIT %s",
                                    (int(limit_per_bank),),
                                )
                                tx_rows_by_bank[b_name] = cur.fetchall()
                        finally:
                            if close_after and conn and not getattr(conn, "closed", True):
                                conn.close()
                except Exception as exc:
                    logger.warning("[Graph Hydrate] Transaction fetch warning: %s", exc)

            # Collect and sort all fetched transactions chronologically
            normalized_txs: List[Tuple[datetime, str, Dict[str, Any]]] = []
            for b_name, rows in tx_rows_by_bank.items():
                for r in rows:
                    if len(r) < 10:
                        continue
                    tx_id = str(r[0]).strip()
                    sender_id = str(r[1]).strip()
                    receiver_id = str(r[2]).strip()
                    s_bank = str(r[3] or b_name).strip().upper()
                    r_bank = str(r[4] or b_name).strip().upper()
                    amt = float(r[5] or 1000.0)
                    tx_type = str(r[6] or "UPI").strip().upper()
                    ts_dt = _parse_strict_timestamp(r[7], field_name="transaction_timestamp")
                    if cutoff_ts is not None and ts_dt > cutoff_ts:
                        continue
                    recip_new = bool(r[8])
                    status = str(r[9] or "COMPLETED").strip().upper()
                    tx_payload = {
                        "transaction_id": tx_id,
                        "sender_account_id": sender_id,
                        "receiver_account_id": receiver_id,
                        "sender_bank": s_bank,
                        "receiver_bank": r_bank,
                        "amount": amt,
                        "transaction_type": tx_type,
                        "transaction_timestamp": ts_dt,
                        "recipient_is_new": recip_new,
                        "transaction_status": status,
                    }
                    normalized_txs.append((ts_dt, tx_id, tx_payload))

            normalized_txs.sort(
                key=lambda item: (
                    item[0],
                    item[1],
                    item[2]["sender_account_id"],
                    item[2]["receiver_account_id"],
                )
            )
            for _, _, tx_payload in normalized_txs:
                self.add_transaction_edge(tx_payload)

            # Build deterministic transaction order index across the active graph
            ordered_graph_txs = sorted(
                self.transactions_by_id.values(),
                key=lambda rec: (
                    rec["timestamp"],
                    str(rec["transaction_id"]),
                    str(rec["sender_account_id"]),
                    str(rec["receiver_account_id"]),
                ),
            )
            tx_order_map: Dict[str, int] = {
                str(rec["transaction_id"]): idx for idx, rec in enumerate(ordered_graph_txs)
            }
            eligible_tx_ids: Set[str] = set(tx_order_map.keys())

            # Fetch risk_assessments rows
            assessment_rows_by_bank: Dict[str, List[Tuple[Any, ...]]] = {}
            if custom_assessment_rows_by_bank is not None:
                assessment_rows_by_bank = custom_assessment_rows_by_bank
            elif eligible_tx_ids:
                tx_id_list = sorted(eligible_tx_ids)
                try:
                    from simulator.db_connection import BANK_NAMES, get_bank_connection
                    for b_name in BANK_NAMES:
                        conn = conns.get(b_name) if (conns and b_name in conns) else get_bank_connection(b_name)
                        close_after = not (conns and b_name in conns)
                        try:
                            with conn.cursor() as cur:
                                cur.execute(
                                    "SELECT assessment_id, transaction_id, account_id, bank_name, role, "
                                    "final_risk_score, assessment_timestamp "
                                    "FROM risk_assessments WHERE transaction_id = ANY(%s)",
                                    (tx_id_list,),
                                )
                                assessment_rows_by_bank[b_name] = cur.fetchall()
                        finally:
                            if close_after and conn and not getattr(conn, "closed", True):
                                conn.close()
                except Exception as exc:
                    logger.warning("[Graph Hydrate] Risk assessment fetch warning: %s", exc)

            total_assessments_fetched = sum(len(v) for v in assessment_rows_by_bank.values())
            eligible_assessments = 0
            excluded_post_cutoff = 0
            excluded_ineligible_tx = 0

            # Track both deterministic latest key and maximum score per account
            latest_for_account: Dict[str, Tuple[Tuple[int, datetime, int, int, str], float]] = {}
            max_for_account: Dict[str, Tuple[Tuple[float, int, datetime, int, int, str], float]] = {}

            for b_name, rows in assessment_rows_by_bank.items():
                expected_bank = str(b_name).strip().upper()
                for raw_row in rows:
                    if len(raw_row) < 7:
                        raise ValueError(f"Expected 7 columns in risk_assessments row, got {len(raw_row)}.")
                    raw_aid, raw_txid, raw_acc, raw_bank, raw_role, raw_score, raw_ts = raw_row[:7]

                    if raw_aid is None or isinstance(raw_aid, bool) or not str(raw_aid).strip():
                        raise ValueError(f"Invalid assessment_id: {raw_aid!r}")
                    aid = str(raw_aid).strip()

                    tx_id = "" if raw_txid is None else str(raw_txid).strip()
                    if not tx_id:
                        raise ValueError(f"Empty transaction_id in assessment {aid}")

                    acc_id = "" if raw_acc is None else str(raw_acc).strip()
                    if not acc_id:
                        raise ValueError(f"Empty account_id in assessment {aid}")

                    row_bank = "" if raw_bank is None else str(raw_bank).strip().upper()
                    if not row_bank or row_bank != expected_bank:
                        raise ValueError(
                            f"Bank mismatch in assessment {aid}: got {raw_bank!r}, expected {expected_bank!r}"
                        )

                    role_str = "" if raw_role is None else str(raw_role).strip().upper()
                    if role_str not in {"SENDER", "RECEIVER"}:
                        raise ValueError(f"Invalid role {raw_role!r} in assessment {aid}")

                    if raw_score is None or isinstance(raw_score, bool):
                        raise ValueError(f"Invalid final_risk_score {raw_score!r} in assessment {aid}")
                    score = float(raw_score)
                    if math.isnan(score) or math.isinf(score) or score < 0.0 or score > 100.0:
                        raise ValueError(f"Out-of-range final_risk_score {score!r} in assessment {aid}")

                    a_ts = _parse_strict_timestamp(raw_ts, field_name="assessment_timestamp")

                    if eligible_tx_ids and tx_id not in eligible_tx_ids:
                        excluded_ineligible_tx += 1
                        continue
                    if cutoff_ts is not None and a_ts > cutoff_ts:
                        excluded_post_cutoff += 1
                        continue

                    eligible_assessments += 1
                    if not self.graph.has_node(acc_id):
                        continue

                    det_key = (
                        int(tx_order_map.get(tx_id, -1)),
                        a_ts,
                        1 if role_str == "SENDER" else 0,
                        int(bank_priority.get(row_bank, 99)),
                        aid,
                    )
                    prev_latest = latest_for_account.get(acc_id)
                    if prev_latest is None or det_key > prev_latest[0]:
                        latest_for_account[acc_id] = (det_key, score)

                    max_key = (score, *det_key)
                    prev_max = max_for_account.get(acc_id)
                    if prev_max is None or max_key > prev_max[0]:
                        max_for_account[acc_id] = (max_key, score)

            if total_assessments_fetched > 0 or custom_assessment_rows_by_bank is not None:
                for n in self.graph.nodes():
                    self.graph.nodes[n]["risk_score"] = 0.0
                    self.graph.nodes[n]["max_risk_score"] = 0.0
                    self.graph.nodes[n]["latest_risk_score"] = 0.0
                self._latest_assessment_keys.clear()

                for acc_id in sorted(set(latest_for_account.keys()) | set(max_for_account.keys())):
                    latest_key, latest_val = latest_for_account[acc_id]
                    _, max_val = max_for_account[acc_id]
                    self._latest_assessment_keys[acc_id] = latest_key
                    node = self.graph.nodes[acc_id]
                    node["latest_risk_score"] = round(float(latest_val), 2)
                    node["max_risk_score"] = round(float(max_val), 2)
                    if agg_mode == "max":
                        node["risk_score"] = round(float(max_val), 2)
                    else:
                        node["risk_score"] = round(float(latest_val), 2)

            return {
                "risk_aggregation": agg_mode,
                "nodes_in_graph": self.graph.number_of_nodes(),
                "edges_in_graph": self.graph.number_of_edges(),
                "eligible_tx_count": len(eligible_tx_ids),
                "rows_fetched": total_assessments_fetched,
                "rows_eligible": eligible_assessments,
                "rows_excluded_post_cutoff": excluded_post_cutoff,
                "rows_excluded_ineligible_tx": excluded_ineligible_tx,
                "accounts_hydrated": len(latest_for_account),
            }

    def _recompute_edge_attributes(self, sender_id: str, receiver_id: str) -> Dict[str, Any]:
        """
        Recomputes the standardized edge attributes on (sender_id, receiver_id)
        from the chronologically sorted per-edge transaction list.
        """
        tx_records = self.edge_transactions.get((sender_id, receiver_id), [])
        if not tx_records:
            return {}

        tx_records.sort(key=lambda r: (r["timestamp"], str(r["transaction_id"])))
        latest = tx_records[-1]
        first = tx_records[0]

        tx_count = len(tx_records)
        total_amount = round(sum(float(r["amount"]) for r in tx_records), 2)
        valid_dwells = [
            float(r["dwell_time_seconds"])
            for r in tx_records
            if float(r["dwell_time_seconds"]) >= 0.0
        ]
        min_dwell_time_seconds = min(valid_dwells) if valid_dwells else -1.0
        short_dwell_tx_count = sum(
            1 for r in tx_records if 0.0 <= float(r["dwell_time_seconds"]) <= 120.0
        )
        rapid_fwd_tx_count = sum(
            1 for r in tx_records if 0.0 <= float(r["dwell_time_seconds"]) < 60.0
        )
        has_rapid_forward = bool(rapid_fwd_tx_count > 0)
        ever_recipient_is_new = any(bool(r["recipient_is_new"]) for r in tx_records)
        monitoring_tx_count = sum(
            1 for r in tx_records if str(r["status"]).upper() == "MONITORING"
        )
        any_cross_bank = any(bool(r["is_cross_bank"]) for r in tx_records)
        agg_status = "MONITORING" if monitoring_tx_count > 0 else str(latest["status"])

        edge_data = {
            # Standardized Multi-Transaction Attributes (11 fields)
            "tx_records": list(tx_records),
            "tx_count": tx_count,
            "total_amount": total_amount,
            "min_dwell_time_seconds": min_dwell_time_seconds,
            "short_dwell_tx_count": short_dwell_tx_count,
            "rapid_fwd_tx_count": rapid_fwd_tx_count,
            "has_rapid_forward": has_rapid_forward,
            "ever_recipient_is_new": ever_recipient_is_new,
            "monitoring_tx_count": monitoring_tx_count,
            "first_timestamp": first["timestamp"],
            "last_timestamp": latest["timestamp"],
            # Backward-Compatible Legacy Attributes
            "transaction_id": latest["transaction_id"],
            "amount": float(latest["amount"]),
            "timestamp": latest["timestamp"],
            "transaction_type": latest["transaction_type"],
            "is_cross_bank": any_cross_bank,
            "sender_bank": latest["sender_bank"],
            "receiver_bank": latest["receiver_bank"],
            "sender_account_id": sender_id,
            "receiver_account_id": receiver_id,
            "sender_account": sender_id,
            "receiver_account": receiver_id,
            "location": latest.get("location", "Chennai"),
            "device_ip": latest.get("device_ip", "Mobile"),
            "recipient_is_new": bool(latest["recipient_is_new"]),
            "status": agg_status,
            "dwell_time_seconds": float(latest["dwell_time_seconds"]),
        }

        self.graph.add_edge(sender_id, receiver_id, **edge_data)
        return edge_data

    def add_transaction_edge(self, tx_dict: dict, strict_dedup: bool = False) -> float:
        """
        Adds a directed transaction edge from sender to receiver.
        Validates all 10 identity/feature fields, deduplicates cross-bank records safely,
        preserves individual transactions per edge, and maintains standardized edge summaries.
        Returns calculated dwell_time_seconds for this transaction.
        """
        with self._lock:
            norm = _validate_and_normalize_tx_record(
                tx_dict,
                expected_tz_aware=self._tz_aware_policy,
            )
            ts = norm["timestamp"]
            if self._tz_aware_policy is None:
                self._tz_aware_policy = (
                    ts.tzinfo is not None and ts.tzinfo.utcoffset(ts) is not None
                )

            tx_id = norm["transaction_id"]
            sender_id = norm["sender_account_id"]
            receiver_id = norm["receiver_account_id"]
            sender_bank = norm["sender_bank"]
            receiver_bank = norm["receiver_bank"]

            # 10-Field Cross-Bank Duplicate Check
            if tx_id in self.transactions_by_id:
                existing = self.transactions_by_id[tx_id]
                mismatches = _compare_duplicate_tx_records(existing, norm)
                if mismatches:
                    conflict_entry = {
                        "transaction_id": tx_id,
                        "mismatched_fields": mismatches,
                        "existing": dict(existing),
                        "incoming": dict(norm),
                    }
                    self.dedup_conflicts.append(conflict_entry)
                    logger.warning(
                        "Cross-bank duplicate conflict detected for tx %s: %s",
                        tx_id,
                        mismatches,
                    )
                    if strict_dedup:
                        raise ValueError(
                            f"Cross-bank duplicate conflict for transaction_id={tx_id}: {mismatches}"
                        )
                    return float(existing.get("dwell_time_seconds", -1.0))

                self.dedup_skipped_count += 1
                return float(existing.get("dwell_time_seconds", -1.0))

            # Ensure endpoint nodes exist
            self.add_account_node(sender_id, sender_bank, timestamp=ts)
            self.add_account_node(receiver_id, receiver_bank, timestamp=ts)

            # Calculate dwell time on sender (seconds since sender's latest prior inflow)
            dwell_time_sec = -1.0
            if sender_id in self.account_latest_inflow:
                prev_inflow_ts = self.account_latest_inflow[sender_id]
                if ts >= prev_inflow_ts:
                    dwell_time_sec = (ts - prev_inflow_ts).total_seconds()

            # Update receiver's latest inflow timestamp monotonically
            if receiver_id not in self.account_latest_inflow or ts >= self.account_latest_inflow[receiver_id]:
                self.account_latest_inflow[receiver_id] = ts

            tx_record = {
                **norm,
                "sender_account": sender_id,
                "receiver_account": receiver_id,
                "dwell_time_seconds": dwell_time_sec,
            }

            is_new_edge = not self.graph.has_edge(sender_id, receiver_id)
            self.edge_transactions[(sender_id, receiver_id)].append(tx_record)
            if is_new_edge:
                self._topology_version += 1

            self._recompute_edge_attributes(sender_id, receiver_id)
            self.transactions_by_id[tx_id] = tx_record

            if norm["status"] in ("MONITORING", "UNDER_REVIEW"):
                self.monitored_transactions.add(tx_id)

            # Rolling window cleanup if exceeds max_history
            if len(self.transactions_by_id) > self.max_history:
                oldest_id = next(iter(self.transactions_by_id))
                del self.transactions_by_id[oldest_id]

            return dwell_time_sec

    def get_edge_transaction_records(self, sender_id: str, receiver_id: str) -> List[Dict[str, Any]]:
        """Returns a copy of all individual deduplicated transaction records on (sender_id, receiver_id)."""
        with self._lock:
            return [dict(r) for r in self.edge_transactions.get((sender_id, receiver_id), [])]

    def set_account_monitoring(self, account_id: str, is_monitored: bool) -> bool:
        """
        Explicitly sets or clears account-level monitoring state.
        Account monitoring is never inferred implicitly from transaction status.
        """
        strict_flag = _parse_strict_bool(is_monitored, field_name="is_monitored")
        with self._lock:
            if not self.graph.has_node(account_id):
                return False
            if strict_flag:
                self.monitored_accounts.add(account_id)
                self.graph.nodes[account_id]["is_monitored"] = True
            else:
                self.monitored_accounts.discard(account_id)
                self.graph.nodes[account_id]["is_monitored"] = False
            return True

    def resolve_transaction_monitoring(self, tx_id: str, new_status: str = "COMPLETED") -> bool:
        """
        Updates an individual transaction's status (e.g. from MONITORING to COMPLETED)
        and recomputes the edge's monitoring_tx_count and aggregated status without
        mutating account-level is_monitored.
        """
        norm_status = str(new_status or "").strip().upper()
        if not norm_status:
            raise ValueError(f"Invalid new_status for resolve_transaction_monitoring: {new_status!r}")

        with self._lock:
            if tx_id not in self.transactions_by_id:
                return False

            tx_rec = self.transactions_by_id[tx_id]
            tx_rec["status"] = norm_status
            if norm_status in ("MONITORING", "UNDER_REVIEW"):
                self.monitored_transactions.add(tx_id)
            else:
                self.monitored_transactions.discard(tx_id)

            u = tx_rec["sender_account_id"]
            v = tx_rec["receiver_account_id"]
            for edge_rec in self.edge_transactions.get((u, v), []):
                if edge_rec.get("transaction_id") == tx_id:
                    edge_rec["status"] = norm_status
            self._recompute_edge_attributes(u, v)
            return True

    def update_transaction_status(self, tx_id: str, new_status: str):
        """
        Updates the lifecycle status of a transaction record and its incident edge,
        and marks flow_stopped/funds_controlled if halted. Does not conflate transaction
        status with account-level is_monitored.
        """
        norm_status = str(new_status or "").strip().upper()
        with self._lock:
            is_stopped = norm_status in ("HONEYPOT", "UNDER_REVIEW", "RESTRICTED", "FROZEN")
            if tx_id in self.transactions_by_id:
                tx_rec = self.transactions_by_id[tx_id]
                tx_rec["status"] = norm_status
                tx_rec["flow_stopped"] = is_stopped
                if norm_status in ("MONITORING", "UNDER_REVIEW"):
                    self.monitored_transactions.add(tx_id)
                else:
                    self.monitored_transactions.discard(tx_id)

                u = tx_rec["sender_account_id"]
                v = tx_rec["receiver_account_id"]
                for edge_rec in self.edge_transactions.get((u, v), []):
                    if edge_rec.get("transaction_id") == tx_id:
                        edge_rec["status"] = norm_status
                        edge_rec["flow_stopped"] = is_stopped

                edge_data = self._recompute_edge_attributes(u, v)
                if edge_data and is_stopped:
                    self.graph.edges[u, v]["flow_stopped"] = True
                    if self.graph.has_node(v):
                        self.graph.nodes[v]["funds_controlled"] = True
                        if norm_status == "FROZEN":
                            self.graph.nodes[v]["is_frozen"] = True

    def get_pagerank_scores(self, alpha: float = 0.85, max_iter: int = 100) -> Dict[str, float]:
        """Returns topology-version cached PageRank scores for the current graph."""
        with self._lock:
            if self.graph.number_of_nodes() == 0:
                return {}
            cache_key = (self._topology_version, float(alpha), int(max_iter))
            if cache_key not in self._pagerank_cache:
                try:
                    scores = nx.pagerank(self.graph, alpha=alpha, max_iter=max_iter)
                except Exception:
                    scores = {n: 0.0 for n in self.graph.nodes()}
                self._pagerank_cache = {cache_key: scores}
            return dict(self._pagerank_cache[cache_key])

    def get_cycle_nodes(self, mode: str = "scc", max_cycle_len: int = 6) -> Set[str]:
        """
        Returns topology-version cached cycle-participating nodes.
        mode='scc': strongly connected components of size >= 2 (or self-loops).
        mode='bounded': simple directed cycles of length <= max_cycle_len.
        """
        norm_mode = str(mode or "scc").strip().lower()
        with self._lock:
            if self.graph.number_of_nodes() == 0:
                return set()
            cache_key = (self._topology_version, norm_mode, int(max_cycle_len))
            if cache_key not in self._cycle_cache:
                cycle_nodes: Set[str] = set()
                try:
                    for scc in nx.strongly_connected_components(self.graph):
                        if len(scc) >= 2:
                            if norm_mode == "scc":
                                cycle_nodes.update(scc)
                            else:
                                sub = self.graph.subgraph(scc)
                                for cyc in nx.simple_cycles(sub, length_bound=max_cycle_len):
                                    if 2 <= len(cyc) <= max_cycle_len:
                                        cycle_nodes.update(cyc)
                except Exception:
                    pass
                self._cycle_cache = {cache_key: cycle_nodes}
            return set(self._cycle_cache[cache_key])

    def get_connected_subgraph(self, account_id: str, depth: int = 2) -> nx.DiGraph:
        """
        Extracts the connected multi-hop ego subgraph around an account up to `depth` hops (inbound and outbound).
        """
        with self._lock:
            if not self.graph.has_node(account_id):
                return nx.DiGraph()

            visited_nodes = {account_id}
            current_layer = {account_id}

            for _ in range(depth):
                next_layer = set()
                for n in current_layer:
                    successors = set(self.graph.successors(n))
                    predecessors = set(self.graph.predecessors(n))
                    next_layer.update(successors | predecessors)
                next_layer -= visited_nodes
                visited_nodes.update(next_layer)
                current_layer = next_layer
                if not current_layer:
                    break

            return self.graph.subgraph(visited_nodes).copy()

    def extract_chains_around_account(self, account_id: str, max_depth: int = 3) -> List[List[Dict[str, Any]]]:
        """
        Discovers all forward & backward multi-hop money flow chains involving the account:
        e.g. [X -> A -> B -> C -> D]
        """
        with self._lock:
            if not self.graph.has_node(account_id):
                return []

            chains = []

            # Find all simple paths of length >= 2 in the local neighbourhood
            sub = self.get_connected_subgraph(account_id, depth=max_depth)

            # Identify roots (in-degree = 0) and leaves (out-degree = 0)
            roots = [n for n in sub.nodes if sub.in_degree(n) == 0]
            leaves = [n for n in sub.nodes if sub.out_degree(n) == 0]

            if not roots:
                roots = list(sub.nodes)[:6]
            if not leaves:
                leaves = list(sub.nodes)[:6]

            for r in roots:
                for l in leaves:
                    if r != l:
                        try:
                            for path in nx.all_simple_paths(sub, source=r, target=l, cutoff=max_depth):
                                if account_id in path and len(path) >= 2:
                                    chain_edges = []
                                    for i in range(len(path) - 1):
                                        u, v = path[i], path[i + 1]
                                        e_data = sub.get_edge_data(u, v, default={})
                                        chain_edges.append({
                                            "from_account": u,
                                            "to_account": v,
                                            "sender_bank": sub.nodes[u].get("bank", ""),
                                            "receiver_bank": sub.nodes[v].get("bank", ""),
                                            "amount": e_data.get("amount", 0),
                                            "transaction_id": e_data.get("transaction_id", ""),
                                            "status": e_data.get("status", "COMPLETED"),
                                            "dwell_time_seconds": e_data.get("dwell_time_seconds", -1),
                                        })
                                    chains.append(chain_edges)
                        except Exception:
                            continue

            # Return unique chains limited to top 10 longest
            chains.sort(key=lambda c: len(c), reverse=True)
            return chains[:10]

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Returns topological summary metrics of the active transaction graph."""
        with self._lock:
            num_nodes = self.graph.number_of_nodes()
            num_edges = self.graph.number_of_edges()
            density = nx.density(self.graph) if num_nodes > 1 else 0.0

            return {
                "total_accounts_in_graph": num_nodes,
                "total_transactions_in_graph": num_edges,
                "monitored_accounts_count": len(self.monitored_accounts),
                "monitored_transactions_count": len(self.monitored_transactions),
                "graph_density": round(density, 6),
                "is_directed": True,
            }


# Singleton Global Graph Instance
GLOBAL_NETWORK_GRAPH = TransactionNetworkGraph()
