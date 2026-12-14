"""
Adaptive Red Team Bandit / Q-Learning Scenario Selection Policy.
Learns strictly from permitted observable outcomes:
  DETECTED_SUSPICIOUS | MISSED_SUSPICIOUS | FALSE_POSITIVE_GENUINE | SENT_FOR_REVIEW | INCONCLUSIVE
Never reads Blue Team model weights, hidden features, or internal scores.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List

from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables

from .scenarios import SCENARIO_BY_CODE, SCENARIO_CATALOG

OUTCOME_REWARDS = {
    "MISSED_SUSPICIOUS": 1.0,        # Evasion achieved -> prioritize exploring harder variants
    "INCONCLUSIVE": 0.65,            # Induced uncertainty
    "SENT_FOR_REVIEW": 0.45,         # Challenged analyst capacity
    "FALSE_POSITIVE_GENUINE": 0.70,  # Hard genuine example fooled Blue Team
    "DETECTED_SUSPICIOUS": 0.10,     # Caught -> reduce weight slightly & explore others
}


def ensure_policy_rows() -> None:
    initialize_master_phase2_tables()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            for sc in SCENARIO_CATALOG:
                cur.execute(
                    """
                    INSERT INTO red_team_scenario_policies (scenario_code, scenario_name, category)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (scenario_code) DO NOTHING
                    """,
                    (sc["code"], sc["name"], sc["category"]),
                )
        conn.commit()
    finally:
        conn.close()


def get_policy_snapshot() -> List[Dict[str, Any]]:
    ensure_policy_rows()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT scenario_code, scenario_name, category, attempts,
                       detected_count, missed_count, false_positive_count,
                       review_count, inconclusive_count, bandit_weight, q_value, updated_at
                FROM red_team_scenario_policies
                ORDER BY scenario_code ASC
                """
            )
            return [
                {
                    "scenario_code": r[0],
                    "scenario_name": r[1],
                    "category": r[2],
                    "attempts": int(r[3]),
                    "detected_count": int(r[4]),
                    "missed_count": int(r[5]),
                    "false_positive_count": int(r[6]),
                    "review_count": int(r[7]),
                    "inconclusive_count": int(r[8]),
                    "bandit_weight": round(float(r[9]), 4),
                    "q_value": round(float(r[10]), 4),
                    "updated_at": r[11].isoformat() if r[11] else None,
                }
                for r in cur.fetchall()
            ]
    finally:
        conn.close()


def select_scenario_adaptive(
    rng: random.Random,
    target_suspicious_ratio: float = 0.45,
    allowed_codes: List[str] | None = None,
) -> str:
    """
    Bounded UCB1 + genuine/suspicious ratio-balancing scenario selector.
    Explores untested scenarios and shifts toward harder/evasive patterns
    while never collapsing to a single scenario.
    """
    rows = get_policy_snapshot()
    if allowed_codes:
        rows = [r for r in rows if r["scenario_code"] in allowed_codes] or rows

    want_suspicious = rng.random() < target_suspicious_ratio
    if want_suspicious:
        cand = [r for r in rows if r["category"] in ("SUSPICIOUS", "MIXED")] or rows
    else:
        cand = [r for r in rows if r["category"] in ("GENUINE", "MIXED")] or rows

    total_attempts = sum(max(1, r["attempts"]) for r in cand)
    ucb_scores: List[float] = []
    for r in cand:
        n = max(1, r["attempts"])
        exploit = float(r["q_value"]) * float(r["bandit_weight"])
        explore = 0.65 * math.sqrt(math.log(total_attempts + 1) / n)
        ucb_scores.append(max(0.15, exploit + explore))

    return rng.choices([r["scenario_code"] for r in cand], weights=ucb_scores, k=1)[0]


def record_observable_outcome(
    transaction_id: str,
    observable_outcome: str,
    investigation_id: str | None = None,
) -> Dict[str, Any] | None:
    """
    Updates Red Team scenario policy strictly from an observable Blue Team outcome.
    """
    ensure_policy_rows()
    outcome = observable_outcome.upper()
    if outcome not in OUTCOME_REWARDS:
        return None

    reward = OUTCOME_REWARDS[outcome]
    alpha = 0.20

    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT session_id, scenario_code
                FROM red_team_transactions
                WHERE transaction_id = %s
                """,
                (transaction_id,),
            )
            tx_row = cur.fetchone()
            if not tx_row:
                return None
            session_id, scenario_code = tx_row

            cur.execute(
                """
                UPDATE red_team_transactions
                SET observable_outcome = %s,
                    investigation_id = COALESCE(%s, investigation_id)
                WHERE transaction_id = %s
                """,
                (outcome, investigation_id, transaction_id),
            )

            col_inc = {
                "DETECTED_SUSPICIOUS": "detected_count",
                "MISSED_SUSPICIOUS": "missed_count",
                "FALSE_POSITIVE_GENUINE": "false_positive_count",
                "SENT_FOR_REVIEW": "review_count",
                "INCONCLUSIVE": "inconclusive_count",
            }[outcome]

            cur.execute(
                "SELECT attempts, q_value, bandit_weight FROM red_team_scenario_policies WHERE scenario_code = %s",
                (scenario_code,),
            )
            prow = cur.fetchone()
            old_q = float(prow[1]) if prow else 0.5
            old_w = float(prow[2]) if prow else 1.0

            new_q = round(old_q + alpha * (reward - old_q), 4)
            # Bounded adaptation multiplier [0.30, 2.50]
            delta_w = 0.08 if reward >= 0.6 else -0.04
            new_w = round(min(2.50, max(0.30, old_w + delta_w)), 4)

            cur.execute(
                f"""
                UPDATE red_team_scenario_policies
                SET attempts = attempts + 1,
                    {col_inc} = {col_inc} + 1,
                    q_value = %s,
                    bandit_weight = %s,
                    updated_at = CURRENT_TIMESTAMP
                WHERE scenario_code = %s
                """,
                (new_q, new_w, scenario_code),
            )

            cur.execute(
                """
                INSERT INTO red_team_feedback_history (
                    session_id, transaction_id, scenario_code,
                    observable_outcome, reward_signal, policy_weight_after
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (session_id, transaction_id, scenario_code, outcome, reward, new_w),
            )
        conn.commit()
        return {
            "transaction_id": transaction_id,
            "scenario_code": scenario_code,
            "observable_outcome": outcome,
            "reward_signal": reward,
            "q_value": new_q,
            "bandit_weight": new_w,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
