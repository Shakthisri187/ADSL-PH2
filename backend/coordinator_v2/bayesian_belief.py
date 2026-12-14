"""
Sequential Per-Account Bayesian Belief & Confidence Engine (Stage 5).
Maintains Beta(alpha, beta) posterior over P(account is money mule), updated
incrementally from:
  1. transaction observations (bank + stacking meta signals)
  2. device match / shared-device correlation signals
  3. honeypot / shadow-ledger onward routing observations
  4. analyst feedback labels (confirmed mule, genuine, inconclusive)
Backed by CENTRAL.account_bayesian_beliefs + thread-safe in-memory cache.
"""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from adsl_core.db import get_conn

PRIOR_ALPHA = 1.0
PRIOR_BETA = 19.0  # 5% baseline prior belief (alpha / (alpha + beta))


def _beta_stats(alpha: float, beta: float) -> tuple[float, float]:
    a = max(0.1, float(alpha))
    b = max(0.1, float(beta))
    tot = a + b
    mean = a / tot
    std = math.sqrt((a * b) / ((tot * tot) * (tot + 1.0)))
    # Precision-based confidence strictly in [0, 1]; uniform/prior(20) ~ 0.05..0.90+ as evidence grows
    eff_n = max(0.0, tot - (PRIOR_ALPHA + PRIOR_BETA))
    precision_conf = 1.0 - math.exp(-eff_n / 6.0)
    spread_conf = max(0.0, min(1.0, 1.0 - 2.0 * std))
    conf = round(float(max(0.0, min(1.0, 0.5 * precision_conf + 0.5 * spread_conf * (1.0 - math.exp(-eff_n / 3.0))))), 6)
    return round(float(mean), 6), conf


class BayesianBeliefTracker:
    """Thread-safe sequential Beta posterior tracker persisted in CENTRAL PostgreSQL."""

    def __init__(self):
        self._lock = threading.RLock()
        self._cache: Dict[str, Dict[str, Any]] = {}

    def get_belief(self, account_token: str, bank_name: str = "SBI") -> Dict[str, Any]:
        with self._lock:
            if account_token in self._cache:
                return dict(self._cache[account_token])

        with get_conn("CENTRAL") as c_conn:
            with c_conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT alpha, beta, belief_mean, belief_confidence, predicted_role, evidence_count, evidence_log
                    FROM account_bayesian_beliefs
                    WHERE account_token = %s
                    """,
                    (account_token,),
                )
                row = cur.fetchone()
        if row:
            state = {
                "account_token": account_token,
                "bank_name": bank_name.upper(),
                "alpha": float(row[0]),
                "beta": float(row[1]),
                "belief": float(row[2]),
                "confidence": float(row[3]),
                "predicted_role": str(row[4]),
                "evidence_count": int(row[5]),
                "evidence_log": list(row[6] or []),
            }
        else:
            mean, conf = _beta_stats(PRIOR_ALPHA, PRIOR_BETA)
            state = {
                "account_token": account_token,
                "bank_name": bank_name.upper(),
                "alpha": PRIOR_ALPHA,
                "beta": PRIOR_BETA,
                "belief": mean,
                "confidence": conf,
                "predicted_role": "normal",
                "evidence_count": 0,
                "evidence_log": [],
            }
        with self._lock:
            self._cache[account_token] = dict(state)
        return state

    def update_belief(
        self,
        *,
        account_token: str,
        bank_name: str,
        evidence_type: str,
        strength: float = 1.0,
        predicted_role: Optional[str] = None,
        evidence_ref: Optional[str] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """
        Sequentially updates Beta(alpha, beta) posterior from one new piece of evidence.
        evidence_type:
          - 'transaction': strength in [0, 1] interpreted as likelihood P(e|mule)
          - 'device_match': shared high-risk device/IP correlation in [0, 1]
          - 'honeypot_observation': direct shadow-ledger/trap signal in [0, 1]
          - 'analyst_label': positive (>0.5 -> confirmed mule) or negative (<0.5 -> genuine)
        """
        st = self.get_belief(account_token, bank_name=bank_name)
        alpha = float(st["alpha"])
        beta = float(st["beta"])
        etype = evidence_type.strip().lower()
        val = max(0.0, min(1.0, float(strength)))

        if etype == "transaction":
            # Soft pseudo-count likelihood update bounded to weight=1.0 per single tx
            alpha += val * 1.0
            beta += (1.0 - val) * 0.8
        elif etype == "device_match":
            if val > 0.0:
                alpha += val * 2.0
            else:
                beta += 0.25
        elif etype == "honeypot_observation":
            alpha += max(1.5, val * 5.0)
        elif etype == "analyst_label":
            if val >= 0.8:
                alpha += 8.0
            elif val >= 0.55:
                alpha += 3.5
            elif val <= 0.2:
                beta += 8.0
            elif val <= 0.45:
                beta += 3.5
            else:
                # Inconclusive analyst feedback -> gently attenuate overconfidence without biasing direction
                alpha = max(1.0, alpha * 0.92)
                beta = max(1.0, beta * 0.92)
        else:
            alpha += val * 0.5
            beta += (1.0 - val) * 0.5

        mean, conf = _beta_stats(alpha, beta)
        role = predicted_role if predicted_role in ("mule", "victim", "unwitting", "normal") else st["predicted_role"]
        ev_count = int(st["evidence_count"]) + 1
        ev_log: List[Dict[str, Any]] = list(st["evidence_log"][-19:])
        ev_log.append(
            {
                "type": etype,
                "strength": round(val, 4),
                "ref": evidence_ref,
                "belief_after": mean,
                "ts": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            }
        )

        updated = {
            "account_token": account_token,
            "bank_name": bank_name.upper(),
            "alpha": round(alpha, 6),
            "beta": round(beta, 6),
            "belief": mean,
            "confidence": conf,
            "predicted_role": role,
            "evidence_count": ev_count,
            "evidence_log": ev_log,
        }

        with self._lock:
            self._cache[account_token] = dict(updated)

        if persist:
            with get_conn("CENTRAL") as c_conn:
                with c_conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO account_bayesian_beliefs (
                            account_token, bank_name, alpha, beta, belief_mean,
                            belief_confidence, predicted_role, evidence_count, evidence_log, updated_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, CURRENT_TIMESTAMP)
                        ON CONFLICT (account_token) DO UPDATE SET
                            bank_name = EXCLUDED.bank_name,
                            alpha = EXCLUDED.alpha,
                            beta = EXCLUDED.beta,
                            belief_mean = EXCLUDED.belief_mean,
                            belief_confidence = EXCLUDED.belief_confidence,
                            predicted_role = EXCLUDED.predicted_role,
                            evidence_count = EXCLUDED.evidence_count,
                            evidence_log = EXCLUDED.evidence_log,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        (
                            account_token,
                            bank_name.upper(),
                            updated["alpha"],
                            updated["beta"],
                            updated["belief"],
                            updated["confidence"],
                            updated["predicted_role"],
                            updated["evidence_count"],
                            json.dumps(ev_log),
                        ),
                    )
                c_conn.commit()
        return updated


GLOBAL_BELIEF_TRACKER = BayesianBeliefTracker()
