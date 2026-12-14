"""
Phase 5 RL & Contextual Bandit Action Policy Engine:
- Extends RL decisioning with:
  1. LinUCB Contextual Bandit (`LinUCBContextualBandit`)
  2. Gymnasium environment (`ADSLDefenseEnv`) & `stable_baselines3.PPO`
- Discrete Actions: ALLOW, CHALLENGE, WATCH, LIEN, HONEYPOT
- Inputs: Bayesian belief & confidence (sender/receiver), meta probability & conformal label,
  account role ('mule'/'victim'/'unwitting'/'normal'), chain position, log amount, exposure cap util.
- Safety Policy Constraints (never static score thresholds):
  - HONEYPOT permitted ONLY for role='mule' with CONFIDENT_FRAUD conformal label.
  - 'unwitting' accounts NEVER honeypotted; interventions select LIEN + verification / CHALLENGE.
  - 'normal'/'victim' (innocent accounts) NEVER honeypotted.
  - WATCH cannot exceed exposure cap; auto-escalates to LIEN if cap >= 1.0.
- Derived Risk Level comes strictly from (policy_action, conformal_label), never from fixed cutoffs.
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO

ACTION_SPACE = ("ALLOW", "CHALLENGE", "WATCH", "LIEN", "HONEYPOT")
POLICY_STATE_DIM = 13


def build_policy_state_vector(
    *,
    sender_belief: float,
    sender_confidence: float,
    receiver_belief: float,
    receiver_confidence: float,
    meta_prob: float,
    meta_conformal_label: str,
    subject_role: str,
    chain_hop_index: int,
    amount: int,
    exposure_cap_util: float = 0.0,
) -> np.ndarray:
    role = (subject_role or "normal").lower()
    return np.array(
        [
            float(np.clip(sender_belief, 0.0, 1.0)),
            float(np.clip(sender_confidence, 0.0, 1.0)),
            float(np.clip(receiver_belief, 0.0, 1.0)),
            float(np.clip(receiver_confidence, 0.0, 1.0)),
            float(np.clip(meta_prob, 0.0, 1.0)),
            1.0 if meta_conformal_label == "CONFIDENT_FRAUD" else 0.0,
            1.0 if meta_conformal_label == "CONFIDENT_GENUINE" else 0.0,
            1.0 if role == "mule" else 0.0,
            1.0 if role == "unwitting" else 0.0,
            1.0 if role == "victim" else 0.0,
            min(1.0, float(max(0, chain_hop_index)) / 4.0),
            min(1.0, math.log1p(max(0, int(amount))) / 14.5),
            float(np.clip(exposure_cap_util, 0.0, 1.5)),
        ],
        dtype=np.float32,
    )


def compute_eligible_actions(
    *,
    subject_role: str,
    meta_conformal_label: str,
    exposure_cap_util: float = 0.0,
    allow_honeypot: bool = True,
) -> List[int]:
    """
    Safety & role eligibility mask over ACTION_SPACE indices [0..4]:
      - HONEYPOT (4) ONLY eligible if subject_role == 'mule' AND meta_conformal_label == 'CONFIDENT_FRAUD'.
      - 'unwitting' / 'victim' / 'normal' accounts can NEVER be honeypotted.
      - 'unwitting' accounts requiring intervention receive LIEN (+ verification) / CHALLENGE / WATCH.
      - If exposure_cap_util >= 0.95, WATCH (2) is disallowed to enforce hard cap.
    """
    role = (subject_role or "normal").lower()
    eligible = [0, 1, 2, 3]  # ALLOW, CHALLENGE, WATCH, LIEN

    if exposure_cap_util >= 0.95:
        eligible.remove(2)  # Exceeds watch exposure cap

    if role == "normal" and meta_conformal_label == "CONFIDENT_GENUINE":
        # Clear normal/innocent transaction with high conformal genuine certainty
        return [0]

    if allow_honeypot and role == "mule" and meta_conformal_label == "CONFIDENT_FRAUD":
        eligible.append(4)  # HONEYPOT unlocked strictly for confident identified mules

    return eligible


def derive_risk_level_from_policy(policy_action: str, meta_conformal_label: str) -> str:
    """Derives SOC display risk level strictly from policy action + conformal certainty (no numeric score cutoffs)."""
    act = (policy_action or "ALLOW").upper()
    if act == "HONEYPOT":
        return "CRITICAL"
    if act == "LIEN":
        return "HIGH" if meta_conformal_label == "CONFIDENT_FRAUD" else "ELEVATED"
    if act in ("WATCH", "CHALLENGE"):
        return "MONITORED"
    return "MINIMAL" if meta_conformal_label == "CONFIDENT_GENUINE" else "UNCERTAIN"


def compute_policy_reward(
    *,
    action: str,
    true_role: str,  # 'mule' | 'unwitting' | 'victim' | 'normal'
    amount: int,
    chain_hop_index: int = 0,
    extra_ring_accounts_discovered: int = 0,
    exposure_cap_exceeded: bool = False,
) -> float:
    """
    Reward function aligned directly with Phase 5 spec:
    - Rewards: fraud value prevented, extra ring accounts discovered, faster time-to-ring-capture
    - Penalties: user friction, exposure past cap, and any hold/honeypot on innocent ('normal'/'victim') accounts
    """
    val_norm = min(3.0, math.log1p(max(0, int(amount))) / 5.0)
    act = action.upper()
    role = true_role.lower()

    if role in ("normal", "victim"):
        # Innocent / victim fixture: ALLOW cleanly, heavy penalty for hold/honeypot harm & friction
        if act == "ALLOW":
            return 2.0
        if act == "HONEYPOT":
            return -25.0  # Extreme penalty for honeypotting innocent account
        if act == "LIEN":
            return -12.0  # Severe innocent-hold penalty
        if act == "WATCH":
            return -8.0 - (5.0 if exposure_cap_exceeded else 0.0)
        return -2.5  # CHALLENGE mild friction

    if role == "unwitting":
        # Unwitting mule must receive LIEN + verification / CHALLENGE, NEVER HONEYPOT
        if act == "HONEYPOT":
            return -18.0
        if act == "LIEN":
            return 3.0 + val_norm - (0.3 * chain_hop_index)
        if act == "CHALLENGE":
            return 2.2 + 0.5 * val_norm
        if act == "WATCH":
            return (1.2 if not exposure_cap_exceeded else -5.0)
        return -6.0  # Missed unwitting interception

    # True role == 'mule'
    capture_speed_bonus = 2.0 / (1.0 + max(0, chain_hop_index))
    ring_bonus = 2.5 * max(0, extra_ring_accounts_discovered)
    if act == "HONEYPOT":
        return 3.5 + val_norm + ring_bonus + capture_speed_bonus
    if act == "LIEN":
        return 2.5 + val_norm + capture_speed_bonus
    if act == "WATCH":
        return (1.5 + 0.5 * val_norm) - (5.0 if exposure_cap_exceeded else 0.0)
    if act == "CHALLENGE":
        return 0.5
    return -12.0 - val_norm  # Missed active mule


class LinUCBContextualBandit:
    """Disjoint Ridge Contextual Bandit (LinUCB) across all 5 actions."""

    def __init__(self, dim: int = POLICY_STATE_DIM, alpha: float = 0.35):
        self.dim = dim
        self.alpha = alpha
        self.n_actions = len(ACTION_SPACE)
        self.A = [np.eye(dim, dtype=np.float64) for _ in range(self.n_actions)]
        self.b = [np.zeros(dim, dtype=np.float64) for _ in range(self.n_actions)]
        self.counts = np.zeros(self.n_actions, dtype=np.int64)

    def score_actions(self, state: np.ndarray) -> np.ndarray:
        x = state.astype(np.float64)
        scores = np.zeros(self.n_actions, dtype=np.float64)
        for a in range(self.n_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            ucb = self.alpha * math.sqrt(max(0.0, float(x @ A_inv @ x)))
            scores[a] = float(theta @ x) + ucb
        return scores

    def select_action(self, state: np.ndarray, eligible_indices: List[int]) -> Tuple[str, np.ndarray]:
        scores = self.score_actions(state)
        best_idx = max(eligible_indices, key=lambda idx: scores[idx])
        return ACTION_SPACE[best_idx], scores

    def update(self, state: np.ndarray, action_idx: int, reward: float) -> None:
        x = state.astype(np.float64)
        self.A[action_idx] += np.outer(x, x)
        self.b[action_idx] += float(reward) * x
        self.counts[action_idx] += 1

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, A=np.stack(self.A), b=np.stack(self.b), counts=self.counts, alpha=np.array([self.alpha]))

    @classmethod
    def load(cls, path: str) -> "LinUCBContextualBandit":
        data = np.load(path)
        A_arr = data["A"]
        obj = cls(dim=A_arr.shape[1], alpha=float(data["alpha"][0]))
        obj.A = [A_arr[i] for i in range(A_arr.shape[0])]
        obj.b = [data["b"][i] for i in range(data["b"].shape[0])]
        obj.counts = data["counts"]
        return obj


class ADSLDefenseEnv(gym.Env):
    """
    Gymnasium environment for PPO training matching exact ADSL belief/role/conformal states
    and asymmetric fraud-vs-innocent reward structure.
    """

    metadata = {"render_modes": []}

    def __init__(self, seed: int = 202612):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(low=0.0, high=2.0, shape=(POLICY_STATE_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTION_SPACE))
        self._cur_ctx: Dict[str, Any] = {}
        self._cur_obs = np.zeros(POLICY_STATE_DIM, dtype=np.float32)

    def _sample_episode(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        # Weighted mixture: normal (55%), mule (22%), unwitting (13%), victim (10%)
        true_role = str(self.rng.choice(["normal", "mule", "unwitting", "victim"], p=[0.55, 0.22, 0.13, 0.10]))
        chain_hop = int(self.rng.integers(0, 4)) if true_role in ("mule", "unwitting") else 0
        amount = int(self.rng.integers(500, 180000))
        cap_util = float(self.rng.uniform(0.0, 1.15))

        if true_role == "normal":
            meta_p = float(self.rng.beta(1.5, 12.0))
            s_bel = float(self.rng.beta(1.2, 16.0))
            r_bel = float(self.rng.beta(1.2, 16.0))
            conf = float(self.rng.uniform(0.4, 0.95))
            clabel = "CONFIDENT_GENUINE" if meta_p < 0.22 else "UNCERTAIN"
        elif true_role == "victim":
            meta_p = float(self.rng.beta(3.0, 4.0))
            s_bel = float(self.rng.beta(1.5, 12.0))
            r_bel = float(self.rng.beta(6.0, 3.0))
            conf = float(self.rng.uniform(0.3, 0.8))
            clabel = "UNCERTAIN"
        elif true_role == "unwitting":
            meta_p = float(self.rng.beta(5.0, 3.0))
            s_bel = float(self.rng.beta(4.0, 4.0))
            r_bel = float(self.rng.beta(4.5, 4.0))
            conf = float(self.rng.uniform(0.35, 0.85))
            clabel = "CONFIDENT_FRAUD" if meta_p > 0.72 else "UNCERTAIN"
        else:  # mule
            meta_p = float(self.rng.beta(9.0, 2.0))
            s_bel = float(self.rng.beta(7.0, 2.5))
            r_bel = float(self.rng.beta(8.0, 2.0))
            conf = float(self.rng.uniform(0.55, 0.98))
            clabel = "CONFIDENT_FRAUD" if meta_p > 0.60 else "UNCERTAIN"

        obs = build_policy_state_vector(
            sender_belief=s_bel,
            sender_confidence=conf,
            receiver_belief=r_bel,
            receiver_confidence=conf,
            meta_prob=meta_p,
            meta_conformal_label=clabel,
            subject_role=true_role,
            chain_hop_index=chain_hop,
            amount=amount,
            exposure_cap_util=cap_util,
        )
        ctx = {
            "true_role": true_role,
            "clabel": clabel,
            "amount": amount,
            "chain_hop": chain_hop,
            "cap_exceeded": cap_util >= 0.95,
            "ring_nodes": int(self.rng.integers(1, 4)) if true_role == "mule" else 0,
        }
        return obs, ctx

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._cur_obs, self._cur_ctx = self._sample_episode()
        return self._cur_obs, {}

    def step(self, action: int):
        act_str = ACTION_SPACE[int(action)]
        c = self._cur_ctx
        extra_rings = c["ring_nodes"] if (act_str == "HONEYPOT" and c["true_role"] == "mule" and c["clabel"] == "CONFIDENT_FRAUD") else 0
        reward = compute_policy_reward(
            action=act_str,
            true_role=c["true_role"],
            amount=c["amount"],
            chain_hop_index=c["chain_hop"],
            extra_ring_accounts_discovered=extra_rings,
            exposure_cap_exceeded=c["cap_exceeded"],
        )
        next_obs, next_ctx = self._sample_episode()
        self._cur_obs, self._cur_ctx = next_obs, next_ctx
        return next_obs, float(reward), True, False, {"action": act_str}


class CoordinatorPolicyManager:
    """Thread-safe runtime decision selector supporting PPO (stable-baselines3) and LinUCB Bandit."""

    def __init__(self, prefer_mode: str = "ppo"):
        self._lock = threading.RLock()
        self.prefer_mode = prefer_mode
        self.bandit = LinUCBContextualBandit()
        self.ppo_model: Optional[PPO] = None
        self.bandit_loaded = False
        self.ppo_loaded = False
        self._try_load()

    def _dir(self) -> str:
        return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "coordinator_v2"))

    def _try_load(self) -> None:
        d = self._dir()
        bp = os.path.join(d, "bandit_policy.npz")
        pp = os.path.join(d, "ppo_policy.zip")
        if os.path.exists(bp):
            try:
                self.bandit = LinUCBContextualBandit.load(bp)
                self.bandit_loaded = True
            except Exception:
                self.bandit_loaded = False
        if os.path.exists(pp):
            try:
                self.ppo_model = PPO.load(pp, device="cpu")
                self.ppo_loaded = True
            except Exception:
                self.ppo_loaded = False

    def reload(self) -> None:
        with self._lock:
            self._try_load()

    def choose_action(
        self,
        *,
        sender_belief: float,
        sender_confidence: float,
        receiver_belief: float,
        receiver_confidence: float,
        meta_prob: float,
        meta_conformal_label: str,
        sender_role: str,
        receiver_role: str,
        chain_hop_index: int,
        amount: int,
        exposure_cap_util: float = 0.0,
        policy_mode_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Subject role gives precedence to highest-concern identified non-normal role ('mule' > 'unwitting' > 'victim' > 'normal')
        role_prio = {"mule": 3, "unwitting": 2, "victim": 1, "normal": 0}
        s_r = (sender_role or "normal").lower()
        r_r = (receiver_role or "normal").lower()
        subject_role = r_r if role_prio.get(r_r, 0) >= role_prio.get(s_r, 0) else s_r

        # Force confident normal/genuine fast ALLOW path OR evaluate policy over eligible masked actions
        eligible = compute_eligible_actions(
            subject_role=subject_role,
            meta_conformal_label=meta_conformal_label,
            exposure_cap_util=exposure_cap_util,
            allow_honeypot=True,
        )
        state = build_policy_state_vector(
            sender_belief=sender_belief,
            sender_confidence=sender_confidence,
            receiver_belief=receiver_belief,
            receiver_confidence=receiver_confidence,
            meta_prob=meta_prob,
            meta_conformal_label=meta_conformal_label,
            subject_role=subject_role,
            chain_hop_index=chain_hop_index,
            amount=amount,
            exposure_cap_util=exposure_cap_util,
        )

        with self._lock:
            mode = (policy_mode_override or self.prefer_mode).lower()
            action_probs: Optional[List[float]] = None
            if mode == "ppo" and self.ppo_loaded and self.ppo_model is not None:
                obs_t = self.ppo_model.policy.obs_to_tensor(state.reshape(1, -1))[0]
                dist = self.ppo_model.policy.get_distribution(obs_t)
                probs = dist.distribution.probs.detach().cpu().numpy()[0]
                best_idx = max(eligible, key=lambda idx: float(probs[idx]))
                chosen_action = ACTION_SPACE[best_idx]
                policy_source = "PPO"
                action_probs = [round(float(p), 4) for p in probs]
            else:
                chosen_action, ucb_scores = self.bandit.select_action(state, eligible)
                policy_source = "CONTEXTUAL_BANDIT"
                action_probs = [round(float(s), 4) for s in ucb_scores]

        # Enforce unwitting protection: unwitting accounts never receive HONEYPOT, and suspicious unwitting gets LIEN + verification
        verification_required = False
        if subject_role == "unwitting":
            assert chosen_action != "HONEYPOT"
            if chosen_action in ("WATCH", "LIEN"):
                chosen_action = "LIEN"
                verification_required = True
            elif chosen_action == "CHALLENGE":
                verification_required = True

        derived_risk = derive_risk_level_from_policy(chosen_action, meta_conformal_label)
        return {
            "action": chosen_action,
            "derived_risk_level": derived_risk,
            "policy_source": policy_source,
            "subject_role": subject_role,
            "verification_required": verification_required,
            "eligible_actions": [ACTION_SPACE[i] for i in eligible],
            "state_vector": [round(float(x), 5) for x in state.tolist()],
            "action_scores": action_probs,
        }

    def record_outcome_feedback(
        self,
        *,
        state_vector: List[float],
        action: str,
        reward: float,
    ) -> None:
        if action not in ACTION_SPACE:
            return
        idx = ACTION_SPACE.index(action)
        vec = np.asarray(state_vector, dtype=np.float32)
        if vec.shape != (POLICY_STATE_DIM,):
            return
        with self._lock:
            self.bandit.update(vec, idx, reward)


GLOBAL_POLICY_MANAGER = CoordinatorPolicyManager()
