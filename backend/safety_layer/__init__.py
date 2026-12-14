"""
Phase 4 Money-Safety Layer:
- LIEN: suspense-backed escrow, blocking withdrawal & transfer, control-service exclusive release/reversal, timeout default refund.
- WATCH: credit-with-lien (visible to receiver, locked against real withdrawal/transfer), policy duration, hard max exposure cap, expiry refund.
- HONEYPOT: illusory pending/credited state, onward attempts routed exclusively to shadow ledger & shadow_edges, extending cross-bank ring graphs.
- Immutable state-transition log across every state change.
"""

from .transitions import (
    AUTHORIZED_CONTROL_ACTORS,
    HONEYPOT_STATES,
    LIEN_STATES,
    WATCH_STATES,
    get_transitions_for_hold,
    get_transitions_for_transaction,
    record_safety_transition,
)
from .suspense import (
    ensure_bank_suspense_account,
    suspense_account_id,
    verify_double_entry_conservation,
)
from .honeypot_shadow import (
    activate_honeypot_trap,
    get_extended_ring_graph,
    route_onward_to_shadow_ledger,
)
from .control_service import (
    CONTROL_SERVICE,
    DEFAULT_MAX_WATCH_EXPOSURE_CAP,
    MoneySafetyControlService,
)

__all__ = [
    "AUTHORIZED_CONTROL_ACTORS",
    "CONTROL_SERVICE",
    "DEFAULT_MAX_WATCH_EXPOSURE_CAP",
    "HONEYPOT_STATES",
    "LIEN_STATES",
    "MoneySafetyControlService",
    "WATCH_STATES",
    "activate_honeypot_trap",
    "ensure_bank_suspense_account",
    "get_extended_ring_graph",
    "get_transitions_for_hold",
    "get_transitions_for_transaction",
    "record_safety_transition",
    "route_onward_to_shadow_ledger",
    "suspense_account_id",
    "verify_double_entry_conservation",
]
