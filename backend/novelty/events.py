"""Shared event record for the novelty dataset generators."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class Event:
    ts: datetime
    sender: str
    receiver: str
    amount: int
    tx_type: str
    family: str = "normal"        # "normal" | "known" | "heldout"
    topology: str = "BACKGROUND"  # background, lookalike kind, or injected topology name
    instance_id: str = ""
    tx_id: str = ""

    def key(self):
        return (self.ts, self.sender, self.receiver, int(self.amount), self.tx_type)
