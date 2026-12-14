"""
FastAPI Router for the Phase 4 Money-Safety Control Layer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from .control_service import CONTROL_SERVICE
from .honeypot_shadow import get_extended_ring_graph
from .transitions import get_transitions_for_hold, get_transitions_for_transaction

safety_router = APIRouter(prefix="/api/safety", tags=["Money-Safety Control Layer (Phase 4)"])

BankLiteral = Literal["SBI", "AXIS", "IOB"]


class ControlActionRequest(BaseModel):
    actor: str = Field(default="CONTROL_SERVICE")
    reason: str = Field(default="Control service resolution")


class WithdrawRequest(BaseModel):
    bank: BankLiteral
    account_id: str
    amount: int = Field(gt=0)
    channel: str = Field(default="ATM")


class ExpireRequest(BaseModel):
    bank: Optional[BankLiteral] = None
    as_of_ts: Optional[datetime] = None
    actor: str = Field(default="SYSTEM_TIMEOUT")


@safety_router.get("/accounts/{bank}/{account_id}/balances")
def get_safety_balances(bank: BankLiteral, account_id: str):
    return CONTROL_SERVICE.get_account_safety_balances(bank, account_id)


@safety_router.post("/withdraw")
def withdraw_with_safety_checks(req: WithdrawRequest):
    return CONTROL_SERVICE.withdraw_funds(
        bank=req.bank,
        account_id=req.account_id,
        amount=req.amount,
        channel=req.channel,
    )


@safety_router.post("/holds/{bank}/{transaction_id}/release")
def control_release_to_receiver(bank: BankLiteral, transaction_id: str, req: ControlActionRequest):
    return CONTROL_SERVICE.release_to_receiver(
        bank, transaction_id, actor=req.actor, reason=req.reason
    )


@safety_router.post("/holds/{bank}/{transaction_id}/refund")
def control_refund_to_sender(bank: BankLiteral, transaction_id: str, req: ControlActionRequest):
    return CONTROL_SERVICE.refund_to_sender(
        bank, transaction_id, actor=req.actor, reason=req.reason
    )


@safety_router.post("/holds/expire")
def control_expire_due_holds(req: ExpireRequest):
    return {"expired": CONTROL_SERVICE.expire_due_holds(bank=req.bank, as_of_ts=req.as_of_ts, actor=req.actor)}


@safety_router.get("/transitions/{bank}/transaction/{transaction_id}")
def get_tx_transitions(bank: BankLiteral, transaction_id: str):
    return {"transitions": get_transitions_for_transaction(bank, transaction_id)}


@safety_router.get("/transitions/{bank}/hold/{hold_id}")
def get_hold_transitions(bank: BankLiteral, hold_id: str):
    return {"transitions": get_transitions_for_hold(bank, hold_id)}


@safety_router.get("/honeypot/ring-graph")
def get_honeypot_ring_graph(account_token: Optional[str] = Query(None), limit: int = Query(250, ge=1, le=1000)):
    return get_extended_ring_graph(account_token=account_token, limit=limit)
