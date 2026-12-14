"""
FastAPI Router for Per-Bank Learned Models, Conformal Inference, Registry, Rollback, and Eval Reports.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional
from fastapi import APIRouter
from pydantic import BaseModel, Field

from .predictor import BANK_PREDICTORS, reload_bank_predictor
from .registry import get_active_model_record, list_registry_versions, promote_model_version, rollback_model_version

bank_models_router = APIRouter(prefix="/api/bank-models", tags=["Bank Learned Models (Phase 3)"])


class PredictRequest(BaseModel):
    account_id: str
    amount: int = Field(gt=0)
    channel: str = "UPI"
    tx_ts: Optional[datetime] = None
    counterpart_id: str = ""
    is_outgoing: bool = True
    is_cross_bank: bool = False
    device_ip: str = ""


class VersionActionRequest(BaseModel):
    model_name: str
    target_version: Optional[str] = None
    actor: str = "OPERATOR"


@bank_models_router.get("/registry")
def get_registry(bank: Optional[str] = None):
    return {
        "models": list_registry_versions(bank_name=bank),
        "predictors": {b: p.status() for b, p in BANK_PREDICTORS.items()},
    }


@bank_models_router.get("/{bank}/report")
def get_bank_eval_report(bank: Literal["SBI", "AXIS", "IOB"]):
    rec = get_active_model_record(bank)
    if not rec:
        return {"bank": bank, "active": False, "eval_report": {}}
    return {"bank": bank, "active": True, "registry": rec}


@bank_models_router.post("/{bank}/predict")
def predict_bank_transaction(bank: Literal["SBI", "AXIS", "IOB"], req: PredictRequest):
    return BANK_PREDICTORS[bank].predict_transaction(
        account_id=req.account_id,
        amount=req.amount,
        channel=req.channel,
        tx_ts=req.tx_ts,
        counterpart_id=req.counterpart_id,
        is_outgoing=req.is_outgoing,
        is_cross_bank=req.is_cross_bank,
        device_ip=req.device_ip,
    )


@bank_models_router.post("/promote")
def promote_version(req: VersionActionRequest):
    if not req.target_version:
        raise ValueError("target_version is required for promote")
    res = promote_model_version(req.model_name, req.target_version, actor=req.actor)
    if res.get("bank_name") in BANK_PREDICTORS:
        reload_bank_predictor(res["bank_name"])
    return res


@bank_models_router.post("/rollback")
def rollback_version(req: VersionActionRequest):
    res = rollback_model_version(req.model_name, target_version=req.target_version, actor=req.actor)
    if res.get("bank_name") in BANK_PREDICTORS:
        reload_bank_predictor(res["bank_name"])
    return res
