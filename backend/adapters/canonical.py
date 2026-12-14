"""
Common Investigation Data Model (Canonical Representation).
Preserves original source-bank risk score metadata without averaging or altering scale.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class OriginalBankScoreMetadata(BaseModel):
    original_score: Optional[float] = None
    source_bank: str
    source_model: str = "UNAVAILABLE"
    model_version: str = "N/A"
    score_range: str = "UNKNOWN"
    score_direction: Literal["HIGHER_IS_RISKIER", "LOWER_IS_RISKIER", "UNKNOWN"] = "UNKNOWN"
    original_label: Optional[str] = None
    timestamp: Optional[str] = None
    note: str = "Preserved as bank-local context only; not directly comparable across banks."


class CanonicalTransaction(BaseModel):
    transaction_id: str
    sender_token: str
    receiver_token: str
    sender_account_ref: str
    receiver_account_ref: str
    source_bank: str
    destination_bank: str
    amount: int = Field(..., gt=0)
    currency: str = "INR"
    tx_timestamp: datetime
    channel: str = "UPI"
    tx_status: str = "INGESTED"
    recipient_is_new: bool = False
    location: Optional[str] = None
    device_channel: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    original_score_metadata: OriginalBankScoreMetadata
    adapter_provenance: Dict[str, Any] = Field(default_factory=dict)
    investigation_id: Optional[str] = None
    data_quality_status: Literal["VALID", "PARTIAL_FIELDS", "RECOVERED"] = "VALID"
    original_record_ref: Optional[str] = None


class AdapterErrorRecord(BaseModel):
    bank: str
    error_code: str
    message: str
    raw_reference: Optional[str] = None
    timestamp: str


class AdapterIngestionResult(BaseModel):
    success: bool
    canonical_transaction: Optional[CanonicalTransaction] = None
    errors: List[AdapterErrorRecord] = Field(default_factory=list)
