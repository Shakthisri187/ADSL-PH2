"""
Typed Pydantic v2 schemas for Phase 1 entities, accounting invariants, and generator configs.
"""

from __future__ import annotations

from datetime import datetime, date
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


BankCode = Literal["SBI", "AXIS", "IOB"]
LifecycleState = Literal[
    "RECEIVED",
    "SCORING",
    "HELD_WATCH",
    "HELD",
    "HELD_SHADOW",
    "SETTLED",
    "RELEASED",
    "REFUNDED",
    "EXPIRED_REFUNDED",
]
PersonaType = Literal[
    "salaried",
    "student",
    "merchant",
    "pensioner",
    "freelancer",
    "small_business",
]


class CustomerRecord(BaseModel):
    customer_id: str
    full_name: str
    kyc_tier: Literal["BASIC_KYC", "FULL_KYC", "ENHANCED_KYC"] = "FULL_KYC"
    age_band: Literal["18_25", "26_35", "36_50", "51_60", "60_PLUS"] = "26_35"
    occupation: str
    city: str
    persona: PersonaType
    segment: str = "RETAIL"
    created_at: Optional[datetime] = None


class DeviceRecord(BaseModel):
    device_id: str
    account_id: str
    device_fingerprint: str
    device_type: str
    os_family: str = "Android"
    ip_prefix: str = "103.21.0.0/16"
    is_trusted: bool = True
    first_seen_at: Optional[datetime] = None
    last_seen_at: Optional[datetime] = None


class AccountRecord(BaseModel):
    account_id: str
    account_number: str
    customer_id: Optional[str] = None
    customer_name: str
    phone_number: str
    account_type: str
    persona: Optional[PersonaType] = None
    kyc_tier: str = "FULL_KYC"
    current_balance: int = Field(ge=0)
    held_balance: int = Field(default=0, ge=0)
    is_dormant: bool = False
    account_created_date: date
    home_location: Optional[str] = None
    account_status: str = "ACTIVE"


class LedgerEntryRecord(BaseModel):
    entry_id: str
    transaction_id: str
    tx_group_id: str
    account_id: str
    bank_name: BankCode
    entry_side: Literal["DEBIT", "CREDIT"]
    ledger_bucket: Literal["AVAILABLE", "HOLD_ESCROW", "SETTLEMENT_CLEARING", "SHADOW_HONEYPOT"]
    amount: int = Field(gt=0)
    balance_after: int = Field(ge=0)
    currency: str = "INR"
    description: str = ""
    created_at: Optional[datetime] = None


class LienHoldRecord(BaseModel):
    hold_id: str
    transaction_id: str
    account_id: str
    bank_name: BankCode
    amount: int = Field(gt=0)
    hold_type: Literal["LIEN", "WATCH", "HONEYPOT"]
    status: str = "HELD"
    expires_at: datetime
    resolved_at: Optional[datetime] = None
    resolution_reason: Optional[str] = None


class AuditLogRecord(BaseModel):
    audit_id: Optional[int] = None
    event_id: str
    request_id: str
    actor: str
    action: str
    resource_type: str
    resource_id: str
    bank_scope: str = "CONSORTIUM"
    payload: Dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    entry_hash: str
    created_at: Optional[datetime] = None


class GroundTruthRecord(BaseModel):
    entity_type: Literal["ACCOUNT", "TRANSACTION", "NETWORK"]
    entity_key: str
    bank_name: str
    account_token: Optional[str] = None
    transaction_id: Optional[str] = None
    label: Literal["GENUINE", "MULE", "COMPROMISED", "HARD_NEGATIVE"]
    persona: Optional[str] = None
    pattern_type: str
    is_hard_negative: bool = False
    seed_tag: Optional[str] = None
    notes: str = ""
