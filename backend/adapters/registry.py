"""
Adapter Registry & Canonical Transaction Ingestion Store.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from phase2.schema import get_central_pg_connection, initialize_master_phase2_tables

from .bank_adapters import AXISAdapter, BaseBankAdapter, IOBAdapter, SBIAdapter
from .canonical import AdapterIngestionResult, CanonicalTransaction

ADAPTERS: Dict[str, BaseBankAdapter] = {
    "SBI": SBIAdapter(),
    "AXIS": AXISAdapter(),
    "IOB": IOBAdapter(),
}


def get_adapter(bank: str) -> BaseBankAdapter:
    b = (bank or "SBI").strip().upper()
    if b not in ADAPTERS:
        raise ValueError(f"Unsupported bank '{bank}'. Expected one of {list(ADAPTERS.keys())}")
    return ADAPTERS[b]


def ingest_transaction_payload(raw_payload: Dict[str, Any]) -> AdapterIngestionResult:
    """Routes a transaction payload through its originating bank adapter and persists canonical form."""
    initialize_master_phase2_tables()
    s_bank = str(
        raw_payload.get("sender_bank")
        or raw_payload.get("source_bank")
        or (str(raw_payload.get("sender_account_id") or "").split("-")[0] if "-" in str(raw_payload.get("sender_account_id") or "") else "SBI")
    ).strip().upper()
    if s_bank not in ADAPTERS:
        s_bank = "SBI"

    adapter = get_adapter(s_bank)
    res = adapter.adapt_payload(raw_payload)
    if not res.success or res.canonical_transaction is None:
        return res

    save_canonical_transaction(res.canonical_transaction)
    return res


def save_canonical_transaction(can: CanonicalTransaction) -> None:
    initialize_master_phase2_tables()
    conn = get_central_pg_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO canonical_transactions (
                    transaction_id, sender_token, receiver_token,
                    sender_account_ref, receiver_account_ref,
                    source_bank, destination_bank, amount, currency,
                    tx_timestamp, channel, tx_status, metadata,
                    original_score_metadata, adapter_provenance,
                    data_quality_status, source_system, investigation_id
                ) VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s
                )
                ON CONFLICT (transaction_id) DO UPDATE SET
                    tx_status = EXCLUDED.tx_status,
                    investigation_id = COALESCE(EXCLUDED.investigation_id, canonical_transactions.investigation_id)
                """,
                (
                    can.transaction_id,
                    can.sender_token,
                    can.receiver_token,
                    can.sender_account_ref,
                    can.receiver_account_ref,
                    can.source_bank,
                    can.destination_bank,
                    can.amount,
                    can.currency,
                    can.tx_timestamp,
                    can.channel,
                    can.tx_status,
                    json.dumps({**can.metadata, "location": can.location, "device_channel": can.device_channel, "recipient_is_new": can.recipient_is_new}),
                    json.dumps(can.original_score_metadata.model_dump()),
                    json.dumps(can.adapter_provenance),
                    can.data_quality_status,
                    str(can.metadata.get("source_system", "BANK_LEDGER")),
                    can.investigation_id,
                ),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
