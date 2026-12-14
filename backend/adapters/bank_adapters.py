"""
Base Bank Adapter & Bank-Specific Adapters (SBI, AXIS, IOB).
Each adapter handles bank-specific field names, DB connections, missing fields,
and preserves original bank-specific score metadata without cross-bank averaging.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from simulator.db_connection import get_bank_connection

from .canonical import (
    AdapterErrorRecord,
    AdapterIngestionResult,
    CanonicalTransaction,
    OriginalBankScoreMetadata,
)
from .tokenization import sanitize_account_for_viewer, tokenize_account_id


class BaseBankAdapter:
    bank_code: str = "BASE"
    source_model_name: str = "bank-local-v1"
    model_version: str = "v1.0"
    score_range: str = "0-100"
    score_direction: str = "HIGHER_IS_RISKIER"
    # Bank-specific field aliases supported when ingesting payloads
    field_aliases: Dict[str, List[str]] = {}

    def _pick(self, raw: Dict[str, Any], canonical_key: str, default: Any = None) -> Any:
        if canonical_key in raw and raw[canonical_key] is not None:
            return raw[canonical_key]
        for alias in self.field_aliases.get(canonical_key, []):
            if alias in raw and raw[alias] is not None:
                return raw[alias]
        return default

    def _fetch_bank_local_score(self, transaction_id: str, account_id: str) -> OriginalBankScoreMetadata:
        """Reads bank-local stored score metadata from this bank's isolated PostgreSQL DB."""
        try:
            conn = get_bank_connection(self.bank_code)
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT final_risk_score, risk_level, assessment_timestamp
                        FROM risk_assessments
                        WHERE transaction_id = %s AND account_id = %s
                        ORDER BY id DESC LIMIT 1
                        """,
                        (transaction_id, account_id),
                    )
                    r = cur.fetchone()
                    if r:
                        return OriginalBankScoreMetadata(
                            original_score=float(r[0]),
                            source_bank=self.bank_code,
                            source_model=self.source_model_name,
                            model_version=self.model_version,
                            score_range=self.score_range,
                            score_direction=self.score_direction,  # type: ignore[arg-type]
                            original_label=str(r[1]),
                            timestamp=r[2].isoformat() if r[2] else None,
                        )
                    cur.execute(
                        """
                        SELECT risk_score, risk_level, last_updated
                        FROM account_risk_profiles
                        WHERE account_id = %s LIMIT 1
                        """,
                        (account_id,),
                    )
                    ap = cur.fetchone()
                    if ap:
                        return OriginalBankScoreMetadata(
                            original_score=float(ap[0]),
                            source_bank=self.bank_code,
                            source_model=f"{self.source_model_name}-account-baseline",
                            model_version=self.model_version,
                            score_range=self.score_range,
                            score_direction=self.score_direction,  # type: ignore[arg-type]
                            original_label=str(ap[1]),
                            timestamp=ap[2].isoformat() if ap[2] else None,
                        )
            finally:
                conn.close()
        except Exception:
            pass
        return OriginalBankScoreMetadata(
            original_score=None,
            source_bank=self.bank_code,
            source_model="NONE_RECORDED",
            model_version="N/A",
            score_range=self.score_range,
            score_direction="UNKNOWN",
            original_label=None,
            timestamp=None,
        )

    def adapt_payload(self, raw: Dict[str, Any]) -> AdapterIngestionResult:
        """Converts a bank-formatted transaction payload into CanonicalTransaction."""
        now_iso = datetime.now().isoformat()
        errors: List[AdapterErrorRecord] = []

        tx_id = str(self._pick(raw, "transaction_id", "") or "").strip()
        s_acc = str(self._pick(raw, "sender_account_id", "") or "").strip()
        r_acc = str(self._pick(raw, "receiver_account_id", "") or "").strip()
        s_bank = str(self._pick(raw, "sender_bank", self.bank_code) or self.bank_code).strip().upper()
        r_bank = str(self._pick(raw, "receiver_bank", s_bank) or s_bank).strip().upper()

        if not tx_id or not s_acc or not r_acc:
            errors.append(
                AdapterErrorRecord(
                    bank=self.bank_code,
                    error_code="MISSING_IDENTITY_FIELDS",
                    message="transaction_id, sender_account_id, and receiver_account_id are required",
                    raw_reference=tx_id or s_acc or None,
                    timestamp=now_iso,
                )
            )
            return AdapterIngestionResult(success=False, errors=errors)

        if s_acc == r_acc and s_bank == r_bank:
            errors.append(
                AdapterErrorRecord(
                    bank=self.bank_code,
                    error_code="SELF_TRANSFER_REJECTED",
                    message=f"Sender and receiver identical ({s_acc})",
                    raw_reference=tx_id,
                    timestamp=now_iso,
                )
            )
            return AdapterIngestionResult(success=False, errors=errors)

        raw_amt = self._pick(raw, "amount", None)
        try:
            amount = int(round(float(raw_amt)))
            if amount <= 0:
                raise ValueError("Amount must be > 0")
        except Exception as exc:
            errors.append(
                AdapterErrorRecord(
                    bank=self.bank_code,
                    error_code="INVALID_AMOUNT",
                    message=f"Malformed amount ({raw_amt!r}): {exc}",
                    raw_reference=tx_id,
                    timestamp=now_iso,
                )
            )
            return AdapterIngestionResult(success=False, errors=errors)

        raw_ts = self._pick(raw, "tx_timestamp", None)
        quality = "VALID"
        if raw_ts is None:
            ts = datetime.now()
            quality = "PARTIAL_FIELDS"
        elif isinstance(raw_ts, datetime):
            ts = raw_ts
        else:
            try:
                ts = datetime.fromisoformat(str(raw_ts))
            except Exception:
                ts = datetime.now()
                quality = "RECOVERED"

        channel = str(self._pick(raw, "channel", "UPI") or "UPI").strip().upper()
        tx_status = str(self._pick(raw, "tx_status", "INGESTED") or "INGESTED").strip().upper()
        location = self._pick(raw, "location", None)
        dev_ip = self._pick(raw, "device_ip", None)
        dev_chan = str(dev_ip).split(":", 1)[0] if dev_ip else self._pick(raw, "device_channel", None)
        if not location or not dev_chan:
            quality = "PARTIAL_FIELDS"

        local_score_raw = self._pick(raw, "bank_local_score", None)
        if local_score_raw is not None:
            score_meta = OriginalBankScoreMetadata(
                original_score=float(local_score_raw),
                source_bank=self.bank_code,
                source_model=str(self._pick(raw, "source_model", self.source_model_name)),
                model_version=str(self._pick(raw, "model_version", self.model_version)),
                score_range=str(self._pick(raw, "score_range", self.score_range)),
                score_direction=str(self._pick(raw, "score_direction", self.score_direction)),  # type: ignore[arg-type]
                original_label=self._pick(raw, "original_label", None),
                timestamp=ts.isoformat(),
            )
        else:
            score_meta = self._fetch_bank_local_score(tx_id, s_acc)

        canonical = CanonicalTransaction(
            transaction_id=tx_id,
            sender_token=tokenize_account_id(s_bank, s_acc),
            receiver_token=tokenize_account_id(r_bank, r_acc),
            sender_account_ref=s_acc,
            receiver_account_ref=r_acc,
            source_bank=s_bank,
            destination_bank=r_bank,
            amount=amount,
            currency=str(self._pick(raw, "currency", "INR") or "INR").upper(),
            tx_timestamp=ts,
            channel=channel,
            tx_status=tx_status,
            recipient_is_new=bool(self._pick(raw, "recipient_is_new", False)),
            location=location,
            device_channel=dev_chan,
            metadata={
                "source_system": str(self._pick(raw, "source_system", "BANK_LEDGER")),
                "session_id": self._pick(raw, "session_id", None),
            },
            original_score_metadata=score_meta,
            adapter_provenance={
                "adapter_class": self.__class__.__name__,
                "bank_database": f"{self.bank_code.lower()}_db",
                "adapted_at": now_iso,
                "native_field_mapping_applied": True,
            },
            data_quality_status=quality,  # type: ignore[arg-type]
            original_record_ref=f"{self.bank_code.lower()}_db.transactions:{tx_id}",
        )
        return AdapterIngestionResult(success=True, canonical_transaction=canonical, errors=errors)

    def fetch_transaction(self, transaction_id: str) -> Optional[AdapterIngestionResult]:
        """Reads an existing transaction from this bank's PostgreSQL DB and converts it."""
        conn = get_bank_connection(self.bank_code)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT transaction_id, sender_account_id, sender_bank,
                           receiver_account_id, receiver_bank, amount,
                           transaction_timestamp, transaction_type, device_ip,
                           location, recipient_is_new, transaction_status, simulation_source
                    FROM transactions
                    WHERE transaction_id = %s LIMIT 1
                    """,
                    (transaction_id,),
                )
                r = cur.fetchone()
                if not r:
                    return None
                raw = {
                    "transaction_id": r[0],
                    "sender_account_id": r[1],
                    "sender_bank": r[2],
                    "receiver_account_id": r[3],
                    "receiver_bank": r[4],
                    "amount": r[5],
                    "tx_timestamp": r[6],
                    "channel": r[7],
                    "device_ip": r[8],
                    "location": r[9],
                    "recipient_is_new": r[10],
                    "tx_status": r[11],
                    "source_system": r[12],
                }
                return self.adapt_payload(raw)
        finally:
            conn.close()

    def fetch_account_summary(self, account_id: str, viewer_bank_scope: str = "CONSORTIUM") -> Optional[Dict[str, Any]]:
        """Reads an account from this bank's PostgreSQL DB and applies authorization redaction."""
        conn = get_bank_connection(self.bank_code)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT account_id, account_number, customer_name, account_type,
                           current_balance, account_created_date, home_location,
                           account_status, account_classification
                    FROM accounts WHERE account_id = %s LIMIT 1
                    """,
                    (account_id,),
                )
                r = cur.fetchone()
                if not r:
                    return None
                record = {
                    "account_id": r[0],
                    "account_number": r[1],
                    "customer_name": r[2],
                    "account_type": r[3],
                    "current_balance": int(r[4] or 0),
                    "account_created_date": str(r[5]) if r[5] else None,
                    "home_location": r[6],
                    "account_status": r[7],
                    "account_classification": r[8],
                }
                return sanitize_account_for_viewer(record, self.bank_code, viewer_bank_scope)
        finally:
            conn.close()


class SBIAdapter(BaseBankAdapter):
    bank_code = "SBI"
    source_model_name = "sbi-behaviour-risk-engine"
    model_version = "sbi-v2.1"
    score_range = "0-100"
    score_direction = "HIGHER_IS_RISKIER"
    field_aliases = {
        "transaction_id": ["sbi_txn_ref", "tx_id", "txn_id"],
        "sender_account_id": ["remitter_acct_id", "sender_id", "from_account"],
        "receiver_account_id": ["beneficiary_acct_id", "receiver_id", "to_account"],
        "amount": ["txn_amt_inr", "amt"],
        "tx_timestamp": ["transaction_timestamp", "posted_at", "timestamp"],
        "channel": ["transaction_type", "rail", "payment_channel"],
        "tx_status": ["transaction_status", "status"],
        "bank_local_score": ["sbi_risk_score", "local_risk_score"],
    }


class AXISAdapter(BaseBankAdapter):
    bank_code = "AXIS"
    source_model_name = "axis-anomaly-scorer"
    model_version = "axis-v1.4"
    score_range = "0-1000"
    score_direction = "HIGHER_IS_RISKIER"
    field_aliases = {
        "transaction_id": ["axis_utr", "tx_id", "txn_id"],
        "sender_account_id": ["dr_account_id", "sender_id", "from_account"],
        "receiver_account_id": ["cr_account_id", "receiver_id", "to_account"],
        "amount": ["dr_amount", "amt"],
        "tx_timestamp": ["transaction_timestamp", "value_date", "timestamp"],
        "channel": ["transaction_type", "instrument", "payment_mode"],
        "tx_status": ["transaction_status", "ledger_state"],
        "bank_local_score": ["axis_anomaly_index", "local_risk_score"],
    }


class IOBAdapter(BaseBankAdapter):
    bank_code = "IOB"
    source_model_name = "iob-sentinel-core"
    model_version = "iob-v1.2"
    score_range = "0.0-1.0"
    score_direction = "HIGHER_IS_RISKIER"
    field_aliases = {
        "transaction_id": ["iob_ref_no", "tx_id", "txn_id"],
        "sender_account_id": ["origin_acct", "sender_id", "from_account"],
        "receiver_account_id": ["dest_acct", "receiver_id", "to_account"],
        "amount": ["transfer_value", "amt"],
        "tx_timestamp": ["transaction_timestamp", "tx_time", "timestamp"],
        "channel": ["transaction_type", "channel_code"],
        "tx_status": ["transaction_status", "tx_state"],
        "bank_local_score": ["iob_sentinel_prob", "local_risk_score"],
    }
