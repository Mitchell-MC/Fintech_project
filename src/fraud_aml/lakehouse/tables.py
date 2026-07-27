"""Bronze/silver/gold Delta Lake writers, PII masking/tokenization, and the
AML audit trail.

Layer contract:
  - bronze: raw event exactly as consumed off Kafka, plus ingest metadata
    (batch_tag, _ingested_ts). Append-only, never mutated -- the replay source
    of truth if a downstream layer needs to be rebuilt.
  - silver: cleaned, deduplicated, full PII (including customer_name). This is
    the only layer the dashboard's compliance-role token-join is allowed to
    read from.
  - gold: risk-scored, PII-masked. customer_name is replaced with
    customer_name_masked + a deterministic customer_name_token (HMAC-SHA256);
    the raw name never lands here. One row per scored transaction (an OBT
    consumption layer, not a Kimball star -- see config.py's note on
    GOLD_RECONCILED).
  - gold/aml_flags: insert-only satellite table, one row per (transaction_id,
    rule_id, rule_version). Written once when a flag fires and never updated,
    so the audit trail survives even if the gold fact table is ever
    reprocessed or overwritten -- the "prove it" requirement AML regulators
    expect (see aml/rules.py).
"""
import hashlib
import hmac
import json
from datetime import datetime, timezone

import pandas as pd
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError

from fraud_aml import config


def _mask_name(name: str) -> str:
    if not name:
        return ""
    parts = name.split()
    return " ".join(f"{p[0]}{'*' * (len(p) - 1)}" if len(p) > 1 else p for p in parts)


def tokenize_name(name: str) -> str:
    """Deterministic HMAC-SHA256 token so the same customer_name always tokenizes
    identically, letting gold rows be token-joined back to silver without ever
    storing the raw name in gold.
    """
    return hmac.new(
        config.PII_TOKEN_KEY.encode("utf-8"), (name or "").encode("utf-8"), hashlib.sha256
    ).hexdigest()


def _write(records: list, table_path: str, mode: str = "append") -> None:
    if not records:
        return
    df = pd.DataFrame(records)
    write_deltalake(table_path, df, mode=mode)


def write_bronze_batch(events: list, batch_tag: str) -> None:
    """Lands raw events unmodified, tagged with ingest metadata. Append-only."""
    now = datetime.now(timezone.utc).isoformat()
    records = [{**e, "_batch_tag": batch_tag, "_ingested_ts": now} for e in events]
    _write(records, config.BRONZE_TRANSACTIONS)


def write_silver_batch(events: list) -> None:
    """Cleaned layer: drops bronze's ingest-only bookkeeping fields, keeps full PII.
    This is the layer the compliance token-join resolves identity against.
    """
    records = [
        {k: v for k, v in e.items() if not k.startswith("_")}
        for e in events
    ]
    _write(records, config.SILVER_TRANSACTIONS)


def write_gold_batch(enriched_events: list) -> None:
    """Risk-scored layer with customer_name replaced by a masked value + token.
    The raw customer_name is dropped before this ever hits disk.
    """
    records = []
    for e in enriched_events:
        record = {k: v for k, v in e.items() if k != "customer_name"}
        raw_name = e.get("customer_name", "")
        record["customer_name_masked"] = _mask_name(raw_name)
        record["customer_name_token"] = tokenize_name(raw_name)
        record["aml_flags_json"] = json.dumps(e.get("aml_flags", []))
        records.append(record)
    _write(records, config.GOLD_RECONCILED)

    _write_aml_flags(enriched_events)


def _write_aml_flags(enriched_events: list) -> None:
    """Insert-only satellite: one row per (transaction_id, rule_id, rule_version).
    Never updated after being written, independent of gold's own lifecycle.
    """
    rows = []
    for e in enriched_events:
        for flag in e.get("aml_flags", []):
            rows.append({
                "transaction_id": e["transaction_id"],
                "account_id": e["account_id"],
                "event_ts": e["event_ts"],
                "rule_id": flag["rule_id"],
                "rule_version": flag["rule_version"],
                "reason": flag["reason"],
                "_recorded_ts": datetime.now(timezone.utc).isoformat(),
            })
    _write(rows, config.GOLD_AML_FLAGS)


def _read_table(table_path: str) -> pd.DataFrame:
    try:
        return DeltaTable(table_path).to_pandas()
    except TableNotFoundError:
        return pd.DataFrame()


def read_gold() -> pd.DataFrame:
    return _read_table(config.GOLD_RECONCILED)


def read_silver_by_token(customer_name_token: str) -> pd.DataFrame:
    """Compliance-role identity resolution: token-join gold's masked row back to
    silver's full-PII record. Never reads bronze -- silver is the sanctioned
    full-PII layer.
    """
    silver = _read_table(config.SILVER_TRANSACTIONS)
    if silver.empty or "customer_name" not in silver.columns:
        return pd.DataFrame()
    silver = silver.copy()
    silver["customer_name_token"] = silver["customer_name"].apply(tokenize_name)
    return silver[silver["customer_name_token"] == customer_name_token]


def read_aml_flags() -> pd.DataFrame:
    """Full AML audit trail, independent of whatever gold currently contains."""
    return _read_table(config.GOLD_AML_FLAGS)
