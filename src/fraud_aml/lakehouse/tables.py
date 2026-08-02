"""Bronze/silver/gold Delta Lake writers, PII masking/tokenization, and the
AML audit trail.

Write semantics: bronze appends, silver/gold upsert. Re-running the consumer
over already-consumed offsets is therefore safe -- see _merge() for why.

Layer contract:
  - bronze: raw event exactly as consumed off Kafka, plus ingest metadata
    (batch_tag, _ingested_ts). Append-only, never mutated -- the replay source
    of truth if a downstream layer needs to be rebuilt -- read back by
    rebuild.rebuild_silver_from_bronze(). Deliberately NOT deduplicated: a
    replay is itself an ingest event, and bronze is the log of what arrived
    when, distinguished by _batch_tag/_ingested_ts. Deduplication is silver's job.
    Fixed-cardinality fields (expectations.ENUM_CONTRACT) are checked here too,
    but only to detect and surface drift -- an out-of-contract value still
    lands, unmodified, since bronze's job is to record what actually arrived.
  - silver: cleaned, deduplicated, full PII (including customer_name), plus the
    exact point-in-time feature vector the model was scored on (every column in
    features.FEATURE_COLUMNS). Persisting the features here -- rather than
    leaving them to be recomputed from transient Redis state -- is what makes
    gold reproducible from silver alone: rebuild.rebuild_gold_from_silver()
    re-scores from these stored values instead of replaying the whole event
    history through a warm state store. This is also
    the only layer the dashboard's compliance-role token-join is allowed to read
    from. Upserted on transaction_id, so it holds exactly one row per
    transaction no matter how many times an event is replayed. Enforces
    expectations.ENUM_CONTRACT: a record with a fixed-cardinality field
    outside its accepted set is rejected rather than merged, so bronze's
    detected deviations never propagate downstream.
  - gold: risk-scored, PII-masked. Upserted on transaction_id; a re-score
    (e.g. under a new model_version) overwrites the prior row rather than
    accumulating a second one. customer_name is replaced with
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
from typing import List

import pandas as pd
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError

from fraud_aml import config
from fraud_aml.lakehouse import expectations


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


def _merge(records: list, table_path: str, keys: List[str], update_on_match: bool) -> None:
    """Upsert `records` into a Delta table keyed on `keys`, making the write
    idempotent under replay.

    Reason: the consumer can legitimately be restarted against Kafka offsets it
    has already read (a crash-restart with `auto.offset.reset=latest` still
    re-delivers anything uncommitted, and a backfill re-reads on purpose). An
    unconditional append silently doubled every affected row, so gold's
    one-row-per-scored-transaction grain -- and any count or rate derived from
    it -- was only correct if the pipeline never re-ran.

    Args:
        records (list): Row dicts to upsert. Empty is a no-op.
        table_path (str): Delta table location; created if it does not exist.
        keys (List[str]): Columns forming the table's grain.
        update_on_match (bool): True overwrites a matched row (silver/gold adopt
            the newest values, e.g. a re-score under a new model_version). False
            leaves matched rows untouched, which is what keeps gold/aml_flags
            insert-only -- an existing audit row is never rewritten.
    """
    if not records:
        return

    # Reason: Delta errors out if a single target row matches multiple source
    # rows, so collapse within-batch duplicates first. Last occurrence wins,
    # matching the update_on_match=True semantics below.
    df = pd.DataFrame(records).drop_duplicates(subset=keys, keep="last")

    try:
        target = DeltaTable(table_path)
    except TableNotFoundError:
        write_deltalake(table_path, df, mode="append")
        return

    predicate = " AND ".join(f"target.{key} = source.{key}" for key in keys)
    merger = target.merge(
        source=df,
        predicate=predicate,
        source_alias="source",
        target_alias="target",
    )
    if update_on_match:
        merger = merger.when_matched_update_all()
    merger.when_not_matched_insert_all().execute()


def write_bronze_batch(events: list, batch_tag: str) -> List[expectations.Violation]:
    """Lands raw events unmodified, tagged with ingest metadata. Append-only.

    Also detects (without blocking) events whose fixed-cardinality fields fall
    outside expectations.ENUM_CONTRACT. Bronze is the raw replay log of
    whatever actually arrived -- deviations are flagged here, not rejected;
    write_silver_batch() is where the same contract is enforced.

    Returns:
        List[expectations.Violation]: One per out-of-contract field value found
            across the batch. Empty if every event conformed.
    """
    now = datetime.now(timezone.utc).isoformat()
    records = [{**e, "_batch_tag": batch_tag, "_ingested_ts": now} for e in events]
    _write(records, config.BRONZE_TRANSACTIONS)
    return expectations.detect_bronze_deviations(events)


def write_silver_batch(events: list) -> List[tuple]:
    """Cleaned layer: drops bronze's ingest-only bookkeeping fields, keeps full PII.
    This is the layer the compliance token-join resolves identity against.

    Enforces expectations.ENUM_CONTRACT: a record with any fixed-cardinality
    field outside its accepted set is rejected rather than merged, so bronze's
    detected deviations never reach silver/gold.

    Returns:
        List[tuple]: (record, List[expectations.Violation]) pairs for every
            rejected record. Empty if every record conformed.
    """
    records = [
        {k: v for k, v in e.items() if not k.startswith("_")}
        for e in events
    ]
    accepted, rejected = expectations.enforce_silver_contract(records)
    _merge(accepted, config.SILVER_TRANSACTIONS, ["transaction_id"], update_on_match=True)
    return rejected


def write_gold_batch(enriched_events: list) -> None:
    """Risk-scored layer with customer_name replaced by a masked value + token.
    The raw customer_name is dropped before this ever hits disk.
    """
    records = []
    for e in enriched_events:
        # Reason: aml_flags (list<struct>) is dropped here, not just renamed --
        # pyarrow infers its element type per-batch, and a batch of all-empty
        # lists (list<null>) merged against an earlier batch with real flag
        # structs (list<struct<...>>) fails Delta's schema cast. aml_flags_json
        # carries the same data as a stable string column instead.
        record = {k: v for k, v in e.items() if k not in ("customer_name", "aml_flags")}
        raw_name = e.get("customer_name", "")
        record["customer_name_masked"] = _mask_name(raw_name)
        record["customer_name_token"] = tokenize_name(raw_name)
        record["aml_flags_json"] = json.dumps(e.get("aml_flags", []))
        records.append(record)
    _merge(records, config.GOLD_RECONCILED, ["transaction_id"], update_on_match=True)

    _write_aml_flags(enriched_events)


def _write_aml_flags(enriched_events: list) -> None:
    """Insert-only satellite: one row per (transaction_id, rule_id, rule_version).
    Never updated after being written, independent of gold's own lifecycle.

    Merged rather than appended so a replay cannot duplicate an audit row, and
    with update_on_match=False so the original _recorded_ts and reason survive
    verbatim -- a rewritten audit record would defeat the point of the table.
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
    _merge(
        rows,
        config.GOLD_AML_FLAGS,
        ["transaction_id", "rule_id", "rule_version"],
        update_on_match=False,
    )


def _read_table(table_path: str) -> pd.DataFrame:
    try:
        return DeltaTable(table_path).to_pandas()
    except TableNotFoundError:
        return pd.DataFrame()


def read_bronze() -> pd.DataFrame:
    """Raw ingest log, including ingest metadata and any replay duplicates.
    Read by rebuild.rebuild_silver_from_bronze() -- this is what makes bronze's
    "replay source of truth" contract real rather than aspirational.
    """
    return _read_table(config.BRONZE_TRANSACTIONS)


def read_silver() -> pd.DataFrame:
    """Cleaned, deduplicated, full-PII layer including the persisted feature
    vector. Read by rebuild.rebuild_gold_from_silver().
    """
    return _read_table(config.SILVER_TRANSACTIONS)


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
