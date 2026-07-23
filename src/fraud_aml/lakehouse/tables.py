"""Bronze/silver/gold Delta Lake writers (via delta-rs / the `deltalake` package --
no JVM or Spark cluster required, which matters on a plain Windows dev box with
no Java installed). Writes are micro-batched by the streaming consumer rather
than one row at a time, which mirrors how Spark Structured Streaming commits a
Delta version per micro-batch instead of per-event.

Silver/gold transformations are *table-driven*: which fields get cast, cleaned,
masked, or tokenized -- and in which layer -- is declared in
`governance/field_mapping.csv` (SCD2), applied here via
`fraud_aml.governance.mappings.apply_layer_mapping`. Adding a new PII field to
gold is a row insert, not an edit to this file. Physical layer paths come from
`governance/source_registry.csv` (multiple rows per layer are unioned on read).

Gold remains the PII-safe analytics layer by design: the gold mappings drop raw
customer_name and replace it with a masked display value plus a deterministic
HMAC token (for joining back to silver under elevated access). This stands in for
real column/row-level security (e.g. Unity Catalog) which this environment
doesn't have -- see README for the production equivalent.

Writes are *idempotent*: instead of a blind append, each batch is upserted with a
Delta MERGE keyed on `transaction_id` (insert-only on non-match). Re-delivering
an event after a consumer restart/rebalance, or re-running to backfill, does not
duplicate rows -- it's a no-op for already-present ids. This closes the
duplicate-row hole that append-only + at-least-once Kafka delivery would open.
"""
from datetime import datetime, timezone
from typing import List

import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import TableNotFoundError

from fraud_aml import config
from fraud_aml.governance.mappings import apply_layer_mapping, mask_name, tokenize_name  # noqa: F401 (re-exported)
from fraud_aml.governance.source_registry import load_source_registry

MERGE_KEY = "transaction_id"


def _upsert(path: str, records: List[dict], key: str = MERGE_KEY):
    """Idempotent write: MERGE on `key`, inserting only rows whose key isn't
    already present. Creates the table on first write. Never duplicates a row
    that's already been published (replay/backfill safe)."""
    if not records:
        return
    df = pd.DataFrame(records)
    if key not in df.columns:
        raise ValueError(f"cannot upsert into {path}: batch is missing merge key '{key}'")
    try:
        dt = DeltaTable(path)
    except TableNotFoundError:
        write_deltalake(path, df, mode="append")  # first write creates the table
        return
    source = pa.Table.from_pandas(df, preserve_index=False)
    (
        dt.merge(
            source=source,
            predicate=f"target.{key} = source.{key}",
            source_alias="source",
            target_alias="target",
        )
        .when_not_matched_insert_all()
        .execute()
    )


def write_bronze_batch(raw_events: List[dict], batch_tag: str):
    """Landing zone: the event exactly as received, plus ingestion metadata.
    Upserted on transaction_id so a replayed event keeps its first-seen metadata
    instead of landing twice."""
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for e in raw_events:
        row = dict(e)
        row["_source"] = "kafka:" + config.TOPIC_TRANSACTIONS_RAW
        row["_load_ts"] = now
        row["_batch_tag"] = batch_tag
        rows.append(row)
    _upsert(load_source_registry().primary("bronze"), rows)


def write_silver_batch(cleaned_events: List[dict]):
    """Standardized, typed transactions per the silver field mappings -- still
    contains raw PII (customer_name), which is why silver access should be
    restricted to compliance/ops roles."""
    rows = [apply_layer_mapping(e, "silver") for e in cleaned_events]
    _upsert(load_source_registry().primary("silver"), rows)


def write_gold_batch(scored_events: List[dict]):
    """PII-masked, risk-scored analytics mart. The gold field mappings drop raw
    customer_name (replaced by masked value + HMAC token) and serialize aml_flags.
    Safe for general BI/dashboard access."""
    rows = [apply_layer_mapping(e, "gold") for e in scored_events]
    _upsert(load_source_registry().primary("gold"), rows)


def _read_layer_union(layer: str) -> pd.DataFrame:
    """Read and union every registered source path for a layer (SCD2-effective now)."""
    frames = [DeltaTable(p).to_pandas() for p in load_source_registry().sources(layer)]
    if not frames:
        raise ValueError(f"no source paths registered for layer {layer!r}")
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def read_gold(limit: int = None) -> pd.DataFrame:
    df = _read_layer_union("gold")
    df = df.sort_values("event_ts", ascending=False)
    return df.head(limit) if limit else df


def read_silver_by_token(customer_name_token: str) -> pd.DataFrame:
    """Elevated-access lookup: resolve a masked gold row's PII token back to the
    real customer_name by joining against silver. Stands in for a compliance-role
    query against a restricted schema."""
    df = _read_layer_union("silver")
    df["customer_name_token"] = df["customer_name"].apply(tokenize_name)
    return df[df["customer_name_token"] == customer_name_token]
