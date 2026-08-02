"""Rebuild downstream lakehouse layers from upstream ones.

This is what makes bronze's "replay source of truth" contract real: without a
code path that reads bronze, silver and gold are siblings of it rather than
derivatives, and the claim is only a comment.

The two rebuilds have deliberately different costs:

  bronze -> silver  replays per-account state in event order, because the
                    feature vector depends on state as of each event and bronze
                    stores no features. Necessarily whole-history: there is no
                    way to rebuild a date slice without warm state from before
                    it. This is the only place a state replay is needed.

  silver -> gold    is a pure function of silver. Silver persists the exact
                    features each row was scored on, and the AML structuring
                    window is derived from silver's own rows, so no Redis and
                    no history replay are involved.

Both write through the merge-based writers in lakehouse/tables.py, so a rebuild
is idempotent and can be re-run safely.
"""
import json
import sys
from typing import List, Optional

import xgboost as xgb

from fraud_aml import config
from fraud_aml.aml.rules import evaluate_aml_rules, load_watchlist_normalized
from fraud_aml.features import (
    FEATURE_COLUMNS,
    InMemoryAccountStore,
    _to_epoch,
    compute_features,
    update_state,
)
from fraud_aml.lakehouse import tables as lake
from fraud_aml.scoring import build_gold_record

WIRE_CHANNELS = ("wire_transfer", "ach_transfer")


def _load_model() -> xgb.XGBClassifier:
    """Loads the committed XGBoost artifact used by the live consumer."""
    model = xgb.XGBClassifier()
    model.load_model(config.MODEL_PATH)
    return model


def rebuild_silver_from_bronze() -> int:
    """Rebuilds silver by replaying bronze through a fresh in-memory state store.

    Bronze rows are ordered by event time and deduplicated on transaction_id
    (keeping the earliest ingest), then each event's features are recomputed
    against state from strictly-earlier events -- the same no-leakage ordering
    the streaming consumer uses.

    Returns:
        int: Number of silver rows actually merged, excluding any rejected by
            silver's expectations.ENUM_CONTRACT enforcement. 0 if bronze is empty.
    """
    bronze = lake.read_bronze()
    if bronze.empty:
        return 0

    ordered = (
        bronze.sort_values("event_ts")
        .drop_duplicates(subset=["transaction_id"], keep="first")
    )
    ingest_cols = [c for c in ordered.columns if c.startswith("_")]
    events = ordered.drop(columns=ingest_cols).to_dict("records")

    store = InMemoryAccountStore()
    records = []
    for event in events:
        feats = compute_features(event, store)
        # Commit after computing, so an event never contributes to its own features.
        update_state(event, store)
        records.append({**event, **feats})

    rejected = lake.write_silver_batch(records)
    if rejected:
        print(f"  rebuild_silver_from_bronze: rejected {len(rejected)} record(s) "
              "failing the enum contract", file=sys.stderr)
    return len(records) - len(rejected)


def rebuild_gold_from_silver(
    model: Optional[xgb.XGBClassifier] = None,
    watchlist_names: Optional[set] = None,
) -> int:
    """Re-scores every silver row and rewrites gold, without touching Redis.

    Reads the persisted feature vector rather than recomputing it, so the model
    sees exactly the inputs it saw live. The AML structuring window is
    reconstructed from silver's own wire/ACH rows in event order, mirroring how
    the consumer queries state before committing the current event.

    Args:
        model (Optional[xgb.XGBClassifier]): Override the committed artifact,
            e.g. to re-score history under a candidate model.
        watchlist_names (Optional[set]): Override the normalized watchlist,
            e.g. to re-screen history against an updated sanctions list.

    Returns:
        int: Number of gold rows written. 0 if silver is empty.

    Raises:
        ValueError: If silver predates feature persistence and is missing any
            column in features.FEATURE_COLUMNS.
    """
    silver = lake.read_silver()
    if silver.empty:
        return 0

    missing = [c for c in FEATURE_COLUMNS if c not in silver.columns]
    if missing:
        raise ValueError(
            f"silver is missing feature columns {missing}; it was written before "
            "features were persisted. Run rebuild_silver_from_bronze() first."
        )

    model = model if model is not None else _load_model()
    if watchlist_names is None:
        watchlist_names = load_watchlist_normalized()

    rows = silver.sort_values("event_ts").to_dict("records")
    scores = model.predict_proba([[row[c] for c in FEATURE_COLUMNS] for row in rows])[:, 1]

    # Reason: reuse the real state store for the wire window only. Features are
    # read from silver, not recomputed -- this store exists purely to reproduce
    # "prior wire txns within the window" in the same order the consumer saw them.
    wire_store = InMemoryAccountStore()
    enriched_events = []
    for row, score in zip(rows, scores):
        epoch = _to_epoch(row["event_ts"])
        recent_wire = wire_store.get_recent_wire_txns(
            row["account_id"], epoch, config.STRUCTURING_WINDOW_HOURS
        )
        aml_flags = evaluate_aml_rules(row, recent_wire, watchlist_names)
        if row.get("channel") in WIRE_CHANNELS:
            wire_store.record_wire_txn(
                row["account_id"], epoch, float(row["amount"]), row["transaction_id"]
            )
        enriched_events.append(build_gold_record(row, float(score), aml_flags))

    lake.write_gold_batch(enriched_events)
    return len(enriched_events)


def rebuild_all(
    model: Optional[xgb.XGBClassifier] = None,
    watchlist_names: Optional[set] = None,
) -> dict:
    """Rebuilds silver from bronze, then gold from silver.

    Args:
        model (Optional[xgb.XGBClassifier]): Passed through to the gold rebuild.
        watchlist_names (Optional[set]): Passed through to the gold rebuild.

    Returns:
        dict: {"silver_rows": int, "gold_rows": int}
    """
    silver_rows = rebuild_silver_from_bronze()
    gold_rows = rebuild_gold_from_silver(model=model, watchlist_names=watchlist_names)
    return {"silver_rows": silver_rows, "gold_rows": gold_rows}


if __name__ == "__main__":
    print(json.dumps(rebuild_all(), indent=2))
