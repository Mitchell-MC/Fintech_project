"""Unit tests for the bronze -> silver -> gold rebuild path.

The claim under test is that bronze really is a replay source of truth: a
lakehouse rebuilt from bronze alone must reproduce what the streaming path
wrote. Silver's persisted feature vector is what lets the gold half of that be
a pure function, with no Redis and no history replay.
"""
import uuid
from datetime import datetime, timedelta

import numpy as np
import pytest

from fraud_aml import config, rebuild
from fraud_aml.features import FEATURE_COLUMNS, InMemoryAccountStore
from fraud_aml.lakehouse import tables as lake
from fraud_aml.streaming.consumer import process_event

BASE_TS = datetime(2024, 5, 2, 9, 0, 0)


@pytest.fixture(autouse=True)
def isolated_lakehouse(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BRONZE_TRANSACTIONS", str(tmp_path / "bronze" / "transactions"))
    monkeypatch.setattr(config, "SILVER_TRANSACTIONS", str(tmp_path / "silver" / "transactions"))
    monkeypatch.setattr(config, "GOLD_RECONCILED", str(tmp_path / "gold" / "fact_transaction_risk"))
    monkeypatch.setattr(config, "GOLD_AML_FLAGS", str(tmp_path / "gold" / "aml_flags"))


class _StubModel:
    """Deterministic score derived from the feature vector, so a re-score on the
    same features must reproduce the same number."""

    def predict_proba(self, X):
        rows = np.asarray(X, dtype=float)
        scores = np.clip(rows[:, 0] / 10_000.0, 0.0, 1.0)  # scaled by amount
        return np.column_stack([1.0 - scores, scores])


def _txn(account_id, offset_minutes=0, **overrides):
    base = {
        "transaction_id": str(uuid.uuid4()),
        "account_id": account_id,
        "event_ts": (BASE_TS + timedelta(minutes=offset_minutes)).isoformat(),
        "customer_name": "Jane Doe",
        "amount": 120.0,
        "channel": "card_not_present",
        "device_id": "DEV-A",
        "geo_lat": 40.7128,
        "geo_lon": -74.0060,
    }
    base.update(overrides)
    return base


def _events():
    account_id = f"ACC-{uuid.uuid4().hex[:8]}"
    other_id = f"ACC-{uuid.uuid4().hex[:8]}"
    return [
        _txn(account_id, 0, amount=80.0),
        _txn(account_id, 3, amount=150.0, device_id="DEV-B"),
        _txn(other_id, 5, amount=45.0),
        _txn(account_id, 9, amount=9_400.0, channel="wire_transfer"),
        _txn(account_id, 60, amount=9_500.0, channel="wire_transfer"),
        _txn(account_id, 120, amount=9_600.0, channel="wire_transfer"),
    ]


def _run_live_pipeline(events, watchlist=frozenset()):
    """Mirrors the consumer's write path: bronze raw, silver featurized, gold scored."""
    store = InMemoryAccountStore()
    model = _StubModel()
    silver_records, gold_records = [], []
    for event in events:
        silver, gold = process_event(event, model, set(watchlist), store)
        silver_records.append(silver)
        gold_records.append(gold)
    lake.write_bronze_batch(events, batch_tag="batch-1")
    lake.write_silver_batch(silver_records)
    lake.write_gold_batch(gold_records)
    return silver_records, gold_records


# --- bronze -> silver ---

def test_rebuild_silver_reproduces_the_live_feature_vector():
    """The whole point: replaying bronze must recompute the same features the
    streaming path derived from Redis state."""
    events = _events()
    live_silver, _ = _run_live_pipeline(events)

    rebuilt_count = rebuild.rebuild_silver_from_bronze()
    assert rebuilt_count == len(events)

    silver = lake.read_silver().set_index("transaction_id")
    for record in live_silver:
        row = silver.loc[record["transaction_id"]]
        for column in FEATURE_COLUMNS:
            assert row[column] == pytest.approx(record[column]), column


def test_rebuild_silver_deduplicates_bronze_replay_duplicates():
    """Bronze is append-only, so a replayed batch lands twice. Silver must still
    come out at one row per transaction."""
    events = _events()
    _run_live_pipeline(events)
    lake.write_bronze_batch(events, batch_tag="batch-2-replay")
    assert len(lake.read_bronze()) == 2 * len(events)

    rebuild.rebuild_silver_from_bronze()
    silver = lake.read_silver()
    assert len(silver) == len(events)
    assert silver["transaction_id"].is_unique


def test_rebuild_silver_on_empty_bronze_is_a_noop():
    assert rebuild.rebuild_silver_from_bronze() == 0


# --- silver -> gold ---

def test_rebuild_gold_reproduces_live_scores_and_flags():
    events = _events()
    _, live_gold = _run_live_pipeline(events)

    assert rebuild.rebuild_gold_from_silver(model=_StubModel(), watchlist_names=set()) == len(events)

    gold = lake.read_gold().set_index("transaction_id")
    for record in live_gold:
        row = gold.loc[record["transaction_id"]]
        assert row["fraud_score"] == pytest.approx(record["fraud_score"])
        assert bool(row["is_alert"]) == record["is_alert"]
        assert int(row["aml_flag_count"]) == record["aml_flag_count"]


def test_rebuild_gold_reproduces_the_structuring_flag():
    """The AML window is rebuilt from silver's own wire rows, not from Redis.
    Three sub-threshold wires inside the window must still trip AML-002."""
    events = _events()
    _, live_gold = _run_live_pipeline(events)
    live_flagged = {g["transaction_id"] for g in live_gold if g["aml_flag_count"] > 0}
    assert live_flagged, "fixture should produce at least one structuring flag"

    rebuild.rebuild_gold_from_silver(model=_StubModel(), watchlist_names=set())

    gold = lake.read_gold()
    rebuilt_flagged = set(gold.loc[gold["aml_flag_count"] > 0, "transaction_id"])
    assert rebuilt_flagged == live_flagged


def test_rebuild_gold_never_writes_raw_pii():
    _run_live_pipeline(_events())
    rebuild.rebuild_gold_from_silver(model=_StubModel(), watchlist_names=set())
    assert "customer_name" not in lake.read_gold().columns


def test_rebuild_gold_is_idempotent():
    events = _events()
    _run_live_pipeline(events)
    rebuild.rebuild_gold_from_silver(model=_StubModel(), watchlist_names=set())
    rebuild.rebuild_gold_from_silver(model=_StubModel(), watchlist_names=set())
    assert len(lake.read_gold()) == len(events)


def test_rebuild_gold_rescreens_against_an_updated_watchlist():
    """A newly-sanctioned entity is the real reason to re-score history."""
    events = _events()
    _run_live_pipeline(events)
    assert lake.read_gold()["aml_flag_count"].sum() > 0

    before = int(lake.read_gold()["aml_flag_count"].sum())
    rebuild.rebuild_gold_from_silver(model=_StubModel(), watchlist_names={"JANE DOE"})
    after = int(lake.read_gold()["aml_flag_count"].sum())
    assert after > before


def test_rebuild_gold_on_empty_silver_is_a_noop():
    assert rebuild.rebuild_gold_from_silver(model=_StubModel(), watchlist_names=set()) == 0


def test_rebuild_gold_rejects_silver_written_before_features_were_persisted():
    """Fail loudly rather than silently scoring on absent columns."""
    lake.write_silver_batch([_txn("ACC-LEGACY")])  # no feature columns
    with pytest.raises(ValueError, match="missing feature columns"):
        rebuild.rebuild_gold_from_silver(model=_StubModel(), watchlist_names=set())


# --- full chain ---

def test_rebuild_all_reconstructs_both_layers_from_bronze():
    events = _events()
    _run_live_pipeline(events)
    result = rebuild.rebuild_all(model=_StubModel(), watchlist_names=set())
    assert result == {"silver_rows": len(events), "gold_rows": len(events)}
