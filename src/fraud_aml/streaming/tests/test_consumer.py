"""Unit tests for the consumer's per-event scoring path, focused on the
bronze/silver/gold record split.

The load-bearing assertion here is test_silver_carries_every_model_feature_column:
silver persisting the full point-in-time feature vector is what makes gold
reproducible from silver alone, without replaying history through a warm Redis.
"""
import uuid
from datetime import datetime, timedelta

import numpy as np
import pytest

from fraud_aml import config
from fraud_aml.features import FEATURE_COLUMNS, InMemoryAccountStore
from fraud_aml.streaming.consumer import process_event

BASE_TS = datetime(2024, 3, 1, 14, 30, 0)

# Scoring outputs belong to gold only -- silver is the pre-scoring layer.
GOLD_ONLY_COLUMNS = {
    "fraud_score",
    "model_version",
    "is_alert",
    "aml_flags",
    "aml_flag_count",
    "_scored_ts",
}


class _StubModel:
    """Returns a fixed fraud probability so tests assert on the record split,
    not on model behaviour (that's the eval gate's job)."""

    def __init__(self, proba: float = 0.10):
        self._proba = proba

    def predict_proba(self, X):
        return np.array([[1.0 - self._proba, self._proba]])


def _txn(**overrides):
    base = {
        "transaction_id": str(uuid.uuid4()),
        "account_id": "ACC-1",
        "event_ts": BASE_TS.isoformat(),
        "customer_name": "Jane Doe",
        "amount": 120.0,
        "channel": "card_not_present",
        "device_id": "DEV-A",
        "geo_lat": 40.7128,
        "geo_lon": -74.0060,
    }
    base.update(overrides)
    return base


@pytest.fixture
def store():
    return InMemoryAccountStore()


# --- silver carries the feature vector ---

def test_silver_carries_every_model_feature_column(store):
    """Silver must hold every column the model consumes, or gold cannot be
    rebuilt from silver without replaying state."""
    silver, _ = process_event(_txn(), _StubModel(), set(), store)
    assert set(FEATURE_COLUMNS).issubset(silver.keys())


def test_silver_keeps_the_original_event_fields(store):
    txn = _txn()
    silver, _ = process_event(txn, _StubModel(), set(), store)
    for key, value in txn.items():
        assert silver[key] == value


def test_silver_excludes_scoring_outputs(store):
    """Layer separation: silver is pre-scoring, so no model or rule output."""
    silver, _ = process_event(_txn(), _StubModel(), set(), store)
    assert GOLD_ONLY_COLUMNS.isdisjoint(silver.keys())


def test_gold_contains_scoring_outputs_and_features(store):
    _, gold = process_event(_txn(), _StubModel(proba=0.42), set(), store)
    assert GOLD_ONLY_COLUMNS.issubset(gold.keys())
    assert set(FEATURE_COLUMNS).issubset(gold.keys())
    assert gold["fraud_score"] == pytest.approx(0.42)
    assert gold["model_version"] == config.MODEL_VERSION


def test_silver_features_are_unrounded(store):
    """Gold rounds amount_zscore/geo_velocity_kmh for display; silver keeps full
    precision so a rebuild re-scores on exactly what the model originally saw."""
    account_id = f"ACC-{uuid.uuid4().hex[:8]}"
    # Three prior txns so amount_zscore becomes non-zero (n >= 3 in compute_features).
    for i, amount in enumerate([100.0, 150.0, 205.0]):
        process_event(
            _txn(account_id=account_id, amount=amount,
                 event_ts=(BASE_TS + timedelta(hours=i)).isoformat()),
            _StubModel(), set(), store,
        )
    # Move far enough that geo velocity is a non-round number.
    silver, gold = process_event(
        _txn(account_id=account_id, amount=980.0,
             event_ts=(BASE_TS + timedelta(hours=5)).isoformat(),
             geo_lat=34.0522, geo_lon=-118.2437),
        _StubModel(), set(), store,
    )
    assert silver["amount_zscore"] != 0.0
    assert gold["amount_zscore"] == pytest.approx(round(silver["amount_zscore"], 3))
    assert gold["geo_velocity_kmh"] == pytest.approx(round(silver["geo_velocity_kmh"], 1))


def test_silver_and_gold_are_independent_dicts(store):
    """Mutating one buffer's record must not corrupt the other's."""
    silver, gold = process_event(_txn(), _StubModel(), set(), store)
    gold["amount"] = -1.0
    assert silver["amount"] == 120.0


# --- state is still committed after scoring, not before ---

def test_features_use_state_from_before_the_current_event(store):
    """The first event for an account sees an empty velocity window; the second
    sees exactly one prior txn. Regression guard on update_state ordering."""
    account_id = f"ACC-{uuid.uuid4().hex[:8]}"
    first, _ = process_event(_txn(account_id=account_id), _StubModel(), set(), store)
    second, _ = process_event(
        _txn(account_id=account_id, event_ts=(BASE_TS + timedelta(minutes=2)).isoformat()),
        _StubModel(), set(), store,
    )
    assert first["velocity_count_10min"] == 0
    assert second["velocity_count_10min"] == 1
    assert first["is_new_device"] == 1
    assert second["is_new_device"] == 0


# --- AML flags reach gold ---

def test_watchlist_hit_flags_and_alerts_regardless_of_low_model_score(store):
    silver, gold = process_event(
        _txn(customer_name="Jane Doe"), _StubModel(proba=0.01), {"JANE DOE"}, store,
    )
    assert gold["aml_flag_count"] == 1
    assert gold["is_alert"] is True
    assert gold["aml_flags"][0]["rule_id"] == "AML-001-WATCHLIST-MATCH"
    assert "aml_flags" not in silver
