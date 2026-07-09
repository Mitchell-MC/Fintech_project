"""Unit tests for src/fraud_aml/features.py -- the shared compute_features()/
update_state() pair that training and the live consumer both call against the
AccountStateStore interface, plus a parity test that actually enforces the
train/serve-skew claim (rather than just documenting it).
"""
import math
import uuid
from datetime import datetime, timedelta

import pytest

from fraud_aml import config
from fraud_aml.features import InMemoryAccountStore, _to_epoch, compute_features, update_state
from fraud_aml.geo_utils import haversine_km

BASE_TS = datetime(2024, 1, 15, 8, 0, 0)


def _txn(account_id, event_ts, amount=50.0, geo_lat=40.0, geo_lon=-74.0, device_id="DEV-1", channel="card_present"):
    return {
        "transaction_id": str(uuid.uuid4()),
        "account_id": account_id,
        "event_ts": event_ts,
        "amount": amount,
        "geo_lat": geo_lat,
        "geo_lon": geo_lon,
        "device_id": device_id,
        "channel": channel,
    }


# --- amount_zscore ---

def test_amount_zscore_zero_with_no_history():
    store = InMemoryAccountStore()
    txn = _txn("ACC-1", BASE_TS, amount=100.0)
    feats = compute_features(txn, store)
    assert feats["amount_zscore"] == 0.0


def test_amount_zscore_zero_below_min_history_count():
    # n < 3 prior transactions -> fallback to 0.0 even though std would be nonzero.
    store = InMemoryAccountStore()
    for i, amt in enumerate([80.0, 120.0]):
        txn = _txn("ACC-1", BASE_TS + timedelta(minutes=i), amount=amt)
        update_state(txn, store)
    txn3 = _txn("ACC-1", BASE_TS + timedelta(minutes=2), amount=200.0)
    assert compute_features(txn3, store)["amount_zscore"] == 0.0


def test_amount_zscore_computed_after_three_prior_txns():
    store = InMemoryAccountStore()
    amounts = [80.0, 100.0, 120.0]
    for i, amt in enumerate(amounts):
        txn = _txn("ACC-1", BASE_TS + timedelta(minutes=i), amount=amt)
        update_state(txn, store)

    n, mean, std = store.get_amount_stats("ACC-1")
    expected_mean = sum(amounts) / len(amounts)
    expected_std = math.sqrt(sum((a - expected_mean) ** 2 for a in amounts) / len(amounts))
    assert n == 3
    assert mean == pytest.approx(expected_mean)
    assert std == pytest.approx(expected_std)

    txn4 = _txn("ACC-1", BASE_TS + timedelta(minutes=3), amount=140.0)
    feats = compute_features(txn4, store)
    assert feats["amount_zscore"] == pytest.approx((140.0 - expected_mean) / expected_std)


# --- velocity_count_10min ---

def test_velocity_count_only_includes_prior_txns_in_window():
    store = InMemoryAccountStore()
    for minutes_offset in (0, 5, 12):
        txn = _txn("ACC-1", BASE_TS + timedelta(minutes=minutes_offset))
        update_state(txn, store)

    # "Now" is 15 minutes after the first txn; window is config.VELOCITY_WINDOW_MINUTES (10).
    # Cutoff = 5 minutes -> the txn at 0 min falls outside, the ones at 5 and 12 fall inside.
    txn_now = _txn("ACC-1", BASE_TS + timedelta(minutes=15))
    feats = compute_features(txn_now, store)
    assert feats["velocity_count_10min"] == 2


# --- geo_velocity_kmh ---

def test_geo_velocity_matches_haversine_distance_over_time():
    store = InMemoryAccountStore()
    first = _txn("ACC-1", BASE_TS, geo_lat=40.7128, geo_lon=-74.0060)  # NYC
    update_state(first, store)

    second = _txn("ACC-1", BASE_TS + timedelta(hours=1), geo_lat=40.7306, geo_lon=-73.9866)  # a few km away
    feats = compute_features(second, store)

    expected_dist_km = haversine_km(40.7128, -74.0060, 40.7306, -73.9866)
    assert feats["geo_velocity_kmh"] == pytest.approx(expected_dist_km, rel=1e-6)


def test_geo_velocity_capped_at_20000_kmh():
    store = InMemoryAccountStore()
    first = _txn("ACC-1", BASE_TS, geo_lat=40.7128, geo_lon=-74.0060)  # NYC
    update_state(first, store)

    # Antipodal-ish point one second later -- raw velocity is astronomically high.
    second = _txn("ACC-1", BASE_TS + timedelta(seconds=1), geo_lat=-40.7128, geo_lon=105.9940)
    feats = compute_features(second, store)
    assert feats["geo_velocity_kmh"] == 20000.0


def test_geo_velocity_zero_with_no_prior_location():
    store = InMemoryAccountStore()
    txn = _txn("ACC-1", BASE_TS)
    assert compute_features(txn, store)["geo_velocity_kmh"] == 0.0


# --- is_new_device ---

def test_device_novelty_flips_after_first_seen():
    store = InMemoryAccountStore()
    first = _txn("ACC-1", BASE_TS, device_id="DEV-A")
    assert compute_features(first, store)["is_new_device"] == 1
    update_state(first, store)

    second = _txn("ACC-1", BASE_TS + timedelta(minutes=1), device_id="DEV-A")
    assert compute_features(second, store)["is_new_device"] == 0

    third = _txn("ACC-1", BASE_TS + timedelta(minutes=2), device_id="DEV-B")
    assert compute_features(third, store)["is_new_device"] == 1


# --- hour_sin / hour_cos ---

def test_hour_cyclical_encoding_from_iso_string_timestamp():
    store = InMemoryAccountStore()
    txn = _txn("ACC-1", "2024-01-15T09:45:00")
    feats = compute_features(txn, store)
    assert feats["hour_sin"] == pytest.approx(math.sin(2 * math.pi * 9 / 24))
    assert feats["hour_cos"] == pytest.approx(math.cos(2 * math.pi * 9 / 24))


# --- channel_is_cnp ---

@pytest.mark.parametrize(
    "channel,expected",
    [("card_not_present", 1), ("card_present", 0), ("wire_transfer", 0)],
)
def test_channel_is_cnp_flag(channel, expected):
    store = InMemoryAccountStore()
    txn = _txn("ACC-1", BASE_TS, channel=channel)
    assert compute_features(txn, store)["channel_is_cnp"] == expected


# --- compute_features / update_state ordering (no leakage) ---

def test_compute_features_has_no_side_effects_before_update_state():
    store = InMemoryAccountStore()
    txn = _txn("ACC-1", BASE_TS, amount=100.0, device_id="DEV-A")

    feats_first_call = compute_features(txn, store)
    feats_second_call = compute_features(txn, store)  # no update_state in between
    assert feats_first_call == feats_second_call

    n_before, _, _ = store.get_amount_stats("ACC-1")
    assert n_before == 0

    update_state(txn, store)
    n_after, _, _ = store.get_amount_stats("ACC-1")
    assert n_after == 1


def test_to_epoch_handles_datetime_str_and_numeric():
    dt = datetime(2024, 1, 15, 8, 0, 0)
    assert _to_epoch(dt) == dt.timestamp()
    assert _to_epoch(dt.isoformat()) == dt.timestamp()
    assert _to_epoch(1_700_000_000.0) == 1_700_000_000.0


# --- train/serve feature parity against a live Redis-backed store ---

@pytest.fixture
def redis_store():
    redis_lib = pytest.importorskip("redis")
    from fraud_aml.streaming.state_store import RedisAccountStore

    client = redis_lib.Redis(
        host=config.REDIS_HOST, port=config.REDIS_PORT, db=config.REDIS_DB,
        decode_responses=True, socket_connect_timeout=1,
    )
    try:
        client.ping()
    except redis_lib.exceptions.RedisError:
        pytest.skip(
            f"Redis not reachable at {config.REDIS_HOST}:{config.REDIS_PORT} -- "
            "start it with `docker compose up -d redis` to run this parity test"
        )
    return RedisAccountStore(client)


def test_train_serve_feature_parity_against_redis(redis_store):
    # Unique per run so repeated local runs never collide with leftover Redis state.
    account_id = f"ACC-PARITY-{uuid.uuid4().hex[:10]}"
    in_memory_store = InMemoryAccountStore()

    txns = [
        _txn(account_id, BASE_TS, amount=60.0, geo_lat=40.7128, geo_lon=-74.0060, device_id="DEV-A", channel="card_present"),
        _txn(account_id, BASE_TS + timedelta(minutes=4), amount=75.0, geo_lat=40.7130, geo_lon=-74.0055, device_id="DEV-A", channel="card_not_present"),
        _txn(account_id, BASE_TS + timedelta(minutes=9), amount=500.0, geo_lat=34.0522, geo_lon=-118.2437, device_id="DEV-B", channel="card_not_present"),
        _txn(account_id, BASE_TS + timedelta(hours=2), amount=9_500.0, geo_lat=34.0522, geo_lon=-118.2437, device_id="DEV-B", channel="wire_transfer"),
    ]

    for txn in txns:
        feats_memory = compute_features(txn, in_memory_store)
        feats_redis = compute_features(txn, redis_store)
        assert feats_memory == pytest.approx(feats_redis)
        update_state(txn, in_memory_store)
        update_state(txn, redis_store)
