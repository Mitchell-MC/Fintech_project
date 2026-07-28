"""Unit tests for RedisAccountStore.

Primary target: the Welford round-trip. update_amount_stats() reads back a
*standard deviation* and reconstructs Welford's M2 from it as `std**2 * n`
(state_store.py:34-35), because the getter never exposes M2 directly. That
detour through sqrt and back is the one place per-account amount statistics can
silently drift from the InMemoryAccountStore the model was trained against --
which would be train/serve skew that no other test would catch.

These tests need Redis and skip with a clear message when it isn't reachable,
matching tests/features/test_features.py's parity test.
"""
import math
import uuid

import pytest
import redis as redis_lib

from fraud_aml import config
from fraud_aml.features import InMemoryAccountStore
from fraud_aml.streaming.state_store import RedisAccountStore


@pytest.fixture(scope="module")
def redis_client():
    client = redis_lib.Redis(
        host=config.REDIS_HOST, port=config.REDIS_PORT, db=config.REDIS_DB,
        decode_responses=True, socket_connect_timeout=1,
    )
    try:
        client.ping()
    except redis_lib.exceptions.RedisError:
        pytest.skip(
            f"Redis not reachable at {config.REDIS_HOST}:{config.REDIS_PORT} -- "
            "start it with `docker compose up -d redis` to run the state store tests"
        )
    return client


@pytest.fixture
def store(redis_client):
    return RedisAccountStore(redis_client)


@pytest.fixture
def account_id():
    """Unique per test so repeated local runs never inherit leftover Redis state."""
    return f"ACC-STATE-{uuid.uuid4().hex[:10]}"


# --- Welford amount statistics ---

def test_amount_stats_unknown_account_returns_zeros(store, account_id):
    assert store.get_amount_stats(account_id) == (0, 0.0, 0.0)


def test_amount_stats_after_one_txn_reports_zero_std(store, account_id):
    """std is undefined for a single observation; the contract is 0.0 so
    compute_features()'s `std > 0` guard suppresses the z-score."""
    store.update_amount_stats(account_id, 100.0)
    n, mean, std = store.get_amount_stats(account_id)
    assert (n, mean, std) == (1, 100.0, 0.0)


def test_welford_matches_population_std_ground_truth(store, account_id):
    amounts = [10.0, 20.0, 30.0, 40.0, 50.0]
    for amount in amounts:
        store.update_amount_stats(account_id, amount)

    n, mean, std = store.get_amount_stats(account_id)
    expected_mean = sum(amounts) / len(amounts)
    expected_std = math.sqrt(sum((a - expected_mean) ** 2 for a in amounts) / len(amounts))

    assert n == len(amounts)
    assert mean == pytest.approx(expected_mean)
    assert std == pytest.approx(expected_std)


def test_welford_matches_in_memory_store_step_for_step(store, account_id):
    """Train/serve parity for amount stats: the Redis store's M2 reconstruction
    must track InMemoryAccountStore, which carries M2 exactly. Any drift here is
    the model seeing a different z-score at serving time than in training."""
    in_memory = InMemoryAccountStore()
    amounts = [45.0, 12.5, 980.0, 3.75, 220.0, 61.0, 1500.0, 7.25]

    for amount in amounts:
        store.update_amount_stats(account_id, amount)
        in_memory.update_amount_stats(account_id, amount)

        redis_stats = store.get_amount_stats(account_id)
        memory_stats = in_memory.get_amount_stats(account_id)
        assert redis_stats[0] == memory_stats[0]
        assert redis_stats[1] == pytest.approx(memory_stats[1])
        assert redis_stats[2] == pytest.approx(memory_stats[2])


def test_welford_round_trip_does_not_drift_over_many_updates(store, account_id):
    """The sqrt/square round-trip is lossy in floating point. Over a long
    account history that loss must stay negligible, not compound."""
    in_memory = InMemoryAccountStore()
    for i in range(200):
        amount = 100.0 + (i % 37) * 13.5
        store.update_amount_stats(account_id, amount)
        in_memory.update_amount_stats(account_id, amount)

    _, redis_mean, redis_std = store.get_amount_stats(account_id)
    _, memory_mean, memory_std = in_memory.get_amount_stats(account_id)
    assert redis_mean == pytest.approx(memory_mean, rel=1e-9)
    assert redis_std == pytest.approx(memory_std, rel=1e-9)


def test_welford_handles_identical_amounts_without_negative_variance(store, account_id):
    """Zero variance is the classic Welford edge case -- floating point can push
    M2 slightly negative and make sqrt() raise."""
    for _ in range(5):
        store.update_amount_stats(account_id, 250.0)
    n, mean, std = store.get_amount_stats(account_id)
    assert n == 5
    assert mean == pytest.approx(250.0)
    assert std == pytest.approx(0.0, abs=1e-9)


# --- velocity window ---

def test_velocity_count_only_counts_txns_inside_the_window(store, account_id):
    now = 1_700_000_000.0
    store.record_txn_time(account_id, now - 1200)  # 20 min ago, outside
    store.record_txn_time(account_id, now - 120)   # 2 min ago, inside
    store.record_txn_time(account_id, now - 60)    # 1 min ago, inside
    assert store.get_velocity_count(account_id, now, 10) == 2


def test_record_txn_time_trims_entries_older_than_the_window(store, redis_client, account_id):
    """Trimming on write is what keeps per-account state bounded -- the reason
    this is cheap enough to do per event."""
    now = 1_700_000_000.0
    store.record_txn_time(account_id, now - 5000)
    store.record_txn_time(account_id, now)
    assert redis_client.zcard(f"acct:{account_id}:txn_times") == 1


# --- device set ---

def test_device_is_unknown_until_added(store, account_id):
    assert store.is_known_device(account_id, "DEV-A") is False
    store.add_device(account_id, "DEV-A")
    assert store.is_known_device(account_id, "DEV-A") is True
    assert store.is_known_device(account_id, "DEV-B") is False


# --- last location ---

def test_last_location_round_trips(store, account_id):
    assert store.get_last_location(account_id) is None
    store.set_last_location(account_id, 40.7128, -74.0060, 1_700_000_000.0)
    lat, lon, epoch = store.get_last_location(account_id)
    assert (lat, lon) == pytest.approx((40.7128, -74.0060))
    assert epoch == pytest.approx(1_700_000_000.0)


# --- wire/ACH structuring window ---

def test_recent_wire_txns_returns_amounts_inside_the_window(store, account_id):
    now = 1_700_000_000.0
    store.record_wire_txn(account_id, now - 100_000, 9_800.0, "TXN-OLD")  # >24h ago
    store.record_wire_txn(account_id, now - 3600, 9_500.0, "TXN-1")
    store.record_wire_txn(account_id, now - 60, 9_700.0, "TXN-2")

    recent = store.get_recent_wire_txns(account_id, now, 24)
    assert sorted(t["amount"] for t in recent) == [9_500.0, 9_700.0]


def test_equal_amounts_are_kept_as_separate_wire_txns(store, account_id):
    """Members are keyed `txn_id:amount`, so two distinct transfers of the same
    value both count toward structuring rather than collapsing into one."""
    now = 1_700_000_000.0
    store.record_wire_txn(account_id, now - 600, 9_500.0, "TXN-1")
    store.record_wire_txn(account_id, now - 300, 9_500.0, "TXN-2")
    assert len(store.get_recent_wire_txns(account_id, now, 24)) == 2


def test_wire_txn_amount_parses_when_txn_id_contains_a_colon(store, account_id):
    """The `txn_id:amount` packing is split with rpartition, so only the final
    colon delimits -- a colon inside the id must not corrupt the amount."""
    now = 1_700_000_000.0
    store.record_wire_txn(account_id, now - 60, 9_400.0, "TXN:WITH:COLONS")
    recent = store.get_recent_wire_txns(account_id, now, 24)
    assert len(recent) == 1
    assert recent[0]["amount"] == pytest.approx(9_400.0)
