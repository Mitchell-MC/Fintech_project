"""Tests for Write-Audit-Publish: the batch circuit breaker and idempotent writes.

The Cloudflare-style failure is a *green* pipeline publishing duplicate rows. So
the key assertions here are that a batch with duplicate primary keys (or zero
rows, or stale data) RAISES before anything is published, and that re-publishing
the same events does NOT duplicate rows in the Delta table.
"""
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

from fraud_aml.lakehouse.audit import BatchAuditError, assert_batch, audit_batch


def _rec(txn_id, ts=None, **extra):
    rec = {"transaction_id": txn_id, "event_ts": ts or "2026-07-01T12:00:00+00:00"}
    rec.update(extra)
    return rec


# --- circuit breaker: audit_batch ---

def test_clean_batch_passes():
    report = audit_batch([_rec("T-1"), _rec("T-2"), _rec("T-3")])
    assert report.passed
    assert report.duplicate_keys == []
    assert report.row_count == 3


def test_duplicate_primary_keys_fail():
    report = audit_batch([_rec("T-1"), _rec("T-2"), _rec("T-1")])
    assert not report.passed
    assert "T-1" in report.duplicate_keys
    assert any("duplicate primary key" in f for f in report.failures)


def test_zero_rows_fails():
    report = audit_batch([])
    assert not report.passed
    assert any("zero rows" in f for f in report.failures)


def test_missing_primary_key_fails():
    report = audit_batch([{"event_ts": "2026-07-01T12:00:00+00:00"}])  # no transaction_id
    assert not report.passed
    assert any("missing primary key" in f for f in report.failures)


def test_freshness_fails_on_stale_batch_when_enabled():
    old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    report = audit_batch([_rec("T-1", ts=old)], freshness_max_age_hours=168)
    assert not report.passed
    assert any("stale batch" in f for f in report.failures)


def test_freshness_passes_on_recent_batch():
    fresh = datetime.now(timezone.utc).isoformat()
    report = audit_batch([_rec("T-1", ts=fresh)], freshness_max_age_hours=168)
    assert report.passed


def test_freshness_disabled_by_default_ignores_old_data():
    old = (datetime.now(timezone.utc) - timedelta(days=3650)).isoformat()
    assert audit_batch([_rec("T-1", ts=old)]).passed  # no freshness arg -> not checked


def test_assert_batch_raises_loud_on_failure():
    with pytest.raises(BatchAuditError) as exc:
        assert_batch([_rec("T-1"), _rec("T-1")])
    assert exc.value.failures


# --- idempotency: MERGE-on-transaction_id round-trip against real Delta ---

@pytest.fixture
def temp_lakehouse(monkeypatch):
    import fraud_aml.config as config
    from fraud_aml.governance import source_registry as sr

    tmp = Path(tempfile.mkdtemp())
    monkeypatch.setattr(config, "LAKEHOUSE_ROOT", tmp)
    sr.load_source_registry.cache_clear()
    yield tmp
    sr.load_source_registry.cache_clear()


def _gold_event(txn_id):
    return {
        "transaction_id": txn_id,
        "event_ts": "2026-07-01T12:00:00+00:00",
        "account_id": "ACC-1",
        "customer_name": "Jane Doe",
        "amount": 100.0,
        "channel": "card_present",
        "aml_flags": [],
        "is_alert": False,
        "fraud_score": 0.1,
    }


def test_replaying_a_batch_does_not_duplicate_rows(temp_lakehouse):
    from fraud_aml.lakehouse import tables as lake

    batch = [_gold_event("T-1"), _gold_event("T-2"), _gold_event("T-3")]
    lake.write_gold_batch(batch)
    lake.write_gold_batch(batch)  # exact replay (e.g. consumer restart / rebalance)

    gold = lake.read_gold()
    assert len(gold) == 3
    assert set(gold["transaction_id"]) == {"T-1", "T-2", "T-3"}


def test_overlapping_batch_inserts_only_new_ids(temp_lakehouse):
    from fraud_aml.lakehouse import tables as lake

    lake.write_gold_batch([_gold_event("T-1"), _gold_event("T-2")])
    lake.write_gold_batch([_gold_event("T-2"), _gold_event("T-3")])  # T-2 overlaps

    gold = lake.read_gold()
    assert len(gold) == 3
    assert set(gold["transaction_id"]) == {"T-1", "T-2", "T-3"}
