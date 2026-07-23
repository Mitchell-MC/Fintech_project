"""Tests the consumer's Write-Audit-Publish flush at the circuit-breaker path:
a batch that fails audit must NOT be published, must be isolated to the
dead-letter topic, and must trip BatchAuditError -- all without touching Kafka
or the production Delta tables.
"""
import json

import pytest

from fraud_aml.lakehouse.audit import BatchAuditError
from fraud_aml.streaming import consumer


class FakeProducer:
    def __init__(self):
        self.produced = []

    def produce(self, topic, key=None, value=None):
        self.produced.append({"topic": topic, "key": key, "value": value})

    def poll(self, _):
        pass


def _bronze(txn_id):
    return {"transaction_id": txn_id, "event_ts": "2026-07-01T12:00:00+00:00", "account_id": "ACC-1"}


def _gold(txn_id):
    return {"transaction_id": txn_id, "event_ts": "2026-07-01T12:00:00+00:00", "is_alert": False}


def test_flush_trips_breaker_and_isolates_duplicate_batch(monkeypatch):
    import fraud_aml.config as config

    # A live-freshness window shouldn't matter here; the dup-key check trips first.
    monkeypatch.setattr(config, "BATCH_FRESHNESS_MAX_AGE_HOURS", None)

    # If the breaker works, these publish writers must never be called.
    monkeypatch.setattr(consumer.lake, "write_gold_batch", lambda *a, **k: pytest.fail("published a bad batch!"))
    monkeypatch.setattr(consumer.lake, "write_bronze_batch", lambda *a, **k: pytest.fail("published a bad batch!"))
    monkeypatch.setattr(consumer.lake, "write_silver_batch", lambda *a, **k: pytest.fail("published a bad batch!"))

    bronze = [_bronze("T-1"), _bronze("T-1")]  # duplicate primary key
    silver = list(bronze)
    gold = [_gold("T-1"), _gold("T-1")]
    producer = FakeProducer()

    with pytest.raises(BatchAuditError):
        consumer.flush_batches(bronze, silver, gold, "batch-x", producer)

    # Whole batch isolated to the dead-letter topic.
    assert len(producer.produced) == 2
    assert all(p["topic"] == config.TOPIC_TRANSACTIONS_DEADLETTER for p in producer.produced)
    reason = json.loads(producer.produced[0]["value"])["reason"]
    assert "duplicate primary key" in reason

    # Buffers cleared so the shutdown flush doesn't re-audit the same bad batch.
    assert bronze == [] and silver == [] and gold == []


def test_flush_publishes_clean_batch(monkeypatch):
    import fraud_aml.config as config
    monkeypatch.setattr(config, "BATCH_FRESHNESS_MAX_AGE_HOURS", None)

    calls = {"bronze": 0, "silver": 0, "gold": 0}
    monkeypatch.setattr(consumer.lake, "write_bronze_batch", lambda *a, **k: calls.__setitem__("bronze", calls["bronze"] + 1))
    monkeypatch.setattr(consumer.lake, "write_silver_batch", lambda *a, **k: calls.__setitem__("silver", calls["silver"] + 1))
    monkeypatch.setattr(consumer.lake, "write_gold_batch", lambda *a, **k: calls.__setitem__("gold", calls["gold"] + 1))

    bronze = [_bronze("T-1"), _bronze("T-2")]
    silver = list(bronze)
    gold = [_gold("T-1"), _gold("T-2")]
    producer = FakeProducer()

    consumer.flush_batches(bronze, silver, gold, "batch-ok", producer)

    assert calls == {"bronze": 1, "silver": 1, "gold": 1}
    assert producer.produced == []  # nothing quarantined
    assert bronze == [] and silver == [] and gold == []
