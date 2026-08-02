"""Unit tests for src/fraud_aml/lakehouse/tables.py -- the bronze/silver/gold
Delta writers, PII tokenization, and the insert-only AML audit table.
"""
import json
import uuid

import pytest

from fraud_aml import config
from fraud_aml.lakehouse import tables as lake


@pytest.fixture(autouse=True)
def isolated_lakehouse(tmp_path, monkeypatch):
    """Point every table path at a per-test tmp dir so tests never collide with
    each other or with a real local lakehouse/ directory."""
    monkeypatch.setattr(config, "BRONZE_TRANSACTIONS", str(tmp_path / "bronze" / "transactions"))
    monkeypatch.setattr(config, "SILVER_TRANSACTIONS", str(tmp_path / "silver" / "transactions"))
    monkeypatch.setattr(config, "GOLD_RECONCILED", str(tmp_path / "gold" / "fact_transaction_risk"))
    monkeypatch.setattr(config, "GOLD_AML_FLAGS", str(tmp_path / "gold" / "aml_flags"))


def _event(**overrides):
    base = {
        "transaction_id": str(uuid.uuid4()),
        "account_id": "ACC-1",
        "event_ts": "2024-01-15T08:00:00",
        "customer_name": "Jane Doe",
        "amount": 100.0,
        "channel": "card_present",
    }
    base.update(overrides)
    return base


# --- name masking / tokenization ---

def test_mask_name_keeps_first_letter_of_each_word():
    assert lake._mask_name("Jane Doe") == "J*** D**"


def test_mask_name_handles_empty_string():
    assert lake._mask_name("") == ""


def test_tokenize_name_is_deterministic():
    assert lake.tokenize_name("Jane Doe") == lake.tokenize_name("Jane Doe")


def test_tokenize_name_differs_for_different_names():
    assert lake.tokenize_name("Jane Doe") != lake.tokenize_name("John Doe")


# --- bronze/silver/gold writers ---

def test_write_bronze_batch_stamps_ingest_metadata():
    lake.write_bronze_batch([_event()], batch_tag="batch-1")
    df = lake._read_table(config.BRONZE_TRANSACTIONS)
    assert len(df) == 1
    assert df.iloc[0]["_batch_tag"] == "batch-1"
    assert "_ingested_ts" in df.columns


def test_write_silver_batch_strips_ingest_metadata_but_keeps_pii():
    event = _event()
    lake.write_silver_batch([{**event, "_batch_tag": "batch-1", "_ingested_ts": "x"}])
    df = lake._read_table(config.SILVER_TRANSACTIONS)
    assert len(df) == 1
    assert "_batch_tag" not in df.columns
    assert df.iloc[0]["customer_name"] == "Jane Doe"


def test_write_gold_batch_never_stores_raw_customer_name():
    enriched = _event(fraud_score=0.9, is_alert=True, aml_flags=[])
    lake.write_gold_batch([enriched])
    df = lake._read_table(config.GOLD_RECONCILED)
    assert "customer_name" not in df.columns
    assert df.iloc[0]["customer_name_masked"] == "J*** D**"
    assert df.iloc[0]["customer_name_token"] == lake.tokenize_name("Jane Doe")


def test_write_gold_batch_serializes_aml_flags_to_json_column():
    flags = [{"rule_id": "AML-001-WATCHLIST-MATCH", "rule_version": "aml-rules-v1", "reason": "matched"}]
    enriched = _event(fraud_score=0.1, is_alert=True, aml_flags=flags)
    lake.write_gold_batch([enriched])
    df = lake._read_table(config.GOLD_RECONCILED)
    assert json.loads(df.iloc[0]["aml_flags_json"]) == flags


def test_write_gold_batch_drops_the_raw_aml_flags_column():
    """aml_flags_json is the persisted form; the raw list<struct> column must
    not land in gold at all -- see test below for why."""
    enriched = _event(fraud_score=0.1, is_alert=True, aml_flags=[{"rule_id": "R", "rule_version": "v1", "reason": "x"}])
    lake.write_gold_batch([enriched])
    df = lake._read_table(config.GOLD_RECONCILED)
    assert "aml_flags" not in df.columns


def test_write_gold_batch_mixed_empty_and_populated_aml_flags_across_batches():
    """Regression: pyarrow infers an all-empty aml_flags batch as list<null>,
    so a later batch with real flag structs (list<struct<...>>) failed Delta's
    merge-time cast when the raw column was persisted. Excluding it entirely
    (see write_gold_batch) sidesteps the type-inference mismatch."""
    lake.write_gold_batch([_event(transaction_id="T-1", fraud_score=0.1, is_alert=False, aml_flags=[])])
    flagged = _event(
        transaction_id="T-2", fraud_score=0.1, is_alert=True,
        aml_flags=[{"rule_id": "AML-001-WATCHLIST-MATCH", "rule_version": "aml-rules-v1", "reason": "matched"}],
    )
    lake.write_gold_batch([flagged])  # must not raise
    df = lake.read_gold()
    assert len(df) == 2


# --- AML audit trail (insert-only satellite) ---

def test_gold_batch_with_no_flags_writes_no_aml_rows():
    lake.write_gold_batch([_event(fraud_score=0.1, is_alert=False, aml_flags=[])])
    df = lake.read_aml_flags()
    assert df.empty


def test_gold_batch_with_flags_writes_one_row_per_flag():
    flags = [
        {"rule_id": "AML-001-WATCHLIST-MATCH", "rule_version": "aml-rules-v1", "reason": "matched"},
        {"rule_id": "AML-002-STRUCTURING", "rule_version": "aml-rules-v1", "reason": "structured"},
    ]
    txn_id = str(uuid.uuid4())
    lake.write_gold_batch([_event(transaction_id=txn_id, fraud_score=0.1, is_alert=True, aml_flags=flags)])
    df = lake.read_aml_flags()
    assert len(df) == 2
    assert set(df["rule_id"]) == {"AML-001-WATCHLIST-MATCH", "AML-002-STRUCTURING"}
    assert all(df["transaction_id"] == txn_id)


def test_aml_flags_persist_across_multiple_gold_batches():
    """The audit trail is append-only across batches, independent of gold's
    own state -- this is the point of splitting it out as a satellite table."""
    flags = [{"rule_id": "AML-001-WATCHLIST-MATCH", "rule_version": "aml-rules-v1", "reason": "matched"}]
    lake.write_gold_batch([_event(fraud_score=0.1, is_alert=True, aml_flags=flags)])
    lake.write_gold_batch([_event(fraud_score=0.1, is_alert=True, aml_flags=flags)])
    df = lake.read_aml_flags()
    assert len(df) == 2


# --- enum contract: bronze detects, silver enforces/rejects ---

def test_write_bronze_batch_lands_deviant_event_but_flags_it():
    """Bronze is the raw replay log -- an out-of-contract value still gets
    written, it's just reported back to the caller."""
    violations = lake.write_bronze_batch([_event(channel="bogus_channel")], batch_tag="batch-1")
    df = lake._read_table(config.BRONZE_TRANSACTIONS)
    assert len(df) == 1
    assert df.iloc[0]["channel"] == "bogus_channel"
    assert len(violations) == 1
    assert violations[0].column == "channel"


def test_write_bronze_batch_returns_no_violations_for_conforming_events():
    assert lake.write_bronze_batch([_event()], batch_tag="batch-1") == []


def test_write_silver_batch_rejects_deviant_record_and_reports_it():
    rejected = lake.write_silver_batch([_event(channel="bogus_channel")])
    df = lake._read_table(config.SILVER_TRANSACTIONS)
    assert df.empty
    assert len(rejected) == 1
    assert rejected[0][0]["channel"] == "bogus_channel"


def test_write_silver_batch_merges_conforming_records_only():
    good = _event(transaction_id="T-GOOD", channel="card_present")
    bad = _event(transaction_id="T-BAD", channel="bogus_channel")
    rejected = lake.write_silver_batch([good, bad])
    df = lake._read_table(config.SILVER_TRANSACTIONS)
    assert list(df["transaction_id"]) == ["T-GOOD"]
    assert len(rejected) == 1
    assert rejected[0][0]["transaction_id"] == "T-BAD"


def test_write_silver_batch_returns_empty_list_when_all_conform():
    assert lake.write_silver_batch([_event()]) == []


# --- idempotency under replay ---

def test_write_bronze_batch_appends_on_replay():
    """Bronze is deliberately append-only: it logs what arrived when, so the
    same event re-ingested under a new batch tag is two ingest records."""
    event = _event()
    lake.write_bronze_batch([event], batch_tag="batch-1")
    lake.write_bronze_batch([event], batch_tag="batch-2")
    df = lake._read_table(config.BRONZE_TRANSACTIONS)
    assert len(df) == 2
    assert set(df["_batch_tag"]) == {"batch-1", "batch-2"}


def test_write_silver_batch_does_not_duplicate_on_replay():
    event = _event()
    lake.write_silver_batch([event])
    lake.write_silver_batch([event])
    df = lake._read_table(config.SILVER_TRANSACTIONS)
    assert len(df) == 1


def test_write_silver_batch_updates_existing_row_on_replay():
    event = _event(amount=100.0)
    lake.write_silver_batch([event])
    lake.write_silver_batch([{**event, "amount": 250.0}])
    df = lake._read_table(config.SILVER_TRANSACTIONS)
    assert len(df) == 1
    assert df.iloc[0]["amount"] == 250.0


def test_write_gold_batch_does_not_duplicate_on_replay():
    enriched = _event(fraud_score=0.9, is_alert=True, aml_flags=[])
    lake.write_gold_batch([enriched])
    lake.write_gold_batch([enriched])
    df = lake.read_gold()
    assert len(df) == 1


def test_write_gold_batch_rescore_overwrites_prior_score():
    """A re-score under a new model_version replaces the row rather than
    leaving two rows at the same transaction grain."""
    enriched = _event(fraud_score=0.10, model_version="v1", is_alert=False, aml_flags=[])
    lake.write_gold_batch([enriched])
    lake.write_gold_batch([{**enriched, "fraud_score": 0.95, "model_version": "v2", "is_alert": True}])
    df = lake.read_gold()
    assert len(df) == 1
    assert df.iloc[0]["fraud_score"] == 0.95
    assert df.iloc[0]["model_version"] == "v2"
    assert bool(df.iloc[0]["is_alert"]) is True


def test_duplicate_transaction_ids_within_one_batch_collapse_to_one_row():
    """Delta rejects a merge where one target row matches multiple source rows,
    so within-batch duplicates are collapsed before the merge (last wins)."""
    txn_id = str(uuid.uuid4())
    lake.write_silver_batch([
        _event(transaction_id=txn_id, amount=100.0),
        _event(transaction_id=txn_id, amount=300.0),
    ])
    df = lake._read_table(config.SILVER_TRANSACTIONS)
    assert len(df) == 1
    assert df.iloc[0]["amount"] == 300.0


def test_aml_flags_not_duplicated_on_replay():
    flags = [{"rule_id": "AML-001-WATCHLIST-MATCH", "rule_version": "aml-rules-v1", "reason": "matched"}]
    enriched = _event(fraud_score=0.1, is_alert=True, aml_flags=flags)
    lake.write_gold_batch([enriched])
    lake.write_gold_batch([enriched])
    df = lake.read_aml_flags()
    assert len(df) == 1


def test_aml_flags_replay_preserves_original_audit_row():
    """Insert-only means a replay must not rewrite an existing audit record --
    the original reason and _recorded_ts stand."""
    txn_id = str(uuid.uuid4())
    original = [{"rule_id": "AML-002-STRUCTURING", "rule_version": "aml-rules-v1", "reason": "original reason"}]
    lake.write_gold_batch([_event(transaction_id=txn_id, fraud_score=0.1, is_alert=True, aml_flags=original)])
    first_recorded_ts = lake.read_aml_flags().iloc[0]["_recorded_ts"]

    tampered = [{"rule_id": "AML-002-STRUCTURING", "rule_version": "aml-rules-v1", "reason": "rewritten reason"}]
    lake.write_gold_batch([_event(transaction_id=txn_id, fraud_score=0.1, is_alert=True, aml_flags=tampered)])

    df = lake.read_aml_flags()
    assert len(df) == 1
    assert df.iloc[0]["reason"] == "original reason"
    assert df.iloc[0]["_recorded_ts"] == first_recorded_ts


def test_aml_flags_new_rule_version_is_a_separate_audit_row():
    """rule_version is part of the grain, so re-running under a revised ruleset
    records a new flag rather than silently replacing the old one."""
    txn_id = str(uuid.uuid4())
    lake.write_gold_batch([_event(
        transaction_id=txn_id, fraud_score=0.1, is_alert=True,
        aml_flags=[{"rule_id": "AML-002-STRUCTURING", "rule_version": "aml-rules-v1", "reason": "v1 hit"}],
    )])
    lake.write_gold_batch([_event(
        transaction_id=txn_id, fraud_score=0.1, is_alert=True,
        aml_flags=[{"rule_id": "AML-002-STRUCTURING", "rule_version": "aml-rules-v2", "reason": "v2 hit"}],
    )])
    df = lake.read_aml_flags()
    assert len(df) == 2
    assert set(df["rule_version"]) == {"aml-rules-v1", "aml-rules-v2"}


# --- compliance token-join (read_silver_by_token) ---

def test_read_silver_by_token_resolves_matching_identity():
    lake.write_silver_batch([_event(customer_name="Jane Doe")])
    token = lake.tokenize_name("Jane Doe")
    result = lake.read_silver_by_token(token)
    assert len(result) == 1
    assert result.iloc[0]["customer_name"] == "Jane Doe"


def test_read_silver_by_token_returns_empty_for_unknown_token():
    lake.write_silver_batch([_event(customer_name="Jane Doe")])
    result = lake.read_silver_by_token("nonexistent-token")
    assert result.empty


def test_read_silver_by_token_on_empty_table_returns_empty_df():
    result = lake.read_silver_by_token("anything")
    assert result.empty


# --- read_gold on empty/missing table ---

def test_read_gold_returns_empty_df_when_table_missing():
    df = lake.read_gold()
    assert df.empty
