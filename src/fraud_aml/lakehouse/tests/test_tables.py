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
