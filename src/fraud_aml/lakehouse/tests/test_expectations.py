"""Unit tests for the lakehouse expectation checks.

These validate the *validator*: each expectation must fire on bad data and stay
quiet on good data, or validate_lakehouse() is worse than nothing -- a check
that always passes reads as a guarantee while providing none.
"""
import uuid

import pandas as pd
import pytest

from fraud_aml import config
from fraud_aml.lakehouse import expectations as exp
from fraud_aml.lakehouse import tables as lake


@pytest.fixture(autouse=True)
def isolated_lakehouse(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BRONZE_TRANSACTIONS", str(tmp_path / "bronze" / "transactions"))
    monkeypatch.setattr(config, "SILVER_TRANSACTIONS", str(tmp_path / "silver" / "transactions"))
    monkeypatch.setattr(config, "GOLD_RECONCILED", str(tmp_path / "gold" / "fact_transaction_risk"))
    monkeypatch.setattr(config, "GOLD_AML_FLAGS", str(tmp_path / "gold" / "aml_flags"))


# --- individual expectations ---

def test_must_not_exist_fires_when_column_present():
    df = pd.DataFrame([{"customer_name": "Jane Doe"}])
    assert exp.MustNotExist().check(df, "customer_name", "gold") is not None


def test_must_not_exist_passes_when_column_absent():
    df = pd.DataFrame([{"customer_name_masked": "J*** D**"}])
    assert exp.MustNotExist().check(df, "customer_name", "gold") is None


def test_not_null_fires_on_nulls_and_reports_the_count():
    df = pd.DataFrame([{"amount": 1.0}, {"amount": None}, {"amount": None}])
    violation = exp.NotNull().check(df, "amount", "silver")
    assert violation is not None
    assert "2 null" in violation.detail


def test_unique_fires_on_duplicates():
    df = pd.DataFrame([{"transaction_id": "T1"}, {"transaction_id": "T1"}])
    assert exp.Unique().check(df, "transaction_id", "gold") is not None


def test_unique_passes_on_distinct_values():
    df = pd.DataFrame([{"transaction_id": "T1"}, {"transaction_id": "T2"}])
    assert exp.Unique().check(df, "transaction_id", "gold") is None


@pytest.mark.parametrize("score", [-0.01, 1.01, 42.0])
def test_range_fires_outside_bounds(score):
    df = pd.DataFrame([{"fraud_score": score}])
    assert exp.Range(0.0, 1.0).check(df, "fraud_score", "gold") is not None


@pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
def test_range_passes_on_inclusive_bounds(score):
    df = pd.DataFrame([{"fraud_score": score}])
    assert exp.Range(0.0, 1.0).check(df, "fraud_score", "gold") is None


def test_range_ignores_nulls():
    """Null handling belongs to NotNull; Range must not double-report it."""
    df = pd.DataFrame([{"fraud_score": None}])
    assert exp.Range(0.0, 1.0).check(df, "fraud_score", "gold") is None


def test_accepted_values_fires_on_unexpected_value():
    df = pd.DataFrame([{"model_version": "rogue-model"}])
    assert exp.AcceptedValues([config.MODEL_VERSION]).check(df, "model_version", "gold") is not None


def test_missing_column_is_reported_for_value_expectations():
    df = pd.DataFrame([{"other": 1}])
    violation = exp.Unique().check(df, "transaction_id", "gold")
    assert violation is not None
    assert "missing" in violation.detail


# --- enum contract (bronze detection / silver enforcement) ---

def test_enum_violations_fires_on_out_of_contract_channel():
    violations = exp.enum_violations({"channel": "bogus_channel"}, "bronze")
    assert len(violations) == 1
    assert violations[0].column == "channel"
    assert violations[0].expectation == "EnumDeviation"


def test_enum_violations_passes_on_accepted_value():
    assert exp.enum_violations({"channel": "wire_transfer"}, "bronze") == []


def test_enum_violations_skips_absent_fields():
    """A missing field is a completeness concern (NotNull), not an enum
    deviation -- most callers only populate a subset of ENUM_CONTRACT columns."""
    assert exp.enum_violations({"account_id": "ACC-1"}, "bronze") == []


def test_enum_violations_checks_every_contract_column():
    record = {
        "channel": "teleport", "currency": "CAD", "merchant_category": "casino",
        "geo_country": "ZZ", "fraud_pattern": "unknown", "aml_pattern": "unknown",
        "is_fraud": 2, "is_aml_pattern": -1,
    }
    violations = exp.enum_violations(record, "bronze")
    assert {v.column for v in violations} == set(exp.ENUM_CONTRACT.keys())


def test_detect_bronze_deviations_flags_across_the_whole_batch():
    records = [{"channel": "card_present"}, {"channel": "bogus"}, {"channel": "wire_transfer"}]
    violations = exp.detect_bronze_deviations(records)
    assert len(violations) == 1
    assert violations[0].table == "bronze"


def test_enforce_silver_contract_rejects_only_bad_records():
    good = {"transaction_id": "T-1", "channel": "card_present"}
    bad = {"transaction_id": "T-2", "channel": "bogus"}
    accepted, rejected = exp.enforce_silver_contract([good, bad])
    assert accepted == [good]
    assert len(rejected) == 1
    assert rejected[0][0] == bad
    assert rejected[0][1][0].table == "silver"


def test_enforce_silver_contract_accepts_everything_when_no_violations():
    records = [{"channel": "card_present"}, {"channel": "ach_transfer"}]
    accepted, rejected = exp.enforce_silver_contract(records)
    assert accepted == records
    assert rejected == []


# --- referential integrity ---

def test_orphan_aml_flag_is_reported():
    flags = pd.DataFrame([{"transaction_id": "T-ORPHAN"}])
    gold = pd.DataFrame([{"transaction_id": "T-1"}])
    violations = exp.check_aml_flags_reference_gold(flags, gold)
    assert len(violations) == 1
    assert "not present in gold" in violations[0].detail


def test_referenced_aml_flag_passes():
    flags = pd.DataFrame([{"transaction_id": "T-1"}])
    gold = pd.DataFrame([{"transaction_id": "T-1"}, {"transaction_id": "T-2"}])
    assert exp.check_aml_flags_reference_gold(flags, gold) == []


def test_empty_flags_table_is_not_a_violation():
    assert exp.check_aml_flags_reference_gold(pd.DataFrame(), pd.DataFrame()) == []


# --- end to end against real Delta tables ---

def _event(**overrides):
    base = {
        "transaction_id": str(uuid.uuid4()),
        "account_id": "ACC-1",
        "event_ts": "2024-01-15T08:00:00",
        "customer_name": "Jane Doe",
        "amount": 100.0,
        "channel": "wire_transfer",
        "fraud_score": 0.42,
        "model_version": config.MODEL_VERSION,
        "amount_zscore": 0.0,
        "geo_velocity_kmh": 0.0,
        "aml_flag_count": 0,
        "aml_flags": [],
    }
    base.update(overrides)
    return base


def test_pipeline_written_lakehouse_passes_validation():
    event = _event()
    lake.write_silver_batch([event])
    lake.write_gold_batch([event])
    assert exp.validate_lakehouse() == []


def test_validation_catches_raw_pii_written_to_gold_by_another_writer():
    """The point of validating on disk: this bypasses write_gold_batch()
    entirely, which is precisely the case the writer unit tests cannot cover."""
    lake._write([_event()], config.GOLD_RECONCILED)  # raw customer_name, unmasked
    violations = exp.validate_lakehouse()
    assert any(v.column == "customer_name" and v.expectation == "MustNotExist" for v in violations)


def test_validation_catches_orphaned_audit_rows_after_gold_is_replaced():
    """aml_flags is insert-only while gold is upserted, so a gold rebuild that
    dropped a transaction would strand its audit rows."""
    flagged = _event(aml_flags=[
        {"rule_id": "AML-002-STRUCTURING", "rule_version": "aml-rules-v1", "reason": "structured"},
    ])
    lake.write_gold_batch([flagged])

    # Overwrite gold with the same row under a different transaction_id, so the
    # schema matches but the audit row's referent is gone.
    replacement = lake.read_gold().copy()
    replacement["transaction_id"] = "T-REBUILT"
    lake._write(replacement.to_dict("records"), config.GOLD_RECONCILED, mode="overwrite")

    violations = exp.validate_lakehouse()
    assert any(v.expectation == "Relationship" for v in violations)


def test_empty_lakehouse_reports_no_violations():
    assert exp.validate_lakehouse() == []
