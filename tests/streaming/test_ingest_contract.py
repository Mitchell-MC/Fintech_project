"""Tests for the fail-loud ingest boundary: schema validation, dead-letter
quarantine, and structured logging.

The point of these is the second design principle -- the code must FAIL on bad
data, not swallow it. So the assertions here are mostly "this raises" and "the
bad payload ends up in the dead-letter record with the reason attached", which is
exactly the behavior a silent try/except would have hidden.
"""
import json
import logging

import pytest

from fraud_aml.observability import JsonFormatter, get_logger
from fraud_aml.schema import SchemaValidationError, validate_transaction
from fraud_aml.streaming.consumer import parse_and_validate
from fraud_aml.streaming.deadletter import build_dlq_envelope, dlq_key


def _valid_event(**overrides):
    event = {
        "transaction_id": "T-1",
        "event_ts": "2026-07-01T12:00:00+00:00",
        "account_id": "ACC-1",
        "customer_name": "Jane Doe",
        "card_number_masked": "**** 0001",
        "amount": 42.5,
        "currency": "USD",
        "merchant_id": "MER-1",
        "merchant_category": "grocery",
        "channel": "card_present",
        "geo_lat": 40.1,
        "geo_lon": -74.2,
        "geo_country": "US",
        "device_id": "DEV-1",
        "is_fraud": 0,
        "fraud_pattern": "normal",
        "is_aml_pattern": 0,
        "aml_pattern": "normal",
    }
    event.update(overrides)
    return event


# --- schema contract ---------------------------------------------------------

def test_valid_event_passes_and_returns_unchanged():
    event = _valid_event()
    assert validate_transaction(event) is event


def test_extra_unknown_field_is_forward_compatible():
    # A new upstream field must not be an outage.
    validate_transaction(_valid_event(new_upstream_field="whatever"))


@pytest.mark.parametrize("mutation", [
    {"amount": "not-a-number"},
    {"amount": -5.0},
    {"amount": 0},
    {"geo_lat": 999.0},
    {"geo_lon": -1000.0},
    {"account_id": ""},
    {"event_ts": "not-a-timestamp"},
])
def test_bad_event_fails_loud(mutation):
    with pytest.raises(SchemaValidationError):
        validate_transaction(_valid_event(**mutation))


def test_missing_required_field_fails_loud():
    event = _valid_event()
    del event["account_id"]
    with pytest.raises(SchemaValidationError):
        validate_transaction(event)


def test_numeric_string_amount_is_coerced_not_rejected():
    # "42.5" is a legitimately serialized number, unlike "not-a-number".
    validate_transaction(_valid_event(amount="42.5"))


# --- parse_and_validate (the ingest-loop decision point) ---------------------

def test_parse_and_validate_rejects_unparseable_json():
    with pytest.raises(json.JSONDecodeError):
        parse_and_validate(b"{not valid json")


def test_parse_and_validate_rejects_valid_json_bad_schema():
    with pytest.raises(SchemaValidationError):
        parse_and_validate(json.dumps(_valid_event(amount=-1)).encode("utf-8"))


def test_parse_and_validate_accepts_good_event():
    raw = json.dumps(_valid_event()).encode("utf-8")
    assert parse_and_validate(raw)["account_id"] == "ACC-1"


# --- dead-letter quarantine --------------------------------------------------

def test_dlq_envelope_carries_reason_original_and_metadata():
    raw = json.dumps(_valid_event(amount=-1)).encode("utf-8")
    env = json.loads(build_dlq_envelope(raw, "amount must be > 0", source_topic="transactions.raw", source_offset=99))
    assert env["reason"] == "amount must be > 0"
    assert env["original"]["account_id"] == "ACC-1"  # original preserved for replay
    assert env["source_topic"] == "transactions.raw"
    assert env["source_offset"] == 99
    assert "quarantined_ts" in env


def test_dlq_envelope_preserves_unparseable_payload_as_text():
    env = json.loads(build_dlq_envelope(b"{broken", "unparseable"))
    assert env["original"] == "{broken"  # not lost -- kept verbatim for inspection


def test_dlq_key_uses_account_id_when_present():
    raw = json.dumps(_valid_event()).encode("utf-8")
    assert dlq_key(raw) == b"ACC-1"


def test_dlq_key_is_none_for_unparseable_payload():
    assert dlq_key(b"{broken") is None


# --- structured logging ------------------------------------------------------

def test_json_formatter_emits_structured_fields_with_extras():
    record = logging.LogRecord(
        name="fraud_aml.test", level=logging.ERROR, pathname=__file__, lineno=1,
        msg="quarantined event", args=(), exc_info=None,
    )
    record.reason = "amount must be > 0"
    record.source_offset = 7
    out = json.loads(JsonFormatter().format(record))
    assert out["level"] == "ERROR"
    assert out["logger"] == "fraud_aml.test"
    assert out["message"] == "quarantined event"
    assert out["reason"] == "amount must be > 0"
    assert out["source_offset"] == 7
    assert "ts" in out and "module" in out


def test_get_logger_is_idempotent_and_no_duplicate_handlers():
    a = get_logger("fraud_aml.test.dup")
    b = get_logger("fraud_aml.test.dup")
    assert a is b
    assert len(a.handlers) == 1
