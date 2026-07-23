"""Tests for the table-driven field mapping (governance/field_mapping.csv).

These lock in the two claims that matter: (1) the gold mapping reproduces the
exact PII-masking behavior the dashboard depends on (masked name + HMAC token,
raw name dropped, aml_flags serialized), so making it table-driven didn't change
the output; and (2) the mapping fails LOUD on a bad transform rather than
silently passing a field through un-masked -- the whole point of a governance
table is that you can trust what it says happened.
"""
import json

import pytest

from fraud_aml.governance.mappings import (
    FieldMappingTable,
    apply_layer_mapping,
    mask_name,
    tokenize_name,
)


def _gold_event():
    return {
        "transaction_id": "T-1",
        "event_ts": "2026-07-01T12:00:00+00:00",
        "account_id": "ACC-1",
        "customer_name": "Jane Q. Sanctioned",
        "card_number_masked": "**** **** **** 0001",
        "amount": 9600.0,
        "aml_flags": [{"rule_id": "AML-001-WATCHLIST-MATCH", "rule_version": "aml-rules-v1", "reason": "x"}],
        "fraud_score": 0.42,
    }


def test_gold_mapping_masks_tokenizes_and_drops_raw_name():
    out = apply_layer_mapping(_gold_event(), "gold")
    # Raw PII dropped from the analytics layer.
    assert "customer_name" not in out
    # Masked + tokenized replacements present and correct.
    assert out["customer_name_masked"] == mask_name("Jane Q. Sanctioned")
    assert out["customer_name_token"] == tokenize_name("Jane Q. Sanctioned")
    # aml_flags serialized to JSON, raw list dropped.
    assert "aml_flags" not in out
    assert json.loads(out["aml_flags_json"])[0]["rule_id"] == "AML-001-WATCHLIST-MATCH"
    # Non-PII fields pass through untouched.
    assert out["amount"] == 9600.0
    assert out["fraud_score"] == 0.42


def test_gold_mapping_column_set_matches_legacy_writer():
    # The exact column set the pre-table-driven write_gold_batch produced.
    out = apply_layer_mapping(_gold_event(), "gold")
    expected = (set(_gold_event()) - {"customer_name", "aml_flags"}) | {
        "customer_name_masked", "customer_name_token", "aml_flags_json",
    }
    assert set(out) == expected


def test_silver_mapping_retains_pii_and_standardizes():
    event = {
        "event_ts": "2026-07-01T12:00:00+00:00",
        "account_id": "ACC-1",
        "customer_name": "  Jane   Sanctioned  ",
        "card_number_masked": "**** 0001",
        "amount": "9600.0",  # arrives as string; silver enforces float
        "geo_lat": "40.1",
        "geo_lon": "-74.2",
    }
    out = apply_layer_mapping(event, "silver")
    # PII is retained in silver (needed for token re-resolution).
    assert "customer_name" in out
    assert out["customer_name"] == "Jane   Sanctioned"  # outer whitespace stripped
    # Defensive typing: strings coerced to float, loudly.
    assert out["amount"] == 9600.0 and isinstance(out["amount"], float)
    assert out["geo_lat"] == 40.1


def test_unknown_transform_fails_loud():
    bad = [{
        "layer": "gold", "source_field": "amount", "target_field": "amount",
        "transform": "totally_made_up", "drop_source": "false",
        "begin_date": "2020-01-01", "end_date": "",
    }]
    with pytest.raises(ValueError, match="unknown transform"):
        FieldMappingTable(bad)


def test_cast_float_rejects_empty_value_loudly():
    event = {"event_ts": "2026-07-01T12:00:00+00:00", "amount": "", "geo_lat": 1.0, "geo_lon": 2.0}
    with pytest.raises(ValueError):
        apply_layer_mapping(event, "silver")
