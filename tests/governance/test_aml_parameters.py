"""Tests for the SCD2 AML parameter table (governance/aml_parameters.csv).

This is the lineage the second design principle is about: an examiner asks "what
structuring window was in force on the day this transaction fired?" and the
answer comes from the effective-dated table, not git blame. The tests assert the
right row is resolved by event date, that the current row matches RULESET_VERSION
(so live flags are tagged correctly), and that overlapping/absent rows fail loud.
"""
import pytest

from fraud_aml.aml.parameters import (
    RULESET_VERSION,
    AmlParameterTable,
    AmlParameters,
    load_aml_parameters,
)


def test_effective_row_before_cutover_is_v0_48h():
    params = load_aml_parameters().effective("2024-06-01T00:00:00+00:00")
    assert params.ruleset_version == "aml-rules-v0"
    assert params.structuring_window_hours == 48


def test_effective_row_after_cutover_is_current_version():
    params = load_aml_parameters().effective("2026-07-01T00:00:00+00:00")
    assert params.ruleset_version == RULESET_VERSION
    assert params.structuring_window_hours == 24


def test_current_effective_row_matches_config_defaults():
    # The live/current table row and the config bootstrap defaults must agree,
    # or unit-tested behavior would silently diverge from production behavior.
    table_now = load_aml_parameters().effective("2026-07-01T00:00:00+00:00")
    from_config = AmlParameters.from_config()
    assert table_now.ctr_reporting_threshold == from_config.ctr_reporting_threshold
    assert table_now.structuring_window_hours == from_config.structuring_window_hours
    assert table_now.structuring_min_txn_count == from_config.structuring_min_txn_count
    assert table_now.structuring_proximity_ratio == from_config.structuring_proximity_ratio
    assert table_now.ruleset_version == from_config.ruleset_version


def test_overlapping_scd2_rows_fail_loud():
    overlapping = AmlParameterTable([
        {"ctr_reporting_threshold": 10000, "structuring_window_hours": 24, "structuring_min_txn_count": 3,
         "structuring_proximity_ratio": 0.9, "ruleset_version": "a", "begin_date": "2020-01-01", "end_date": ""},
        {"ctr_reporting_threshold": 10000, "structuring_window_hours": 48, "structuring_min_txn_count": 3,
         "structuring_proximity_ratio": 0.9, "ruleset_version": "b", "begin_date": "2020-01-01", "end_date": ""},
    ])
    with pytest.raises(ValueError, match="overlapping"):
        overlapping.effective("2026-01-01")


def test_no_effective_row_fails_loud():
    table = AmlParameterTable([
        {"ctr_reporting_threshold": 10000, "structuring_window_hours": 24, "structuring_min_txn_count": 3,
         "structuring_proximity_ratio": 0.9, "ruleset_version": "a", "begin_date": "2020-01-01", "end_date": "2021-01-01"},
    ])
    with pytest.raises(ValueError, match="no effective row"):
        table.effective("2026-01-01")


def test_effective_params_flow_through_rules_and_tag_version():
    # A flag produced under the historical params must carry that version, proving
    # rule output is reconstructable from the effective-dated parameter row.
    from fraud_aml.aml.rules import check_structuring
    v0 = load_aml_parameters().effective("2024-06-01")
    flags = check_structuring([{"amount": 9200.0}, {"amount": 9400.0}], 9600.0, params=v0)
    assert len(flags) == 1
    assert flags[0].rule_version == "aml-rules-v0"
