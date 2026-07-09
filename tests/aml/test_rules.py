"""Unit tests for the deterministic AML rule engine (src/fraud_aml/aml/rules.py).

Every flagging assertion checks rule_id and rule_version, not just that *a*
flag fired -- the README/charter claim is that every AML flag is
reconstructable from a named, versioned rule, so the tests hold the code to
that claim rather than to "some flag came back."
"""
import pytest

from fraud_aml import config
from fraud_aml.aml.rules import (
    RULESET_VERSION,
    _normalize_name,
    check_structuring,
    check_watchlist_match,
    evaluate_aml_rules,
)

WATCHLIST = {_normalize_name("Jane Q. Sanctioned"), _normalize_name("Some Other Entity")}


def test_watchlist_exact_match_flags():
    flags = check_watchlist_match("Jane Q. Sanctioned", WATCHLIST)
    assert len(flags) == 1
    assert flags[0].rule_id == "AML-001-WATCHLIST-MATCH"
    assert flags[0].rule_version == RULESET_VERSION
    assert "Jane Q. Sanctioned" in flags[0].reason


def test_watchlist_no_match_returns_empty():
    assert check_watchlist_match("Not On Any List", WATCHLIST) == []


def test_watchlist_match_is_case_and_punctuation_insensitive():
    # Differs from the watchlist entry only in case and punctuation -- should
    # still normalize to the same key and match.
    flags = check_watchlist_match("jane q sanctioned!!", WATCHLIST)
    assert len(flags) == 1
    assert flags[0].rule_id == "AML-001-WATCHLIST-MATCH"


def _recent_wire_txns(amounts):
    return [{"amount": a} for a in amounts]


def test_structuring_flags_three_qualifying_transfers():
    # Two prior transfers just under the CTR threshold plus the current one:
    # 3 transfers >= 90% of $10,000 summing well past the $10,000 threshold.
    prior = _recent_wire_txns([9_200.0, 9_400.0])
    flags = check_structuring(prior, current_amount=9_600.0)
    assert len(flags) == 1
    assert flags[0].rule_id == "AML-002-STRUCTURING"
    assert flags[0].rule_version == RULESET_VERSION


def test_structuring_below_min_txn_count_not_flagged():
    # Only 2 qualifying transfers even though config.STRUCTURING_MIN_TXN_COUNT is 3.
    prior = _recent_wire_txns([9_200.0])
    flags = check_structuring(prior, current_amount=9_400.0)
    assert flags == []


def test_structuring_excludes_amounts_below_proximity_floor():
    # These amounts are real transfers but well under the 90%-of-threshold
    # proximity floor, so they shouldn't count as "structured just under the line."
    prior = _recent_wire_txns([1_000.0, 2_000.0])
    flags = check_structuring(prior, current_amount=1_500.0)
    assert flags == []


def test_structuring_excludes_amounts_at_or_above_ctr_threshold():
    # A transfer at/above the CTR threshold is a normal reportable transaction,
    # not a sub-threshold structuring pattern -- shouldn't count as a candidate.
    prior = _recent_wire_txns([config.CTR_REPORTING_THRESHOLD, config.CTR_REPORTING_THRESHOLD])
    flags = check_structuring(prior, current_amount=config.CTR_REPORTING_THRESHOLD)
    assert flags == []


def test_structuring_requires_total_at_or_above_ctr_threshold(monkeypatch):
    # Defensive branch: even with enough qualifying transfers, if their total
    # doesn't clear the CTR threshold it isn't a structuring pattern. Under the
    # production ratio (0.90) this branch is unreachable with real amounts (3
    # transfers >= 90% of the threshold always sum past it), so lower the
    # proximity ratio here to exercise the total-threshold check directly.
    monkeypatch.setattr(config, "STRUCTURING_PROXIMITY_RATIO", 0.10)
    prior = _recent_wire_txns([1_050.0, 1_050.0])
    flags = check_structuring(prior, current_amount=1_050.0)
    assert flags == []  # 3 * 1050 = 3150, still well under the $10,000 threshold


def test_evaluate_aml_rules_only_checks_structuring_for_wire_channels():
    transaction = {
        "customer_name": "No One Special",
        "channel": "card_not_present",
        "amount": 9_600.0,
    }
    # Recent "wire" txns that would trigger structuring if the channel were wire/ACH.
    recent = _recent_wire_txns([9_200.0, 9_400.0])
    flags = evaluate_aml_rules(transaction, recent, WATCHLIST)
    assert flags == []


def test_evaluate_aml_rules_combines_watchlist_and_structuring_flags():
    transaction = {
        "customer_name": "Jane Q. Sanctioned",
        "channel": "wire_transfer",
        "amount": 9_600.0,
    }
    recent = _recent_wire_txns([9_200.0, 9_400.0])
    flags = evaluate_aml_rules(transaction, recent, WATCHLIST)
    rule_ids = {f.rule_id for f in flags}
    assert rule_ids == {"AML-001-WATCHLIST-MATCH", "AML-002-STRUCTURING"}
    assert all(f.rule_version == RULESET_VERSION for f in flags)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Jane Q. Sanctioned", "JANE Q SANCTIONED"),
        ("jane q sanctioned!!", "JANE Q SANCTIONED"),
        ("  Extra   Spaces  ", "EXTRA   SPACES"),
    ],
)
def test_normalize_name(raw, expected):
    assert _normalize_name(raw) == expected
