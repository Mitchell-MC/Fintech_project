"""
Deterministic AML rule engine.

Rules are kept separate from the ML fraud model on purpose: regulators expect
AML monitoring to be explainable and reproducible from a fixed rule set, not a
black-box score. Every flag records the exact rule id/version that fired so a
compliance analyst (or an examiner) can reconstruct the decision.

The rule *logic* lives here in reviewed code, but the *thresholds* it uses are
effective-dated in governance/aml_parameters.csv (SCD2) and resolved against the
transaction's event_ts -- so "what CTR/structuring parameters were in force on
the day this transaction fired?" is answerable from the table, not from git
archaeology. Callers that don't pass an effective `params` row fall back to the
config.py bootstrap defaults (`AmlParameters.from_config()`), which keeps unit
tests and ad-hoc callers working unchanged.
"""
import re
from dataclasses import dataclass
from typing import List, Optional

# Re-exported so existing importers (tests, consumer) keep `from ...rules import RULESET_VERSION`.
from fraud_aml.aml.parameters import RULESET_VERSION, AmlParameters  # noqa: F401


@dataclass
class AmlFlag:
    rule_id: str
    rule_version: str
    reason: str


def _resolve(params: Optional[AmlParameters]) -> AmlParameters:
    return params if params is not None else AmlParameters.from_config()


def _normalize_name(name: str) -> str:
    return re.sub(r"[^A-Z0-9 ]", "", name.upper()).strip()


def check_watchlist_match(
    customer_name: str, watchlist_names_normalized: set, params: Optional[AmlParameters] = None
) -> List[AmlFlag]:
    """Exact-match sanctions screening against the OFAC-style watchlist.

    Exact match only (no fuzzy matching) to keep false positives low and the
    decision trivially explainable; a production system would layer fuzzy/phonetic
    matching (e.g. Jaro-Winkler) with analyst review for near-misses.
    """
    params = _resolve(params)
    normalized = _normalize_name(customer_name)
    if normalized in watchlist_names_normalized:
        return [AmlFlag(
            rule_id="AML-001-WATCHLIST-MATCH",
            rule_version=params.ruleset_version,
            reason=f"customer_name '{customer_name}' exact-matches a sanctioned entity on the watchlist",
        )]
    return []


def check_structuring(
    account_recent_txns: List[dict], current_amount: float, params: Optional[AmlParameters] = None
) -> List[AmlFlag]:
    """Flags a pattern of multiple sub-CTR-threshold transfers within a rolling window
    that together clear the reporting threshold -- classic structuring/smurfing.

    account_recent_txns: prior wire/ACH transactions for this account within
    params.structuring_window_hours, each a dict with at least {"amount": float}.
    """
    params = _resolve(params)
    threshold = params.ctr_reporting_threshold
    proximity_floor = threshold * params.structuring_proximity_ratio

    candidate_amounts = [t["amount"] for t in account_recent_txns if t["amount"] >= proximity_floor and t["amount"] < threshold]
    if current_amount >= proximity_floor and current_amount < threshold:
        candidate_amounts.append(current_amount)

    if len(candidate_amounts) < params.structuring_min_txn_count:
        return []

    total = sum(candidate_amounts)
    if total < threshold:
        return []

    return [AmlFlag(
        rule_id="AML-002-STRUCTURING",
        rule_version=params.ruleset_version,
        reason=(
            f"{len(candidate_amounts)} transfers between "
            f"${proximity_floor:,.0f}-${threshold:,.0f} within "
            f"{params.structuring_window_hours}h totalling ${total:,.2f} "
            f"(>= ${threshold:,.0f} CTR threshold)"
        ),
    )]


def evaluate_aml_rules(
    transaction: dict,
    account_recent_wire_txns: List[dict],
    watchlist_names_normalized: set,
    params: Optional[AmlParameters] = None,
) -> List[AmlFlag]:
    params = _resolve(params)
    flags: List[AmlFlag] = []
    flags.extend(check_watchlist_match(transaction["customer_name"], watchlist_names_normalized, params))
    if transaction.get("channel") in ("wire_transfer", "ach_transfer"):
        flags.extend(check_structuring(account_recent_wire_txns, transaction["amount"], params))
    return flags


def load_watchlist_normalized(watchlist_path=None) -> set:
    import pandas as pd

    from fraud_aml import config
    path = watchlist_path or config.WATCHLIST_PATH
    df = pd.read_csv(path)
    return {_normalize_name(n) for n in df["entity_name"].tolist()}
