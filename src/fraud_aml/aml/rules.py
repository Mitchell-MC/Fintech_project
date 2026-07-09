"""
Deterministic AML rule engine.

Rules are kept separate from the ML fraud model on purpose: regulators expect
AML monitoring to be explainable and reproducible from a fixed rule set, not a
black-box score. Every flag records the exact rule id/version that fired so a
compliance analyst (or an examiner) can reconstruct the decision.
"""
import re
from dataclasses import dataclass, field
from typing import List

from fraud_aml import config

RULESET_VERSION = "aml-rules-v1"


@dataclass
class AmlFlag:
    rule_id: str
    rule_version: str
    reason: str


def _normalize_name(name: str) -> str:
    return re.sub(r"[^A-Z0-9 ]", "", name.upper()).strip()


def check_watchlist_match(customer_name: str, watchlist_names_normalized: set) -> List[AmlFlag]:
    """Exact-match sanctions screening against the OFAC-style watchlist.

    Exact match only (no fuzzy matching) to keep false positives low and the
    decision trivially explainable; a production system would layer fuzzy/phonetic
    matching (e.g. Jaro-Winkler) with analyst review for near-misses.
    """
    normalized = _normalize_name(customer_name)
    if normalized in watchlist_names_normalized:
        return [AmlFlag(
            rule_id="AML-001-WATCHLIST-MATCH",
            rule_version=RULESET_VERSION,
            reason=f"customer_name '{customer_name}' exact-matches a sanctioned entity on the watchlist",
        )]
    return []


def check_structuring(account_recent_txns: List[dict], current_amount: float) -> List[AmlFlag]:
    """Flags a pattern of multiple sub-CTR-threshold transfers within a rolling window
    that together clear the reporting threshold -- classic structuring/smurfing.

    account_recent_txns: prior wire/ACH transactions for this account within
    config.STRUCTURING_WINDOW_HOURS, each a dict with at least {"amount": float}.
    """
    threshold = config.CTR_REPORTING_THRESHOLD
    proximity_floor = threshold * config.STRUCTURING_PROXIMITY_RATIO

    candidate_amounts = [t["amount"] for t in account_recent_txns if t["amount"] >= proximity_floor and t["amount"] < threshold]
    if current_amount >= proximity_floor and current_amount < threshold:
        candidate_amounts.append(current_amount)

    if len(candidate_amounts) < config.STRUCTURING_MIN_TXN_COUNT:
        return []

    total = sum(candidate_amounts)
    if total < threshold:
        return []

    return [AmlFlag(
        rule_id="AML-002-STRUCTURING",
        rule_version=RULESET_VERSION,
        reason=(
            f"{len(candidate_amounts)} transfers between "
            f"${proximity_floor:,.0f}-${threshold:,.0f} within "
            f"{config.STRUCTURING_WINDOW_HOURS}h totalling ${total:,.2f} "
            f"(>= ${threshold:,.0f} CTR threshold)"
        ),
    )]


def evaluate_aml_rules(transaction: dict, account_recent_wire_txns: List[dict], watchlist_names_normalized: set) -> List[AmlFlag]:
    flags: List[AmlFlag] = []
    flags.extend(check_watchlist_match(transaction["customer_name"], watchlist_names_normalized))
    if transaction.get("channel") in ("wire_transfer", "ach_transfer"):
        flags.extend(check_structuring(account_recent_wire_txns, transaction["amount"]))
    return flags


def load_watchlist_normalized(watchlist_path=None) -> set:
    import pandas as pd
    path = watchlist_path or config.WATCHLIST_PATH
    df = pd.read_csv(path)
    return {_normalize_name(n) for n in df["entity_name"].tolist()}
