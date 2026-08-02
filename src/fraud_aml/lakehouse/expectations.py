"""Declarative data-quality expectations for the lakehouse tables.

Ported from the dbt pattern of attaching tests to the data itself (not_null,
unique, accepted_values, relationships) rather than only unit-testing the code
that writes it. The distinction matters most for
MustNotExist("customer_name") on gold: the unit tests prove write_gold_batch()
strips PII, but they cannot prove that whatever is *actually on disk* was
written by that function. This validates the table as found.

Run via tools/validate_lakehouse.py.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd

from fraud_aml import config


@dataclass(frozen=True)
class Violation:
    """A single failed expectation."""

    table: str
    column: str
    expectation: str
    detail: str

    def __str__(self) -> str:
        return f"{self.table}.{self.column}: {self.expectation} -- {self.detail}"


class Expectation:
    """Base: a check applied to one column of one table."""

    def check(self, df: pd.DataFrame, column: str, table: str) -> Optional[Violation]:
        raise NotImplementedError

    def _missing(self, column: str, table: str) -> Violation:
        return Violation(table, column, type(self).__name__, "column is missing")


class MustNotExist(Expectation):
    """The column must be absent entirely -- the PII contract on gold."""

    def check(self, df, column, table):
        if column in df.columns:
            return Violation(table, column, "MustNotExist", "column is present and must not be")
        return None


class NotNull(Expectation):
    def check(self, df, column, table):
        if column not in df.columns:
            return self._missing(column, table)
        n_null = int(df[column].isna().sum())
        if n_null:
            return Violation(table, column, "NotNull", f"{n_null} null value(s)")
        return None


class Unique(Expectation):
    def check(self, df, column, table):
        if column not in df.columns:
            return self._missing(column, table)
        n_dupe = int(df[column].duplicated().sum())
        if n_dupe:
            return Violation(table, column, "Unique", f"{n_dupe} duplicate value(s)")
        return None


class Range(Expectation):
    """Inclusive numeric bounds. Nulls are NotNull's job, not this one."""

    def __init__(self, min_value: float, max_value: float):
        self.min_value = min_value
        self.max_value = max_value

    def check(self, df, column, table):
        if column not in df.columns:
            return self._missing(column, table)
        values = df[column].dropna()
        out_of_range = values[(values < self.min_value) | (values > self.max_value)]
        if len(out_of_range):
            return Violation(
                table, column, "Range",
                f"{len(out_of_range)} value(s) outside [{self.min_value}, {self.max_value}]",
            )
        return None


class AcceptedValues(Expectation):
    def __init__(self, values: list):
        self.values = set(values)

    def check(self, df, column, table):
        if column not in df.columns:
            return self._missing(column, table)
        unexpected = set(df[column].dropna().unique()) - self.values
        if unexpected:
            return Violation(
                table, column, "AcceptedValues", f"unexpected value(s): {sorted(unexpected)}"
            )
        return None


# --- expectation sets, one per table ---

GOLD_EXPECTATIONS = {
    "customer_name": MustNotExist(),          # raw PII must never land in gold
    "transaction_id": Unique(),
    "fraud_score": Range(0.0, 1.0),
    "model_version": AcceptedValues([config.MODEL_VERSION]),
    "customer_name_token": NotNull(),
    "aml_flag_count": Range(0, 100),
}

SILVER_EXPECTATIONS = {
    "transaction_id": Unique(),
    "customer_name": NotNull(),               # silver is the sanctioned full-PII layer
    "amount": NotNull(),
}

AML_FLAGS_EXPECTATIONS = {
    "transaction_id": NotNull(),
    "rule_id": NotNull(),
    "rule_version": NotNull(),
}

# --- fixed-cardinality (enum) contract, enforced at the bronze -> silver boundary ---
#
# Bronze detects: write_bronze_batch() flags any event whose value falls
# outside these sets, but lands it unmodified -- bronze is the append-only
# log of whatever actually arrived (see tables.py's layer contract docstring).
# Silver enforces: write_silver_batch() runs the same check and rejects the
# record instead of merging it, so a bad enum value never reaches silver/gold.
ENUM_CONTRACT = {
    "channel": config.ACCEPTED_CHANNELS,
    "currency": config.ACCEPTED_CURRENCIES,
    "merchant_category": config.ACCEPTED_MERCHANT_CATEGORIES,
    "geo_country": config.ACCEPTED_GEO_COUNTRIES,
    "fraud_pattern": config.ACCEPTED_FRAUD_PATTERNS,
    "aml_pattern": config.ACCEPTED_AML_PATTERNS,
    "is_fraud": config.ACCEPTED_BINARY_FLAGS,
    "is_aml_pattern": config.ACCEPTED_BINARY_FLAGS,
}


def enum_violations(record: dict, table: str) -> List[Violation]:
    """Checks one record's fixed-cardinality fields against ENUM_CONTRACT.

    A field absent from the record is skipped: this is a value check, not a
    completeness check (NotNull covers required-column completeness).

    Args:
        record (dict): One event/row, e.g. a bronze or silver record.
        table (str): Table name, used in violation messages.

    Returns:
        List[Violation]: One per field whose value is outside its accepted set.
    """
    violations = []
    for column, accepted in ENUM_CONTRACT.items():
        value = record.get(column)
        if value is not None and value not in accepted:
            violations.append(Violation(
                table, column, "EnumDeviation", f"value {value!r} not in {sorted(accepted)}"
            ))
    return violations


def detect_bronze_deviations(records: list) -> List[Violation]:
    """Flags out-of-contract values across a bronze batch without blocking the
    write. See ENUM_CONTRACT.

    Args:
        records (list): Raw event dicts about to land in bronze.

    Returns:
        List[Violation]: One per out-of-contract field value found, across all records.
    """
    violations = []
    for record in records:
        violations.extend(enum_violations(record, "bronze"))
    return violations


def enforce_silver_contract(records: list) -> Tuple[list, List[Tuple[dict, List[Violation]]]]:
    """Partitions a silver-bound batch against ENUM_CONTRACT.

    Args:
        records (list): Cleaned event dicts about to be merged into silver.

    Returns:
        Tuple[list, List[Tuple[dict, List[Violation]]]]: (accepted records,
            rejected (record, violations) pairs). A rejected record is never
            passed to the silver merge.
    """
    accepted, rejected = [], []
    for record in records:
        violations = enum_violations(record, "silver")
        if violations:
            rejected.append((record, violations))
        else:
            accepted.append(record)
    return accepted, rejected


def check_expectations(df: pd.DataFrame, expectations: dict, table: str) -> List[Violation]:
    """Applies an expectation set to a table.

    Args:
        df (pd.DataFrame): Table contents as read from Delta.
        expectations (dict): Mapping of column name to Expectation.
        table (str): Table name, used in violation messages.

    Returns:
        List[Violation]: Empty if the table passes, or if it has no rows to check.
    """
    if df.empty:
        return []
    found = (expectations[col].check(df, col, table) for col in expectations)
    return [v for v in found if v is not None]


def check_aml_flags_reference_gold(flags: pd.DataFrame, gold: pd.DataFrame) -> List[Violation]:
    """Referential check: every flagged transaction must exist in gold.

    The audit table is insert-only while gold is upserted, so a gold rebuild
    that dropped or renamed transactions would orphan audit rows -- exactly the
    drift a dbt `relationships` test catches.

    Args:
        flags (pd.DataFrame): Contents of gold/aml_flags.
        gold (pd.DataFrame): Contents of the gold fact table.

    Returns:
        List[Violation]: One violation if any orphan transaction_ids exist.
    """
    if flags.empty:
        return []
    if gold.empty or "transaction_id" not in gold.columns:
        return [Violation("aml_flags", "transaction_id", "Relationship",
                          "gold has no transaction_id column to reference")]

    orphans = set(flags["transaction_id"]) - set(gold["transaction_id"])
    if orphans:
        return [Violation(
            "aml_flags", "transaction_id", "Relationship",
            f"{len(orphans)} transaction_id(s) not present in gold",
        )]
    return []


def validate_lakehouse() -> List[Violation]:
    """Validates silver, gold, and the AML audit table as they exist on disk.

    Returns:
        List[Violation]: All violations found, across every table.
    """
    from fraud_aml.lakehouse import tables as lake  # local: tables imports this module for ENUM_CONTRACT

    silver = lake.read_silver()
    gold = lake.read_gold()
    flags = lake.read_aml_flags()

    violations = []
    violations += check_expectations(silver, SILVER_EXPECTATIONS, "silver")
    violations += check_expectations(gold, GOLD_EXPECTATIONS, "gold")
    violations += check_expectations(flags, AML_FLAGS_EXPECTATIONS, "aml_flags")
    violations += check_aml_flags_reference_gold(flags, gold)
    return violations
