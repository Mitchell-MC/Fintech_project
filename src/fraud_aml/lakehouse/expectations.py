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
from typing import List, Optional

import pandas as pd

from fraud_aml import config
from fraud_aml.lakehouse import tables as lake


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
    silver = lake.read_silver()
    gold = lake.read_gold()
    flags = lake.read_aml_flags()

    violations = []
    violations += check_expectations(silver, SILVER_EXPECTATIONS, "silver")
    violations += check_expectations(gold, GOLD_EXPECTATIONS, "gold")
    violations += check_expectations(flags, AML_FLAGS_EXPECTATIONS, "aml_flags")
    violations += check_aml_flags_reference_gold(flags, gold)
    return violations
