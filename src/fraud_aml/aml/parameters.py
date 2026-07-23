"""Effective-dated (SCD2) AML rule parameters.

The AML *rule logic* stays in reviewed, version-controlled code (`rules.py`) --
regulators expect flags reconstructable from a named rule. But the *thresholds*
those rules use (CTR reporting threshold, structuring window/count/proximity)
change over time by policy, and an examiner asks "what value was in effect on the
day this transaction fired?". That lineage lives in `governance/aml_parameters.csv`
with begin_date/end_date, resolved against the transaction's own event timestamp.

`config.py` still holds the same values as bootstrap defaults (`from_config()`),
so unit tests and any caller that doesn't pass an effective row keep working; the
streaming pipeline drives the rules from the table.
"""
import functools
from dataclasses import dataclass

import pandas as pd

from fraud_aml import config
from fraud_aml.governance import scd2

# Current ruleset version. The effective row in aml_parameters.csv for "now"
# carries this same string, so flags produced live are tagged with it.
RULESET_VERSION = "aml-rules-v1"


@dataclass(frozen=True)
class AmlParameters:
    ctr_reporting_threshold: float
    structuring_window_hours: int
    structuring_min_txn_count: int
    structuring_proximity_ratio: float
    ruleset_version: str
    begin_date: str = ""
    end_date: str = ""

    @classmethod
    def from_config(cls) -> "AmlParameters":
        """Bootstrap defaults from config.py -- the fallback when no effective row
        is supplied. Read at call time so tests that monkeypatch config take effect."""
        return cls(
            ctr_reporting_threshold=config.CTR_REPORTING_THRESHOLD,
            structuring_window_hours=config.STRUCTURING_WINDOW_HOURS,
            structuring_min_txn_count=config.STRUCTURING_MIN_TXN_COUNT,
            structuring_proximity_ratio=config.STRUCTURING_PROXIMITY_RATIO,
            ruleset_version=RULESET_VERSION,
        )


class AmlParameterTable:
    _REQUIRED_COLUMNS = {
        "ctr_reporting_threshold", "structuring_window_hours",
        "structuring_min_txn_count", "structuring_proximity_ratio",
        "ruleset_version", "begin_date", "end_date",
    }

    def __init__(self, rows: list):
        self.rows = rows

    @classmethod
    def from_csv(cls, path) -> "AmlParameterTable":
        df = pd.read_csv(path, keep_default_na=False)
        missing = cls._REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"aml_parameters {path} missing columns: {sorted(missing)}")
        return cls(df.to_dict("records"))

    def effective(self, as_of=None) -> AmlParameters:
        """The parameter row in effect at `as_of` (a datetime / ISO string / epoch)."""
        as_of_date = scd2.coerce_date(as_of)
        matches = [r for r in self.rows if scd2.is_effective(r["begin_date"], r["end_date"], as_of_date)]
        if not matches:
            raise ValueError(f"aml_parameters has no effective row at {as_of_date}")
        if len(matches) > 1:
            raise ValueError(f"aml_parameters has {len(matches)} overlapping rows at {as_of_date}; SCD2 rows must not overlap")
        r = matches[0]
        return AmlParameters(
            ctr_reporting_threshold=float(r["ctr_reporting_threshold"]),
            structuring_window_hours=int(r["structuring_window_hours"]),
            structuring_min_txn_count=int(r["structuring_min_txn_count"]),
            structuring_proximity_ratio=float(r["structuring_proximity_ratio"]),
            ruleset_version=str(r["ruleset_version"]),
            begin_date=str(r["begin_date"]),
            end_date=str(r["end_date"]),
        )


@functools.lru_cache(maxsize=1)
def load_aml_parameters(path=None) -> AmlParameterTable:
    return AmlParameterTable.from_csv(path or config.AML_PARAMETERS_PATH)
