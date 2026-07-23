"""Table-driven field mapping for the silver/gold Delta writers.

Which fields get renamed, cast, standardized, masked, or tokenized -- and in
which layer -- is declared in `governance/field_mapping.csv` (an SCD2 table),
not hardcoded per-field in the writers. Adding a new PII column to gold is a row
insert naming an existing transform, not a code change to `tables.py`.

Fail-loud by design: an unknown transform name or an unknown layer raises rather
than silently passing the field through untransformed. A mapping table that
silently ignores a typo'd transform is worse than no mapping table -- it reports
"masked" data that was never masked.
"""
import functools
import hashlib
import hmac
import json

import pandas as pd

from fraud_aml import config
from fraud_aml.governance import scd2

# Demo-only secret for name tokenization. In production this comes from a secrets
# manager (e.g. AWS Secrets Manager / Databricks secret scope), never source code.
_PII_TOKEN_SECRET = b"fraud-aml-demo-secret-key-2026"

_VALID_LAYERS = {"bronze", "silver", "gold"}


# --- PII primitives (also imported by tables.read_silver_by_token) -----------

def mask_name(name: str) -> str:
    parts = (name or "").split()
    return " ".join(f"{p[0]}{'*' * max(len(p) - 1, 1)}" for p in parts if p)


def tokenize_name(name: str) -> str:
    return hmac.new(
        _PII_TOKEN_SECRET, (name or "").strip().upper().encode("utf-8"), hashlib.sha256
    ).hexdigest()[:16]


# --- transform registry: the table names one of these; code holds the impl ---

def _t_identity(v):
    return v


def _t_strip_str(v):
    return v.strip() if isinstance(v, str) else v


def _t_cast_float(v):
    if v is None or v == "":
        raise ValueError("cast_float received an empty/None value")
    return float(v)


def _t_iso_ts(v):
    from datetime import datetime

    if isinstance(v, datetime):
        return v.isoformat()
    if isinstance(v, str):
        return datetime.fromisoformat(v).isoformat()  # raises loudly on a bad timestamp
    raise TypeError(f"iso_ts expected datetime or ISO string, got {type(v).__name__}")


def _t_mask_pii(v):
    return mask_name(v)


def _t_hmac_token(v):
    return tokenize_name(v)


def _t_json_encode(v):
    return json.dumps(v if v is not None else [])


TRANSFORMS = {
    "identity": _t_identity,
    "strip_str": _t_strip_str,
    "cast_float": _t_cast_float,
    "iso_ts": _t_iso_ts,
    "mask_pii": _t_mask_pii,
    "hmac_token": _t_hmac_token,
    "json_encode": _t_json_encode,
}


class FieldMappingTable:
    """Parsed governance/field_mapping.csv with SCD2-aware effective-row lookup."""

    _REQUIRED_COLUMNS = {
        "layer", "source_field", "target_field", "transform",
        "drop_source", "begin_date", "end_date",
    }

    def __init__(self, rows: list):
        self.rows = rows
        for r in rows:
            if r["layer"] not in _VALID_LAYERS:
                raise ValueError(f"field_mapping: unknown layer {r['layer']!r} (row: {r})")
            if r["transform"] not in TRANSFORMS:
                raise ValueError(
                    f"field_mapping: unknown transform {r['transform']!r} for "
                    f"{r['layer']}.{r['source_field']} -- "
                    f"known transforms: {sorted(TRANSFORMS)}"
                )

    @classmethod
    def from_csv(cls, path) -> "FieldMappingTable":
        df = pd.read_csv(path, keep_default_na=False)
        missing = cls._REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"field_mapping {path} missing columns: {sorted(missing)}")
        return cls(df.to_dict("records"))

    def effective(self, layer: str, as_of) -> list:
        if layer not in _VALID_LAYERS:
            raise ValueError(f"unknown layer {layer!r}; expected one of {sorted(_VALID_LAYERS)}")
        as_of_date = scd2.coerce_date(as_of)
        return [
            r for r in self.rows
            if r["layer"] == layer and scd2.is_effective(r["begin_date"], r["end_date"], as_of_date)
        ]


@functools.lru_cache(maxsize=1)
def load_field_mapping(path=None) -> FieldMappingTable:
    return FieldMappingTable.from_csv(path or config.FIELD_MAPPING_PATH)


def _as_bool(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def apply_layer_mapping(row: dict, layer: str, as_of=None, table: FieldMappingTable = None) -> dict:
    """Apply the field mappings effective for `layer` at `as_of` to a single record.

    `as_of` defaults to the record's own event_ts so the transform set used is the
    one that was in effect when the event occurred (reproducible historical replay).
    """
    table = table or load_field_mapping()
    if as_of is None:
        as_of = row.get("event_ts")
    rules = table.effective(layer, as_of)

    out = dict(row)
    drops = set()
    for r in rules:
        src = r["source_field"]
        if src not in row:
            continue  # field genuinely absent from this record; nothing to transform
        out[r["target_field"]] = TRANSFORMS[r["transform"]](row[src])
        if _as_bool(r["drop_source"]) and r["target_field"] != src:
            drops.add(src)
    for d in drops:
        out.pop(d, None)
    return out
