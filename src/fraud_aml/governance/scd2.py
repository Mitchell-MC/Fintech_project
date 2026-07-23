"""Shared SCD2 (slowly-changing-dimension type 2) date helpers.

Every governance table carries begin_date/end_date validity columns. Resolving
"the row in effect at time T" is the same logic for field mappings, AML
parameters, and the source registry, so it lives here once.

These helpers fail loudly on unparseable dates rather than silently treating a
bad value as "always effective" -- a silently-misparsed effective date is
exactly the kind of quiet wrong-answer bug that makes a governance table
untrustworthy.
"""
from datetime import date, datetime, timezone

# Open-ended validity: an empty end_date means "still in effect".
_OPEN_END = date(9999, 12, 31)
_OPEN_BEGIN = date(1, 1, 1)


def coerce_date(value) -> date:
    """Coerce a datetime / ISO string / epoch seconds into a date for SCD2 comparison."""
    if value is None:
        return datetime.now(timezone.utc).date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc).date()
    if isinstance(value, str):
        s = value.strip()
        try:
            return datetime.fromisoformat(s).date()
        except ValueError:
            return date.fromisoformat(s)  # raises ValueError loudly on garbage
    raise TypeError(f"cannot coerce {type(value).__name__} to a date: {value!r}")


def _bound(value, default: date) -> date:
    if value is None:
        return default
    s = str(value).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return default
    return date.fromisoformat(s)


def is_effective(begin_date, end_date, as_of: date) -> bool:
    """SCD2 validity: begin_date <= as_of < end_date (end exclusive, empty end = open)."""
    begin = _bound(begin_date, _OPEN_BEGIN)
    end = _bound(end_date, _OPEN_END)
    return begin <= as_of < end
