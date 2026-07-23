"""Batch data-quality audit -- the circuit breaker in Write-Audit-Publish.

A pipeline that turns green while emitting duplicate rows is how Cloudflare took
down a chunk of the internet in Nov 2025: schema-valid records that were
semantically wrong in aggregate. Per-record schema validation (`schema.py`)
can't catch that -- every row is individually fine, the *set* is broken.

So before a micro-batch is published to the production Delta tables, it runs
through `audit_batch`. If it trips (duplicate primary keys within the batch,
zero rows, or stale data), the batch is NOT published; the caller isolates it to
the dead-letter topic and trips the breaker. Stale-but-correct data downstream is
better than fresh-but-wrong data.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional


class BatchAuditError(ValueError):
    """Raised when a batch fails a data-quality check. Carries the failed check
    names so the alert/dead-letter record says exactly what was wrong."""

    def __init__(self, failures: List[str]):
        self.failures = failures
        super().__init__("batch audit failed: " + "; ".join(failures))


@dataclass
class AuditReport:
    row_count: int
    duplicate_keys: List[str]
    newest_age_hours: Optional[float]
    failures: List[str]

    @property
    def passed(self) -> bool:
        return not self.failures


def _to_epoch(ts) -> Optional[float]:
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, datetime):
        return ts.timestamp()
    if isinstance(ts, str):
        try:
            return datetime.fromisoformat(ts).timestamp()
        except ValueError:
            return None
    return None


def audit_batch(
    records: List[dict],
    *,
    key: str = "transaction_id",
    ts_field: str = "event_ts",
    freshness_max_age_hours: Optional[float] = None,
    now_epoch: Optional[float] = None,
) -> AuditReport:
    """Run the pre-publish data-quality checks on a batch.

    Checks (all deterministic, no baseline state required):
      * non-empty      -- a zero-row publish is almost always a silent upstream break
      * unique keys    -- duplicate `key` within the batch is the Cloudflare failure
      * freshness      -- (only if `freshness_max_age_hours` given) the newest
                          `ts_field` must be within the window; guards against a
                          batch of entirely stale rows. Left off for backfills,
                          which legitimately write old data.

    Returns an AuditReport (call `.passed` / see `.failures`); the caller decides
    whether to raise. Use `assert_batch` to fail loud directly.
    """
    failures: List[str] = []

    row_count = len(records)
    if row_count == 0:
        failures.append("zero rows in batch")

    keys = [r.get(key) for r in records]
    missing = sum(1 for k in keys if k is None)
    if missing:
        failures.append(f"{missing} row(s) missing primary key '{key}'")
    duplicate_keys = sorted({k for k, c in Counter(k for k in keys if k is not None).items() if c > 1})
    if duplicate_keys:
        sample = ", ".join(duplicate_keys[:5])
        failures.append(f"{len(duplicate_keys)} duplicate primary key(s) '{key}' in batch (e.g. {sample})")

    newest_age_hours = None
    if freshness_max_age_hours is not None and row_count:
        now = now_epoch if now_epoch is not None else datetime.now(timezone.utc).timestamp()
        epochs = [e for e in (_to_epoch(r.get(ts_field)) for r in records) if e is not None]
        if not epochs:
            failures.append(f"no parseable '{ts_field}' in batch for freshness check")
        else:
            newest_age_hours = (now - max(epochs)) / 3600.0
            if newest_age_hours > freshness_max_age_hours:
                failures.append(
                    f"stale batch: newest '{ts_field}' is {newest_age_hours:.1f}h old "
                    f"(> {freshness_max_age_hours}h threshold)"
                )

    return AuditReport(
        row_count=row_count,
        duplicate_keys=duplicate_keys,
        newest_age_hours=newest_age_hours,
        failures=failures,
    )


def assert_batch(records: List[dict], **kwargs) -> AuditReport:
    """Audit and raise BatchAuditError if any check fails (fail-loud form)."""
    report = audit_batch(records, **kwargs)
    if not report.passed:
        raise BatchAuditError(report.failures)
    return report
