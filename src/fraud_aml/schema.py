"""Explicit schema contract for raw transaction events at the ingest boundary.

Don't treat a Kafka payload as a generic blob and discover a bad `amount` three
transformations later (or never). Define what a transaction *must* look like and
reject anything that doesn't -- loudly, at the door, with the offending payload
attached -- so a malformed event is quarantined to the dead-letter topic instead
of silently corrupting features or crashing deep in the scoring path.

The model validates the fields the scoring/AML path actually depends on and
range-checks the numeric ones (amount > 0, lat/lon in-range). Descriptive and
ground-truth-label fields are optional (carried through for the dashboard, never
model inputs). Unknown extra fields are ignored, not rejected, so a new upstream
field is forward-compatible rather than an outage.
"""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator


class SchemaValidationError(ValueError):
    """Raised when a raw event violates the transaction contract. Carries the
    pydantic error detail so the dead-letter record says exactly what was wrong."""


class TransactionEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # -- operational fields the scoring/AML path requires --
    transaction_id: str
    account_id: str
    customer_name: str
    device_id: str
    channel: str
    event_ts: str
    amount: float
    geo_lat: float
    geo_lon: float

    @field_validator("transaction_id", "account_id", "customer_name", "device_id", "channel")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if v is None or str(v).strip() == "":
            raise ValueError("must be a non-empty string")
        return v

    @field_validator("event_ts")
    @classmethod
    def _parseable_iso(cls, v: str) -> str:
        datetime.fromisoformat(v)  # raises loudly on a non-ISO timestamp
        return v

    @field_validator("amount")
    @classmethod
    def _positive_amount(cls, v: float) -> float:
        if not v > 0:
            raise ValueError("amount must be > 0")
        return v

    @field_validator("geo_lat")
    @classmethod
    def _lat_range(cls, v: float) -> float:
        if not -90.0 <= v <= 90.0:
            raise ValueError("geo_lat out of range [-90, 90]")
        return v

    @field_validator("geo_lon")
    @classmethod
    def _lon_range(cls, v: float) -> float:
        if not -180.0 <= v <= 180.0:
            raise ValueError("geo_lon out of range [-180, 180]")
        return v


def validate_transaction(event: dict) -> dict:
    """Validate a raw event against the transaction contract.

    Returns the event unchanged on success (callers keep reading the raw dict);
    raises SchemaValidationError -- not a bare pydantic error -- on any violation.
    """
    try:
        TransactionEvent.model_validate(event)
    except ValidationError as exc:
        raise SchemaValidationError(f"transaction failed schema validation: {exc.errors(include_url=False)}") from exc
    return event
