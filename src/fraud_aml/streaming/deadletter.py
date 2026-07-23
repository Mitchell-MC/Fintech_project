"""Dead-letter quarantine for malformed / schema-invalid transaction events.

Failing loud is right for a *programming* bug -- let it crash so it gets fixed.
But a single poison record from upstream shouldn't take down the whole scoring
stream, and it shouldn't be silently dropped either. The senior move is to
quarantine it: log it loudly with its payload, publish it (with the reason it
was rejected) to `transactions.deadletter` for later inspection/replay, and keep
processing the good events.

The envelope-building and key-selection logic here is pure so it can be unit
tested without a live Kafka broker; the consumer wires it to a real Producer.
"""
import json
from datetime import datetime, timezone


def build_dlq_envelope(raw_value: bytes, reason: str, **metadata) -> bytes:
    """Wrap a rejected raw payload with the reason and context for the DLQ record.

    Keeps the original event verbatim (parsed back to JSON if it was valid JSON,
    otherwise the raw decoded string) so a replay tool has the exact input.
    """
    try:
        original = json.loads(raw_value)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        original = raw_value.decode("utf-8", errors="replace") if isinstance(raw_value, (bytes, bytearray)) else str(raw_value)

    envelope = {
        "quarantined_ts": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "original": original,
        **metadata,
    }
    return json.dumps(envelope, default=str).encode("utf-8")


def dlq_key(raw_value: bytes):
    """Partition key for the DLQ record: the account_id if the payload was valid
    JSON carrying one, else None (unparseable payloads have no meaningful key)."""
    try:
        event = json.loads(raw_value)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        return None
    account_id = event.get("account_id") if isinstance(event, dict) else None
    return account_id.encode("utf-8") if isinstance(account_id, str) else None
