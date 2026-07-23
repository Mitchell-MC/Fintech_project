"""
Streaming consumer: the inline risk-scoring path.

For every transaction event consumed from `transactions.raw` it:
  1. computes windowed features from Redis-backed per-account state (velocity,
     geo-velocity, running amount z-score, device novelty) -- state as of
     BEFORE this event, so there's no leakage;
  2. scores the event with the offline-trained XGBoost fraud model;
  3. runs the deterministic AML rule engine (watchlist screening + structuring
     detection) alongside the model score;
  4. commits the event into account state (so the NEXT event sees it);
  5. buffers bronze (raw+metadata), silver (cleaned, full PII), and gold
     (risk-scored, PII-masked) records and flushes them as Write-Audit-Publish
     micro-batches: each batch is audited (no duplicate transaction_id, non-empty,
     fresh) BEFORE it's published, and published via an idempotent Delta MERGE
     upsert so replays/backfills don't duplicate rows. A batch that fails audit is
     isolated to the dead-letter topic and trips the circuit breaker;
  6. republishes anything that cleared the alert bar to `transactions.flagged`
     for downstream real-time alerting.

Each raw event is validated against the transaction schema contract
(`fraud_aml.schema`) at the door. A malformed/invalid event does NOT crash the
stream and is NOT silently dropped -- it is quarantined to
`transactions.deadletter` with the reason it was rejected, logged loudly, and the
consumer keeps processing good events. Genuine programming errors are left to
propagate and crash, by design.

Batches (not per-event Delta commits) mirror how Spark Structured Streaming
commits one Delta version per micro-batch rather than per row.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import xgboost as xgb
from confluent_kafka import Consumer, Producer

from fraud_aml import config
from fraud_aml.aml.rules import evaluate_aml_rules, load_watchlist_normalized
from fraud_aml.aml.parameters import load_aml_parameters
from fraud_aml.features import FEATURE_COLUMNS, compute_features, update_state
from fraud_aml.observability import get_logger
from fraud_aml.schema import SchemaValidationError, validate_transaction
from fraud_aml.streaming.deadletter import build_dlq_envelope, dlq_key
from fraud_aml.streaming.state_store import RedisAccountStore
from fraud_aml.lakehouse import tables as lake
from fraud_aml.lakehouse import audit

log = get_logger("fraud_aml.consumer")


def parse_and_validate(raw_value: bytes) -> dict:
    """Decode and schema-validate a raw Kafka payload.

    Raises json.JSONDecodeError (unparseable) or SchemaValidationError (parses but
    violates the transaction contract). Both are caught by the ingest loop and
    routed to the dead-letter topic -- separated here from processing so the
    validation decision is unit-testable without a Kafka broker.
    """
    event = json.loads(raw_value)
    validate_transaction(event)
    return event


def load_model():
    model = xgb.XGBClassifier()
    model.load_model(config.MODEL_PATH)
    with open(config.MODEL_METADATA_PATH) as f:
        metadata = json.load(f)
    return model, metadata


def score_event(model, event: dict, store: RedisAccountStore) -> dict:
    feats = compute_features(event, store)
    proba = float(model.predict_proba([[feats[c] for c in FEATURE_COLUMNS]])[0, 1])
    return feats, proba


def process_event(event: dict, model, watchlist_names: set, store: RedisAccountStore, aml_param_table) -> dict:
    feats, fraud_score = score_event(model, event, store)

    # Resolve the AML parameters that were in force at this event's timestamp
    # (SCD2), so the flag -- and its recorded rule_version -- is reconstructable.
    aml_params = aml_param_table.effective(event["event_ts"])

    recent_wire = store.get_recent_wire_txns(
        event["account_id"],
        datetime.fromisoformat(event["event_ts"]).timestamp() if isinstance(event["event_ts"], str) else event["event_ts"],
        aml_params.structuring_window_hours,
    )
    aml_flags = evaluate_aml_rules(event, recent_wire, watchlist_names, aml_params)

    # Commit AFTER scoring so this event's own values don't leak into its own features.
    update_state(event, store)

    is_alert = fraud_score >= config.FRAUD_SCORE_ALERT_THRESHOLD or len(aml_flags) > 0

    enriched = dict(event)
    enriched.update({
        "fraud_score": round(fraud_score, 6),
        "model_version": config.MODEL_VERSION,
        "is_alert": bool(is_alert),
        "aml_flags": [{"rule_id": f.rule_id, "rule_version": f.rule_version, "reason": f.reason} for f in aml_flags],
        "aml_flag_count": len(aml_flags),
        "velocity_count_10min": feats["velocity_count_10min"],
        "amount_zscore": round(feats["amount_zscore"], 3),
        "geo_velocity_kmh": round(feats["geo_velocity_kmh"], 1),
        "is_new_device": feats["is_new_device"],
        "_scored_ts": datetime.now(timezone.utc).isoformat(),
    })
    return enriched


def quarantine(producer: Producer, raw_value: bytes, reason: str, source_topic: str, offset):
    """Route a rejected raw payload to the dead-letter topic (never silently drop)."""
    producer.produce(
        config.TOPIC_TRANSACTIONS_DEADLETTER,
        key=dlq_key(raw_value),
        value=build_dlq_envelope(raw_value, reason, source_topic=source_topic, source_offset=offset),
    )
    producer.poll(0)


def flush_batches(bronze_buf, silver_buf, gold_buf, batch_tag, producer):
    """Write-Audit-Publish: audit the micro-batch BEFORE it reaches production.

    On a data-quality failure (duplicate transaction_ids, zero rows, stale data)
    the batch is NOT published -- it's isolated to the dead-letter topic and the
    circuit breaker trips (BatchAuditError), so downstream/AI consumers keep
    reading the last-good data instead of a green-but-wrong publish. On pass, the
    idempotent upsert writers publish it (replay-safe). Buffers are always cleared
    so a tripped batch isn't re-audited on the shutdown flush.
    """
    if not bronze_buf:
        return
    report = audit.audit_batch(gold_buf, freshness_max_age_hours=config.BATCH_FRESHNESS_MAX_AGE_HOURS)
    if not report.passed:
        log.error("batch audit failed -- tripping circuit breaker, NOT publishing", extra={
            "batch_tag": batch_tag,
            "records": len(gold_buf),
            "failures": report.failures,
            "duplicate_keys": report.duplicate_keys[:10],
        })
        reason = "; ".join(report.failures)
        for raw in bronze_buf:
            quarantine(producer, json.dumps(raw, default=str).encode("utf-8"), reason, config.TOPIC_TRANSACTIONS_RAW, None)
        bronze_buf.clear()
        silver_buf.clear()
        gold_buf.clear()
        raise audit.BatchAuditError(report.failures)

    # Audit passed -- publish (idempotent MERGE upsert on transaction_id).
    lake.write_bronze_batch(bronze_buf, batch_tag)
    lake.write_silver_batch(silver_buf)
    lake.write_gold_batch(gold_buf)
    log.info("published micro-batch", extra={
        "batch_tag": batch_tag,
        "records": len(bronze_buf),
        "alerts": sum(1 for g in gold_buf if g.get("is_alert")),
    })
    bronze_buf.clear()
    silver_buf.clear()
    gold_buf.clear()


def run(bootstrap_servers: str, group_id: str, batch_size: int, flush_interval_s: float, duration_s: int):
    log.info("loading model")
    model, metadata = load_model()
    log.info("model loaded", extra={
        "model_version": metadata["model_version"], "alert_threshold": metadata["alert_threshold"],
    })

    watchlist_names = load_watchlist_normalized()
    log.info("watchlist loaded", extra={"entries": len(watchlist_names)})

    aml_param_table = load_aml_parameters()
    current_params = aml_param_table.effective()
    log.info("aml parameters loaded", extra={
        "ruleset_version": current_params.ruleset_version,
        "structuring_window_hours": current_params.structuring_window_hours,
    })

    store = RedisAccountStore()
    consumer = Consumer({
        "bootstrap.servers": bootstrap_servers,
        "group.id": group_id,
        "auto.offset.reset": "latest",
    })
    consumer.subscribe([config.TOPIC_TRANSACTIONS_RAW])

    # One producer serves both the alert stream and the dead-letter topic.
    producer = Producer({"bootstrap.servers": bootstrap_servers})

    bronze_buf, silver_buf, gold_buf = [], [], []
    last_flush = time.time()
    n_processed = 0
    n_alerts = 0
    n_quarantined = 0
    end_at = time.time() + duration_s if duration_s else None

    log.info("consuming", extra={"topic": config.TOPIC_TRANSACTIONS_RAW, "bootstrap": bootstrap_servers, "group": group_id})
    try:
        while end_at is None or time.time() < end_at:
            msg = consumer.poll(1.0)
            if msg is None:
                if time.time() - last_flush >= flush_interval_s:
                    flush_batches(bronze_buf, silver_buf, gold_buf, f"batch-{int(time.time())}", producer)
                    last_flush = time.time()
                continue
            if msg.error():
                log.error("consumer error", extra={"kafka_error": str(msg.error())})
                continue

            # Validate at the door. Bad data is quarantined (not crashed, not
            # dropped); anything unexpected here is a real bug and propagates.
            try:
                event = parse_and_validate(msg.value())
            except (json.JSONDecodeError, SchemaValidationError) as exc:
                n_quarantined += 1
                log.error("quarantined malformed event", extra={
                    "reason": str(exc),
                    "payload": msg.value().decode("utf-8", errors="replace"),
                    "source_offset": msg.offset(),
                })
                quarantine(producer, msg.value(), str(exc), config.TOPIC_TRANSACTIONS_RAW, msg.offset())
                continue

            enriched = process_event(event, model, watchlist_names, store, aml_param_table)

            bronze_buf.append(dict(event))
            silver_buf.append(dict(event))
            gold_buf.append(enriched)

            n_processed += 1
            if enriched["is_alert"]:
                n_alerts += 1
                producer.produce(
                    config.TOPIC_TRANSACTIONS_FLAGGED,
                    key=event["account_id"].encode("utf-8"),
                    value=json.dumps(enriched).encode("utf-8"),
                )
                producer.poll(0)

            if len(bronze_buf) >= batch_size or time.time() - last_flush >= flush_interval_s:
                flush_batches(bronze_buf, silver_buf, gold_buf, f"batch-{int(time.time())}", producer)
                last_flush = time.time()
    except audit.BatchAuditError:
        # Circuit breaker tripped: the offending batch is already isolated to the
        # dead-letter topic and logged. Stop rather than keep publishing -- a human
        # investigates before this pipeline writes to production again.
        log.error("circuit breaker tripped -- stopping consumer without publishing bad data")
    except KeyboardInterrupt:
        log.info("interrupted, flushing")
    finally:
        try:
            flush_batches(bronze_buf, silver_buf, gold_buf, f"batch-final-{int(time.time())}", producer)
        except audit.BatchAuditError:
            pass  # final batch failed audit; already isolated to dead-letter above
        producer.flush(5)
        consumer.close()

    log.info("done", extra={"processed": n_processed, "alerts": n_alerts, "quarantined": n_quarantined})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consume, score, and land transaction events.")
    parser.add_argument("--bootstrap-servers", default=config.KAFKA_BOOTSTRAP_SERVERS)
    parser.add_argument("--group-id", default="fraud-aml-scorer")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--flush-interval", type=float, default=5.0)
    parser.add_argument("--duration", type=int, default=0, help="seconds to run, 0 = run until Ctrl+C")
    args = parser.parse_args()
    run(args.bootstrap_servers, args.group_id, args.batch_size, args.flush_interval, args.duration)
