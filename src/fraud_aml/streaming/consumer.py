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
  5. writes bronze (raw+metadata), silver (cleaned, full PII, plus the exact
     point-in-time feature vector), and gold (risk-scored, PII-masked) records
     in small micro-batches to the Delta Lake tables;
  6. republishes anything that cleared the alert bar to `transactions.flagged`
     for downstream real-time alerting.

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
from fraud_aml.features import FEATURE_COLUMNS, compute_features, update_state
from fraud_aml.scoring import build_gold_record
from fraud_aml.streaming.state_store import RedisAccountStore
from fraud_aml.lakehouse import tables as lake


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


def process_event(event: dict, model, watchlist_names: set, store: RedisAccountStore) -> tuple:
    """Scores one event and returns the (silver_record, gold_record) pair to land.

    Args:
        event (dict): Raw transaction event as consumed off Kafka.
        model: Trained XGBoost classifier exposing predict_proba.
        watchlist_names (set): Normalized sanctioned entity names.
        store (RedisAccountStore): Per-account streaming state.

    Returns:
        tuple: (silver_record, gold_record). Silver is the cleaned event plus
            the exact point-in-time feature vector; gold is silver plus the
            model score, AML flags, and alert decision.
    """
    feats, fraud_score = score_event(model, event, store)

    recent_wire = store.get_recent_wire_txns(
        event["account_id"],
        datetime.fromisoformat(event["event_ts"]).timestamp() if isinstance(event["event_ts"], str) else event["event_ts"],
        config.STRUCTURING_WINDOW_HOURS,
    )
    aml_flags = evaluate_aml_rules(event, recent_wire, watchlist_names)

    # Commit AFTER scoring so this event's own values don't leak into its own features.
    update_state(event, store)

    # Reason: the feature vector depends on per-account state as of the instant
    # this event arrived, and Redis holds that state only transiently (the
    # velocity/wire ZSETs are trimmed and TTL'd). Persisting the exact features
    # into silver is what lets rebuild.rebuild_gold_from_silver() re-score
    # without replaying history. Values are stored unrounded; gold rounds them.
    silver_record = {**event, **feats}

    # Shared with the rebuild path so a replay produces an identically-shaped row.
    return silver_record, build_gold_record(silver_record, fraud_score, aml_flags)


def flush_batches(bronze_buf, silver_buf, gold_buf, batch_tag):
    """Writes one micro-batch through bronze -> silver -> gold.

    Bronze lands every event and only flags fixed-cardinality deviations;
    silver enforces the same contract and rejects non-conforming records. Any
    transaction rejected at silver is also dropped from gold_buf before the
    gold write, so gold never holds a risk score for a transaction the
    compliance token-join can't resolve back to silver.
    """
    if not bronze_buf:
        return

    deviations = lake.write_bronze_batch(bronze_buf, batch_tag)
    for v in deviations:
        print(f"  bronze deviation [{batch_tag}]: {v}", file=sys.stderr)

    rejected = lake.write_silver_batch(silver_buf)
    if rejected:
        rejected_ids = {record["transaction_id"] for record, _ in rejected}
        gold_buf[:] = [g for g in gold_buf if g["transaction_id"] not in rejected_ids]
        for record, violations in rejected:
            reasons = "; ".join(str(v) for v in violations)
            print(f"  silver rejected {record.get('transaction_id')} [{batch_tag}]: {reasons}",
                  file=sys.stderr)

    lake.write_gold_batch(gold_buf)
    print(f"  flushed batch '{batch_tag}': {len(bronze_buf)} records "
          f"({sum(1 for g in gold_buf if g.get('is_alert'))} alerts, "
          f"{len(rejected)} rejected)")
    bronze_buf.clear()
    silver_buf.clear()
    gold_buf.clear()


def run(bootstrap_servers: str, group_id: str, batch_size: int, flush_interval_s: float, duration_s: int):
    print("Loading model...")
    model, metadata = load_model()
    print(f"  model_version={metadata['model_version']} alert_threshold={metadata['alert_threshold']}")

    watchlist_names = load_watchlist_normalized()
    print(f"Loaded {len(watchlist_names)} watchlist entries")

    store = RedisAccountStore()
    consumer = Consumer({
        "bootstrap.servers": bootstrap_servers,
        "group.id": group_id,
        "auto.offset.reset": "latest",
    })
    consumer.subscribe([config.TOPIC_TRANSACTIONS_RAW])

    alert_producer = Producer({"bootstrap.servers": bootstrap_servers})

    bronze_buf, silver_buf, gold_buf = [], [], []
    last_flush = time.time()
    n_processed = 0
    n_alerts = 0
    end_at = time.time() + duration_s if duration_s else None

    print(f"Consuming '{config.TOPIC_TRANSACTIONS_RAW}' @ {bootstrap_servers} (group={group_id})...")
    try:
        while end_at is None or time.time() < end_at:
            msg = consumer.poll(1.0)
            if msg is None:
                if time.time() - last_flush >= flush_interval_s:
                    flush_batches(bronze_buf, silver_buf, gold_buf, f"batch-{int(time.time())}")
                    last_flush = time.time()
                continue
            if msg.error():
                print(f"  consumer error: {msg.error()}", file=sys.stderr)
                continue

            event = json.loads(msg.value())
            silver_record, enriched = process_event(event, model, watchlist_names, store)

            # Bronze lands the event exactly as it arrived; silver adds the
            # computed feature vector. The three layers are distinct records,
            # not the same dict written three times.
            bronze_buf.append(dict(event))
            silver_buf.append(silver_record)
            gold_buf.append(enriched)

            n_processed += 1
            if enriched["is_alert"]:
                n_alerts += 1
                alert_producer.produce(
                    config.TOPIC_TRANSACTIONS_FLAGGED,
                    key=event["account_id"].encode("utf-8"),
                    value=json.dumps(enriched).encode("utf-8"),
                )
                alert_producer.poll(0)

            if len(bronze_buf) >= batch_size or time.time() - last_flush >= flush_interval_s:
                flush_batches(bronze_buf, silver_buf, gold_buf, f"batch-{int(time.time())}")
                last_flush = time.time()
    except KeyboardInterrupt:
        print("Interrupted...")
    finally:
        flush_batches(bronze_buf, silver_buf, gold_buf, f"batch-final-{int(time.time())}")
        alert_producer.flush(5)
        consumer.close()

    print(f"Done. processed={n_processed} alerts={n_alerts}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consume, score, and land transaction events.")
    parser.add_argument("--bootstrap-servers", default=config.KAFKA_BOOTSTRAP_SERVERS)
    parser.add_argument("--group-id", default="fraud-aml-scorer")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--flush-interval", type=float, default=5.0)
    parser.add_argument("--duration", type=int, default=0, help="seconds to run, 0 = run until Ctrl+C")
    args = parser.parse_args()
    run(args.bootstrap_servers, args.group_id, args.batch_size, args.flush_interval, args.duration)
