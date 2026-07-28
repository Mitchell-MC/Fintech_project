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

    is_alert = fraud_score >= config.FRAUD_SCORE_ALERT_THRESHOLD or len(aml_flags) > 0

    # Reason: the feature vector depends on per-account state as of the instant
    # this event arrived, and Redis holds that state only transiently (the
    # velocity/wire ZSETs are trimmed and TTL'd). Persisting the exact features
    # into silver is what makes gold a pure function of silver -- a re-score
    # replays silver rather than replaying the entire event history through a
    # warm state store. Values are stored unrounded; gold rounds for display.
    silver_record = {**event, **feats}

    enriched = dict(silver_record)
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
    return silver_record, enriched


def flush_batches(bronze_buf, silver_buf, gold_buf, batch_tag):
    if not bronze_buf:
        return
    lake.write_bronze_batch(bronze_buf, batch_tag)
    lake.write_silver_batch(silver_buf)
    lake.write_gold_batch(gold_buf)
    print(f"  flushed batch '{batch_tag}': {len(bronze_buf)} records "
          f"({sum(1 for g in gold_buf if g.get('is_alert'))} alerts)")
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
