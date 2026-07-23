"""
Real-time transaction event producer. Replays the same account population and
fraud/AML episode generators used for the historical training set (see
fraud_aml.data_generation.generate_historical_data) but stamps events with the
current wall-clock time and publishes them to Kafka as they're generated --
simulating a live storefront/card-network event feed.

Ground-truth labels (is_fraud/fraud_pattern/is_aml_pattern) are included on each
event because this is a simulator that knows what it injected (same idea as the
PaySim dataset's isFraud column). The consumer/model never uses these as input
features -- they're carried through only so the compliance dashboard can report
real-time detection recall against known injected patterns.
"""
import argparse
import json
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from confluent_kafka import Producer
from faker import Faker

from fraud_aml import config
from fraud_aml.observability import get_logger
from fraud_aml.data_generation.generate_historical_data import (
    _account_takeover_episode,
    _amount_anomaly_episode,
    _card_testing_episode,
    _impossible_travel_episode,
    _make_account_profiles,
    _normal_card_txn,
    _structuring_episode,
)
from fraud_aml.data_generation.generate_watchlist import generate_watchlist

FRAUD_EPISODE_PROBABILITY = 0.01     # chance per tick a fraud episode fires instead of a normal txn
STRUCTURING_EPISODE_PROBABILITY = 0.005
N_LIVE_ACCOUNTS = 300

log = get_logger("fraud_aml.producer")


def _json_default(o):
    if isinstance(o, datetime):
        return o.isoformat()
    raise TypeError(f"not serializable: {o}")


def build_population(seed: int = 7):
    if not config.WATCHLIST_PATH.exists():
        generate_watchlist()
    import pandas as pd
    watchlist_names = pd.read_csv(config.WATCHLIST_PATH)["entity_name"].tolist()

    random.seed(seed)
    fake = Faker()
    Faker.seed(seed)
    return _make_account_profiles(fake, N_LIVE_ACCOUNTS, watchlist_names)


def make_delivery_callback(stats):
    def _cb(err, msg):
        if err is not None:
            stats["errors"] += 1
            log.error("delivery failed", extra={"kafka_error": str(err)})
        else:
            stats["delivered"] += 1
    return _cb


def run(rate_per_sec: float, duration_seconds: int, bootstrap_servers: str):
    accounts = build_population()
    producer = Producer({"bootstrap.servers": bootstrap_servers})
    stats = {"delivered": 0, "errors": 0, "produced": 0}
    on_delivery = make_delivery_callback(stats)

    log.info("producing", extra={
        "topic": config.TOPIC_TRANSACTIONS_RAW, "bootstrap": bootstrap_servers,
        "duration_s": duration_seconds, "rate_per_sec": rate_per_sec, "accounts": len(accounts),
    })

    end_at = time.time() + duration_seconds
    interval = 1.0 / rate_per_sec
    try:
        while time.time() < end_at:
            acct = random.choice(accounts)
            now = datetime.now(timezone.utc)
            roll = random.random()

            if roll < STRUCTURING_EPISODE_PROBABILITY and acct["wire_eligible"]:
                events = _structuring_episode(acct, now)
            elif roll < STRUCTURING_EPISODE_PROBABILITY + FRAUD_EPISODE_PROBABILITY:
                pattern_fn = random.choice([
                    _card_testing_episode, _impossible_travel_episode,
                    _amount_anomaly_episode, _account_takeover_episode,
                ])
                events = pattern_fn(acct, now)
            else:
                events = [_normal_card_txn(acct, now)]

            for event in events:
                payload = json.dumps(event, default=_json_default).encode("utf-8")
                producer.produce(
                    config.TOPIC_TRANSACTIONS_RAW,
                    key=event["account_id"].encode("utf-8"),
                    value=payload,
                    callback=on_delivery,
                )
                stats["produced"] += 1
            producer.poll(0)
            time.sleep(interval)
    except KeyboardInterrupt:
        log.info("interrupted, flushing")
    finally:
        producer.flush(10)

    log.info("done", extra={
        "produced": stats["produced"], "delivered": stats["delivered"], "errors": stats["errors"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate a live transaction event feed onto Kafka.")
    parser.add_argument("--rate", type=float, default=8.0, help="events per second")
    parser.add_argument("--duration", type=int, default=120, help="seconds to run")
    parser.add_argument("--bootstrap-servers", default=config.KAFKA_BOOTSTRAP_SERVERS)
    args = parser.parse_args()
    run(args.rate, args.duration, args.bootstrap_servers)
