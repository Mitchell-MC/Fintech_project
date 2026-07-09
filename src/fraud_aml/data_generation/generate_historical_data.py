"""
Generates a labeled synthetic transaction history for offline fraud model training.

Design mirrors PaySim-style synthetic fraud datasets but is purpose-built for this
pipeline's feature set (geo-velocity, per-account spending profile, wire/ACH
structuring) rather than mobile-money transfers, since no Kaggle credentials are
assumed to be configured in this environment. Two label families are produced:

- is_fraud / fraud_pattern: unauthorized-use patterns (card testing, impossible
  travel, amount anomalies, account takeover) -> ML model training target.
- is_aml_pattern / aml_pattern: structuring (smurfing) episodes on wire/ACH
  transfers -> used to validate the deterministic AML rule engine, not the model.

Also seeds ~0.3% of transactions with an exact watchlist name match so the AML
rule engine's sanctions screening has true positives to catch.
"""
import random
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from faker import Faker
from fraud_aml import config
from fraud_aml.geo_utils import haversine_km

SEED = 42
N_ACCOUNTS = 2000
N_DAYS = 30
WIRE_ELIGIBLE_FRACTION = 0.15
FRAUD_EPISODE_ACCOUNT_FRACTION = 0.05
STRUCTURING_EPISODE_ACCOUNT_FRACTION = 0.04
WATCHLIST_MATCH_TXN_FRACTION = 0.003

MERCHANT_CATEGORIES = [
    "grocery", "electronics", "travel", "restaurant", "utilities",
    "clothing", "entertainment", "online_marketplace", "pharmacy", "gas_station",
]

# A handful of plausible "home" city clusters (lat, lon, country) transactions gravitate around.
CITY_CLUSTERS = [
    (40.7128, -74.0060, "US"), (34.0522, -118.2437, "US"), (41.8781, -87.6298, "US"),
    (51.5074, -0.1278, "GB"), (48.8566, 2.3522, "FR"), (52.5200, 13.4050, "DE"),
    (35.6762, 139.6503, "JP"), (-33.8688, 151.2093, "AU"), (43.6532, -79.3832, "CA"),
    (19.4326, -99.1332, "MX"),
]


def _jitter_location(base_lat, base_lon, km_radius=25):
    # ~1 degree lat is ~111km; jitter within a local metro radius for "normal" transactions.
    deg_radius = km_radius / 111.0
    return (base_lat + random.uniform(-deg_radius, deg_radius),
            base_lon + random.uniform(-deg_radius, deg_radius))


def _far_away_location(base_lat, base_lon):
    # Pick a different city cluster far from home to simulate an impossible-travel fraud pattern.
    candidates = [c for c in CITY_CLUSTERS if haversine_km(base_lat, base_lon, c[0], c[1]) > 2000]
    lat, lon, country = random.choice(candidates)
    jl, jo = _jitter_location(lat, lon)
    return jl, jo, country


def _make_account_profiles(fake, n_accounts, watchlist_names):
    accounts = []
    for i in range(n_accounts):
        lat, lon, country = random.choice(CITY_CLUSTERS)
        home_lat, home_lon = _jitter_location(lat, lon, km_radius=15)
        use_watchlist_name = random.random() < WATCHLIST_MATCH_TXN_FRACTION
        accounts.append({
            "account_id": f"ACC-{100000 + i}",
            "customer_name": random.choice(watchlist_names) if use_watchlist_name else fake.name(),
            "home_lat": home_lat,
            "home_lon": home_lon,
            "home_country": country,
            "avg_amount": max(15.0, random.gauss(85, 40)),
            "std_amount": max(5.0, random.gauss(25, 10)),
            "primary_device": f"DEV-{uuid.uuid4().hex[:10]}",
            "preferred_categories": random.sample(MERCHANT_CATEGORIES, k=random.randint(2, 4)),
            "wire_eligible": random.random() < WIRE_ELIGIBLE_FRACTION,
        })
    return accounts


def _normal_card_txn(acct, ts):
    lat, lon = _jitter_location(acct["home_lat"], acct["home_lon"])
    amount = max(1.0, round(random.gauss(acct["avg_amount"], acct["std_amount"]), 2))
    return {
        "transaction_id": str(uuid.uuid4()),
        "event_ts": ts,
        "account_id": acct["account_id"],
        "customer_name": acct["customer_name"],
        "card_number_masked": f"**** **** **** {acct['account_id'][-4:]}",
        "amount": amount,
        "currency": "USD",
        "merchant_id": f"MER-{random.randint(1000, 9999)}",
        "merchant_category": random.choice(acct["preferred_categories"]),
        "channel": random.choice(["card_present", "card_not_present"]),
        "geo_lat": round(lat, 5),
        "geo_lon": round(lon, 5),
        "geo_country": acct["home_country"],
        "device_id": acct["primary_device"],
        "is_fraud": 0,
        "fraud_pattern": "normal",
        "is_aml_pattern": 0,
        "aml_pattern": "normal",
    }


def _card_testing_episode(acct, start_ts):
    rows = []
    n = random.randint(6, 12)
    for k in range(n):
        ts = start_ts + timedelta(seconds=random.randint(5, 90) * (k + 1))
        lat, lon = _jitter_location(acct["home_lat"], acct["home_lon"])
        rows.append({
            "transaction_id": str(uuid.uuid4()), "event_ts": ts, "account_id": acct["account_id"],
            "customer_name": acct["customer_name"], "card_number_masked": f"**** **** **** {acct['account_id'][-4:]}",
            "amount": round(random.uniform(1.0, 5.0), 2), "currency": "USD",
            "merchant_id": f"MER-{random.randint(1000, 9999)}",
            "merchant_category": random.choice(MERCHANT_CATEGORIES), "channel": "card_not_present",
            "geo_lat": round(lat, 5), "geo_lon": round(lon, 5), "geo_country": acct["home_country"],
            "device_id": f"DEV-{uuid.uuid4().hex[:10]}", "is_fraud": 1, "fraud_pattern": "card_testing",
            "is_aml_pattern": 0, "aml_pattern": "normal",
        })
    return rows


def _impossible_travel_episode(acct, start_ts):
    lat, lon, country = _far_away_location(acct["home_lat"], acct["home_lon"])
    ts = start_ts + timedelta(minutes=random.randint(5, 45))
    return [{
        "transaction_id": str(uuid.uuid4()), "event_ts": ts, "account_id": acct["account_id"],
        "customer_name": acct["customer_name"], "card_number_masked": f"**** **** **** {acct['account_id'][-4:]}",
        "amount": round(random.gauss(acct["avg_amount"] * 2.5, acct["std_amount"]), 2), "currency": "USD",
        "merchant_id": f"MER-{random.randint(1000, 9999)}", "merchant_category": random.choice(MERCHANT_CATEGORIES),
        "channel": "card_not_present", "geo_lat": round(lat, 5), "geo_lon": round(lon, 5), "geo_country": country,
        "device_id": f"DEV-{uuid.uuid4().hex[:10]}", "is_fraud": 1, "fraud_pattern": "impossible_travel",
        "is_aml_pattern": 0, "aml_pattern": "normal",
    }]


def _amount_anomaly_episode(acct, start_ts):
    lat, lon = _jitter_location(acct["home_lat"], acct["home_lon"])
    spike = acct["avg_amount"] + random.uniform(8, 20) * max(acct["std_amount"], 10)
    return [{
        "transaction_id": str(uuid.uuid4()), "event_ts": start_ts, "account_id": acct["account_id"],
        "customer_name": acct["customer_name"], "card_number_masked": f"**** **** **** {acct['account_id'][-4:]}",
        "amount": round(spike, 2), "currency": "USD", "merchant_id": f"MER-{random.randint(1000, 9999)}",
        "merchant_category": "electronics", "channel": "card_not_present",
        "geo_lat": round(lat, 5), "geo_lon": round(lon, 5), "geo_country": acct["home_country"],
        "device_id": acct["primary_device"], "is_fraud": 1, "fraud_pattern": "amount_anomaly",
        "is_aml_pattern": 0, "aml_pattern": "normal",
    }]


def _account_takeover_episode(acct, start_ts):
    lat, lon, country = _far_away_location(acct["home_lat"], acct["home_lon"])
    new_device = f"DEV-{uuid.uuid4().hex[:10]}"
    rows = []
    for k in range(random.randint(2, 4)):
        ts = start_ts + timedelta(minutes=random.randint(1, 20) * (k + 1))
        rows.append({
            "transaction_id": str(uuid.uuid4()), "event_ts": ts, "account_id": acct["account_id"],
            "customer_name": acct["customer_name"], "card_number_masked": f"**** **** **** {acct['account_id'][-4:]}",
            "amount": round(random.uniform(acct["avg_amount"] * 3, acct["avg_amount"] * 6), 2), "currency": "USD",
            "merchant_id": f"MER-{random.randint(1000, 9999)}", "merchant_category": "online_marketplace",
            "channel": "card_not_present", "geo_lat": round(lat, 5), "geo_lon": round(lon, 5), "geo_country": country,
            "device_id": new_device, "is_fraud": 1, "fraud_pattern": "account_takeover",
            "is_aml_pattern": 0, "aml_pattern": "normal",
        })
    return rows


def _structuring_episode(acct, start_ts):
    rows = []
    n = random.randint(3, 6)
    for k in range(n):
        ts = start_ts + timedelta(hours=random.uniform(0.5, 20))
        amount = round(random.uniform(config.CTR_REPORTING_THRESHOLD * 0.90, config.CTR_REPORTING_THRESHOLD * 0.99), 2)
        rows.append({
            "transaction_id": str(uuid.uuid4()), "event_ts": ts, "account_id": acct["account_id"],
            "customer_name": acct["customer_name"], "card_number_masked": f"WIRE-{acct['account_id'][-4:]}",
            "amount": amount, "currency": "USD", "merchant_id": f"BANK-{random.randint(100, 999)}",
            "merchant_category": "wire_office", "channel": "wire_transfer",
            "geo_lat": round(acct["home_lat"], 5), "geo_lon": round(acct["home_lon"], 5),
            "geo_country": acct["home_country"], "device_id": acct["primary_device"],
            "is_fraud": 0, "fraud_pattern": "normal", "is_aml_pattern": 1, "aml_pattern": "structuring",
        })
    return rows


def generate_historical_data(seed: int = SEED, n_accounts: int = N_ACCOUNTS, n_days: int = N_DAYS) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)
    fake = Faker()
    Faker.seed(seed)

    watchlist_df = pd.read_csv(config.WATCHLIST_PATH)
    watchlist_names = watchlist_df["entity_name"].tolist()

    accounts = _make_account_profiles(fake, n_accounts, watchlist_names)
    fraud_accounts = set(random.sample(range(n_accounts), int(n_accounts * FRAUD_EPISODE_ACCOUNT_FRACTION)))
    wire_pool = [i for i, a in enumerate(accounts) if a["wire_eligible"]]
    structuring_accounts = set(random.sample(wire_pool, min(len(wire_pool), int(n_accounts * STRUCTURING_EPISODE_ACCOUNT_FRACTION))))

    start_date = datetime.utcnow() - timedelta(days=n_days)
    all_rows = []

    for idx, acct in enumerate(accounts):
        # Normal daily card activity.
        daily_rate = random.uniform(0.5, 3.0)
        for day in range(n_days):
            n_txns_today = np.random.poisson(daily_rate)
            for _ in range(n_txns_today):
                ts = start_date + timedelta(days=day, seconds=random.randint(0, 86399))
                all_rows.append(_normal_card_txn(acct, ts))

        # Occasional legitimate wire/ACH activity for wire-eligible accounts.
        if acct["wire_eligible"]:
            for _ in range(random.randint(1, 4)):
                day = random.randint(0, n_days - 1)
                ts = start_date + timedelta(days=day, seconds=random.randint(0, 86399))
                all_rows.append({
                    "transaction_id": str(uuid.uuid4()), "event_ts": ts, "account_id": acct["account_id"],
                    "customer_name": acct["customer_name"], "card_number_masked": f"WIRE-{acct['account_id'][-4:]}",
                    "amount": round(random.uniform(200, 6000), 2), "currency": "USD",
                    "merchant_id": f"BANK-{random.randint(100, 999)}", "merchant_category": "wire_office",
                    "channel": random.choice(["wire_transfer", "ach_transfer"]),
                    "geo_lat": round(acct["home_lat"], 5), "geo_lon": round(acct["home_lon"], 5),
                    "geo_country": acct["home_country"], "device_id": acct["primary_device"],
                    "is_fraud": 0, "fraud_pattern": "normal", "is_aml_pattern": 0, "aml_pattern": "normal",
                })

        # Inject exactly one fraud episode for the sampled fraud accounts.
        if idx in fraud_accounts:
            episode_day = random.randint(0, n_days - 1)
            episode_ts = start_date + timedelta(days=episode_day, seconds=random.randint(0, 86399))
            pattern_fn = random.choice([
                _card_testing_episode, _impossible_travel_episode,
                _amount_anomaly_episode, _account_takeover_episode,
            ])
            all_rows.extend(pattern_fn(acct, episode_ts))

        # Inject exactly one structuring episode for the sampled AML accounts.
        if idx in structuring_accounts:
            episode_day = random.randint(0, n_days - 1)
            episode_ts = start_date + timedelta(days=episode_day, seconds=random.randint(0, 43200))
            all_rows.extend(_structuring_episode(acct, episode_ts))

    df = pd.DataFrame(all_rows).sort_values("event_ts").reset_index(drop=True)
    return df


def main():
    df = generate_historical_data()
    config.HISTORICAL_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.HISTORICAL_DATA_PATH, index=False)
    print(f"Generated {len(df):,} transactions -> {config.HISTORICAL_DATA_PATH}")
    print(f"  fraud rate:       {df['is_fraud'].mean():.4%}  ({df['is_fraud'].sum()} rows)")
    print(f"  aml pattern rate: {df['is_aml_pattern'].mean():.4%}  ({df['is_aml_pattern'].sum()} rows)")
    print(df["fraud_pattern"].value_counts())


if __name__ == "__main__":
    main()
