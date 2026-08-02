"""Shared configuration for the fraud/AML streaming pipeline."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- Kafka ---
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092")
TOPIC_TRANSACTIONS_RAW = "transactions.raw"
TOPIC_TRANSACTIONS_FLAGGED = "transactions.flagged"

# --- Redis (per-account streaming state) ---
REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6380))
REDIS_DB = int(os.environ.get("REDIS_DB", 0))

# --- Lakehouse paths (Delta Lake tables via delta-rs) ---
# "fact_transaction_risk" is a one-big-table (OBT) layer, not a Kimball star --
# there's no separate dim_account/dim_device around it. It's named "fact_"
# because it sits at one-row-per-scored-transaction grain, not because it's a
# dimensional model. See GOLD_AML_FLAGS below for the actual audit/history table.
LAKEHOUSE_ROOT = PROJECT_ROOT / "lakehouse"
BRONZE_TRANSACTIONS = str(LAKEHOUSE_ROOT / "bronze" / "transactions")
SILVER_TRANSACTIONS = str(LAKEHOUSE_ROOT / "silver" / "transactions")
GOLD_RECONCILED = str(LAKEHOUSE_ROOT / "gold" / "fact_transaction_risk")

# --- Data & model artifacts ---
DATA_DIR = PROJECT_ROOT / "data"
HISTORICAL_DATA_PATH = DATA_DIR / "historical" / "transactions_historical.parquet"
WATCHLIST_PATH = DATA_DIR / "watchlist" / "sanctions_watchlist.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "fraud_model.json"
MODEL_METADATA_PATH = MODEL_DIR / "fraud_model_metadata.json"
MLFLOW_TRACKING_URI = f"file:///{(PROJECT_ROOT / 'mlruns').as_posix()}"

# --- AML rule thresholds ---
CTR_REPORTING_THRESHOLD = 10_000.00       # USD; transactions at/above this trigger a Currency Transaction Report
STRUCTURING_WINDOW_HOURS = 24
STRUCTURING_MIN_TXN_COUNT = 3              # min number of sub-threshold txns to consider a structuring pattern
STRUCTURING_PROXIMITY_RATIO = 0.90         # txn must be >= 90% of CTR threshold to count as "structured just under the line"

# --- Velocity / geo-velocity thresholds (fraud rules layered alongside the model) ---
VELOCITY_WINDOW_MINUTES = 10
VELOCITY_MAX_TXN_COUNT = 5                 # more than this many txns per account in the window is suspicious
IMPOSSIBLE_TRAVEL_MAX_KMH = 900            # faster than a commercial flight between two txn locations is "impossible"

# --- Risk scoring ---
FRAUD_SCORE_ALERT_THRESHOLD = 0.75
MODEL_VERSION = "fraud-xgb-v1"  # single source of truth -- imported by both train_model.py and consumer.py

# --- PII access control (simulated RBAC) ---
COMPLIANCE_ROLE_PASSPHRASE = os.environ.get("COMPLIANCE_ROLE_PASSPHRASE", "audit-2026")

# --- PII tokenization (gold-layer customer_name masking) ---
# HMAC key for deterministic customer_name -> customer_name_token hashing. A real
# deployment would pull this from a secrets manager, not an env var default --
# see README "What's out of scope".
PII_TOKEN_KEY = os.environ.get("PII_TOKEN_KEY", "dev-only-token-key-do-not-use-in-prod")

# --- AML audit trail (insert-only satellite table, independent of gold's lifecycle) ---
GOLD_AML_FLAGS = str(LAKEHOUSE_ROOT / "gold" / "aml_flags")

# --- Fixed-cardinality (enum) contract for the transaction event schema ---
# Single source of truth for every field the generator/producer treats as a
# closed set (see data_generation.generate_historical_data). Bronze detects
# values outside these sets without blocking the write; silver enforces them
# and rejects the record. See lakehouse/expectations.py ENUM_CONTRACT.
ACCEPTED_CHANNELS = {"card_present", "card_not_present", "wire_transfer", "ach_transfer"}
ACCEPTED_CURRENCIES = {"USD"}
ACCEPTED_MERCHANT_CATEGORIES = {
    "grocery", "electronics", "travel", "restaurant", "utilities",
    "clothing", "entertainment", "online_marketplace", "pharmacy",
    "gas_station", "wire_office",
}
ACCEPTED_GEO_COUNTRIES = {"US", "GB", "FR", "DE", "JP", "AU", "CA", "MX"}
ACCEPTED_FRAUD_PATTERNS = {
    "normal", "card_testing", "impossible_travel", "amount_anomaly", "account_takeover",
}
ACCEPTED_AML_PATTERNS = {"normal", "structuring"}
ACCEPTED_BINARY_FLAGS = {0, 1}
