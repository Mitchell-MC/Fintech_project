"""Shared configuration for the fraud/AML streaming pipeline."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- Kafka ---
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:29092")
TOPIC_TRANSACTIONS_RAW = "transactions.raw"
TOPIC_TRANSACTIONS_FLAGGED = "transactions.flagged"
TOPIC_TRANSACTIONS_DEADLETTER = "transactions.deadletter"  # quarantine for malformed/invalid events

# --- Redis (per-account streaming state) ---
REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6380))
REDIS_DB = int(os.environ.get("REDIS_DB", 0))

# --- Lakehouse paths (Delta Lake tables via delta-rs) ---
LAKEHOUSE_ROOT = PROJECT_ROOT / "lakehouse"
BRONZE_TRANSACTIONS = str(LAKEHOUSE_ROOT / "bronze" / "transactions")
SILVER_TRANSACTIONS = str(LAKEHOUSE_ROOT / "silver" / "transactions")
GOLD_RECONCILED = str(LAKEHOUSE_ROOT / "gold" / "fact_transaction_risk")

# --- Governance tables (table-driven, SCD2: field mappings, AML params, sources) ---
GOVERNANCE_DIR = PROJECT_ROOT / "governance"
FIELD_MAPPING_PATH = GOVERNANCE_DIR / "field_mapping.csv"
AML_PARAMETERS_PATH = GOVERNANCE_DIR / "aml_parameters.csv"
SOURCE_REGISTRY_PATH = GOVERNANCE_DIR / "source_registry.csv"

# --- Data & model artifacts ---
DATA_DIR = PROJECT_ROOT / "data"
HISTORICAL_DATA_PATH = DATA_DIR / "historical" / "transactions_historical.parquet"
WATCHLIST_PATH = DATA_DIR / "watchlist" / "sanctions_watchlist.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "fraud_model.json"
MODEL_METADATA_PATH = MODEL_DIR / "fraud_model_metadata.json"
MLFLOW_TRACKING_URI = f"file:///{(PROJECT_ROOT / 'mlruns').as_posix()}"

# --- AML rule thresholds ---
# Bootstrap defaults only. The pipeline resolves the *effective-dated* values from
# governance/aml_parameters.csv (SCD2) against each transaction's event_ts -- see
# fraud_aml/aml/parameters.py. These constants are the fallback for unit tests and
# any caller that doesn't pass an effective row.
CTR_REPORTING_THRESHOLD = 10_000.00       # USD; transactions at/above this trigger a Currency Transaction Report
STRUCTURING_WINDOW_HOURS = 24
STRUCTURING_MIN_TXN_COUNT = 3              # min number of sub-threshold txns to consider a structuring pattern
STRUCTURING_PROXIMITY_RATIO = 0.90         # txn must be >= 90% of CTR threshold to count as "structured just under the line"

# --- Velocity / geo-velocity thresholds (fraud rules layered alongside the model) ---
VELOCITY_WINDOW_MINUTES = 10
VELOCITY_MAX_TXN_COUNT = 5                 # more than this many txns per account in the window is suspicious
IMPOSSIBLE_TRAVEL_MAX_KMH = 900            # faster than a commercial flight between two txn locations is "impossible"

# --- Batch publish audit (Write-Audit-Publish circuit breaker) ---
# A micro-batch whose newest event is older than this trips the freshness check
# (a batch of entirely stale rows on a live stream is a red flag). Generous by
# default so normal live/demo latency never false-trips; set None to disable
# (e.g. for a backfill run that legitimately writes old data).
BATCH_FRESHNESS_MAX_AGE_HOURS = float(os.environ.get("BATCH_FRESHNESS_MAX_AGE_HOURS", 168))

# --- Risk scoring ---
FRAUD_SCORE_ALERT_THRESHOLD = 0.75
MODEL_VERSION = "fraud-xgb-v1"  # single source of truth -- imported by both train_model.py and consumer.py

# --- PII access control (simulated RBAC) ---
COMPLIANCE_ROLE_PASSPHRASE = os.environ.get("COMPLIANCE_ROLE_PASSPHRASE", "audit-2026")
