"""Repeatable eval gate for the fraud-scoring model.

Trains fresh on the deterministic synthetic historical dataset (SEED=42 in
both data generators -- no flakiness) and asserts precision/recall against
the exact targets committed in charter/PROJECT_CHARTER.md, so a future
change to features or model params that regresses below the charter's
stated KPI fails loudly here instead of only showing up as a number in an
MLflow run nobody re-checks.
"""
import pandas as pd
import pytest

from fraud_aml import config
from fraud_aml.data_generation.generate_historical_data import generate_historical_data
from fraud_aml.data_generation.generate_watchlist import generate_watchlist
from fraud_aml.features import FEATURE_COLUMNS
from fraud_aml.ml.train_model import build_feature_frame, time_based_split, train_and_evaluate

# From charter/PROJECT_CHARTER.md's "Business KPIs" table.
CHARTER_MIN_PRECISION = 0.90
CHARTER_MIN_RECALL = 0.90


@pytest.fixture(scope="module")
def eval_metrics():
    config.WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not config.WATCHLIST_PATH.exists():
        generate_watchlist()

    if config.HISTORICAL_DATA_PATH.exists():
        df = pd.read_parquet(config.HISTORICAL_DATA_PATH)
    else:
        df = generate_historical_data()
        config.HISTORICAL_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(config.HISTORICAL_DATA_PATH, index=False)

    feat_df = build_feature_frame(df)
    train, test = time_based_split(feat_df)
    X_train, y_train = train[FEATURE_COLUMNS], train["is_fraud"]
    X_test, y_test = test[FEATURE_COLUMNS], test["is_fraud"]

    _model, metrics, _params = train_and_evaluate(X_train, y_train, X_test, y_test)
    return metrics


def test_precision_meets_charter_target(eval_metrics):
    assert eval_metrics["precision_at_threshold"] >= CHARTER_MIN_PRECISION


def test_recall_meets_charter_target(eval_metrics):
    assert eval_metrics["recall_at_threshold"] >= CHARTER_MIN_RECALL


def test_roc_auc_above_random_baseline(eval_metrics):
    assert eval_metrics["roc_auc"] > 0.5


def test_pr_auc_above_random_baseline(eval_metrics):
    assert eval_metrics["pr_auc"] > 0.5
