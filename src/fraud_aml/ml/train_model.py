"""
Trains the inline fraud-scoring model offline on the synthetic historical dataset,
using the exact same feature pipeline (fraud_aml.features) the streaming consumer
uses at serving time.

Split is time-based (train on the first 80% of days, test on the trailing 20%)
rather than a random shuffle -- a fraud model evaluated on a random split leaks
future account behavior into training and overstates real-world performance.

Model + metrics are logged to a local MLflow file store for experiment tracking;
the model is additionally saved as a plain XGBoost JSON file so the streaming
consumer can load it without depending on the MLflow client in the hot path.
"""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from fraud_aml import config
from fraud_aml.data_generation.generate_historical_data import generate_historical_data
from fraud_aml.data_generation.generate_watchlist import generate_watchlist
from fraud_aml.features import FEATURE_COLUMNS, InMemoryAccountStore, compute_features, update_state


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Replays the historical transactions in time order through the same
    compute_features/update_state pair the streaming consumer uses, so training
    features are computed under the identical "only-what-we-knew-so-far" rule.
    """
    df = df.sort_values("event_ts").reset_index(drop=True)
    store = InMemoryAccountStore()
    rows = []
    for txn in df.to_dict("records"):
        feats = compute_features(txn, store)
        feats["is_fraud"] = txn["is_fraud"]
        feats["event_ts"] = txn["event_ts"]
        rows.append(feats)
        update_state(txn, store)
    return pd.DataFrame(rows)


def time_based_split(feat_df: pd.DataFrame, train_frac: float = 0.8):
    feat_df = feat_df.sort_values("event_ts").reset_index(drop=True)
    cutoff_idx = int(len(feat_df) * train_frac)
    cutoff_ts = feat_df.iloc[cutoff_idx]["event_ts"]
    train = feat_df[feat_df["event_ts"] < cutoff_ts]
    test = feat_df[feat_df["event_ts"] >= cutoff_ts]
    return train, test


def train_and_evaluate(X_train, y_train, X_test, y_test, params: dict = None):
    """Fits the XGBoost classifier and scores it against the held-out split.

    Shared by main() (which additionally logs to MLflow and saves artifacts)
    and the model-eval test (which only needs the metrics), so the fit/score
    logic can't silently diverge between a manual training run and the
    repeatable eval gate.
    """
    if params is None:
        scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        params = {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.08,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "aucpr",
            "random_state": 42,
        }

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= config.FRAUD_SCORE_ALERT_THRESHOLD).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
    roc_auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)

    metrics = {
        "precision_at_threshold": precision,
        "recall_at_threshold": recall,
        "f1_at_threshold": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "alert_threshold": config.FRAUD_SCORE_ALERT_THRESHOLD,
    }
    return model, metrics, params


def main():
    config.WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not config.WATCHLIST_PATH.exists():
        generate_watchlist()

    if config.HISTORICAL_DATA_PATH.exists():
        df = pd.read_parquet(config.HISTORICAL_DATA_PATH)
    else:
        df = generate_historical_data()
        config.HISTORICAL_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(config.HISTORICAL_DATA_PATH, index=False)

    print(f"Loaded {len(df):,} historical transactions")
    feat_df = build_feature_frame(df)

    train, test = time_based_split(feat_df)
    X_train, y_train = train[FEATURE_COLUMNS], train["is_fraud"]
    X_test, y_test = test[FEATURE_COLUMNS], test["is_fraud"]
    print(f"Train: {len(X_train):,} rows ({y_train.mean():.3%} fraud)  |  Test: {len(X_test):,} rows ({y_test.mean():.3%} fraud)")

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("fraud-detection")

    with mlflow.start_run(run_name=config.MODEL_VERSION):
        model, metrics, params = train_and_evaluate(X_train, y_train, X_test, y_test)
        print(json.dumps(metrics, indent=2))

        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.xgboost.log_model(model, artifact_path="model")

        importances = dict(zip(FEATURE_COLUMNS, model.feature_importances_.tolist()))
        mlflow.log_dict(importances, "feature_importances.json")

        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_model(config.MODEL_PATH)
        metadata = {
            "model_version": config.MODEL_VERSION,
            "feature_columns": FEATURE_COLUMNS,
            "alert_threshold": config.FRAUD_SCORE_ALERT_THRESHOLD,
            "metrics": metrics,
            "feature_importances": importances,
            "mlflow_run_id": mlflow.active_run().info.run_id,
        }
        with open(config.MODEL_METADATA_PATH, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"\nSaved model -> {config.MODEL_PATH}")
        print(f"Saved metadata -> {config.MODEL_METADATA_PATH}")
        print(f"MLflow run: {mlflow.active_run().info.run_id} (tracking uri: {config.MLFLOW_TRACKING_URI})")


if __name__ == "__main__":
    main()
