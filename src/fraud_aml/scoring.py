"""Shared construction of the gold-layer record.

Both the live consumer and the offline rebuild emit gold rows. Keeping that
shape in exactly one place is what stops a replay from silently producing a
differently-shaped row than the streaming path wrote -- which would be
invisible until someone diffed two versions of the same table.
"""
from datetime import datetime, timezone
from typing import List

from fraud_aml import config
from fraud_aml.aml.rules import AmlFlag


def is_alert(fraud_score: float, aml_flags: List[AmlFlag]) -> bool:
    """Alert decision: either the model clears the threshold or any AML rule fired.

    Args:
        fraud_score (float): Model probability in [0, 1].
        aml_flags (List[AmlFlag]): Flags raised by the deterministic rule engine.

    Returns:
        bool: True if the transaction should be surfaced to a compliance analyst.
    """
    return bool(fraud_score >= config.FRAUD_SCORE_ALERT_THRESHOLD or len(aml_flags) > 0)


def build_gold_record(silver_record: dict, fraud_score: float, aml_flags: List[AmlFlag]) -> dict:
    """Builds the gold row for an already-featurized silver record.

    Args:
        silver_record (dict): Cleaned event plus the point-in-time feature vector.
        fraud_score (float): Model probability in [0, 1].
        aml_flags (List[AmlFlag]): Flags raised by the deterministic rule engine.

    Returns:
        dict: Gold record. Feature values are rounded here for display; silver
            retains full precision so a re-score starts from the exact inputs.
    """
    record = dict(silver_record)
    record.update({
        "fraud_score": round(float(fraud_score), 6),
        "model_version": config.MODEL_VERSION,
        "is_alert": is_alert(fraud_score, aml_flags),
        "aml_flags": [
            {"rule_id": f.rule_id, "rule_version": f.rule_version, "reason": f.reason}
            for f in aml_flags
        ],
        "aml_flag_count": len(aml_flags),
        "amount_zscore": round(float(silver_record["amount_zscore"]), 3),
        "geo_velocity_kmh": round(float(silver_record["geo_velocity_kmh"]), 1),
        "_scored_ts": datetime.now(timezone.utc).isoformat(),
    })
    return record
