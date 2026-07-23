"""Table-driven governance layer.

Field mappings, AML rule parameters, and lakehouse source paths are stored as
versioned (SCD2, begin_date/end_date) CSV tables under `governance/` rather than
hardcoded in Python. The pipeline reads the row effective at a transaction's
event timestamp, so a schema/threshold change is a row insert -- with an audit
trail of exactly when it took effect -- not a code change + PR + redeploy.
"""
