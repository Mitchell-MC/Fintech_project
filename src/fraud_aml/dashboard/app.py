"""
Compliance analyst review dashboard (Streamlit) reading from the gold Delta table.

Default view is PII-masked (customer_name_masked) -- safe for any analyst.
The "Compliance role" unlock in the sidebar simulates row/column-level security:
entering the passphrase lets the analyst resolve a specific flagged row's masked
name back to the real customer_name by token-joining against the silver table
(full PII). In production this gate would be Unity Catalog row/column ACLs tied
to a real identity, not an app-level passphrase -- see README for that mapping.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

import json
import pandas as pd
import streamlit as st

from fraud_aml import config
from fraud_aml.lakehouse import tables as lake
from fraud_aml.dashboard.theme import inject_theme

st.set_page_config(page_title="Fraud & AML Compliance Review", layout="wide")
inject_theme()


@st.cache_data(ttl=5)
def load_gold():
    try:
        return lake.read_gold()
    except Exception:
        return pd.DataFrame()


def kpi_row(df: pd.DataFrame):
    total = len(df)
    alerts = int(df["is_alert"].sum()) if total else 0
    fraud_alerts = int((df["fraud_score"] >= config.FRAUD_SCORE_ALERT_THRESHOLD).sum()) if total else 0
    aml_alerts = int((df["aml_flag_count"] > 0).sum()) if total else 0
    alert_rate = alerts / total if total else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Transactions scored", f"{total:,}")
    c2.metric("Total alerts", f"{alerts:,}")
    c3.metric("Fraud-score alerts", f"{fraud_alerts:,}")
    c4.metric("AML rule alerts", f"{aml_alerts:,}")
    c5.metric("Alert rate", f"{alert_rate:.2%}")


def detection_recall_panel(df: pd.DataFrame):
    """Ground-truth injected patterns vs. what the pipeline actually caught --
    only meaningful because this is a simulator that knows what it injected."""
    if "is_fraud" not in df.columns or df.empty:
        return
    truly_fraud = df[df["is_fraud"] == 1]
    truly_aml = df[df["is_aml_pattern"] == 1]
    if len(truly_fraud) == 0 and len(truly_aml) == 0:
        return
    st.subheader("Live detection recall vs. injected ground truth")
    col1, col2 = st.columns(2)
    with col1:
        if len(truly_fraud):
            caught = (truly_fraud["fraud_score"] >= config.FRAUD_SCORE_ALERT_THRESHOLD).sum()
            st.metric("Fraud episodes caught by model", f"{caught}/{len(truly_fraud)}",
                      help="Rows the simulator injected as is_fraud=1 that the model also scored >= threshold")
    with col2:
        if len(truly_aml):
            caught = (truly_aml["aml_flag_count"] > 0).sum()
            st.metric("Structuring episodes caught by rules", f"{caught}/{len(truly_aml)}",
                      help="Rows the simulator injected as is_aml_pattern=1 that the AML rule engine also flagged")


def alert_queue(df: pd.DataFrame, reveal_pii: bool):
    st.subheader("Flagged transaction queue")
    alerts = df[df["is_alert"] == True].copy()  # noqa: E712
    if alerts.empty:
        st.info("No alerts yet. Start the producer + consumer to generate live traffic.")
        return

    min_score = st.slider("Minimum fraud score", 0.0, 1.0, 0.0, 0.05)
    channel_filter = st.multiselect("Channel", sorted(alerts["channel"].unique()), default=list(alerts["channel"].unique()))
    alerts = alerts[(alerts["fraud_score"] >= min_score) & (alerts["channel"].isin(channel_filter))]

    def _reasons(flags_json):
        try:
            flags = json.loads(flags_json) if isinstance(flags_json, str) else flags_json
        except (json.JSONDecodeError, TypeError):
            flags = []
        return "; ".join(f"[{f['rule_id']}] {f['reason']}" for f in flags) if flags else ""

    alerts["aml_reasons"] = alerts["aml_flags_json"].apply(_reasons)
    display_cols = [
        "event_ts", "transaction_id", "account_id",
        "customer_name_masked" if not reveal_pii else "customer_name_masked",
        "amount", "channel", "merchant_category", "geo_country",
        "fraud_score", "velocity_count_10min", "geo_velocity_kmh", "is_new_device",
        "aml_flag_count", "aml_reasons",
    ]
    display_cols = [c for c in display_cols if c in alerts.columns]
    alerts_sorted = alerts.sort_values("fraud_score", ascending=False)
    st.dataframe(alerts_sorted[display_cols], use_container_width=True, height=420)

    if reveal_pii:
        st.markdown("#### Compliance PII lookup")
        selected_txn = st.selectbox("Select transaction_id to resolve identity", alerts_sorted["transaction_id"].tolist())
        row = alerts_sorted[alerts_sorted["transaction_id"] == selected_txn].iloc[0]
        silver_match = lake.read_silver_by_token(row["customer_name_token"])
        if not silver_match.empty:
            st.warning(f"Resolved identity (compliance-role access): **{silver_match.iloc[0]['customer_name']}**")
        else:
            st.write("No silver-layer match found.")


def main():
    st.title("Fraud & AML Real-Time Compliance Review")
    st.caption(
        "Reads the gold `fact_transaction_risk` Delta table populated by the streaming consumer. "
        "PII is masked by default; unlock compliance access in the sidebar to resolve a flagged row's identity."
    )

    with st.sidebar:
        st.header("Access control")
        passphrase = st.text_input("Compliance role passphrase", type="password")
        reveal_pii = passphrase == config.COMPLIANCE_ROLE_PASSPHRASE
        st.caption("PII resolution unlocked" if reveal_pii else "General analyst view (PII masked)")
        st.divider()
        if st.button("Refresh data"):
            st.cache_data.clear()

    df = load_gold()
    if df.empty:
        st.info("No data in the gold layer yet. Run the producer and consumer, then refresh.")
        return

    kpi_row(df)
    detection_recall_panel(df)
    st.divider()
    alert_queue(df, reveal_pii)


if __name__ == "__main__":
    main()
