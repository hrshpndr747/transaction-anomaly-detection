from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "transactions_scored.csv"

st.set_page_config(
    page_title="Transaction Anomaly Monitor",
    page_icon="🔎",
    layout="wide",
)
st.title("Streaming Transaction Anomaly Monitor")
st.caption("Milestone 1: local event simulation with rules + Isolation Forest")

if not DATA_PATH.exists():
    st.error("No data found. Run `python run_local.py` first.")
    st.stop()

df = pd.read_csv(DATA_PATH, parse_dates=["event_time"])

threshold = st.sidebar.slider(
    "Alert threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.35,
    step=0.01,
)
alerts = df[df["combined_score"] >= threshold].copy()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions", f"{len(df):,}")
c2.metric("Alerts", f"{len(alerts):,}")
c3.metric("Alert rate", f"{len(alerts) / max(len(df), 1):.2%}")
c4.metric(
    "Confirmed anomalies",
    f"{int(alerts['label_is_anomaly'].sum()):,}",
    help="Available only because this is synthetic evaluation data.",
)

st.subheader("Risk score over time")
chart_df = df.set_index("event_time")[["combined_score", "rule_score", "model_score"]]
st.line_chart(chart_df)

st.subheader("Highest-risk transactions")
columns = [
    "event_time",
    "transaction_id",
    "user_id",
    "amount",
    "merchant_category",
    "channel",
    "combined_score",
    "rule_reasons",
    "label_is_anomaly",
    "anomaly_type",
]
st.dataframe(
    alerts.sort_values("combined_score", ascending=False)[columns].head(100),
    use_container_width=True,
    hide_index=True,
)

st.subheader("Alert score distribution")
histogram = alerts["combined_score"].value_counts(bins=20).sort_index()
st.bar_chart(histogram)
