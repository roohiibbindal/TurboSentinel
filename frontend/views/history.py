"""Prediction history served by the API (persisted in SQL)."""
import pandas as pd
import plotly.express as px
import streamlit as st
from common import BAND_COLORS, api_get, kpi, page_setup, section

page_setup("Prediction History", "Every prediction served by the API, read back from the predictions table")
limit = st.select_slider("Rows", [50, 100, 250, 500, 1000, 5000], value=500)
rows = api_get("/predictions", limit=limit)
if not rows:
    st.info("No predictions logged yet. Use the Engine Risk Assessment page or POST /api/v1/predict.")
    st.stop()
df = pd.DataFrame(rows)
df["created_at"] = pd.to_datetime(df["created_at"], utc=True, format="mixed")

c = st.columns(4)
kpi(c[0], "Predictions", f"{len(df):,}", "in view")
kpi(c[1], "Engines", f"{df['engine_id'].nunique():,}", "distinct")
kpi(c[2], "Alert rate", f"{df['alert'].mean():.1%}", "share flagged")
kpi(c[3], "Median latency", f"{df['latency_ms'].median():.0f} ms", "per engine, server side")

l, r = st.columns(2)
with l:
    section("Probability over time")
    fig = px.scatter(df, x="created_at", y="failure_probability", color="risk_band", color_discrete_map=BAND_COLORS,
                     hover_data=["engine_id", "model_name", "last_cycle"])
    fig.update_layout(height=340)
    st.plotly_chart(fig, use_container_width=True)
with r:
    section("Served models and risk bands")
    fig = px.histogram(df, x="model_name", color="risk_band", color_discrete_map=BAND_COLORS, barmode="stack")
    fig.update_layout(height=340)
    st.plotly_chart(fig, use_container_width=True)

section("Log")
q = st.text_input("Filter by engine id")
view = df[df["engine_id"].str.contains(q, case=False)] if q else df
st.dataframe(view[["id", "created_at", "engine_id", "model_name", "model_version", "last_cycle",
                   "failure_probability", "alert", "risk_band", "rul_estimate", "latency_ms", "requested_by"]],
             hide_index=True, use_container_width=True)
st.download_button("Download CSV", view.to_csv(index=False), "predictions.csv", "text/csv")
