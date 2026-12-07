"""Dataset analytics and EDA (interactive)."""
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import ROOT, api_get, kpi, page_setup, readings, require, section

page_setup("Dataset Analytics", "NASA C-MAPSS turbofan run-to-failure telemetry — quality, structure and degradation signals")
df = readings()
require(df, "Labelled telemetry (data/interim/cmapss_labelled.parquet)")
dq_path = ROOT / "reports" / "data_quality.json"
dq = json.loads(dq_path.read_text()) if dq_path.exists() else {}

c = st.columns(5)
kpi(c[0], "Readings", f"{len(df):,}", "engine-cycles")
kpi(c[1], "Engines", f"{df['engine_id'].nunique():,}", "4 subsets × train/test")
kpi(c[2], "Missing values", f"{dq.get('missing_values_total', 0)}", "after schema validation")
kpi(c[3], "Duplicate cycles", f"{dq.get('duplicate_engine_cycles', 0)}", "engine × cycle key")
kpi(c[4], "In-window share", f"{df['label'].mean():.1%}", "cycles with RUL ≤ 30")

section("Fleet summary (aggregated in SQL by the API)")
fleet = api_get("/fleet/summary")
if fleet:
    st.dataframe(pd.DataFrame(fleet), hide_index=True, use_container_width=True)
else:
    st.caption("API unavailable — showing the same aggregation computed locally.")
    st.dataframe(df.groupby(["subset", "split"]).agg(engines=("engine_id", "nunique"), readings=("cycle", "size"),
                                                     in_window_rate=("label", "mean")).reset_index(),
                 hide_index=True, use_container_width=True)

tab1, tab2, tab3, tab4 = st.tabs(["Degradation trajectories", "Lifetimes", "Operating regimes", "Correlation & quality"])
sensors = [f"s{i}" for i in range(1, 22)]
with tab1:
    l, r = st.columns([1, 3])
    subset = l.selectbox("Subset", ["FD001", "FD003", "FD002", "FD004"])
    pool = df[(df["subset"] == subset) & (df["split"] == "train")]
    engines = sorted(pool["engine_id"].unique())
    chosen = l.multiselect("Engines", engines, default=engines[:6])
    sensor = l.selectbox("Sensor", sensors, index=10)
    part = pool[pool["engine_id"].isin(chosen)]
    fig = px.line(part, x="rul", y=sensor, color="engine_id", labels={"rul": "Remaining useful life (cycles)"},
                  title=f"{sensor} as engines approach failure ({subset}, run-to-failure)")
    fig.update_xaxes(autorange="reversed")
    fig.add_vrect(x0=30, x1=0, fillcolor="#d1495b", opacity=0.08, line_width=0,
                  annotation_text="30-cycle failure window", annotation_position="top left")
    fig.update_layout(height=460)
    r.plotly_chart(fig, use_container_width=True)
with tab2:
    life = df[df["split"] == "train"].groupby(["subset", "engine_id"])["max_cycle"].first().reset_index()
    fig = px.histogram(life, x="max_cycle", color="subset", nbins=40, barmode="overlay", opacity=0.6,
                       labels={"max_cycle": "Cycles to failure"}, title="Run-to-failure lifetime distribution")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(life.groupby("subset")["max_cycle"].describe().round(1), use_container_width=True)
with tab3:
    samp = df[df["split"] == "train"].sample(12000, random_state=0)
    fig = px.scatter_3d(samp, x="op1", y="op2", z="op3", color="subset", opacity=0.6,
                        title="Operating settings — FD001/FD003 fly one regime, FD002/FD004 six")
    fig.update_traces(marker=dict(size=2.5))
    fig.update_layout(height=520)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="note">The base model is trained on the single-regime subsets. The six-regime '
                'subsets are held back and replayed by the monitoring job as a real covariate shift.</div>',
                unsafe_allow_html=True)
with tab4:
    base = df[(df["split"] == "train") & df["subset"].isin(["FD001", "FD003"])]
    keep = [s for s in sensors if base[s].std() > 1e-6]
    corr = base[keep + ["rul"]].assign(rul=base["rul"].clip(upper=125)).corr(method="spearman")
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorscale="RdBu_r", zmin=-1, zmax=1))
    fig.update_layout(title="Spearman correlation (FD001+FD003 train, RUL capped at 125)", height=560)
    st.plotly_chart(fig, use_container_width=True)
    stats = base[sensors].agg(["mean", "std", "min", "max"]).T
    stats["constant"] = stats["std"] < 1e-6
    stats["iqr3_outliers"] = [dq.get("iqr3_outliers_by_column", {}).get(s, 0) for s in sensors]
    st.dataframe(stats.round(4), use_container_width=True)
    st.caption("IQR×3 outlier counts are over all four subsets; regime changes in FD002/FD004 inflate them, which is "
               "why preprocessing standardises per operating regime before winsorising.")
