"""Global and local explainability (SHAP)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import load_json, load_parquet, page_setup, require, section

page_setup("Explainability", "SHAP attributions on a 2,000-cycle sample of the official test fleet")
manifest = load_json("manifest.json") or {}
options = {"Logistic regression — exact linear SHAP": "_logistic_regression",
           "LightGBM — TreeSHAP": ""}
default = 0 if manifest.get("champion") == "logistic_regression" else 1
choice = st.radio("Model", list(options), index=default, horizontal=True,
                  help="The champion is selected on validation PR-AUC; both views use the same engine-cycles.")
suffix = options[choice]
sv = load_parquet(f"artifacts/metrics/shap_values_sample{suffix}.parquet")
fx = load_parquet("artifacts/metrics/shap_features_sample.parquet")
imp = load_json(f"shap_global_importance{suffix}.json")
require(sv, "SHAP values")
imp = pd.Series(imp).sort_values(ascending=False)

st.markdown('<div class="note">SHAP values are in log-odds. Positive values push an engine toward a '
            '“fails within 30 cycles” alert. Feature names read <code>sensor_statistic</code>; '
            'e.g. <code>s11_ewm</code> = exponentially weighted mean of HPC static pressure (s11) '
            'over the 30-cycle window.</div>', unsafe_allow_html=True)

l, r = st.columns([1, 1.4])
with l:
    section("Global importance — mean |SHAP|")
    top = imp.head(20).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color="#1f6feb"))
    fig.update_layout(height=560, xaxis_title="mean |SHAP|")
    st.plotly_chart(fig, use_container_width=True)
with r:
    section("Beeswarm — direction and spread of each feature's effect")
    feats = imp.head(12).index.tolist()
    rng = np.random.default_rng(0)
    rows = []
    for i, f in enumerate(feats):
        v = fx[f].to_numpy()
        z = (v - np.nanpercentile(v, 5)) / (np.nanpercentile(v, 95) - np.nanpercentile(v, 5) + 1e-9)
        rows.append(pd.DataFrame({"feature": f, "shap": sv[f], "y": len(feats) - i + rng.uniform(-0.3, 0.3, len(v)),
                                  "feature value (scaled)": np.clip(z, 0, 1)}))
    bees = pd.concat(rows)
    fig = px.scatter(bees, x="shap", y="y", color="feature value (scaled)", color_continuous_scale="RdBu_r",
                     hover_data={"feature": True, "y": False})
    fig.update_traces(marker=dict(size=4, opacity=0.7))
    fig.update_yaxes(tickvals=list(range(len(feats), 0, -1)), ticktext=feats, title="")
    fig.add_vline(x=0, line_color="#6b7785")
    fig.update_layout(height=560, xaxis_title="SHAP value (log-odds)")
    st.plotly_chart(fig, use_container_width=True)

section("Dependence — how one feature's value maps to its contribution")
c1, c2 = st.columns([1, 3])
f = c1.selectbox("Feature", imp.index.tolist()[:30])
color_by = c1.selectbox("Colour by", ["age_cycles"] + [x for x in imp.index[:10] if x != f])
d = pd.DataFrame({f: fx[f], "SHAP": sv[f], color_by: fx[color_by]})
fig = px.scatter(d, x=f, y="SHAP", color=color_by, color_continuous_scale="Viridis", opacity=0.7)
fig.update_layout(height=420)
c2.plotly_chart(fig, use_container_width=True)

section("Static report figures")
from common import FIGURES  # noqa: E402

cols = st.columns(2)
for col, name in zip(cols, ["shap_summary.png", "shap_global_importance_logistic_regression.png"], strict=True):
    p = FIGURES / name
    if p.exists():
        col.image(str(p), use_container_width=True)
