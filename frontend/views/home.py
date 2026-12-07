"""Fleet Command Center: current risk across the monitored (official test) fleet."""
import numpy as np
import plotly.express as px
import streamlit as st
from common import BAND_COLORS, kpi, load_json, load_parquet, page_setup, require, section

page_setup("Fleet Command Center", "Failure-within-30-cycles risk for every monitored engine, scored by the champion model")

manifest = load_json("manifest.json")
preds = load_parquet("artifacts/metrics/test_predictions.parquet")
require(manifest, "Model manifest")
require(preds, "Test-fleet predictions")
champ = manifest["champion"]
thr = manifest["thresholds"][champ]
col = f"p_{champ}"

latest = preds.loc[preds.groupby("engine_id")["cycle"].idxmax()].copy()
latest["p"] = latest[col]
latest["band"] = np.select([latest["p"] >= max(thr, 0.8), latest["p"] >= thr, latest["p"] >= thr / 2],
                           ["critical", "high", "elevated"], "low")
tm = manifest["test_metrics"][champ]

c = st.columns(5)
kpi(c[0], "Engines monitored", f"{latest['engine_id'].nunique()}", "NASA FD001 + FD003 test fleet")
kpi(c[1], "Active alerts", f"{int((latest['p'] >= thr).sum())}", f"threshold {thr:.3f} (cost-optimised)")
kpi(c[2], "Truly in window", f"{int(latest['label'].sum())}", "ground truth at last observed cycle")
kpi(c[3], "Champion model", champ.replace("_", " "), f"version {manifest['model_version']}")
kpi(c[4], "Test PR-AUC", f"{tm['pr_auc']:.3f}", f"recall {tm['recall']:.3f} · precision {tm['precision']:.3f}")

st.write("")
left, right = st.columns([1.35, 1])
with left:
    section("Risk map — failure probability vs. estimated RUL")
    fig = px.scatter(latest, x="rul_pred", y="p", color="band", color_discrete_map=BAND_COLORS,
                     hover_data={"engine_id": True, "cycle": True, "rul": True, "p": ":.3f", "rul_pred": ":.0f"},
                     labels={"rul_pred": "Estimated RUL (cycles)", "p": "P(failure ≤ 30 cycles)", "band": "Risk band"},
                     category_orders={"band": ["critical", "high", "elevated", "low"]})
    fig.add_hline(y=thr, line_dash="dash", line_color="#d1495b", annotation_text="alert threshold")
    fig.update_traces(marker=dict(size=9, line=dict(width=0.5, color="white")))
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
with right:
    section("Risk band distribution")
    counts = latest["band"].value_counts().reindex(["critical", "high", "elevated", "low"]).fillna(0)
    fig = px.bar(x=counts.index, y=counts.values, color=counts.index, color_discrete_map=BAND_COLORS,
                 labels={"x": "", "y": "Engines"})
    fig.update_layout(showlegend=False, height=200)
    st.plotly_chart(fig, use_container_width=True)
    section("Alert outcome at last observed cycle")
    tp = int(((latest["p"] >= thr) & (latest["label"] == 1)).sum())
    fp = int(((latest["p"] >= thr) & (latest["label"] == 0)).sum())
    fn = int(((latest["p"] < thr) & (latest["label"] == 1)).sum())
    st.markdown(f'<div class="note">Correct alerts: <b>{tp}</b> · Early/false alerts: <b>{fp}</b> · '
                f'Missed in-window engines: <b>{fn}</b><br>Ground truth comes from NASA\'s published RUL '
                f'for each truncated test trajectory.</div>', unsafe_allow_html=True)

section("Engines requiring attention")
top = latest.sort_values("p", ascending=False).head(15)[["engine_id", "cycle", "p", "band", "rul_pred", "rul"]]
top.columns = ["Engine", "Last cycle", "P(failure ≤ 30)", "Risk band", "Estimated RUL", "True RUL"]
st.dataframe(top, hide_index=True, use_container_width=True,
             column_config={"P(failure ≤ 30)": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
                            "Estimated RUL": st.column_config.NumberColumn(format="%.0f")})
