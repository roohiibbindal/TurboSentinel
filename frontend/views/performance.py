"""Champion performance: threshold economics, confusion matrix, curves, RUL accuracy."""
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import kpi, load_json, load_parquet, page_setup, require, section
from sklearn.calibration import calibration_curve

page_setup("Model Performance", "How the served model behaves on 200 unseen NASA test engines")
manifest = load_json("manifest.json")
preds = load_parquet("artifacts/metrics/test_predictions.parquet")
hist = load_json("histories.json")
rul = load_json("rul_metrics.json")
require(preds, "Test predictions")
models = [c[2:] for c in preds.columns if c.startswith("p_")]
champ = manifest["champion"]
model = st.selectbox("Model", models, index=models.index(champ))
p, y = preds[f"p_{model}"].to_numpy(), preds["label"].to_numpy()
default_thr = float(manifest["thresholds"][model])

section("Threshold explorer — the business trade-off")
c1, c2 = st.columns([1, 2.4])
thr = c1.slider("Alert threshold", 0.0, 1.0, float(round(default_thr, 3)), 0.005)
c_fn = c1.number_input("Cost of a missed failure (relative)", 1.0, 100.0, 10.0)
c_fp = c1.number_input("Cost of an unnecessary inspection", 0.1, 10.0, 1.0)
yhat = p >= thr
tp, fp = int(((y == 1) & yhat).sum()), int(((y == 0) & yhat).sum())
fn, tn = int(((y == 1) & ~yhat).sum()), int(((y == 0) & ~yhat).sum())
prec = tp / max(tp + fp, 1)
rec = tp / max(tp + fn, 1)
c1.markdown(f"Validation-selected threshold: **{default_thr:.3f}**")
with c2:
    k = st.columns(4)
    kpi(k[0], "Recall", f"{rec:.3f}", f"{tp} of {tp + fn} in-window cycles caught")
    kpi(k[1], "Precision", f"{prec:.3f}", f"{fp} false alerts")
    kpi(k[2], "F1", f"{2 * prec * rec / max(prec + rec, 1e-9):.3f}", "cycle level")
    kpi(k[3], "Expected cost", f"{c_fn * fn + c_fp * fp:,.0f}", "relative units")
    grid = np.linspace(0.01, 0.99, 99)
    costs = [c_fn * ((y == 1) & (p < t)).sum() + c_fp * ((y == 0) & (p >= t)).sum() for t in grid]
    fig = go.Figure(go.Scatter(x=grid, y=costs, mode="lines", line_color="#1f6feb"))
    fig.add_vline(x=thr, line_dash="dash", line_color="#d1495b")
    fig.update_layout(height=240, title="Expected cost vs threshold (test fleet)", xaxis_title="threshold",
                      yaxis_title="cost")
    st.plotly_chart(fig, use_container_width=True)

l, m, r = st.columns(3)
with l:
    section("Confusion matrix")
    z = [[tn, fp], [fn, tp]]
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted healthy", "Predicted alert"], y=["RUL > 30", "RUL ≤ 30"],
                               colorscale="Blues", showscale=False, text=[[f"{v:,}" for v in row] for row in z],
                               texttemplate="%{text}", textfont={"size": 18}))
    fig.update_layout(height=330, yaxis_autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)
with m:
    section("Calibration (reliability)")
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig = go.Figure([go.Scatter(x=mean, y=frac, mode="lines+markers", name=model),
                     go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="grey"), name="perfect")])
    fig.update_layout(height=330, xaxis_title="mean predicted", yaxis_title="observed rate")
    st.plotly_chart(fig, use_container_width=True)
with r:
    section("Alert lead time per engine")
    d = preds.assign(alert=yhat)
    lead = [int(g.loc[g["alert"], "rul"].max()) for _, g in d[d["rul"] <= 30].groupby("engine_id") if g["alert"].any()]
    n_win = d[d["rul"] <= 30]["engine_id"].nunique()
    fig = px.histogram(x=lead, nbins=16, labels={"x": "RUL at first in-window alert"})
    fig.update_layout(height=330, title=f"{len(lead)}/{n_win} engines alerted inside the window")
    st.plotly_chart(fig, use_container_width=True)

section("Risk trajectory of individual engines")
eng_ids = preds.loc[preds["rul"] <= 30, "engine_id"].unique().tolist()
sel = st.multiselect("Engines that entered the failure window", eng_ids, default=eng_ids[:5])
traj = preds[preds["engine_id"].isin(sel)]
fig = px.line(traj, x="rul", y=f"p_{model}", color="engine_id", labels={"rul": "True RUL (cycles)",
                                                                         f"p_{model}": "P(failure ≤ 30)"})
fig.update_xaxes(autorange="reversed")
fig.add_hline(y=thr, line_dash="dash", line_color="#d1495b")
fig.add_vline(x=30, line_dash="dot", line_color="#6b7785")
fig.update_layout(height=380)
st.plotly_chart(fig, use_container_width=True)

section("Learning curves")
cols = st.columns(3)
for col, name in zip(cols, ["lstm_attention", "temporal_cnn", "lightgbm_optuna"], strict=True):
    h = (hist or {}).get(name)
    if not h:
        continue
    fig = go.Figure()
    if "train_loss" in h:
        fig.add_trace(go.Scatter(y=h["train_loss"], name="train BCE"))
        fig.add_trace(go.Scatter(y=h["val_loss"], name="val BCE"))
        fig.add_trace(go.Scatter(y=h["val_pr_auc"], name="val PR-AUC", yaxis="y2", line=dict(dash="dot")))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="PR-AUC"), xaxis_title="epoch")
    else:
        fig.add_trace(go.Scatter(y=h["train_logloss"], name="train logloss"))
        fig.add_trace(go.Scatter(y=h["val_logloss"], name="val logloss"))
        fig.update_layout(xaxis_title="boosting iteration")
    fig.update_layout(title=name, height=320, legend=dict(orientation="h", y=-0.3))
    col.plotly_chart(fig, use_container_width=True)

if rul:
    section("Remaining-useful-life regressor (LightGBM, RUL capped at 125)")
    k = st.columns(4)
    kpi(k[0], "RMSE · last cycle", f"{rul['last_cycle_official']['rmse']:.2f}", "200 test engines (official protocol)")
    kpi(k[1], "RMSE · FD001", f"{rul['last_cycle_FD001']['rmse']:.2f}", "100 engines")
    kpi(k[2], "RMSE · FD003", f"{rul['last_cycle_FD003']['rmse']:.2f}", "100 engines")
    kpi(k[3], "PHM08 score", f"{rul['last_cycle_official']['nasa_score']:.0f}", "lower is better")
    last = preds.loc[preds.groupby("engine_id")["cycle"].idxmax()]
    fig = px.scatter(last, x="rul", y="rul_pred", color="subset", labels={"rul": "True RUL", "rul_pred": "Predicted RUL"})
    fig.add_trace(go.Scatter(x=[0, 150], y=[0, 150], mode="lines", line=dict(dash="dash", color="grey"),
                             showlegend=False))
    fig.update_layout(height=380, title="Predicted vs true RUL at each engine's last observed cycle")
    st.plotly_chart(fig, use_container_width=True)
