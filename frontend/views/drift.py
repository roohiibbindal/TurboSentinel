"""Data drift, prediction drift, realised performance and the retraining loop."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from common import ROOT, STATUS_COLORS, api_get, badge, kpi, load_json, page_setup, section
from plotly.subplots import make_subplots

page_setup("Drift Monitoring", "Weekly batches of unseen engines replayed through the monitoring job — including a real regime shift")
runs = load_json("monitoring_base.json")
decision = load_json("monitoring_decision_base.json")
retrain = load_json("retrain_report.json")
if not runs:
    st.error("No monitoring runs yet. Run: python -m src.monitoring.simulate")
    st.stop()
df = pd.DataFrame(runs)

latest = df.iloc[-1]
c = st.columns(4)
kpi(c[0], "Batches monitored", str(len(df)), f"{df['n_samples'].sum():,} scored engine-cycles")
kpi(c[1], "Latest status", latest["status"].upper(), latest["source"])
kpi(c[2], "Latest drifted features", f"{latest['n_drifted']}/{len(latest['feature_psi'])}",
    f"PSI > alert threshold · Evidently share {latest['evidently_drift_share']:.2f}")
kpi(c[3], "Retraining", "RECOMMENDED" if decision and decision["retraining_recommended"] else "not needed",
    ", ".join(decision["alerting_batches"]) if decision else "")

section("Batch timeline — data drift, prediction drift and realised performance")
fig = make_subplots(rows=1, cols=3, subplot_titles=("Share of drifted features", "Prediction PSI",
                                                    "Realised PR-AUC / recall"))
colors = [STATUS_COLORS[s] for s in df["status"]]
fig.add_trace(go.Bar(x=df["batch_name"], y=df["drift_share"], marker_color=colors, name="drift share",
                     hovertext=df["source"]), 1, 1)
fig.add_trace(go.Bar(x=df["batch_name"], y=df["prediction_psi"], marker_color=colors, name="prediction PSI"), 1, 2)
fig.add_hline(y=0.25, line_dash="dash", line_color="#d1495b", row=1, col=2)
fig.add_trace(go.Scatter(x=df["batch_name"], y=df["pr_auc"], mode="lines+markers", name="PR-AUC"), 1, 3)
fig.add_trace(go.Scatter(x=df["batch_name"], y=df["recall"], mode="lines+markers", name="recall"), 1, 3)
fig.update_layout(height=360, showlegend=False)
st.plotly_chart(fig, use_container_width=True)
tbl = df[["batch_name", "source", "n_samples", "status", "drift_share", "evidently_drift_share", "mean_psi",
          "prediction_psi", "mean_prediction", "alert_rate", "pr_auc", "recall"]]
st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns if tbl[c].dtype.kind == "f"})
             .map(lambda v: f"color: {STATUS_COLORS.get(v, '')}; font-weight:600" if v in STATUS_COLORS else "",
                  subset=["status"]), hide_index=True, use_container_width=True)

section("Per-feature PSI heatmap (top-20 SHAP features)")
psi = pd.DataFrame({r["batch_name"]: r["feature_psi"] for r in runs})
fig = go.Figure(go.Heatmap(z=psi.values, x=psi.columns, y=psi.index, colorscale="YlOrRd", zmin=0, zmax=1,
                           colorbar=dict(title="PSI")))
fig.update_layout(height=520)
st.plotly_chart(fig, use_container_width=True)

if retrain:
    section("Drift-triggered retraining — champion vs. challenger (transfer learning)")
    g = retrain["gate"]
    st.markdown(f"Challenger **{g['challenger']}** · gate "
                f"{badge('PASSED', '#13a89e') if g['passed'] else badge('FAILED', '#d1495b')} · "
                f"promoted: **{retrain['promoted']}** · regimes learned: **{retrain['regimes']}**",
                unsafe_allow_html=True)
    rows = []
    for name, sets in retrain["results"].items():
        for s, m in sets.items():
            rows.append({"model": name, "set": s, "PR-AUC": m["pr_auc"], "recall": m["recall"],
                         "precision": m["precision"]})
    rdf = pd.DataFrame(rows)
    l, r = st.columns([1.2, 1])
    fig = go.Figure()
    for name, gdf in rdf.groupby("model"):
        fig.add_trace(go.Bar(x=gdf["set"], y=gdf["PR-AUC"], name=name))
    fig.update_layout(barmode="group", height=380, title="PR-AUC by evaluation set", yaxis_range=[0, 1])
    l.plotly_chart(fig, use_container_width=True)
    tl = retrain["transfer_learning"]
    fig = go.Figure([go.Scatter(y=tl["transfer_history"]["val_pr_auc"], name="fine-tuned from base LSTM"),
                     go.Scatter(y=tl["scratch_history"]["val_pr_auc"], name="trained from scratch")])
    fig.update_layout(height=380, title="LSTM: transfer learning vs from scratch", xaxis_title="epoch",
                      yaxis_title="validation PR-AUC (both domains)")
    r.plotly_chart(fig, use_container_width=True)
    st.dataframe(rdf.pivot_table(index="model", columns="set", values="PR-AUC").round(4), use_container_width=True)

section("Live prediction monitoring (from the API's prediction log)")
live = api_get("/monitoring/predictions", window=500)
if live and live.get("n_predictions"):
    k = st.columns(5)
    kpi(k[0], "Predictions (window)", str(live["n_predictions"]), "most recent")
    kpi(k[1], "Prediction PSI", str(live["prediction_psi"]), f"status: {live['status']}")
    kpi(k[2], "Mean probability", f"{live['mean_probability']:.3f}", f"reference {live['reference_mean_probability']}")
    kpi(k[3], "Alert rate", f"{live['alert_rate']:.1%}", "share of served predictions")
    kpi(k[4], "Latency p95", f"{live['latency_ms_p95']:.0f} ms", f"p50 {live['latency_ms_p50']:.0f} ms")
else:
    st.info("No served predictions logged yet — score engines on the Engine Risk Assessment page.")

section("Evidently data-drift report")
reports = sorted((ROOT / "reports" / "monitoring").glob("evidently_base_*.html"))
if reports:
    pick = st.selectbox("Batch", [p.stem.replace("evidently_base_", "") for p in reports], index=len(reports) - 1)
    html = (ROOT / "reports" / "monitoring" / f"evidently_base_{pick}.html").read_text(encoding="utf-8")
    components.html(html, height=900, scrolling=True)
