"""Interactive engine risk assessment through the FastAPI prediction endpoint."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import BAND_COLORS, api_get, api_post, badge, page_setup, readings, require, section

page_setup("Engine Risk Assessment", "Send an engine's sensor history to the API and get a scored, explained assessment")
df = readings()
require(df, "Telemetry")
info = api_get("/model/info") or {}

SENSORS = [f"s{i}" for i in range(1, 22)]
c1, c2, c3, c4 = st.columns([1.1, 1.4, 1.2, 1.3])
source = c1.selectbox("Engine pool", ["FD001 test", "FD003 test", "FD001 train (run-to-failure)",
                                      "FD002 test (unseen regimes)"])
subset, split = source.split()[0], source.split()[1]
pool = df[(df["subset"] == subset) & (df["split"] == split)]
engine = c2.selectbox("Engine", sorted(pool["engine_id"].unique()), index=30)
hist = pool[pool["engine_id"] == engine].sort_values("cycle")
max_c = int(hist["cycle"].max())
upto = c3.slider("Score at cycle", min_value=1, max_value=max_c, value=max_c,
                 help="Replays the engine's history up to this cycle, as the API would have seen it then.")
models = info.get("served_models", [])
model = c4.selectbox("Model", models, index=0) if models else None

sub = hist[hist["cycle"] <= upto]
payload = {
    "engine": {"engine_id": engine,
               "readings": sub[["cycle", "op1", "op2", "op3", *SENSORS]].to_dict(orient="records")},
    "model": model, "explain": True,
}
go_btn = st.button("Assess engine", type="primary")
if go_btn or "last_pred" in st.session_state and st.session_state.get("last_key") == (engine, upto, model):
    if go_btn:
        res, err = api_post("/predict", payload)
        st.session_state["last_pred"], st.session_state["last_err"] = res, err
        st.session_state["last_key"] = (engine, upto, model)
    res, err = st.session_state.get("last_pred"), st.session_state.get("last_err")
    if err:
        st.error(f"Prediction failed: {err}")
    elif res:
        p = res["prediction"]
        true_rul = int(sub["rul"].iloc[-1])
        l, m, r = st.columns([1.1, 1, 1.3])
        with l:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=p["failure_probability"] * 100, number={"suffix": "%"},
                title={"text": "P(failure within 30 cycles)"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": BAND_COLORS[p["risk_band"]]},
                       "threshold": {"line": {"color": "#0b2545", "width": 3}, "value": p["threshold"] * 100},
                       "steps": [{"range": [0, p["threshold"] * 50], "color": "#e6f6f4"},
                                 {"range": [p["threshold"] * 50, p["threshold"] * 100], "color": "#fdf3dc"},
                                 {"range": [p["threshold"] * 100, 100], "color": "#fbe3e6"}]}))
            gauge.update_layout(height=270, margin=dict(t=60, b=0))
            st.plotly_chart(gauge, use_container_width=True)
        with m:
            st.markdown(f"**Risk band** {badge(p['risk_band'].upper(), BAND_COLORS[p['risk_band']])}",
                        unsafe_allow_html=True)
            st.metric("Maintenance alert", "YES" if p["alert"] else "No",
                      help="Alert = probability ≥ the validation-selected threshold; schedule an inspection.")
            st.metric("Estimated RUL", f"{p['rul_estimate']:.0f} cycles", delta=f"true RUL {true_rul}",
                      delta_color="off")
            st.caption(f"Model `{p['model']}` · v{res['model_version']} · {res['latency_ms']:.0f} ms · "
                       f"{p['n_cycles']} cycles sent")
        with r:
            f = pd.DataFrame(p["top_factors"])
            if not f.empty:
                f = f.iloc[::-1]
                fig = go.Figure(go.Bar(x=f["shap"], y=f["feature"], orientation="h",
                                       marker_color=["#d1495b" if v > 0 else "#13a89e" for v in f["shap"]],
                                       text=[f"value {v:.2f}" for v in f["value"]], textposition="auto"))
                fig.update_layout(title=f"Top factors · {p['explanation_method']}", height=270,
                                  xaxis_title="← lowers risk · raises risk →")
                st.plotly_chart(fig, use_container_width=True)
        with st.expander("Raw API response"):
            st.json(res)

section("Sensor history sent to the model")
shown = st.multiselect("Sensors", SENSORS, default=["s4", "s11", "s12", "s15"])
long = sub.melt(id_vars="cycle", value_vars=shown, var_name="sensor")
fig = px.line(long, x="cycle", y="value", color="sensor", facet_row="sensor", height=120 * max(len(shown), 1) + 60)
fig.update_yaxes(matches=None, title="")
fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
fig.add_vrect(x0=max(1, upto - 29), x1=upto, fillcolor="#1f6feb", opacity=0.07, line_width=0)
st.plotly_chart(fig, use_container_width=True)
st.caption("Shaded: the 30-cycle window the models read. Earlier cycles are sent too; the API keeps only the window.")
