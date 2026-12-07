"""ML vs DL model comparison."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import FAMILY_COLORS, kpi, load_json, page_setup, require, section

page_setup("Model Comparison", "Baselines vs. traditional ML vs. deep learning — identical splits, thresholds chosen on validation")
rows = load_json("model_comparison.json")
details = load_json("evaluation_details.json")
manifest = load_json("manifest.json")
require(rows, "Model comparison")
df = pd.DataFrame(rows)
champ = manifest["champion"]

best_ml = df[df.family == "ml"].sort_values("val_pr_auc", ascending=False).iloc[0]
best_dl = df[df.family == "dl"].sort_values("val_pr_auc", ascending=False).iloc[0]
base = df[df.model == "logistic_regression"].iloc[0]
c = st.columns(4)
kpi(c[0], "Champion", champ.replace("_", " "), "highest val PR-AUC (parsimony tie-break)")
kpi(c[1], "Best ML · test PR-AUC", f"{best_ml.test_pr_auc:.3f}", best_ml.model)
kpi(c[2], "Best DL · test PR-AUC", f"{best_dl.test_pr_auc:.3f}", best_dl.model)
kpi(c[3], "Logistic baseline · test PR-AUC", f"{base.test_pr_auc:.3f}", "strong linear reference")

section("Leaderboard (sorted by validation PR-AUC — the selection metric)")
show = df[["model", "family", "val_pr_auc", "test_pr_auc", "test_pr_auc_ci95", "test_roc_auc", "test_f1",
           "test_precision", "test_recall", "false_alarm_engine_rate", "train_seconds", "infer_ms_per_1k"]]
st.dataframe(show.style.format({c: "{:.4f}" for c in show.columns if show[c].dtype.kind == "f"})
             .highlight_max(subset=["val_pr_auc", "test_pr_auc", "test_f1"], color="#d8f3ee"),
             hide_index=True, use_container_width=True)

l, r = st.columns(2)
with l:
    section("Test PR-AUC with 95% engine-bootstrap CI")
    d = df[~df.model.isin(["dummy_prior", "age_only_logreg"])].copy()
    d["lo"] = d["test_pr_auc_ci95"].str.strip("[]").str.split(",").str[0].astype(float)
    d["hi"] = d["test_pr_auc_ci95"].str.strip("[]").str.split(",").str[1].astype(float)
    d = d.sort_values("test_pr_auc")
    fig = go.Figure()
    for fam, g in d.groupby("family"):
        fig.add_trace(go.Bar(y=g["model"], x=g["test_pr_auc"], orientation="h", name=fam,
                             marker_color=FAMILY_COLORS[fam],
                             error_x=dict(type="data", symmetric=False, array=g["hi"] - g["test_pr_auc"],
                                          arrayminus=g["test_pr_auc"] - g["lo"])))
    fig.update_layout(height=420, xaxis_title="PR-AUC", barmode="overlay",
                      xaxis_range=[max(0, d["lo"].min() - 0.05), 1])
    st.plotly_chart(fig, use_container_width=True)
with r:
    section("Accuracy vs. cost: training time and inference latency")
    fig = px.scatter(df[~df.model.isin(["dummy_prior", "age_only_logreg"])], x="train_seconds", y="test_pr_auc", size="infer_ms_per_1k",
                     color="family", color_discrete_map=FAMILY_COLORS, text="model", log_x=True,
                     labels={"train_seconds": "Training time (s, log)", "test_pr_auc": "Test PR-AUC"})
    fig.update_traces(textposition="top center", textfont_size=10)
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

section("ROC and precision–recall curves (official test fleet)")
names = st.multiselect("Models", list(details.keys()),
                       default=[n for n in ["logistic_regression", "lightgbm_optuna", "xgboost", "lstm_attention",
                                            "temporal_cnn", "ensemble_lgbm_lstm"] if n in details])
l, r = st.columns(2)
roc, pr = go.Figure(), go.Figure()
for n in names:
    cv = details[n]["curves"]
    roc.add_trace(go.Scatter(x=cv["fpr"], y=cv["tpr"], name=f"{n} ({details[n]['test']['roc_auc']:.3f})", mode="lines"))
    pr.add_trace(go.Scatter(x=cv["recall"], y=cv["precision"], name=f"{n} ({details[n]['test']['pr_auc']:.3f})",
                            mode="lines"))
roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="grey"), showlegend=False))
roc.update_layout(title="ROC", xaxis_title="False positive rate", yaxis_title="True positive rate", height=420)
pr.update_layout(title="Precision–Recall", xaxis_title="Recall", yaxis_title="Precision", height=420)
l.plotly_chart(roc, use_container_width=True)
r.plotly_chart(pr, use_container_width=True)

optuna = load_json("optuna_trials.json")
if optuna:
    section("Hyper-parameter optimisation (Optuna TPE, objective = validation PR-AUC)")
    l, r = st.columns(2)
    for col, key in ((l, "lightgbm"), (r, "lstm")):
        t = pd.DataFrame(optuna[key]["trials"]).dropna(subset=["value"])
        t["best_so_far"] = t["value"].cummax()
        fig = go.Figure([go.Scatter(x=t["number"], y=t["value"], mode="markers", name="trial"),
                         go.Scatter(x=t["number"], y=t["best_so_far"], mode="lines", name="best so far")])
        fig.update_layout(title=f"{key}: {len(t)} trials · best {optuna[key]['best_value']:.4f}",
                          xaxis_title="trial", yaxis_title="val PR-AUC", height=330)
        col.plotly_chart(fig, use_container_width=True)
        col.json(optuna[key]["best_params"], expanded=False)
