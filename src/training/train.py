"""Train, evaluate, compare, explain and register all models.

Run:  python -m src.training.train [--quick]

Artifacts:
    artifacts/models/      serialised models + manifest.json (served by the API)
    artifacts/metrics/     comparison table, curves, histories, SHAP sample, test predictions
    reports/figures/       PNG evaluation plots
    mlruns/ + mlflow.db    MLflow experiment tracking and model registry
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import UTC, datetime

import joblib
import mlflow
import numpy as np
import pandas as pd
import shap

from src.evaluation import plots
from src.evaluation.metrics import (
    bootstrap_pr_auc_ci,
    classification_metrics,
    curves,
    engine_level_metrics,
    regression_metrics,
    select_champion,
    select_threshold,
)
from src.training import ml
from src.training.data import Split, load_splits
from src.training.dl import make_tcn, predict_proba, save_network, train_network, tune_lstm
from src.training.ml import FitResult
from src.training.networks import LSTMAttentionClassifier
from src.training.tracking import log_flat, setup_mlflow
from src.utils.config import Config, load_config
from src.utils.logging import get_logger
from src.utils.repro import file_sha256, get_device, set_seed

log = get_logger("training.train")


def _dl_result(name: str, model, res, va: Split, te: Split, params: dict) -> FitResult:
    p_val = predict_proba(model, va.seq)
    t0 = time.perf_counter()
    p_test = predict_proba(model, te.seq)
    ms = (time.perf_counter() - t0) * 1000 / len(te.seq) * 1000
    return FitResult(name, "dl", model, p_val, p_test, res.train_seconds, ms,
                     {**params, "best_epoch": res.best_epoch}, res.history)


def evaluate(results: list[FitResult], va: Split, te: Split, cfg: Config) -> tuple[pd.DataFrame, dict]:
    t = cfg.training
    rows, details = [], {}
    for r in results:
        thr = select_threshold(va.y, r.p_val, t.threshold_objective, t.cost_false_negative, t.cost_false_positive)
        m_val = classification_metrics(va.y, r.p_val, thr)
        m_test = classification_metrics(te.y, r.p_test, thr)
        eng = engine_level_metrics(te.meta, r.p_test, thr, cfg.labels.horizon_cycles)
        ci = bootstrap_pr_auc_ci(te.meta, te.y, r.p_test, seed=cfg.project.seed)
        m_test["pr_auc_ci_low"], m_test["pr_auc_ci_high"] = ci
        details[r.name] = {"val": m_val, "test": m_test, "engine": eng, "curves": curves(te.y, r.p_test),
                           "threshold": thr}
        rows.append({
            "model": r.name, "family": r.family,
            "val_pr_auc": m_val["pr_auc"], "test_pr_auc": m_test["pr_auc"],
            "test_pr_auc_ci95": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
            "test_roc_auc": m_test["roc_auc"], "test_f1": m_test["f1"],
            "test_precision": m_test["precision"], "test_recall": m_test["recall"],
            "test_accuracy": m_test["accuracy"], "test_brier": m_test["brier"],
            "engine_detection_rate": eng["detection_rate"],
            "median_lead_time": eng["median_lead_time_cycles"],
            "false_alarm_engine_rate": eng["false_alarm_engine_rate"],
            "threshold": thr, "train_seconds": r.train_seconds, "infer_ms_per_1k": r.infer_ms_per_1k,
        })
    table = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False).reset_index(drop=True)
    return table, details


def log_to_mlflow(results: list[FitResult], details: dict, data_hash: str, cfg: Config) -> dict[str, str]:
    run_ids = {}
    for r in results:
        with mlflow.start_run(run_name=r.name, tags={"family": r.family, "data_sha256": data_hash[:16]}) as run:
            mlflow.log_params({k: v for k, v in r.params.items() if not isinstance(v, (list, dict))})
            mlflow.log_params({"window": cfg.features.window, "horizon": cfg.labels.horizon_cycles,
                               "threshold": round(details[r.name]["threshold"], 6)})
            log_flat("val", {k: v for k, v in details[r.name]["val"].items() if k != "threshold"})
            log_flat("test", {k: v for k, v in details[r.name]["test"].items() if k != "threshold"})
            log_flat("engine", details[r.name]["engine"])
            mlflow.log_metrics({"train_seconds": r.train_seconds, "infer_ms_per_1k": r.infer_ms_per_1k})
            for key in ("train_loss", "val_loss", "val_pr_auc", "train_logloss", "val_logloss"):
                for step, v in enumerate(r.history.get(key, [])):
                    mlflow.log_metric(f"curve_{key}", float(v), step=step)
            run_ids[r.name] = run.info.run_id
    return run_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="few trials/epochs (CI smoke run)")
    args = parser.parse_args()
    cfg = load_config()
    seed = cfg.project.seed
    set_seed(seed)
    tcfg = cfg.training
    n_gbm = 3 if args.quick else tcfg.optuna_trials_gbm
    n_dl = 1 if args.quick else tcfg.optuna_trials_dl
    epochs = 2 if args.quick else tcfg.dl.epochs

    model_dir = cfg.path("artifacts/models")
    metric_dir = cfg.path("artifacts/metrics")
    fig_dir = cfg.path("reports/figures")
    for d in (model_dir, metric_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    splits = load_splits(cfg)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    data_hash = file_sha256(cfg.path(cfg.data.interim_dir) / "cmapss_labelled.parquet")
    log.info("data", extra={"train": len(tr.y), "val": len(va.y), "test": len(te.y),
                            "n_tab": tr.tab.shape[1], "seq_shape": list(tr.seq.shape), "device": get_device()})
    setup_mlflow(cfg.mlflow.experiment)

    # ------------------------------------------------------------ ML models
    results: list[FitResult] = ml.baselines(tr, va, te, seed)
    results.append(ml.random_forest(tr, va, te, seed))
    results.append(ml.hist_gradient_boosting(tr, va, te, seed))
    results.append(ml.xgboost_model(tr, va, te, seed))
    best_lgb, study = ml.tune_lightgbm(tr, va, n_gbm, seed)
    lgb_res = ml.lightgbm_model(tr, va, te, seed, best_lgb)
    results.append(lgb_res)
    optuna_log = {"lightgbm": {"best_value": study.best_value, "best_params": best_lgb,
                               "trials": [{"number": t.number, "value": t.value, **t.params} for t in study.trials]}}

    # ------------------------------------------------------------ DL models
    y_tr, y_va = tr.y.astype(np.float32), va.y.astype(np.float32)
    best_lstm, lstm_study = tune_lstm(tr.seq, y_tr, va.seq, y_va, n_dl, tcfg.dl.batch_size, seed)
    optuna_log["lstm"] = {"best_value": lstm_study.best_value, "best_params": best_lstm,
                          "trials": [{"number": t.number, "value": t.value, **t.params} for t in lstm_study.trials]}
    n_feat = tr.seq.shape[2]
    lstm = LSTMAttentionClassifier(n_feat, hidden=best_lstm["hidden"], layers=best_lstm["layers"],
                                   dropout=best_lstm["dropout"])
    lstm_fit = train_network(lstm, tr.seq, y_tr, va.seq, y_va, epochs=epochs, patience=tcfg.dl.patience,
                             batch_size=tcfg.dl.batch_size, lr=best_lstm["lr"], seed=seed)
    lstm_res = _dl_result("lstm_attention", lstm_fit.model, lstm_fit, va, te, best_lstm)
    results.append(lstm_res)
    tcn = make_tcn(n_feat)
    tcn_fit = train_network(tcn, tr.seq, y_tr, va.seq, y_va, epochs=epochs, patience=tcfg.dl.patience,
                            batch_size=tcfg.dl.batch_size, lr=tcfg.dl.lr, seed=seed)
    results.append(_dl_result("temporal_cnn", tcn_fit.model, tcn_fit, va, te, dict(tcn.config)))

    # ML + DL ensemble: mean of the tuned LightGBM and the LSTM probabilities
    results.append(FitResult(
        "ensemble_lgbm_lstm", "ensemble", None,
        (lgb_res.p_val + lstm_res.p_val) / 2, (lgb_res.p_test + lstm_res.p_test) / 2,
        lgb_res.train_seconds + lstm_res.train_seconds,
        lgb_res.infer_ms_per_1k + lstm_res.infer_ms_per_1k, {"members": "lightgbm_optuna+lstm_attention"},
    ))

    # ------------------------------------------------------------ evaluation
    table, details = evaluate(results, va, te, cfg)
    champion = select_champion(table)
    log.info("champion", extra={"model": champion,
                                "val_pr_auc": float(table.set_index("model").loc[champion, "val_pr_auc"])})
    run_ids = log_to_mlflow(results, details, data_hash, cfg)

    # ------------------------------------------------------------ RUL head
    rul_model = ml.rul_regressor(tr, va, cfg.labels.rul_cap, seed)
    rul_pred = rul_model.predict(te.tab)
    last_idx = te.meta.groupby("engine_id")["cycle"].idxmax().to_numpy()
    rul_metrics = {
        "all_cycles_capped": regression_metrics(np.minimum(te.meta["rul"].to_numpy(), cfg.labels.rul_cap), rul_pred),
        "last_cycle_official": regression_metrics(te.meta["rul"].to_numpy()[last_idx], rul_pred[last_idx]),
    }
    for subset in ("FD001", "FD003"):
        idx = last_idx[te.meta["subset"].to_numpy()[last_idx] == subset]
        rul_metrics[f"last_cycle_{subset}"] = regression_metrics(te.meta["rul"].to_numpy()[idx], rul_pred[idx])
    with mlflow.start_run(run_name="rul_lightgbm", tags={"family": "regression"}):
        for k, v in rul_metrics.items():
            log_flat(k, v)

    # ------------------------------------------------------------ explainability
    by_name_early = {r.name: r for r in results}
    lgbm = lgb_res.model
    sample = te.tab.sample(min(2000, len(te.tab)), random_state=seed)
    explainer = shap.TreeExplainer(lgbm)
    sv = explainer.shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    shap_df = pd.DataFrame(sv, columns=sample.columns)
    shap_df.to_parquet(metric_dir / "shap_values_sample.parquet", index=False)
    sample.reset_index(drop=True).to_parquet(metric_dir / "shap_features_sample.parquet", index=False)
    global_imp = shap_df.abs().mean().sort_values(ascending=False)
    import matplotlib.pyplot as plt

    shap.summary_plot(sv, sample, max_display=20, show=False)
    plt.title("SHAP summary - LightGBM (test sample)")
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_summary.png", dpi=150)
    plt.close("all")
    plots.feature_importance(global_imp, fig_dir / "shap_global_importance.png", "Mean |SHAP| (LightGBM)")
    gain = pd.Series(lgbm.booster_.feature_importance("gain"), index=tr.tab.columns)
    plots.feature_importance(gain / gain.sum(), fig_dir / "lightgbm_gain_importance.png",
                             "LightGBM gain importance (normalised)")
    joblib.dump(by_name_early["logistic_regression"].model, model_dir / "logistic_regression.joblib", compress=3)
    from src.evaluation.explain import write_linear_shap

    lin_imp = write_linear_shap()
    plots.feature_importance(lin_imp, fig_dir / "shap_global_importance_logistic_regression.png",
                             "Mean |linear SHAP| (logistic regression)")

    # ------------------------------------------------------------ figures
    shown = ["logistic_regression", "random_forest", "xgboost", "lightgbm_optuna", "lstm_attention",
             "temporal_cnn", "ensemble_lgbm_lstm"]
    cm_models = list(dict.fromkeys([champion, "lightgbm_optuna", "lstm_attention", "temporal_cnn",
                                    "ensemble_lgbm_lstm", "random_forest", "logistic_regression"]))[:6]
    plots.confusion_matrices({n: details[n]["test"] for n in cm_models}, fig_dir / "confusion_matrices.png")
    plots.roc_pr({n: details[n]["curves"] for n in shown}, {n: details[n]["test"] for n in shown},
                 fig_dir / "roc_pr_curves.png")
    plots.learning_curves({"lstm_attention": lstm_res.history, "temporal_cnn": results[-2].history,
                           "lightgbm_optuna": lgb_res.history}, fig_dir / "learning_curves.png")
    by_name = {r.name: r for r in results}
    champ_p = by_name[champion].p_test
    champ_thr = details[champion]["threshold"]
    d = te.meta.assign(alert=champ_p >= champ_thr)
    lead = [int(g.loc[g["alert"], "rul"].max()) for _, g in d[d["rul"] <= cfg.labels.horizon_cycles].groupby("engine_id")
            if g["alert"].any()]
    plots.lead_time_hist(lead, fig_dir / "lead_time_hist.png")

    # ------------------------------------------------------------ persist
    for r in results:
        if r.family in ("baseline", "ml") and r.model is not None:
            joblib.dump(r.model, model_dir / f"{r.name}.joblib", compress=3)
    save_network(lstm_res.model, model_dir / "lstm_attention.pt", {"best_params": best_lstm})
    save_network(by_name["temporal_cnn"].model, model_dir / "temporal_cnn.pt")
    joblib.dump(rul_model, model_dir / "rul_lightgbm.joblib", compress=3)

    table.to_csv(metric_dir / "model_comparison.csv", index=False)
    (metric_dir / "model_comparison.json").write_text(table.to_json(orient="records", indent=2))
    (metric_dir / "evaluation_details.json").write_text(json.dumps(details, indent=1))
    (metric_dir / "histories.json").write_text(json.dumps({r.name: r.history for r in results if r.history}))
    (metric_dir / "optuna_trials.json").write_text(json.dumps(optuna_log, indent=1, default=str))
    (metric_dir / "rul_metrics.json").write_text(json.dumps(rul_metrics, indent=2))
    (metric_dir / "shap_global_importance.json").write_text(global_imp.to_json(indent=1))
    preds = te.meta.copy()
    for r in results:
        preds[f"p_{r.name}"] = r.p_test.astype(np.float32)
    preds["rul_pred"] = rul_pred.astype(np.float32)
    preds.to_parquet(metric_dir / "test_predictions.parquet", index=False)

    # Monitoring reference: operational snapshot of validation engines + champion scores
    from src.monitoring.reference import build_reference

    ref = build_reference(va.meta, va.tab, by_name[champion].p_val, seed)
    ref_dir = cfg.path(cfg.data.monitoring_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref.to_parquet(ref_dir / "reference.parquet", index=False)

    version = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    manifest = {
        "model_version": version,
        "trained_at": datetime.now(UTC).isoformat(),
        "champion": champion,
        "selection_metric": "val_pr_auc",
        "thresholds": {r.name: details[r.name]["threshold"] for r in results},
        "served_models": list(dict.fromkeys([champion, "lightgbm_optuna", "lstm_attention", "temporal_cnn",
                                            "ensemble_lgbm_lstm", "xgboost", "logistic_regression"])),
        "window": cfg.features.window,
        "horizon_cycles": cfg.labels.horizon_cycles,
        "rul_cap": cfg.labels.rul_cap,
        "data_sha256": data_hash,
        "training_domain": cfg.data.subsets_base,
        "mlflow_run_ids": run_ids,
        "test_metrics": {n: details[n]["test"] for n in details},
        "rul_metrics": rul_metrics,
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # ------------------------------------------------------------ registry
    try:
        from src.inference.pyfunc import register_champion

        mv = register_champion(model_dir, cfg.mlflow.registered_model, champion, details[champion]["test"])
        manifest["mlflow_registered_version"] = mv
        (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    except Exception as exc:  # registry problems must not lose a finished training run
        log.warning("model registration failed", extra={"error": str(exc)})

    shutil.copy(model_dir / "manifest.json", metric_dir / "manifest.json")
    log.info("training complete", extra={"champion": champion, "version": version})
    print(table[["model", "family", "val_pr_auc", "test_pr_auc", "test_pr_auc_ci95", "test_roc_auc", "test_f1",
                 "test_recall", "test_precision", "false_alarm_engine_rate", "train_seconds"]]
          .round(4).to_string(index=False))
    print(json.dumps(rul_metrics, indent=1))


if __name__ == "__main__":
    main()
