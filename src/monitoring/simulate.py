"""Production-monitoring demonstration on real distribution shift.

The served model was trained on FD001/FD003 (one operating condition). The
monitoring job replays five weekly batches of *unseen* engines:

    week-01  FD001 test engines   1-50   (in-distribution)
    week-02  FD001 test engines  51-100  (in-distribution)
    week-03  FD003 test engines          (in-distribution, second fault mode)
    week-04  FD002 test engines          (six operating conditions -> covariate shift)
    week-05  FD004 test engines          (six conditions + two fault modes)

For each batch it measures feature drift (Evidently + PSI), prediction drift,
and - because NASA publishes the true RUL - realised PR-AUC and recall. Results
go to the ``drift_runs`` table, reports/monitoring/*.html and a JSON summary
consumed by the dashboard. An alert produces a retraining recommendation.

Run:  python -m src.monitoring.simulate
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sqlalchemy import delete

from src.data.db import DriftRun, get_sessionmaker
from src.inference.predictor import TurboPredictor
from src.monitoring.drift import monitor_batch, save_reports
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("monitoring.simulate")


def batches(df: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    test = df[df["split"] == "test"]
    fd1 = test[test["subset"] == "FD001"]
    return [
        ("week-01", "FD001 test 1-50", fd1[fd1["unit"] <= 50]),
        ("week-02", "FD001 test 51-100", fd1[fd1["unit"] > 50]),
        ("week-03", "FD003 test", test[test["subset"] == "FD003"]),
        ("week-04", "FD002 test (6 conditions)", test[test["subset"] == "FD002"]),
        ("week-05", "FD004 test (6 conditions, 2 faults)", test[test["subset"] == "FD004"]),
    ]


def monitored_features(cfg, k: int = 20) -> list[str]:
    imp = json.loads(cfg.path("artifacts/metrics/shap_global_importance.json").read_text())
    return list(imp.keys())[:k]


def run(model_dir=None, tag: str = "base") -> list:
    cfg = load_config()
    mcfg = cfg.monitoring
    model_dir = model_dir or cfg.path("artifacts/models")
    predictor = TurboPredictor(model_dir)
    champion = predictor.champion
    thr = predictor.thresholds[champion]
    df = pd.read_parquet(cfg.path(cfg.data.interim_dir) / "cmapss_labelled.parquet")
    reference = pd.read_parquet(cfg.path(cfg.data.monitoring_dir) / "reference.parquet")
    feats = monitored_features(cfg)
    out_dir = cfg.path("reports/monitoring")
    reports = []
    for name, source, part in batches(df):
        tab, seq, meta = predictor.pipeline.transform(part)
        p = predictor.score(champion, tab, seq)
        if tag == "base":
            ref_tab, ref_pred = reference, reference["prediction"].to_numpy()
        else:  # challenger: its own reference distribution
            ref_tab = pd.read_parquet(model_dir / "reference.parquet")
            ref_pred = ref_tab["prediction"].to_numpy()
        rep = monitor_batch(
            f"{name}", source, ref_tab, tab, [f for f in feats if f in tab.columns], ref_pred, p, thr,
            mcfg.psi_warn, mcfg.psi_alert, mcfg.drift_share_alert, labels=meta["label"].to_numpy(),
            html_path=out_dir / f"evidently_{tag}_{name}.html",
        )
        reports.append(rep)
    save_reports(reports, cfg.path(f"artifacts/metrics/monitoring_{tag}.json"))
    if tag == "base":
        Session = get_sessionmaker()
        with Session() as s:
            s.execute(delete(DriftRun))
            for r in reports:
                s.add(DriftRun(
                    batch_name=r.batch_name, source=r.source, n_samples=r.n_samples, drift_share=r.drift_share,
                    n_drifted=r.n_drifted, dataset_drift=int(r.dataset_drift), mean_psi=r.mean_psi,
                    prediction_psi=r.prediction_psi, pr_auc=r.pr_auc, recall=r.recall, status=r.status,
                    details={"feature_psi": r.feature_psi, "evidently_drift_share": r.evidently_drift_share,
                             "mean_prediction": r.mean_prediction, "alert_rate": r.alert_rate},
                ))
            s.commit()
    alerts = [r.batch_name for r in reports if r.status == "alert"]
    decision = {
        "model_version": predictor.version, "champion": champion, "alerting_batches": alerts,
        "retraining_recommended": bool(alerts),
        "reason": "feature/prediction drift above alert threshold with measured performance drop" if alerts else "",
    }
    cfg.path(f"artifacts/metrics/monitoring_decision_{tag}.json").write_text(json.dumps(decision, indent=2))
    log.info("monitoring complete", extra=decision)
    for r in reports:
        print(f"{r.batch_name:8s} {r.source:38s} n={r.n_samples:6d} status={r.status:7s} "
              f"drift_share={r.drift_share:.2f} evidently={r.evidently_drift_share} pred_psi={r.prediction_psi:.3f} "
              f"pr_auc={np.round(r.pr_auc, 3)} recall={np.round(r.recall, 3)}")
    return reports


if __name__ == "__main__":
    run()
