"""One-shot database bootstrap used by Docker Compose.

Loads the labelled telemetry into ``sensor_readings`` and the recorded
monitoring batches into ``drift_runs`` (from artifacts/metrics/monitoring_base.json),
so a fresh PostgreSQL instance serves the same analytics as the local SQLite file.
"""
from __future__ import annotations

import json

import pandas as pd
from sqlalchemy import delete

from src.data.db import DriftRun, get_sessionmaker, load_readings
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("data.bootstrap")


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(cfg.path(cfg.data.interim_dir) / "cmapss_labelled.parquet")
    load_readings(df)
    runs_path = cfg.path("artifacts/metrics/monitoring_base.json")
    if runs_path.exists():
        runs = json.loads(runs_path.read_text())
        with get_sessionmaker()() as s:
            s.execute(delete(DriftRun))
            for r in runs:
                s.add(DriftRun(
                    batch_name=r["batch_name"], source=r["source"], n_samples=r["n_samples"],
                    drift_share=r["drift_share"], n_drifted=r["n_drifted"], dataset_drift=int(r["dataset_drift"]),
                    mean_psi=r["mean_psi"], prediction_psi=r["prediction_psi"], pr_auc=r["pr_auc"],
                    recall=r["recall"], status=r["status"],
                    details={"feature_psi": r["feature_psi"], "evidently_drift_share": r["evidently_drift_share"]},
                ))
            s.commit()
        log.info("drift runs loaded", extra={"n": len(runs)})
    log.info("bootstrap complete")


if __name__ == "__main__":
    main()
