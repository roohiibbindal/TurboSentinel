"""Live prediction monitoring computed from the predictions table."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from app.models.orm import drift_history, recent_predictions
from src.monitoring.drift import psi
from src.utils.config import load_config


@lru_cache(maxsize=1)
def _reference_predictions() -> np.ndarray:
    cfg = load_config()
    path: Path = cfg.path(cfg.data.monitoring_dir) / "reference.parquet"
    if not path.exists():
        return np.array([])
    return pd.read_parquet(path, columns=["prediction"])["prediction"].to_numpy()


def prediction_monitor(window: int = 500) -> dict:
    """Compare the distribution of the last ``window`` served predictions to the
    training-time reference distribution (PSI), plus alert-rate and latency stats."""
    cfg = load_config()
    recent = recent_predictions(limit=window)
    ref = _reference_predictions()
    if recent.empty:
        return {"n_predictions": 0, "status": "no_data"}
    p = recent["failure_probability"].to_numpy()
    score = psi(ref, p) if len(ref) and len(p) >= 20 else None
    status = "insufficient_data" if score is None else (
        "alert" if score >= cfg.monitoring.psi_alert else "warning" if score >= cfg.monitoring.psi_warn else "ok")
    return {
        "n_predictions": int(len(p)),
        "prediction_psi": None if score is None else round(float(score), 4),
        "status": status,
        "mean_probability": round(float(p.mean()), 4),
        "reference_mean_probability": round(float(ref.mean()), 4) if len(ref) else None,
        "alert_rate": round(float(recent["alert"].mean()), 4),
        "latency_ms_p50": round(float(np.percentile(recent["latency_ms"], 50)), 2),
        "latency_ms_p95": round(float(np.percentile(recent["latency_ms"], 95)), 2),
        "risk_bands": recent["risk_band"].value_counts().to_dict(),
    }


def drift_runs() -> list[dict]:
    df = drift_history()
    if df.empty:
        return []
    df["created_at"] = df["created_at"].astype(str)
    return df.drop(columns=["details"]).replace({np.nan: None}).to_dict(orient="records")
