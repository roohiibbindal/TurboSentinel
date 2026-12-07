"""Data drift, prediction drift and performance monitoring.

Two complementary detectors run on every batch:

* Evidently ``DataDriftPreset`` - per-feature drift (configured with PSI) plus an
  interactive HTML report for analysts;
* Population Stability Index (PSI) - a transparent, bounded score per feature and
  for the prediction distribution, cheap enough to compute inside the API.

When ground truth becomes available (an engine fails or is inspected), batch
PR-AUC/recall are computed so model degradation is measured, not assumed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, recall_score

from src.utils.logging import get_logger

log = get_logger("monitoring.drift")


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with quantile bins taken from the reference."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant reference
        return 0.0 if np.allclose(current, reference.mean()) else 1.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_frac = np.histogram(reference, edges)[0] / len(reference) + eps
    cur_frac = np.histogram(current, edges)[0] / max(len(current), 1) + eps
    return float(np.sum((cur_frac - ref_frac) * np.log(cur_frac / ref_frac)))


@dataclass
class BatchReport:
    batch_name: str
    source: str
    n_samples: int
    drift_share: float
    n_drifted: int
    dataset_drift: bool
    mean_psi: float
    prediction_psi: float
    pr_auc: float | None
    recall: float | None
    status: str
    feature_psi: dict = field(default_factory=dict)
    evidently_drift_share: float | None = None
    evidently_html: str | None = None
    mean_prediction: float = 0.0
    alert_rate: float = 0.0


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], psi_alert: float) -> pd.DataFrame:
    rows = []
    for c in cols:
        ks = stats.ks_2samp(ref[c], cur[c])
        p = psi(ref[c].to_numpy(), cur[c].to_numpy())
        rows.append({"feature": c, "psi": p, "ks_stat": float(ks.statistic), "drifted": p > psi_alert})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def evidently_drift(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], html_path: Path | None,
                    psi_threshold: float = 0.25, drift_share: float = 0.3) -> float | None:
    """Run Evidently's DataDriftPreset with PSI per column; returns the share of drifted columns.

    PSI (rather than the default K-S/Wasserstein tests) is used deliberately: with
    thousands of autocorrelated engine-cycles, significance tests flag practically
    irrelevant differences, whereas PSI measures the size of the shift.
    """
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except Exception as exc:  # pragma: no cover - optional heavy dependency
        log.warning("evidently unavailable", extra={"error": str(exc)})
        return None
    preset = DataDriftPreset(method="psi", threshold=psi_threshold, drift_share=drift_share)
    snap = Report([preset]).run(current_data=cur[cols].reset_index(drop=True),
                                           reference_data=ref[cols].reset_index(drop=True))
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        snap.save_html(str(html_path))
    for m in snap.dict()["metrics"]:
        if m["metric_name"].startswith("DriftedColumnsCount"):
            return float(m["value"]["share"])
    return None


def monitor_batch(
    batch_name: str,
    source: str,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    ref_pred: np.ndarray,
    cur_pred: np.ndarray,
    threshold: float,
    psi_warn: float,
    psi_alert: float,
    drift_share_alert: float,
    labels: np.ndarray | None = None,
    html_path: Path | None = None,
    sample: int = 5000,
    seed: int = 0,
) -> BatchReport:
    ref_s = reference.sample(min(sample, len(reference)), random_state=seed)
    cur_s = current.sample(min(sample, len(current)), random_state=seed)
    fd = feature_drift(ref_s, cur_s, features, psi_alert)
    ev_share = evidently_drift(ref_s, cur_s, features, html_path, psi_alert, drift_share_alert)
    share = float(fd["drifted"].mean())
    pred_psi = psi(ref_pred, cur_pred)
    pr_auc = rec = None
    if labels is not None and labels.sum() > 0:
        pr_auc = float(average_precision_score(labels, cur_pred))
        rec = float(recall_score(labels, cur_pred >= threshold, zero_division=0))
    if share >= drift_share_alert or pred_psi >= psi_alert:
        status = "alert"
    elif share > 0 or pred_psi >= psi_warn:
        status = "warning"
    else:
        status = "ok"
    rep = BatchReport(
        batch_name=batch_name, source=source, n_samples=int(len(current)), drift_share=share,
        n_drifted=int(fd["drifted"].sum()), dataset_drift=share >= drift_share_alert,
        mean_psi=float(fd["psi"].mean()), prediction_psi=pred_psi, pr_auc=pr_auc, recall=rec, status=status,
        feature_psi=dict(zip(fd["feature"], fd["psi"].round(4), strict=True)),
        evidently_drift_share=ev_share, evidently_html=str(html_path) if html_path else None,
        mean_prediction=float(np.mean(cur_pred)), alert_rate=float(np.mean(cur_pred >= threshold)),
    )
    log.info("batch monitored", extra={"batch": batch_name, "status": status, "drift_share": round(share, 3),
                                       "pred_psi": round(pred_psi, 3), "pr_auc": pr_auc})
    return rep


def save_reports(reports: list[BatchReport], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(r) for r in reports], indent=1, default=float))
