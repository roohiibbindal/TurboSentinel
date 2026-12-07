"""Evaluation metrics chosen for an imbalanced early-warning problem.

* PR-AUC (average precision) is the primary ranking metric: positives are rare in
  the operational test fleet (~2 % of cycles), where ROC-AUC is over-optimistic.
* The alert threshold is chosen on validation engines by minimising expected
  cost with an asymmetric cost ratio (a missed in-window failure is assumed 10x
  as costly as an unnecessary inspection; the ratio is configurable).
* Engine-level metrics (detection rate, alert lead time, false-alarm engines)
  translate cycle-level scores into what a maintenance planner sees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "accuracy": float(accuracy_score(y, yhat)),
        "brier": float(brier_score_loss(y, p)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": float(threshold),
    }


def expected_cost(y: np.ndarray, p: np.ndarray, threshold: float, c_fn: float, c_fp: float) -> float:
    yhat = p >= threshold
    fn = np.sum((y == 1) & ~yhat)
    fp = np.sum((y == 0) & yhat)
    return float(c_fn * fn + c_fp * fp)


def select_threshold(
    y: np.ndarray, p: np.ndarray, objective: str = "cost", c_fn: float = 10.0, c_fp: float = 1.0
) -> float:
    """Pick the alert threshold on validation data (never on test)."""
    grid = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 401)))
    if objective == "f1":
        scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
        return float(grid[int(np.argmax(scores))])
    costs = [expected_cost(y, p, t, c_fn, c_fp) for t in grid]
    return float(grid[int(np.argmin(costs))])


def curves(y: np.ndarray, p: np.ndarray, n_points: int = 200) -> dict[str, list[float]]:
    """Down-sampled ROC and PR curves for dashboards."""
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    i_roc = np.linspace(0, len(fpr) - 1, min(n_points, len(fpr))).astype(int)
    i_pr = np.linspace(0, len(prec) - 1, min(n_points, len(prec))).astype(int)
    return {
        "fpr": fpr[i_roc].round(5).tolist(), "tpr": tpr[i_roc].round(5).tolist(),
        "precision": prec[i_pr].round(5).tolist(), "recall": rec[i_pr].round(5).tolist(),
    }


def engine_level_metrics(meta: pd.DataFrame, p: np.ndarray, threshold: float, horizon: int) -> dict:
    """Fleet view: did each engine that entered its failure window get an alert, how early?

    * detection_rate: share of engines with in-window cycles that received >=1 in-window alert
    * median_lead_time: median RUL (cycles) at an engine's first in-window alert
    * false_alarm_engine_rate: share of engines alerted while RUL > horizon + 20 cycles
      (clearly healthy; the 20-cycle margin ignores near-boundary alerts)
    """
    d = meta[["engine_id", "rul"]].copy()
    d["alert"] = p >= threshold
    in_win = d[d["rul"] <= horizon]
    lead_times, detected = [], 0
    for _, g in in_win.groupby("engine_id"):
        hits = g[g["alert"]]
        if len(hits):
            detected += 1
            lead_times.append(int(hits["rul"].max()))
    n_win = in_win["engine_id"].nunique()
    healthy = d[d["rul"] > horizon + 20]
    fa = healthy.groupby("engine_id")["alert"].any()
    return {
        "engines_with_window": int(n_win),
        "engines_detected": int(detected),
        "detection_rate": float(detected / n_win) if n_win else float("nan"),
        "median_lead_time_cycles": float(np.median(lead_times)) if lead_times else float("nan"),
        "false_alarm_engine_rate": float(fa.mean()) if len(fa) else float("nan"),
        "healthy_cycle_alert_rate": float(healthy["alert"].mean()) if len(healthy) else float("nan"),
    }


def nasa_score(rul_true: np.ndarray, rul_pred: np.ndarray) -> float:
    """PHM08 asymmetric scoring function (late predictions penalised more)."""
    d = rul_pred - rul_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def regression_metrics(rul_true: np.ndarray, rul_pred: np.ndarray) -> dict[str, float]:
    err = rul_pred - rul_true
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "nasa_score": nasa_score(rul_true, rul_pred),
        "n": int(len(err)),
    }


def bootstrap_pr_auc_ci(
    meta: pd.DataFrame, y: np.ndarray, p: np.ndarray, n_boot: int = 200, seed: int = 0
) -> tuple[float, float]:
    """95 % CI of PR-AUC from an engine-level (cluster) bootstrap.

    Resampling engines rather than rows respects the within-engine correlation,
    so the interval reflects how much the score depends on which engines were tested.
    """
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(meta["engine_id"])
    rows_by_engine = [np.flatnonzero(codes == k) for k in range(len(uniques))]
    scores = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniques), len(uniques))
        idx = np.concatenate([rows_by_engine[k] for k in pick])
        if y[idx].sum() == 0:
            continue
        scores.append(average_precision_score(y[idx], p[idx]))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


SIMPLICITY_RANK = {  # lower = simpler / cheaper to operate
    "logistic_regression": 0, "sklearn_gradient_boosting": 1, "lightgbm_optuna": 1, "xgboost": 1,
    "random_forest": 2, "temporal_cnn": 3, "lstm_attention": 3, "ensemble_lgbm_lstm": 4,
}


def select_champion(table: pd.DataFrame, tolerance: float = 0.002) -> str:
    """Highest validation PR-AUC wins; among models within ``tolerance`` of the best,
    the simplest is preferred (parsimony: cheaper to serve, easier to explain)."""
    cand = table[table["model"].isin(SIMPLICITY_RANK)].copy()
    best = cand["val_pr_auc"].max()
    near = cand[cand["val_pr_auc"] >= best - tolerance].copy()
    near["rank"] = near["model"].map(SIMPLICITY_RANK)
    return str(near.sort_values(["rank", "val_pr_auc"], ascending=[True, False]).iloc[0]["model"])
