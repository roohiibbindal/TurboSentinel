"""Evaluation metrics, threshold selection, champion selection and drift statistics."""
import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    bootstrap_pr_auc_ci,
    classification_metrics,
    engine_level_metrics,
    nasa_score,
    select_champion,
    select_threshold,
)
from src.monitoring.drift import monitor_batch, psi


def test_classification_metrics_perfect():
    y = np.array([0, 0, 1, 1])
    m = classification_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["pr_auc"] == 1 and m["f1"] == 1 and m["tp"] == 2 and m["fp"] == 0


def test_cost_threshold_prefers_recall_when_misses_are_expensive():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, 2000), 0, 1)
    cheap_miss = select_threshold(y, p, "cost", c_fn=1, c_fp=10)
    costly_miss = select_threshold(y, p, "cost", c_fn=10, c_fp=1)
    assert costly_miss < cheap_miss


def test_engine_level_metrics():
    meta = pd.DataFrame({"engine_id": ["a"] * 4 + ["b"] * 4, "rul": [60, 20, 10, 0, 70, 25, 5, 1]})
    p = np.array([0.0, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1])
    m = engine_level_metrics(meta, p, 0.5, horizon=30)
    assert m["engines_with_window"] == 2 and m["engines_detected"] == 1
    assert m["median_lead_time_cycles"] == 20
    assert m["false_alarm_engine_rate"] == 0.5  # engine b alerted at RUL 70


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    meta = pd.DataFrame({"engine_id": np.repeat(np.arange(40), 25)})
    y = (rng.uniform(size=1000) < 0.2).astype(int)
    p = np.clip(y * 0.5 + rng.uniform(0, 0.6, 1000), 0, 1)
    lo, hi = bootstrap_pr_auc_ci(meta, y, p, n_boot=100)
    from sklearn.metrics import average_precision_score

    assert lo <= average_precision_score(y, p) <= hi


def test_champion_parsimony_tie_break():
    t = pd.DataFrame({"model": ["lstm_attention", "logistic_regression", "lightgbm_optuna"],
                      "val_pr_auc": [0.990, 0.9885, 0.980]})
    assert select_champion(t, tolerance=0.002) == "logistic_regression"
    assert select_champion(t, tolerance=0.0) == "lstm_attention"


def test_nasa_score_penalises_late_more():
    assert nasa_score(np.array([50.0]), np.array([60.0])) > nasa_score(np.array([50.0]), np.array([40.0]))


def test_psi_identical_vs_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.02
    assert psi(a, rng.normal(1.5, 1, 5000)) > 0.5


def test_monitor_batch_flags_shift():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"f1": rng.normal(size=3000), "f2": rng.normal(size=3000)})
    cur = pd.DataFrame({"f1": rng.normal(3, 1, 3000), "f2": rng.normal(3, 1, 3000)})
    labels = (rng.uniform(size=3000) < 0.1).astype(int)
    rep = monitor_batch("b", "test", ref, cur, ["f1", "f2"], rng.uniform(size=3000), rng.uniform(size=3000) ** 0.2,
                        0.5, 0.1, 0.25, 0.3, labels=labels, html_path=None)
    assert rep.status == "alert" and rep.n_drifted == 2 and rep.pr_auc is not None
