"""Traditional ML models: baselines, Random Forest, Gradient Boosting, XGBoost,
Optuna-tuned LightGBM, and a LightGBM RUL regressor.

Every model is evaluated identically (validation-selected threshold, test
metrics, timing) and logged to MLflow as its own run.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.training.data import Split
from src.utils.logging import get_logger

log = get_logger("training.ml")
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class FitResult:
    name: str
    family: str                      # baseline | ml | dl
    model: Any
    p_val: np.ndarray
    p_test: np.ndarray
    train_seconds: float
    infer_ms_per_1k: float
    params: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)  # learning curves


def _timed_predict(model, X) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    p = model.predict_proba(X)[:, 1]
    ms = (time.perf_counter() - t0) * 1000 / max(len(X), 1) * 1000
    return p, ms


def _fit_eval(name, family, model, tr: Split, va: Split, te: Split, X_cols=None, params=None, **fit_kw) -> FitResult:
    Xtr = tr.tab if X_cols is None else tr.tab[X_cols]
    Xva = va.tab if X_cols is None else va.tab[X_cols]
    Xte = te.tab if X_cols is None else te.tab[X_cols]
    t0 = time.perf_counter()
    model.fit(Xtr, tr.y, **fit_kw)
    secs = time.perf_counter() - t0
    p_val, _ = _timed_predict(model, Xva)
    p_test, ms = _timed_predict(model, Xte)
    log.info("fitted", extra={"model": name, "seconds": round(secs, 2),
                              "val_pr_auc": round(float(average_precision_score(va.y, p_val)), 4)})
    return FitResult(name, family, model, p_val, p_test, secs, ms, params or {})


# ---------------------------------------------------------------- baselines
def baselines(tr: Split, va: Split, te: Split, seed: int) -> list[FitResult]:
    out = [
        _fit_eval("dummy_prior", "baseline", DummyClassifier(strategy="prior"), tr, va, te),
        # Domain heuristic: "older engines fail sooner" -- age in cycles only.
        _fit_eval("age_only_logreg", "baseline", LogisticRegression(max_iter=1000), tr, va, te,
                  X_cols=["age_cycles"]),
        _fit_eval("logistic_regression", "baseline",
                  make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, random_state=seed)),
                  tr, va, te),
    ]
    return out


def random_forest(tr, va, te, seed) -> FitResult:
    params = {"n_estimators": 300, "max_depth": 14, "min_samples_leaf": 5, "max_features": "sqrt"}
    m = RandomForestClassifier(**params, n_jobs=-1, random_state=seed)
    return _fit_eval("random_forest", "ml", m, tr, va, te, params=params)


def hist_gradient_boosting(tr, va, te, seed) -> FitResult:
    params = {"max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 1.0}
    m = HistGradientBoostingClassifier(**params, early_stopping=True, random_state=seed)
    return _fit_eval("sklearn_gradient_boosting", "ml", m, tr, va, te, params=params)


def xgboost_model(tr, va, te, seed) -> FitResult:
    params = {"n_estimators": 600, "learning_rate": 0.03, "max_depth": 5, "subsample": 0.8,
              "colsample_bytree": 0.7, "min_child_weight": 5, "reg_lambda": 2.0}
    m = xgb.XGBClassifier(**params, tree_method="hist", eval_metric="logloss",
                          early_stopping_rounds=50, random_state=seed, n_jobs=-1)
    res = _fit_eval("xgboost", "ml", m, tr, va, te, params=params,
                    eval_set=[(tr.tab, tr.y), (va.tab, va.y)], verbose=False)
    ev = m.evals_result()
    res.history = {"train_logloss": ev["validation_0"]["logloss"], "val_logloss": ev["validation_1"]["logloss"]}
    return res


# ------------------------------------------------------- tuned LightGBM
def tune_lightgbm(tr: Split, va: Split, n_trials: int, seed: int) -> tuple[dict, optuna.Study]:
    """Bayesian (TPE) search maximising validation PR-AUC."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 96, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": 1,
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 5.0),
        }
        m = lgb.LGBMClassifier(n_estimators=1500, **params, random_state=seed, n_jobs=2, verbose=-1)
        m.fit(tr.tab, tr.y, eval_set=[(va.tab, va.y)], callbacks=[lgb.early_stopping(60, verbose=False)])
        trial.set_user_attr("best_iteration", int(m.best_iteration_))
        return float(average_precision_score(va.y, m.predict_proba(va.tab)[:, 1]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                study_name="lightgbm_pr_auc")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    best["n_estimators"] = study.best_trial.user_attrs["best_iteration"]
    best["bagging_freq"] = 1
    return best, study


def lightgbm_model(tr, va, te, seed, params: dict) -> FitResult:
    m = lgb.LGBMClassifier(**params, random_state=seed, n_jobs=2, verbose=-1)
    res = _fit_eval("lightgbm_optuna", "ml", m, tr, va, te, params=params,
                    eval_set=[(tr.tab, tr.y), (va.tab, va.y)], eval_names=["train", "val"])
    ev = m.evals_result_
    res.history = {"train_logloss": ev["train"]["binary_logloss"], "val_logloss": ev["val"]["binary_logloss"]}
    return res


# ---------------------------------------------------------------- RUL head
def rul_regressor(tr: Split, va: Split, rul_cap: int, seed: int) -> lgb.LGBMRegressor:
    """LightGBM regressor on piece-wise-linear capped RUL (standard C-MAPSS target)."""
    m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                          feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                          random_state=seed, n_jobs=2, verbose=-1)
    m.fit(tr.tab, np.minimum(tr.meta["rul"], rul_cap),
          eval_set=[(va.tab, np.minimum(va.meta["rul"], rul_cap))],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m
