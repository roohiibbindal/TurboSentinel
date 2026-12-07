"""Explainability artefacts for linear models (exact linear SHAP).

TreeSHAP for LightGBM is produced in ``src.training.train``; this module adds the
equivalent view for the logistic-regression model so the dashboard can explain
whichever model is champion with an exact method.

Run standalone:  python -m src.evaluation.explain
"""
from __future__ import annotations

import joblib
import pandas as pd

from src.utils.config import load_config


def linear_shap(pipeline, tab: pd.DataFrame) -> pd.DataFrame:
    """SHAP values (log-odds) of StandardScaler -> LogisticRegression, baseline = training mean."""
    sc, lr = pipeline.named_steps["standardscaler"], pipeline.named_steps["logisticregression"]
    return pd.DataFrame(((tab.to_numpy() - sc.mean_) / sc.scale_) * lr.coef_[0], columns=tab.columns)


def write_linear_shap() -> pd.Series:
    cfg = load_config()
    metric_dir = cfg.path("artifacts/metrics")
    sample = pd.read_parquet(metric_dir / "shap_features_sample.parquet")
    model = joblib.load(cfg.path("artifacts/models/logistic_regression.joblib"))
    sv = linear_shap(model, sample)
    sv.to_parquet(metric_dir / "shap_values_sample_logistic_regression.parquet", index=False)
    imp = sv.abs().mean().sort_values(ascending=False)
    (metric_dir / "shap_global_importance_logistic_regression.json").write_text(imp.to_json(indent=1))
    coef = pd.Series(model.named_steps["logisticregression"].coef_[0], index=sample.columns)
    (metric_dir / "logistic_regression_coefficients.json").write_text(
        coef.reindex(coef.abs().sort_values(ascending=False).index).to_json(indent=1))
    return imp


if __name__ == "__main__":
    print(write_linear_shap().head(10).round(4).to_string())
