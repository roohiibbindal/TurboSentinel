"""Online/batch inference: raw cycle readings in, risk assessments out.

The predictor loads the exact feature pipeline used in training, the served
classifiers, the RUL regressor and a SHAP explainer, and exposes one method,
``predict``, used by the FastAPI service, the batch scorer and MLflow pyfunc.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.pipeline import FeaturePipeline
from src.utils.logging import get_logger

log = get_logger("inference.predictor")


class ModelNotAvailableError(RuntimeError):
    pass


@dataclass
class EngineAssessment:
    engine_id: str
    last_cycle: int
    n_cycles: int
    model: str
    failure_probability: float
    threshold: float
    alert: bool
    risk_band: str
    rul_estimate: float
    top_factors: list[dict]
    explanation_method: str = ""


def risk_band(p: float, thr: float) -> str:
    if p >= max(thr, 0.8):
        return "critical"
    if p >= thr:
        return "high"
    if p >= thr / 2:
        return "elevated"
    return "low"


class TurboPredictor:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        manifest_path = self.model_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No trained model found in {self.model_dir}. Run training first.")
        self.manifest = json.loads(manifest_path.read_text())
        self.pipeline = FeaturePipeline.load(self.model_dir / "feature_pipeline.joblib")
        self.champion: str = self.manifest["champion"]
        self.thresholds: dict[str, float] = self.manifest["thresholds"]
        self.version: str = self.manifest["model_version"]
        self._tab_models: dict = {}
        self._nets: dict = {}
        self.rul_model = joblib.load(self.model_dir / "rul_lightgbm.joblib")
        log.info("predictor loaded", extra={"version": self.version, "champion": self.champion})

    # ------------------------------------------------------------ loaders
    def _tab(self, name: str):
        if name not in self._tab_models:
            path = self.model_dir / f"{name}.joblib"
            if not path.exists():
                raise ModelNotAvailableError(name)
            self._tab_models[name] = joblib.load(path)
        return self._tab_models[name]

    def _net(self, name: str):
        if name not in self._nets:
            from src.training.dl import load_network

            path = self.model_dir / f"{name}.pt"
            if not path.exists():
                raise ModelNotAvailableError(name)
            self._nets[name] = load_network(path)
        return self._nets[name]

    @cached_property
    def explainer(self):
        import shap

        return shap.TreeExplainer(self._tab("lightgbm_optuna"))

    def _linear_contributions(self, name: str, tab: pd.DataFrame) -> np.ndarray | None:
        """Exact SHAP values of a (StandardScaler -> LogisticRegression) pipeline in
        log-odds: coef_j * (x_j - mean_j) / scale_j, with the training mean as baseline."""
        model = self._tab(name)
        steps = getattr(model, "named_steps", {})
        if "standardscaler" not in steps or "logisticregression" not in steps:
            return None
        sc, lr = steps["standardscaler"], steps["logisticregression"]
        return ((tab.to_numpy() - sc.mean_) / sc.scale_) * lr.coef_[0]

    def explanation_method(self, name: str) -> str:
        if name == "logistic_regression":
            return "linear SHAP (exact, logistic regression)"
        if name == "lightgbm_optuna":
            return "TreeSHAP (LightGBM)"
        return "TreeSHAP of LightGBM (surrogate attribution)"

    @property
    def available_models(self) -> list[str]:
        return list(self.manifest.get("served_models", [self.champion]))

    # ------------------------------------------------------------ scoring
    def score(self, name: str, tab: pd.DataFrame, seq: np.ndarray) -> np.ndarray:
        if name == "ensemble_lgbm_lstm":
            return (self.score("lightgbm_optuna", tab, seq) + self.score("lstm_attention", tab, seq)) / 2
        if name in ("lstm_attention", "temporal_cnn"):
            from src.training.dl import predict_proba

            return predict_proba(self._net(name), seq)
        return self._tab(name).predict_proba(tab)[:, 1]

    def explain(self, tab: pd.DataFrame, top_k: int = 5, model: str | None = None) -> list[list[dict]]:
        sv = self._linear_contributions(model, tab) if model == "logistic_regression" else None
        if sv is None:
            sv = self.explainer.shap_values(tab)
            sv = sv[1] if isinstance(sv, list) else sv
        out = []
        for i in range(len(tab)):
            order = np.argsort(-np.abs(sv[i]))[:top_k]
            out.append([{"feature": tab.columns[j], "value": round(float(tab.iloc[i, j]), 4),
                         "shap": round(float(sv[i, j]), 4)} for j in order])
        return out

    def predict(
        self, readings: pd.DataFrame, model: str | None = None, explain: bool = False, last_only: bool = True
    ) -> tuple[list[EngineAssessment], pd.DataFrame]:
        """Score engines from raw readings (columns: engine_id, cycle, op1-3, s1-s21).

        Returns per-engine assessments (latest cycle when ``last_only``) and the
        tabular features used (for monitoring).
        """
        name = model or self.champion
        if name not in self.thresholds:
            raise ModelNotAvailableError(name)
        tab, seq, meta = self.pipeline.transform(readings, last_only=last_only)
        p = self.score(name, tab, seq)
        rul = np.clip(self.rul_model.predict(tab), 0, None)
        factors = self.explain(tab, model=name) if explain else [[] for _ in range(len(tab))]
        thr = float(self.thresholds[name])
        counts = readings.groupby("engine_id")["cycle"].count()
        out = [
            EngineAssessment(
                engine_id=str(meta["engine_id"].iloc[i]),
                last_cycle=int(meta["cycle"].iloc[i]),
                n_cycles=int(counts.get(meta["engine_id"].iloc[i], 0)),
                model=name,
                failure_probability=round(float(p[i]), 6),
                threshold=round(thr, 6),
                alert=bool(p[i] >= thr),
                risk_band=risk_band(float(p[i]), thr),
                rul_estimate=round(float(rul[i]), 1),
                top_factors=factors[i],
                explanation_method=self.explanation_method(name) if explain else "",
            )
            for i in range(len(meta))
        ]
        return out, tab


def timed_predict(predictor: TurboPredictor, readings: pd.DataFrame, **kw):
    t0 = time.perf_counter()
    res, tab = predictor.predict(readings, **kw)
    return res, tab, (time.perf_counter() - t0) * 1000
