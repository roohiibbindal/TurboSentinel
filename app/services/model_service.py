"""Model-loading and prediction service.

Holds one ``TurboPredictor`` per process, supports hot reload after a model
promotion, converts API payloads into the DataFrame the feature pipeline
expects, and records every prediction for monitoring.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict

import pandas as pd

from app.models.orm import Prediction, get_sessionmaker
from app.schemas.prediction import EngineHistory
from src.inference.predictor import EngineAssessment, TurboPredictor
from src.utils.logging import get_logger

log = get_logger("app.model_service")


class ModelService:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self.predictor: TurboPredictor | None = None
        self.load_error: str | None = None

    def load(self) -> None:
        with self._lock:
            try:
                self.predictor = TurboPredictor(self.model_dir)
                self.load_error = None
            except Exception as exc:  # keep the API up; /health reports the failure
                self.predictor = None
                self.load_error = str(exc)
                log.error("model load failed", extra={"error": str(exc)})

    @property
    def ready(self) -> bool:
        return self.predictor is not None

    @staticmethod
    def to_frame(engines: list[EngineHistory]) -> pd.DataFrame:
        rows = [{"engine_id": e.engine_id, **r.model_dump()} for e in engines for r in e.readings]
        return pd.DataFrame(rows)

    def predict(
        self, engines: list[EngineHistory], model: str | None, explain: bool, user: str
    ) -> tuple[list[EngineAssessment], float]:
        if self.predictor is None:
            raise RuntimeError(self.load_error or "model not loaded")
        frame = self.to_frame(engines)
        t0 = time.perf_counter()
        results, tab = self.predictor.predict(frame, model=model, explain=explain)
        latency = (time.perf_counter() - t0) * 1000
        self._record(results, tab, latency / max(len(results), 1), user)
        return results, latency

    def _record(self, results: list[EngineAssessment], tab: pd.DataFrame, latency_ms: float, user: str) -> None:
        """Persist predictions + a compact feature snapshot for drift monitoring."""
        assert self.predictor is not None
        keep = [c for c in tab.columns if c.endswith("_last")][:16] + ["age_cycles"]
        try:
            with get_sessionmaker()() as s:
                for i, r in enumerate(results):
                    s.add(Prediction(
                        engine_id=r.engine_id, model_name=r.model, model_version=self.predictor.version,
                        n_cycles=r.n_cycles, last_cycle=r.last_cycle, failure_probability=r.failure_probability,
                        alert=int(r.alert), risk_band=r.risk_band, rul_estimate=r.rul_estimate,
                        latency_ms=latency_ms, requested_by=user,
                        features={k: round(float(tab.iloc[i][k]), 5) for k in keep if k in tab.columns},
                    ))
                s.commit()
        except Exception as exc:  # monitoring must never break serving
            log.error("prediction logging failed", extra={"error": str(exc)})

    def info(self) -> dict:
        assert self.predictor is not None
        m = self.predictor.manifest
        champ = m["champion"]
        return {
            "model_version": m["model_version"], "champion": champ,
            "served_models": self.predictor.available_models, "thresholds": m["thresholds"],
            "window": m["window"], "horizon_cycles": m["horizon_cycles"],
            "training_domain": m.get("training_domain", []), "trained_at": m.get("trained_at", ""),
            "test_metrics": m.get("test_metrics", {}).get(champ, {}),
        }


def assessment_dict(a: EngineAssessment) -> dict:
    return asdict(a)
