"""MLflow helpers: one place that decides where runs and registered models live."""
from __future__ import annotations

import os
from contextlib import contextmanager

import mlflow

from src.utils.config import PROJECT_ROOT


def setup_mlflow(experiment: str) -> str:
    """Use ``MLFLOW_TRACKING_URI`` when set (e.g. the Compose MLflow server),
    otherwise a local SQLite backend (needed for the model registry) with
    artifacts under ./mlruns."""
    uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(PROJECT_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experiment)
    return uri


@contextmanager
def run(name: str, tags: dict | None = None):
    with mlflow.start_run(run_name=name, tags=tags or {}) as r:
        yield r


def log_flat(prefix: str, d: dict) -> None:
    mlflow.log_metrics({f"{prefix}_{k}": float(v) for k, v in d.items()
                        if isinstance(v, (int, float)) and v == v})
