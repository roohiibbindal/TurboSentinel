"""MLflow pyfunc wrapper so the whole predictor (feature pipeline + models) is
versioned in the MLflow Model Registry as one deployable unit."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.utils.config import PROJECT_ROOT


class TurboSentinelPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from src.inference.predictor import TurboPredictor

        self.predictor = TurboPredictor(context.artifacts["model_dir"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        res, _ = self.predictor.predict(model_input)
        return pd.DataFrame([asdict(r) for r in res]).drop(columns=["top_factors", "explanation_method"])


def register_champion(model_dir: Path, registered_name: str, champion: str, test_metrics: dict,
                      alias: str = "champion") -> str:
    """Log the predictor as a pyfunc model, register a new version and point ``alias`` at it."""
    keep = ["manifest.json", "feature_pipeline.joblib", "lightgbm_optuna.joblib", "xgboost.joblib",
            "logistic_regression.joblib", "lstm_attention.pt", "temporal_cnn.pt", "rul_lightgbm.joblib"]
    stage = model_dir.parent / f"_registry_staging_{alias}"
    stage.mkdir(exist_ok=True)
    for f in keep:
        src = model_dir / f
        if src.exists():
            (stage / f).write_bytes(src.read_bytes())
    with mlflow.start_run(run_name=f"register-{alias}-{champion}", tags={"family": "registry"}):
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in test_metrics.items() if isinstance(v, (int, float))})
        info = mlflow.pyfunc.log_model(
            name="turbosentinel",
            python_model=TurboSentinelPyfunc(),
            artifacts={"model_dir": str(stage)},
            code_paths=[str(PROJECT_ROOT / "src")],
            registered_model_name=registered_name,
        )
    client = MlflowClient()
    version = str(info.registered_model_version)
    client.set_registered_model_alias(registered_name, alias, version)
    client.set_model_version_tag(registered_name, version, "champion_model", champion)
    import shutil

    shutil.rmtree(stage, ignore_errors=True)
    return version
