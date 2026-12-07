"""Typed configuration loading.

The YAML file in ``configs/config.yaml`` is parsed into Pydantic models so that a
typo in a key fails loudly at start-up instead of silently changing an experiment.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


class ProjectCfg(BaseModel):
    name: str
    seed: int = 42


class DataCfg(BaseModel):
    mirrors: list[str]
    subsets_base: list[str]
    subsets_shift: list[str]
    raw_dir: str
    interim_dir: str
    processed_dir: str
    monitoring_dir: str


class LabelCfg(BaseModel):
    horizon_cycles: int = Field(gt=0)
    rul_cap: int = Field(gt=0)


class FeatureCfg(BaseModel):
    window: int = Field(gt=1)
    sensors: list[str]
    op_settings: list[str]
    variance_threshold: float
    correlation_threshold: float
    outlier_clip_quantiles: tuple[float, float]
    regime_clusters_base: int = 1
    regime_clusters_retrain: int = 6


class SplitCfg(BaseModel):
    val_fraction: float = Field(gt=0, lt=1)


class DLCfg(BaseModel):
    epochs: int
    patience: int
    batch_size: int
    lr: float


class TrainingCfg(BaseModel):
    optuna_trials_gbm: int
    optuna_trials_dl: int
    dl: DLCfg
    threshold_objective: str = "cost"
    cost_false_negative: float = 10.0
    cost_false_positive: float = 1.0


class MlflowCfg(BaseModel):
    experiment: str
    registered_model: str


class MonitoringCfg(BaseModel):
    psi_warn: float
    psi_alert: float
    drift_share_alert: float


class Config(BaseModel):
    project: ProjectCfg
    data: DataCfg
    labels: LabelCfg
    features: FeatureCfg
    split: SplitCfg
    training: TrainingCfg
    mlflow: MlflowCfg
    monitoring: MonitoringCfg

    def path(self, rel: str) -> Path:
        """Resolve a config-relative path against the project root."""
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p


@lru_cache(maxsize=4)
def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """Load and validate the pipeline configuration."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config.model_validate(raw)
