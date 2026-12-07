"""Shared fixtures: a small synthetic fleet in exact C-MAPSS format so unit and
integration tests run without downloading data or training real models."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("LOG_LEVEL", "WARNING")

BASE = {"s1": 518.67, "s2": 642.5, "s3": 1590.0, "s4": 1408.0, "s5": 14.62, "s6": 21.61, "s7": 553.4,
        "s8": 2388.1, "s9": 9065.0, "s10": 1.3, "s11": 47.5, "s12": 521.4, "s13": 2388.1, "s14": 8143.0,
        "s15": 8.44, "s16": 0.03, "s17": 393.0, "s18": 2388.0, "s19": 100.0, "s20": 38.8, "s21": 23.3}
DRIFT = {"s2": 0.6, "s3": 9.0, "s4": 12.0, "s7": -2.5, "s11": 0.8, "s12": -2.2, "s15": 0.08, "s17": 3.0,
         "s20": -0.4, "s21": -0.25, "s9": 15.0, "s14": 10.0}  # change from new to failed
CONSTANT = {"s1", "s5", "s16", "s18", "s19"}


def synth_engine(unit: int, life: int, rng: np.random.Generator) -> pd.DataFrame:
    t = np.arange(1, life + 1)
    health = (t / life) ** 2.2
    data = {"unit": unit, "cycle": t, "op1": rng.normal(0, 0.002, life), "op2": rng.normal(0, 0.0002, life),
            "op3": np.full(life, 100.0)}
    for s, base in BASE.items():
        noise = 0 if s in CONSTANT else abs(base) * 4e-4
        data[s] = base + DRIFT.get(s, 0.0) * health + rng.normal(0, noise, life)
    return pd.DataFrame(data)


def write_cmapss(dir_: Path, subset: str = "FD001", n_train: int = 24, n_test: int = 8, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    dir_.mkdir(parents=True, exist_ok=True)
    train = pd.concat([synth_engine(u, int(rng.integers(120, 220)), rng) for u in range(1, n_train + 1)])
    tests, ruls = [], []
    for u in range(1, n_test + 1):
        full = synth_engine(u, int(rng.integers(120, 220)), rng)
        cut = int(rng.integers(40, len(full) - 5))
        tests.append(full.iloc[:cut])
        ruls.append(len(full) - cut)
    fmt = {"float_format": "%.4f", "sep": " ", "header": False, "index": False}
    train.to_csv(dir_ / f"train_{subset}.txt", **fmt)
    pd.concat(tests).to_csv(dir_ / f"test_{subset}.txt", **fmt)
    pd.Series(ruls).to_csv(dir_ / f"RUL_{subset}.txt", header=False, index=False)
    return dir_


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory) -> Path:
    return write_cmapss(tmp_path_factory.mktemp("raw"))


@pytest.fixture(scope="session")
def labelled(raw_dir) -> pd.DataFrame:
    from src.data.ingest import label_subset

    return label_subset(raw_dir, "FD001", horizon=30)


@pytest.fixture(scope="session")
def fitted_pipeline(labelled):
    from src.features.pipeline import FeaturePipeline

    train = labelled[labelled["split"] == "train"]
    return FeaturePipeline(sensors=list(BASE), op_settings=["op1", "op2", "op3"], window=30,
                           variance_threshold=1e-6, clip_quantiles=(0.001, 0.999),
                           correlation_threshold=0.98).fit(train)


@pytest.fixture(scope="session")
def trained_bundle_available() -> bool:
    return (ROOT / "artifacts" / "models" / "manifest.json").exists()
