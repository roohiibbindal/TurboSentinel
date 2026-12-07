"""Build model-ready datasets for the base domain (FD001 + FD003).

Outputs (data/processed/):
    {train,val,test}_tab.parquet   tabular window features + metadata
    {train,val,test}_seq.npy       (N, window, F) float32 sequences
    feature_summary.json           what the pipeline kept / dropped
and artifacts/models/feature_pipeline.joblib (used verbatim by the API).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.split import grouped_train_val_split
from src.data.validation import data_quality_report
from src.features.pipeline import FeaturePipeline
from src.utils.config import Config, load_config
from src.utils.logging import get_logger

log = get_logger("features.build")


def load_labelled(cfg: Config) -> pd.DataFrame:
    return pd.read_parquet(cfg.path(cfg.data.interim_dir) / "cmapss_labelled.parquet")


def base_splits(cfg: Config, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    base = df[df["subset"].isin(cfg.data.subsets_base)]
    train_all = base[base["split"] == "train"]
    train, val = grouped_train_val_split(train_all, cfg.split.val_fraction, cfg.project.seed)
    test = base[base["split"] == "test"].copy()
    return {"train": train, "val": val, "test": test}


def make_pipeline(cfg: Config, n_regimes: int) -> FeaturePipeline:
    f = cfg.features
    return FeaturePipeline(
        sensors=f.sensors,
        op_settings=f.op_settings,
        window=f.window,
        variance_threshold=f.variance_threshold,
        clip_quantiles=tuple(f.outlier_clip_quantiles),
        correlation_threshold=f.correlation_threshold,
        n_regimes=n_regimes,
        seed=cfg.project.seed,
    )


def save_split(cfg: Config, name: str, tab: pd.DataFrame, X: np.ndarray, meta: pd.DataFrame) -> None:
    out = cfg.path(cfg.data.processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([meta.reset_index(drop=True), tab.reset_index(drop=True)], axis=1).to_parquet(
        out / f"{name}_tab.parquet", index=False
    )
    np.save(out / f"{name}_seq.npy", X)


def main() -> None:
    cfg = load_config()
    df = load_labelled(cfg)
    data_quality_report(df, cfg.path("reports/data_quality.json"))
    splits = base_splits(cfg, df)
    pipe = make_pipeline(cfg, cfg.features.regime_clusters_base).fit(splits["train"])
    pipe.save(cfg.path("artifacts/models/feature_pipeline.joblib"))
    sizes = {}
    for name, part in splits.items():
        tab, X, meta = pipe.transform(part)
        save_split(cfg, name, tab, X, meta)
        sizes[name] = {
            "engines": int(part["engine_id"].nunique()),
            "samples": int(len(meta)),
            "positives": int(meta["label"].sum()),
            "positive_rate": round(float(meta["label"].mean()), 4),
        }
    summary = {**pipe.summary(), "splits": sizes, "tabular_columns": pipe.tab_columns_}
    (cfg.path(cfg.data.processed_dir) / "feature_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("features built", extra={"splits": sizes, "n_tab": len(pipe.tab_columns_)})


if __name__ == "__main__":
    main()
