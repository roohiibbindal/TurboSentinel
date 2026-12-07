"""Load the processed splits written by ``src.features.build``."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.windowing import META_COLS
from src.utils.config import Config


@dataclass
class Split:
    name: str
    tab: pd.DataFrame      # tabular features only
    seq: np.ndarray        # (N, W, F)
    meta: pd.DataFrame     # engine_id, subset, split, cycle, rul, label

    @property
    def y(self) -> np.ndarray:
        return self.meta["label"].to_numpy()


def load_split(cfg: Config, name: str, tab_columns: list[str]) -> Split:
    d = cfg.path(cfg.data.processed_dir)
    full = pd.read_parquet(d / f"{name}_tab.parquet")
    meta_cols = [c for c in META_COLS if c in full.columns]
    seq = np.load(d / f"{name}_seq.npy", mmap_mode=None)
    return Split(name, full[tab_columns], seq, full[meta_cols])


def load_splits(cfg: Config) -> dict[str, Split]:
    summary = json.loads((cfg.path(cfg.data.processed_dir) / "feature_summary.json").read_text())
    cols = summary["tabular_columns"]
    return {n: load_split(cfg, n, cols) for n in ("train", "val", "test")}
