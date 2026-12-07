"""End-to-end feature pipeline shared by training, batch scoring and the API.

A single fitted ``FeaturePipeline`` object is serialised next to the models, so
the exact same transformations run offline and online (no training/serving skew).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.preprocessing import SensorPreprocessor
from src.features.windowing import make_sequences, window_features


@dataclass
class FeaturePipeline:
    sensors: list[str]
    op_settings: list[str]
    window: int
    variance_threshold: float
    clip_quantiles: tuple[float, float]
    correlation_threshold: float
    n_regimes: int = 1
    seed: int = 42

    pre_: SensorPreprocessor | None = None
    tab_columns_: list[str] = field(default_factory=list)
    corr_dropped_: list[str] = field(default_factory=list)

    @property
    def seq_features(self) -> list[str]:
        assert self.pre_ is not None
        return self.pre_.selected_

    @staticmethod
    def _sorted(df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_values(["engine_id", "cycle"], kind="stable").reset_index(drop=True)

    def fit(self, train: pd.DataFrame) -> FeaturePipeline:
        train = self._sorted(train)
        self.pre_ = SensorPreprocessor(
            sensors=self.sensors,
            op_settings=self.op_settings,
            variance_threshold=self.variance_threshold,
            clip_quantiles=self.clip_quantiles,
            n_regimes=self.n_regimes,
            seed=self.seed,
        ).fit(train)
        norm = self.pre_.transform(train)
        X, meta = make_sequences(norm, self.seq_features, self.window)
        tab = window_features(X, self.seq_features, meta["cycle"].to_numpy())
        self.tab_columns_, self.corr_dropped_ = self._correlation_filter(tab)
        return self

    def _correlation_filter(self, tab: pd.DataFrame) -> tuple[list[str], list[str]]:
        """Greedy removal of one feature from every highly correlated pair."""
        std = tab.std()
        cols = [c for c in tab.columns if std[c] > 1e-8]
        sample = tab[cols].sample(min(len(tab), 20_000), random_state=self.seed)
        corr = sample.corr().abs().to_numpy().copy()
        np.fill_diagonal(corr, 0)
        keep = np.ones(len(cols), dtype=bool)
        for i in range(len(cols)):
            if not keep[i]:
                continue
            dup = (corr[i] > self.correlation_threshold) & keep
            dup[: i + 1] = False
            keep[dup] = False
        kept = [c for c, k in zip(cols, keep, strict=True) if k]
        dropped = [c for c in tab.columns if c not in kept]
        return kept, dropped

    # ---------------------------------------------------------- transforms
    def transform(
        self, df: pd.DataFrame, last_only: bool = False
    ) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """Return (tabular features, sequences, metadata) for every scored cycle."""
        if self.pre_ is None:
            raise RuntimeError("FeaturePipeline is not fitted")
        df = self._sorted(df)
        norm = self.pre_.transform(df)
        X, meta = make_sequences(norm, self.seq_features, self.window, last_only=last_only)
        tab = window_features(X, self.seq_features, meta["cycle"].to_numpy())[self.tab_columns_]
        return tab, X, meta

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> FeaturePipeline:
        return joblib.load(path)

    def summary(self) -> dict:
        assert self.pre_ is not None
        return {
            "window": self.window,
            "n_regimes": self.n_regimes,
            "sequence_features": self.seq_features,
            "n_tabular_features": len(self.tab_columns_),
            "correlation_dropped": len(self.corr_dropped_),
            **self.pre_.stats_,
        }
