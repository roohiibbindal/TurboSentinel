"""Sensor preprocessing fitted on training engines only.

Steps (all statistics learned in ``fit`` and frozen for ``transform``):

1. Operating-regime assignment: K-Means on the three operating settings. The base
   model sees a single regime (FD001/FD003); retraining on multi-condition data
   (FD002/FD004) learns six. Unseen data is mapped to the nearest centroid.
2. Sensor selection: drop sensors whose pooled within-regime coefficient of
   variation is below a threshold (constant sensors carry no degradation signal).
3. Regime-wise standardisation (z-scores per regime).
4. Outlier treatment: winsorise z-scores at training quantiles; counts are kept.
5. Missing-value treatment: NaNs become 0 after standardisation (= regime mean).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


@dataclass
class SensorPreprocessor:
    sensors: list[str]
    op_settings: list[str]
    variance_threshold: float = 1e-4
    clip_quantiles: tuple[float, float] = (0.001, 0.999)
    n_regimes: int = 1
    seed: int = 42

    # learned state
    kmeans_: KMeans | None = None
    selected_: list[str] = field(default_factory=list)
    dropped_: list[str] = field(default_factory=list)
    mean_: np.ndarray | None = None  # (n_regimes, n_selected)
    std_: np.ndarray | None = None
    clip_lo_: np.ndarray | None = None
    clip_hi_: np.ndarray | None = None
    stats_: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ fit
    def _regimes(self, df: pd.DataFrame) -> np.ndarray:
        if self.n_regimes <= 1 or self.kmeans_ is None:
            return np.zeros(len(df), dtype=int)
        ops = df[self.op_settings].to_numpy(dtype=float)
        return self.kmeans_.predict(ops)

    def fit(self, df: pd.DataFrame) -> SensorPreprocessor:
        if self.n_regimes > 1:
            ops = df[self.op_settings].to_numpy(dtype=float)
            self.kmeans_ = KMeans(n_clusters=self.n_regimes, n_init=10, random_state=self.seed).fit(ops)
        regimes = self._regimes(df)
        raw = df[self.sensors].to_numpy(dtype=float)

        # pooled within-regime relative std (coefficient of variation) per sensor;
        # scale-free, so low-magnitude but informative sensors (e.g. s10) survive
        pooled = np.zeros(len(self.sensors))
        for r in np.unique(regimes):
            block = raw[regimes == r]
            cv = np.nanstd(block, axis=0) / (np.abs(np.nanmean(block, axis=0)) + 1e-12)
            pooled += cv * len(block)
        pooled /= len(raw)
        keep = pooled > self.variance_threshold
        self.selected_ = [s for s, k in zip(self.sensors, keep, strict=True) if k]
        self.dropped_ = [s for s, k in zip(self.sensors, keep, strict=True) if not k]

        sel = raw[:, keep]
        self.mean_ = np.zeros((max(self.n_regimes, 1), sel.shape[1]))
        self.std_ = np.ones_like(self.mean_)
        for r in range(max(self.n_regimes, 1)):
            block = sel[regimes == r]
            if len(block):
                self.mean_[r] = np.nanmean(block, axis=0)
                self.std_[r] = np.nanstd(block, axis=0) + 1e-8
        z = (sel - self.mean_[regimes]) / self.std_[regimes]
        lo, hi = self.clip_quantiles
        self.clip_lo_ = np.nanquantile(z, lo, axis=0)
        self.clip_hi_ = np.nanquantile(z, hi, axis=0)
        self.stats_ = {
            "train_rows": int(len(df)),
            "selected_sensors": self.selected_,
            "dropped_sensors": self.dropped_,
            "train_missing": int(np.isnan(sel).sum()),
            "train_clipped": int(((z < self.clip_lo_) | (z > self.clip_hi_)).sum()),
        }
        return self

    # ------------------------------------------------------------ transform
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a frame with id columns plus standardised selected sensors."""
        if self.mean_ is None:
            raise RuntimeError("SensorPreprocessor must be fitted before transform")
        regimes = np.clip(self._regimes(df), 0, self.mean_.shape[0] - 1)
        sel = df[self.selected_].to_numpy(dtype=float)
        z = (sel - self.mean_[regimes]) / self.std_[regimes]
        n_missing = int(np.isnan(z).sum())
        z = np.nan_to_num(z, nan=0.0)
        n_clipped = int(((z < self.clip_lo_) | (z > self.clip_hi_)).sum())
        z = np.clip(z, self.clip_lo_, self.clip_hi_)
        out = pd.DataFrame(z.astype(np.float32), columns=self.selected_, index=df.index)
        id_cols = [c for c in ("engine_id", "subset", "split", "cycle", "rul", "label") if c in df.columns]
        out = pd.concat([df[id_cols], out], axis=1)
        out["regime"] = regimes
        out.attrs["n_missing"] = n_missing
        out.attrs["n_clipped"] = n_clipped
        return out
