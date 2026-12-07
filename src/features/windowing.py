"""Sliding-window construction for sequence (DL) and tabular (ML) models.

Every cycle of every engine becomes one sample whose input is the preceding
``window`` cycles. Engines with fewer cycles than the window are left-padded by
repeating their first reading, which lets the system score engines early in
their service life (and short official test trajectories).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

META_COLS = ["engine_id", "subset", "split", "cycle", "rul", "label"]


def make_sequences(
    norm: pd.DataFrame, feature_cols: list[str], window: int, last_only: bool = False
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build ``(N, window, F)`` float32 sequences plus aligned metadata.

    ``norm`` must be sorted by (engine_id, cycle). With ``last_only`` only the most
    recent window of each engine is returned (online scoring).
    """
    seqs, metas = [], []
    meta_cols = [c for c in META_COLS if c in norm.columns]
    for _, g in norm.groupby("engine_id", sort=False):
        arr = g[feature_cols].to_numpy(dtype=np.float32)
        pad = np.repeat(arr[:1], window - 1, axis=0)
        padded = np.concatenate([pad, arr], axis=0)
        win = sliding_window_view(padded, window_shape=window, axis=0)  # (T, F, W)
        win = np.transpose(win, (0, 2, 1))
        m = g[meta_cols]
        if last_only:
            win, m = win[-1:], m.iloc[-1:]
        seqs.append(win)
        metas.append(m)
    X = np.ascontiguousarray(np.concatenate(seqs, axis=0), dtype=np.float32)
    meta = pd.concat(metas, ignore_index=True)
    return X, meta


def window_features(X: np.ndarray, feature_cols: list[str], cycles: np.ndarray) -> pd.DataFrame:
    """Hand-crafted degradation descriptors for gradient-boosted trees.

    For each sensor: last value, window mean/std/min/max, OLS slope, net change
    and an exponentially weighted mean (recent cycles weigh more).
    """
    n, w, _ = X.shape
    t = np.arange(w, dtype=np.float32)
    t_c = t - t.mean()
    slope = np.einsum("nwf,w->nf", X, t_c) / float((t_c**2).sum())
    ew = 0.85 ** (w - 1 - t)
    ew = ew / ew.sum()
    blocks = {
        "last": X[:, -1, :],
        "mean": X.mean(axis=1),
        "std": X.std(axis=1),
        "min": X.min(axis=1),
        "max": X.max(axis=1),
        "slope": slope,
        "delta": X[:, -1, :] - X[:, 0, :],
        "ewm": np.einsum("nwf,w->nf", X, ew.astype(np.float32)),
    }
    cols, mats = [], []
    for stat, mat in blocks.items():
        cols += [f"{c}_{stat}" for c in feature_cols]
        mats.append(mat)
    df = pd.DataFrame(np.concatenate(mats, axis=1).astype(np.float32), columns=cols)
    df["age_cycles"] = cycles.astype(np.float32)
    assert len(df) == n
    return df
