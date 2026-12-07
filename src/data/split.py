"""Leakage-safe splitting.

Consecutive cycles of the same engine are highly autocorrelated, so a random row
split would leak an engine's future into training. Splits are therefore grouped
by ``engine_id``: every engine lives in exactly one of train / validation. The
test set is NASA's official, separately simulated test fleet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def grouped_train_val_split(
    df: pd.DataFrame, val_fraction: float, seed: int, stratify_col: str = "subset"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training engines into train/val, stratified by subset (fault-mode mix)."""
    rng = np.random.default_rng(seed)
    val_ids: list[str] = []
    for _, g in df.groupby(stratify_col):
        ids = np.array(sorted(g["engine_id"].unique()))
        n_val = max(1, int(round(len(ids) * val_fraction)))
        val_ids.extend(rng.choice(ids, size=n_val, replace=False).tolist())
    is_val = df["engine_id"].isin(set(val_ids))
    train, val = df[~is_val].copy(), df[is_val].copy()
    assert not set(train["engine_id"]) & set(val["engine_id"]), "engine leakage between splits"
    return train, val
