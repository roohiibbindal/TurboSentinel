"""Monitoring reference distribution.

Training/validation engines are complete run-to-failure trajectories, but a live
fleet is observed at random points of its life (engines are mid-service, as in
NASA's truncated test trajectories). Comparing live batches against full
lifecycles would raise "drift" alarms that are only a life-stage mix effect.

The reference is therefore an *operational snapshot* of the validation engines:
each engine is cut at a random point of its life (seeded), keeping the cycles up
to the cut, which mirrors how in-service engines are observed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def operational_snapshot(meta: pd.DataFrame, seed: int = 0, n_draws: int = 3,
                         min_frac: float = 0.2) -> np.ndarray:
    """Row indices of ``meta`` forming ``n_draws`` random in-service snapshots per engine."""
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in meta.groupby("engine_id", sort=False):
        idx = g.index.to_numpy()
        life = len(idx)
        for _ in range(n_draws):
            cut = int(rng.integers(max(1, int(life * min_frac)), life + 1))
            keep.append(idx[:cut])
    return np.concatenate(keep)


def build_reference(val_meta: pd.DataFrame, val_tab: pd.DataFrame, val_pred: np.ndarray, seed: int) -> pd.DataFrame:
    meta = val_meta.reset_index(drop=True)
    tab = val_tab.reset_index(drop=True)
    idx = operational_snapshot(meta, seed)
    ref = pd.concat([meta.iloc[idx].reset_index(drop=True), tab.iloc[idx].reset_index(drop=True)], axis=1)
    ref["prediction"] = np.asarray(val_pred)[idx]
    return ref


def main() -> None:
    """Rebuild data/monitoring/reference.parquet from the processed validation split
    and the current champion (no retraining needed)."""
    from src.inference.predictor import TurboPredictor
    from src.training.data import load_splits
    from src.utils.config import load_config

    cfg = load_config()
    va = load_splits(cfg)["val"]
    pred = TurboPredictor(cfg.path("artifacts/models"))
    p = pred.score(pred.champion, va.tab, va.seq)
    ref = build_reference(va.meta, va.tab, p, cfg.project.seed)
    out = cfg.path(cfg.data.monitoring_dir) / "reference.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    ref.to_parquet(out, index=False)
    print(f"reference rows={len(ref)} positive_rate={ref['label'].mean():.4f} mean_pred={ref['prediction'].mean():.4f}")


if __name__ == "__main__":
    main()
