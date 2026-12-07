"""Parse raw C-MAPSS text files into a tidy, labelled table.

Output columns: engine_id, subset, split, unit, cycle, op1..op3, s1..s21, rul,
max_cycle, label. ``rul`` is the true remaining useful life at every cycle:

* train trajectories run to failure, so ``rul = last_cycle - cycle``;
* test trajectories are truncated and NASA publishes the RUL at the last observed
  cycle, so ``rul = rul_at_cut + last_cycle - cycle``.

The binary label is ``rul <= horizon`` (failure inside the maintenance window).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.validation import validate_readings
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("data.ingest")

OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
RAW_COLS = ["unit", "cycle", *OP_COLS, *SENSOR_COLS]


def read_raw_file(path: Path) -> pd.DataFrame:
    """Read one whitespace-separated C-MAPSS trajectory file."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, : len(RAW_COLS)]  # some mirrors carry trailing blank columns
    df.columns = RAW_COLS
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype("int32")
    return df


def label_subset(raw_dir: Path, subset: str, horizon: int) -> pd.DataFrame:
    """Load train and test trajectories of one subset and attach RUL labels."""
    frames = []
    for split in ("train", "test"):
        df = read_raw_file(raw_dir / f"{split}_{subset}.txt")
        last = df.groupby("unit")["cycle"].transform("max")
        if split == "train":
            rul = last - df["cycle"]
        else:
            rul_cut = pd.read_csv(raw_dir / f"RUL_{subset}.txt", header=None).iloc[:, 0].to_numpy()
            # RUL file row i corresponds to unit i+1
            rul_map = pd.Series(rul_cut, index=np.arange(1, len(rul_cut) + 1))
            rul = df["unit"].map(rul_map) + last - df["cycle"]
        df = df.assign(
            subset=subset,
            split=split,
            engine_id=[f"{subset}-{split}-{u:03d}" for u in df["unit"]],
            max_cycle=last.astype("int32"),
            rul=rul.astype("int32"),
        )
        df["label"] = (df["rul"] <= horizon).astype("int8")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    lead = ["engine_id", "subset", "split", "unit", "cycle"]
    return out[lead + [c for c in out.columns if c not in lead]]


def ingest(subsets: list[str], raw_dir: Path, horizon: int) -> pd.DataFrame:
    """Load, label and validate the requested subsets."""
    df = pd.concat([label_subset(raw_dir, s, horizon) for s in subsets], ignore_index=True)
    validate_readings(df)
    log.info(
        "ingested",
        extra={
            "subsets": subsets,
            "rows": len(df),
            "engines": int(df["engine_id"].nunique()),
            "positive_rate": round(float(df["label"].mean()), 4),
        },
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and label C-MAPSS")
    parser.add_argument("--to-db", action="store_true", help="also load readings into the SQL database")
    args = parser.parse_args()
    cfg = load_config()
    raw_dir = cfg.path(cfg.data.raw_dir)
    interim = cfg.path(cfg.data.interim_dir)
    interim.mkdir(parents=True, exist_ok=True)
    all_subsets = cfg.data.subsets_base + cfg.data.subsets_shift
    df = ingest(all_subsets, raw_dir, cfg.labels.horizon_cycles)
    df.to_parquet(interim / "cmapss_labelled.parquet", index=False)
    log.info("saved", extra={"path": str(interim / "cmapss_labelled.parquet")})
    if args.to_db:
        from src.data.db import load_readings

        load_readings(df)


if __name__ == "__main__":
    main()
