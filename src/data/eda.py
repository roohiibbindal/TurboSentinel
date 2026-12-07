"""Exploratory data analysis: summary statistics and static figures.

Writes reports/eda_summary.json and PNG figures to reports/figures/. The
Streamlit dashboard renders interactive (Plotly) versions of the same views.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger("data.eda")
SENSORS = [f"s{i}" for i in range(1, 22)]


def sensor_rul_correlation(df: pd.DataFrame) -> pd.Series:
    """Spearman correlation of each sensor with (capped) RUL on training engines."""
    rul = df["rul"].clip(upper=125)
    return df[SENSORS].corrwith(rul, method="spearman").fillna(0).sort_values()


def summarize(df: pd.DataFrame) -> dict:
    train = df[df["split"] == "train"]
    life = train.groupby(["subset", "engine_id"])["max_cycle"].first().groupby("subset")
    base = train[train["subset"].isin(["FD001", "FD003"])]
    return {
        "lifetime_cycles": life.describe().round(1).to_dict(orient="index"),
        "operating_regimes_per_subset": {
            s: int(g[["op1", "op2", "op3"]].round(0).drop_duplicates().shape[0])
            for s, g in train.groupby("subset")
        },
        "sensor_rul_spearman_base": sensor_rul_correlation(base).round(3).to_dict(),
        "sensor_std_base": base[SENSORS].std().round(5).to_dict(),
        "label_rate_by_split": df.groupby(["subset", "split"])["label"].mean().round(4).unstack().to_dict(),
    }


def figures(df: pd.DataFrame, out) -> None:
    out.mkdir(parents=True, exist_ok=True)
    base = df[(df["split"] == "train") & df["subset"].isin(["FD001", "FD003"])]

    # 1. lifetime distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    for s, g in df[df["split"] == "train"].groupby("subset"):
        ax.hist(g.groupby("engine_id")["max_cycle"].first(), bins=30, alpha=0.5, label=s)
    ax.set(xlabel="Cycles to failure", ylabel="Engines", title="Run-to-failure lifetime by subset")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "eda_lifetimes.png", dpi=150)
    plt.close(fig)

    # 2. degradation trajectories of the most RUL-correlated sensors
    corr = sensor_rul_correlation(base)
    top = corr.abs().sort_values(ascending=False).index[:4].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, s in zip(axes.ravel(), top, strict=True):
        for eid in base["engine_id"].unique()[:12]:
            g = base[base["engine_id"] == eid]
            ax.plot(g["rul"], g[s], lw=0.7, alpha=0.7)
        ax.invert_xaxis()
        ax.axvline(30, color="crimson", ls="--", lw=1)
        ax.set(title=f"{s} (Spearman vs RUL = {corr[s]:.2f})", xlabel="Remaining useful life (cycles)")
    fig.suptitle("Sensor degradation trajectories — 12 FD001/FD003 engines (dashed: 30-cycle window)")
    fig.tight_layout()
    fig.savefig(out / "eda_trajectories.png", dpi=150)
    plt.close(fig)

    # 3. operating settings: one regime (base) vs six (shift)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    samp = df[df["split"] == "train"].sample(8000, random_state=0)
    for s, g in samp.groupby("subset"):
        ax.scatter(g["op1"], g["op2"], s=4, alpha=0.4, label=s)
    ax.set(xlabel="op1 (altitude setting)", ylabel="op2 (Mach setting)", title="Operating regimes")
    ax.legend(markerscale=4)
    fig.tight_layout()
    fig.savefig(out / "eda_regimes.png", dpi=150)
    plt.close(fig)

    # 4. sensor correlation heatmap (base domain)
    keep = [s for s in SENSORS if base[s].std() > 1e-3]
    c = base[keep].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(keep)), keep, rotation=90)
    ax.set_yticks(range(len(keep)), keep)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Sensor correlation (FD001+FD003 train)")
    fig.tight_layout()
    fig.savefig(out / "eda_sensor_correlation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(cfg.path(cfg.data.interim_dir) / "cmapss_labelled.parquet")
    summary = summarize(df)
    path = cfg.path("reports/eda_summary.json")
    path.write_text(json.dumps(summary, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)))
    figures(df, cfg.path("reports/figures"))
    log.info("eda written", extra={"summary": str(path)})


if __name__ == "__main__":
    main()
