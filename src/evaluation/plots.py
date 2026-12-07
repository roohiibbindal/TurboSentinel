"""Static evaluation figures (PNG) written to reports/figures and logged to MLflow."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#1f4e79", "#2e86c1", "#17a589", "#d68910", "#c0392b", "#7d3c98", "#566573", "#a04000", "#138d75"]


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def confusion_matrices(cms: dict[str, dict], path: Path) -> Path:
    n = len(cms)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows), squeeze=False)
    for ax, (name, m) in zip(axes.ravel(), cms.items(), strict=False):
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > mat.max() / 2 else "black", fontsize=11)
        ax.set_xticks([0, 1], ["healthy", "alert"])
        ax.set_yticks([0, 1], ["> 30 cyc", "<= 30 cyc"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name}\nthr={m['threshold']:.3f}", fontsize=10)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Confusion matrices - official NASA test fleet (FD001+FD003)")
    return _save(fig, path)


def roc_pr(curves: dict[str, dict], metrics: dict[str, dict], path: Path) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    for i, (name, c) in enumerate(curves.items()):
        col = PALETTE[i % len(PALETTE)]
        a1.plot(c["fpr"], c["tpr"], color=col, lw=1.6, label=f"{name} ({metrics[name]['roc_auc']:.3f})")
        a2.plot(c["recall"], c["precision"], color=col, lw=1.6, label=f"{name} ({metrics[name]['pr_auc']:.3f})")
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test)")
    a1.legend(fontsize=8, loc="lower right")
    a2.legend(fontsize=8, loc="upper right")
    return _save(fig, path)


def learning_curves(histories: dict[str, dict], path: Path) -> Path:
    names = [n for n, h in histories.items() if h]
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)
    for ax, name in zip(axes.ravel(), names, strict=True):
        h = histories[name]
        if "train_loss" in h:
            ax.plot(range(1, len(h["train_loss"]) + 1), h["train_loss"], label="train BCE")
            ax.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], label="val BCE")
            ax2 = ax.twinx()
            ax2.plot(range(1, len(h["val_pr_auc"]) + 1), h["val_pr_auc"], color="#17a589", ls="--",
                     label="val PR-AUC")
            ax2.set_ylabel("val PR-AUC")
            ax.set_xlabel("epoch")
        else:
            ax.plot(h["train_logloss"], label="train logloss")
            ax.plot(h["val_logloss"], label="val logloss")
            ax.set_xlabel("boosting iteration")
        ax.set_title(name)
        ax.legend(loc="upper right", fontsize=8)
    return _save(fig, path)


def feature_importance(importance: pd.Series, path: Path, title: str, top: int = 20) -> Path:
    s = importance.sort_values(ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(s) + 1.2))
    ax.barh(s.index, s.values, color="#2e86c1")
    ax.set_title(title)
    return _save(fig, path)


def lead_time_hist(lead_times: list[int], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(lead_times, bins=range(0, 32, 2), color="#17a589", edgecolor="white")
    ax.set(xlabel="RUL at first in-window alert (cycles)", ylabel="Engines",
           title="Alert lead time - test engines that entered the 30-cycle window")
    return _save(fig, path)
