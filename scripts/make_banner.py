"""Render docs/banner.png: project title over real sensor-degradation trajectories."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_parquet(ROOT / "data/interim/cmapss_labelled.parquet")
tr = df[(df.subset == "FD001") & (df.split == "train")]
cmp_ = {r["model"]: r for r in json.loads((ROOT / "artifacts/metrics/model_comparison.json").read_text())}
manifest = json.loads((ROOT / "artifacts/models/manifest.json").read_text())
champ = cmp_[manifest["champion"]]
rul = json.loads((ROOT / "artifacts/metrics/rul_metrics.json").read_text())["last_cycle_official"]
rt = json.loads((ROOT / "artifacts/metrics/retrain_report.json").read_text())["results"]

fig = plt.figure(figsize=(16, 4.2), dpi=150)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
grad = np.linspace(0, 1, 512)[None, :]
ax.imshow(grad, extent=[0, 1, 0, 1], aspect="auto", cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
    "g", ["#081a33", "#0b2545", "#13315c", "#1d4e89"]), zorder=0)
ax2 = fig.add_axes([0.6, 0.08, 0.38, 0.84])
ax2.axis("off")
for i, eid in enumerate(tr.engine_id.unique()[:40]):
    g = tr[tr.engine_id == eid]
    ax2.plot(-g["rul"], g["s11"].rolling(5, min_periods=1).mean(), color="#5aa9ff" if i % 3 else "#13a89e", alpha=0.35, lw=0.9)
ax2.axvspan(-30, 0, color="#d1495b", alpha=0.18)
ax2.text(-15, ax2.get_ylim()[1], "30-cycle\nfailure window", color="#ffb3bd", ha="center", va="top", fontsize=9)
ax.text(0.035, 0.76, "TurboSentinel", color="white", fontsize=40, fontweight="bold", va="center")
ax.text(0.037, 0.56, "Predictive-maintenance intelligence for turbofan fleets", color="#c9d6e8", fontsize=15, va="center")
chips = [f"Test PR-AUC {champ['test_pr_auc']:.3f}", f"RUL RMSE {rul['rmse']:.1f} cycles",
         f"Drift recovery: PR-AUC {rt['champion_' + manifest['champion']]['shift_test']['pr_auc']:.2f} → "
         f"{rt['lightgbm_retrained']['shift_test']['pr_auc']:.2f}",
         "ML + DL · MLflow · FastAPI · Docker"]
for i, c in enumerate(chips):
    x, y, w = 0.037 + (i % 2) * 0.27, 0.27 - (i // 2) * 0.12, 0.255
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, 0.095, boxstyle="round,pad=0,rounding_size=0.02",
                                                   fc="#ffffff22", ec="#ffffff55", lw=1, transform=ax.transAxes))
    ax.text(x + w / 2, y + 0.047, c, color="white", fontsize=10.5, ha="center", va="center", fontweight="bold")
ax.text(0.037, 0.045, "NASA C-MAPSS run-to-failure data · HPC static pressure (s11) trajectories shown right",
        color="#8ea6c4", fontsize=9)
(ROOT / "docs").mkdir(exist_ok=True)
fig.savefig(ROOT / "docs/banner.png", dpi=150)
print("saved docs/banner.png")
