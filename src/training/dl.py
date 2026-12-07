"""Training loop for the sequence models: GPU when available, CPU fallback,
early stopping on validation PR-AUC, LR scheduling and full loss histories.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import optuna
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.networks import LSTMAttentionClassifier, TemporalCNNClassifier, build_network
from src.utils.logging import get_logger
from src.utils.repro import get_device, set_seed

log = get_logger("training.dl")


@dataclass
class DLResult:
    model: nn.Module
    history: dict = field(default_factory=dict)
    best_epoch: int = 0
    train_seconds: float = 0.0


def _loader(X: np.ndarray, y: np.ndarray, batch: int, shuffle: bool, seed: int = 0) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, generator=g if shuffle else None)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch: int = 2048, device: str | None = None) -> np.ndarray:
    device = device or next(model.parameters()).device.type
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[i : i + batch])).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def train_network(
    model: nn.Module,
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    epochs: int, patience: int, batch_size: int, lr: float,
    weight_decay: float = 1e-4, seed: int = 42, verbose: bool = True,
) -> DLResult:
    set_seed(seed)
    device = get_device()
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    loss_fn = nn.BCEWithLogitsLoss()
    tr_loader = _loader(X_tr, y_tr, batch_size, shuffle=True, seed=seed)
    hist = {"train_loss": [], "val_loss": [], "val_pr_auc": [], "lr": []}
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running, n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * len(xb)
            n += len(xb)
        p_va = predict_proba(model, X_va, device=device)
        p_clip = np.clip(p_va, 1e-7, 1 - 1e-7)
        val_loss = float(-np.mean(y_va * np.log(p_clip) + (1 - y_va) * np.log(1 - p_clip)))
        ap = float(average_precision_score(y_va, p_va))
        hist["train_loss"].append(running / n)
        hist["val_loss"].append(val_loss)
        hist["val_pr_auc"].append(ap)
        hist["lr"].append(opt.param_groups[0]["lr"])
        sched.step(ap)
        if verbose:
            log.info("epoch", extra={"epoch": epoch, "train_loss": round(running / n, 4),
                                     "val_loss": round(val_loss, 4), "val_pr_auc": round(ap, 4)})
        if ap > best + 1e-4:
            best, best_state, best_epoch, bad = ap, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return DLResult(model.cpu(), hist, best_epoch, time.perf_counter() - t0)


def tune_lstm(X_tr, y_tr, X_va, y_va, n_trials: int, batch_size: int, seed: int) -> tuple[dict, optuna.Study]:
    """Small Optuna search over LSTM capacity, regularisation and learning rate."""
    n_feat = X_tr.shape[2]

    def objective(trial: optuna.Trial) -> float:
        hidden = trial.suggest_categorical("hidden", [32, 64, 96])
        layers = trial.suggest_int("layers", 1, 2)
        dropout = trial.suggest_float("dropout", 0.0, 0.4)
        lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        model = LSTMAttentionClassifier(n_feat, hidden=hidden, layers=layers, dropout=dropout)
        res = train_network(model, X_tr, y_tr, X_va, y_va, epochs=8, patience=3,
                            batch_size=batch_size, lr=lr, seed=seed, verbose=False)
        return max(res.history["val_pr_auc"])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                study_name="lstm_pr_auc")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), study


def make_tcn(n_features: int) -> TemporalCNNClassifier:
    return TemporalCNNClassifier(n_features, channels=64, dilations=(1, 2, 4, 8), dropout=0.2)


def save_network(model: nn.Module, path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), "extra": extra or {}}, path)


def load_network(path: Path) -> nn.Module:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_network(ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
