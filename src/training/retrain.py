"""Drift-triggered retraining with transfer learning and a champion/challenger gate.

Triggered when monitoring raises an alert (see ``src.monitoring.simulate``):

1. Build a regime-aware feature pipeline (K-Means on operating settings, six
   regimes, per-regime standardisation) on base + newly labelled shift-domain
   engines (FD002/FD004 training trajectories). The sensor set is pinned to the
   base model's so network input shapes stay compatible.
2. Retrain LightGBM with the base model's Optuna-selected hyper-parameters.
3. Transfer learning for the LSTM: initialise from the base LSTM weights and
   fine-tune with a lower learning rate; compare against training from scratch
   with the same epoch budget.
4. Champion/challenger gate on *validation* engines from both domains (parsimony
   tie-break as in champion selection); test
   metrics are reported for transparency only. ``--promote`` swaps the served model
   if the gate passes (previous model kept in artifacts/models_previous).

Run:  python -m src.training.retrain [--promote] [--epochs N]
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.split import grouped_train_val_split
from src.evaluation.metrics import classification_metrics, select_threshold
from src.features.build import make_pipeline
from src.inference.predictor import TurboPredictor
from src.training.dl import load_network, predict_proba, save_network, train_network
from src.training.networks import LSTMAttentionClassifier
from src.training.tracking import log_flat, setup_mlflow
from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.repro import set_seed

log = get_logger("training.retrain")


def domain_splits(df: pd.DataFrame, subsets: list[str], val_frac: float, seed: int):
    part = df[df["subset"].isin(subsets)]
    tr, va = grouped_train_val_split(part[part["split"] == "train"], val_frac, seed)
    return tr, va, part[part["split"] == "test"]


def main() -> None:
    import mlflow

    ap = argparse.ArgumentParser()
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg.project.seed
    set_seed(seed)
    df = pd.read_parquet(cfg.path(cfg.data.interim_dir) / "cmapss_labelled.parquet")
    base_dir = cfg.path("artifacts/models")
    out_dir = cfg.path("artifacts/models_challenger")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = TurboPredictor(base_dir)

    b_tr, b_va, b_te = domain_splits(df, cfg.data.subsets_base, cfg.split.val_fraction, seed)
    s_tr, s_va, s_te = domain_splits(df, cfg.data.subsets_shift, cfg.split.val_fraction, seed)
    train = pd.concat([b_tr, s_tr])

    pipe = make_pipeline(cfg, cfg.features.regime_clusters_retrain)
    pipe.sensors = base.pipeline.seq_features          # pin sensor set for transfer learning
    pipe.variance_threshold = -1.0                     # keep all pinned sensors
    pipe.fit(train)
    pipe.tab_columns_ = base.pipeline.tab_columns_     # same tabular schema as the champion
    pipe.save(out_dir / "feature_pipeline.joblib")

    def feats(part):
        return pipe.transform(part)

    (tr_tab, tr_seq, tr_meta) = feats(train)
    sets = {"base_val": feats(b_va), "shift_val": feats(s_va), "base_test": feats(b_te), "shift_test": feats(s_te)}
    y_tr = tr_meta["label"].to_numpy()
    va_tab = pd.concat([sets["base_val"][0], sets["shift_val"][0]])
    va_seq = np.concatenate([sets["base_val"][1], sets["shift_val"][1]])
    y_va = np.concatenate([sets["base_val"][2]["label"], sets["shift_val"][2]["label"]])
    log.info("retrain data", extra={"train": len(y_tr), "val": len(y_va), "regimes": pipe.n_regimes})

    # ---- LightGBM with champion hyper-parameters
    params = joblib.load(base_dir / "lightgbm_optuna.joblib").get_params()
    gbm = lgb.LGBMClassifier(**{k: v for k, v in params.items() if k != "n_jobs"}, n_jobs=2)
    gbm.fit(tr_tab, y_tr)

    # ---- LSTM: transfer learning vs from scratch (same epoch budget)
    base_lstm = load_network(base_dir / "lstm_attention.pt")
    bp = base_lstm.config
    ft_lr = 3e-4
    tl = train_network(base_lstm, tr_seq, y_tr.astype(np.float32), va_seq, y_va.astype(np.float32),
                       epochs=args.epochs, patience=4, batch_size=cfg.training.dl.batch_size, lr=ft_lr, seed=seed)
    scratch_net = LSTMAttentionClassifier(bp["n_features"], bp["hidden"], bp["layers"], bp["dropout"])
    sc = train_network(scratch_net, tr_seq, y_tr.astype(np.float32), va_seq, y_va.astype(np.float32),
                       epochs=args.epochs, patience=4, batch_size=cfg.training.dl.batch_size,
                       lr=cfg.training.dl.lr, seed=seed)

    # ---- evaluate base champion and challengers on every set
    def score_new(name, tab, seq):
        if name == "lightgbm_retrained":
            return gbm.predict_proba(tab)[:, 1]
        if name == "lstm_transfer":
            return predict_proba(tl.model, seq)
        return predict_proba(sc.model, seq)

    tcfg = cfg.training
    results, thresholds = {}, {}
    candidates = ["lightgbm_retrained", "lstm_transfer", "lstm_scratch"]
    for name in candidates:
        thresholds[name] = select_threshold(y_va, score_new(name, va_tab, va_seq), tcfg.threshold_objective,
                                            tcfg.cost_false_negative, tcfg.cost_false_positive)
    for set_name, part in {"base_val": b_va, "shift_val": s_va, "base_test": b_te, "shift_test": s_te}.items():
        tab, seq, meta = sets[set_name]
        y = meta["label"].to_numpy()
        btab, bseq, bmeta = base.pipeline.transform(part)  # champion uses ITS OWN pipeline
        results.setdefault("champion_" + base.champion, {})[set_name] = classification_metrics(
            bmeta["label"].to_numpy(), base.score(base.champion, btab, bseq), base.thresholds[base.champion])
        for name in candidates:
            results.setdefault(name, {})[set_name] = classification_metrics(y, score_new(name, tab, seq),
                                                                              thresholds[name])

    # ---- gate (validation only)
    # same parsimony rule as champion selection: within 0.002 of the best shift-val
    # PR-AUC, prefer the simpler model (gradient boosting over recurrent networks)
    simplicity = {"lightgbm_retrained": 1, "lstm_transfer": 3, "lstm_scratch": 3}
    top = max(results[n]["shift_val"]["pr_auc"] for n in candidates)
    near = [n for n in candidates if results[n]["shift_val"]["pr_auc"] >= top - 0.002]
    best = min(near, key=lambda n: (simplicity[n], -results[n]["shift_val"]["pr_auc"]))
    champ_key = "champion_" + base.champion
    gate = {
        "challenger": best,
        "shift_val_pr_auc": {"challenger": results[best]["shift_val"]["pr_auc"],
                             "champion": results[champ_key]["shift_val"]["pr_auc"]},
        "base_val_pr_auc": {"challenger": results[best]["base_val"]["pr_auc"],
                            "champion": results[champ_key]["base_val"]["pr_auc"]},
    }
    gate["passed"] = bool(
        gate["shift_val_pr_auc"]["challenger"] > gate["shift_val_pr_auc"]["champion"] + 0.01
        and gate["base_val_pr_auc"]["challenger"] >= gate["base_val_pr_auc"]["champion"] - 0.02
    )

    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "trigger": "monitoring alert on shift-domain batches",
        "training_engines": {"base": int(b_tr["engine_id"].nunique()), "shift": int(s_tr["engine_id"].nunique())},
        "regimes": pipe.n_regimes,
        "transfer_learning": {
            "fine_tune_lr": ft_lr, "epochs_budget": args.epochs,
            "transfer_best_val_pr_auc": max(tl.history["val_pr_auc"]),
            "scratch_best_val_pr_auc": max(sc.history["val_pr_auc"]),
            "transfer_history": tl.history, "scratch_history": sc.history,
            "transfer_train_seconds": tl.train_seconds, "scratch_train_seconds": sc.train_seconds,
        },
        "thresholds": thresholds,
        "results": results,
        "gate": gate,
        "promoted": False,
    }

    # ---- persist challenger bundle (same layout as the champion bundle)
    joblib.dump(gbm, out_dir / "lightgbm_optuna.joblib", compress=3)
    save_network(tl.model, out_dir / "lstm_attention.pt")
    shutil.copy(base_dir / "temporal_cnn.pt", out_dir / "temporal_cnn.pt")
    rul = lgb.LGBMRegressor(**joblib.load(base_dir / "rul_lightgbm.joblib").get_params())
    rul.fit(tr_tab, np.minimum(tr_meta["rul"], cfg.labels.rul_cap))
    joblib.dump(rul, out_dir / "rul_lightgbm.joblib", compress=3)
    served = {"lightgbm_retrained": "lightgbm_optuna", "lstm_transfer": "lstm_attention",
              "lstm_scratch": "lstm_attention"}[best]
    if best == "lstm_scratch":
        save_network(sc.model, out_dir / "lstm_attention.pt")
    manifest = {
        "model_version": datetime.now(UTC).strftime("%Y%m%d%H%M%S") + "-challenger",
        "trained_at": report["created_at"], "champion": served,
        "selection_metric": "shift_val_pr_auc", "window": cfg.features.window,
        "thresholds": {"lightgbm_optuna": thresholds["lightgbm_retrained"],
                       "lstm_attention": thresholds["lstm_scratch" if best == "lstm_scratch" else "lstm_transfer"],
                       "ensemble_lgbm_lstm": thresholds["lightgbm_retrained"]},
        "served_models": ["lightgbm_optuna", "lstm_attention"],
        "training_domain": cfg.data.subsets_base + cfg.data.subsets_shift,
        "horizon_cycles": cfg.labels.horizon_cycles, "rul_cap": cfg.labels.rul_cap,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    ref = pd.concat([sets["base_val"][2], sets["shift_val"][2]]).reset_index(drop=True)
    ref = pd.concat([ref, va_tab.reset_index(drop=True)], axis=1)
    ref["prediction"] = score_new(best, va_tab, va_seq)
    ref.to_parquet(out_dir / "reference.parquet", index=False)

    setup_mlflow(cfg.mlflow.experiment)
    with mlflow.start_run(run_name="retrain-challenger", tags={"family": "retrain", "challenger": best}):
        for name, sets_ in results.items():
            for set_name, m in sets_.items():
                log_flat(f"{name}_{set_name}", {k: m[k] for k in ("pr_auc", "roc_auc", "recall", "precision")})
        mlflow.log_metric("gate_passed", int(gate["passed"]))
        mlflow.log_dict(report["gate"], "gate.json")

    if gate["passed"]:
        try:
            from src.inference.pyfunc import register_champion

            report["mlflow_registered_version"] = register_champion(
                out_dir, cfg.mlflow.registered_model, best, results[best]["shift_val"], alias="challenger")
        except Exception as exc:  # registry issues must not lose the retraining result
            log.warning("challenger registration failed", extra={"error": str(exc)})
    if args.promote and gate["passed"]:
        prev = cfg.path("artifacts/models_previous")
        shutil.rmtree(prev, ignore_errors=True)
        shutil.copytree(base_dir, prev)
        for f in out_dir.iterdir():
            if f.name != "reference.parquet":
                shutil.copy(f, base_dir / f.name)
        report["promoted"] = True
    cfg.path("artifacts/metrics/retrain_report.json").write_text(json.dumps(report, indent=1, default=float))
    log.info("retrain complete", extra={"gate": gate, "promoted": report["promoted"]})
    for name, sets_ in results.items():
        print(f"{name:32s} " + "  ".join(f"{k}: PR-AUC={v['pr_auc']:.3f} R={v['recall']:.3f}" for k, v in sets_.items()))
    print(json.dumps(gate, indent=1))


if __name__ == "__main__":
    main()
