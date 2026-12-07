"""Training components on the synthetic fleet: ML model zoo, Optuna tuning,
RUL head, evaluation plots and the monitoring reference builder."""
import numpy as np
import pytest

from src.data.split import grouped_train_val_split
from src.evaluation import plots
from src.evaluation.metrics import classification_metrics, curves, select_threshold
from src.monitoring.reference import build_reference, operational_snapshot
from src.training import ml
from src.training.data import Split


@pytest.fixture(scope="module")
def splits(fitted_pipeline, labelled):
    tr_df, va_df = grouped_train_val_split(labelled[labelled["split"] == "train"], 0.25, seed=0)
    te_df = labelled[labelled["split"] == "test"]
    out = []
    for name, part in (("train", tr_df), ("val", va_df), ("test", te_df)):
        tab, X, meta = fitted_pipeline.transform(part)
        out.append(Split(name, tab, X, meta))
    return out


def test_baselines_and_ensembles(splits):
    tr, va, te = splits
    results = ml.baselines(tr, va, te, seed=0) + [ml.hist_gradient_boosting(tr, va, te, 0),
                                                   ml.random_forest(tr, va, te, 0), ml.xgboost_model(tr, va, te, 0)]
    names = [r.name for r in results]
    assert names[:3] == ["dummy_prior", "age_only_logreg", "logistic_regression"]
    for r in results:
        assert len(r.p_val) == len(va.y) and len(r.p_test) == len(te.y)
        assert r.train_seconds >= 0 and r.infer_ms_per_1k >= 0
    lr = results[2]
    assert classification_metrics(te.y, lr.p_test, 0.5)["pr_auc"] > 0.6
    assert results[-1].history["val_logloss"]


def test_optuna_tunes_lightgbm(splits):
    tr, va, te = splits
    best, study = ml.tune_lightgbm(tr, va, n_trials=2, seed=0)
    assert len(study.trials) == 2 and best["n_estimators"] >= 1
    res = ml.lightgbm_model(tr, va, te, 0, best)
    assert res.history["train_logloss"] and 0 <= res.p_test.min() <= res.p_test.max() <= 1


def test_rul_regressor_is_reasonable(splits):
    tr, va, te = splits
    m = ml.rul_regressor(tr, va, rul_cap=125, seed=0)
    pred = m.predict(te.tab)
    err = np.abs(pred - np.minimum(te.meta["rul"], 125))
    assert np.mean(err) < 25


def test_plots_are_written(splits, tmp_path):
    tr, va, te = splits
    r = ml.baselines(tr, va, te, 0)[2]
    thr = select_threshold(va.y, r.p_val)
    m = classification_metrics(te.y, r.p_test, thr)
    assert plots.confusion_matrices({"lr": m}, tmp_path / "cm.png").exists()
    assert plots.roc_pr({"lr": curves(te.y, r.p_test)}, {"lr": m}, tmp_path / "roc.png").exists()
    hist = {"dl": {"train_loss": [1, .5], "val_loss": [1, .6], "val_pr_auc": [.5, .7]},
            "gbm": {"train_logloss": [.6, .3], "val_logloss": [.6, .4]}}
    assert plots.learning_curves(hist, tmp_path / "lc.png").exists()
    assert plots.lead_time_hist([30, 28, 25], tmp_path / "lt.png").exists()


def test_operational_snapshot_truncates_each_engine(splits):
    _, va, _ = splits
    meta = va.meta.reset_index(drop=True)
    idx = operational_snapshot(meta, seed=0)          # 3 random in-service cuts per engine
    assert len(idx) < 3 * len(meta)
    ref = build_reference(va.meta, va.tab, np.linspace(0, 1, len(va.y)), seed=0)
    assert {"prediction", "engine_id"} <= set(ref.columns) and len(ref) == len(idx)
    assert ref["label"].mean() < va.y.mean()  # in-service snapshots see fewer end-of-life cycles
