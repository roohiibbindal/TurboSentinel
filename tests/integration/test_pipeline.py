"""End-to-end integration: raw files -> labels -> features -> models -> predictor.

Runs entirely on the synthetic fleet, writing a miniature model bundle in the
same layout the training job produces, so the inference path is exercised
exactly as in production.
"""
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.inference.predictor import ModelNotAvailableError, TurboPredictor, risk_band
from src.training.dl import save_network, train_network
from src.training.networks import LSTMAttentionClassifier


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, fitted_pipeline, labelled):
    d = tmp_path_factory.mktemp("models")
    train = labelled[labelled["split"] == "train"]
    tab, X, meta = fitted_pipeline.transform(train)
    y = meta["label"].to_numpy()
    gbm = lgb.LGBMClassifier(n_estimators=60, num_leaves=8, verbose=-1).fit(tab, y)
    lr = LogisticRegression(max_iter=500).fit(tab, y)
    net = train_network(LSTMAttentionClassifier(X.shape[2], hidden=8, layers=1), X, y.astype(np.float32),
                        X, y.astype(np.float32), epochs=1, patience=1, batch_size=256, lr=1e-3, verbose=False)
    rul = lgb.LGBMRegressor(n_estimators=40, verbose=-1).fit(tab, np.minimum(meta["rul"], 125))
    fitted_pipeline.save(d / "feature_pipeline.joblib")
    joblib.dump(gbm, d / "lightgbm_optuna.joblib")
    joblib.dump(lr, d / "logistic_regression.joblib")
    joblib.dump(rul, d / "rul_lightgbm.joblib")
    save_network(net.model, d / "lstm_attention.pt")
    (d / "manifest.json").write_text(json.dumps({
        "model_version": "test", "champion": "lightgbm_optuna", "window": 30, "horizon_cycles": 30,
        "thresholds": {"lightgbm_optuna": 0.5, "logistic_regression": 0.5, "lstm_attention": 0.5,
                       "ensemble_lgbm_lstm": 0.5},
        "served_models": ["lightgbm_optuna", "logistic_regression", "lstm_attention", "ensemble_lgbm_lstm"],
    }))
    return d


def test_tree_model_separates_synthetic_failures(fitted_pipeline, labelled, bundle):
    test = labelled[labelled["split"] == "test"]
    tab, _, meta = fitted_pipeline.transform(test)
    p = joblib.load(bundle / "lightgbm_optuna.joblib").predict_proba(tab)[:, 1]
    assert average_precision_score(meta["label"], p) > 0.7


@pytest.mark.parametrize("model", ["lightgbm_optuna", "logistic_regression", "lstm_attention", "ensemble_lgbm_lstm"])
def test_predictor_end_to_end(bundle, labelled, model):
    pred = TurboPredictor(bundle)
    raw = labelled[labelled["split"] == "test"].drop(columns=["rul", "label", "max_cycle"])
    res, tab = pred.predict(raw, model=model, explain=(model == "lightgbm_optuna"))
    assert len(res) == raw["engine_id"].nunique() == len(tab)
    for r in res:
        assert 0 <= r.failure_probability <= 1 and r.rul_estimate >= 0
        assert r.risk_band == risk_band(r.failure_probability, r.threshold)
    if model == "lightgbm_optuna":
        assert len(res[0].top_factors) == 5


def test_predictor_handles_short_history(bundle, labelled):
    pred = TurboPredictor(bundle)
    eng = labelled[labelled["engine_id"] == labelled["engine_id"].iloc[0]].head(3)
    res, _ = pred.predict(eng.drop(columns=["rul", "label"]))
    assert res[0].n_cycles == 3 and res[0].last_cycle == 3


def test_unknown_model_raises(bundle, labelled):
    with pytest.raises(ModelNotAvailableError):
        TurboPredictor(bundle).predict(labelled.head(40), model="does_not_exist")


def test_missing_bundle_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        TurboPredictor(tmp_path)


def test_database_roundtrip(tmp_path):
    from src.data.db import Prediction, fleet_summary, get_sessionmaker, load_readings, recent_predictions

    url = f"sqlite:///{(tmp_path / 't.db').as_posix()}"
    df = pd.DataFrame({"engine_id": ["a", "a", "b"], "subset": "FD001", "split": "train", "cycle": [1, 2, 1],
                       "max_cycle": [2, 2, 1], "label": [0, 1, 1]})
    load_readings(df, url=url)
    summ = fleet_summary(url=url)
    assert int(summ["engines"].iloc[0]) == 2 and int(summ["readings"].iloc[0]) == 3
    with get_sessionmaker(url)() as s:
        s.add(Prediction(engine_id="a", model_name="m", model_version="v", n_cycles=2, last_cycle=2,
                         failure_probability=0.7, alert=1, risk_band="high", rul_estimate=12.0, latency_ms=3.0))
        s.commit()
    assert recent_predictions(url=url)["engine_id"].tolist() == ["a"]
