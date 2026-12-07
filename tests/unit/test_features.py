"""Preprocessing, windowing and the end-to-end feature pipeline."""
import numpy as np
import pandas as pd

from src.features.preprocessing import SensorPreprocessor
from src.features.windowing import make_sequences, window_features


def _pre(labelled, **kw):
    sensors = [f"s{i}" for i in range(1, 22)]
    return SensorPreprocessor(sensors=sensors, op_settings=["op1", "op2", "op3"], **kw).fit(
        labelled[labelled["split"] == "train"])


def test_constant_sensors_are_dropped(labelled):
    pre = _pre(labelled, variance_threshold=1e-6)
    assert {"s1", "s5", "s16", "s18", "s19"} <= set(pre.dropped_)
    assert "s11" in pre.selected_


def test_transform_standardises_train(labelled):
    pre = _pre(labelled, variance_threshold=1e-6)
    z = pre.transform(labelled[labelled["split"] == "train"])[pre.selected_]
    assert np.allclose(z.mean().to_numpy(), 0, atol=0.05)


def test_missing_values_are_imputed(labelled):
    pre = _pre(labelled, variance_threshold=1e-6)
    x = labelled.head(50).copy()
    x.loc[x.index[3], "s11"] = np.nan
    out = pre.transform(x)
    assert not out[pre.selected_].isna().any().any()
    assert out.attrs["n_missing"] == 1


def test_outliers_are_clipped_to_training_quantiles(labelled):
    pre = _pre(labelled, variance_threshold=1e-6)
    x = labelled.head(40).copy()
    x.loc[x.index[0], "s11"] = 60.0  # wildly high, still within the physical envelope
    out = pre.transform(x)
    assert out["s11"].max() <= pre.clip_hi_[pre.selected_.index("s11")] + 1e-6


def test_regime_clustering_learns_k_regimes(labelled):
    df = labelled[labelled["split"] == "train"].copy()
    df.loc[df.index[::2], "op1"] = 35.0  # a second operating condition
    pre = SensorPreprocessor([f"s{i}" for i in range(1, 22)], ["op1", "op2", "op3"], n_regimes=2).fit(df)
    assert pre.mean_.shape[0] == 2
    assert set(pre.transform(df)["regime"].unique()) == {0, 1}


def test_sequences_shape_and_left_padding():
    df = pd.DataFrame({"engine_id": ["a"] * 5 + ["b"] * 3, "cycle": [1, 2, 3, 4, 5, 1, 2, 3],
                       "x": [1, 2, 3, 4, 5, 10, 20, 30.0], "label": 0, "rul": 0})
    X, meta = make_sequences(df, ["x"], window=4)
    assert X.shape == (8, 4, 1)
    np.testing.assert_array_equal(X[0, :, 0], [1, 1, 1, 1])      # first cycle: fully padded
    np.testing.assert_array_equal(X[4, :, 0], [2, 3, 4, 5])
    X_last, m_last = make_sequences(df, ["x"], window=4, last_only=True)
    assert X_last.shape == (2, 4, 1) and list(m_last["cycle"]) == [5, 3]


def test_window_features_slope_of_ramp_is_one():
    X = np.arange(30, dtype=np.float32).reshape(1, 30, 1)
    f = window_features(X, ["x"], np.array([30]))
    assert abs(f["x_slope"].iloc[0] - 1.0) < 1e-5
    assert f["x_delta"].iloc[0] == 29 and f["x_last"].iloc[0] == 29
    assert f["age_cycles"].iloc[0] == 30


def test_pipeline_transform_is_consistent(fitted_pipeline, labelled):
    test = labelled[labelled["split"] == "test"]
    tab, X, meta = fitted_pipeline.transform(test)
    assert len(tab) == len(X) == len(meta) == len(test)
    assert list(tab.columns) == fitted_pipeline.tab_columns_
    assert X.shape[1:] == (30, len(fitted_pipeline.seq_features))
    tab_last, _, meta_last = fitted_pipeline.transform(test, last_only=True)
    assert len(tab_last) == test["engine_id"].nunique()
    np.testing.assert_allclose(tab_last.iloc[-1].to_numpy(), tab.iloc[-1].to_numpy(), rtol=1e-5)


def test_correlation_filter_removes_redundant_features(fitted_pipeline):
    assert len(fitted_pipeline.corr_dropped_) > 0
    assert len(fitted_pipeline.tab_columns_) + len(fitted_pipeline.corr_dropped_) == \
        8 * len(fitted_pipeline.seq_features) + 1
