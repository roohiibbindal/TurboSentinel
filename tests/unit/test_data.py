"""Ingestion, labelling, validation and splitting."""
import numpy as np
import pandas as pd
import pandera.errors
import pytest

from src.data.ingest import RAW_COLS, read_raw_file
from src.data.split import grouped_train_val_split
from src.data.validation import check_cycle_continuity, data_quality_report, validate_readings


def test_raw_file_has_26_columns(raw_dir):
    df = read_raw_file(raw_dir / "train_FD001.txt")
    assert list(df.columns) == RAW_COLS
    assert df["unit"].dtype == "int32"


def test_train_rul_counts_down_to_zero(labelled):
    tr = labelled[labelled["split"] == "train"]
    last = tr.loc[tr.groupby("engine_id")["cycle"].idxmax()]
    assert (last["rul"] == 0).all()
    first = tr.loc[tr.groupby("engine_id")["cycle"].idxmin()]
    assert (first["rul"] == first["max_cycle"] - 1).all()


def test_test_rul_uses_published_cut_rul(labelled, raw_dir):
    te = labelled[labelled["split"] == "test"]
    published = pd.read_csv(raw_dir / "RUL_FD001.txt", header=None)[0].to_numpy()
    last = te.loc[te.groupby("unit")["cycle"].idxmax()].sort_values("unit")
    np.testing.assert_array_equal(last["rul"].to_numpy(), published)


def test_label_is_rul_within_horizon(labelled):
    assert ((labelled["rul"] <= 30) == (labelled["label"] == 1)).all()


def test_validation_accepts_clean_data(labelled):
    validate_readings(labelled)


def test_validation_rejects_out_of_range_sensor(labelled):
    bad = labelled.copy()
    bad.loc[bad.index[0], "s2"] = 9999.0
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_readings(bad)


def test_cycle_gap_is_detected(labelled):
    gap = labelled.drop(labelled.index[5])
    assert check_cycle_continuity(gap) == [labelled.iloc[5]["engine_id"]]


def test_quality_report(labelled, tmp_path):
    rep = data_quality_report(labelled, tmp_path / "q.json")
    assert rep["missing_values_total"] == 0 and rep["schema_valid"]
    assert (tmp_path / "q.json").exists()


def test_grouped_split_has_no_engine_leakage(labelled):
    tr, va = grouped_train_val_split(labelled[labelled["split"] == "train"], 0.25, seed=1)
    assert not set(tr["engine_id"]) & set(va["engine_id"])
    assert len(va["engine_id"].unique()) == 6
