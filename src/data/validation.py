"""Data validation contracts (Pandera) for raw readings and model features.

Validation runs at ingestion time (batch) and the same physical-range rules are
re-used by the API's Pydantic schemas (online), so training and serving reject
the same malformed inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

# Generous physical envelopes that comfortably contain every C-MAPSS operating
# regime; values outside them indicate corrupt telemetry, not degradation.
SENSOR_RANGES: dict[str, tuple[float, float]] = {
    "s1": (400, 700), "s2": (500, 700), "s3": (1200, 1700), "s4": (1000, 1500),
    "s5": (0, 20), "s6": (0, 30), "s7": (100, 700), "s8": (1800, 2500),
    "s9": (7000, 10000), "s10": (0.5, 2.0), "s11": (30, 60), "s12": (100, 600),
    "s13": (1800, 2500), "s14": (7000, 9000), "s15": (7, 12), "s16": (0, 0.1),
    "s17": (250, 450), "s18": (1800, 2500), "s19": (50, 110), "s20": (5, 45),
    "s21": (3, 30),
}
OP_RANGES: dict[str, tuple[float, float]] = {"op1": (-0.01, 45), "op2": (-0.01, 1.0), "op3": (55, 105)}


def _range_cols(ranges: dict[str, tuple[float, float]]) -> dict[str, Column]:
    return {
        c: Column(float, Check.in_range(lo, hi), nullable=False, coerce=True)
        for c, (lo, hi) in ranges.items()
    }


READINGS_SCHEMA = DataFrameSchema(
    {
        "engine_id": Column(str, nullable=False, coerce=True),
        "subset": Column(str, Check.isin(["FD001", "FD002", "FD003", "FD004"]), coerce=True),
        "split": Column(str, Check.isin(["train", "test"]), coerce=True),
        "unit": Column(int, Check.gt(0), coerce=True),
        "cycle": Column(int, Check.gt(0), coerce=True),
        **_range_cols(OP_RANGES),
        **_range_cols(SENSOR_RANGES),
        "rul": Column(int, Check.ge(0), coerce=True),
        "label": Column(int, Check.isin([0, 1]), coerce=True),
    },
    checks=[
        Check(lambda d: ~d.duplicated(["engine_id", "cycle"]), error="duplicate (engine_id, cycle)"),
    ],
    strict=False,
)


def check_cycle_continuity(df: pd.DataFrame) -> list[str]:
    """Return engine ids whose cycles are not the contiguous sequence 1..N."""
    bad = []
    for eid, g in df.groupby("engine_id", sort=False):
        c = g["cycle"].to_numpy()
        if c[0] != 1 or not np.array_equal(np.diff(c), np.ones(len(c) - 1)):
            bad.append(eid)
    return bad


def validate_readings(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a labelled readings table; raises ``pandera.errors.SchemaErrors``."""
    out = READINGS_SCHEMA.validate(df, lazy=True)
    broken = check_cycle_continuity(df)
    if broken:
        raise ValueError(f"non-contiguous cycles in {len(broken)} engines, e.g. {broken[:3]}")
    return out


def data_quality_report(df: pd.DataFrame, path: Path | None = None) -> dict:
    """Summarise completeness, ranges and outliers; optionally write it as JSON."""
    numeric = [c for c in df.columns if c.startswith(("s", "op")) and c not in ("subset", "split")]
    q1, q3 = df[numeric].quantile(0.25), df[numeric].quantile(0.75)
    iqr = (q3 - q1).replace(0, np.nan)
    iqr_out = ((df[numeric] < q1 - 3 * iqr) | (df[numeric] > q3 + 3 * iqr)).sum()
    report = {
        "rows": int(len(df)),
        "engines": int(df["engine_id"].nunique()),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_engine_cycles": int(df.duplicated(["engine_id", "cycle"]).sum()),
        "non_contiguous_engines": len(check_cycle_continuity(df)),
        "iqr3_outliers_by_column": {k: int(v) for k, v in iqr_out.items() if v > 0},
        "constant_columns": [c for c in numeric if df[c].std() < 1e-6],
        "schema_valid": True,
    }
    try:
        READINGS_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:  # pragma: no cover - only on bad data
        report["schema_valid"] = False
        report["schema_errors"] = exc.failure_cases.head(20).to_dict(orient="records")
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
