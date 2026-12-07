"""SQL persistence layer (SQLAlchemy 2.x).

One schema serves two deployments:

* PostgreSQL in Docker Compose (``DATABASE_URL=postgresql+psycopg2://...``);
* a zero-setup SQLite file for local Windows runs (the default).

Tables
------
sensor_readings  labelled telemetry loaded by ``src.data.ingest --to-db``
predictions      every prediction served by the API (prediction monitoring)
drift_runs       one row per monitoring batch (data drift + performance)
"""
from __future__ import annotations

import os
from datetime import UTC, datetime
from functools import lru_cache

import pandas as pd
from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from src.utils.config import PROJECT_ROOT
from src.utils.logging import get_logger

log = get_logger("data.db")


def database_url() -> str:
    return os.getenv("DATABASE_URL", f"sqlite:///{(PROJECT_ROOT / 'data' / 'turbosentinel.db').as_posix()}")


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    engine_id: Mapped[str] = mapped_column(String(64), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(64))
    n_cycles: Mapped[int] = mapped_column(Integer)
    last_cycle: Mapped[int] = mapped_column(Integer)
    failure_probability: Mapped[float] = mapped_column(Float)
    alert: Mapped[int] = mapped_column(Integer)
    risk_band: Mapped[str] = mapped_column(String(16))
    rul_estimate: Mapped[float] = mapped_column(Float)
    latency_ms: Mapped[float] = mapped_column(Float)
    requested_by: Mapped[str] = mapped_column(String(64), default="anonymous")
    features: Mapped[dict] = mapped_column(JSON, default=dict)


class DriftRun(Base):
    __tablename__ = "drift_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    batch_name: Mapped[str] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(64))
    n_samples: Mapped[int] = mapped_column(Integer)
    drift_share: Mapped[float] = mapped_column(Float)
    n_drifted: Mapped[int] = mapped_column(Integer)
    dataset_drift: Mapped[int] = mapped_column(Integer)
    mean_psi: Mapped[float] = mapped_column(Float)
    prediction_psi: Mapped[float] = mapped_column(Float)
    pr_auc: Mapped[float] = mapped_column(Float, nullable=True)
    recall: Mapped[float] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(16))
    details: Mapped[dict] = mapped_column(JSON, default=dict)


@lru_cache(maxsize=4)
def get_engine(url: str | None = None) -> Engine:
    url = url or database_url()
    kwargs = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, **kwargs)
    Base.metadata.create_all(engine)
    return engine


def get_sessionmaker(url: str | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(url), expire_on_commit=False)


def load_readings(df: pd.DataFrame, url: str | None = None) -> int:
    """Replace the ``sensor_readings`` table with the labelled telemetry.

    PostgreSQL gets multi-row INSERTs; SQLite (999 bound-parameter limit) uses executemany.
    """
    engine = get_engine(url)
    if engine.dialect.name == "sqlite":
        df.to_sql("sensor_readings", engine, if_exists="replace", index=False, chunksize=50_000)
    else:
        df.to_sql("sensor_readings", engine, if_exists="replace", index=False, chunksize=2_000, method="multi")
    with engine.begin() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_readings_engine ON sensor_readings (engine_id, cycle)"))
    log.info("readings loaded", extra={"rows": len(df), "dialect": engine.dialect.name})
    return len(df)


FLEET_SUMMARY_SQL = """
SELECT subset,
       split,
       COUNT(DISTINCT engine_id)                         AS engines,
       COUNT(*)                                          AS readings,
       ROUND(CAST(AVG(max_cycle) AS NUMERIC), 1)         AS avg_trajectory_cycles,
       MAX(cycle)                                        AS longest_cycles,
       ROUND(CAST(AVG(label) AS NUMERIC), 4)             AS in_window_rate
FROM sensor_readings
GROUP BY subset, split
ORDER BY subset, split
"""


def fleet_summary(url: str | None = None) -> pd.DataFrame:
    """Aggregate fleet statistics computed in SQL (pushes work to the database)."""
    with get_engine(url).connect() as conn:
        return pd.read_sql(text(FLEET_SUMMARY_SQL), conn)


def recent_predictions(limit: int = 200, url: str | None = None) -> pd.DataFrame:
    with get_sessionmaker(url)() as s:
        rows = s.execute(select(Prediction).order_by(Prediction.id.desc()).limit(limit)).scalars().all()
    cols = [c.name for c in Prediction.__table__.columns if c.name != "features"]
    return pd.DataFrame([{c: getattr(r, c) for c in cols} for r in rows], columns=cols)


def drift_history(url: str | None = None) -> pd.DataFrame:
    with get_sessionmaker(url)() as s:
        rows = s.execute(select(DriftRun).order_by(DriftRun.id)).scalars().all()
    cols = [c.name for c in DriftRun.__table__.columns]
    return pd.DataFrame([{c: getattr(r, c) for c in cols} for r in rows], columns=cols)
