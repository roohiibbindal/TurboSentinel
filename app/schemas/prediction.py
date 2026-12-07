"""Request/response contracts. Physical ranges are shared with the batch
validation layer (src.data.validation) so online and offline checks agree."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.data.validation import OP_RANGES, SENSOR_RANGES


class CycleReading(BaseModel):
    """One engine cycle: 3 operating settings + 21 sensor channels."""

    model_config = ConfigDict(extra="forbid")

    cycle: int = Field(..., gt=0, description="Cycle number since the engine entered service")
    op1: float
    op2: float
    op3: float
    s1: float
    s2: float
    s3: float
    s4: float
    s5: float
    s6: float
    s7: float
    s8: float
    s9: float
    s10: float
    s11: float
    s12: float
    s13: float
    s14: float
    s15: float
    s16: float
    s17: float
    s18: float
    s19: float
    s20: float
    s21: float

    @model_validator(mode="after")
    def check_physical_ranges(self) -> CycleReading:
        bad = []
        for name, (lo, hi) in {**OP_RANGES, **SENSOR_RANGES}.items():
            v = getattr(self, name)
            if not (lo <= v <= hi):
                bad.append(f"{name}={v} outside [{lo}, {hi}]")
        if bad:
            raise ValueError("; ".join(bad))
        return self


class EngineHistory(BaseModel):
    engine_id: str = Field(..., min_length=1, max_length=64, examples=["FD001-test-031"])
    readings: list[CycleReading] = Field(..., min_length=1, max_length=600)

    @field_validator("readings")
    @classmethod
    def cycles_strictly_increasing(cls, v: list[CycleReading]) -> list[CycleReading]:
        cycles = [r.cycle for r in v]
        if any(b <= a for a, b in zip(cycles, cycles[1:], strict=False)):
            raise ValueError("cycles must be strictly increasing")
        return v


class PredictRequest(BaseModel):
    engine: EngineHistory
    model: str | None = Field(None, description="Served model name; defaults to the champion")
    explain: bool = Field(True, description="Return the top-5 SHAP factors for this prediction")


class BatchPredictRequest(BaseModel):
    engines: list[EngineHistory] = Field(..., min_length=1, max_length=100)
    model: str | None = None


class Factor(BaseModel):
    feature: str
    value: float
    shap: float


class Assessment(BaseModel):
    engine_id: str
    last_cycle: int
    n_cycles: int
    model: str
    failure_probability: float = Field(..., ge=0, le=1)
    threshold: float
    alert: bool
    risk_band: str
    rul_estimate: float
    top_factors: list[Factor] = []
    explanation_method: str = ""


class PredictResponse(BaseModel):
    prediction: Assessment
    model_version: str
    latency_ms: float
    horizon_cycles: int


class BatchPredictResponse(BaseModel):
    predictions: list[Assessment]
    model_version: str
    latency_ms: float
    n_alerts: int


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    champion: str | None
    database: str
    uptime_seconds: float
    timestamp: datetime


class ModelInfo(BaseModel):
    model_version: str
    champion: str
    served_models: list[str]
    thresholds: dict[str, float]
    window: int
    horizon_cycles: int
    training_domain: list[str]
    trained_at: str
    test_metrics: dict = {}
