"""REST endpoints (versioned under /api/v1)."""
from __future__ import annotations

import time
from datetime import UTC, datetime

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import text

from app.core.config import Settings, get_settings
from app.core.security import AuthConfigError, authenticate, create_access_token, require_user
from app.models.orm import fleet_summary, get_engine, recent_predictions
from app.schemas.prediction import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
    Token,
)
from app.services.model_service import ModelService, assessment_dict
from app.services.monitoring_service import drift_runs, prediction_monitor
from src.inference.predictor import ModelNotAvailableError

health_router = APIRouter(tags=["system"])
router = APIRouter()


def get_service(request: Request) -> ModelService:
    return request.app.state.model_service


# ------------------------------------------------------------------ system
@health_router.get("/health", response_model=HealthResponse, summary="Liveness + dependency health")
def health(request: Request, svc: ModelService = Depends(get_service)) -> HealthResponse:
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        db = get_engine().dialect.name
    except Exception as exc:  # noqa: BLE001
        db = f"unavailable: {exc.__class__.__name__}"
    p = svc.predictor
    ok = svc.ready and not db.startswith("unavailable")
    return HealthResponse(
        status="ok" if ok else "degraded", model_loaded=svc.ready,
        model_version=p.version if p else None, champion=p.champion if p else None, database=db,
        uptime_seconds=round(time.time() - request.app.state.started_at, 1),
        timestamp=datetime.now(UTC),
    )


# ------------------------------------------------------------------ auth
@router.post("/auth/token", response_model=Token, tags=["auth"], summary="Exchange credentials for a JWT")
def login(form: OAuth2PasswordRequestForm = Depends(), settings: Settings = Depends(get_settings)) -> Token:
    try:
        ok = authenticate(form.username, form.password, settings)
    except AuthConfigError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    if not ok:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect username or password")
    token, expires = create_access_token(form.username, settings)
    return Token(access_token=token, expires_in=expires)


# ------------------------------------------------------------------ model
@router.get("/model/info", response_model=ModelInfo, tags=["model"], summary="Served model metadata")
def model_info(svc: ModelService = Depends(get_service)) -> ModelInfo:
    if not svc.ready:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, svc.load_error or "model not loaded")
    return ModelInfo(**svc.info())


@router.post("/model/reload", tags=["model"], summary="Hot-reload the model bundle (after promotion)")
def reload_model(svc: ModelService = Depends(get_service), user: str = Depends(require_user)) -> dict:
    svc.load()
    if not svc.ready:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, svc.load_error)
    return {"reloaded": True, "model_version": svc.predictor.version, "by": user}


# ------------------------------------------------------------------ predict
def _run(svc: ModelService, engines, model, explain, user):
    if not svc.ready:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, svc.load_error or "model not loaded")
    try:
        return svc.predict(engines, model, explain, user)
    except ModelNotAvailableError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            f"Unknown model {exc}. Available: {svc.predictor.available_models}") from exc


@router.post("/predict", response_model=PredictResponse, tags=["prediction"],
             summary="Failure-within-horizon risk for one engine")
def predict(req: PredictRequest, svc: ModelService = Depends(get_service),
            user: str = Depends(require_user)) -> PredictResponse:
    results, latency = _run(svc, [req.engine], req.model, req.explain, user)
    return PredictResponse(prediction=assessment_dict(results[0]), model_version=svc.predictor.version,
                           latency_ms=round(latency, 2), horizon_cycles=svc.predictor.manifest["horizon_cycles"])


@router.post("/predict/batch", response_model=BatchPredictResponse, tags=["prediction"],
             summary="Score up to 100 engines in one call")
def predict_batch(req: BatchPredictRequest, svc: ModelService = Depends(get_service),
                  user: str = Depends(require_user)) -> BatchPredictResponse:
    results, latency = _run(svc, req.engines, req.model, False, user)
    return BatchPredictResponse(predictions=[assessment_dict(r) for r in results],
                                model_version=svc.predictor.version, latency_ms=round(latency, 2),
                                n_alerts=sum(r.alert for r in results))


# ------------------------------------------------------------------ monitoring / data
@router.get("/predictions", tags=["monitoring"], summary="Recent prediction log")
def predictions(limit: int = Query(100, ge=1, le=5000)) -> list[dict]:
    df = recent_predictions(limit=limit)
    df["created_at"] = df["created_at"].astype(str)
    return df.replace({np.nan: None}).to_dict(orient="records")


@router.get("/monitoring/predictions", tags=["monitoring"], summary="Live prediction-distribution drift (PSI)")
def monitoring_predictions(window: int = Query(500, ge=20, le=10000)) -> dict:
    return prediction_monitor(window)


@router.get("/monitoring/drift", tags=["monitoring"], summary="Batch data-drift / performance runs")
def monitoring_drift() -> list[dict]:
    return drift_runs()


@router.get("/fleet/summary", tags=["data"], summary="Fleet statistics aggregated in SQL")
def fleet() -> list[dict]:
    try:
        return fleet_summary().to_dict(orient="records")
    except Exception as exc:  # table missing before ingestion
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            "sensor_readings not loaded; run: python -m src.data.ingest --to-db") from exc
