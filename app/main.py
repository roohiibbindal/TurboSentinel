"""FastAPI application factory.

Run locally:  uvicorn app.main:app --host 127.0.0.1 --port 8000
Docs:         http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import health_router, router
from app.core.config import get_settings
from app.services.model_service import ModelService
from src.utils.config import PROJECT_ROOT
from src.utils.logging import get_logger

log = get_logger("app")

DESCRIPTION = """
**TurboSentinel** scores turbofan engines for the risk of failure within the next
maintenance window (30 cycles) from their recent sensor history, estimates
remaining useful life, and explains each score with SHAP factors.

Authentication: `POST /api/v1/auth/token` (form fields `username`, `password`), then
send `Authorization: Bearer <token>` to the prediction endpoints.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.database_url:
        os.environ.setdefault("DATABASE_URL", settings.database_url)
    app.state.started_at = time.time()
    model_dir = Path(settings.model_dir)
    if not model_dir.is_absolute():  # e.g. MODEL_DIR=artifacts/models in .env
        model_dir = PROJECT_ROOT / model_dir
    app.state.model_service = ModelService(str(model_dir))
    app.state.model_service.load()
    log.info("api started", extra={"model_loaded": app.state.model_service.ready, "env": settings.environment})
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="1.0.0", description=DESCRIPTION, lifespan=lifespan,
                  contact={"name": "Roohii Bbindal"}, license_info={"name": "MIT"})
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"],
                       allow_headers=["*"])

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"request_id": rid, "path": request.url.path})
            return JSONResponse({"detail": "Internal server error", "request_id": rid}, status_code=500)
        ms = (time.perf_counter() - t0) * 1000
        response.headers["x-request-id"] = rid
        log.info("request", extra={"request_id": rid, "method": request.method, "path": request.url.path,
                                   "status": response.status_code, "ms": round(ms, 2)})
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()][:20]
        return JSONResponse({"detail": "Invalid input", "errors": errors}, status_code=422)

    app.include_router(health_router)
    app.include_router(router, prefix=settings.api_prefix)
    return app


app = create_app()
