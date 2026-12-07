# syntax=docker/dockerfile:1.7
# Multi-target image: `api` (FastAPI) and `frontend` (Streamlit) share one base layer.
FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# Optional: behind a TLS-intercepting corporate proxy, drop its CA (*.crt) into docker/certs/.
COPY docker/certs/ /usr/local/share/ca-certificates/
RUN update-ca-certificates
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
WORKDIR /app
COPY docker/requirements-serve.txt /tmp/requirements-serve.txt
# CPU-only PyTorch wheel keeps the image ~1 GB smaller than the default CUDA build
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r /tmp/requirements-serve.txt
RUN useradd --create-home --uid 1000 turbo
COPY --chown=turbo:turbo configs ./configs
COPY --chown=turbo:turbo src ./src
COPY --chown=turbo:turbo app ./app
ENV PROJECT_ROOT=/app

FROM base AS api
USER turbo
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

FROM base AS frontend
COPY --chown=turbo:turbo frontend ./frontend
COPY --chown=turbo:turbo .streamlit ./.streamlit
USER turbo
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0"]

# Lightweight MLflow tracking UI (same MLflow version as training, so the DB schema matches)
FROM python:3.11-slim AS mlflow
COPY docker/certs/ /usr/local/share/ca-certificates/
RUN update-ca-certificates
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt
RUN pip install --no-cache-dir mlflow==3.18.0
WORKDIR /mlflow
EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "sqlite:////mlflow/mlflow.db"]
