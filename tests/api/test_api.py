"""API tests against the real trained model bundle (skipped if not trained yet).

A temporary SQLite database isolates the prediction log from the demo database.
"""
import os
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not (ROOT / "artifacts/models/manifest.json").exists(),
                                reason="trained model bundle not found; run training first")
SENSORS = [f"s{i}" for i in range(1, 22)]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "api.db"
    os.environ.update({"DATABASE_URL": f"sqlite:///{db.as_posix()}", "JWT_SECRET_KEY": "k" * 48,
                       "API_USERNAME": "tester", "API_PASSWORD": "secret-pw", "AUTH_ENABLED": "true",
                       "MODEL_DIR": str(ROOT / "artifacts/models")})
    from app.core.config import get_settings
    from src.data import db as dbmod

    get_settings.cache_clear()
    dbmod.get_engine.cache_clear()
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c
    get_settings.cache_clear()
    dbmod.get_engine.cache_clear()


@pytest.fixture(scope="module")
def token(client):
    r = client.post("/api/v1/auth/token", data={"username": "tester", "password": "secret-pw"})
    assert r.status_code == 200
    return r.json()["access_token"]


@pytest.fixture(scope="module")
def engine_payload():
    df = pd.read_parquet(ROOT / "data/interim/cmapss_labelled.parquet")
    eng = df[df["engine_id"] == "FD001-test-031"].sort_values("cycle")
    return {"engine_id": "FD001-test-031",
            "readings": eng[["cycle", "op1", "op2", "op3", *SENSORS]].to_dict(orient="records")}


def auth(t):
    return {"Authorization": f"Bearer {t}"}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["database"] == "sqlite"


def test_openapi_docs(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/api/v1/predict", "/api/v1/auth/token"} <= set(paths)


def test_bad_credentials(client):
    assert client.post("/api/v1/auth/token", data={"username": "tester", "password": "x"}).status_code == 401


def test_predict_requires_token(client, engine_payload):
    assert client.post("/api/v1/predict", json={"engine": engine_payload}).status_code == 401
    r = client.post("/api/v1/predict", json={"engine": engine_payload}, headers=auth("garbage"))
    assert r.status_code == 401


def test_predict_success(client, token, engine_payload):
    r = client.post("/api/v1/predict", json={"engine": engine_payload, "explain": True}, headers=auth(token))
    assert r.status_code == 200, r.text
    p = r.json()["prediction"]
    assert 0 <= p["failure_probability"] <= 1
    assert p["risk_band"] in {"low", "elevated", "high", "critical"}
    assert len(p["top_factors"]) == 5 and p["last_cycle"] == len(engine_payload["readings"])
    assert r.headers["x-request-id"]


def test_predict_each_served_model(client, token, engine_payload):
    info = client.get("/api/v1/model/info").json()
    for m in info["served_models"]:
        r = client.post("/api/v1/predict", json={"engine": engine_payload, "model": m, "explain": False},
                        headers=auth(token))
        assert r.status_code == 200, (m, r.text)
        assert r.json()["prediction"]["model"] == m


def test_unknown_model_is_400(client, token, engine_payload):
    r = client.post("/api/v1/predict", json={"engine": engine_payload, "model": "nope"}, headers=auth(token))
    assert r.status_code == 400


def test_out_of_range_input_is_422(client, token, engine_payload):
    bad = {**engine_payload, "readings": [dict(engine_payload["readings"][0], s4=5.0)]}
    r = client.post("/api/v1/predict", json={"engine": bad}, headers=auth(token))
    assert r.status_code == 422 and r.json()["detail"] == "Invalid input"


def test_batch_predict(client, token, engine_payload):
    e2 = {**engine_payload, "engine_id": "copy", "readings": engine_payload["readings"][:40]}
    r = client.post("/api/v1/predict/batch", json={"engines": [engine_payload, e2]}, headers=auth(token))
    assert r.status_code == 200
    assert [p["engine_id"] for p in r.json()["predictions"]] == ["FD001-test-031", "copy"]


def test_prediction_log_and_monitoring(client, token):
    log = client.get("/api/v1/predictions", params={"limit": 50}).json()
    assert len(log) >= 3 and {"engine_id", "failure_probability", "latency_ms"} <= set(log[0])
    mon = client.get("/api/v1/monitoring/predictions").json()
    assert mon["n_predictions"] == len(log)
    assert client.get("/api/v1/monitoring/drift").status_code == 200


def test_model_info_and_reload(client, token):
    info = client.get("/api/v1/model/info").json()
    assert info["champion"] in info["served_models"] and info["horizon_cycles"] == 30
    assert client.post("/api/v1/model/reload").status_code == 401
    assert client.post("/api/v1/model/reload", headers=auth(token)).json()["reloaded"] is True
