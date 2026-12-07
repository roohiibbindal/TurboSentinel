# Test & Validation Report — TurboSentinel

**Date:** 2026-12-07  **Build environment:** Linux x86-64, 2 vCPU, 7 GB RAM, no GPU, Python 3.11.18, Docker Engine 29.9.3
**Raw evidence:** `reports/test_results.txt` (pytest -v + coverage), `reports/lint_results.txt`, `artifacts/metrics/*`, `screenshots/`

Everything below was executed in this build. Anything not executed is listed under *Not executed*.

## 1. Automated tests (pytest)

| Suite | Tests | Passed | Failed | Scope |
|---|---|---|---|---|
| Unit (`tests/unit`) | 36 | 36 | 0 | ingestion and labelling maths, Pandera validation, grouped split, preprocessing (constant-sensor removal, imputation, clipping, regimes), windowing, metrics, cost threshold, champion rule, bootstrap CI, PSI and drift status, LSTM/TCN shapes, checkpoint round-trip, training loop, Pydantic schemas, JWT |
| Integration (`tests/integration`) | 14 | 14 | 0 | synthetic C-MAPSS fleet → feature pipeline → models → `TurboPredictor` (LightGBM, logistic, LSTM, ensemble), short histories, unknown model, missing bundle, SQL round-trip, ML model zoo, Optuna, RUL head, plots, monitoring reference |
| API (`tests/api`) | 11 | 11 | 0 | `/health`, OpenAPI, bad credentials, 401 without or with an invalid token, successful prediction with SHAP factors, every served model, 400 for an unknown model, 422 for out-of-range input, batch, prediction log and monitoring, model info and authenticated reload. Runs against the **real trained bundle** on an isolated SQLite DB |
| **Total** | **61** | **61** | **0** | **line coverage 80%** (`src` + `app`) |

The first full run had one failure, in a test I had just written: it compared against 2 snapshot draws while the function defaults to 3. The test was fixed, and the suite has passed on every run since.

Lint: `ruff check src app tests frontend scripts docs/architecture/source` returned **All checks passed**.

## 2. Pipeline execution (real data)

| Step | Command | Result |
|---|---|---|
| Download + checksum | `python -m src.data.download` | 12/12 files, SHA-256 verified |
| Ingest + validate + SQL | `python -m src.data.ingest --to-db` | 265,256 rows · 1,416 engines · schema valid · 0 missing · 0 duplicates · 0 cycle gaps |
| EDA | `python -m src.data.eda` | `reports/eda_summary.json` + 4 figures |
| Features | `python -m src.features.build` | 16 sensors, 103 features; 36,413 / 8,938 / 29,692 windows |
| Training | `python -m src.training.train` | 10 models + RUL regressor; 30 LightGBM and 8 LSTM Optuna trials; MLflow runs logged; registry v1 → `champion` |
| Monitoring | `python -m src.monitoring.simulate` | 5 batches; weeks 4–5 alert (PR-AUC 0.054 / 0.078) |
| Retraining | `python -m src.training.retrain --epochs 10` | gate passed (challenger: LightGBM, shift-val PR-AUC 0.971 vs 0.285); registry v2 → `challenger` |
| DVC | `dvc repro --dry` (all 7 stages), `dvc repro features eda` | DAG valid; data stages executed, `dvc.lock` written; refitted pipeline identical to the one used for training |
| Notebook | `notebooks/01_eda_and_results.ipynb` | executed end to end (10 code cells, no errors) |
| Diagrams | `python scripts/generate_diagrams.py` | 8 PNG (3600 px) + 8 SVG + 8 .drawio |

Training wall-clock on 2 vCPU was about 6 minutes, and retraining about 4 minutes.

## 3. Services

| Check | Result |
|---|---|
| FastAPI (`uvicorn app.main:app`) | `/health` → `status: ok`, model loaded, database sqlite |
| End-to-end scoring | `scripts/demo_requests.py --n 60`: 60 real engines scored; 13 alerts vs 15 truly in-window among them; median server latency 6.9 ms |
| Streamlit | all 10 pages loaded via Playwright with **0 `stException` elements**; the prediction page completed a live API call |
| MLflow UI | experiment runs, metric charts and model registry rendered (screenshots 10, 10b, 10c) |
| Swagger | authorised via the OAuth2 dialog; `POST /api/v1/predict` executed → `200` (screenshot 14) |

## 4. Docker Compose

| Check | Result |
|---|---|
| `docker compose build` | api, frontend and bootstrap images built (python:3.11-slim, CPU PyTorch) |
| `docker compose up -d` | postgres **healthy** → bootstrap **Exited (0)** after loading 265,256 rows + 5 drift runs into PostgreSQL → api **healthy** → frontend **healthy** |
| API in container | `/health` → `database: postgresql`; `/api/v1/fleet/summary` aggregated in PostgreSQL; 25 predictions scored and logged to PostgreSQL |
| Dashboard in container | System Health and Prediction History pages served from the frontend container (screenshots 15b, 15c) |
| Issue found and fixed | Inside the container, Streamlit's automatic `pages/` discovery overrode `st.navigation`, so the sidebar showed raw file names. The folder was renamed to `frontend/views/`, the image rebuilt, and the screenshots retaken |
| Build note | The build sandbox intercepts TLS. An optional `docker/certs/` CA hook was added to the Dockerfile. The sandbox CA is **not** included in the deliverable |

## 5. Not executed (honest gaps)
* **Windows / VS Code**: the commands are written for CMD and the code uses `pathlib` throughout, but no Windows machine was available. The first Windows run may surface environment-specific issues; please report them.
* **NVIDIA GPU**: the CUDA path (`get_device()`) is implemented but untested; every run used the CPU.
* **GitHub Actions**: the workflow files are written and their commands were run locally, but they have not run on GitHub's runners yet.
* **MLflow server container** (`--profile mlops`): defined but not started in this build. The MLflow UI was tested with `mlflow ui` locally.
* **Clean-environment install**: see §6.

## 6. Clean-environment verification
After packaging, the ZIP was extracted into an empty directory and verified with no files from the build tree:

| Step | Result |
|---|---|
| New Python 3.11 venv, then `pip install -r requirements-dev.txt` (CPU torch) | installed; all key imports OK |
| `pytest` | **61 passed** |
| `ruff check …` | passed |
| `python -m src.data.download` | 12 shipped raw files verified by checksum (cached) |
| `python -m src.data.bootstrap` | SQLite loaded (readings + drift history) |
| `uvicorn` + `/health` | `status: ok`, shipped model v20261207072827 loaded |
| `scripts/demo_requests.py --n 12` | 12 engines scored through the authenticated API |
| Streamlit, all 10 pages via Playwright | 0 exceptions |
| `python -m src.features.build` then `python -m src.training.train --quick` | completed, exit code 0 |

## 7. Hardware requirements
| | Minimum | Used for this build |
|---|---|---|
| CPU | 2 cores | 2 vCPU |
| RAM | 8 GB (training peak ≈ 3 GB) | 7 GB |
| Disk | 3 GB for the venv + 1 GB for data/artifacts (Docker images ≈ 4.3 GB) | — |
| GPU | optional (CUDA PyTorch) | none |
| OS | Windows 10/11, Linux, macOS (Python 3.11/3.12) | Linux |

## 8. Known limitations
See README §21. In short: simulated data; a small number of in-window test engines; model differences on the base fleet sit within the CIs; the cost ratio is an assumption; MLflow artifact URIs in the shipped `mlflow.db` point to the build machine.
