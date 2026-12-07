<p align="center"><img src="docs/banner.png" alt="TurboSentinel banner" width="100%"></p>

# TurboSentinel: Predictive Maintenance Intelligence for Turbofan Fleets

TurboSentinel predicts whether a jet engine will **fail within its next 30 operating cycles** (one maintenance-planning window), estimates **remaining useful life (RUL)**, and explains each prediction with SHAP. It uses NASA's C-MAPSS run-to-failure telemetry. The project covers the full lifecycle: validated data ingestion, ten machine-learning and deep-learning models compared under one protocol, an authenticated FastAPI service, a 10-page Streamlit dashboard, MLflow tracking and model registry, a DVC pipeline, GitHub Actions CI, Docker Compose deployment with PostgreSQL, and a drift-monitoring loop. That loop detects a real operating-regime shift and retrains the model to recover.

Every number in this README comes from an actual run recorded in `artifacts/metrics/`, `reports/` and `mlflow.db`. Nothing is estimated or illustrative unless it says so.

---

## Contents
1. [Problem statement](#1-problem-statement) · 2. [Business use case](#2-business-use-case) · 3. [Key features](#3-key-features) · 4. [Technology stack](#4-technology-stack) · 5. [Architecture](#5-architecture) · 6. [End-to-end workflow](#6-end-to-end-workflow) · 7. [Dataset](#7-dataset) · 8. [ML methodology](#8-ml-methodology) · 9. [DL methodology](#9-dl-methodology) · 10. [Results](#10-results) · 11. [Explainability](#11-explainability) · 12. [MLOps](#12-mlops) · 13. [Monitoring & drift](#13-monitoring--drift-detection) · 14. [API](#14-api-documentation) · 15. [Screenshots](#15-dashboard--application-screenshots) · 16. [Installation (Windows CMD)](#16-installation--windows-cmd) · 17. [VS Code](#17-running-in-vs-code) · 18. [Docker](#18-docker) · 19. [Testing](#19-testing) · 20. [Project structure](#20-project-structure) · 21. [Limitations](#21-limitations) · 22. [Future work](#22-future-improvements)

---

## 1. Problem statement
Given the most recent 30 cycles of 21 sensor channels and 3 operating settings for an engine, estimate

* **P(failure within 30 cycles)**: a binary early-warning score with an alert threshold, and
* **RUL**: cycles left before failure (regression, capped at 125 cycles as is standard for C-MAPSS),

and keep both reliable when the fleet starts operating under conditions the model has never seen.

## 2. Business use case
Engine removals that come unplanned ground aircraft and disrupt maintenance-shop schedules. Removals made too early throw away useful life. A planner needs three things: a ranked list of engines likely to enter their failure window, an explanation that a reliability engineer can sanity-check, and an early signal when the model's inputs no longer look like its training data.

TurboSentinel sets its alert threshold on validation engines to minimise expected cost, assuming **a missed in-window failure costs 10× an unnecessary inspection**. That ratio is an illustrative assumption, and it is configurable in `configs/config.yaml`; the dashboard's threshold explorer recomputes the trade-off live. No monetary impact is claimed.

## 3. Key features
* **Leakage-safe pipeline**: engine-grouped splits, all statistics fitted on training engines only, and one serialised `FeaturePipeline` shared by training and serving.
* **10 models under one protocol**: 3 baselines, Random Forest, sklearn Gradient Boosting, XGBoost, Optuna-tuned LightGBM, an Optuna-tuned **LSTM with attention**, a dilated **Temporal CNN**, and an ML+DL ensemble.
* **Honest model selection**: the champion is the model with the highest validation PR-AUC, with a parsimony tie-break. Test PR-AUC comes with **engine-level bootstrap 95% CIs**.
* **Explainability**: exact linear SHAP for the champion and TreeSHAP for LightGBM. The top-5 factors are returned with every API prediction.
* **Production API**: FastAPI with JWT auth, Pydantic physical-range validation, structured JSON logs with request IDs, a prediction log in SQL, and hot model reload.
* **Monitoring**: Evidently + PSI feature drift, prediction drift, realised performance, and live PSI computed from the prediction log.
* **Drift → retrain loop**: a regime-aware pipeline, LightGBM retraining, LSTM **transfer learning vs. from-scratch**, a champion/challenger gate, and MLflow registry aliases `champion` / `challenger`.
* **MLOps**: MLflow tracking + registry, a 7-stage DVC pipeline, GitHub Actions (lint, tests on Python 3.11/3.12, real-data smoke run, Docker builds, weekly retrain workflow), and Docker Compose with PostgreSQL.

## 4. Technology stack
| Layer | Tools | Purpose |
|---|---|---|
| Data | Python 3.11, NumPy, Pandas, PyArrow, **Pandera**, **Pydantic** | parsing, labelling, schema + physical-range validation |
| Storage | **PostgreSQL 16** (Docker) / SQLite (local), **SQLAlchemy 2**, SQL | telemetry, prediction log, drift history, SQL fleet aggregates |
| ML | scikit-learn, **XGBoost**, **LightGBM**, Random Forest, Gradient Boosting | tabular models on window features |
| DL | **PyTorch** (CUDA if available, CPU fallback) | LSTM-attention, Temporal CNN, transfer learning |
| Tuning | **Optuna** (TPE) | LightGBM (30 trials) and LSTM (8 trials) |
| Explainability | **SHAP** | TreeSHAP + exact linear SHAP |
| Tracking | **MLflow** 3 | runs, metrics, curves, pyfunc model registry with aliases |
| Pipeline | **DVC** | reproducible `download → … → retrain` DAG |
| Monitoring | **Evidently** 0.7, PSI, KS | feature/prediction drift, realised performance |
| Serving | **FastAPI**, Uvicorn, PyJWT, bcrypt | REST API with OpenAPI docs |
| UI | **Streamlit**, **Plotly** | 10-page dashboard |
| Delivery | **Docker**, Docker Compose, **GitHub Actions**, pytest, ruff | CI/CD, deployment |

## 5. Architecture
The diagrams below are rendered PNGs. Editable **draw.io** and **SVG** sources sit in [`docs/architecture/source/`](docs/architecture/source/). They are generated from one layout specification by `python scripts/generate_diagrams.py`.

**Overall system architecture**
![System architecture](docs/architecture/01_system_architecture.png)

**End-to-end ML/DL pipeline**
![ML/DL pipeline](docs/architecture/02_ml_dl_pipeline.png)

**Data ingestion & processing**
![Data ingestion](docs/architecture/03_data_ingestion.png)

**Model training & evaluation**
![Training and evaluation](docs/architecture/04_training_evaluation.png)

**MLOps & CI/CD**
![MLOps and CI/CD](docs/architecture/05_mlops_cicd.png)

**Deployment (Docker Compose)**
![Deployment](docs/architecture/06_deployment.png)

**Monitoring & drift detection**
![Monitoring](docs/architecture/07_monitoring_drift.png)

**API ↔ frontend communication**
![API and frontend](docs/architecture/08_api_frontend.png)

## 6. End-to-end workflow
```
download (SHA-256 verified) → ingest & label → validate (Pandera) → load SQL
→ EDA → engine-grouped split → regime-aware preprocessing → 30-cycle windows
→ ML (tabular features) + DL (sequences) → Optuna → threshold on validation
→ test evaluation + bootstrap CIs → champion selection → SHAP → MLflow registry
→ FastAPI + Streamlit → prediction log → drift monitoring → retrain → gate
```
Demo workflow once installed: open the **Fleet Command Center**, then pick an engine on **Engine Risk Assessment** and score it through the API. Read its SHAP factors, check **Model Comparison**, then open **Drift Monitoring** to see the week-4 regime shift and the retrained challenger.

## 7. Dataset
**NASA C-MAPSS Turbofan Engine Degradation Simulation** (Saxena, Goebel, Simon & Eklund, PHM 2008; NASA Prognostics Center of Excellence; public domain). `src/data/download.py` fetches the 12 files from a GitHub mirror and rejects any file whose SHA-256 differs from the pinned checksum.

| Subset | Conditions | Fault modes | Train engines | Test engines | Role here |
|---|---|---|---|---|---|
| FD001 | 1 | 1 | 100 | 100 | base training domain |
| FD003 | 1 | 2 | 100 | 100 | base training domain |
| FD002 | 6 | 1 | 260 | 259 | **held out**: real covariate shift |
| FD004 | 6 | 2 | 249 | 248 | **held out**: shift + second fault |

The four subsets hold 265,256 readings from 1,416 engines. Validation found 0 missing values, 0 duplicate engine-cycles and 0 cycle gaps (`reports/data_quality.json`). Labels: training trajectories run to failure, so `RUL = last − t`. Test trajectories are truncated, so `RUL = published_RUL + last − t`, which gives **every** test cycle a true label. The target is `label = RUL ≤ 30`.

**Splits** (base domain): 160 training / 40 validation engines, grouped and stratified by subset. That gives 36,413 / 8,938 windows with 13.6% / 13.9% positives. The **test set is NASA's official test fleet**: 200 engines, 29,692 windows, 2.1% positives (in-service engines are mostly far from failure).

## 8. ML methodology
* **Preprocessing** (`src/features/preprocessing.py`): K-Means regime assignment on the operating settings (1 regime for the base model, 6 when retraining), sensor selection by within-regime coefficient of variation (16 of 21 kept; s1, s5, s16, s18, s19 are constant), per-regime z-scores, winsorising at the training 0.1/99.9% quantiles (1,019 training values clipped), and imputation of NaNs to the regime mean.
* **Features** (`src/features/windowing.py`): per sensor over the 30-cycle window, last value, mean, std, min, max, OLS slope, net change and EWM, plus engine age. That's 129 candidate features; a greedy |ρ| > 0.98 filter (`src/features/pipeline.py`) removed 26, leaving 103.
* **Models**: a prior-only dummy, an *engine-age-only* logistic regression (the "old engines fail" heuristic), logistic regression on all features, Random Forest, sklearn HistGradientBoosting, XGBoost (early stopping) and LightGBM tuned with **Optuna TPE (30 trials, objective = validation PR-AUC)**.
* **Thresholds** are selected on validation engines by minimum expected cost (FN 10 : FP 1), never on test.
* **Metrics**: PR-AUC is primary because positives are rare. Also reported are ROC-AUC, F1, precision, recall, accuracy, Brier score, the confusion matrix, engine-level detection, lead time, false-alarm rate, training time and inference latency. 95% CIs come from 200 engine-level bootstrap resamples.
* **Selection**: highest validation PR-AUC; among models within 0.002 of the best, the simplest wins.

## 9. DL methodology
* **Input**: `(N, 30, 16)` sequences from the same fitted preprocessor. Short histories are left-padded, so engines can be scored from cycle 1.
* **LSTM + attention** (`src/training/networks.py`): a stacked LSTM whose hidden states are pooled by additive attention and concatenated with the last state, followed by an MLP head. Optuna (8 trials × 8 epochs) chose `hidden=64, layers=2, dropout=0.062, lr=4.3e-4`. The final model trained up to 30 epochs.
* **Temporal CNN**: 1×1 input projection, four residual dilated-conv blocks (dilations 1·2·4·8), and global average + max pooling.
* **Training loop**: AdamW, ReduceLROnPlateau on validation PR-AUC, gradient clipping, early stopping (patience 6), best-epoch restore, and full loss / PR-AUC histories. It uses CUDA automatically when available (`FORCE_CPU=1` overrides). All reported runs were on CPU.
* **Transfer learning** (retraining): the base LSTM's weights are fine-tuned at `lr=3e-4` on base + shift-domain engines and compared with an identical network trained from scratch on the same 10-epoch budget.

## 10. Results
All results are on NASA's **official test fleet (FD001+FD003, 200 engines, 29,692 engine-cycles)**. Thresholds were chosen on validation engines. Source: `artifacts/metrics/model_comparison.json`.

| Model | Family | Val PR-AUC | **Test PR-AUC** [95% CI] | ROC-AUC | F1 | Precision | Recall | Train time |
|---|---|---|---|---|---|---|---|---|
| **Logistic regression (champion)** | linear | 0.9881 | **0.959** [0.940, 0.972] | 0.9990 | 0.801 | 0.672 | 0.989 | 0.2 s |
| LightGBM (Optuna) | ML | 0.9882 | 0.954 [0.929, 0.969] | 0.9989 | 0.786 | 0.653 | 0.989 | 1.6 s |
| Ensemble LightGBM + LSTM | ML+DL | 0.9882 | 0.951 [0.929, 0.967] | 0.9988 | 0.803 | 0.683 | 0.974 | 59 s |
| XGBoost | ML | 0.9866 | 0.952 [0.927, 0.966] | 0.9988 | 0.782 | 0.649 | 0.984 | 3.1 s |
| sklearn Gradient Boosting | ML | 0.9851 | 0.950 [0.924, 0.966] | 0.9987 | 0.762 | 0.620 | 0.989 | 2.6 s |
| Random Forest | ML | 0.9840 | 0.944 [0.915, 0.961] | 0.9986 | 0.765 | 0.623 | 0.990 | 26.9 s |
| LSTM + attention (Optuna) | DL | 0.9852 | 0.934 [0.907, 0.954] | 0.9983 | 0.724 | 0.569 | 0.994 | 58 s |
| Temporal CNN | DL | 0.9826 | 0.907 [0.871, 0.937] | 0.9964 | 0.739 | 0.604 | 0.952 | 109 s |
| Engine-age-only logistic | baseline | 0.4316 | 0.119 [0.056, 0.194] | 0.8787 | 0.139 | 0.075 | 0.862 | <0.1 s |
| Prior (dummy) | baseline | 0.1387 | 0.021 [0.014, 0.027] | 0.5000 | 0.041 | 0.021 | 1.000 | <0.1 s |

**How to read this.**
* The engineered window features carry most of the signal. Against the naive baselines, the jump is large: the "engine age" heuristic reaches a test PR-AUC of 0.119, while models that use the sensor features reach 0.907–0.959.
* LightGBM, the ensemble and logistic regression are **tied on validation** (0.9881–0.9882), and their test CIs overlap heavily. The parsimony rule therefore selected **logistic regression**: it is the cheapest to serve (0.3 ms per 1,000 predictions), exactly explainable, and best on test PR-AUC. That outcome was decided by the rule, not chosen after looking at test results.
* On this single-condition fleet the deep sequence models did **not** beat the gradient-boosted trees. Their value appears under distribution shift (below), where the transfer-learned LSTM matched retrained LightGBM.
* **Champion confusion matrix** (test, threshold 0.049): TP 616 · FP 300 · FN 7 · TN 28,769. All 45 test engines that entered their failure window were alerted inside it. 1.5% of clearly healthy engines (RUL > 50) received a false alert.
* **Lead time caveat**: the median lead time is 30 cycles because alerts fire on the first in-window cycle. The metric is capped by the horizon definition, so it does not show earlier detection.

**RUL regressor** (LightGBM, RUL capped at 125, standard last-cycle protocol, `artifacts/metrics/rul_metrics.json`):

| Test set | RMSE | MAE | PHM08 score |
|---|---|---|---|
| FD001 (100 engines) | 13.29 | 9.63 | 264.9 |
| FD003 (100 engines) | 13.19 | 9.74 | 272.2 |
| Combined (200) | 13.24 | 9.69 | 537.1 |

**Drift recovery** (`artifacts/metrics/retrain_report.json`; PR-AUC):

| Model | Base test (FD001/3) | Shift test (FD002/4) |
|---|---|---|
| Current champion (logistic regression, 1 regime) | 0.959 | **0.058** |
| Retrained LightGBM, 6 regimes (**challenger**, gate passed) | 0.957 | **0.912** |
| LSTM fine-tuned from base weights (transfer) | 0.932 | 0.897 |
| LSTM from scratch (same budget) | 0.925 | 0.894 |

Transfer learning gave a small, consistent edge over training from scratch: best validation PR-AUC 0.9753 vs 0.9733, and slightly better on both test sets. That edge is marginal and is reported as such.

Static figures: `reports/figures/` (confusion matrices, ROC/PR curves, learning curves, SHAP summary, lead time).

## 11. Explainability
* **Global**: mean |SHAP| for both models (Explainability page, `reports/figures/shap_summary.png`). For LightGBM the top drivers are the slope of HPC-outlet static pressure (`s11_slope`), engine age, the smoothed HPC-outlet temperature (`s3_ewm`), and fan-speed trends (`s8_slope`, `s13_slope`). Those are physically plausible degradation indicators.
* **Local**: every `/predict` call returns the top-5 contributions in log-odds. Logistic regression gets an **exact** linear SHAP decomposition, `coefᵢ·(xᵢ−μᵢ)/σᵢ`. Tree models get TreeSHAP. The DL models and the ensemble are explained with the LightGBM TreeSHAP surrogate, and the response says so in `explanation_method`.
* **Caveat**: the window features are correlated, so linear SHAP can assign counter-intuitive signs. For example, engine age gets a negative weight once the degradation features are already in the model. Attributions describe the model, not causal physics.

## 12. MLOps
* **MLflow** (`mlflow.db` + `mlruns/`): one run per model with parameters, test/validation/engine metrics, per-epoch curves, training time and latency. The whole predictor (feature pipeline + models) is logged as an **MLflow pyfunc** model. Registry `turbosentinel-failure-classifier`: **v1 → alias `champion`**, **v2 (retrained) → alias `challenger`**.
* **DVC** (`dvc.yaml`): `download → ingest → eda → features → train → monitor → retrain`, with parameters bound to `configs/config.yaml`. `dvc repro` re-runs only stale stages. `dvc.lock` records the stages executed for this release (download → features).
* **GitHub Actions**: `ci.yml` runs ruff, then unit + integration tests on Python 3.11 and 3.12, then a real-data smoke pipeline (download → quick training → monitoring → API tests) and Docker image builds. `retrain.yml` runs weekly: `dvc repro monitor`, then retraining if the monitor recommends it, and uploads the gate report for human review.
* **Versioning**: `manifest.json` records the model version, data SHA-256, thresholds, MLflow run IDs and test metrics. The API exposes it at `/api/v1/model/info`.
* **Promotion** is deliberately human-in-the-loop: `python -m src.training.retrain --promote` swaps the bundle (keeping `artifacts/models_previous/`), and `POST /api/v1/model/reload` hot-swaps it in the running API.

## 13. Monitoring & drift detection
`python -m src.monitoring.simulate` replays five weekly batches of **unseen** engines through the served model and compares each with an *operational-snapshot* reference. The reference is built from validation engines observed at random points of their life, so comparing it with in-service engines doesn't produce false life-stage "drift".

| Week | Engines | Status | Features drifted (PSI > 0.25) | Prediction PSI | Realised PR-AUC | Recall |
|---|---|---|---|---|---|---|
| 01 | FD001 test 1–50 | warning | 10% | 0.093 | 0.962 | 0.982 |
| 02 | FD001 test 51–100 | warning | 15% | 0.117 | 0.942 | 0.982 |
| 03 | FD003 test | warning | 25% | 0.236 | 0.968 | 0.997 |
| 04 | FD002 test (6 regimes) | **alert** | 75% | 1.952 | **0.054** | 0.028 |
| 05 | FD004 test (6 regimes, 2 faults) | **alert** | 75% | 1.451 | **0.078** | 0.303 |

An alert fires when at least 30% of the top-20 SHAP features have PSI > 0.25, or prediction PSI ≥ 0.25. Results are written to the `drift_runs` table, to per-week Evidently HTML reports in `reports/monitoring/`, and to the dashboard. The alert recommends retraining, which produced the challenger above. Live monitoring (`GET /api/v1/monitoring/predictions`) also tracks PSI, alert rate and latency over the last N served predictions.

## 14. API documentation
Interactive docs live at `http://127.0.0.1:8000/docs` (Swagger) and `/redoc`.

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | – | liveness, model version, database status |
| POST | `/api/v1/auth/token` | – | OAuth2 password form → JWT (HS256) |
| POST | `/api/v1/predict` | Bearer | one engine's cycle history → probability, alert, band, RUL, SHAP factors |
| POST | `/api/v1/predict/batch` | Bearer | up to 100 engines |
| GET | `/api/v1/model/info` | – | champion, served models, thresholds, test metrics |
| POST | `/api/v1/model/reload` | Bearer | hot-reload after promotion |
| GET | `/api/v1/predictions` | – | prediction log |
| GET | `/api/v1/monitoring/predictions` | – | live prediction-distribution PSI |
| GET | `/api/v1/monitoring/drift` | – | batch drift runs |
| GET | `/api/v1/fleet/summary` | – | fleet statistics aggregated in SQL |

Each reading is validated against physical ranges, and cycles must be strictly increasing. Invalid input returns `422` with field-level errors. Responses carry an `x-request-id` header, and logs are JSON lines.

```cmd
curl -X POST http://127.0.0.1:8000/api/v1/auth/token -d "username=admin&password=YOUR_PASSWORD"
```
`python scripts/demo_requests.py --n 60` scores 60 real test engines end to end.

## 15. Dashboard & application screenshots
All images are Playwright captures of the running application (`scripts/capture_screenshots.py`, `scripts/capture_docker_evidence.py`). None are mockups.

| | |
|---|---|
| **1 · Fleet Command Center**<br>![](screenshots/01_fleet_command_center.png) | **2 · Dataset analytics (SQL fleet summary)**<br>![](screenshots/02_dataset_analytics.png) |
| **3 · EDA: degradation trajectories**<br>![](screenshots/03_eda_degradation_trajectories.png) | **3b · EDA: operating regimes**<br>![](screenshots/03b_eda_operating_regimes.png) |
| **3c · EDA: sensor correlation & quality**<br>![](screenshots/03c_eda_sensor_correlation.png) | **4 · ML vs DL model comparison**<br>![](screenshots/04_model_comparison_ml_vs_dl.png) |
| **4b · Bootstrap CIs and accuracy vs cost**<br>![](screenshots/04b_model_comparison_ci_and_cost.png) | **4c · ROC and PR curves**<br>![](screenshots/04c_roc_pr_curves.png) |
| **4d · Optuna optimisation**<br>![](screenshots/04d_optuna_hpo.png) | **5 · Model evaluation (threshold economics)**<br>![](screenshots/05_model_evaluation_dashboard.png) |
| **6 · Prediction interface (live API call)**<br>![](screenshots/06_prediction_interface.png) | **7 · SHAP explainability**<br>![](screenshots/07_shap_explainability.png) |
| **7b · SHAP dependence (LightGBM)**<br>![](screenshots/07b_shap_dependence_lightgbm.png) | **8 · Confusion matrix, calibration, lead time**<br>![](screenshots/08_confusion_matrix_calibration_lead_time.png) |
| **9 · DL training curves**<br>![](screenshots/09_dl_training_curves.png) | **5b · RUL regressor**<br>![](screenshots/05b_rul_regressor.png) |
| **10 · MLflow experiment tracking**<br>![](screenshots/10_mlflow_experiment_tracking.png) | **10b · MLflow model registry**<br>![](screenshots/10b_mlflow_model_registry.png) |
| **10c · MLflow metric charts**<br>![](screenshots/10c_mlflow_metric_charts.png) | **11 · Monitoring dashboard**<br>![](screenshots/11_model_monitoring_dashboard.png) |
| **12 · Data drift (PSI heatmap)**<br>![](screenshots/12_data_drift_detection.png) | **12b · Retraining: champion vs challenger**<br>![](screenshots/12b_retraining_champion_vs_challenger.png) |
| **12c · Evidently report**<br>![](screenshots/12c_evidently_report_embedded.png) | **13 · FastAPI Swagger docs**<br>![](screenshots/13_fastapi_swagger_docs.png) |
| **14 · Successful API request/response**<br>![](screenshots/14_api_request_response.png) | **15 · Running under Docker Compose**<br>![](screenshots/15_docker_compose_running.png) |
| **15b · Dockerised dashboard on PostgreSQL**<br>![](screenshots/15b_docker_dashboard_system_health.png) | **15c · Dockerised prediction history**<br>![](screenshots/15c_docker_prediction_history.png) |
| **16 · Prediction history**<br>![](screenshots/16_prediction_history.png) | **17 · System health & registry**<br>![](screenshots/17_system_health.png) |
| **18 · Project overview**<br>![](screenshots/18_project_overview.png) | |

## 16. Installation (Windows CMD)
Requirements: **Python 3.11 or 3.12**, about 3 GB of free disk, and 8 GB RAM recommended. Docker Desktop is optional. Run the commands below in **Command Prompt** from the project folder. [`docs/WINDOWS_CMD.md`](docs/WINDOWS_CMD.md) has the same steps, each with what it does and the output to expect.

```cmd
:: 1. Create and activate a virtual environment
py -3.11 -m venv .venv
.venv\Scripts\activate.bat

:: 2. Install dependencies (CPU PyTorch by default)
python -m pip install --upgrade pip
pip install -r requirements-dev.txt

:: 3. Configure secrets (edit JWT_SECRET_KEY and API_PASSWORD)
copy .env.example .env
notepad .env

:: 4. Data: download (or reuse shipped data\raw), validate, load SQL, EDA
python -m src.data.download
python -m src.data.ingest --to-db
python -m src.data.eda

:: 5. Features + training (about 10 min on a 2-core CPU; add --quick for a 2-minute smoke run)
python -m src.features.build
python -m src.training.train

:: 6. Monitoring replay and drift-triggered retraining
python -m src.monitoring.simulate
python -m src.training.retrain --epochs 10

:: 7. Start the API (terminal 1)
uvicorn app.main:app --host 127.0.0.1 --port 8000

:: 8. Start the dashboard (terminal 2, after activating .venv)
streamlit run frontend\app.py

:: 9. Tests
pytest
```
The ZIP ships with trained artifacts, so steps 4–6 are optional: running `python -m src.data.bootstrap`, then steps 7–8, is enough to explore the app. The bootstrap loads the telemetry and monitoring history into the local database.

**Optional NVIDIA GPU**: install the CUDA build of PyTorch 2.15 using the command for your CUDA version from https://pytorch.org/get-started/locally/, *after* step 2. Training picks up the GPU automatically. Set `set FORCE_CPU=1` to disable it.

**MLflow UI**: `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000`, then open http://127.0.0.1:5000.

## 17. Running in VS Code
1. **File → Open Folder…** and select the project folder.
2. **Ctrl+Shift+P → Python: Select Interpreter → `.venv\Scripts\python.exe`**.
3. Open a terminal (**Ctrl+`**), choose **Command Prompt** from the terminal drop-down, and run the commands above. Use the **+** button for the second terminal (dashboard).
4. Tests: in the **Testing** panel, configure *pytest* with folder `tests`.

## 18. Docker
```cmd
copy .env.example .env
docker compose up --build
```
* Dashboard: http://localhost:8501 · API: http://localhost:8000/docs
* MLflow UI (optional profile): `docker compose --profile mlops up mlflow`, then http://localhost:5000
* Stop: `docker compose down` (add `-v` to also drop the PostgreSQL volume)

Start-up order is health-gated: `postgres` (healthy) → `bootstrap` (loads 265,256 readings and drift history, then exits 0) → `api` (healthy) → `frontend`. The images run as a non-root user, models are mounted read-only, and secrets come only from `.env`. If your network intercepts TLS (corporate proxy), put its CA certificate in `docker/certs/` before building.

## 19. Testing
```cmd
pytest                     :: 61 tests: unit + integration + API
pytest --cov               :: coverage report
ruff check src app tests frontend scripts
```
* **Unit (36)**: ingestion, labelling, validation, splitting, preprocessing (constant sensors, imputation, clipping, regimes), windowing, metrics, champion rule, PSI / drift, networks, checkpointing, schemas, JWT.
* **Integration (14)**: synthetic C-MAPSS-format fleet → feature pipeline → trained models → `TurboPredictor` for every model type, ML model zoo, Optuna, RUL head, plots, monitoring reference, database round-trip.
* **API (11)**: auth flow, validation errors, every served model, batch scoring, prediction log, monitoring endpoints, hot reload. These run against the real trained bundle.

Results: [`TEST_REPORT.md`](TEST_REPORT.md) and the raw output in `reports/test_results.txt` (**61 passed, 80% line coverage**).

## 20. Project structure
```
TurboSentinel/
├── app/                     FastAPI service
│   ├── api/routes.py        endpoints
│   ├── core/                settings (pydantic-settings), JWT security
│   ├── models/orm.py        ORM re-exports (shared schema)
│   ├── schemas/             Pydantic request/response contracts
│   ├── services/            model service (load/predict/log), monitoring service
│   └── main.py              app factory, middleware, error handling
├── src/
│   ├── data/                download, ingest, validation, split, db, eda, bootstrap
│   ├── features/            preprocessing, windowing, pipeline, build
│   ├── training/            ml, networks, dl, train, retrain, tracking, data
│   ├── evaluation/          metrics, plots, explain
│   ├── inference/           predictor, MLflow pyfunc
│   ├── monitoring/          drift, reference, simulate
│   └── utils/               config, JSON logging, reproducibility
├── frontend/                Streamlit app (app.py, views/, common.py)
├── configs/config.yaml      single source of pipeline configuration
├── tests/                   unit/, integration/, api/
├── notebooks/               01_eda_and_results.ipynb (executed)
├── scripts/                 diagrams, screenshots, demo requests, banner
├── docs/                    architecture PNGs + editable sources, WINDOWS_CMD.md
├── data/                    raw/ (C-MAPSS), interim/, monitoring/  (processed/ is regenerated)
├── artifacts/               models/, models_challenger/, metrics/
├── reports/                 figures, Evidently HTML, data quality, test results
├── screenshots/             captures of the running application
├── mlruns/ · mlflow.db      MLflow tracking + registry
├── .github/workflows/       ci.yml, retrain.yml
├── Dockerfile · docker-compose.yml · dvc.yaml · Makefile
├── requirements.txt · requirements-dev.txt · pyproject.toml · .env.example
└── README.md · TEST_REPORT.md · RESUME_BULLETS.md
```

## 21. Limitations
* **The data is simulated.** C-MAPSS comes from a physics simulator. Real engine telemetry adds sensor faults, maintenance events and partial observability that this project does not model.
* **The base task is easy for engineered features.** On the single-condition fleet, model differences are within the bootstrap CIs, and the DL models did not beat the boosted trees.
* **The test fleet is small for engine-level claims.** 45 test engines enter their failure window, and lead time is capped by the 30-cycle horizon definition.
* **The cost ratio is an assumption.** The 10:1 ratio sets the threshold. It is not an estimate of real maintenance cost.
* **Model and tracking stores are local.** Models are served from a local bundle, and MLflow runs on local SQLite plus files. Artifact URIs in the shipped `mlflow.db` point to the original build machine, so the runs, metrics and registry entries are browsable on another machine, but logged artifacts may not open there. Re-running training regenerates them locally.
* **Validation environment.** This build was validated on Linux (Python 3.11, CPU, Docker Engine 29). Windows CMD commands are provided, and the code avoids OS-specific paths, but it has **not** been executed on Windows or on a GPU (see TEST_REPORT.md).
* **Security is demo-grade.** There is a single user account from `.env`, and no rate limiting or TLS termination. A production deployment needs an identity provider and a reverse proxy.

## 22. Future improvements
* Multi-horizon or survival-analysis output (hazard over 10/30/50 cycles) instead of one fixed window.
* Conformal prediction intervals for RUL.
* Feature store and streaming ingestion (Kafka) to replace batch replay.
* Prometheus/Grafana metrics, and a remote MLflow artifact store such as S3/MinIO.
* Canary rollout of the challenger, with shadow scoring before promotion.
* Validation on real fleet data (for example, N-CMAPSS flight-level data).

---
Data: NASA Prognostics Center of Excellence, C-MAPSS. Diagrams and code: MIT License. Author: Roohii Bbindal.
