# Resume material — TurboSentinel

All figures come from executed runs in this repository (`artifacts/metrics/`, `TEST_REPORT.md`). It is a portfolio project on public NASA simulation data, not a production deployment. Describe it that way in interviews.

## Project description (one paragraph)
**TurboSentinel: Predictive Maintenance Intelligence for Turbofan Fleets.** An end-to-end ML system that predicts whether a jet engine will fail within its next 30 cycles and estimates remaining useful life from multivariate sensor histories (NASA C-MAPSS, 265K readings, 1,416 engines). It compares 10 traditional-ML and deep-learning models under one leakage-safe protocol, serves explained predictions through an authenticated FastAPI service and a Streamlit dashboard, and closes the MLOps loop with MLflow, DVC, GitHub Actions, Docker Compose/PostgreSQL, and Evidently-based drift monitoring that triggers transfer-learning retraining.

## ATS-friendly bullets
- **Built an end-to-end predictive-maintenance system** in Python (scikit-learn, XGBoost, LightGBM, PyTorch) on NASA C-MAPSS turbofan telemetry. Benchmarked 10 models (baselines, Random Forest, gradient boosting, Optuna-tuned LightGBM, an attention LSTM, a temporal CNN, and an ensemble) under an engine-grouped, leakage-safe protocol. The selected model reached a **test PR-AUC of 0.959 (95% bootstrap CI 0.940–0.972)** and alerted **all 45** test engines that entered their 30-cycle failure window, against **0.119** for an engine-age heuristic. A companion RUL regressor scored **13.2 RMSE**.
- **Engineered production-style serving and MLOps**: a FastAPI service with JWT auth, Pydantic physical-range validation, SHAP explanations per prediction, and a SQL prediction log (median latency 6.9 ms), plus a 10-page Streamlit/Plotly dashboard. Versioned models in the MLflow registry (champion/challenger aliases), made the pipeline reproducible with DVC, and shipped with Docker Compose (PostgreSQL, health-gated start-up) and GitHub Actions CI (61 pytest tests, 80% coverage).
- **Implemented drift monitoring and automated retraining**: Evidently/PSI data and prediction-drift checks detected a real operating-regime shift that cut realised PR-AUC from 0.96 to **0.05**. A regime-aware retraining workflow with LSTM transfer learning and a validation-based champion/challenger gate restored shift-domain test PR-AUC to **0.91** while holding 0.96 on the original fleet.

## Technology stack
Python 3.11 · NumPy · Pandas · SQL · PostgreSQL · SQLAlchemy · Pydantic · Pandera · scikit-learn · XGBoost · LightGBM · PyTorch (LSTM, TCN, transfer learning) · Optuna · SHAP · MLflow · DVC · Evidently · FastAPI · JWT · Streamlit · Plotly · Docker · Docker Compose · GitHub Actions · pytest · ruff

## Measured results (for interview discussion)
| Metric | Value | Source |
|---|---|---|
| Champion test PR-AUC (FD001+FD003, 29,692 engine-cycles) | 0.959 [0.940, 0.972] | `model_comparison.json` |
| Champion recall / precision at the validation-chosen threshold | 0.989 / 0.672 | `evaluation_details.json` |
| In-window test engines alerted | 45 / 45 | `evaluation_details.json` |
| Engine-age heuristic test PR-AUC | 0.119 | `model_comparison.json` |
| Best DL model test PR-AUC (LSTM + attention) | 0.934 [0.907, 0.954] | `model_comparison.json` |
| RUL RMSE (last cycle, 200 engines) | 13.24 | `rul_metrics.json` |
| PR-AUC under regime shift: before → after retraining | 0.058 → 0.912 | `retrain_report.json` |
| API median latency (60 real engines) | 6.9 ms | `TEST_REPORT.md` |
| Tests / coverage | 61 passed / 80% | `reports/test_results.txt` |

**Talking point.** Tuned LightGBM, the ensemble and logistic regression tied on validation (0.9881–0.9882). A pre-declared parsimony rule picked logistic regression, and the deep models were only competitive under distribution shift. Being able to explain *why the simpler model won* is part of the project's value.
