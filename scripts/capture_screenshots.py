"""Capture screenshots of the *running* application with Playwright.

Prerequisites (all running locally):
    API        uvicorn app.main:app --port 8000
    Dashboard  streamlit run frontend/app.py --server.port 8501
    MLflow     mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

    python -m playwright install chromium        # once
    python scripts/capture_screenshots.py [--chrome PATH] [--only name ...]

Nothing is mocked: every image is a browser capture of a live page.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "screenshots"
UI, API, MLFLOW = "http://127.0.0.1:8501", "http://127.0.0.1:8000", "http://127.0.0.1:5000"
W, H = 1600, 1000


def wait_streamlit(page: Page, extra_ms: int = 2500) -> None:
    page.wait_for_selector("[data-testid=stAppViewContainer]", timeout=60_000)
    page.wait_for_function("() => !document.querySelector('[data-testid=stStatusWidget]')", timeout=60_000)
    page.wait_for_timeout(extra_ms)
    if page.locator("[data-testid=stException]").count():
        raise RuntimeError(f"Streamlit exception on {page.url}")


def open_page(page: Page, path: str) -> None:
    page.goto(UI + path)
    wait_streamlit(page)


def scroll_to(page: Page, text: str, offset: int = -90) -> None:
    loc = page.get_by_text(text, exact=False).first
    loc.scroll_into_view_if_needed()
    page.evaluate(
        """(off) => { const m = document.querySelector('[data-testid=stMain]') || document.querySelector('section.main');
                       if (m) m.scrollBy(0, off); }""", offset)
    page.wait_for_timeout(1200)


def shot(page: Page, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    page.screenshot(path=str(OUT / f"{name}.png"))
    print("saved", name)


def dashboard(page: Page, only: set[str]) -> None:
    def want(n):
        return not only or n in only

    if want("01_fleet_command_center"):
        open_page(page, "/")
        shot(page, "01_fleet_command_center")
    if want("02_dataset_analytics"):
        open_page(page, "/dataset")
        shot(page, "02_dataset_analytics")
    if want("03_eda_degradation_trajectories"):
        open_page(page, "/dataset")
        scroll_to(page, "Degradation trajectories", -20)
        shot(page, "03_eda_degradation_trajectories")
        page.get_by_role("tab", name="Operating regimes").click()
        page.wait_for_timeout(2500)
        shot(page, "03b_eda_operating_regimes")
        page.get_by_role("tab", name="Correlation & quality").click()
        page.wait_for_timeout(2500)
        shot(page, "03c_eda_sensor_correlation")
    if want("04_model_comparison_ml_vs_dl"):
        open_page(page, "/models")
        shot(page, "04_model_comparison_ml_vs_dl")
        scroll_to(page, "Test PR-AUC with 95%")
        shot(page, "04b_model_comparison_ci_and_cost")
        scroll_to(page, "ROC and precision")
        shot(page, "04c_roc_pr_curves")
        scroll_to(page, "Hyper-parameter optimisation")
        shot(page, "04d_optuna_hpo")
    if want("05_model_evaluation_dashboard"):
        open_page(page, "/performance")
        shot(page, "05_model_evaluation_dashboard")
        scroll_to(page, "Confusion matrix")
        shot(page, "08_confusion_matrix_calibration_lead_time")
        scroll_to(page, "Learning curves")
        shot(page, "09_dl_training_curves")
        scroll_to(page, "Remaining-useful-life regressor")
        shot(page, "05b_rul_regressor")
    if want("06_prediction_interface"):
        open_page(page, "/predict")
        page.get_by_role("button", name="Assess engine").click()
        page.wait_for_selector("text=Risk band", timeout=60_000)
        page.wait_for_timeout(3000)
        shot(page, "06_prediction_interface")
    if want("07_shap_explainability"):
        open_page(page, "/explain")
        shot(page, "07_shap_explainability")
        page.get_by_text("LightGBM — TreeSHAP").click()
        wait_streamlit(page)
        scroll_to(page, "Dependence", -20)
        shot(page, "07b_shap_dependence_lightgbm")
    if want("11_model_monitoring_dashboard"):
        open_page(page, "/drift")
        shot(page, "11_model_monitoring_dashboard")
        scroll_to(page, "Per-feature PSI heatmap")
        shot(page, "12_data_drift_detection")
        scroll_to(page, "Drift-triggered retraining")
        shot(page, "12b_retraining_champion_vs_challenger")
        scroll_to(page, "Evidently data-drift report")
        page.wait_for_timeout(4000)
        shot(page, "12c_evidently_report_embedded")
    if want("16_prediction_history"):
        open_page(page, "/history")
        shot(page, "16_prediction_history")
    if want("17_system_health"):
        open_page(page, "/system")
        shot(page, "17_system_health")
    if want("18_project_overview"):
        open_page(page, "/overview")
        shot(page, "18_project_overview")


def mlflow_ui(page: Page) -> None:
    page.goto(f"{MLFLOW}/#/experiments/1/runs")
    page.wait_for_timeout(9000)
    close = page.locator("button[aria-label='Close'], button[aria-label='close']")
    for i in range(close.count()):  # dismiss the optional assistant side panel
        try:
            close.nth(i).click(timeout=1500)
        except Exception:  # noqa: BLE001
            pass
    page.wait_for_timeout(1500)
    shot(page, "10_mlflow_experiment_tracking")
    # switch the runs view to charts (second toggle button of the view switcher)
    page.mouse.click(312, 94)
    page.wait_for_timeout(1500)
    search = page.get_by_placeholder("Search metric charts").first
    if search.count():
        search.fill("test_pr_auc")
    page.wait_for_timeout(6000)
    shot(page, "10c_mlflow_metric_charts")
    page.goto(f"{MLFLOW}/#/models/turbosentinel-failure-classifier")
    page.wait_for_timeout(7000)
    shot(page, "10b_mlflow_model_registry")


def swagger(page: Page) -> None:
    page.goto(f"{API}/docs")
    page.wait_for_selector(".swagger-ui .opblock", timeout=30_000)
    page.wait_for_timeout(1500)
    shot(page, "13_fastapi_swagger_docs")

    env = dotenv_values(ROOT / ".env")
    page.click("button.authorize")
    page.fill("#oauth_username", env.get("API_USERNAME", "admin"))
    page.fill("#oauth_password", env.get("API_PASSWORD", ""))
    page.click(".auth-btn-wrapper button.authorize")
    page.wait_for_timeout(1500)
    page.click("button.btn-done")
    df = pd.read_parquet(ROOT / "data/interim/cmapss_labelled.parquet")
    eng = df[df["engine_id"] == "FD003-test-021"].sort_values("cycle").tail(30)
    cols = ["cycle", "op1", "op2", "op3", *[f"s{i}" for i in range(1, 22)]]
    body = {"engine": {"engine_id": "FD003-test-021", "readings": eng[cols].to_dict(orient="records")},
            "explain": True}
    op = page.locator("#operations-prediction-predict_api_v1_predict_post")
    op.locator(".opblock-summary").click()
    op.locator("button.try-out__btn").click()
    op.locator("textarea.body-param__text").fill(json.dumps(body))
    op.locator("button.execute").click()
    op.locator(".live-responses-table").wait_for(timeout=30_000)
    page.wait_for_timeout(1500)
    page.get_by_text("Server response").first.evaluate("e => e.scrollIntoView({block: 'start'})")
    page.evaluate("window.scrollBy(0, -330)")
    page.wait_for_timeout(800)
    shot(page, "14_api_request_response")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=None, help="path to a Chrome/Chromium binary (default: Playwright's)")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--skip-mlflow", action="store_true")
    args = ap.parse_args()
    only = set(args.only)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1.25)
        dashboard(page, only)
        if not only or "13_fastapi_swagger_docs" in only:
            swagger(page)
        if not args.skip_mlflow and (not only or "10_mlflow_experiment_tracking" in only):
            mlflow_ui(page)
        browser.close()


if __name__ == "__main__":
    main()
