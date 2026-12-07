"""Render TurboSentinel's eight architecture diagrams.

Outputs, per diagram, in docs/architecture/:
    NN_name.png            3600-px-wide raster for README and slides
    source/NN_name.svg     vector, editable in Figma / Inkscape / Illustrator
    source/NN_name.drawio  editable in diagrams.net (draw.io desktop or web)

The layouts below are the editable "source of truth"; re-run after changes:
    python scripts/generate_diagrams.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "architecture" / "source"))

from diagram_engine import Diagram, Edge, Group, Node, render_drawio, render_matplotlib  # noqa: E402

OUT = ROOT / "docs" / "architecture"


# ------------------------------------------------------------------ 1
def system_architecture() -> Diagram:
    d = Diagram("01_system_architecture", "TurboSentinel — Overall System Architecture",
                "From NASA run-to-failure telemetry to explained, monitored failure-window predictions",
                height=860)
    d.groups += [
        Group("a", 40, 120, 250, 350, "Data sources", "data"),
        Group("b", 320, 120, 270, 350, "Data platform", "data"),
        Group("c", 620, 120, 520, 350, "Training & experimentation", "ml"),
        Group("d", 1170, 120, 270, 350, "Serving", "backend"),
        Group("e", 1470, 120, 290, 350, "Consumers", "frontend"),
        Group("ops", 320, 525, 1440, 290, "MLOps · monitoring · delivery", "mlops", dashed=True, label_right=True),
    ]
    R1, R2, R3 = 160, 270, 380
    d.nodes += [
        Node("nasa", 55, R1, "NASA C-MAPSS", "PCoE turbofan simulation\nFD001–FD004", "data", "cloud"),
        Node("raw", 55, R2, "Raw data store", "data/raw · DVC-tracked\nSHA-256 verified", "data", "file"),
        Node("ingest", 340, R1, "Ingestion & labelling", "Pandas · RUL + 30-cycle label", "data", "layers", w=230),
        Node("valid", 340, R2, "Data validation", "Pandera schema · ranges\ncycle continuity", "data", "check", w=230),
        Node("pg", 340, R3, "PostgreSQL / SQLite", "readings · predictions\ndrift_runs (SQLAlchemy)", "database",
             "db", w=230),
        Node("feat", 640, R1, "Feature pipeline", "regime-aware scaling · outlier clipping · 30-cycle windows · "
             "103 window features", "data", "filter", w=485),
        Node("ml", 640, R2, "Traditional ML", "LogReg · RF · sklearn GB\nXGBoost · LightGBM (Optuna)", "ml", "tree",
             w=230),
        Node("dl", 895, R2, "Deep learning", "LSTM-attention (Optuna)\nTemporal CNN · PyTorch", "dl", "nn", w=230),
        Node("eval", 640, R3, "Evaluation & selection", "cost-based threshold · engine bootstrap CI · "
             "parsimony champion · SHAP", "ml", "trophy", w=485),
        Node("bundle", 1185, R1, "Model bundle", "pipeline + models + manifest", "backend", "cube", w=240),
        Node("api", 1185, R2, "FastAPI service", "JWT · Pydantic validation\n/predict · /health · /monitoring",
             "backend", "api", w=240, badge=":8000"),
        Node("pred", 1185, R3, "TurboPredictor", "features → score → SHAP → RUL", "backend", "bolt", w=240),
        Node("users", 1490, R1, "Maintenance planners", "reliability engineers", "external", "user", w=250),
        Node("ui", 1490, R2, "Streamlit dashboard", "10 pages · Plotly", "frontend", "browser", w=250, badge=":8501"),
        Node("clients", 1490, R3, "Fleet / MRO systems", "REST clients", "external", "wave", w=250),
        Node("monitor", 340, 575, "Drift monitoring job", "Evidently (PSI) · KS · realised\nPR-AUC / recall",
             "monitoring", "pulse", w=230),
        Node("retrain", 340, 705, "Retraining workflow", "regime-aware · transfer learning\nchampion/challenger gate",
             "monitoring", "refresh", w=230),
        Node("mlflow", 772, 575, "MLflow", "experiment tracking\nmodel registry · alias champion", "mlops", "beaker",
             w=220),
        Node("dvc", 772, 705, "DVC pipeline", "download → … → retrain", "mlops", "layers", w=220),
        Node("docker", 1185, 575, "Docker Compose", "postgres · api · ui · mlflow", "mlops", "container", w=240),
        Node("gha", 1490, 575, "GitHub Actions", "lint · tests · smoke · images\nweekly monitor & retrain", "mlops",
             "branch", w=250),
    ]
    d.edges += [
        Edge("nasa", "raw", "HTTPS", "b", "t"),
        Edge("raw", "ingest", "parse", "r", "l"),
        Edge("ingest", "valid", "", "b", "t"),
        Edge("valid", "pg", "sensor_readings", "b", "t"),
        Edge("valid", "feat", "valid frames", "r", "l:0.5", via=[(607, 305), (607, 195)]),
        Edge("feat", "ml", "tabular", "b:0.24", "t"),
        Edge("feat", "dl", "sequences", "b:0.76", "t"),
        Edge("ml", "eval", "", "b", "t:0.24"),
        Edge("dl", "eval", "", "b", "t:0.76"),
        Edge("eval", "bundle", "export", "r", "l", via=[(1155, 415), (1155, 195)], label_pos=0.78),
        Edge("bundle", "api", "load", "b", "t"),
        Edge("api", "pred", "score", "b", "t"),
        Edge("users", "ui", "uses", "b", "t"),
        Edge("ui", "api", "", "l", "r:0.5"),
        Edge("clients", "api", "", "l", "r:0.8", via=[(1460, 415), (1460, 326)]),
        Edge("pred", "pg", "prediction log", "b:0.25", "b:0.8", via=[(1245, 492), (524, 492)], label_pos=0.8),
        Edge("pg", "monitor", "batches", "b:0.3", "t:0.3"),
        Edge("monitor", "retrain", "alert", "b", "t"),
        Edge("retrain", "mlflow", "challenger", "r", "l:0.7"),
        Edge("eval", "mlflow", "runs · registry", "b:0.5", "t", via=[(882, 540)], label_pos=0.62),
        Edge("dvc", "mlflow", "repro", "t", "b", dashed=True),
        Edge("gha", "dvc", "weekly dvc repro", "b", "r", via=[(1615, 740)]),
        Edge("gha", "docker", "build images", "l", "r"),
        Edge("docker", "pred", "deploys", "t:0.75", "b:0.75", dashed=True),
    ]
    return d


# ------------------------------------------------------------------ 2
def ml_dl_pipeline() -> Diagram:
    d = Diagram("02_ml_dl_pipeline", "End-to-End ML / DL Pipeline",
                "One feature pipeline feeds a tabular ML track and a sequence DL track; both are judged identically",
                height=860)
    d.groups += [
        Group("g1", 20, 120, 1760, 130, "1 · Data preparation", "data"),
        Group("g2", 20, 290, 1760, 130, "2a · Tabular track — traditional ML", "ml"),
        Group("g3", 20, 460, 1760, 180, "2b · Sequence track — deep learning", "dl"),
        Group("g4", 20, 680, 1760, 130, "3 · Evaluate · explain · ship", "mlops"),
    ]
    xs = [50, 290, 530, 770, 1010, 1250, 1490]
    y1, y2, y4 = 160, 330, 720
    for (nid, t, sub, ic), x in zip([
        ("dl_", "Download", "4 subsets · SHA-256", "cloud"),
        ("ing", "Ingest & label", "RUL · failure ≤ 30 cycles", "layers"),
        ("val", "Validate", "Pandera · ranges", "check"),
        ("eda", "EDA", "lifetimes · regimes", "chart"),
        ("pre", "Preprocess", "regime z-score · clip", "sliders"),
        ("spl", "Engine-grouped split", "160 train · 40 val engines", "split"),
        ("win", "Windowing", "30 cycles · left-padded", "wave")], xs, strict=True):
        d.nodes.append(Node(nid, x, y1, t, sub, "data", ic, w=210))
    for (nid, t, sub, ic, cat), x in zip([
        ("wf", "Window features", "8 statistics × 16 sensors\n+ engine age", "filter", "ml"),
        ("cf", "Correlation filter", "|ρ| > 0.98 removed\n→ 103 features", "filter", "ml"),
        ("zoo", "Classical models", "LogReg · Random Forest\nsklearn GB · XGBoost", "tree", "ml"),
        ("opt", "Optuna TPE", "30 trials · LightGBM\nobjective val PR-AUC", "sliders", "ml"),
        ("lgb", "LightGBM (tuned)", "best params", "tree", "ml"),
        ("rul", "RUL regressor", "capped RUL (125)", "clock", "ml")], xs, strict=False):
        d.nodes.append(Node(nid, x, y2, t, sub, cat, ic, w=210))
    d.nodes += [
        Node("seq", 50, 518, "Sequence tensors", "(N, 30, 16) float32", "dl", "layers", w=210),
        Node("optl", 290, 478, "Optuna TPE", "8 trials · LSTM size / lr\ndropout", "dl", "sliders", w=210),
        Node("tcn", 530, 562, "Temporal CNN", "dilations 1·2·4·8\nresidual blocks", "dl", "nn", w=210),
        Node("lstm", 530, 478, "LSTM + attention", "stacked LSTM\nattention pooling", "dl", "nn", w=210, h=66),
        Node("loop", 770, 518, "Training loop", "AdamW · early stop\nGPU → CPU fallback", "dl",
             "refresh", w=230),
    ]
    for (nid, t, sub, ic), x in zip([
        ("ens", "Ensemble", "mean(LightGBM, LSTM)", "layers"),
        ("thr", "Alert threshold", "val · cost FN 10 : FP 1", "sliders"),
        ("met", "Test evaluation", "PR-AUC · lead time\nbootstrap 95% CI", "chart"),
        ("chp", "Champion selection", "val PR-AUC + parsimony", "trophy"),
        ("shp", "SHAP explainability", "TreeSHAP · linear SHAP", "search"),
        ("reg", "MLflow registry", "pyfunc · alias champion", "tag"),
        ("bun", "Serving bundle", "models + manifest", "cube")], xs, strict=True):
        d.nodes.append(Node(nid, x, y4, t, sub, "mlops", ic, w=210))
    chain1 = ["dl_", "ing", "val", "eda", "pre", "spl", "win"]
    d.edges += [Edge(a, b) for a, b in zip(chain1, chain1[1:], strict=False)]
    d.edges += [
        Edge("win", "wf", "", "b", "l", via=[(1595, 272), (29, 272), (29, 363)]),
        Edge("win", "seq", "", "b", "l", via=[(1595, 272), (29, 272), (29, 551)]),
        Edge("wf", "cf"), Edge("cf", "zoo"), Edge("zoo", "opt"), Edge("opt", "lgb"),
        Edge("lgb", "rul", "", dashed=True),
        Edge("seq", "optl", "", "r", "l"), Edge("seq", "tcn", "", "r", "l"),
        Edge("optl", "lstm"), Edge("lstm", "loop", "", "r", "l:0.3"), Edge("tcn", "loop", "", "r", "l:0.75"),
        Edge("lgb", "ens", "val / test scores", "b", "l", via=[(1115, 660), (29, 660), (29, 753)], label_pos=0.15),
        Edge("loop", "ens", "", "b", "l", via=[(885, 660), (29, 660), (29, 753)]),
        Edge("ens", "thr"), Edge("thr", "met"), Edge("met", "chp"), Edge("chp", "shp"), Edge("shp", "reg"),
        Edge("reg", "bun"),
        Edge("rul", "bun", "RUL head", "r", "t", via=[(1700, 363), (1700, 700), (1595, 700)]),
    ]
    return d


# ------------------------------------------------------------------ 3
def data_ingestion() -> Diagram:
    d = Diagram("03_data_ingestion", "Data Ingestion & Processing Workflow",
                "Every statistic is learned on training engines only; the fitted object is reused verbatim at serving time",
                height=820)
    d.groups += [
        Group("a", 20, 120, 1760, 250, "Acquire · label · validate", "data"),
        Group("b", 20, 410, 1760, 150, "Leakage-safe preprocessing (fit on train engines only)", "data", label_right=True),
        Group("c", 20, 600, 1760, 170, "Outputs", "database"),
    ]
    xs = [50, 300, 550, 800, 1050, 1300, 1550]
    y = 165
    for (nid, t, sub, ic, cat), x in zip([
        ("files", "C-MAPSS files", "train / test / RUL × FD001–4\n12 text files", "file", "data"),
        ("dl_", "Download & verify", "mirror fallback · SHA-256\nidempotent cache", "cloud", "data"),
        ("parse", "Parse", "26 columns · int32 ids\nwhitespace-separated", "table", "data"),
        ("label", "Label", "train: RUL = last − t\ntest: RUL = cut + last − t", "tag", "data"),
        ("valid", "Pandera validation", "types · physical ranges\nduplicates · continuity", "check", "data"),
        ("parq", "Interim Parquet", "265,256 rows · 1,416 engines\n0 missing · 0 duplicates", "layers", "data"),
        ("sql", "SQL load", "sensor_readings table\nPostgreSQL / SQLite", "db", "database")], xs, strict=True):
        d.nodes.append(Node(nid, x, y, t, sub, cat, ic, w=220, h=72))
    d.nodes += [
        Node("bad1", 300, 285, "Reject file", "checksum mismatch → next mirror\n→ clear error", "monitoring", "bell",
             w=220, h=66),
        Node("bad2", 1050, 285, "Reject batch", "lazy SchemaErrors report\nnon-zero exit", "monitoring", "bell",
             w=220, h=66),
    ]
    y = 455
    for (nid, t, sub, ic), x in zip([
        ("split", "Engine-grouped split", "stratified by subset\n160 / 40 engines + NASA test", "split"),
        ("regime", "Operating regimes", "K-Means on op1–op3\n1 (base) · 6 (retrain)", "gear"),
        ("select", "Sensor selection", "within-regime CV > 1e-6\n16 of 21 sensors kept", "filter"),
        ("scale", "Standardise", "per-regime mean / std\nz-scores", "sliders"),
        ("clip", "Outliers", "winsorise at train\n0.1 / 99.9 % quantiles", "shield"),
        ("imp", "Missing values", "NaN → regime mean\ncounts logged", "check"),
        ("win", "Windowing", "30-cycle sliding windows\nleft-pad short histories", "wave")], xs, strict=True):
        d.nodes.append(Node(nid, x, y, t, sub, "data", ic, w=220, h=72))
    d.nodes += [
        Node("seq", 300, 655, "Sequence tensors", "train/val/test_seq.npy\n(N, 30, 16)", "database", "layers", w=240,
             h=72),
        Node("tab", 800, 655, "Tabular features", "*_tab.parquet · 103 cols\nafter correlation filter",
             "database", "table", w=240, h=72),
        Node("pipe", 1300, 655, "feature_pipeline.joblib", "same object used by the API\n(no train/serve skew)",
             "database", "cube", w=260, h=72),
    ]
    chain = ["files", "dl_", "parse", "label", "valid", "parq", "sql"]
    d.edges += [Edge(a, b) for a, b in zip(chain, chain[1:], strict=False)]
    d.edges += [Edge("dl_", "bad1", "fail", "b", "t", dashed=True, color="#d9480f"),
                Edge("valid", "bad2", "fail", "b", "t", dashed=True, color="#d9480f")]
    chain2 = ["split", "regime", "select", "scale", "clip", "imp", "win"]
    d.edges += [Edge("parq", "split", "base subsets", "b:0.8", "t", via=[(1476, 392), (160, 392)], label_pos=0.85)]
    d.edges += [Edge(a, b) for a, b in zip(chain2, chain2[1:], strict=False)]
    d.edges += [
        Edge("win", "seq", "", "b", "t", via=[(1660, 585), (420, 585)]),
        Edge("win", "tab", "", "b", "t", via=[(1660, 585), (920, 585)]),
        Edge("win", "pipe", "save fitted", "b", "t", via=[(1660, 585), (1430, 585)], label_pos=0.6),
    ]
    return d


# ------------------------------------------------------------------ 4
def training_evaluation() -> Diagram:
    d = Diagram("04_training_evaluation", "Model Training & Evaluation Workflow",
                "src/training/train.py — every model gets the same splits, threshold rule and metrics; runs land in MLflow",
                height=820)
    d.groups += [
        Group("in", 20, 120, 270, 470, "Inputs", "data"),
        Group("dev", 320, 120, 790, 470, "Model development", "ml"),
        Group("ev", 1140, 120, 640, 470, "Evaluation & selection", "mlops"),
        Group("out", 20, 630, 1760, 150, "Outputs", "database"),
    ]
    d.nodes += [
        Node("splits", 40, 165, "Processed splits", "36,413 train · 8,938 val\n29,692 test windows", "data",
             "layers", w=230, h=72),
        Node("cfg", 40, 300, "config.yaml", "seeds · budgets · costs\nvalidated by Pydantic", "data", "file", w=230,
             h=72),
        Node("dev_", 40, 435, "Device", "CUDA if available\nelse CPU (FORCE_CPU)", "dl", "bolt", w=230, h=72),
        Node("base", 340, 165, "Baselines", "prior · engine age\nlogistic regression", "ml", "chart", w=230, h=72),
        Node("cls", 600, 165, "Classical ML", "Random Forest · sklearn GB\nXGBoost (early stop)", "ml", "tree",
             w=230, h=72),
        Node("deep", 860, 165, "Deep nets", "LSTM + attention\nTemporal CNN", "dl", "nn", w=230, h=72),
        Node("samp", 340, 320, "TPE sampler", "Optuna proposes params", "ml", "sliders", w=230, h=66),
        Node("fit", 600, 320, "Fit trial", "early stopping on val", "ml", "gear", w=230, h=66),
        Node("score", 860, 320, "Score trial", "validation PR-AUC", "ml", "chart", w=230, h=66),
        Node("final", 600, 475, "Refit best", "LightGBM · LSTM (30 epochs)\nTCN · ensemble", "ml", "trophy", w=230,
             h=72),
        Node("thr", 1160, 165, "Threshold (val)", "min expected cost\nFN 10 : FP 1", "mlops", "sliders", w=290, h=72),
        Node("cyc", 1160, 270, "Cycle metrics (test)", "PR-AUC · ROC-AUC · F1 · Brier", "mlops", "chart", w=290),
        Node("eng", 1160, 375, "Engine metrics", "detection · lead time · false alarms", "mlops", "pulse", w=290),
        Node("ci", 1160, 480, "Bootstrap CI", "200 engine resamples", "mlops", "split", w=290),
        Node("champ", 1480, 165, "Champion", "best val PR-AUC; within 0.002\n→ simplest model", "mlops", "trophy",
             w=280, h=72),
        Node("shap", 1480, 270, "Explainability", "TreeSHAP · linear SHAP", "mlops", "search", w=280),
        Node("rul", 1480, 375, "RUL regressor", "LightGBM · RMSE / PHM08", "ml", "clock", w=280),
        Node("mlf", 1480, 480, "MLflow", "params · metrics · curves\nregistry v1 → alias champion", "mlops", "beaker",
             w=280, h=72),
        Node("models", 340, 675, "artifacts/models", "joblib · .pt · manifest.json", "database", "cube", w=260),
        Node("metrics", 760, 675, "artifacts/metrics", "comparison · curves · SHAP\ntest predictions", "database",
             "table", w=260, h=72),
        Node("figs", 1175, 675, "reports/figures", "confusion · ROC/PR · learning\nSHAP · lead time", "database",
             "chart", w=260, h=72),
        Node("ref", 1490, 675, "Monitoring reference", "operational snapshot of\nvalidation engines", "monitoring",
             "pulse", w=260, h=72),
    ]
    d.edges += [
        Edge("splits", "base"), Edge("base", "cls"), Edge("cls", "deep"),
        Edge("cfg", "samp", "budgets", "r", "l", via=[(305, 336), (305, 353)]),
        Edge("cls", "fit", "LightGBM", "b", "t"), Edge("deep", "fit", "LSTM", "b", "t:0.8", via=[(975, 280), (784, 280)]),
        Edge("samp", "fit"), Edge("fit", "score"),
        Edge("score", "samp", "next trial", "b:0.3", "b", via=[(929, 420), (455, 420)], label_pos=0.5),
        Edge("score", "final", "best params", "b:0.8", "r:0.3", via=[(1044, 497)]),
        Edge("final", "thr", "val / test scores", "r:0.75", "l", via=[(1120, 529), (1120, 201)], label_pos=0.6),
        Edge("thr", "cyc", "", "b", "t"), Edge("cyc", "eng", "", "b", "t"), Edge("eng", "ci", "", "b", "t"),
        Edge("thr", "champ"), Edge("champ", "shap", "", "b", "t"), Edge("shap", "rul", "", "b", "t"),
        Edge("rul", "mlf", "", "b", "t"),
        Edge("final", "models", "persist", "b", "t", via=[(715, 610), (470, 610)]),
        Edge("ci", "metrics", "", "b", "t", via=[(1305, 600), (890, 600)]),
        Edge("ci", "figs", "", "b", "t"),
        Edge("mlf", "ref", "", "b", "t"),
        Edge("dev_", "final", "", "r", "l", via=[(560, 471), (560, 511)], dashed=True),
    ]
    return d


# ------------------------------------------------------------------ 5
def mlops_cicd() -> Diagram:
    d = Diagram("05_mlops_cicd", "MLOps & CI/CD Architecture",
                "GitHub Actions gates every change; DVC makes the pipeline reproducible; MLflow versions every model",
                height=840)
    d.groups += [
        Group("dev", 20, 120, 270, 640, "Source", "external"),
        Group("ci", 320, 120, 700, 300, "CI · ci.yml (push / pull request)", "mlops"),
        Group("sch", 320, 450, 700, 310, "Scheduled · retrain.yml (weekly cron)", "monitoring"),
        Group("dvc", 1050, 120, 730, 300, "DVC pipeline · dvc.yaml", "data"),
        Group("rel", 1050, 450, 730, 310, "Tracking & release", "backend", label_right=True),
    ]
    d.nodes += [
        Node("devr", 40, 170, "Developer", "VS Code · Windows CMD", "external", "user", w=230),
        Node("repo", 40, 330, "GitHub repository", "main · pull requests", "external", "branch", w=230),
        Node("cron", 40, 520, "Cron trigger", "Mondays 03:17 UTC\n+ manual dispatch", "monitoring", "clock", w=230,
             h=72),
        Node("lint", 340, 170, "Lint", "ruff", "mlops", "check", w=200, h=72),
        Node("test", 570, 170, "Unit + integration", "pytest · py3.11 / 3.12\nsynthetic fleet", "mlops", "beaker",
             w=210, h=72),
        Node("smoke", 340, 320, "Pipeline smoke", "real data · quick train\nAPI tests", "mlops", "bolt", w=200, h=72),
        Node("build", 570, 320, "Docker build", "api + frontend targets\nBuildx cache", "mlops", "container",
             w=210, h=72),
        Node("art", 810, 245, "CI artifacts", "metrics JSON", "mlops", "file", w=190),
        Node("repro", 340, 520, "dvc repro monitor", "rebuild data → models\n→ drift report", "monitoring",
             "layers", w=200, h=72),
        Node("decide", 570, 520, "Retrain?", "monitoring_decision.json", "monitoring", "split", w=210),
        Node("retr", 570, 660, "dvc repro retrain", "challenger + gate", "monitoring", "refresh", w=210),
        Node("gate", 810, 660, "Gate report", "uploaded for review", "monitoring", "file", w=190),
        Node("s1", 1070, 170, "download", "", "data", "cloud", w=200, h=56),
        Node("s2", 1310, 170, "ingest", "", "data", "check", w=200, h=56),
        Node("s3", 1550, 170, "features", "", "data", "filter", w=200, h=56),
        Node("s4", 1550, 320, "train", "", "ml", "tree", w=200, h=56),
        Node("s5", 1310, 320, "monitor", "", "monitoring", "pulse", w=200, h=56),
        Node("s6", 1070, 320, "retrain", "", "monitoring", "refresh", w=200, h=56),
        Node("mlf", 1070, 500, "MLflow tracking", "runs · params · curves", "mlops", "beaker", w=210),
        Node("reg", 1310, 500, "Model registry", "v1 alias champion\nchallenger versions", "mlops", "tag", w=210,
             h=72),
        Node("bun", 1550, 500, "artifacts/models", "manifest · versioned", "backend", "cube", w=210),
        Node("comp", 1310, 660, "Docker Compose", "api · ui · postgres", "backend", "container", w=210),
        Node("prom", 1550, 660, "Promote", "--promote · /model/reload", "backend", "refresh", w=210),
    ]
    d.edges += [
        Edge("devr", "repo", "git push / PR", "b", "t"),
        Edge("repo", "lint", "on push", "r", "l", via=[(305, 363), (305, 203)]),
        Edge("lint", "test"), Edge("test", "smoke", "needs", "b:0.3", "t", via=[(633, 280), (440, 280)]),
        Edge("test", "build", "", "b:0.7", "t"),
        Edge("test", "art", "", "r", "t"),
        Edge("cron", "repro", "", "r", "l", via=[(305, 556)]),
        Edge("repro", "decide"), Edge("decide", "retr", "alert", "b", "t"), Edge("retr", "gate"),
        Edge("s1", "s2"), Edge("s2", "s3"), Edge("s3", "s4", "", "b", "t"), Edge("s4", "s5", "", "l", "r"),
        Edge("s5", "s6", "", "l", "r"),
        Edge("s4", "mlf", "log runs", "b:0.3", "t", via=[(1610, 440), (1175, 440)], label_pos=0.3),
        Edge("mlf", "reg", "register"), Edge("reg", "bun", "export"),
        Edge("reg", "comp", "serve champion", "b", "t"), Edge("bun", "prom", "", "b", "t"),
        Edge("prom", "comp", "hot reload", "l", "r"),
        Edge("gate", "prom", "human approval", "b", "b", via=[(905, 790), (1655, 790)], dashed=True),
        Edge("build", "comp", "images", "r", "l", via=[(1030, 356), (1030, 693)], dashed=True, label_pos=0.5),
    ]
    return d


# ------------------------------------------------------------------ 6
def deployment() -> Diagram:
    d = Diagram("06_deployment", "Model Deployment Architecture",
                "docker compose up --build — health-gated start-up order, read-only model mounts, secrets from .env",
                height=1000)
    d.groups += [
        Group("cl", 20, 120, 270, 690, "Clients", "external"),
        Group("host", 320, 120, 1460, 690, "Docker host · compose project “turbosentinel”", "backend", dashed=True),
        Group("vol", 1150, 170, 610, 620, "Bind mounts & volumes", "database"),
        Group("bld", 20, 840, 1760, 130, "Build & configuration", "mlops"),
    ]
    d.nodes += [
        Node("browser", 40, 200, "Browser", "maintenance planners", "external", "browser", w=230),
        Node("client", 40, 430, "API clients", "curl · MRO systems", "external", "api", w=230),
        Node("devr", 40, 650, "Developer", "VS Code / CMD", "external", "user", w=230),
        Node("fe", 350, 200, "frontend", "Streamlit · healthcheck\n/_stcore/health", "frontend", "browser",
             w=240, h=72, badge=":8501"),
        Node("api", 350, 430, "api", "uvicorn · 2 workers\nhealthcheck /health", "backend", "api", w=240, h=72,
             badge=":8000"),
        Node("compose", 350, 650, "docker-compose.yml", "depends_on: healthy /\ncompleted_successfully", "mlops",
             "layers", w=240, h=72),
        Node("boot", 760, 200, "bootstrap (one-shot)", "loads readings +\ndrift history → exits", "database",
             "refresh", w=240, h=72),
        Node("pg", 760, 430, "postgres:16-alpine", "pg_isready healthcheck\ninternal :5432", "database", "db",
             w=240, h=72),
        Node("mlf", 760, 650, "mlflow (profile mlops)", "tracking UI", "mlops", "beaker", w=240, h=72,
             badge=":5000"),
        Node("v_art", 1180, 215, "./artifacts", "models + metrics (ro)", "database", "cube", w=260),
        Node("v_int", 1180, 335, "./data/interim", "labelled telemetry (ro)", "database", "table", w=260),
        Node("v_mon", 1180, 455, "./data/monitoring", "drift reference (ro)", "database", "pulse", w=260),
        Node("v_pg", 1180, 575, "pgdata", "named volume", "database", "db", w=260),
        Node("v_ml", 1180, 695, "./mlflow.db · ./mlruns", "experiments + registry", "database", "beaker", w=260),
        Node("net", 1480, 335, "Bridge network", "service DNS: api, postgres", "backend", "branch", w=260),
        Node("sec", 1480, 455, "Non-root user", "uid 1000 · slim base", "backend", "shield", w=260),
        Node("env", 350, 880, ".env", "JWT secret · API creds\nnever baked into images", "mlops", "key", w=240,
             h=72),
        Node("req", 650, 880, "requirements-serve.txt", "pinned runtime deps", "mlops", "file", w=240, h=72),
        Node("dfile", 950, 880, "Dockerfile", "targets: api · frontend · mlflow\nCPU PyTorch wheel", "mlops",
             "container", w=260, h=72),
        Node("ci", 1270, 880, "GitHub Actions", "builds both images on\nevery push", "mlops", "branch", w=240, h=72),
    ]
    d.edges += [
        Edge("browser", "fe", "HTTP :8501"), Edge("client", "api", ":8000 · Bearer JWT"),
        Edge("devr", "compose", "up --build"),
        Edge("fe", "api", "REST · API_URL", "b", "t"), Edge("api", "pg", "SQLAlchemy"),
        Edge("boot", "pg", "load", "b", "t"), Edge("compose", "api", "orchestrates", "t", "b", dashed=True),
        Edge("compose", "mlf", "--profile mlops", "r", "l", dashed=True),
        Edge("fe", "v_art", "ro mounts", "t", "l", via=[(470, 160), (1110, 160), (1110, 248)], label_pos=0.6),
        Edge("boot", "v_int", "reads", "r", "l"), Edge("pg", "v_pg", "", "r", "l"),
        Edge("api", "v_mon", "reference", "r:0.85", "l", via=[(680, 491), (680, 560), (1100, 560), (1100, 488)],
             label_pos=0.5),
        Edge("mlf", "v_ml", "", "r", "l"),
        Edge("env", "compose", "env_file", "t", "b"),
        Edge("req", "dfile", "pip install"), Edge("ci", "dfile", "buildx", "l", "r"),
        Edge("dfile", "compose", "build", "t", "b:0.8", via=[(1080, 845), (542, 845)], label_pos=0.3),
        Edge("net", "sec", "", "b", "t", dashed=True),
    ]
    return d


# ------------------------------------------------------------------ 7
def monitoring() -> Diagram:
    d = Diagram("07_monitoring_drift", "Monitoring & Data Drift Detection Workflow",
                "Online prediction monitoring on every request; weekly batch drift + realised performance; "
                "alert-driven retraining", height=900)
    d.groups += [
        Group("on", 20, 120, 1520, 140, "Online · every prediction", "backend"),
        Group("bt", 20, 300, 1520, 300, "Batch · weekly job (src.monitoring.simulate)", "monitoring"),
        Group("rt", 20, 640, 1520, 220, "Retraining · on alert (src.training.retrain)", "mlops"),
        Group("res", 1570, 120, 210, 740, "Measured", "external"),
    ]
    d.nodes += [
        Node("req", 40, 165, "POST /predict", "engine history", "backend", "api", w=260),
        Node("svc", 340, 165, "ModelService", "validate · score · explain", "backend", "bolt", w=260),
        Node("log", 640, 165, "predictions table", "probability · band · latency\nfeature snapshot", "database",
             "db", w=260, h=72),
        Node("live", 940, 165, "Live prediction PSI", "last 500 vs reference\nGET /monitoring/predictions",
             "monitoring", "pulse", w=260, h=72),
        Node("dash", 1240, 165, "Dashboard", "live panel · history page", "frontend", "browser", w=260),
        Node("batch", 40, 360, "New batch", "a week of engines", "data", "layers", w=260),
        Node("feat", 340, 360, "Same feature pipeline", "as served model", "data", "filter", w=260),
        Node("ref", 340, 500, "Reference", "operational snapshot of\nvalidation engines", "data", "table", w=260,
             h=72),
        Node("score", 640, 360, "Champion scores", "probabilities", "backend", "bolt", w=260),
        Node("fdrift", 940, 340, "Feature drift", "Evidently (PSI) + KS\ntop-20 SHAP features", "monitoring",
             "chart", w=260, h=72),
        Node("pdrift", 940, 430, "Prediction drift", "PSI of score distribution", "monitoring", "pulse", w=260),
        Node("perf", 940, 515, "Realised performance", "PR-AUC · recall once\nRUL is known", "monitoring", "check",
             w=260, h=66),
        Node("status", 1240, 360, "Status rules", "alert: ≥30 % features PSI>0.25\nor prediction PSI ≥ 0.25",
             "monitoring", "bell", w=260, h=72),
        Node("store", 1240, 500, "drift_runs + HTML", "SQL table · Evidently reports", "database", "db", w=260,
             h=72),
        Node("rg", 40, 700, "Regime-aware pipeline", "K-Means · 6 regimes\nsensor set pinned", "data", "gear",
             w=260, h=72),
        Node("gbm", 340, 680, "LightGBM retrain", "champion's Optuna params", "ml", "tree", w=260),
        Node("tl", 340, 770, "LSTM transfer vs scratch", "fine-tune lr 3e-4 · 10 epochs", "dl", "nn", w=260),
        Node("gate", 640, 720, "Champion / challenger gate", "validation, both domains\n+ parsimony",
             "mlops", "split", w=280, h=72),
        Node("prom", 1000, 680, "Promote", "--promote · /model/reload", "mlops", "refresh", w=240),
        Node("keep", 1000, 775, "Keep champion", "gate failed or not approved", "mlops", "shield", w=240),
        Node("m1", 1585, 170, "Weeks 1–3", "FD001 / FD003\nPR-AUC 0.94–0.97\nstatus warning",
             "external", "check", w=180, h=100),
        Node("m2", 1585, 330, "Weeks 4–5", "6-regime engines\n75–85 % drifted\nPR-AUC 0.05–0.08",
             "external", "bell", w=180, h=100),
        Node("m3", 1585, 500, "Retrained", "shift-test PR-AUC\n0.058 → 0.91\nLightGBM",
             "external", "trophy", w=180, h=100),
    ]
    d.edges += [
        Edge("req", "svc"), Edge("svc", "log", "log"), Edge("log", "live"), Edge("live", "dash"),
        Edge("batch", "feat"), Edge("feat", "score"),
        Edge("score", "fdrift", "", "r", "l"), Edge("score", "pdrift", "", "r", "l"),
        Edge("score", "perf", "", "r", "l"),
        Edge("ref", "fdrift", "compare", "r", "l:0.8", via=[(890, 536), (890, 397)], label_pos=0.15),
        Edge("fdrift", "status", "", "r", "l"), Edge("pdrift", "status", "", "r", "l:0.8"),
        Edge("perf", "status", "", "r", "l:0.8", via=[(1210, 548), (1210, 418)]),
        Edge("status", "store", "", "b", "t"),
        Edge("store", "dash", "", "r", "b", via=[(1520, 536), (1520, 280), (1370, 280)]),
        Edge("status", "rg", "alert → retrain", "b:0.15", "t", via=[(1279, 470), (1220, 470), (1220, 620),
                                                                     (170, 620)], color="#d9480f", label_pos=0.6),
        Edge("rg", "gbm"), Edge("rg", "tl"), Edge("gbm", "gate", "", "r", "l:0.3"), Edge("tl", "gate", "", "r", "l:0.8"),
        Edge("gate", "prom", "pass", "r", "l"), Edge("gate", "keep", "fail", "r", "l:0.5", via=[(960, 756), (960, 808)]),
        Edge("prom", "svc", "new version · hot reload", "r", "t", via=[(1555, 713), (1555, 108), (470, 108)], dashed=True, label_pos=0.5),
    ]
    return d


# ------------------------------------------------------------------ 8
def api_frontend() -> Diagram:
    d = Diagram("08_api_frontend", "API & Frontend Communication Architecture",
                "Numbered path of one risk assessment; read paths for history, monitoring and health",
                height=900)
    d.groups += [
        Group("u", 20, 120, 250, 740, "User", "external"),
        Group("fe", 300, 120, 400, 740, "Streamlit · frontend/views", "frontend"),
        Group("api", 800, 120, 420, 740, "FastAPI · /api/v1", "backend"),
        Group("sv", 1320, 120, 460, 740, "Services & storage", "database"),
    ]
    d.nodes += [
        Node("user", 40, 180, "Planner", "browser", "external", "user", w=210),
        Node("pp", 320, 180, "Engine Risk Assessment", "engine · cycle · model", "frontend", "browser", w=340),
        Node("hp", 320, 480, "Prediction History", "filters · CSV export", "frontend", "table", w=340),
        Node("dp", 320, 610, "Drift Monitoring", "timeline · PSI · retraining", "frontend", "pulse", w=340),
        Node("sp", 320, 740, "Analytics · System Health", "fleet · models · SHAP · lineage", "frontend", "chart",
             w=340),
        Node("auth", 820, 180, "POST /auth/token", "OAuth2 form → JWT (HS256)", "backend", "key", w=380),
        Node("pred", 820, 330, "POST /predict", "Bearer JWT · Pydantic: ranges,\nincreasing cycles · 422 on error",
             "backend", "api", w=380, h=72),
        Node("hist", 820, 480, "GET /predictions", "recent prediction log", "backend", "api", w=380),
        Node("mon", 820, 610, "GET /monitoring/drift · /predictions", "batch runs · live PSI", "backend", "api",
             w=380),
        Node("hl", 820, 740, "GET /health · /model/info", "liveness · DB · model version", "backend", "api", w=380),
        Node("sec", 1340, 180, "Security", "bcrypt · constant-time compare\nPyJWT expiry", "backend", "shield",
             w=420, h=72),
        Node("ms", 1340, 330, "ModelService → TurboPredictor", "feature pipeline · model · SHAP · RUL",
             "backend", "bolt", w=420, h=72),
        Node("db", 1340, 480, "predictions · drift_runs", "PostgreSQL / SQLite", "database", "db", w=420),
        Node("msv", 1340, 610, "Monitoring service", "PSI vs reference distribution", "monitoring", "pulse", w=420),
        Node("files", 1340, 740, "Read-only artifacts", "metrics JSON · Parquet · figures", "database", "file",
             w=420),
    ]
    d.edges += [
        Edge("user", "pp", "select engine", step="1"),
        Edge("pp", "auth", "credentials", "r:0.3", "l:0.3", step="2"),
        Edge("auth", "sec", "verify", "r", "l:0.458"),
        Edge("auth", "pp", "JWT", "l:0.75", "r:0.75", dashed=True, step="3"),
        Edge("pp", "pred", "readings + Bearer", "b:0.8", "l:0.3", via=[(592, 352)], step="4"),
        Edge("pred", "ms", "validated frame", "r:0.3", "l:0.3", step="5"),
        Edge("ms", "db", "log", "b", "t", step="6"),
        Edge("pred", "pp", "probability · band · RUL · SHAP", "l:0.75", "b:0.4", via=[(456, 384)], dashed=True,
             step="7", label_pos=0.45),
        Edge("hp", "hist"), Edge("hist", "db"),
        Edge("dp", "mon"), Edge("mon", "msv"), Edge("msv", "db", "", "t", "b"),
        Edge("sp", "hl"), Edge("hl", "files", "manifest"),
        Edge("sp", "files", "direct file reads", "b", "b", via=[(490, 835), (1550, 835)], dashed=True),
    ]
    return d


DIAGRAMS = [system_architecture, ml_dl_pipeline, data_ingestion, training_evaluation, mlops_cicd, deployment,
            monitoring, api_frontend]


def main() -> None:
    names = sys.argv[1:]
    for fn in DIAGRAMS:
        d = fn()
        if names and d.name not in names:
            continue
        render_matplotlib(d, OUT / f"{d.name}.png", OUT / "source" / f"{d.name}.svg")
        render_drawio(d, OUT / "source" / f"{d.name}.drawio")
        print("rendered", d.name)


if __name__ == "__main__":
    main()
