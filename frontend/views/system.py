"""System health: API, database, model bundle, registry, environment."""
import platform
import sqlite3

import pandas as pd
import streamlit as st
from common import API_URL, ROOT, api_get, api_health, badge, kpi, load_json, page_setup, section

page_setup("System Health", "Service status, model lineage and runtime environment")
h = api_health()
info = api_get("/model/info") if h else None
manifest = load_json("manifest.json") or {}

c = st.columns(4)
kpi(c[0], "API", (h or {}).get("status", "offline").upper(), API_URL)
kpi(c[1], "Database", (h or {}).get("database", "—"), "predictions + drift runs")
kpi(c[2], "Model", f"v{(h or {}).get('model_version', '—')}", f"champion: {(h or {}).get('champion', '—')}")
kpi(c[3], "API uptime", f"{(h or {}).get('uptime_seconds', 0) / 60:.1f} min", "since last start")

l, r = st.columns(2)
with l:
    section("Health endpoint response")
    st.json(h or {"status": "unreachable"})
    section("Served model")
    if info:
        st.json(info, expanded=False)
with r:
    section("Model lineage")
    st.markdown(f"""
- **Trained at:** {manifest.get('trained_at', '—')}
- **Training domain:** {', '.join(manifest.get('training_domain', []))}
- **Data SHA-256:** `{manifest.get('data_sha256', '')[:24]}…`
- **MLflow registered version:** {manifest.get('mlflow_registered_version', '—')} (alias `champion`)
- **Window / horizon:** {manifest.get('window')} / {manifest.get('horizon_cycles')} cycles
""")
    db = ROOT / "mlflow.db"
    if db.exists():
        section("MLflow model registry")
        with sqlite3.connect(db) as con:
            mv = pd.read_sql("SELECT name, version, current_stage, status, creation_time FROM model_versions "
                             "ORDER BY creation_time DESC", con)
            al = pd.read_sql("SELECT name, alias, version FROM registered_model_aliases", con)
            runs = pd.read_sql("SELECT COUNT(*) AS runs FROM runs WHERE lifecycle_stage='active'", con)
        mv["creation_time"] = pd.to_datetime(mv["creation_time"], unit="ms")
        st.dataframe(mv, hide_index=True, use_container_width=True)
        st.markdown(" ".join(badge(f"{a.alias} → v{a.version}", "#1f6feb") for a in al.itertuples()) +
                    f" &nbsp; {int(runs['runs'][0])} tracked runs", unsafe_allow_html=True)

section("Runtime")
import torch  # noqa: E402

st.markdown(f"""
| Component | Value |
|---|---|
| Python | {platform.python_version()} |
| Platform | {platform.platform()} |
| PyTorch | {torch.__version__} · CUDA available: {torch.cuda.is_available()} |
| Streamlit | {st.__version__} |
""")
st.markdown('<div class="note">Endpoints: <code>/health</code> · <code>/docs</code> (Swagger) · '
            '<code>/api/v1/predict</code> · <code>/api/v1/monitoring/drift</code>. MLflow UI: '
            '<code>mlflow ui --backend-store-uri sqlite:///mlflow.db</code> → http://127.0.0.1:5000</div>',
            unsafe_allow_html=True)
