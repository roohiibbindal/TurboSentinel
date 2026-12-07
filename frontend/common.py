"""Shared helpers for the Streamlit dashboard: theme, API client, cached data access."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import requests
import streamlit as st

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
METRICS = ROOT / "artifacts" / "metrics"
FIGURES = ROOT / "reports" / "figures"

# ------------------------------------------------------------------ theme
NAVY, BLUE, TEAL, AMBER, RED, GREY = "#0b2545", "#1f6feb", "#13a89e", "#e3a008", "#d1495b", "#6b7785"
FAMILY_COLORS = {"baseline": "#9aa5b1", "ml": BLUE, "dl": TEAL, "ensemble": "#7c5cbf"}
BAND_COLORS = {"low": TEAL, "elevated": AMBER, "high": "#f26b38", "critical": RED}
STATUS_COLORS = {"ok": TEAL, "warning": AMBER, "alert": RED}

pio.templates["turbo"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1c2833"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[BLUE, TEAL, AMBER, RED, "#7c5cbf", NAVY, GREY],
    xaxis=dict(gridcolor="#e8ecf1", zerolinecolor="#d5dbe3"),
    yaxis=dict(gridcolor="#e8ecf1", zerolinecolor="#d5dbe3"),
    margin=dict(l=10, r=10, t=48, b=10), legend=dict(bgcolor="rgba(0,0,0,0)"),
    title=dict(font=dict(size=15, color=NAVY)),
))
pio.templates.default = "plotly_white+turbo"

CSS = """
<style>
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px; }
[data-testid="stSidebar"] { background: #0b2545; }
[data-testid="stSidebar"] * { color: #e6edf5 !important; }
.ts-header { display:flex; align-items:center; justify-content:space-between;
  background: linear-gradient(100deg, #0b2545 0%, #13315c 60%, #1f6feb 140%);
  color:#fff; padding:18px 24px; border-radius:14px; margin-bottom:18px; }
.ts-header h1 { font-size:1.55rem; margin:0; color:#fff; font-weight:650; letter-spacing:.2px; }
.ts-header p { margin:4px 0 0 0; color:#c9d6e8; font-size:.92rem; }
.ts-chip { display:inline-block; padding:3px 10px; border-radius:999px; font-size:.78rem; font-weight:600;
  margin-left:6px; border:1px solid rgba(255,255,255,.35); color:#fff; }
.kpi { background:#fff; border:1px solid #e3e8ef; border-radius:12px; padding:14px 16px;
  box-shadow:0 1px 2px rgba(16,24,40,.04); height:100%; }
.kpi .label { color:#6b7785; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; font-weight:600; }
.kpi .value { color:#0b2545; font-size:1.65rem; font-weight:700; margin-top:2px; }
.kpi .sub { color:#6b7785; font-size:.8rem; margin-top:2px; }
.section { color:#0b2545; font-weight:650; font-size:1.05rem; margin:12px 0 6px 0;
  border-left:4px solid #1f6feb; padding-left:10px; }
.note { background:#f5f8fc; border:1px solid #e3e8ef; border-radius:10px; padding:10px 14px;
  color:#3d4b5c; font-size:.88rem; }
.badge { display:inline-block; padding:2px 10px; border-radius:999px; font-weight:600; font-size:.8rem; color:#fff; }
</style>
"""


def page_setup(title: str, subtitle: str, icon: str = "✈️") -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    status = api_health()
    if status and status.get("status") == "ok":
        chip = f'<span class="ts-chip" style="background:#13a89e">API online · v{status.get("model_version")}</span>'
    elif status:
        chip = '<span class="ts-chip" style="background:#e3a008">API degraded</span>'
    else:
        chip = '<span class="ts-chip" style="background:#d1495b">API offline</span>'
    st.markdown(
        f'<div class="ts-header"><div><h1>{icon} {title}</h1><p>{subtitle}</p></div><div>{chip}</div></div>',
        unsafe_allow_html=True,
    )


def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="section">{title}</div>', unsafe_allow_html=True)


def badge(text: str, color: str) -> str:
    return f'<span class="badge" style="background:{color}">{text}</span>'


# ------------------------------------------------------------------ API
@st.cache_data(ttl=10, show_spinner=False)
def api_health() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.json()
    except requests.RequestException:
        return None


def api_get(path: str, **params):
    try:
        r = requests.get(f"{API_URL}/api/v1{path}", params=params, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as exc:
        st.warning(f"API call failed ({path}): {exc}")
        return None


def api_token() -> str | None:
    """Obtain (and cache in the session) a JWT using credentials from the environment."""
    if "token" in st.session_state:
        return st.session_state["token"]
    user, pw = os.getenv("API_USERNAME", "admin"), os.getenv("API_PASSWORD", "")
    if not pw:
        from dotenv import dotenv_values

        env = dotenv_values(ROOT / ".env")
        user, pw = env.get("API_USERNAME", user), env.get("API_PASSWORD", "")
    try:
        r = requests.post(f"{API_URL}/api/v1/auth/token", data={"username": user, "password": pw}, timeout=10)
        if r.ok:
            st.session_state["token"] = r.json()["access_token"]
            return st.session_state["token"]
    except requests.RequestException:
        pass
    return None


def api_post(path: str, payload: dict) -> tuple[dict | None, str | None]:
    token = api_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = requests.post(f"{API_URL}/api/v1{path}", json=payload, headers=headers, timeout=60)
    except requests.RequestException as exc:
        return None, str(exc)
    if r.status_code == 401:
        st.session_state.pop("token", None)
    if not r.ok:
        return None, f"{r.status_code}: {r.text[:400]}"
    return r.json(), None


# ------------------------------------------------------------------ artifacts
@st.cache_data(show_spinner=False)
def load_json(name: str):
    p = METRICS / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_parquet(path: str) -> pd.DataFrame | None:
    p = ROOT / path
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner="Loading telemetry…")
def readings() -> pd.DataFrame | None:
    return load_parquet("data/interim/cmapss_labelled.parquet")


def require(obj, what: str) -> None:
    if obj is None:
        st.error(f"{what} not found. Run the pipeline first (see README → Quick start).")
        st.stop()
