"""TurboSentinel dashboard entry point.

Run:  streamlit run frontend/app.py
"""
import streamlit as st

st.set_page_config(page_title="TurboSentinel", page_icon="✈️", layout="wide", initial_sidebar_state="expanded")

pages = {
    "Operations": [
        st.Page("views/home.py", title="Fleet Command Center", icon="🛫", default=True),
        st.Page("views/predict.py", title="Engine Risk Assessment", icon="🎯"),
        st.Page("views/history.py", title="Prediction History", icon="🗂️"),
    ],
    "Analytics": [
        st.Page("views/overview.py", title="Project Overview", icon="📘"),
        st.Page("views/dataset.py", title="Dataset Analytics", icon="📊"),
        st.Page("views/models.py", title="Model Comparison", icon="🏁"),
        st.Page("views/performance.py", title="Model Performance", icon="📈"),
        st.Page("views/explain.py", title="Explainability", icon="🔍"),
    ],
    "MLOps": [
        st.Page("views/drift.py", title="Drift Monitoring", icon="🛰️"),
        st.Page("views/system.py", title="System Health", icon="🩺"),
    ],
}
st.sidebar.markdown("### ✈️ TurboSentinel\nPredictive maintenance intelligence")
nav = st.navigation(pages)
nav.run()
