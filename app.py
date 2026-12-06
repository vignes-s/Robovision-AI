"""RoboVision AI - Visual Task Factory dashboard.

Run with:
    streamlit run app.py

Uses a sidebar radio for navigation so it renders as a single reliable
Streamlit entry point.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from dashboard.ui import inject_theme, hero, metric_card, load_task_dataset, model_key_present
from config import IMAGE_CATEGORIES, PRIMARY_MODEL

st.set_page_config(page_title="RoboVision AI", page_icon="🤖", layout="wide")
inject_theme()

PAGES = {
    "Home": "dashboard.home",
    "Image Generation": "dashboard.generation",
    "Question Generation": "dashboard.questions",
    "Model Evaluation": "dashboard.evaluation",
    "Model Configuration": "dashboard.models",
    "Advanced Benchmark": "dashboard.benchmark",
    "Analytics": "dashboard.analytics",
    "Dataset Explorer": "dashboard.explorer",
}

with st.sidebar:
    st.markdown("### 🤖 RoboVision AI")
    st.caption("Visual Task Factory")
    choice = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.markdown("---")
    if model_key_present():
        st.markdown('<span class="chip">LIVE · OpenRouter key</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="chip">DEMO · no external model call</span>', unsafe_allow_html=True)
    st.caption(f"{PRIMARY_MODEL.provider} · `{PRIMARY_MODEL.model_id}`")

if choice == "Home":
    hero(
        "RoboVision AI · Visual Task Factory",
        "Synthetic industrial imagery → grounded visual questions → verifiable evaluation of multimodal models.",
    )
    tasks = load_task_dataset()
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Generated tasks", len(tasks), "validated question/task pairs")
    with col2:
        metric_card("Image categories", len(IMAGE_CATEGORIES), "robotic + industrial families")
    with col3:
        validated = sum(1 for t in tasks if t.get("validation", {}).get("status") == "pass")
        metric_card("Reference-verified", validated, "independent ground truth")
    with col4:
                metric_card("AI provider", PRIMARY_MODEL.provider, f"`{PRIMARY_MODEL.model_id}`")

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="card"><div class="metric-label">1 · Generate</div>'
            '<p>Deterministic procedural rendering builds synthetic industrial scenes with '
            'controlled challenges: missing components, simulated defects, occlusion and '
            'spatial rearrangement.</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="card"><div class="metric-label">2 · Ground</div>'
            '<p>Every object carries pixel coordinates, bounding boxes and component lists. '
            'Questions are validated against this graph and the instance mask — never against '
            'the model being tested.</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="card"><div class="metric-label">3 · Evaluate</div>'
            '<p>A selected vision-language model answers the questions. Answers are scored with '
            'deterministic count / yes-no / categorical matching and reported by category.</p></div>',
            unsafe_allow_html=True,
        )
    if not tasks:
        st.warning("No tasks found yet. Run `python scripts/run_pipeline.py` to generate the dataset.")
else:
    module = importlib.import_module(PAGES[choice])
    module.render()