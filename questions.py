"""Dashboard page: question generation & reference answers."""

from __future__ import annotations

import streamlit as st

from dashboard.ui import hero, labelize, load_task_dataset


def render() -> None:
    hero("Question Generation", "Browse reference questions, answers and independent validation status.")

    tasks = load_task_dataset()
    if not tasks:
        st.warning("No tasks found. Run `python scripts/run_pipeline.py` first.")
        return

    categories = sorted({t["category"] for t in tasks})
    chosen = st.multiselect("Filter by image category", categories, default=categories)
    qcats = sorted({t["question_category"] for t in tasks})
    chosen_q = st.multiselect("Filter by question category", qcats, default=qcats)

    filtered = [t for t in tasks if t["category"] in chosen and t["question_category"] in chosen_q]
    st.caption(f"{len(filtered)} tasks match the current filters.")

    for t in filtered[:60]:
        status = t["validation"]["status"]
        css = "pass" if status == "pass" else "fail"
        with st.expander(f"{t['scene_id']} · {t['question']}", expanded=False):
            cols = st.columns([2, 1])
            with cols[0]:
                st.write(f"**Question:** {t['question']}")
                st.write(f"**Reference answer:** `{t['answer']}`")
                st.write(f"**Question category:** {labelize(t['question_category'])}")
                st.write(f"**Validation method:** `{t['validation']['method']}`")
            with cols[1]:
                st.markdown(f'<span class="{css}">{status.upper()}</span>', unsafe_allow_html=True)
                st.caption(t["validation"].get("reason", ""))
                if t.get("image_path"):
                    import os
                    if os.path.exists(t["image_path"]):
                        st.image(t["image_path"], width='stretch')