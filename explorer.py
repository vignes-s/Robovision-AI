"""Dashboard page: dataset explorer & export."""

from __future__ import annotations

import json

import streamlit as st

from dashboard.ui import hero, labelize, load_task_dataset
from config import EXPORT_DIR


def render() -> None:
    hero("Dataset Explorer", "Browse generated tasks, inspect image/question pairs, and export the dataset.")

    tasks = load_task_dataset()
    if not tasks:
        st.warning("No tasks found. Run `python scripts/run_pipeline.py` first.")
        return

    c1, c2 = st.columns(2)
    with c1:
        cats = sorted({t["category"] for t in tasks})
        chosen = st.multiselect("Category", cats, default=cats)
    with c2:
        challenges = sorted({t["challenge"] for t in tasks})
        chosen_ch = st.multiselect("Challenge", challenges, default=challenges)

    filtered = [t for t in tasks if t["category"] in chosen and t["challenge"] in chosen_ch]
    st.caption(f"{len(filtered)} tasks selected of {len(tasks)} total.")

    st.dataframe(
        [{"task_id": t["task_id"], "category": t["category"], "challenge": t["challenge"],
          "question_category": labelize(t["question_category"]),
          "question": t["question"], "answer": t["answer"],
          "validation": t["validation"]["status"]}
         for t in filtered],
        width='stretch', hide_index=True,
    )

    st.markdown("---")
    st.subheader("Export")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download tasks (JSON)",
            data=json.dumps(filtered, indent=2),
            file_name="tasks_filtered.json",
            mime="application/json",
        )
    with d2:
        import csv
        import io
        buffer = io.StringIO()
        if filtered:
            writer = csv.DictWriter(buffer, fieldnames=["task_id", "category", "challenge",
                                                        "question_category", "question", "answer"])
            writer.writeheader()
            for t in filtered:
                writer.writerow({k: t[k] for k in writer.fieldnames})
        st.download_button(
            "Download tasks (CSV)",
            data=buffer.getvalue(),
            file_name="tasks_filtered.csv",
            mime="text/csv",
        )

    results = EXPORT_DIR / "evaluation_results.csv"
    if results.exists():
        st.download_button(
            "Download evaluation results (CSV)",
            data=results.read_bytes(),
            file_name="evaluation_results.csv",
            mime="text/csv",
        )