"""Dashboard page: analytics over the latest evaluation results."""

from __future__ import annotations

import json

import streamlit as st

from dashboard.ui import hero, labelize
from config import EXPORT_DIR


def _load_results(mode_pref: str | None = None) -> dict | None:
    from modules.dataset_manager import latest_evaluation

    row = latest_evaluation(mode_pref)
    if row is None:
        return None
    return row


def render() -> None:
    hero("Analytics", "Accuracy by question category, challenge, and model response time.")

    live_row = _load_results("LIVE")
    demo_row = _load_results("DEMO")
    if live_row is None and demo_row is None:
        st.warning("No evaluation results found. Run `python scripts/run_pipeline.py --live` first.")
        return

    options = [name for name, row in (("LIVE", live_row), ("DEMO", demo_row)) if row is not None]
    pick = st.radio("Result set", options, horizontal=True,
                    help="LIVE = real external API calls. DEMO = no model call or response.")
    chosen = live_row if pick == "LIVE" else demo_row
    results = chosen["raw"]
    scores = results["scores"]

    if pick == "DEMO":
        st.info("DEMO mode makes no external model calls. This record contains no model responses "
                "and is not a performance result.")
        return

    failed_requests = scores.get("failed_requests", 0)
    if failed_requests:
        st.warning(f"{failed_requests} API requests failed and were excluded from accuracy.")

    st.markdown(f'<span class="chip">{chosen["mode"]}</span>', unsafe_allow_html=True)
    st.write("AI provider:", results.get("provider") or "unknown")
    st.write("Requested exact model ID:", results.get("model_id") or "unknown")
    used_ids = sorted({
        response.get("model_id")
        for response in results.get("responses", [])
        if response.get("model_id")
    })
    if used_ids:
        st.write("Provider-reported model ID(s):", ", ".join(used_ids))
    if results.get("evaluated_at"):
        st.caption(f"Evaluated at {results['evaluated_at']} · source `{chosen['name']}`")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tasks evaluated", scores["total"])
    c2.metric("Correct", scores["correct"])
    c3.metric("Accuracy", f"{scores['accuracy']}%")
    c4.metric("Avg latency", f"{scores.get('avg_latency_s', 0)}s")

    if scores["total"] == 0:
        st.error("No non-empty model response was received, so no accuracy can be reported.")
        if scores.get("empty_responses"):
            st.caption(f"Empty responses: {scores['empty_responses']}.")
        failures = [r for r in results.get("responses", []) if r.get("status") == "error"]
        for row in failures[:5]:
            st.caption(f"`{row['task_id']}` — {row['error']}")
        return

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.subheader("Accuracy by question category")
        rows = [
            {"category": labelize(k), "accuracy": round(v["correct"] / v["total"] * 100, 1),
             "correct": v["correct"], "total": v["total"]}
            for k, v in scores["per_category"].items()
        ]
        st.dataframe(rows, width='stretch', hide_index=True)

    with right:
        st.subheader("Accuracy by visual challenge")
        rows = [
            {"challenge": labelize(k), "accuracy": round(v["correct"] / v["total"] * 100, 1),
             "correct": v["correct"], "total": v["total"]}
            for k, v in scores["per_challenge"].items()
        ]
        st.dataframe(rows, width='stretch', hide_index=True)

    st.markdown("---")
    st.subheader("Error analysis")
    wrong = [d for d in scores["details"] if not d["correct"]]
    st.caption(f"{len(wrong)} incorrect out of {scores['total']}.")
    if wrong:
        st.dataframe(
            [{"category": labelize(d["question_category"]), "question": d["question"],
              "expected": d["expected"], "prediction": (d["prediction"] or "_(empty)_")[:120]}
             for d in wrong],
            width='stretch', hide_index=True,
        )

    st.markdown("---")
    st.subheader("Response time")
    latencies = [d["latency_s"] for d in scores["details"] if d.get("latency_s")]
    if latencies:
        st.bar_chart({"latency_s": latencies})