"""Dashboard page for running controlled LIVE visual benchmarks."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import COMPARISON_MODELS, PRIMARY_MODEL
from dashboard.ui import hero, record_model_api_status
from modules.api_status import openrouter_catalog
from modules.visual_benchmark import (
    BenchmarkConfigurationError,
    available_vision_models,
    export_benchmark_report,
    generate_benchmark_taskset,
    run_live_benchmark,
)


def _model_option(config) -> str:
    return f"{config.label} — {config.model_id}"


def _render_report(report: dict, report_paths: dict[str, Path]) -> None:
    st.markdown("#### LIVE benchmark results")
    summary_rows = []
    for model in report["models"]:
        summary = model["summary"]
        summary_rows.append({
            "Model": model["model_name"],
            "Provider": model["provider"],
            "Exact model ID": model["requested_model_id"],
            "Provider-returned model ID(s)": ", ".join(sorted({
                row["model_id_used"]
                for row in model["responses"]
                if row.get("model_id_used")
            })) or "none",
            "Tasks": summary["tasks_requested"],
            "Ambiguous questions excluded": summary["ambiguous_questions_excluded"],
            "Unverified tasks excluded": summary["unverified_tasks_excluded"],
            "Missing images excluded": summary["missing_images_excluded"],
            "Correct": summary["correct"],
            "Incorrect": summary["incorrect"],
            "Ambiguous/no determinate answer": summary["ambiguous"],
            "API failures": summary["api_failures"],
            "Accuracy %": summary["accuracy"],
        })
    st.dataframe(summary_rows, width="stretch", hide_index=True)

    for model in report["models"]:
        summary = model["summary"]
        with st.expander(f"{model['model_name']} · analysis", expanded=False):
            st.markdown("**Accuracy by question category**")
            category_rows = [
                {"Question category": category, **values}
                for category, values in summary["accuracy_by_question_category"].items()
            ]
            st.dataframe(category_rows, width="stretch", hide_index=True)

            st.markdown("**Binary confusion matrices**")
            if summary["confusion_matrices"]:
                for category, matrix in summary["confusion_matrices"].items():
                    st.caption(category.replace("_", " ").title())
                    matrix_rows = [
                        {
                            "Actual": actual,
                            "Predicted no": counts["no"],
                            "Predicted yes": counts["yes"],
                        }
                        for actual, counts in matrix["actual_by_predicted"].items()
                    ]
                    st.dataframe(
                        matrix_rows,
                        width="stretch",
                        hide_index=True,
                    )
            else:
                st.caption("No binary question categories were evaluated.")

            st.markdown("**Recurring mismatch patterns**")
            if summary["recurring_error_patterns"]:
                st.dataframe(
                    summary["recurring_error_patterns"],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No repeated mismatch pattern was observed in this run.")

            st.markdown("**Per-task responses**")
            st.dataframe(
                [{
                    "Task": row["task_id"],
                    "Question category": row["question_category"],
                    "Challenge": row["challenge"],
                    "Expected": row["expected_answer"],
                    "Response": row["response"],
                    "Latency (s)": row["elapsed_s"],
                    "Outcome": row["outcome"],
                    "API error": row["error"],
                } for row in model["responses"]],
                width="stretch",
                hide_index=True,
            )

    if report.get("excluded_tasks"):
        st.markdown("#### Excluded tasks")
        st.caption(
            "Ambiguity screening is structural (one complete question and no explicit "
            "either/or or which/what/whether alternatives); it is not a semantic human review."
        )
        st.dataframe(
            [{
                "Task": row["task_id"],
                "Question category": row["question_category"],
                "Question": row["question"],
                "Outcome": row["outcome"],
                "Reason": row["reason"],
            } for row in report["excluded_tasks"]],
            width="stretch",
            hide_index=True,
        )

    st.download_button(
        "Download JSON report",
        data=report_paths["json"].read_bytes(),
        file_name=report_paths["json"].name,
        mime="application/json",
    )
    st.download_button(
        "Download CSV responses",
        data=report_paths["csv"].read_bytes(),
        file_name=report_paths["csv"].name,
        mime="text/csv",
    )


def render() -> None:
    hero(
        "Advanced Visual Benchmark",
        "A balanced, independently validated synthetic task set evaluated consistently "
        "across image-capable OpenRouter models.",
    )
    st.caption(
        "Each run generates 56 tasks across five scene categories, seven visual challenges, "
        "and eight question categories. Images, masks, and reports are stored in new "
        "benchmark-specific directories; existing datasets and evaluation records are untouched."
    )

    catalog_entries = openrouter_catalog(
        [model.model_id for model in COMPARISON_MODELS],
        PRIMARY_MODEL.base_url,
    )
    eligible_models = available_vision_models(catalog_entries)
    if not eligible_models:
        st.warning(
            "No configured model is currently eligible. A key and an OpenRouter catalog "
            "declaration of image input are both required."
        )

    st.markdown("#### 1. Generate a controlled task set")
    seed = st.number_input("Reproducible scene seed", min_value=0, value=271828, step=1)
    if st.button("Generate 56 validated tasks", type="secondary"):
        with st.spinner("Generating scenes and independently validating references..."):
            taskset = generate_benchmark_taskset(seed=int(seed))
        st.session_state["visual_benchmark_taskset"] = taskset
        st.session_state.pop("visual_benchmark_report", None)
        st.session_state.pop("visual_benchmark_paths", None)

    taskset = st.session_state.get("visual_benchmark_taskset")
    if taskset:
        st.success(
            f"Task set ready: {taskset['task_count']} validated tasks from "
            f"{taskset['generated_scene_count']} controlled scenes."
        )
        st.dataframe(
            [{"Question category": category, "Tasks": count}
             for category, count in taskset["question_category_counts"].items()],
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### 2. Run the same tasks across models")
        selected_models = st.multiselect(
            "Image-capable models",
            options=[_model_option(model) for model in eligible_models],
            default=[_model_option(model) for model in eligible_models[:2]],
            help="Every selected model receives the same task IDs and images.",
        )
        models_by_option = {_model_option(model): model for model in eligible_models}
        selected_configs = [models_by_option[label] for label in selected_models]
        st.info(
            f"This run makes {taskset['task_count'] * len(selected_configs)} live model "
            "requests. OpenRouter availability, rate limits, and charges depend on your account."
        )
        confirmed = st.checkbox("Run these live API evaluations")
        disabled = len(selected_configs) < 2 or not confirmed
        if st.button("Run benchmark", type="primary", disabled=disabled):
            progress = st.progress(0.0)
            progress_text = st.empty()
            request_total = taskset["task_count"] * len(selected_configs)

            def update_progress(completed: int, total: int) -> None:
                progress.progress(completed / total)
                progress_text.caption(f"Requests completed: {completed}/{total}")

            try:
                report = run_live_benchmark(
                    taskset,
                    selected_configs,
                    catalog_entries,
                    progress_callback=update_progress,
                )
            except BenchmarkConfigurationError as exc:
                st.error(str(exc))
                return

            report_paths = export_benchmark_report(report)
            st.session_state["visual_benchmark_report"] = report
            st.session_state["visual_benchmark_paths"] = report_paths
            for model in report["models"]:
                successful = any(
                    row["status"] == "ok" and row["image_request_reached_api"]
                    and row["response"]
                    for row in model["responses"]
                )
                record_model_api_status(
                    model["requested_model_id"],
                    successful,
                    "A benchmark image request returned a response."
                    if successful else "No successful response in the benchmark run.",
                )

    report = st.session_state.get("visual_benchmark_report")
    report_paths = st.session_state.get("visual_benchmark_paths")
    if report and report_paths:
        _render_report(report, report_paths)
