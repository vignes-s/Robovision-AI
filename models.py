"""Dashboard page: model configuration and vision-model comparison.

Only models whose OpenRouter catalog entry declares an ``image`` input are
offered for comparison. A text-only model is listed as ineligible instead of
being silently sent an image it cannot read. Comparison results are LIVE-only:
if the API refuses a request, that model is reported as failed, not scored.
"""

from __future__ import annotations

import streamlit as st

from dashboard.ui import hero, load_task_dataset, model_config_panel, record_model_api_status
from config import COMPARISON_MODELS, PRIMARY_MODEL, api_key_for
from modules.api_status import openrouter_catalog


def _vision_eligible(config) -> tuple[bool, str]:
    if not api_key_for(config):
        return False, "API key not configured"
    entry = st.session_state.get("_catalog", {}).get(config.model_id)
    if entry is None:
        return False, "not in provider catalog"
    modalities = entry.get("input_modalities") or []
    if not modalities:
        return False, "image capability not declared"
    if "image" not in modalities:
        return False, "no image input in catalog"
    return True, ", ".join(entry["input_modalities"])


def _task_from_row(row: dict):
    from modules.question_generator import VQATask

    return VQATask(**{key: row[key] for key in (
        "task_id", "scene_id", "image_path", "category", "challenge",
        "question", "answer", "question_category", "evidence", "validation")})


def render() -> None:
    hero("Model Configuration",
         "Which provider and exact model ID are used, what it can read, and whether the API answers.")

    from models.openrouter_model import OpenRouterModel

    primary = OpenRouterModel(PRIMARY_MODEL, allow_fallback=False)

    tab_primary, tab_compare = st.tabs(["Primary model", "Compare vision models"])

    with tab_primary:
        configuration = model_config_panel(primary)

        st.markdown("#### Media path test")
        st.caption("Sends a generated image with a validated visual question and checks the actual "
                   "model answer against its reference.")
        tasks = load_task_dataset()
        if not tasks:
            st.warning("No tasks found. Run `python scripts/run_pipeline.py` first.")
        else:
            modalities = (configuration.get("catalog_entry") or {}).get("input_modalities") or []
            probe_enabled = bool(api_key_for(PRIMARY_MODEL) and "image" in modalities)
            if st.button("Send a real image to the primary model", disabled=not probe_enabled):
                task = _task_from_row(tasks[0])
                with st.spinner("Querying the model with one image..."):
                    probe = primary.verify_image_processing(task)
                responded = bool(probe.get("image_sent") and probe.get("answer"))
                record_model_api_status(
                    PRIMARY_MODEL.model_id,
                    responded,
                    "Live image request returned a response; reference match: "
                    f"{'yes' if probe.get('ok') else 'no'}.",
                )
                if probe.get("ok"):
                    st.success(f"`{probe['model_id']}` matched the validated answer: "
                               f"`{probe['answer']}`.")
                elif probe.get("answer"):
                    st.warning(f"The image was sent, but the answer did not match the reference. "
                               f"Model answer: `{probe['answer']}`; "
                               f"reference: `{probe['expected_answer']}`.")
                else:
                    st.error(f"Not verified: {probe.get('error')}")
                    if probe.get("remedy"):
                        st.caption(probe["remedy"])
            if not probe_enabled:
                st.caption("A probe requires a configured OpenRouter key and catalog-confirmed image input.")

    with tab_compare:
        st.caption("Candidate list is filtered against the live provider catalog. A model is only "
                   "run if the provider declares image input for it and a key is present.")
        if "catalog_loaded" not in st.session_state:
            st.session_state["_catalog"] = openrouter_catalog(
                [m.model_id for m in COMPARISON_MODELS], PRIMARY_MODEL.base_url)
            st.session_state["catalog_loaded"] = True

        rows = []
        for config in COMPARISON_MODELS:
            eligible, reason = _vision_eligible(config)
            entry = st.session_state["_catalog"].get(config.model_id) or {}
            rows.append({
                "model": config.label,
                "provider": config.provider,
                "exact model ID": config.model_id,
                "catalog input modalities": ", ".join(entry.get("input_modalities") or []) or "unknown",
                "eligible": "yes" if eligible else f"no — {reason}",
            })
        st.dataframe(rows, width="stretch", hide_index=True)

        eligible_configs = [m for m in COMPARISON_MODELS if _vision_eligible(m)[0]]

        if not eligible_configs:
            st.warning("No comparison model is currently eligible. This is reported as-is; no "
                       "placeholder accuracy is generated.")
            return

        if "compare_results" not in st.session_state:
            st.session_state["compare_results"] = None

        limit = st.slider("Tasks per model", min_value=1, max_value=10, value=3)
        if st.button("Run comparison", type="primary"):
            tasks = load_task_dataset()
            if not tasks:
                st.error("No tasks found.")
                return
            from modules.model_evaluator import evaluate_model

            subset = tasks[:limit]
            from modules.question_generator import VQATask

            parsed = [VQATask(**{k: t[k] for k in (
                "task_id", "scene_id", "image_path", "category", "challenge",
                "question", "answer", "question_category", "evidence", "validation")})
                for t in subset]

            results = []
            progress = st.progress(0.0)
            for index, config in enumerate(eligible_configs):
                adapter = OpenRouterModel(config, allow_fallback=False)
                result = evaluate_model(adapter, parsed)
                from modules.dataset_manager import export_results
                responded = any(
                    row.get("status") == "ok" and row.get("image_request_reached_api")
                    and row.get("response")
                    for row in result["responses"]
                )
                record_model_api_status(
                    config.model_id,
                    responded,
                    "Live benchmark comparison request returned a response."
                    if responded else "No successful response from the last comparison run.",
                )

                export_results(result, f"evaluation_results_live_{config.key}.json")
                results.append(result)
                progress.progress((index + 1) / len(eligible_configs))
            st.session_state["compare_results"] = results

        results = st.session_state["compare_results"]
        if results:
            st.markdown("#### LIVE comparison results")
            table = []
            for result in results:
                scores = result["scores"]
                failed = scores.get("failed_requests", 0)
                used_ids = sorted({
                    response["model_id"]
                    for response in result["responses"]
                    if response.get("status") == "ok" and response.get("model_id")
                })
                table.append({
                    "provider": result["provider"],
                    "requested model ID": result["model_id"],
                    "model ID(s) used": ", ".join(used_ids) if used_ids else "none",
                    "tasks evaluated": scores.get("total", 0),
                    "correct": scores.get("correct", 0),
                    "accuracy %": scores.get("accuracy") if scores.get("total") else None,
                    "failed requests": failed,
                    "note": result.get("error", "") or (
                        f"{scores.get('empty_responses', 0)} empty responses"
                        if scores.get("empty_responses")
                        else "all requests failed" if failed and not scores.get("total")
                        else ""
                    ),
                })
            st.dataframe(table, width="stretch", hide_index=True)
            st.caption("Accuracy is shown only for tasks the model actually answered. A model with "
                       "failed requests is not credited with any accuracy for those tasks.")