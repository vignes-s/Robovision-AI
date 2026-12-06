"""Dashboard page: multimodal model evaluation."""

from __future__ import annotations

import os

import streamlit as st

from dashboard.ui import (
    hero,
    labelize,
    load_task_dataset,
    model_config_panel,
    model_key_present,
    record_model_api_status,
)
from config import PRIMARY_MODEL, api_key_for


def _task_from_row(row: dict):
    from modules.question_generator import VQATask

    return VQATask(**{k: row[k] for k in (
        "task_id", "scene_id", "image_path", "category", "challenge",
        "question", "answer", "question_category", "evidence", "validation")})


def render() -> None:
    hero("Model Evaluation", "Run a selected vision-language model against a generated task and inspect the verdict.")

    tasks = load_task_dataset()
    if not tasks:
        st.warning("No tasks found. Run `python scripts/run_pipeline.py` first.")
        return

    live = st.toggle("Use live model (OpenRouter)", value=model_key_present())
    if live and not api_key_for(PRIMARY_MODEL):
        st.error("No OpenRouter API key is configured in local environment or Streamlit secrets "
                 "— this run would be a DEMO, not a real evaluation.")
        live = False

    if live:
        from models.openrouter_model import OpenRouterModel
        model = OpenRouterModel(PRIMARY_MODEL)
        st.markdown('<span class="chip">LIVE · external API</span>', unsafe_allow_html=True)
    else:
        from models.demo_model import DemoModel
        model = DemoModel()
        st.markdown('<span class="chip">DEMO · no external call or model response</span>',
                    unsafe_allow_html=True)

    with st.expander("Model configuration & API connection status", expanded=True):
        configuration = model_config_panel(model)

    if live:
        catalog_entry = configuration.get("catalog_entry")
        modalities = (catalog_entry or {}).get("input_modalities") or []
        if not catalog_entry or "image" not in modalities:
            st.error("Live evaluation is blocked because OpenRouter has not confirmed image input "
                     "for this exact model ID.")
            return
        st.caption("A model whose catalog entry does not declare image input is blocked. The probe "
                   "checks a real image response against its independently validated answer.")

    qcats = sorted({t["question_category"] for t in tasks})
    pick_cat = st.selectbox("Question category", ["All"] + qcats)

    pool = [t for t in tasks if pick_cat == "All" or t["question_category"] == pick_cat]
    scene_ids = sorted({t["scene_id"] for t in pool})
    pick_scene = st.selectbox("Scene", scene_ids)
    scene_tasks = [t for t in pool if t["scene_id"] == pick_scene]
    pick_task = st.selectbox(
        "Question",
        scene_tasks,
        format_func=lambda t: f"{labelize(t['question_category'])} · {t['question'][:70]}",
    )

    image_ok = bool(pick_task.get("image_path")) and os.path.exists(pick_task["image_path"])
    if image_ok:
        st.image(pick_task["image_path"], caption=pick_scene, width="stretch")
    else:
        st.warning("The image for this task is missing on disk; the model would receive no pixels.")

    if live and st.button("Verify the model receives and processes the image", disabled=not image_ok):
        with st.spinner("Sending one real image and a pixel-dependent question..."):
            probe = model.verify_image_processing(_task_from_row(pick_task))
        if probe.get("ok"):
            st.success(f"`{probe['model_id']}` answered the image question correctly: "
                       f"`{probe['answer']}` (validated reference: `{probe['expected_answer']}`).")
        elif probe.get("answer"):
            st.warning(f"The image was included in the request, but the answer did not match "
                       f"the validated reference. Model answer: `{probe['answer']}`; "
                       f"reference: `{probe['expected_answer']}`.")
        else:
            st.error(f"Image verification failed: {probe.get('error')}")
            if probe.get("remedy"):
                st.caption(f"Provider remedy: {probe['remedy']}")
        st.caption("The request includes the image and is checked against its independently "
                   "validated answer; a mismatch is not counted as proof of successful visual understanding.")

    if st.button("Run evaluation", type="primary"):
        from modules.model_evaluator import evaluate_model

        task = _task_from_row(pick_task)
        with st.spinner("Querying model..."):
            result = evaluate_model(model, [task])
        successful_response = any(
            row.get("status") == "ok" and row.get("image_request_reached_api")
            and row.get("response")
            for row in result["responses"]
        )
        record_model_api_status(
            PRIMARY_MODEL.model_id,
            successful_response,
            "Live model request returned a response."
            if successful_response else "No successful response from the last evaluation.",
        )
        from modules.dataset_manager import export_results

        result_path = export_results(result)
        st.caption(f"{result['mode']} results saved to `{result_path.name}`.")

        if result["mode"] == "DEMO":
            st.info("DEMO mode makes no external model call. No model response, task count, "
                    "or accuracy is reported.")
            return

        st.subheader("Model response")
        resp = result["responses"][0]
        if resp["status"] == "error":
            st.error(f"Request failed: {resp['error']}")
            st.caption("A real API failure. No answer was recorded, so the task is excluded "
                       "from accuracy rather than counted wrong.")
        elif resp["empty_response"]:
            st.warning("The model returned an empty answer (reasoning budget exhausted).")
        st.write(resp["response"] or "_(empty response)_")

        st.caption(f"Mode: {result['mode']} · Provider: {result['provider']} · "
                   f"Requested model ID: `{result['model_id']}` · "
                   f"Provider-reported model ID: `{resp['model_id'] or 'unavailable'}` · "
                   f"Latency: {resp['elapsed_s']}s")

        detail = result["scores"]["details"][0] if result["scores"]["details"] else None
        if detail:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Reference answer:** `{detail['expected']}`")
            with col2:
                css = "pass" if detail["correct"] else "fail"
                verdict = "CORRECT" if detail["correct"] else "INCORRECT"
                st.markdown(f'<span class="{css}">{verdict}</span>', unsafe_allow_html=True)
