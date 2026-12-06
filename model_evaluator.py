"""Model evaluation harness.

Runs a selected vision-language model against the generated tasks and records
responses, timings, and evaluation results. Failed or unanswered requests are
recorded as errors and are never counted as correct.
"""

from __future__ import annotations

import time

from modules.question_generator import VQATask
from modules.scoring import score_tasks


def evaluate_model(model, tasks: list[VQATask], question_category: str | None = None) -> dict:
    """Run the model over tasks and return responses + scores.

    The returned dict carries an explicit `mode` ("LIVE" only for adapters that
    call an external model) so demo output can never be presented or exported
    as a real model result.
    """
    selected = [t for t in tasks if question_category is None or t.question_category == question_category]
    predictions: dict[str, str] = {}
    latencies: dict[str, float] = {}
    responses = []
    is_live = getattr(model, "is_live", False)

    for task in selected:
        if not is_live:
            responses.append({
                "task_id": task.task_id,
                "question": task.question,
                "response": None,
                "status": "demo",
                "error": None,
                "empty_response": False,
                "elapsed_s": None,
            })
            continue

        t0 = time.time()
        try:
            answer = model.generate(task.image_path, task.question)
            error = None
        except Exception as exc:  # noqa: BLE001 - surface API failures gracefully
            answer = ""
            error = f"{type(exc).__name__}: {exc}"

        elapsed = round(time.time() - t0, 3)
        latencies[task.task_id] = elapsed
        if error is None and answer.strip():
            predictions[task.task_id] = answer

        responses.append({
            "task_id": task.task_id,
            "question": task.question,
            "response": answer if error is None and answer.strip() else None,
            "model_id": (
                getattr(model, "last_used_model_id", model.model_id)
                if error is None and answer.strip() else None
            ),
            "image_request_reached_api": getattr(model, "last_image_request_reached_api", False),
            "status": "ok" if error is None else "error",
            "error": error,
            "empty_response": bool(error is None and not answer.strip()),
            "elapsed_s": elapsed,
        })

    scores = score_tasks(selected, predictions, latencies)
    scores["failed_requests"] = sum(1 for r in responses if r["status"] == "error")
    scores["empty_responses"] = sum(1 for r in responses if r["empty_response"])
    return {
        "mode": "LIVE" if is_live else "DEMO",
        "provider": getattr(model, "provider", "unknown"),
        "model": model.label,
        "model_id": model.model_id,
        "model_id_used": getattr(model, "last_used_model_id", model.model_id),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "responses": responses,
        "scores": scores,
    }