"""Controlled, LIVE-only visual benchmark generation, evaluation, and export."""

from __future__ import annotations

import csv
import json
import re
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from config import (
    BENCHMARK_ASSET_DIR,
    BENCHMARK_EXPORT_DIR,
    COMPARISON_MODELS,
    IMAGE_CATEGORIES,
    PRIMARY_MODEL,
    VISUAL_CHALLENGES,
    ModelConfig,
    api_key_for,
)
from models.openrouter_model import OpenRouterModel
from modules.image_generator import render_scene
from modules.question_generator import VQATask, build_questions
from modules.question_validator import validate_tasks
from modules.scene_metadata import generate_scene
from modules.scoring import _detect_yes_no, compare_answer

BENCHMARK_QUESTION_CATEGORIES = (
    "object_counting",
    "object_identification",
    "component_identification",
    "spatial_reasoning",
    "relative_positioning",
    "missing_component_detection",
    "visual_defect_identification",
    "occlusion_detection",
)
TASKS_PER_QUESTION_CATEGORY = 7
MIN_BENCHMARK_TASKS = 50
_BINARY_CATEGORIES = {
    "component_identification",
    "spatial_reasoning",
    "relative_positioning",
    "missing_component_detection",
    "visual_defect_identification",
    "occlusion_detection",
}
_CATEGORY_LABELS = {
    "robotic_arm": "robotic arm",
    "conveyor_belt": "conveyor belt",
    "industrial_gripper": "industrial gripper",
    "mechanical_joint": "mechanical joint",
    "manufacturing_workstation": "manufacturing workstation",
}


class BenchmarkConfigurationError(ValueError):
    """Raised when a benchmark cannot be run with the selected live models."""


def _new_benchmark_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"visual-benchmark-{timestamp}-{uuid.uuid4().hex[:8]}"


def generate_benchmark_taskset(
    seed: int = 271828,
    *,
    asset_root: str | Path | None = None,
    benchmark_id: str | None = None,
) -> dict:
    """Generate and independently validate a stratified, 56-task benchmark.

    The task images and masks are written to a new run-specific directory,
    never to the existing generated dataset directories.
    """
    benchmark_id = benchmark_id or _new_benchmark_id()
    asset_root = Path(asset_root) if asset_root else BENCHMARK_ASSET_DIR / benchmark_id
    asset_root.mkdir(parents=True, exist_ok=False)
    image_root = asset_root / "images"
    mask_root = asset_root / "masks"

    generated_tasks: list[VQATask] = []
    for category in IMAGE_CATEGORIES:
        for challenge in VISUAL_CHALLENGES:
            scene = generate_scene(category, challenge, seed, scene_index=0)
            render_scene(scene, out_dir=image_root, mask_dir=mask_root)
            mask_path = mask_root / f"{scene.scene_id}.png"
            generated_tasks.extend(
                validate_tasks(build_questions(scene), scene, str(mask_path))
            )

    by_stratum: dict[tuple[str, str, str], list[VQATask]] = defaultdict(list)
    for task in generated_tasks:
        by_stratum[(task.question_category, task.challenge, task.category)].append(task)

    selected: list[VQATask] = []
    for category_index, question_category in enumerate(BENCHMARK_QUESTION_CATEGORIES):
        for challenge_index, challenge in enumerate(VISUAL_CHALLENGES):
            scene_category = IMAGE_CATEGORIES[
                (challenge_index + category_index) % len(IMAGE_CATEGORIES)
            ]
            candidates = by_stratum.get((question_category, challenge, scene_category), [])
            task = next((candidate for candidate in candidates if _task_is_verified(candidate)), None)
            if task is None:
                raise BenchmarkConfigurationError(
                    f"Could not select a validated task for "
                    f"{question_category}/{challenge}/{scene_category}."
                )
            selected.append(task)

    if len(selected) < MIN_BENCHMARK_TASKS:
        raise BenchmarkConfigurationError(
            f"Benchmark task set has {len(selected)} tasks; at least "
            f"{MIN_BENCHMARK_TASKS} are required."
        )
    if len({task.task_id for task in selected}) != len(selected):
        raise BenchmarkConfigurationError("Benchmark contains duplicate task IDs.")

    category_counts = Counter(task.question_category for task in selected)
    if any(category_counts.get(category) != TASKS_PER_QUESTION_CATEGORY
           for category in BENCHMARK_QUESTION_CATEGORIES):
        raise BenchmarkConfigurationError("Benchmark task set is not category-balanced.")

    return {
        "benchmark_id": benchmark_id,
        "seed": seed,
        "task_generation": "procedural scene generation + independent mask/graph validation",
        "generated_scene_count": len(IMAGE_CATEGORIES) * len(VISUAL_CHALLENGES),
        "candidate_task_count": len(generated_tasks),
        "ambiguous_question_candidates_excluded": sum(
            _question_ambiguity_reason(task) is not None for task in generated_tasks
        ),
        "task_count": len(selected),
        "question_category_counts": dict(category_counts),
        "scene_categories": sorted({task.category for task in selected}),
        "challenges": sorted({task.challenge for task in selected}),
        "tasks": [task.to_dict() for task in selected],
    }


def _question_ambiguity_reason(task: VQATask) -> str | None:
    question = task.question.strip()
    if not question or question.count("?") != 1 or not question.endswith("?"):
        return "Question must contain one complete interrogative."
    if re.search(r"\beither\b", question, re.IGNORECASE) or re.search(
        r"\b(?:which|what|whether)\b[^?]*\bor\b", question, re.IGNORECASE
    ):
        return "Question presents alternative interpretations."
    return None


def _task_is_verified(task: VQATask) -> bool:
    return (
        _question_ambiguity_reason(task) is None
        and task.validation.get("status") == "pass"
        and task.validation.get("independent_answer") == task.answer
        and bool(task.question.strip())
        and bool(task.answer.strip())
        and Path(task.image_path).is_file()
    )


def _task_from_row(row: dict) -> VQATask:
    return VQATask(**{
        key: row[key]
        for key in (
            "task_id", "scene_id", "image_path", "category", "challenge",
            "question", "answer", "question_category", "evidence", "validation",
        )
    })


def _parse_determinate_answer(task: VQATask, response: str) -> str | None:
    if task.question_category == "object_counting":
        numbers = set(re.findall(r"\b\d+\b", response))
        return next(iter(numbers)) if len(numbers) == 1 else None

    if task.question_category in _BINARY_CATEGORIES:
        return _detect_yes_no(response)

    if task.question_category == "object_identification":
        normalized = response.lower().replace("_", " ")
        matches = [
            label for label in _CATEGORY_LABELS.values()
            if re.search(rf"\b{re.escape(label)}\b", normalized)
        ]
        return matches[0] if len(set(matches)) == 1 else None

    return None


def _score_model_responses(responses: list[dict]) -> dict:
    counts = Counter(response["outcome"] for response in responses)
    answered = counts["correct"] + counts["incorrect"]
    accuracy = round(counts["correct"] / answered * 100, 2) if answered else None
    per_category = {}
    confusion_matrices = {}

    for category in BENCHMARK_QUESTION_CATEGORIES:
        category_responses = [
            response for response in responses
            if response["question_category"] == category
        ]
        category_counts = Counter(response["outcome"] for response in category_responses)
        determinate = category_counts["correct"] + category_counts["incorrect"]
        per_category[category] = {
            "correct": category_counts["correct"],
            "incorrect": category_counts["incorrect"],
            "ambiguous": category_counts["ambiguous"],
            "api_failures": category_counts["api_failure"],
            "answered": determinate,
            "accuracy": round(category_counts["correct"] / determinate * 100, 2)
            if determinate else None,
        }

        if category in _BINARY_CATEGORIES:
            matrix = {
                actual: {predicted: 0 for predicted in ("no", "yes")}
                for actual in ("no", "yes")
            }
            for response in category_responses:
                if response["outcome"] not in ("correct", "incorrect"):
                    continue
                expected = response["expected_answer"]
                predicted = response["parsed_answer"]
                if expected in matrix and predicted in matrix[expected]:
                    matrix[expected][predicted] += 1
            confusion_matrices[category] = {
                "labels": ["no", "yes"],
                "actual_by_predicted": matrix,
            }

    mismatch_by_category = Counter()
    mismatch_by_challenge = Counter()
    mismatch_types = Counter()
    for response in responses:
        if response["outcome"] != "incorrect":
            continue
        mismatch_by_category[response["question_category"]] += 1
        mismatch_by_challenge[response["challenge"]] += 1
        category = response["question_category"]
        expected = response["expected_answer"]
        predicted = response["parsed_answer"]
        if category == "object_counting":
            direction = "overcount" if int(predicted) > int(expected) else "undercount"
            mismatch_types[f"{category}: {direction}"] += 1
        elif category in _BINARY_CATEGORIES:
            direction = "missed positive" if expected == "yes" else "false positive"
            mismatch_types[f"{category}: {direction}"] += 1
        else:
            mismatch_types[f"{category}: wrong category"] += 1
    recurring_errors = [
        {"dimension": dimension, "label": label, "incorrect_responses": count}
        for dimension, counter in (
            ("question_category", mismatch_by_category),
            ("challenge", mismatch_by_challenge),
            ("error_type", mismatch_types),
        )
        for label, count in sorted(counter.items())
        if count >= 2
    ]

    return {
        "tasks_requested": len(responses),
        "correct": counts["correct"],
        "incorrect": counts["incorrect"],
        "ambiguous": counts["ambiguous"],
        "api_failures": counts["api_failure"],
        "determinate_answers": answered,
        "accuracy": accuracy,
        "accuracy_by_question_category": per_category,
        "confusion_matrices": confusion_matrices,
        "recurring_error_patterns": recurring_errors,
    }


def run_live_benchmark(
    taskset: dict,
    model_configs: list[ModelConfig],
    catalog_entries: dict[str, dict],
    *,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict:
    """Run the same validated task set against multiple OpenRouter vision models."""
    if len(model_configs) < 2:
        raise BenchmarkConfigurationError("Select at least two image-capable models.")
    if len({config.model_id for config in model_configs}) != len(model_configs):
        raise BenchmarkConfigurationError("Selected model IDs must be unique.")

    tasks = []
    excluded_tasks = []
    for row in taskset.get("tasks", []):
        task = _task_from_row(row)
        ambiguity_reason = _question_ambiguity_reason(task)
        if ambiguity_reason:
            excluded_tasks.append({
                "task_id": task.task_id,
                "scene_id": task.scene_id,
                "category": task.category,
                "challenge": task.challenge,
                "question_category": task.question_category,
                "question": task.question,
                "outcome": "ambiguous_question",
                "reason": ambiguity_reason,
            })
        elif (
            task.validation.get("status") != "pass"
            or task.validation.get("independent_answer") != task.answer
        ):
            excluded_tasks.append({
                "task_id": task.task_id,
                "scene_id": task.scene_id,
                "category": task.category,
                "challenge": task.challenge,
                "question_category": task.question_category,
                "question": task.question,
                "outcome": "unverified_ground_truth",
                "reason": "Independent validation did not confirm the stored answer.",
            })
        elif not Path(task.image_path).is_file():
            excluded_tasks.append({
                "task_id": task.task_id,
                "scene_id": task.scene_id,
                "category": task.category,
                "challenge": task.challenge,
                "question_category": task.question_category,
                "question": task.question,
                "outcome": "missing_image",
                "reason": "Image file is not available.",
            })
        else:
            tasks.append(task)
    if len(tasks) < MIN_BENCHMARK_TASKS:
        raise BenchmarkConfigurationError(
            f"Task set has {len(tasks)} tasks; at least {MIN_BENCHMARK_TASKS} are required."
        )
    present_categories = {task.question_category for task in tasks}
    if present_categories != set(BENCHMARK_QUESTION_CATEGORIES):
        raise BenchmarkConfigurationError(
            "The validated benchmark must include all required question categories."
        )

    for config in model_configs:
        if config.provider != "OpenRouter":
            raise BenchmarkConfigurationError("Only OpenRouter models are supported.")
        if not api_key_for(config):
            raise BenchmarkConfigurationError(
                f"No API access configured for {config.label}."
            )
        entry = catalog_entries.get(config.model_id)
        modalities = (entry or {}).get("input_modalities") or []
        if not entry or "image" not in modalities:
            raise BenchmarkConfigurationError(
                f"OpenRouter has not confirmed image input for {config.model_id}."
            )

    model_results = []
    completed = 0
    total_requests = len(tasks) * len(model_configs)
    for config in model_configs:
        adapter = OpenRouterModel(config, allow_fallback=False)
        responses = []
        for task in tasks:
            started = time.monotonic()
            try:
                answer = adapter.generate(task.image_path, task.question)
                error = None
            except Exception as exc:  # each API failure is recorded per task
                answer = ""
                error = f"{type(exc).__name__}: {exc}"
            elapsed = round(time.monotonic() - started, 3)

            if error:
                outcome = "api_failure"
                parsed_answer = None
                status = "api_failure"
            elif not answer or not answer.strip():
                outcome = "ambiguous"
                parsed_answer = None
                status = "empty_response"
            else:
                parsed_answer = _parse_determinate_answer(task, answer)
                if parsed_answer is None:
                    outcome = "ambiguous"
                else:
                    outcome = "correct" if compare_answer(answer, task.answer, task) else "incorrect"
                status = "ok"

            responses.append({
                "task_id": task.task_id,
                "scene_id": task.scene_id,
                "category": task.category,
                "challenge": task.challenge,
                "question_category": task.question_category,
                "question": task.question,
                "expected_answer": task.answer,
                "parsed_answer": parsed_answer,
                "response": answer if not error else None,
                "model_id_used": (
                    adapter.last_used_model_id
                    if status == "ok" and answer.strip() else None
                ),
                "elapsed_s": elapsed,
                "status": status,
                "outcome": outcome,
                "error": error,
                "image_request_reached_api": getattr(
                    adapter, "last_image_request_reached_api", False
                ),
            })
            completed += 1
            if progress_callback:
                progress_callback(completed, total_requests)

        summary = _score_model_responses(responses)
        summary["ambiguous_questions_excluded"] = sum(
            row["outcome"] == "ambiguous_question" for row in excluded_tasks
        )
        summary["unverified_tasks_excluded"] = sum(
            row["outcome"] == "unverified_ground_truth" for row in excluded_tasks
        )
        summary["missing_images_excluded"] = sum(
            row["outcome"] == "missing_image" for row in excluded_tasks
        )
        model_results.append({
            "provider": config.provider,
            "model_name": config.label,
            "requested_model_id": config.model_id,
            "summary": summary,
            "responses": responses,
        })

    return {
        "mode": "LIVE",
        "benchmark_id": taskset["benchmark_id"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "taskset": {
            key: value for key, value in taskset.items() if key != "tasks"
        },
        "excluded_tasks": excluded_tasks,
        "evaluated_task_count": len(tasks),
        "models": model_results,
        "tasks": taskset["tasks"],
    }


def export_benchmark_report(
    report: dict,
    export_root: str | Path = BENCHMARK_EXPORT_DIR,
) -> dict[str, Path]:
    """Create new JSON and CSV reports; never overwrite existing benchmark files."""
    if report.get("mode") != "LIVE":
        raise ValueError("Only LIVE benchmark reports can be exported.")
    run_dir = Path(export_root) / report["benchmark_id"]
    run_dir.mkdir(parents=True, exist_ok=False)

    json_path = run_dir / "report.json"
    csv_path = run_dir / "responses.csv"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fields = (
        "benchmark_id", "task_id", "scene_id", "category", "challenge",
        "question_category", "question", "expected_answer", "provider",
        "model_name", "requested_model_id", "model_id_used", "response",
        "parsed_answer", "elapsed_s", "status", "outcome",
        "image_request_reached_api", "error",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for model in report["models"]:
            for response in model["responses"]:
                writer.writerow({
                    "benchmark_id": report["benchmark_id"],
                    "provider": model["provider"],
                    "model_name": model["model_name"],
                    "requested_model_id": model["requested_model_id"],
                    **response,
                })
            for excluded in report.get("excluded_tasks", []):
                writer.writerow({
                    "benchmark_id": report["benchmark_id"],
                    "task_id": excluded["task_id"],
                    "scene_id": excluded["scene_id"],
                    "category": excluded["category"],
                    "challenge": excluded["challenge"],
                    "question_category": excluded["question_category"],
                    "question": excluded["question"],
                    "provider": model["provider"],
                    "model_name": model["model_name"],
                    "requested_model_id": model["requested_model_id"],
                    "status": "excluded",
                    "outcome": excluded["outcome"],
                    "error": excluded["reason"],
                })
    return {"json": json_path, "csv": csv_path}


def available_vision_models(catalog_entries: dict[str, dict]) -> list[ModelConfig]:
    """Return configured OpenRouter models whose catalog declares image input."""
    return [
        config
        for config in (PRIMARY_MODEL, *COMPARISON_MODELS[1:])
        if config.provider == "OpenRouter"
        and api_key_for(config)
        and "image" in (
            (catalog_entries.get(config.model_id) or {}).get("input_modalities") or []
        )
    ]
