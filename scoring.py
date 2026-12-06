"""Answer evaluation and scoring engine.

Compares a model's free-text reply against the independently verified
reference answer. Matching is deterministic and documented per question type:

* yes/no questions -> detect an explicit negation or affirmation
* counting questions -> extract the first integer, compare numerically
* categorical answers -> normalised token containment

Optional semantic scoring is never substituted for verified ground truth: a
task is only counted correct if this deterministic comparison agrees.
"""

from __future__ import annotations

import re

from modules.question_generator import VQATask

_NEGATIONS = ("no", "not", "none", "false", "absent", "missing", "without", "cannot", "n't")
_AFFIRMATIONS = ("yes", "true", "present", "visible", "affirmative")

_YES_NO_CATEGORIES = {
    "missing_component_detection",
    "visual_defect_identification",
    "relative_positioning",
    "spatial_reasoning",
    "component_identification",
}


def normalize(text: str) -> str:
    """Lowercase, strip punctuation noise, and collapse whitespace."""
    text = text.lower().replace("**", " ").replace("*", " ")
    text = re.sub(r"[^a-z0-9\s'.-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _first_int(text: str) -> int | None:
    match = re.search(r"\b(\d+)\b", text)
    return int(match.group(1)) if match else None


def _detect_yes_no(text: str) -> str | None:
    """Return 'yes'/'no' for an explicit decision, else None.

    Windows the text so a stray "not" inside a negation phrase wins over a
    later "yes" (e.g. "No, it is not present.").
    """
    norm = normalize(text)
    if not norm:
        return None
    # Leading answer tokens are the strongest signal.
    head = norm[:40]
    if re.match(r"^(no|false|none)\b", head):
        return "no"
    if re.match(r"^(yes|true|affirmative)\b", head):
        return "yes"
    if any(n in norm for n in _NEGATIONS):
        return "no"
    if any(a in norm for a in _AFFIRMATIONS):
        return "yes"
    return None


def compare_answer(prediction: str, expected: str, task: VQATask) -> bool:
    """Deterministically decide whether `prediction` matches `expected`."""
    expected = normalize(expected)
    if not prediction or not prediction.strip():
        return False
    if prediction.startswith("[DEMO]"):
        return False

    if task.question_category == "object_counting":
        pred_n = _first_int(prediction)
        try:
            exp_n = int(expected)
        except ValueError:
            return False
        return pred_n is not None and pred_n == exp_n

    if task.question_category in _YES_NO_CATEGORIES and expected in ("yes", "no"):
        return _detect_yes_no(prediction) == expected

    # categorical / open answers: expected must appear as a token sequence
    return expected in normalize(prediction)


def score_tasks(tasks: list[VQATask], predictions: dict[str, str],
                latencies: dict[str, float] | None = None) -> dict:
    """Score predictions against reference answers."""
    correct = 0
    total = 0
    per_category: dict[str, dict[str, int]] = {}
    per_challenge: dict[str, dict[str, int]] = {}
    details = []
    latencies = latencies or {}

    for task in tasks:
        if task.task_id not in predictions:
            continue
        total += 1
        pred = predictions[task.task_id]
        ok = compare_answer(pred, task.answer, task)
        correct += int(ok)

        for bucket, key in ((per_category, task.question_category), (per_challenge, task.challenge)):
            slot = bucket.setdefault(key, {"correct": 0, "total": 0})
            slot["correct"] += int(ok)
            slot["total"] += 1

        details.append({
            "task_id": task.task_id,
            "scene_id": task.scene_id,
            "category": task.category,
            "challenge": task.challenge,
            "question_category": task.question_category,
            "question": task.question,
            "expected": task.answer,
            "prediction": pred,
            "correct": ok,
            "latency_s": latencies.get(task.task_id),
        })

    accuracy = (correct / total * 100) if total else None
    avg_latency = (
        round(sum(v for v in latencies.values()) / len(latencies), 3) if latencies else None
    )
    return {
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": round(accuracy, 2) if accuracy is not None else None,
        "avg_latency_s": avg_latency,
        "per_category": per_category,
        "per_challenge": per_challenge,
        "details": details,
    }