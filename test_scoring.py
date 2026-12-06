"""Tests for answer matching, scoring, and failure handling."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from modules.question_generator import VQATask
from modules.scoring import compare_answer, score_tasks


def _task(question_category: str, answer: str, task_id: str = "sc_0__q1") -> VQATask:
    return VQATask(
        task_id=task_id, scene_id="sc_0", image_path="", category="robotic_arm",
        challenge="missing_component", question="q", answer=answer,
        question_category=question_category, evidence={}, validation={},
    )


@pytest.mark.parametrize("prediction,expected,want", [
    ("There are 8 industrial objects.", "8", True),
    ("I count 7 of them.", "8", False),
    ("8", "8", True),
])
def test_counting_matches_first_integer(prediction, expected, want):
    assert compare_answer(prediction, expected, _task("object_counting", expected)) is want


@pytest.mark.parametrize("prediction,expected,want", [
    ("No, there are no defects.", "no", True),
    ("Yes, every arm has an end effector.", "yes", True),
    ("No, it is not present.", "yes", False),
    ("Yes", "no", False),
])
def test_yes_no_detection(prediction, expected, want):
    assert compare_answer(prediction, expected, _task("visual_defect_identification", expected)) is want


def test_categorical_containment():
    task = _task("object_identification", "robotic arm")
    assert compare_answer("The closest object is a robotic arm.", "robotic arm", task)
    assert not compare_answer("The closest object is a lamp.", "robotic arm", task)


def test_empty_and_demo_predictions_never_count():
    task = _task("object_counting", "8")
    assert not compare_answer("", "8", task)
    assert not compare_answer("[DEMO] no external model", "8", task)


def test_score_reports_accuracy_and_buckets():
    tasks = [
        _task("object_counting", "8", "t1"),
        _task("object_counting", "5", "t2"),
        _task("visual_defect_identification", "no", "t3"),
    ]
    predictions = {"t1": "8", "t2": "3"}
    # tasks without a prediction are not counted as correct or as evaluated
    scored = score_tasks(tasks, predictions, {"t1": 1.5})
    assert scored["total"] == 2
    assert scored["correct"] == 1
    assert scored["accuracy"] == 50.0
    assert scored["avg_latency_s"] == 1.5
    assert scored["per_category"]["object_counting"]["total"] == 2


def test_failed_requests_are_not_correct():
    from modules.model_evaluator import evaluate_model

    class Boom:
        label = "boom"
        model_id = "boom"
        is_live = True

        def generate(self, image_path, question):
            raise RuntimeError("network down")

    result = evaluate_model(Boom(), [_task("object_counting", "8", "t1")])
    assert result["scores"]["total"] == 0
    assert result["scores"]["failed_requests"] == 1
    assert result["scores"]["correct"] == 0
    assert result["responses"][0]["status"] == "error"


def test_empty_response_is_recorded_separately():
    from modules.model_evaluator import evaluate_model

    class Silent:
        label = "silent"
        model_id = "silent"
        is_live = True

        def generate(self, image_path, question):
            return ""

    result = evaluate_model(Silent(), [_task("object_counting", "8", "t1")])
    assert result["scores"]["total"] == 0
    assert result["scores"]["correct"] == 0
    assert result["scores"]["accuracy"] is None
    assert result["scores"]["empty_responses"] == 1