"""Tests for question generation and independent ground-truth validation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from config import MASK_DIR
from modules.image_generator import render_scene
from modules.question_generator import build_questions
from modules.question_validator import quality_report, validate_tasks
from modules.scene_metadata import generate_scene

CATEGORIES = [
    "robotic_arm",
    "conveyor_belt",
    "industrial_gripper",
    "mechanical_joint",
    "manufacturing_workstation",
]
CHALLENGES = [
    "missing_component",
    "incorrect_placement",
    "variable_part_count",
    "simulated_surface_defect",
    "occluded_component",
]


def _tasks_for(category, challenge, seed=11):
    scene = render_scene(generate_scene(category, challenge, seed))
    tasks = build_questions(scene)
    return scene, validate_tasks(tasks, scene, str(MASK_DIR / f"{scene.scene_id}.png"))


@pytest.mark.parametrize("category", CATEGORIES)
def test_every_question_has_a_reference_and_validates(category):
    scene, tasks = _tasks_for(category, "missing_component")
    assert len(tasks) >= 6
    for task in tasks:
        assert task.answer != ""
        assert task.validation["status"] == "pass", (task.question, task.validation)
        assert task.validation["independent_answer"] == task.answer


@pytest.mark.parametrize("challenge", CHALLENGES)
def test_challenges_validate_across_pipeline(challenge):
    _, tasks = _tasks_for("robotic_arm", challenge)
    report = quality_report(tasks)
    assert report["rejected"] == 0
    assert report["duplicate_ids"] == 0


def test_counting_answer_matches_object_count():
    scene, tasks = _tasks_for("conveyor_belt", "variable_part_count")
    counting = [t for t in tasks if t.question_category == "object_counting"]
    assert counting and counting[0].answer == str(scene.object_count)


def test_validation_rejects_wrong_answer():
    scene, tasks = _tasks_for("robotic_arm", "missing_component")
    task = next(t for t in tasks if t.question_category == "object_counting")
    task.answer = str(int(task.answer) + 1)  # corrupt the reference
    revalidated = validate_tasks([task], scene, str(MASK_DIR / f"{scene.scene_id}.png"))
    assert revalidated[0].validation["status"] == "fail"


def test_questions_never_reference_internal_object_ids():
    _, tasks = _tasks_for("mechanical_joint", "missing_component")
    for task in tasks:
        assert "obj_" not in task.question