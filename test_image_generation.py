"""Tests for synthetic image generation and scene metadata."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from config import MASK_DIR
from modules.image_generator import count_masked_objects, render_scene
from modules.scene_metadata import (
    DISTINCTIVE_COMPONENT,
    generate_scene,
    generate_scene_variants,
)

CATEGORIES = [
    "robotic_arm",
    "conveyor_belt",
    "industrial_gripper",
    "mechanical_joint",
    "manufacturing_workstation",
]


@pytest.mark.parametrize("category", CATEGORIES)
def test_scene_is_deterministic(category):
    a = generate_scene(category, "missing_component", 42)
    b = generate_scene(category, "missing_component", 42)
    assert a.to_dict() == b.to_dict()


@pytest.mark.parametrize("category", CATEGORIES)
def test_render_mask_matches_metadata(category):
    scene = generate_scene(category, "incorrect_placement", 7)
    loaded = render_scene(scene)
    mask_path = MASK_DIR / f"{scene.scene_id}.png"
    assert Path(loaded.image_path).exists()
    assert count_masked_objects(mask_path) == scene.object_count


def test_missing_component_removes_distinctive_component():
    scene = generate_scene("robotic_arm", "missing_component", 42)
    distinctive = DISTINCTIVE_COMPONENT["robotic_arm"]
    counts = sum(1 for o in scene.objects if distinctive not in o.components)
    assert counts == 1
    # at least one object still has it, so the question is non-trivial
    assert any(distinctive in o.components for o in scene.objects)


def test_occlusion_and_defects_are_recorded():
    occluded = generate_scene("mechanical_joint", "occluded_component", 3)
    assert len(occluded.occluded_objects()) == 1
    defective = generate_scene("mechanical_joint", "simulated_surface_defect", 3)
    assert len(defective.defective_objects()) >= 1


def test_category_and_challenge_change_layout():
    a = generate_scene("robotic_arm", "missing_component", 42)
    b = generate_scene("conveyor_belt", "missing_component", 42)
    assert [o.x for o in a.objects] != [o.x for o in b.objects]


def test_variants_have_distinct_ids():
    variants = generate_scene_variants("robotic_arm", "missing_component", 42, count=3)
    ids = [v.scene_id for v in variants]
    assert len(set(ids)) == 3