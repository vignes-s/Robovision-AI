"""Synthetic visual question generator.

Design rule: every question must be answerable *from the pixels alone* and
verifiable against the procedural scene graph. We never reference internal IDs
the model cannot see. Answers are either a count or a yes/no decision, which
keeps scoring deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

from modules.scene_metadata import DISTINCTIVE_COMPONENT, SceneMetadata

COMPONENT_PHRASING = {
    "robotic_arm": ("end effector", "Does every robotic arm in this scene have a visible end effector?"),
    "conveyor_belt": ("drive motor", "Does every conveyor belt in this scene have a visible drive motor?"),
    "industrial_gripper": ("wrist mount", "Does every gripper in this scene have a visible wrist mount?"),
    "mechanical_joint": ("shaft", "Does every mechanical joint in this scene have a visible central shaft?"),
    "manufacturing_workstation": ("tool rack", "Does every workstation in this scene have a visible tool rack?"),
}

CATEGORY_NOUN = {
    "robotic_arm": "robotic arm",
    "conveyor_belt": "conveyor belt",
    "industrial_gripper": "industrial gripper",
    "mechanical_joint": "mechanical joint",
    "manufacturing_workstation": "manufacturing workstation",
}


@dataclass
class VQATask:
    task_id: str
    scene_id: str
    image_path: str
    category: str
    challenge: str
    question: str
    answer: str
    question_category: str
    evidence: dict
    validation: dict

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "scene_id": self.scene_id,
            "image_path": self.image_path,
            "category": self.category,
            "challenge": self.challenge,
            "question": self.question,
            "answer": self.answer,
            "question_category": self.question_category,
            "evidence": self.evidence,
            "validation": self.validation,
        }


def _add(tasks, scene: SceneMetadata, seq: int, question: str, answer, qcat: str,
         evidence: dict, method: str) -> None:
    tasks.append(
        VQATask(
            task_id=f"{scene.scene_id}__q{seq}",
            scene_id=scene.scene_id,
            image_path=scene.image_path,
            category=scene.category,
            challenge=scene.challenge,
            question=question,
            answer=str(answer),
            question_category=qcat,
            evidence=evidence,
            validation={"method": method, "status": "pending"},
        )
    )


def build_questions(scene: SceneMetadata) -> list[VQATask]:
    """Generate the validated question set for a single rendered scene."""
    tasks: list[VQATask] = []
    noun = CATEGORY_NOUN[scene.category]
    seq = 0

    # 1. Object counting -----------------------------------------------------
    seq += 1
    _add(tasks, scene, seq,
         f"How many industrial {noun} objects are visible in this scene?",
         scene.object_count, "object_counting",
         {"object_count": scene.object_count}, "mask_instance_count")

    # 2. Object identification (single dominant object on the left) ----------
    seq += 1
    leftmost = min(scene.objects, key=lambda o: o.center[0])
    _add(tasks, scene, seq,
         "Which object category appears closest to the left edge of the image?",
         scene.category.replace("_", " "), "object_identification",
         {"leftmost_object": leftmost.obj_id, "category": scene.category},
         "leftmost_category")

    # 3. Component identification / presence ---------------------------------
    component = DISTINCTIVE_COMPONENT[scene.category]
    _, question = COMPONENT_PHRASING[scene.category]
    all_present = all(component in o.components for o in scene.objects)
    seq += 1
    _add(tasks, scene, seq, question,
         "yes" if all_present else "no", "component_identification",
         {"component": component,
          "objects_missing_component": [o.obj_id for o in scene.objects if component not in o.components]},
         "object_graph_component_check")

    # 4. Spatial reasoning: upper vs lower half ------------------------------
    mid = 384
    upper = sum(1 for o in scene.objects if o.center[1] < mid)
    lower = scene.object_count - upper
    seq += 1
    _add(tasks, scene, seq,
         "Are there more objects in the upper half of the image than in the lower half?",
         "yes" if upper > lower else "no", "spatial_reasoning",
         {"upper_half": upper, "lower_half": lower, "midline_y": mid},
         "coordinate_half_count")

    # 5. Relative positioning (cluster spread) -------------------------------
    centers_x = [o.center[0] for o in scene.objects]
    spread = (max(centers_x) - min(centers_x)) if centers_x else 0
    seq += 1
    _add(tasks, scene, seq,
         "Are the objects spread across more than half of the image width?",
         "yes" if spread > 384 else "no", "relative_positioning",
         {"horizontal_spread_px": spread, "threshold_px": 384},
         "coordinate_spread_check")

    # 6. Missing component detection ----------------------------------------
    seq += 1
    _add(tasks, scene, seq,
         "Is any expected component missing from the objects in this scene?",
         "yes" if scene.challenge == "missing_component" else "no",
         "missing_component_detection",
         {"challenge": scene.challenge}, "challenge_rule")

    # 7. Visual defect identification ---------------------------------------
    seq += 1
    _add(tasks, scene, seq,
         "Is there a visible surface defect on any object in this scene?",
         "yes" if scene.defective_objects() else "no",
         "visual_defect_identification",
         {"defective_objects": [o.obj_id for o in scene.defective_objects()]},
         "defect_registry")

    # 8. Occlusion awareness -------------------------------------------------
    seq += 1
    _add(tasks, scene, seq,
         "Is any object in this scene partially hidden by another surface or object?",
         "yes" if scene.occluded_objects() else "no", "occlusion_detection",
         {"occluded_objects": [o.obj_id for o in scene.occluded_objects()]},
         "occlusion_registry")

    return tasks