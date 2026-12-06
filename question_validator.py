"""Ground-truth validation engine.

Each question carries a `validation.method`. This module re-derives the answer
from the procedural scene graph, the instance mask, or the challenge rule and
marks the task pass/fail. No evaluated model is ever consulted here.
"""

from __future__ import annotations

from modules.image_generator import count_masked_objects
from modules.question_generator import COMPONENT_PHRASING, VQATask
from modules.scene_metadata import DISTINCTIVE_COMPONENT, SceneMetadata


def _verified_answer(task: VQATask, scene: SceneMetadata, mask_path: str | None) -> tuple[str, str]:
    """Return (independent_answer, human_reason) for the task's method."""
    method = task.validation.get("method", "")

    if method == "mask_instance_count":
        observed = count_masked_objects(mask_path) if mask_path else scene.object_count
        return str(observed), f"mask instances={observed}, metadata={scene.object_count}"

    if method == "leftmost_category":
        leftmost = min(scene.objects, key=lambda o: o.center[0])
        return scene.category.replace("_", " "), f"leftmost object={leftmost.obj_id}"

    if method == "object_graph_component_check":
        comp = DISTINCTIVE_COMPONENT[scene.category]
        missing = [o.obj_id for o in scene.objects if comp not in o.components]
        return ("no" if missing else "yes"), f"objects missing '{comp}': {len(missing)}"

    if method == "coordinate_half_count":
        mid = task.evidence["midline_y"]
        upper = sum(1 for o in scene.objects if o.center[1] < mid)
        lower = scene.object_count - upper
        return ("yes" if upper > lower else "no"), f"upper={upper}, lower={lower}"

    if method == "coordinate_spread_check":
        xs = [o.center[0] for o in scene.objects]
        spread = (max(xs) - min(xs)) if xs else 0
        threshold = task.evidence["threshold_px"]
        return ("yes" if spread > threshold else "no"), f"spread={spread}px threshold={threshold}px"

    if method == "challenge_rule":
        return ("yes" if scene.challenge == "missing_component" else "no"), \
               f"challenge='{scene.challenge}'"

    if method == "defect_registry":
        defects = scene.defective_objects()
        return ("yes" if defects else "no"), f"defective objects: {len(defects)}"

    if method == "occlusion_registry":
        occluded = scene.occluded_objects()
        return ("yes" if occluded else "no"), f"occluded objects: {len(occluded)}"

    return "", f"unknown validation method '{method}'"


def validate_task(task: VQATask, scene: SceneMetadata, mask_path: str | None = None) -> VQATask:
    """Re-derive the answer independently and record the validation verdict."""
    derived, reason = _verified_answer(task, scene, mask_path)
    ok = derived != "" and derived == task.answer
    task.validation = {
        "method": task.validation.get("method", ""),
        "status": "pass" if ok else "fail",
        "independent_answer": derived,
        "reason": reason,
    }
    return task


def validate_tasks(tasks: list[VQATask], scene: SceneMetadata, mask_path: str | None = None) -> list[VQATask]:
    return [validate_task(t, scene, mask_path) for t in tasks]


def quality_report(tasks: list[VQATask]) -> dict:
    """Aggregate validation status + duplicate detection for the dataset."""
    total = len(tasks)
    passed = sum(1 for t in tasks if t.validation.get("status") == "pass")
    ids = [t.task_id for t in tasks]
    duplicates = len(ids) - len(set(ids))
    return {
        "total_tasks": total,
        "validated": passed,
        "rejected": total - passed,
        "duplicate_ids": duplicates,
        "pass_rate": round(passed / total * 100, 2) if total else 0.0,
    }