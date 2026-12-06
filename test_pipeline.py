"""End-to-end pipeline test: scenes -> images -> questions -> dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MASK_DIR
from modules.dataset_manager import export_csv, export_results, load_tasks, save_tasks
from modules.image_generator import render_scene
from modules.question_generator import build_questions
from modules.question_validator import quality_report, validate_tasks
from modules.scene_metadata import generate_scene


def test_pipeline_produces_exportable_validated_dataset():
    tasks = []
    for challenge in ("missing_component", "simulated_surface_defect"):
        scene = render_scene(generate_scene("robotic_arm", challenge, 21))
        tasks += validate_tasks(build_questions(scene), scene, str(MASK_DIR / f"{scene.scene_id}.png"))

    report = quality_report(tasks)
    assert report["total_tasks"] == len(tasks) > 0
    assert report["rejected"] == 0

    path = save_tasks(tasks, "tasks_test.json")
    loaded = load_tasks("tasks_test.json")
    assert len(loaded) == len(tasks)
    assert {"task_id", "question", "answer", "validation"} <= set(loaded[0])

    results = export_results({"mode": "DEMO", "model": "test", "scores": {"total": len(tasks)}})
    assert Path(results).exists()

    rows = [{"task_id": t.task_id, "answer": t.answer} for t in tasks]
    csv_path = export_csv(rows, "evaluation_test.csv")
    assert Path(csv_path).exists() and Path(csv_path).stat().st_size > 0


def test_demo_model_runs_end_to_end_without_network():
    from models.demo_model import DemoModel
    from modules.model_evaluator import evaluate_model

    scene = render_scene(generate_scene("conveyor_belt", "missing_component", 5))
    tasks = validate_tasks(build_questions(scene), scene, str(MASK_DIR / f"{scene.scene_id}.png"))

    result = evaluate_model(DemoModel(), tasks)
    assert result["mode"] == "DEMO"
    assert result["scores"]["total"] == 0
    assert result["scores"]["correct"] == 0
    assert result["scores"]["accuracy"] is None
    assert all(r["status"] == "demo" and r["response"] is None for r in result["responses"])


def test_legacy_evaluation_without_mode_is_not_assumed_live(tmp_path, monkeypatch):
    import modules.dataset_manager as dataset_manager

    monkeypatch.setattr(dataset_manager, "EXPORT_DIR", tmp_path)
    legacy_file = tmp_path / "evaluation_results.json"
    legacy_file.write_text(json.dumps({"scores": {"total": 1}}), encoding="utf-8")

    assert dataset_manager.list_evaluations()[0]["mode"] == "UNKNOWN"
    assert dataset_manager.latest_evaluation("LIVE") is None