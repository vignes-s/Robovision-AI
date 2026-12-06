"""End-to-end RoboVision AI pipeline runner.

Usage:
    python scripts/run_pipeline.py                 # demo model only (no network)
    python scripts/run_pipeline.py --live          # real Nemotron 3.5 Super VL call
    python scripts/run_pipeline.py --live --limit 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def build_dataset(scenes_per_combo: int = 1, seed: int = 42) -> list:
    from config import IMAGE_CATEGORIES, VISUAL_CHALLENGES, MASK_DIR
    from modules.scene_metadata import generate_scene_variants
    from modules.image_generator import render_scene_variants
    from modules.question_generator import build_questions
    from modules.question_validator import validate_tasks

    tasks = []
    for category in IMAGE_CATEGORIES:
        for challenge in VISUAL_CHALLENGES:
            scenes = generate_scene_variants(category, challenge, seed, count=scenes_per_combo)
            for scene in render_scene_variants(scenes):
                question_tasks = build_questions(scene)
                mask_path = MASK_DIR / f"{scene.scene_id}.png"
                tasks.extend(validate_tasks(question_tasks, scene, str(mask_path)))
    return tasks


def pick_model(live: bool):
    from config import PRIMARY_MODEL, api_key_for
    if live:
        from models.openrouter_model import OpenRouterModel
        from modules.api_status import openrouter_catalog

        if not api_key_for(PRIMARY_MODEL):
            raise SystemExit("--live requested but OPENROUTER_API_KEY is not set in .env")
        entry = openrouter_catalog(
            [PRIMARY_MODEL.model_id], PRIMARY_MODEL.base_url
        ).get(PRIMARY_MODEL.model_id)
        if not entry or "image" not in (entry.get("input_modalities") or []):
            raise SystemExit(
                f"--live blocked: OpenRouter has not confirmed image input for "
                f"{PRIMARY_MODEL.model_id}"
            )
        return OpenRouterModel(PRIMARY_MODEL)
    from models.demo_model import DemoModel
    return DemoModel()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="call the real Nemotron model")
    parser.add_argument("--limit", type=int, default=None, help="limit number of tasks")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from modules.dataset_manager import save_tasks, export_results, export_csv
    from modules.model_evaluator import evaluate_model

    tasks = build_dataset(scenes_per_combo=1, seed=args.seed)
    validated = [t for t in tasks if t.validation.get("status") == "pass"]
    print(f"generated tasks: {len(tasks)}  validated: {len(validated)}")

    path = save_tasks(tasks)
    print(f"tasks saved -> {path}")

    model = pick_model(args.live)
    subset = validated[: args.limit] if args.limit else validated
    print(f"evaluating {len(subset)} tasks with {model.label} ({model.model_id})")

    result = evaluate_model(model, subset)
    print(json.dumps(result["scores"], indent=2)[:1200])

    out = export_results(result)
    print(f"results -> {out}")
    rows = [
        {
            "task_id": d["task_id"],
            "question": d["question"],
            "expected": d["expected"],
            "prediction": d["prediction"],
            "correct": d["correct"],
        }
        for d in result["scores"]["details"]
    ]
    if rows:
        csv_name = f"evaluation_results_{result['mode'].lower()}.csv"
        print(f"csv -> {export_csv(rows, csv_name)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())