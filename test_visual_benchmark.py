from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from config import ModelConfig
import modules.visual_benchmark as benchmark


def _models():
    return [
        ModelConfig(
            key="benchmark-a",
            label="Benchmark Model A",
            model_id="provider/model-a",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
        ),
        ModelConfig(
            key="benchmark-b",
            label="Benchmark Model B",
            model_id="provider/model-b",
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OPENROUTER_API_KEY",
        ),
    ]


@pytest.fixture(scope="module")
def generated_taskset(tmp_path_factory):
    return benchmark.generate_benchmark_taskset(
        seed=9127,
        asset_root=tmp_path_factory.mktemp("visual-benchmark") / "assets",
        benchmark_id="test-benchmark",
    )


def test_generated_taskset_is_balanced_and_independently_validated(generated_taskset):
    taskset = generated_taskset

    assert taskset["task_count"] == 56
    assert taskset["generated_scene_count"] == 35
    assert len({task["task_id"] for task in taskset["tasks"]}) == 56
    assert set(taskset["question_category_counts"].values()) == {7}
    assert len(taskset["scene_categories"]) == 5
    assert len(taskset["challenges"]) == 7
    assert all(
        task["validation"]["status"] == "pass"
        and task["validation"]["independent_answer"] == task["answer"]
        and Path(task["image_path"]).is_file()
        for task in taskset["tasks"]
    )


def test_live_benchmark_scores_outcomes_and_exports_without_overwriting(
    generated_taskset, tmp_path, monkeypatch
):
    task_rows = [dict(task) for task in generated_taskset["tasks"]]
    ambiguous_task = next(
        task for task in task_rows if task["question_category"] == "object_identification"
    )
    ambiguous_task["question"] = "Which category is present, robotic arm or conveyor belt?"
    taskset = {
        **generated_taskset,
        "benchmark_id": "test-report",
        "tasks": task_rows,
    }
    task_by_prompt = {
        (task["image_path"], task["question"]): task
        for task in taskset["tasks"]
    }

    class FakeLiveAdapter:
        def __init__(self, config, allow_fallback):
            self.config = config
            self.last_used_model_id = config.model_id
            self.last_image_request_reached_api = False

        def generate(self, image_path, question):
            task = task_by_prompt[(image_path, question)]
            self.last_image_request_reached_api = True
            if self.config.key == "benchmark-a":
                if task["question_category"] == "object_counting":
                    if task["task_id"].endswith("__q1") and task["challenge"] == "missing_component":
                        return "I might count 5 or 6 objects."
                    return f"I count {int(task['answer']) + 1} objects."
                if task["question_category"] == "component_identification":
                    raise RuntimeError("test API failure")
            return task["answer"]

    monkeypatch.setattr(benchmark, "OpenRouterModel", FakeLiveAdapter)
    monkeypatch.setattr(benchmark, "api_key_for", lambda config: "test-key-not-used")
    models = _models()
    catalog = {model.model_id: {"input_modalities": ["text", "image"]} for model in models}

    report = benchmark.run_live_benchmark(taskset, models, catalog)

    assert report["mode"] == "LIVE"
    assert [model["requested_model_id"] for model in report["models"]] == [
        "provider/model-a",
        "provider/model-b",
    ]
    assert all(
        len(model["responses"]) == taskset["task_count"] - 1
        and [row["task_id"] for row in model["responses"]]
        == [task["task_id"] for task in taskset["tasks"]
            if task["task_id"] != ambiguous_task["task_id"]]
        for model in report["models"]
    )
    first = report["models"][0]["summary"]
    assert first["ambiguous_questions_excluded"] == 1
    assert first["ambiguous"] == 1
    assert first["api_failures"] == 7
    assert first["incorrect"] == 6
    assert first["accuracy_by_question_category"]["object_counting"]["accuracy"] == 0.0
    assert any(
        row["dimension"] == "error_type"
        and row["label"] == "object_counting: overcount"
        for row in first["recurring_error_patterns"]
    )
    assert "missing_component_detection" in first["confusion_matrices"]
    second = report["models"][1]["summary"]
    assert second["accuracy"] == 100.0
    assert second["api_failures"] == 0

    paths = benchmark.export_benchmark_report(report, tmp_path / "exports")
    assert json.loads(paths["json"].read_text(encoding="utf-8"))["mode"] == "LIVE"
    assert report["excluded_tasks"][0]["outcome"] == "ambiguous_question"
    with paths["csv"].open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == taskset["task_count"] * len(models)
    assert {row["outcome"] for row in rows} >= {
        "correct", "ambiguous", "api_failure", "ambiguous_question",
    }
    with pytest.raises(FileExistsError):
        benchmark.export_benchmark_report(report, tmp_path / "exports")


def test_benchmark_rejects_text_only_models(generated_taskset, monkeypatch):
    taskset = generated_taskset
    monkeypatch.setattr(benchmark, "api_key_for", lambda config: "test-key-not-used")
    catalog = {
        _models()[0].model_id: {"input_modalities": ["text"]},
        _models()[1].model_id: {"input_modalities": ["text", "image"]},
    }

    with pytest.raises(benchmark.BenchmarkConfigurationError, match="image input"):
        benchmark.run_live_benchmark(taskset, _models(), catalog)
