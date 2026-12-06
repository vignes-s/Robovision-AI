from __future__ import annotations

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import ModelConfig, PRIMARY_MODEL
from models.openrouter_model import OpenRouterModel
from modules.question_generator import VQATask


def _config() -> ModelConfig:
    return ModelConfig(
        key="vision-test",
        label="Vision test model",
        model_id="provider/vision-test",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
    )


def _task(image_path: str) -> VQATask:
    return VQATask(
        task_id="task-1",
        scene_id="scene-1",
        image_path=image_path,
        category="robotic_arm",
        challenge="missing_component",
        question="How many industrial robotic arm objects are visible?",
        answer="2",
        question_category="object_counting",
        evidence={},
        validation={"status": "pass"},
    )


def test_payload_contains_the_actual_image_data_url(tmp_path):
    image = tmp_path / "scene.png"
    image_bytes = b"actual-image-bytes"
    image.write_bytes(image_bytes)
    model = OpenRouterModel(_config(), allow_fallback=False)

    payload = model.build_payload(str(image), "Count objects.", 100)

    content = payload["messages"][0]["content"]
    assert payload["model"] == "provider/vision-test"
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
    )


def test_primary_model_uses_the_requested_exact_id():
    assert PRIMARY_MODEL.provider == "OpenRouter"
    assert PRIMARY_MODEL.model_id == "nvidia/nemotron-3.5-super-vl"


def test_image_verification_requires_a_correct_reference_answer(tmp_path, monkeypatch):
    image = tmp_path / "scene.png"
    image.write_bytes(b"image")
    model = OpenRouterModel(_config(), allow_fallback=False)
    task = _task(str(image))
    def correct_answer(image_path, question):
        model.last_image_request_reached_api = True
        return "There are 2."

    monkeypatch.setattr(model, "generate", correct_answer)

    result = model.verify_image_processing(task)

    assert result["image_sent"] is True
    assert result["ok"] is True
    assert result["matches_reference"] is True
    assert result["expected_answer"] == "2"

    monkeypatch.setattr(model, "generate", lambda image_path, question: "There are 3.")
    result = model.verify_image_processing(task)
    assert result["ok"] is False
    assert result["matches_reference"] is False
