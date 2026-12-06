"""Central configuration for RoboVision AI.

Loads environment variables from .env (if present) and exposes paths,
model identifiers, and the deterministic generation defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional at import time
    load_dotenv = None


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "generated_images"
MASK_DIR = DATA_DIR / "masks"
TASK_DIR = DATA_DIR / "tasks"
EVAL_DIR = DATA_DIR / "evaluation_results"
EXPORT_DIR = DATA_DIR / "exports"
BENCHMARK_ASSET_DIR = DATA_DIR / "benchmark_assets"
BENCHMARK_EXPORT_DIR = EXPORT_DIR / "benchmarks"

for _d in (DATA_DIR, IMAGE_DIR, MASK_DIR, TASK_DIR, EVAL_DIR, EXPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

if load_dotenv is not None:
    load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _secret(name: str) -> str:
    """Resolve a value from the environment, then Streamlit secrets.

    Streamlit's `st.secrets` is only consulted when available so the CLI
    pipeline keeps working without Streamlit installed.
    """
    value = _env(name)
    if value:
        return value
    try:
        import streamlit as st  # local import: config is used by CLI scripts too
    except ImportError:  # pragma: no cover - Streamlit is a declared dependency
        return ""
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:  # no secrets.toml configured
        return ""


@dataclass(frozen=True)
class ModelConfig:
    """Description of a selectable vision-language backend.

    `provider` and `model_id` are kept separate from `label` so the UI can
    always show the human-facing provider name and the exact API model string
    independently.
    """

    key: str
    label: str
    model_id: str
    base_url: str
    api_key_env: str
    provider: str = "OpenRouter"
    capability: str = "Vision-language · text + image → text"
    input_modalities: tuple[str, ...] = ("text", "image")
    free_variant_available: bool = True
    notes: str = ""


# Adapters are resolved lazily so importing config never needs a key.
PRIMARY_MODEL = ModelConfig(
    key="nemotron-3.5-super-vl",
    label="NVIDIA Nemotron 3.5 Super VL",
    model_id=_env("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl"),
    base_url=_env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    api_key_env="OPENROUTER_API_KEY",
    provider="OpenRouter",
    capability="Vision-language: text + image + video -> text",
    input_modalities=("text", "image", "video"),
    notes="OpenRouter catalog ID: nvidia/nemotron-3.5-super-vl.",
)

# Extra OpenRouter vision models offered for side-by-side comparison.
# Only models whose OpenRouter catalog entry lists an image input are usable;
# the dashboard checks that live instead of assuming it.
COMPARISON_MODELS: tuple[ModelConfig, ...] = (
    PRIMARY_MODEL,
    ModelConfig(
        key="nemotron-nano-omni",
        label="NVIDIA Nemotron 3 Nano Omni",
        model_id="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        base_url=_env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key_env="OPENROUTER_API_KEY",
        capability="Omni: text + image + audio + video -> text",
        input_modalities=("text", "image", "audio", "video"),
    ),
    ModelConfig(
        key="gemma-4-31b",
        label="Google Gemma 4 31B",
        model_id="google/gemma-4-31b-it:free",
        base_url=_env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key_env="OPENROUTER_API_KEY",
        capability="Vision-language: text + image -> text",
        input_modalities=("text", "image"),
    ),
    ModelConfig(
        key="qwen3.6-flash",
        label="Qwen3.6 Flash",
        model_id="qwen/qwen3.6-flash",
        base_url=_env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key_env="OPENROUTER_API_KEY",
        capability="Vision-language: text + image -> text",
        input_modalities=("text", "image"),
    ),
    ModelConfig(
        key="gemini-3.5-flash",
        label="Google Gemini 3.5 Flash",
        model_id="google/gemini-3.5-flash",
        base_url=_env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key_env="OPENROUTER_API_KEY",
        capability="Vision-language: text + image -> text",
        input_modalities=("text", "image"),
    ),
)

SECONDARY_MODEL = ModelConfig(
    key="gemini",
    label="Gemini 2.0 Flash",
    model_id=_env("GEMINI_MODEL", "gemini-2.0-flash"),
    base_url="https://generativelanguage.googleapis.com/v1beta",
    api_key_env="GEMINI_API_KEY",
    provider="Google AI Studio",
    free_variant_available=False,
)


def fallback_model_ids(model: ModelConfig) -> tuple[str, ...]:
    """Model IDs to try after a permanent billing/quota error.

    An explicit `OPENROUTER_FALLBACK_MODELS` list wins; otherwise a paid model
    falls back to its documented `:free` variant. Free models have no fallback
    because OpenRouter's daily free quota is per account, not per model.
    """
    explicit = _env("OPENROUTER_FALLBACK_MODELS")
    if explicit:
        return tuple(m.strip() for m in explicit.split(",") if m.strip())
    if model.provider != "OpenRouter" or model.model_id.endswith(":free"):
        return ()
    if not model.free_variant_available:
        return ()
    return (f"{model.model_id}:free",)


@dataclass(frozen=True)
class GenerationConfig:
    """Deterministic procedural generation defaults."""

    image_size: int = 768
    random_seed: int = 42
    max_variants: int = 6
    min_objects: int = 4
    max_objects: int = 9


GENERATION = GenerationConfig()

IMAGE_CATEGORIES = [
    "robotic_arm",
    "conveyor_belt",
    "industrial_gripper",
    "mechanical_joint",
    "manufacturing_workstation",
]

VISUAL_CHALLENGES = [
    "missing_component",
    "incorrect_placement",
    "variable_part_count",
    "unusual_spatial_arrangement",
    "simulated_surface_defect",
    "occluded_component",
    "multi_object_scene",
]


def api_key_for(model: ModelConfig) -> str:
    """Return the configured API key for a model, or empty string."""
    return _secret(model.api_key_env)