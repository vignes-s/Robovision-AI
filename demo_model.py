"""Deterministic demo adapter.

Used to exercise the application without an external API. Demo mode never
produces a model answer or a performance result.
"""

from __future__ import annotations

from models.base_model import BaseModel


class DemoModel(BaseModel):
    is_live = False
    provider = "demo"

    def __init__(self) -> None:
        super().__init__(label="demo-model", model_id="demo")

    def generate(self, image_path: str, question: str) -> str:
        raise RuntimeError("DEMO mode does not produce model responses.")