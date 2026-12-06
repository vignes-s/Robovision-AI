"""Base model interface for the vision-language adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseModel(ABC):
    """Abstract base for a multimodal model adapter."""

    #: True only for adapters that call an external model. Demo adapters keep
    #: this False so their output can never be filed as a real evaluation.
    is_live: bool = False
    provider: str = "demo"

    def __init__(self, label: str, model_id: str) -> None:
        self.label = label
        self.model_id = model_id

    @abstractmethod
    def generate(self, image_path: str, question: str) -> str:
        """Return the model's answer for the given image + question."""

    def __call__(self, image_path: str, question: str) -> str:
        return self.generate(image_path, question)