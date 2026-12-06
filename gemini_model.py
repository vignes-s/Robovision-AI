"""Gemini adapter (secondary vision-language backend)."""

from __future__ import annotations

import base64

import requests

from config import ModelConfig, api_key_for
from models.base_model import BaseModel


class GeminiModel(BaseModel):
    is_live = True

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(label=config.label, model_id=config.model_id)
        self.config = config
        self.provider = config.provider

    def generate(self, image_path: str, question: str) -> str:
        key = api_key_for(self.config)
        if not key:
            raise RuntimeError(f"No API key configured for {self.label}")

        with open(image_path, "rb") as fh:
            img_b64 = base64.b64encode(fh.read()).decode("ascii")

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": question},
                        {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                    ]
                }
            ]
        }
        resp = requests.post(
            f"{self.config.base_url}/models/{self.model_id}:generateContent?key={key}",
            json=payload,
            timeout=90,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()