"""OpenRouter -> NVIDIA Nemotron 3.5 Super VL adapter.

Vision-language model queried over the OpenRouter chat-completions API.

Nemotron 3.5 Super VL is a *reasoning* model: it spends part of the token
budget on internal reasoning before emitting an answer. A low budget yields an
empty `content` with `finish_reason == "length"`, so we retry with an escalated
budget whenever that happens instead of recording a spurious blank answer.

Failure handling is deliberate: only *transient* failures (upstream 5xx) are
retried. A per-account daily free-model quota is permanent for the current
request cycle, so retrying it just burns time and hides the real cause behind a
raw 429. Every failure is raised as an `OpenRouterError` carrying the reason,
the remedy, and (when the API reports it) the quota reset timestamp.
"""

from __future__ import annotations

import base64
import mimetypes
import time

import requests

from config import ModelConfig, api_key_for, fallback_model_ids
from models.base_model import BaseModel
from models.openrouter_errors import OpenRouterError, classify
from modules.question_generator import VQATask
from modules.scoring import compare_answer

_MAX_ATTEMPTS = 4


class OpenRouterModel(BaseModel):
    """Concrete adapter for the OpenRouter vision-language endpoint."""

    def __init__(
        self,
        config: ModelConfig,
        max_tokens: int = 1600,
        model_id: str | None = None,
        allow_fallback: bool = True,
    ) -> None:
        super().__init__(label=config.label, model_id=model_id or config.model_id)
        self.config = config
        self.is_live = True
        self.max_tokens = max_tokens
        self.allow_fallback = allow_fallback
        self.provider = config.provider
        self.reasoning_parameter = config.key.startswith("nemotron")
        self.requested_model_id = config.model_id
        self.last_used_model_id = self.model_id
        self.last_image_request_reached_api = False

    # -- request construction -------------------------------------------------
    @staticmethod
    def _encode_image(image_path: str) -> tuple[str, str]:
        """Return (base64, mime_type) so non-PNG inputs are labelled correctly."""
        with open(image_path, "rb") as fh:
            data = fh.read()
        mime = mimetypes.guess_type(image_path)[0] or "image/png"
        return base64.b64encode(data).decode("ascii"), mime

    @staticmethod
    def _headers(key: str) -> dict:
        return {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            # OpenRouter attribution headers (recommended, non-secret).
            "HTTP-Referer": "https://github.com/robovision-ai/visual-task-factory",
            "X-Title": "RoboVision AI Visual Task Factory",
        }

    def build_payload(self, image_path: str, question: str, max_tokens: int,
                      model_id: str | None = None) -> dict:
        img_b64, mime = self._encode_image(image_path)
        payload: dict = {
            "model": model_id or self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{img_b64}"},
                        },
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if self.reasoning_parameter:
            # Bound the reasoning pass so a small budget still yields an answer.
            payload["reasoning"] = {"effort": "low", "exclude": True}
        return payload

    def _post(self, headers: dict, payload: dict) -> dict:
        try:
            resp = requests.post(
                f"{self.config.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=150,
            )
        except requests.RequestException as exc:
            raise OpenRouterError(
                message=f"OpenRouter request failed: {type(exc).__name__}: {exc}",
                kind="network",
            ) from exc
        self.last_image_request_reached_api = True
        if resp.status_code >= 400:
            try:
                body = resp.json()
            except ValueError:
                body = {"error": {"message": resp.text[:400]}}
            error = classify(resp.status_code, body)
            error.detail.setdefault("model_requested", payload.get("model"))
            error.detail.setdefault("request_id", resp.headers.get("X-Request-Id", ""))
            raise error
        try:
            return resp.json()
        except ValueError as exc:
            raise OpenRouterError(
                message="OpenRouter returned a non-JSON success response.",
                kind="invalid_response",
            ) from exc

    # -- public API ----------------------------------------------------------
    def describe(self) -> dict:
        """Configuration summary used by the dashboard model panel."""
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "requested_model_id": self.requested_model_id,
            "label": self.label,
            "capability": self.config.capability,
            "input_modalities": list(self.config.input_modalities),
            "base_url": self.config.base_url,
            "api_key_env": self.config.api_key_env,
        }

    def list_available_models(self) -> list[dict]:
        """OpenRouter catalog entries including their declared input modalities."""
        resp = requests.get(f"{self.config.base_url}/models", timeout=60)
        resp.raise_for_status()
        rows = []
        for entry in resp.json().get("data", []):
            arch = entry.get("architecture") or {}
            rows.append({
                "id": entry.get("id"),
                "name": entry.get("name"),
                "input_modalities": arch.get("input_modalities") or [],
                "pricing": entry.get("pricing") or {},
                "context_length": entry.get("context_length"),
            })
        return rows

    def _generate_once(self, key: str, image_path: str, question: str, model_id: str) -> str:
        headers = self._headers(key)
        budget = self.max_tokens
        last_error: OpenRouterError | None = None

        for attempt in range(_MAX_ATTEMPTS):
            payload = self.build_payload(image_path, question, budget, model_id=model_id)
            try:
                data = self._post(headers, payload)
            except OpenRouterError as exc:
                last_error = exc
                if exc.kind == "upstream" and attempt < _MAX_ATTEMPTS - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise

            choices = data.get("choices") or []
            if not choices:
                last_error = OpenRouterError(
                    message="OpenRouter returned no choices for this request.",
                    kind="upstream", detail=data,
                )
                if attempt < _MAX_ATTEMPTS - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise last_error

            choice = choices[0]
            message = choice.get("message") or {}
            content = message.get("content")
            finish = choice.get("finish_reason") or choice.get("native_finish_reason")

            if isinstance(content, list):  # some providers return content parts
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )

            if content and content.strip():
                self.last_used_model_id = data.get("model") or model_id
                return content.strip()

            if finish == "length" and attempt < _MAX_ATTEMPTS - 1:
                budget *= 2  # reasoning consumed the budget; escalate
                continue

            last_error = OpenRouterError(
                message=(f"Model returned an empty answer (finish_reason={finish!r}) "
                         f"after {attempt + 1} attempt(s)."),
                kind="empty_response", detail={"finish_reason": finish},
            )
            break

        raise last_error or OpenRouterError(message="Model returned no answer.", kind="empty_response")

    def generate(self, image_path: str, question: str) -> str:
        self.last_image_request_reached_api = False
        self.last_used_model_id = self.model_id
        key = api_key_for(self.config)
        if not key:
            raise OpenRouterError(
                message=f"No API key configured for {self.label} "
                        f"(set {self.config.api_key_env} in .env or Streamlit secrets).",
                kind="auth",
            )

        candidates = [self.model_id]
        if self.allow_fallback:
            candidates += [m for m in fallback_model_ids(self.config) if m != self.model_id]

        for index, candidate in enumerate(candidates):
            try:
                return self._generate_once(key, image_path, question, candidate)
            except OpenRouterError as exc:
                is_last = index == len(candidates) - 1
                if is_last or exc.kind not in ("insufficient_credits", "model_unavailable"):
                    raise
                self.last_used_model_id = candidate

        raise OpenRouterError(message="Model returned no answer.")

    def verify_image_processing(self, task: VQATask) -> dict:
        """Send a validated image task and compare the real answer to its reference."""
        started = time.time()
        self.last_image_request_reached_api = False
        try:
            answer = self.generate(task.image_path, task.question)
        except OpenRouterError as exc:
            return {
                "ok": False,
                "image_sent": self.last_image_request_reached_api,
                "error_kind": exc.kind,
                "error": str(exc),
                "remedy": exc.remedy,
                "elapsed_s": round(time.time() - started, 3),
                "model_id": self.last_used_model_id,
            }
        matches_reference = compare_answer(answer, task.answer, task)
        return {
            "ok": matches_reference,
            "image_sent": self.last_image_request_reached_api,
            "answer": answer,
            "matches_reference": matches_reference,
            "expected_answer": task.answer,
            "model_id": self.last_used_model_id,
            "elapsed_s": round(time.time() - started, 3),
        }