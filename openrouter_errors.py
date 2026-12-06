"""Structured OpenRouter failures.

OpenRouter answers every failure with an HTTP status plus a JSON `error` body
that carries a `code`, a human message, and sometimes machine-readable
`metadata.headers` / `remedy_hint`. Collapsing that into a bare HTTPError is
what made a per-account daily quota look like a mystery 429, so the adapter
parses the body and raises a typed error the dashboard can explain.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OpenRouterError(RuntimeError):
    """A failed OpenRouter call with the response detail preserved."""

    message: str
    status: int | None = None
    kind: str = "error"
    remedy: str = ""
    retry_after_s: float | None = None
    reset_at: float | None = None  # unix seconds, when the API reports it
    detail: dict = field(default_factory=dict)

    def __str__(self) -> str:
        parts = [self.message]
        if self.status:
            parts.insert(0, f"HTTP {self.status}")
        if self.retry_after_s:
            parts.append(f"retry in {self.retry_after_s:g}s")
        return " · ".join(parts)

    @property
    def permanent(self) -> bool:
        """True when retrying the same request cannot succeed."""
        return self.kind in _PERMANENT_KINDS


_PERMANENT_KINDS = {
    "daily_quota",        # free-tier requests/day exhausted for the account
    "rate_limit",         # short burst limit (permanent for this attempt cycle)
    "insufficient_credits",
    "auth",
    "model_unavailable",
    "bad_request",
    "not_found",
}


def classify(status: int | None, body: dict) -> OpenRouterError:
    """Translate an OpenRouter error body into a typed, explainable error."""
    error = (body or {}).get("error") or {}
    message = str(error.get("message") or "")
    metadata = error.get("metadata") or {}
    headers = metadata.get("headers") or {}
    source = str(metadata.get("limit_source") or metadata.get("provider_name") or "")
    remedy = str(metadata.get("remedy_hint") or "")
    lowered = message.lower()

    reset_at = None
    raw_reset = headers.get("X-RateLimit-Reset")
    if raw_reset:
        try:
            reset_at = float(raw_reset) / 1000.0  # API returns epoch milliseconds
        except (TypeError, ValueError):
            reset_at = None

    retry_after = None
    raw_retry = headers.get("Retry-After")
    if raw_retry:
        try:
            retry_after = float(raw_retry)
        except (TypeError, ValueError):
            retry_after = None

    if status == 401 or "no auth credentials" in lowered or "invalid api key" in lowered:
        return OpenRouterError(
            message="OpenRouter rejected the API key (401). Check OPENROUTER_API_KEY.",
            status=status, kind="auth", detail=error,
        )

    if status == 402 or "insufficient credits" in lowered or "afford" in lowered:
        return OpenRouterError(
            message="OpenRouter account has insufficient credits for the paid model.",
            status=status, kind="insufficient_credits",
            remedy=remedy or "Add credits, or run the ':free' variant of the model.",
            detail=error,
        )

    if status == 429 and ("free-models-per-day" in lowered or source == "openrouter_free_tier_daily"):
        return OpenRouterError(
            message="OpenRouter free-model daily quota exhausted for this account.",
            status=status, kind="daily_quota", reset_at=reset_at,
            remedy=remedy or "Wait for the daily reset or add credits; retrying now cannot help.",
            detail=error,
        )

    if status == 429:
        return OpenRouterError(
            message=message or "OpenRouter rate limit hit.",
            status=status, kind="rate_limit", retry_after_s=retry_after, reset_at=reset_at,
            remedy=remedy or "Slow down requests or reduce the evaluation batch size.",
            detail=error,
        )

    if status == 404 or "no endpoints found" in lowered or "not a valid model id" in lowered:
        return OpenRouterError(
            message=message or "Model ID is not available to this account.",
            status=status, kind="model_unavailable",
            remedy=remedy or "Verify the exact model ID via GET /api/v1/models.",
            detail=error,
        )

    if status == 400:
        return OpenRouterError(
            message=message or "OpenRouter rejected the request payload.",
            status=status, kind="bad_request", remedy=remedy, detail=error,
        )

    if status in (500, 502, 503, 504):
        return OpenRouterError(
            message=message or "OpenRouter upstream provider error.",
            status=status, kind="upstream", retry_after_s=retry_after,
            remedy=remedy or "Transient provider failure; retrying may help.",
            detail=error,
        )

    return OpenRouterError(
        message=message or f"OpenRouter error (HTTP {status}).",
        status=status, kind="error", remedy=remedy, detail=error,
    )