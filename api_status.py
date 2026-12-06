"""External API status probes used by the model configuration panel.

Everything here is a *reported observation*: key presence, the model's declared
input modalities from the provider catalog, the account's credit balance, and
the free-tier request quota. Nothing is inferred, simulated, or filled in when
a call fails — a failed probe is surfaced as `unknown`, never as "connected".
"""

from __future__ import annotations

from datetime import datetime, timezone

import requests

from config import ModelConfig, api_key_for

TIMEOUT = 20


def _get(url: str, key: str, params: dict | None = None) -> tuple[bool, dict, str]:
    try:
        resp = requests.get(url, headers={"Authorization": f"Bearer {key}"},
                            params=params, timeout=TIMEOUT)
    except requests.RequestException as exc:
        return False, {}, f"{type(exc).__name__}: {exc}"
    if resp.status_code >= 400:
        return False, {}, f"HTTP {resp.status_code}"
    try:
        return True, resp.json(), ""
    except ValueError:
        return False, {}, "Response was not valid JSON."


def openrouter_account(key: str, base_url: str = "https://openrouter.ai/api/v1") -> dict:
    """Credit balance, tier, and free-model quota for this key."""
    base_url = base_url.rstrip("/")
    ok, body, err = _get(f"{base_url}/key", key)
    if not ok:
        return {"ok": False, "error": err}

    data = body.get("data") or {}
    quota = data.get("free_model_daily_requests") or {}
    credits = {"total_credits": None}
    credits_ok, credits_body, _ = _get(f"{base_url}/credits", key)
    if credits_ok:
        credits = credits_body.get("data") or {}

    return {
        "ok": True,
        "is_free_tier": data.get("is_free_tier"),
        "usage_usd": data.get("usage"),
        "total_credits_usd": credits.get("total_credits"),
        "free_daily_used": quota.get("used"),
        "free_daily_limit": quota.get("limit"),
        "free_daily_remaining": quota.get("remaining"),
        "label": data.get("label", ""),
    }


def openrouter_catalog(
    model_ids: list[str],
    base_url: str = "https://openrouter.ai/api/v1",
) -> dict[str, dict]:
    """Provider catalog entries for the given model IDs (empty on failure)."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/models", timeout=TIMEOUT)
        resp.raise_for_status()
        catalog = resp.json().get("data", [])
    except (requests.RequestException, ValueError):
        return {}
    wanted = set(model_ids)
    out = {}
    for entry in catalog:
        if entry.get("id") in wanted:
            arch = entry.get("architecture") or {}
            pricing = entry.get("pricing") or {}
            out[entry["id"]] = {
                "name": entry.get("name"),
                "input_modalities": arch.get("input_modalities") or [],
                "pricing": pricing,
                "context_length": entry.get("context_length"),
                "provider_context": (entry.get("top_provider") or {}).get("context_length"),
            }
    return out


def model_readiness(model: ModelConfig, catalog_entry: dict | None) -> dict:
    """Combine key presence, catalog modality, and quota into one verdict."""
    key = api_key_for(model)
    if not key:
        return {"state": "no_key", "label": "No API key",
                "detail": f"Set {model.api_key_env} in .env or Streamlit secrets."}

    if catalog_entry is None:
        return {"state": "unverified", "label": "Key present · catalog not checked",
                "detail": "The provider catalog could not be reached from this machine."}

    modalities = catalog_entry.get("input_modalities") or []
    if not modalities:
        return {"state": "unverified", "label": "Image capability unknown",
                "detail": "The provider catalog did not declare input modalities."}
    if "image" not in modalities:
        return {"state": "no_image", "label": "Image input unsupported",
                "detail": "This model does not declare image input and is blocked for visual tasks."}

    if model.provider == "OpenRouter":
        account = openrouter_account(key, model.base_url)
        if not account.get("ok"):
            return {"state": "unverified", "label": "Connection not verified",
                    "detail": account.get("error", "Could not verify the API connection.")}
        if account.get("ok"):
            remaining = account.get("free_daily_remaining")
            pricing = catalog_entry.get("pricing") or {}
            is_free = str(pricing.get("prompt")) == "0"
            if remaining == 0 and is_free:
                return {"state": "quota_exhausted", "label": "Key valid · daily quota exhausted",
                        "detail": (f"Free-model requests used "
                                   f"{account.get('free_daily_used')}/"
                                   f"{account.get('free_daily_limit')} today. "
                                   "Resets on the provider schedule; add credits to raise it."),
                        "account": account}
            return {"state": "ready", "label": "Key valid · reachable",
                    "detail": (f"Remaining free requests: {remaining}"
                               if remaining is not None else "Connected via OpenRouter."),
                    "account": account}

    return {"state": "ready", "label": "Key present", "detail": "Not probed beyond key presence."}


def format_reset(epoch_seconds: float | None) -> str:
    if not epoch_seconds:
        return ""
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).astimezone().strftime(
        "%Y-%m-%d %H:%M %Z")