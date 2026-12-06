"""Shared Streamlit helpers: theme, styling, and session utilities."""

from __future__ import annotations

import json

import streamlit as st

from config import IMAGE_CATEGORIES, VISUAL_CHALLENGES, PRIMARY_MODEL, api_key_for, TASK_DIR

ACCENT = "#22d3ee"
ACCENT_2 = "#3b82f6"


def inject_theme() -> None:
    st.markdown(
        """
<style>
:root { --rv-bg:#080c12; --rv-panel:#0f1620; --rv-line:#1c2733; --rv-accent:#22d3ee; }
.stApp { background: radial-gradient(1200px 600px at 15% -10%, #10202b 0%, #080c12 55%); }
section[data-testid="stSidebar"] { background:#0a1017; border-right:1px solid var(--rv-line); }
.hero {
  border:1px solid var(--rv-line);
  background:linear-gradient(135deg, rgba(34,211,238,.10), rgba(59,130,246,.05));
  border-radius:14px; padding:22px 26px; margin-bottom:18px;
}
.hero h1 { margin:0; font-size:1.85rem; letter-spacing:.4px;
  background:linear-gradient(90deg,#22d3ee,#60a5fa); -webkit-background-clip:text;
  -webkit-text-fill-color:transparent; }
.hero p { color:#8ea3b8; margin:.4rem 0 0; font-size:.95rem; }
.card { border:1px solid var(--rv-line); background:#0f1620; border-radius:12px;
  padding:16px 18px; }
.metric { font-size:1.7rem; font-weight:700; color:#e6f4ff; }
.metric-label { font-size:.75rem; letter-spacing:.12em; text-transform:uppercase;
  color:#64809b; }
.chip { display:inline-block; padding:.15rem .55rem; border-radius:999px;
  border:1px solid #1f3b4d; background:#0c1a24; color:#7fd8ea; font-size:.72rem; }
.pass { color:#34d399; font-weight:600; }
.fail { color:#f87171; font-weight:600; }
code { color:#9ae6f5; }
div[data-testid="stMetricValue"] { color:#e6f4ff; }
</style>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value, hint: str = "") -> None:
    st.markdown(
        f'<div class="card"><div class="metric-label">{label}</div>'
        f'<div class="metric">{value}</div>'
        f'<div style="color:#64809b;font-size:.78rem">{hint}</div></div>',
        unsafe_allow_html=True,
    )


def labelize(value: str) -> str:
    return value.replace("_", " ").title()


def category_options() -> list[str]:
    return [labelize(c) for c in IMAGE_CATEGORIES]


def category_from_label(label: str) -> str:
    return label.lower().replace(" ", "_")


def challenge_from_label(label: str) -> str:
    return label.lower().replace(" ", "_")


def load_task_dataset() -> list[dict]:
    path = TASK_DIR / "tasks.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def model_key_present() -> bool:
    return bool(api_key_for(PRIMARY_MODEL))


def provider_and_model(model) -> None:
    """Show the provider and the exact model ID as two separate facts."""
    st.markdown(f"**AI provider:** {getattr(model, 'provider', 'unknown')}")
    st.markdown(f"**Exact model ID:** `{getattr(model, 'model_id', 'unknown')}`")


def record_model_api_status(model_id: str, success: bool, detail: str = "") -> None:
    """Remember the result of a real model request for this Streamlit session."""
    st.session_state[f"_model_api_status_{model_id}"] = {
        "success": success,
        "detail": detail,
    }


def model_config_panel(model) -> dict:
    """Render a presentation-safe model summary and collapsed technical details."""
    config = getattr(model, "config", None)
    if config is None:
        st.markdown("#### Model configuration")
        with st.container(border=True):
            st.markdown("**AI provider**")
            st.write(getattr(model, "provider", "unknown"))
            st.markdown("**Exact model ID**")
            st.code(getattr(model, "model_id", "unknown"))
            st.markdown("**Model display name**")
            st.write(getattr(model, "label", "unknown"))
            st.markdown("**Visual input capabilities**")
            st.write("Not applicable in DEMO mode")
            st.markdown("**API connection status**")
            st.write("Not tested — DEMO makes no API request")
        return {"status": {"state": "demo", "label": "DEMO"}}

    from modules.api_status import openrouter_catalog

    catalog = openrouter_catalog([config.model_id], config.base_url)
    entry = catalog.get(config.model_id)
    modalities = (entry or {}).get("input_modalities") or []
    api_test = st.session_state.get(f"_model_api_status_{config.model_id}")
    if not api_key_for(config):
        connection_status = "NOT CONFIGURED"
        status_detail = "Configure an OpenRouter API key in local environment or Streamlit secrets."
    elif api_test is None:
        connection_status = "NOT TESTED"
        status_detail = "No successful model request has been recorded in this session."
    elif api_test["success"]:
        connection_status = "API RESPONDED"
        status_detail = api_test["detail"] or "A live model request returned a response."
    else:
        connection_status = "NOT VERIFIED"
        status_detail = api_test["detail"] or "The last live model request did not succeed."
    status_class = "pass" if connection_status == "API RESPONDED" else "fail"

    st.markdown("#### Model configuration")
    with st.container(border=True):
        provider_col, id_col = st.columns([1, 2])
        with provider_col:
            st.caption("AI provider")
            st.markdown(f"**{config.provider}**")
            st.caption("Model display name")
            st.markdown(f"**{config.label}**")
        with id_col:
            st.caption("Exact model ID")
            st.code(config.model_id, language=None)
            st.caption("Model capability")
            st.write("Vision-language model")

        st.caption("Verified visual input capabilities")
        if entry is None:
            st.warning("OpenRouter catalog unavailable; image capability is not verified.")
        elif "image" not in modalities:
            st.error("OpenRouter catalog does not declare image input for this model.")
        else:
            st.success("Image input verified by the OpenRouter model catalog.")
            st.write(", ".join(modalities))

        st.caption("API connection status")
        st.markdown(f'<span class="{status_class}">{connection_status}</span>',
                    unsafe_allow_html=True)
        st.caption(status_detail)

    with st.expander("Technical Details", expanded=False):
        details = [
            ("API base URL", config.base_url),
            ("API key configuration variable", config.api_key_env),
            ("API key configured", "yes" if api_key_for(config) else "no"),
            ("Catalog model name", (entry or {}).get("name") or "unavailable"),
            ("Catalog input modalities", ", ".join(modalities) or "not declared"),
            ("Provider response test", api_test["detail"] if api_test else "not tested"),
        ]
        if entry and entry.get("context_length"):
            details.append(("Catalog context length", entry["context_length"]))
        st.dataframe(
            [{"Technical detail": label, "Value": value} for label, value in details],
            width="stretch", hide_index=True,
        )
    return {
        "status": {
            "state": connection_status.lower().replace(" ", "_"),
            "label": connection_status,
            "detail": status_detail,
        },
        "catalog_entry": entry,
    }