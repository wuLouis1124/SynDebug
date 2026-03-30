from __future__ import annotations

import os

from util.env_loader import load_project_env


load_project_env(override=False)


def resolve_base_model_name(model_name: str | None = None) -> str:
    chosen = model_name or os.getenv("OPENAI_MODEL") or os.getenv("MODEL_NAME")
    chosen = str(chosen or "").strip()
    if not chosen:
        raise RuntimeError("Missing model name and OPENAI_MODEL / MODEL_NAME")
    return chosen


def resolve_litellm_model_name(model_name: str | None = None) -> str:
    chosen = resolve_base_model_name(model_name)
    if "/" in chosen:
        return chosen

    # Record/replay use LiteLLM. When the project is configured through the same
    # OpenAI-compatible env vars as CHIEF, a bare model name should resolve
    # automatically without requiring users to manually prepend `openai/`.
    if os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE"):
        return f"openai/{chosen}"

    provider = str(os.getenv("LITELLM_DEFAULT_PROVIDER") or "").strip()
    if provider:
        return f"{provider}/{chosen}"
    return chosen


def get_litellm_openai_compat_kwargs() -> dict[str, str]:
    kwargs: dict[str, str] = {}
    api_key = str(os.getenv("OPENAI_API_KEY") or "").strip()
    if api_key:
        kwargs["api_key"] = api_key

    base_url = str(
        os.getenv("OPENAI_API_BASE")
        or os.getenv("OPENAI_BASE_URL")
        or ""
    ).strip()
    if base_url:
        kwargs["base_url"] = base_url
    return kwargs
