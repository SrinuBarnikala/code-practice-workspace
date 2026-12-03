from __future__ import annotations

from pathlib import Path
from typing import Callable

import requests

from services.llm.base_provider import BaseLLMProvider, LLMConfigurationError
from services.llm.groq_provider import GroqProvider
from services.llm.model_registry import (
    PROVIDER_GROQ,
    PROVIDER_OPENAI,
    get_api_key,
    get_provider_spec,
    validate_model_for_provider,
)
from services.llm.openai_provider import OpenAIProvider


def get_llm_provider(
    provider_name: str,
    model_name: str,
    *,
    allow_custom_model: bool = True,
    api_key: str | None = None,
    env_path: Path | None = None,
    http_post: Callable[..., requests.Response] | None = None,
    http_get: Callable[..., requests.Response] | None = None,
) -> BaseLLMProvider:
    """Validate provider/model compatibility and return the configured provider adapter.

    Never silently switches providers if an API key is missing.
    """
    spec = get_provider_spec(provider_name)
    validated_model = validate_model_for_provider(
        spec.name,
        model_name,
        allow_custom=allow_custom_model,
        env_path=env_path,
    )

    resolved_key = api_key if api_key is not None else get_api_key(spec.name, env_path=env_path)
    if not resolved_key or not resolved_key.strip():
        raise LLMConfigurationError(
            f"{spec.label} API key is missing. Please set the {spec.api_key_env} "
            f"environment variable (or add it to a local .env file) to use {spec.label}."
        )

    if spec.name == PROVIDER_OPENAI:
        return OpenAIProvider(
            model_name=validated_model,
            api_key=resolved_key,
            http_post=http_post,
            http_get=http_get,
        )
    if spec.name == PROVIDER_GROQ:
        return GroqProvider(
            model_name=validated_model,
            api_key=resolved_key,
            http_post=http_post,
            http_get=http_get,
        )

    raise LLMConfigurationError(f"No provider adapter registered for '{spec.name}'.")


def discover_provider_models(
    provider_name: str,
    *,
    api_key: str | None = None,
    env_path: Path | None = None,
    timeout_seconds: float = 10.0,
    http_get: Callable[..., requests.Response] | None = None,
) -> list[str]:
    """Query the selected provider's /models endpoint for live model IDs."""
    spec = get_provider_spec(provider_name)
    provider = get_llm_provider(
        provider_name=spec.name,
        model_name=spec.default_model,
        api_key=api_key,
        env_path=env_path,
        http_get=http_get,
    )
    return provider.list_available_models(timeout_seconds=timeout_seconds)
