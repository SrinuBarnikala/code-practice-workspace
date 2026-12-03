from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from services.llm.base_provider import LLMConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

PROVIDER_OPENAI = "openai"
PROVIDER_GROQ = "groq"

DEFAULT_PROVIDER = PROVIDER_OPENAI

_VALID_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/\-]{1,127}$")

# Prefixes that clearly belong to another provider so cross-provider mistakes are caught early.
_OPENAI_DISALLOWED_PREFIXES = (
    "openai/",
    "llama-",
    "llama3-",
    "mixtral-",
    "gemma",
    "qwen/",
    "meta-llama/",
    "deepseek-",
    "moonshotai/",
)
_GROQ_DISALLOWED_PREFIXES = (
    "gpt-3.5",
    "gpt-4",
    "gpt-5",
    "gpt-6",
    "o1",
    "o3",
    "o4",
    "chatgpt-",
)


@dataclass(frozen=True)
class ModelSpec:
    """Describes a configured or discovered model for a specific LLM provider."""

    id: str
    label: str
    provider: str
    supports_json_schema: bool = True
    supports_temperature: bool = True
    description: str = ""
    is_custom: bool = False


@dataclass(frozen=True)
class ProviderSpec:
    """Describes a supported LLM provider and its default model registry."""

    name: str
    label: str
    api_key_env: str
    base_url: str
    default_model: str
    models: tuple[ModelSpec, ...]


OPENAI_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="gpt-6-luna",
        label="GPT-6 Luna (gpt-6-luna)",
        provider=PROVIDER_OPENAI,
        supports_json_schema=True,
        supports_temperature=False,
        description="Fast OpenAI GPT-6 reasoning model with native Structured Outputs.",
    ),
    ModelSpec(
        id="gpt-4o-mini",
        label="GPT-4o mini (gpt-4o-mini)",
        provider=PROVIDER_OPENAI,
        supports_json_schema=True,
        supports_temperature=True,
        description="Cost-effective OpenAI model with native Structured Outputs.",
    ),
    ModelSpec(
        id="gpt-4o",
        label="GPT-4o (gpt-4o)",
        provider=PROVIDER_OPENAI,
        supports_json_schema=True,
        supports_temperature=True,
        description="Capable OpenAI general model with native Structured Outputs.",
    ),
    ModelSpec(
        id="gpt-4.1-mini",
        label="GPT-4.1 mini (gpt-4.1-mini)",
        provider=PROVIDER_OPENAI,
        supports_json_schema=True,
        supports_temperature=True,
        description="Balanced OpenAI model for coding and structured extraction.",
    ),
    ModelSpec(
        id="gpt-4.1",
        label="GPT-4.1 (gpt-4.1)",
        provider=PROVIDER_OPENAI,
        supports_json_schema=True,
        supports_temperature=True,
        description="High-accuracy OpenAI model for complex coding tasks.",
    ),
)

GROQ_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="openai/gpt-oss-20b",
        label="OpenAI GPT-OSS 20B (openai/gpt-oss-20b)",
        provider=PROVIDER_GROQ,
        supports_json_schema=True,
        supports_temperature=True,
        description="Fast OpenAI GPT-OSS 20B model hosted on Groq with Structured Outputs.",
    ),
    ModelSpec(
        id="openai/gpt-oss-120b",
        label="OpenAI GPT-OSS 120B (openai/gpt-oss-120b)",
        provider=PROVIDER_GROQ,
        supports_json_schema=True,
        supports_temperature=True,
        description="Higher-capacity OpenAI GPT-OSS 120B model hosted on Groq with Structured Outputs.",
    ),
    ModelSpec(
        id="llama-3.3-70b-versatile",
        label="Llama 3.3 70B Versatile (llama-3.3-70b-versatile)",
        provider=PROVIDER_GROQ,
        supports_json_schema=False,
        supports_temperature=True,
        description="General-purpose Groq Llama 3.3 model (uses JSON Object mode).",
    ),
)

PROVIDER_REGISTRY: dict[str, ProviderSpec] = {
    PROVIDER_OPENAI: ProviderSpec(
        name=PROVIDER_OPENAI,
        label="OpenAI",
        api_key_env="OPENAI_API_KEY",
        base_url="https://api.openai.com/v1",
        default_model="gpt-6-luna",
        models=OPENAI_MODELS,
    ),
    PROVIDER_GROQ: ProviderSpec(
        name=PROVIDER_GROQ,
        label="Groq",
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        default_model="openai/gpt-oss-20b",
        models=GROQ_MODELS,
    ),
}

_PROVIDER_MODELS_ENV: dict[str, str] = {
    PROVIDER_OPENAI: "LLM_OPENAI_MODELS",
    PROVIDER_GROQ: "LLM_GROQ_MODELS",
}


def _read_dotenv_file(env_path: Path | None = None) -> dict[str, str]:
    """Read key=value pairs from a local .env file without mutating os.environ."""
    target = env_path if env_path is not None else DEFAULT_ENV_PATH
    if not target.is_file():
        return {}
    values: dict[str, str] = {}
    try:
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export ") :].strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key:
                values[key] = val
    except OSError:
        return {}
    return values


def get_env_value(key: str, *, env_path: Path | None = None) -> str | None:
    """Return an environment variable value, falling back to local .env if unset."""
    direct = os.environ.get(key)
    if direct is not None and direct.strip():
        return direct.strip()
    dotenv_vals = _read_dotenv_file(env_path=env_path)
    from_file = dotenv_vals.get(key)
    if from_file is not None and from_file.strip():
        return from_file.strip()
    return None


def list_providers() -> list[ProviderSpec]:
    """Return all registered LLM providers in display order."""
    return list(PROVIDER_REGISTRY.values())


def is_valid_provider(provider_name: str) -> bool:
    return (provider_name or "").strip().lower() in PROVIDER_REGISTRY


def get_provider_spec(provider_name: str) -> ProviderSpec:
    normalized = (provider_name or "").strip().lower()
    if normalized not in PROVIDER_REGISTRY:
        supported = ", ".join(PROVIDER_REGISTRY.keys())
        raise LLMConfigurationError(
            f"Unsupported LLM provider '{provider_name}'. Supported providers: {supported}."
        )
    return PROVIDER_REGISTRY[normalized]


def _infer_model_capabilities(provider_name: str, model_id: str) -> tuple[bool, bool]:
    """Infer (supports_json_schema, supports_temperature) for custom/discovered models."""
    lower = model_id.lower()
    if provider_name == PROVIDER_OPENAI:
        is_reasoning = lower.startswith(("gpt-6", "o1", "o3", "o4"))
        return True, not is_reasoning
    if provider_name == PROVIDER_GROQ:
        supports_schema = lower.startswith(("openai/gpt-oss-", "meta-llama/llama-4-"))
        return supports_schema, True
    return True, True


def get_models_for_provider(
    provider_name: str,
    *,
    discovered_models: Sequence[str] | None = None,
    env_path: Path | None = None,
) -> list[ModelSpec]:
    """Return configured models for a provider, merging optional env overrides and discovered IDs."""
    spec = get_provider_spec(provider_name)
    by_id: dict[str, ModelSpec] = {m.id: m for m in spec.models}

    # Optional comma-separated extra model IDs via environment (e.g. LLM_OPENAI_MODELS).
    env_key = _PROVIDER_MODELS_ENV.get(spec.name)
    if env_key:
        extra_raw = get_env_value(env_key, env_path=env_path)
        if extra_raw:
            for item in extra_raw.split(","):
                mid = item.strip()
                if mid and mid not in by_id and _is_model_id_compatible(spec.name, mid):
                    supports_schema, supports_temp = _infer_model_capabilities(spec.name, mid)
                    by_id[mid] = ModelSpec(
                        id=mid,
                        label=f"{mid} (configured)",
                        provider=spec.name,
                        supports_json_schema=supports_schema,
                        supports_temperature=supports_temp,
                    )

    if discovered_models:
        for raw_id in discovered_models:
            mid = (raw_id or "").strip()
            if mid and mid not in by_id and _is_model_id_compatible(spec.name, mid):
                supports_schema, supports_temp = _infer_model_capabilities(spec.name, mid)
                by_id[mid] = ModelSpec(
                    id=mid,
                    label=f"{mid} (discovered)",
                    provider=spec.name,
                    supports_json_schema=supports_schema,
                    supports_temperature=supports_temp,
                )

    return list(by_id.values())


def get_model_spec(
    provider_name: str,
    model_name: str,
    *,
    env_path: Path | None = None,
) -> ModelSpec:
    """Return the ModelSpec for a known model or synthesize one for a valid custom model ID."""
    spec = get_provider_spec(provider_name)
    clean_model = validate_model_for_provider(spec.name, model_name, allow_custom=True)
    for m in get_models_for_provider(spec.name, env_path=env_path):
        if m.id == clean_model:
            return m
    supports_schema, supports_temp = _infer_model_capabilities(spec.name, clean_model)
    return ModelSpec(
        id=clean_model,
        label=f"{clean_model} (custom)",
        provider=spec.name,
        supports_json_schema=supports_schema,
        supports_temperature=supports_temp,
        is_custom=True,
    )


def _is_model_id_compatible(provider_name: str, model_id: str) -> bool:
    if not _VALID_MODEL_ID_RE.match(model_id):
        return False
    lower = model_id.lower()
    if provider_name == PROVIDER_OPENAI:
        return not lower.startswith(_OPENAI_DISALLOWED_PREFIXES)
    if provider_name == PROVIDER_GROQ:
        return not lower.startswith(_GROQ_DISALLOWED_PREFIXES)
    return True


def validate_model_for_provider(
    provider_name: str,
    model_name: str,
    *,
    allow_custom: bool = True,
    env_path: Path | None = None,
) -> str:
    """Validate that `model_name` is non-empty and compatible with `provider_name`."""
    spec = get_provider_spec(provider_name)
    clean_model = (model_name or "").strip()
    if not clean_model:
        raise LLMConfigurationError(
            f"Model name cannot be empty for provider '{spec.label}'."
        )

    if not _VALID_MODEL_ID_RE.match(clean_model):
        raise LLMConfigurationError(
            f"Model ID '{clean_model}' contains invalid characters."
        )

    if not _is_model_id_compatible(spec.name, clean_model):
        raise LLMConfigurationError(
            f"Model '{clean_model}' is not compatible with provider '{spec.label}'. "
            f"Please choose a valid {spec.label} model ID."
        )

    if not allow_custom:
        known_ids = {m.id for m in get_models_for_provider(spec.name, env_path=env_path)}
        if clean_model not in known_ids:
            raise LLMConfigurationError(
                f"Model '{clean_model}' is not in the configured model registry for '{spec.label}'."
            )

    return clean_model


def get_api_key(provider_name: str, *, env_path: Path | None = None) -> str | None:
    """Return the configured API key for `provider_name` from env/.env, or None if unset."""
    spec = get_provider_spec(provider_name)
    return get_env_value(spec.api_key_env, env_path=env_path)


def is_api_key_configured(provider_name: str, *, env_path: Path | None = None) -> bool:
    """Return True if an API key is configured for `provider_name` (never returns the key)."""
    return bool(get_api_key(provider_name, env_path=env_path))


def get_default_provider_and_model(*, env_path: Path | None = None) -> tuple[str, str]:
    """Resolve initial default (provider, model) from env vars or registry defaults."""
    env_provider = (get_env_value("LLM_PROVIDER", env_path=env_path) or "").strip().lower()
    provider = env_provider if env_provider in PROVIDER_REGISTRY else DEFAULT_PROVIDER
    spec = get_provider_spec(provider)

    env_model = (get_env_value("LLM_MODEL", env_path=env_path) or "").strip()
    if env_model:
        try:
            validated = validate_model_for_provider(provider, env_model, allow_custom=True, env_path=env_path)
            return provider, validated
        except LLMConfigurationError:
            pass

    return provider, spec.default_model
