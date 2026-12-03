from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

_SECRET_PATTERN = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{10,}|gsk_[A-Za-z0-9_\-]{10,})\b")
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


class LLMError(Exception):
    """Base exception for all LLM provider errors."""


class LLMConfigurationError(LLMError):
    """Raised when provider/model configuration or API key setup is invalid."""


class LLMAPIError(LLMError):
    """Raised when an upstream LLM API request fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMTimeoutError(LLMAPIError):
    """Raised when an LLM API request times out."""


class LLMResponseFormatError(LLMError):
    """Raised when an LLM response is not valid or does not match expected JSON structure."""


def sanitize_error_message(message: str, secrets_to_redact: Sequence[str] = ()) -> str:
    """Remove any API keys or bearer-like tokens from error messages before surfacing or logging."""
    cleaned = str(message)
    for secret in secrets_to_redact:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _SECRET_PATTERN.sub("[REDACTED]", cleaned)
    return cleaned


@dataclass(frozen=True)
class LLMResponse:
    """Provider-independent structured response returned by all LLM adapters."""

    data: dict[str, Any]
    raw_text: str
    provider: str
    model: str
    usage: dict[str, Any] | None = None


def parse_structured_json_response(
    raw_text: str,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse and locally validate a structured JSON object returned by an LLM."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMResponseFormatError("LLM returned an empty response.")

    candidate = raw_text.strip()
    fence_match = _CODE_FENCE_RE.match(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMResponseFormatError(
            f"LLM returned invalid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno})."
        ) from exc

    if not isinstance(parsed, dict):
        raise LLMResponseFormatError(
            f"Expected a JSON object from LLM, got {type(parsed).__name__}."
        )

    if response_schema and isinstance(response_schema, dict):
        required_keys = response_schema.get("required")
        if isinstance(required_keys, list):
            missing = [k for k in required_keys if isinstance(k, str) and k not in parsed]
            if missing:
                raise LLMResponseFormatError(
                    f"LLM JSON response is missing required field(s): {', '.join(missing)}."
                )

    return parsed


class BaseLLMProvider(ABC):
    """Abstract provider-independent interface for structured LLM generation."""

    provider_name: str

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_schema: dict[str, Any],
        *,
        schema_name: str = "structured_response",
        system_prompt: str = "",
        temperature: float | None = None,
        timeout_seconds: float = 45.0,
    ) -> LLMResponse:
        """Send a prompt and return a locally validated structured JSON response."""

    def list_available_models(self, *, timeout_seconds: float = 10.0) -> list[str]:
        """Optionally query the provider's API for available model IDs."""
        return []
