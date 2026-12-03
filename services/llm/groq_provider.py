from __future__ import annotations

import json
from typing import Any, Callable

import requests

from services.llm.base_provider import (
    BaseLLMProvider,
    LLMAPIError,
    LLMConfigurationError,
    LLMResponse,
    LLMResponseFormatError,
    LLMTimeoutError,
    parse_structured_json_response,
    sanitize_error_message,
)
from services.llm.model_registry import (
    PROVIDER_GROQ,
    get_model_spec,
    get_provider_spec,
)


def _extract_error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str) and err:
                return err
    except ValueError:
        pass
    text = (response.text or "").strip()
    return text[:300] if text else f"HTTP {response.status_code}"


class GroqProvider(BaseLLMProvider):
    """Groq API adapter handling model-specific structured output capabilities."""

    provider_name = PROVIDER_GROQ

    def __init__(
        self,
        model_name: str,
        api_key: str,
        *,
        base_url: str | None = None,
        http_post: Callable[..., requests.Response] | None = None,
        http_get: Callable[..., requests.Response] | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise LLMConfigurationError(
                "Groq API key is not configured. Set the GROQ_API_KEY environment variable."
            )
        super().__init__(model_name=model_name)
        self._api_key = api_key.strip()
        spec = get_provider_spec(PROVIDER_GROQ)
        self._base_url = (base_url or spec.base_url).rstrip("/")
        self._model_spec = get_model_spec(PROVIDER_GROQ, model_name)
        self._http_post = http_post or requests.post
        self._http_get = http_get or requests.get

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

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
        effective_system = system_prompt.strip()
        if self._model_spec.supports_json_schema:
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": response_schema,
                },
            }
        else:
            # Groq models without strict json_schema support use json_object mode
            # with explicit schema guidance in the system prompt, plus local validation.
            response_format = {"type": "json_object"}
            schema_instruction = (
                "You must respond with a single valid JSON object matching this JSON Schema:\n"
                + json.dumps(response_schema, separators=(",", ":"))
            )
            effective_system = (
                f"{effective_system}\n\n{schema_instruction}"
                if effective_system
                else schema_instruction
            )

        messages: list[dict[str, str]] = []
        if effective_system:
            messages.append({"role": "system", "content": effective_system})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "response_format": response_format,
        }
        if temperature is not None and self._model_spec.supports_temperature:
            payload["temperature"] = float(temperature)

        url = f"{self._base_url}/chat/completions"
        try:
            response = self._http_post(
                url,
                headers=self._headers(),
                json=payload,
                timeout=timeout_seconds,
            )
        except requests.Timeout as exc:
            raise LLMTimeoutError(
                f"Groq request timed out after {timeout_seconds:g}s for model '{self.model_name}'."
            ) from exc
        except requests.RequestException as exc:
            safe_msg = sanitize_error_message(str(exc), (self._api_key,))
            raise LLMAPIError(f"Groq network error: {safe_msg}") from exc

        if response.status_code >= 400:
            detail = sanitize_error_message(_extract_error_detail(response), (self._api_key,))
            raise LLMAPIError(
                f"Groq API error ({response.status_code}): {detail}",
                status_code=response.status_code,
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise LLMResponseFormatError("Groq returned a non-JSON HTTP response body.") from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise LLMResponseFormatError("Groq response did not contain any choices.")

        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise LLMResponseFormatError("Groq response choice did not contain a message object.")

        refusal = message.get("refusal")
        if refusal:
            safe_refusal = sanitize_error_message(str(refusal), (self._api_key,))
            raise LLMAPIError(f"Groq refused the request: {safe_refusal}")

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseFormatError("Groq returned an empty message content.")

        parsed_data = parse_structured_json_response(content, response_schema=response_schema)
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else None

        return LLMResponse(
            data=parsed_data,
            raw_text=content,
            provider=self.provider_name,
            model=str(body.get("model") or self.model_name),
            usage=usage,
        )

    def list_available_models(self, *, timeout_seconds: float = 10.0) -> list[str]:
        url = f"{self._base_url}/models"
        try:
            response = self._http_get(
                url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=timeout_seconds,
            )
        except requests.Timeout as exc:
            raise LLMTimeoutError("Groq model discovery timed out.") from exc
        except requests.RequestException as exc:
            safe_msg = sanitize_error_message(str(exc), (self._api_key,))
            raise LLMAPIError(f"Groq model discovery failed: {safe_msg}") from exc

        if response.status_code >= 400:
            detail = sanitize_error_message(_extract_error_detail(response), (self._api_key,))
            raise LLMAPIError(
                f"Groq model discovery error ({response.status_code}): {detail}",
                status_code=response.status_code,
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise LLMResponseFormatError("Groq model list returned invalid JSON.") from exc

        items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(items, list):
            return []

        model_ids: list[str] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or "").strip()
            if not mid:
                continue
            lower = mid.lower()
            if not any(skip in lower for skip in ("whisper", "tts", "guard", "prompt-guard")):
                model_ids.append(mid)
        return sorted(set(model_ids))
