from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import requests

from database.db import db_session, init_db
from services import question_service as qs
from services.llm import (
    GroqProvider,
    LLMAPIError,
    LLMConfigurationError,
    LLMResponseFormatError,
    LLMTimeoutError,
    OpenAIProvider,
    PROVIDER_GROQ,
    PROVIDER_OPENAI,
    discover_provider_models,
    get_default_provider_and_model,
    get_llm_provider,
    get_models_for_provider,
    get_provider_spec,
    is_api_key_configured,
    sanitize_error_message,
    validate_model_for_provider,
)

SAMPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "difficulty": {"type": "string"},
    },
    "required": ["title", "difficulty"],
    "additionalProperties": False,
}


class _MockResponse:
    def __init__(self, status_code: int = 200, json_body: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._json_body = json_body
        self.text = text if text else (json.dumps(json_body) if json_body is not None else "")

    def json(self) -> Any:
        if self._json_body is None:
            raise ValueError("No JSON body")
        return self._json_body


class TestModelRegistryAndValidation(unittest.TestCase):
    def test_openai_and_groq_defaults_and_models(self) -> None:
        openai_spec = get_provider_spec(PROVIDER_OPENAI)
        groq_spec = get_provider_spec(PROVIDER_GROQ)

        self.assertEqual(openai_spec.default_model, "gpt-6-luna")
        self.assertIn("gpt-6-luna", [m.id for m in openai_spec.models])
        self.assertIn("gpt-4o-mini", [m.id for m in openai_spec.models])

        self.assertEqual(groq_spec.default_model, "openai/gpt-oss-20b")
        groq_ids = [m.id for m in groq_spec.models]
        self.assertIn("openai/gpt-oss-20b", groq_ids)
        self.assertIn("openai/gpt-oss-120b", groq_ids)

    def test_cross_provider_model_validation_rejects_mismatches(self) -> None:
        # Groq models must be rejected under OpenAI
        with self.assertRaises(LLMConfigurationError):
            validate_model_for_provider(PROVIDER_OPENAI, "openai/gpt-oss-20b")
        with self.assertRaises(LLMConfigurationError):
            validate_model_for_provider(PROVIDER_OPENAI, "llama-3.3-70b-versatile")

        # OpenAI native models must be rejected under Groq
        with self.assertRaises(LLMConfigurationError):
            validate_model_for_provider(PROVIDER_GROQ, "gpt-6-luna")
        with self.assertRaises(LLMConfigurationError):
            validate_model_for_provider(PROVIDER_GROQ, "gpt-4o-mini")

        # Valid custom models are accepted when allow_custom=True
        self.assertEqual(
            validate_model_for_provider(PROVIDER_OPENAI, "gpt-4.1-nano", allow_custom=True),
            "gpt-4.1-nano",
        )
        # Rejected when allow_custom=False
        with self.assertRaises(LLMConfigurationError):
            validate_model_for_provider(PROVIDER_OPENAI, "gpt-4.1-nano", allow_custom=False)

    def test_unsupported_provider_raises_configuration_error(self) -> None:
        with self.assertRaises(LLMConfigurationError):
            get_provider_spec("nonexistent-provider")

    def test_env_and_dotenv_key_detection_without_overwriting_os_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                'OPENAI_API_KEY="sk-dotenv-test-key-123456"\nLLM_PROVIDER=groq\nLLM_MODEL=openai/gpt-oss-120b\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(is_api_key_configured(PROVIDER_OPENAI, env_path=env_file))
                self.assertFalse(is_api_key_configured(PROVIDER_GROQ, env_path=env_file))
                prov, mod = get_default_provider_and_model(env_path=env_file)
                self.assertEqual((prov, mod), (PROVIDER_GROQ, "openai/gpt-oss-120b"))

    def test_models_registry_merges_discovered_models(self) -> None:
        models = get_models_for_provider(
            PROVIDER_GROQ,
            discovered_models=["qwen/qwen3-32b", "openai/gpt-oss-20b"],
        )
        ids = [m.id for m in models]
        self.assertEqual(ids.count("openai/gpt-oss-20b"), 1)
        self.assertIn("qwen/qwen3-32b", ids)


class TestOpenAIProvider(unittest.TestCase):
    def test_openai_gpt_6_luna_structured_output_omits_temperature(self) -> None:
        captured: dict[str, Any] = {}

        def fake_post(url: str, headers: dict, json: dict, timeout: float) -> _MockResponse:
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = json
            captured["timeout"] = timeout
            return _MockResponse(
                200,
                {
                    "model": "gpt-6-luna",
                    "choices": [
                        {
                            "message": {
                                "content": '{"title": "Two Sum", "difficulty": "Easy"}'
                            }
                        }
                    ],
                    "usage": {"total_tokens": 42},
                },
            )

        provider = get_llm_provider(
            PROVIDER_OPENAI,
            "gpt-6-luna",
            api_key="sk-test-openai-secret-999999",
            http_post=fake_post,
        )
        self.assertIsInstance(provider, OpenAIProvider)

        res = provider.generate_structured(
            prompt="Generate Two Sum",
            response_schema=SAMPLE_SCHEMA,
            schema_name="problem_schema",
            system_prompt="Return structured JSON.",
            temperature=0.2,
            timeout_seconds=30.0,
        )

        self.assertEqual(captured["url"], "https://api.openai.com/v1/chat/completions")
        self.assertEqual(captured["payload"]["model"], "gpt-6-luna")
        self.assertEqual(captured["payload"]["response_format"]["type"], "json_schema")
        self.assertTrue(captured["payload"]["response_format"]["json_schema"]["strict"])
        # Reasoning model gpt-6-luna must omit temperature
        self.assertNotIn("temperature", captured["payload"])

        self.assertEqual(res.provider, PROVIDER_OPENAI)
        self.assertEqual(res.model, "gpt-6-luna")
        self.assertEqual(res.data, {"title": "Two Sum", "difficulty": "Easy"})
        self.assertEqual(res.usage, {"total_tokens": 42})

    def test_openai_gpt_4o_mini_includes_temperature(self) -> None:
        captured: dict[str, Any] = {}

        def fake_post(url: str, headers: dict, json: dict, timeout: float) -> _MockResponse:
            captured["payload"] = json
            return _MockResponse(
                200,
                {"choices": [{"message": {"content": '{"title": "Palindrome", "difficulty": "Easy"}'}}]},
            )

        provider = get_llm_provider(
            PROVIDER_OPENAI,
            "gpt-4o-mini",
            api_key="sk-test-openai-secret-999999",
            http_post=fake_post,
        )
        provider.generate_structured("Generate", SAMPLE_SCHEMA, temperature=0.1)
        self.assertEqual(captured["payload"]["temperature"], 0.1)

    def test_openai_errors_timeout_invalid_json_and_secret_redaction(self) -> None:
        secret_key = "sk-super-secret-value-1234567890"

        # 1. Timeout
        def raise_timeout(*args: Any, **kwargs: Any) -> _MockResponse:
            raise requests.Timeout("timed out")

        p_timeout = get_llm_provider(PROVIDER_OPENAI, "gpt-6-luna", api_key=secret_key, http_post=raise_timeout)
        with self.assertRaises(LLMTimeoutError):
            p_timeout.generate_structured("Hi", SAMPLE_SCHEMA)

        # 2. HTTP 401 with echoed secret must be redacted
        def unauthorized(*args: Any, **kwargs: Any) -> _MockResponse:
            return _MockResponse(401, {"error": {"message": f"Invalid key {secret_key}"}})

        p_auth = get_llm_provider(PROVIDER_OPENAI, "gpt-6-luna", api_key=secret_key, http_post=unauthorized)
        with self.assertRaises(LLMAPIError) as ctx:
            p_auth.generate_structured("Hi", SAMPLE_SCHEMA)
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertNotIn(secret_key, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

        # 3. Invalid JSON
        def bad_json(*args: Any, **kwargs: Any) -> _MockResponse:
            return _MockResponse(200, {"choices": [{"message": {"content": "{not valid json"}}]})

        p_bad = get_llm_provider(PROVIDER_OPENAI, "gpt-6-luna", api_key=secret_key, http_post=bad_json)
        with self.assertRaises(LLMResponseFormatError):
            p_bad.generate_structured("Hi", SAMPLE_SCHEMA)

        # 4. Missing required schema field
        def missing_field(*args: Any, **kwargs: Any) -> _MockResponse:
            return _MockResponse(200, {"choices": [{"message": {"content": '{"title": "Only Title"}'}}]})

        p_missing = get_llm_provider(PROVIDER_OPENAI, "gpt-6-luna", api_key=secret_key, http_post=missing_field)
        with self.assertRaises(LLMResponseFormatError):
            p_missing.generate_structured("Hi", SAMPLE_SCHEMA)

        # 5. Refusal
        def refusal(*args: Any, **kwargs: Any) -> _MockResponse:
            return _MockResponse(200, {"choices": [{"message": {"content": None, "refusal": "Policy refusal"}}]})

        p_ref = get_llm_provider(PROVIDER_OPENAI, "gpt-6-luna", api_key=secret_key, http_post=refusal)
        with self.assertRaises(LLMAPIError):
            p_ref.generate_structured("Hi", SAMPLE_SCHEMA)


class TestGroqProvider(unittest.TestCase):
    def test_groq_gpt_oss_uses_strict_json_schema(self) -> None:
        captured: dict[str, Any] = {}

        def fake_post(url: str, headers: dict, json: dict, timeout: float) -> _MockResponse:
            captured["url"] = url
            captured["payload"] = json
            return _MockResponse(
                200,
                {
                    "model": "openai/gpt-oss-20b",
                    "choices": [{"message": {"content": '{"title": "Reverse String", "difficulty": "Easy"}'}}],
                },
            )

        provider = get_llm_provider(
            PROVIDER_GROQ,
            "openai/gpt-oss-20b",
            api_key="gsk_test_groq_secret_1234567890",
            http_post=fake_post,
        )
        self.assertIsInstance(provider, GroqProvider)

        res = provider.generate_structured("Generate", SAMPLE_SCHEMA)
        self.assertEqual(captured["url"], "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(captured["payload"]["model"], "openai/gpt-oss-20b")
        self.assertEqual(captured["payload"]["response_format"]["type"], "json_schema")
        self.assertEqual(res.provider, PROVIDER_GROQ)
        self.assertEqual(res.data["title"], "Reverse String")

    def test_groq_llama_falls_back_to_json_object_mode(self) -> None:
        captured: dict[str, Any] = {}

        def fake_post(url: str, headers: dict, json: dict, timeout: float) -> _MockResponse:
            captured["payload"] = json
            return _MockResponse(
                200,
                {
                    "model": "llama-3.3-70b-versatile",
                    "choices": [{"message": {"content": '{"title": "Factorial", "difficulty": "Easy"}'}}],
                },
            )

        provider = get_llm_provider(
            PROVIDER_GROQ,
            "llama-3.3-70b-versatile",
            api_key="gsk_test_groq_secret_1234567890",
            http_post=fake_post,
        )
        res = provider.generate_structured("Generate", SAMPLE_SCHEMA)
        self.assertEqual(captured["payload"]["response_format"], {"type": "json_object"})
        # Schema instructions should be injected into system message
        self.assertEqual(captured["payload"]["messages"][0]["role"], "system")
        self.assertIn("JSON Schema", captured["payload"]["messages"][0]["content"])
        self.assertEqual(res.data["title"], "Factorial")

    def test_groq_missing_key_raises_clear_error_without_switching_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_env = Path(tmpdir) / ".env"
            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-only-openai-key-123456"}, clear=True):
                with self.assertRaises(LLMConfigurationError) as ctx:
                    get_llm_provider(PROVIDER_GROQ, "openai/gpt-oss-20b", env_path=empty_env)
                self.assertIn("GROQ_API_KEY", str(ctx.exception))
                self.assertNotIn("sk-only-openai-key", str(ctx.exception))

    def test_model_discovery_filters_non_chat_models(self) -> None:
        def fake_get(url: str, headers: dict, timeout: float) -> _MockResponse:
            return _MockResponse(
                200,
                {
                    "data": [
                        {"id": "openai/gpt-oss-20b"},
                        {"id": "openai/gpt-oss-120b"},
                        {"id": "whisper-large-v3"},
                        {"id": "llama-guard-3-8b"},
                    ]
                },
            )

        discovered = discover_provider_models(
            PROVIDER_GROQ,
            api_key="gsk_test_groq_secret_1234567890",
            http_get=fake_get,
        )
        self.assertEqual(discovered, ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])

    def test_sanitize_error_message_redacts_tokens(self) -> None:
        msg = sanitize_error_message("Failed with sk-abcdef1234567890 and gsk_9876543210abcdef")
        self.assertNotIn("sk-abcdef", msg)
        self.assertNotIn("gsk_987654", msg)


class TestLLMSettingsPersistence(unittest.TestCase):
    def test_persist_and_reload_provider_and_model_in_sqlite_without_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "llm_settings.db"
            init_db(db_path)

            # Switch to Groq + openai/gpt-oss-120b
            qs.set_llm_settings(PROVIDER_GROQ, "openai/gpt-oss-120b", db_path=db_path)
            self.assertEqual(
                qs.get_llm_settings(db_path=db_path),
                (PROVIDER_GROQ, "openai/gpt-oss-120b"),
            )

            # Switch to OpenAI + gpt-6-luna
            qs.set_llm_settings(PROVIDER_OPENAI, "gpt-6-luna", db_path=db_path)
            self.assertEqual(
                qs.get_llm_settings(db_path=db_path),
                (PROVIDER_OPENAI, "gpt-6-luna"),
            )

            # Verify no API key keys exist in app_state
            with db_session(db_path) as conn:
                keys = [r["key"] for r in conn.execute("SELECT key FROM app_state").fetchall()]
            self.assertNotIn("OPENAI_API_KEY", keys)
            self.assertNotIn("GROQ_API_KEY", keys)

            # Invalid combination must be rejected before writing
            with self.assertRaises(LLMConfigurationError):
                qs.set_llm_settings(PROVIDER_OPENAI, "openai/gpt-oss-20b", db_path=db_path)
            # Previous valid setting remains intact
            self.assertEqual(
                qs.get_llm_settings(db_path=db_path),
                (PROVIDER_OPENAI, "gpt-6-luna"),
            )


if __name__ == "__main__":
    unittest.main()
