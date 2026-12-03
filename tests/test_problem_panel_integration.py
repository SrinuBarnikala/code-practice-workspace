from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from components.problem_panel import format_entry_point_display
from database.db import init_db
from services import question_service as qs
from services.llm.base_provider import BaseLLMProvider, LLMAPIError, LLMResponse
from services.problem_generation_service import (
    EXECUTION_FORMAT_AMBIGUOUS,
    EXECUTION_FORMAT_FUNCTION,
    EXECUTION_FORMAT_STDIN_STDOUT,
    start_problem_generation_async,
    wait_for_generation,
)
from services.test_case_service import (
    STATUS_FAILED,
    STATUS_GENERATED,
    HiddenTestCaseRecord,
    VisibleProblemDetails,
    get_generation_status,
    get_visible_problem_details,
    mark_generation_failed,
    save_generated_problem_atomically,
)


def _mock_payload() -> dict[str, Any]:
    return {
        "title": "Two Sum Problem",
        "description": "Given nums and target, return indices of two numbers summing to target.",
        "input_format": "List of ints and target int.",
        "output_format": "List of two indices.",
        "examples": [
            {
                "input": "nums = [2, 7, 11, 15], target = 9",
                "output": "[0, 1]",
                "explanation": "2 + 7 = 9",
            }
        ],
        "constraints": ["2 <= len(nums) <= 10^4", "Exactly one valid answer exists."],
        "execution_format": EXECUTION_FORMAT_FUNCTION,
        "entry_point": {"function_name": "two_sum", "parameters": ["nums", "target"]},
        "needs_review": False,
        "review_reason": "",
        "test_cases": [
            {
                "category": "basic",
                "input_json": json.dumps({"args": [[2, 7, 11, 15], 9], "kwargs": {}}),
                "expected_output_json": json.dumps([0, 1]),
            },
            {
                "category": "normal",
                "input_json": json.dumps({"args": [[3, 2, 4], 6], "kwargs": {}}),
                "expected_output_json": json.dumps([1, 2]),
            },
            {
                "category": "edge",
                "input_json": json.dumps({"args": [[3, 3], 6], "kwargs": {}}),
                "expected_output_json": json.dumps([0, 1]),
            },
        ],
    }


class _CountingMockProvider(BaseLLMProvider):
    provider_name = "groq"

    def __init__(
        self,
        responses: list[dict[str, Any] | Exception],
        *,
        started_event: threading.Event | None = None,
        release_event: threading.Event | None = None,
    ) -> None:
        super().__init__(model_name="openai/gpt-oss-20b")
        self._responses = list(responses)
        self.call_count = 0
        self._lock = threading.Lock()
        self._started_event = started_event
        self._release_event = release_event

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
        with self._lock:
            idx = self.call_count
            self.call_count += 1
        if self._started_event is not None:
            self._started_event.set()
        if self._release_event is not None:
            self._release_event.wait(timeout=5.0)
        item = self._responses[min(idx, len(self._responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            data=item,
            raw_text=json.dumps(item),
            provider=self.provider_name,
            model=self.model_name,
        )


class TestAsyncRerunDeduplication(unittest.TestCase):
    def test_rapid_reruns_trigger_only_one_background_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "async_dedup.db"
            init_db(db_path)

            gid = qs.create_group("Arrays", db_path=db_path)
            qid = qs.create_question(gid, "Two Sum", "Original text.", db_path=db_path)

            started = threading.Event()
            release = threading.Event()
            provider = _CountingMockProvider(
                [_mock_payload()],
                started_event=started,
                release_event=release,
            )

            first = start_problem_generation_async(qid, db_path=db_path, provider=provider)
            self.assertTrue(first)
            self.assertTrue(started.wait(timeout=3.0))

            # Simulate 4 Streamlit reruns arriving while generation is in-flight.
            for _ in range(4):
                self.assertFalse(start_problem_generation_async(qid, db_path=db_path, provider=provider))

            release.set()
            wait_for_generation(qid, db_path=db_path, timeout=5.0)

            self.assertEqual(provider.call_count, 1)
            self.assertEqual(get_generation_status(qid, db_path=db_path)[0], STATUS_GENERATED)

            # Subsequent reruns after GENERATED must NOT start another generation.
            self.assertFalse(start_problem_generation_async(qid, db_path=db_path, provider=provider))
            self.assertEqual(provider.call_count, 1)

    def test_failed_async_generation_requires_explicit_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "async_retry.db"
            init_db(db_path)

            gid = qs.create_group("Basics", db_path=db_path)
            qid = qs.create_question(gid, "Two Sum", "Keep me safe.", db_path=db_path)

            provider = _CountingMockProvider(
                [LLMAPIError("Temporary 503", status_code=503), _mock_payload()]
            )

            self.assertTrue(start_problem_generation_async(qid, db_path=db_path, provider=provider))
            wait_for_generation(qid, db_path=db_path, timeout=5.0)
            self.assertEqual(get_generation_status(qid, db_path=db_path)[0], STATUS_FAILED)
            self.assertEqual(provider.call_count, 1)

            # Ordinary rerun without retry_failed=True must NOT retry.
            self.assertFalse(start_problem_generation_async(qid, db_path=db_path, provider=provider))
            self.assertEqual(provider.call_count, 1)

            # Explicit retry succeeds.
            self.assertTrue(
                start_problem_generation_async(qid, retry_failed=True, db_path=db_path, provider=provider)
            )
            wait_for_generation(qid, db_path=db_path, timeout=5.0)
            self.assertEqual(get_generation_status(qid, db_path=db_path)[0], STATUS_GENERATED)
            self.assertEqual(provider.call_count, 2)


class TestProblemPanelUI(unittest.TestCase):
    def test_entry_point_display_formatting(self) -> None:
        fn_det = VisibleProblemDetails(
            question_id=1,
            generation_status=STATUS_GENERATED,
            execution_format=EXECUTION_FORMAT_FUNCTION,
            entry_point={"function_name": "two_sum", "parameters": ["nums", "target"]},
        )
        self.assertIn("def two_sum(nums, target)", format_entry_point_display(fn_det))

        io_det = VisibleProblemDetails(
            question_id=2,
            generation_status=STATUS_GENERATED,
            execution_format=EXECUTION_FORMAT_STDIN_STDOUT,
        )
        self.assertIn("stdin", format_entry_point_display(io_det))

        amb_det = VisibleProblemDetails(
            question_id=3,
            generation_status=STATUS_GENERATED,
            execution_format=EXECUTION_FORMAT_AMBIGUOUS,
        )
        self.assertIn("Needs Review", format_entry_point_display(amb_det))

    def test_problem_panel_renders_generated_details_hides_test_io_and_confirms_regenerate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ui_generated.db"
            init_db(db_path)

            gid = qs.create_group("Arrays", db_path=db_path)
            qid = qs.create_question(gid, "Two Sum", "ORIGINAL_IMPORTED_DESC_KEEP", db_path=db_path)

            save_generated_problem_atomically(
                qid,
                title="Two Sum Extended",
                description="Find two indices whose values sum to target.",
                input_format="An array nums and integer target.",
                output_format="Two indices.",
                examples=[{"input": "[2, 7], 9", "output": "[0, 1]", "explanation": "2 + 7 = 9"}],
                constraints=["2 <= len(nums) <= 10^4"],
                execution_format=EXECUTION_FORMAT_FUNCTION,
                entry_point={"function_name": "two_sum", "parameters": ["nums", "target"]},
                test_cases=[
                    HiddenTestCaseRecord(
                        id=None,
                        question_id=qid,
                        case_index=1,
                        category="edge",
                        input_data={"args": [["SECRET_HIDDEN_INPUT_999"], 1], "kwargs": {}},
                        expected_output="SECRET_HIDDEN_EXPECTED_888",
                        is_hidden=True,
                    )
                ],
                provider="groq",
                model="openai/gpt-oss-20b",
                prompt_version="v1",
                db_path=db_path,
            )

            script = f"""
from pathlib import Path
import database.db as db_mod
db_mod.DEFAULT_DB_PATH = Path({str(db_path)!r})
from services import question_service as qs
from components.problem_panel import render_problem_panel
q = qs.get_question({qid})
render_problem_panel(q)
"""
            at = AppTest.from_string(script)
            at.run(timeout=10)
            self.assertFalse(at.exception)

            all_markdown = "\n".join(m.value for m in at.markdown)
            all_code = "\n".join(c.value for c in at.code)
            all_caption = "\n".join(c.value for c in at.caption)
            combined_ui = f"{all_markdown}\n{all_code}\n{all_caption}"

            self.assertIn("Generated", combined_ui)
            self.assertIn("Hidden test cases: **1**", combined_ui)
            self.assertIn("Find two indices whose values sum to target.", combined_ui)
            self.assertIn("def two_sum(nums, target)", combined_ui)
            self.assertIn("ORIGINAL_IMPORTED_DESC_KEEP", combined_ui)

            # Hidden test case input & expected output must NEVER appear in the UI!
            self.assertNotIn("SECRET_HIDDEN_INPUT_999", combined_ui)
            self.assertNotIn("SECRET_HIDDEN_EXPECTED_888", combined_ui)

            # Clicking Regenerate shows confirmation first (does not immediately regenerate).
            regen_btn = at.button(key=f"toggle_regen_problem_{qid}")
            regen_btn.click().run(timeout=10)
            self.assertTrue(any("Regenerate problem details" in w.value for w in at.warning))
            self.assertIsNotNone(at.button(key=f"confirm_regen_problem_{qid}"))

    def test_problem_panel_renders_failed_state_with_retry_and_no_auto_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ui_failed.db"
            init_db(db_path)

            gid = qs.create_group("Strings", db_path=db_path)
            qid = qs.create_question(gid, "Palindrome", "ORIGINAL_FAILED_DESC", db_path=db_path)
            mark_generation_failed(qid, "Groq API key is missing.", db_path=db_path)

            script = f"""
from pathlib import Path
import database.db as db_mod
db_mod.DEFAULT_DB_PATH = Path({str(db_path)!r})
from services import question_service as qs
from components.problem_panel import render_problem_panel
q = qs.get_question({qid})
render_problem_panel(q)
"""
            with patch("components.problem_panel.start_problem_generation_async") as mock_start:
                at = AppTest.from_string(script)
                at.run(timeout=10)
                self.assertFalse(at.exception)
                # Ordinary render of a FAILED question must NOT auto-retry!
                mock_start.assert_not_called()

            self.assertTrue(any("Groq API key is missing." in e.value for e in at.error))
            self.assertTrue(any("ORIGINAL_FAILED_DESC" in m.value for m in at.markdown))
            self.assertIsNotNone(at.button(key=f"retry_gen_problem_{qid}"))


if __name__ == "__main__":
    unittest.main()
