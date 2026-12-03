from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from database.db import init_db
from services import question_service as qs
from services.llm.base_provider import BaseLLMProvider, LLMAPIError, LLMResponse
from services.problem_generation_service import (
    EXECUTION_FORMAT_AMBIGUOUS,
    EXECUTION_FORMAT_FUNCTION,
    EXECUTION_FORMAT_STDIN_STDOUT,
    ProblemValidationError,
    ensure_question_problem_generated,
    validate_generated_problem_payload,
)
from services.question_import_service import ImportQuestionItem, bulk_import_questions
from services.test_case_service import (
    STATUS_FAILED,
    STATUS_GENERATED,
    STATUS_GENERATING,
    STATUS_NOT_GENERATED,
    count_hidden_test_cases,
    get_generation_status,
    get_hidden_test_cases,
    get_visible_problem_details,
)


def _valid_function_payload() -> dict[str, Any]:
    return {
        "title": "Two Sum",
        "description": "Return the indices of the two numbers that add up to target.",
        "input_format": "List of integers `nums` and integer `target`.",
        "output_format": "List of two integer indices `[i, j]`.",
        "examples": [
            {
                "input": "nums = [2, 7, 11, 15], target = 9",
                "output": "[0, 1]",
                "explanation": "nums[0] + nums[1] == 9",
            }
        ],
        "constraints": ["2 <= len(nums) <= 10^4"],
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
            {
                "category": "boundary",
                "input_json": json.dumps({"args": [[-5, 0, 5], 0], "kwargs": {}}),
                "expected_output_json": json.dumps([0, 2]),
            },
        ],
    }


def _valid_stdin_payload() -> dict[str, Any]:
    return {
        "title": "Sum Two Lines",
        "description": "Read two integers from stdin and print their sum.",
        "input_format": "Two integers on separate lines.",
        "output_format": "Single integer sum.",
        "examples": [{"input": "3\n4\n", "output": "7", "explanation": "3 + 4 = 7"}],
        "constraints": ["-10^9 <= a, b <= 10^9"],
        "execution_format": EXECUTION_FORMAT_STDIN_STDOUT,
        "entry_point": {"function_name": "", "parameters": []},
        "needs_review": False,
        "review_reason": "",
        "test_cases": [
            {"category": "basic", "input_json": json.dumps({"stdin": "3\n4\n"}), "expected_output_json": json.dumps("7")},
            {"category": "edge", "input_json": json.dumps({"stdin": "0\n0\n"}), "expected_output_json": json.dumps("0")},
            {"category": "boundary", "input_json": json.dumps({"stdin": "-5\n5\n"}), "expected_output_json": json.dumps("0")},
        ],
    }


class _MockLLMProvider(BaseLLMProvider):
    provider_name = "groq"

    def __init__(
        self,
        responses: list[dict[str, Any] | Exception],
        *,
        delay_event: threading.Event | None = None,
        started_event: threading.Event | None = None,
    ) -> None:
        super().__init__(model_name="openai/gpt-oss-20b")
        self._responses = list(responses)
        self.call_count = 0
        self._lock = threading.Lock()
        self._delay_event = delay_event
        self._started_event = started_event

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
        if self._delay_event is not None:
            self._delay_event.wait(timeout=5.0)
        item = self._responses[min(idx, len(self._responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            data=item,
            raw_text=json.dumps(item),
            provider=self.provider_name,
            model=self.model_name,
        )


class TestProblemValidation(unittest.TestCase):
    def test_valid_function_and_stdin_payloads(self) -> None:
        fn_res = validate_generated_problem_payload(_valid_function_payload(), question_id=1)
        self.assertEqual(fn_res.execution_format, EXECUTION_FORMAT_FUNCTION)
        self.assertEqual(fn_res.entry_point["function_name"], "two_sum")
        self.assertEqual(len(fn_res.test_cases), 4)

        io_res = validate_generated_problem_payload(_valid_stdin_payload(), question_id=2)
        self.assertEqual(io_res.execution_format, EXECUTION_FORMAT_STDIN_STDOUT)
        self.assertEqual(len(io_res.test_cases), 3)

    def test_ambiguous_problem_marked_for_review_without_fabricating_tests(self) -> None:
        payload = _valid_function_payload()
        payload["execution_format"] = EXECUTION_FORMAT_AMBIGUOUS
        payload["test_cases"] = []
        payload["review_reason"] = "Open-ended design prompt."
        res = validate_generated_problem_payload(payload, question_id=1)
        self.assertTrue(res.needs_review)
        self.assertEqual(res.test_cases, ())

    def test_rejects_invalid_fields_duplicates_and_never_leaks_hidden_values(self) -> None:
        # Missing description
        p1 = _valid_function_payload()
        p1["description"] = "   "
        with self.assertRaises(ProblemValidationError):
            validate_generated_problem_payload(p1, question_id=1)

        # Invalid keyword function_name
        p2 = _valid_function_payload()
        p2["entry_point"]["function_name"] = "class"
        with self.assertRaises(ProblemValidationError):
            validate_generated_problem_payload(p2, question_id=1)

        # Duplicate hidden test case must fail WITHOUT leaking the secret input value
        p3 = _valid_function_payload()
        secret_case = {
            "category": "edge",
            "input_json": json.dumps({"args": ["SECRET_TOKEN_XYZ"], "kwargs": {}}),
            "expected_output_json": json.dumps("SECRET_OUT_999"),
        }
        p3["test_cases"] = [secret_case, dict(secret_case), p3["test_cases"][0]]
        with self.assertRaises(ProblemValidationError) as ctx:
            validate_generated_problem_payload(p3, question_id=1)
        self.assertNotIn("SECRET_TOKEN_XYZ", str(ctx.exception))
        self.assertNotIn("SECRET_OUT_999", str(ctx.exception))

        # Degenerate all-True boolean suite on 4 cases
        p4 = _valid_function_payload()
        p4["test_cases"] = [
            {
                "category": "basic",
                "input_json": json.dumps({"args": [i], "kwargs": {}}),
                "expected_output_json": json.dumps(True),
            }
            for i in range(4)
        ]
        with self.assertRaises(ProblemValidationError):
            validate_generated_problem_payload(p4, question_id=1)


class TestOnDemandProblemGenerationLifecycle(unittest.TestCase):
    def test_bulk_import_makes_zero_llm_calls_and_only_opened_question_generates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "on_demand.db"
            init_db(db_path)

            items = [
                ImportQuestionItem(title=f"Question {i}", description=f"Solve problem {i}")
                for i in range(1, 6)
            ]
            imp = bulk_import_questions(
                items,
                group_mode="new",
                new_group_title="Imported Set",
                db_path=db_path,
            )
            self.assertEqual(imp.imported_count, 5)

            # All imported questions start in NOT_GENERATED (zero LLM calls during import).
            for qid in imp.question_ids:
                status, _ = get_generation_status(qid, db_path=db_path)
                self.assertEqual(status, STATUS_NOT_GENERATED)

            # Open Question 1 -> exactly 1 LLM call.
            mock_provider = _MockLLMProvider([_valid_function_payload()])
            q1_id = imp.question_ids[0]
            q2_id = imp.question_ids[1]

            outcome1 = ensure_question_problem_generated(
                q1_id,
                db_path=db_path,
                provider=mock_provider,
            )
            self.assertEqual(outcome1.status, STATUS_GENERATED)
            self.assertTrue(outcome1.api_called)
            self.assertEqual(mock_provider.call_count, 1)
            self.assertIsNotNone(outcome1.details)
            self.assertEqual(outcome1.details.hidden_test_case_count, 4)

            # Question 2 remains untouched (NOT_GENERATED).
            self.assertEqual(get_generation_status(q2_id, db_path=db_path)[0], STATUS_NOT_GENERATED)

            # Reopening Question 1 loads from SQLite with ZERO new LLM calls.
            outcome1_reopen = ensure_question_problem_generated(
                q1_id,
                db_path=db_path,
                provider=mock_provider,
            )
            self.assertEqual(outcome1_reopen.status, STATUS_GENERATED)
            self.assertFalse(outcome1_reopen.api_called)
            self.assertEqual(mock_provider.call_count, 1)

            # Explicit manual regeneration triggers 1 new call.
            outcome1_regen = ensure_question_problem_generated(
                q1_id,
                force_regenerate=True,
                db_path=db_path,
                provider=mock_provider,
            )
            self.assertEqual(outcome1_regen.status, STATUS_GENERATED)
            self.assertTrue(outcome1_regen.api_called)
            self.assertEqual(mock_provider.call_count, 2)

    def test_failed_generation_preserves_question_blocks_auto_retry_and_allows_explicit_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "retry.db"
            init_db(db_path)

            gid = qs.create_group("Basics", db_path=db_path)
            qid = qs.create_question(gid, "Original Title", "Original imported description.", db_path=db_path)

            # First attempt fails due to API error; second attempt succeeds.
            mock_provider = _MockLLMProvider(
                [
                    LLMAPIError("Upstream rate limit (429)", status_code=429),
                    _valid_function_payload(),
                ]
            )

            fail_out = ensure_question_problem_generated(qid, db_path=db_path, provider=mock_provider)
            self.assertEqual(fail_out.status, STATUS_FAILED)
            self.assertTrue(fail_out.api_called)
            self.assertIn("429", fail_out.error)
            self.assertEqual(count_hidden_test_cases(qid, db_path=db_path), 0)

            # Original imported question must be completely preserved.
            orig_q = qs.get_question(qid, db_path=db_path)
            self.assertEqual(orig_q["title"], "Original Title")
            self.assertEqual(orig_q["description"], "Original imported description.")

            # Reopening/rerunning without retry_failed=True MUST NOT trigger another LLM call.
            rerun_out = ensure_question_problem_generated(qid, db_path=db_path, provider=mock_provider)
            self.assertEqual(rerun_out.status, STATUS_FAILED)
            self.assertFalse(rerun_out.api_called)
            self.assertEqual(mock_provider.call_count, 1)

            # Explicit retry succeeds and saves atomically.
            retry_out = ensure_question_problem_generated(
                qid,
                retry_failed=True,
                db_path=db_path,
                provider=mock_provider,
            )
            self.assertEqual(retry_out.status, STATUS_GENERATED)
            self.assertTrue(retry_out.api_called)
            self.assertEqual(mock_provider.call_count, 2)
            self.assertEqual(len(get_hidden_test_cases(qid, db_path=db_path)), 4)

    def test_concurrent_rerun_requests_trigger_only_one_api_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "concurrent.db"
            init_db(db_path)

            gid = qs.create_group("Concurrency", db_path=db_path)
            qid = qs.create_question(gid, "Two Sum", "Find two numbers.", db_path=db_path)

            started = threading.Event()
            release = threading.Event()
            mock_provider = _MockLLMProvider(
                [_valid_function_payload()],
                delay_event=release,
                started_event=started,
            )

            outcomes: list[Any] = []

            def worker() -> None:
                outcomes.append(
                    ensure_question_problem_generated(qid, db_path=db_path, provider=mock_provider)
                )

            t1 = threading.Thread(target=worker)
            t1.start()
            self.assertTrue(started.wait(timeout=3.0), "First worker did not start LLM call in time")

            # While t1 is in-flight, simulate two Streamlit reruns hitting the same question.
            rerun_a = ensure_question_problem_generated(qid, db_path=db_path, provider=mock_provider)
            rerun_b = ensure_question_problem_generated(qid, db_path=db_path, provider=mock_provider)

            self.assertEqual(rerun_a.status, STATUS_GENERATING)
            self.assertTrue(rerun_a.already_in_flight)
            self.assertFalse(rerun_a.api_called)
            self.assertEqual(rerun_b.status, STATUS_GENERATING)
            self.assertTrue(rerun_b.already_in_flight)
            self.assertFalse(rerun_b.api_called)

            release.set()
            t1.join(timeout=5.0)

            self.assertEqual(mock_provider.call_count, 1)
            self.assertEqual(len(outcomes), 1)
            self.assertEqual(outcomes[0].status, STATUS_GENERATED)
            self.assertTrue(outcomes[0].api_called)

            # Final visible details exist in SQLite.
            details = get_visible_problem_details(qid, db_path=db_path)
            self.assertIsNotNone(details)
            self.assertEqual(details.generation_status, STATUS_GENERATED)


if __name__ == "__main__":
    unittest.main()
