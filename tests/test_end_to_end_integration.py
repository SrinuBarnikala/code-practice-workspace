from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any

from database.db import CURRENT_SCHEMA_VERSION, db_session, get_schema_version, init_db
from services import question_service as qs
from services.complexity_analysis_service import (
    analyze_code_complexity,
    get_complexity_state,
    list_complexity_analyses,
)
from services.execution_service import STATUS_SUCCESS, execute_python_code
from services.judge_service import (
    JUDGE_STATUS_PASSED,
    JudgeEligibilityError,
    evaluate_submission,
    list_judge_executions,
)
from services.llm.base_provider import BaseLLMProvider, LLMResponse
from services.llm.model_registry import PROVIDER_GROQ, PROVIDER_OPENAI
from services.problem_generation_service import (
    EXECUTION_FORMAT_FUNCTION,
    ensure_question_problem_generated,
)
from services.question_import_service import ImportQuestionItem, bulk_import_questions
from services.test_case_service import (
    STATUS_GENERATED,
    STATUS_NOT_GENERATED,
    get_generation_status,
    get_visible_problem_details,
    set_submission_cell,
)

LEGACY_V0_SQL = """
PRAGMA foreign_keys = ON;
CREATE TABLE question_groups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (group_id) REFERENCES question_groups(id) ON DELETE CASCADE
);
CREATE TABLE code_cells (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id INTEGER NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    code TEXT NOT NULL DEFAULT '',
    stdout TEXT NOT NULL DEFAULT '',
    stderr TEXT NOT NULL DEFAULT '',
    exit_code INTEGER,
    execution_time_ms INTEGER,
    position INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    last_run_at TEXT,
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE
);
CREATE TABLE app_state (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


class _RoutedMockProvider(BaseLLMProvider):
    """Mock LLM provider routing problem-generation vs complexity-analysis schemas."""

    def __init__(self, provider_name: str, model_name: str, *, secret_tag: str) -> None:
        self.provider_name = provider_name
        super().__init__(model_name=model_name)
        self.secret_tag = secret_tag
        self.problem_calls = 0
        self.complexity_calls = 0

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
        if schema_name == "coding_problem_specification":
            self.problem_calls += 1
            data: dict[str, Any] = {
                "title": "Two Sum",
                "description": "Find two indices whose elements sum to target.",
                "input_format": "List of ints `nums` and int `target`.",
                "output_format": "List of two integer indices `[i, j]`.",
                "examples": [
                    {
                        "input": "nums = [2, 7, 11, 15], target = 9",
                        "output": "[0, 1]",
                        "explanation": "2 + 7 = 9",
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
                        "input_json": json.dumps({"args": [[10101, 20202, 30303], 40404], "kwargs": {}}),
                        "expected_output_json": json.dumps([0, 2]),
                    },
                ],
            }
            return LLMResponse(data=data, raw_text=json.dumps(data), provider=self.provider_name, model=self.model_name)

        if schema_name == "complexity_analysis":
            self.complexity_calls += 1
            is_quadratic = "for j in range" in prompt
            data = {
                "time_complexity": {
                    "summary": "O(n^2)" if is_quadratic else "O(n)",
                    "best": "O(1)",
                    "average": "O(n^2)" if is_quadratic else "O(n)",
                    "worst": "O(n^2)" if is_quadratic else "O(n)",
                },
                "auxiliary_space": "O(1)" if is_quadratic else "O(n)",
                "output_space": "O(1)",
                "total_space": "O(1)" if is_quadratic else "O(n)",
                "explanation": f"Analyzed by {self.provider_name}/{self.model_name} (call #{self.complexity_calls}).",
                "key_code_sections": ["Nested loop" if is_quadratic else "Single pass with dict"],
                "assumptions": ["Dict lookup assumed O(1) on average."],
            }
            return LLMResponse(data=data, raw_text=json.dumps(data), provider=self.provider_name, model=self.model_name)

        raise AssertionError(f"Unexpected schema_name: {schema_name}")


class TestEndToEndWorkflow(unittest.TestCase):
    def test_complete_v0_to_v4_end_to_end_user_journey(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "e2e_workspace.db"

            # 14. Start from a fresh legacy v0 database with pre-existing data, then migrate to v4.
            conn = sqlite3.connect(str(db_path))
            conn.executescript(LEGACY_V0_SQL)
            conn.execute("INSERT INTO question_groups (id, title) VALUES (1, 'Legacy Group')")
            conn.execute(
                "INSERT INTO questions (id, group_id, title, description) VALUES (1, 1, 'Legacy Q', 'Keep me')"
            )
            conn.execute(
                "INSERT INTO code_cells (id, question_id, title, code, position) VALUES (1, 1, 'Cell 1', 'print(1)', 1)"
            )
            conn.commit()
            self.assertEqual(get_schema_version(conn), 0)
            conn.close()

            init_db(db_path)
            with db_session(db_path) as check_conn:
                self.assertEqual(get_schema_version(check_conn), CURRENT_SCHEMA_VERSION)
            self.assertEqual(qs.get_question(1, db_path=db_path)["title"], "Legacy Q")

            # 1 & 2. Configure LLM provider/model and switch between OpenAI and Groq.
            qs.set_llm_settings(PROVIDER_OPENAI, "gpt-6-luna", db_path=db_path)
            self.assertEqual(qs.get_llm_settings(db_path=db_path), (PROVIDER_OPENAI, "gpt-6-luna"))

            qs.set_llm_settings(PROVIDER_GROQ, "openai/gpt-oss-20b", db_path=db_path)
            self.assertEqual(qs.get_llm_settings(db_path=db_path), (PROVIDER_GROQ, "openai/gpt-oss-20b"))

            groq_provider = _RoutedMockProvider(PROVIDER_GROQ, "openai/gpt-oss-20b", secret_tag="groq")
            openai_provider = _RoutedMockProvider(PROVIDER_OPENAI, "gpt-6-luna", secret_tag="openai")

            # 3. Bulk import 5 questions -> ZERO LLM calls.
            imp = bulk_import_questions(
                [ImportQuestionItem(title=f"Problem {i}", description=f"Desc {i}") for i in range(1, 6)],
                group_mode="new",
                new_group_title="Interview Prep",
                db_path=db_path,
            )
            self.assertEqual(imp.imported_count, 5)
            self.assertEqual(groq_provider.problem_calls, 0)
            for qid in imp.question_ids:
                self.assertEqual(get_generation_status(qid, db_path=db_path)[0], STATUS_NOT_GENERATED)

            # 4. Open Question 1 -> EXACTLY 1 LLM generation call.
            q1 = imp.question_ids[0]
            q2 = imp.question_ids[1]
            gen1 = ensure_question_problem_generated(q1, db_path=db_path, provider=groq_provider)
            self.assertEqual(gen1.status, STATUS_GENERATED)
            self.assertTrue(gen1.api_called)
            self.assertEqual(groq_provider.problem_calls, 1)
            self.assertEqual(get_generation_status(q2, db_path=db_path)[0], STATUS_NOT_GENERATED)

            # 5. Reopen Question 1 -> ZERO additional LLM calls.
            gen1_reopen = ensure_question_problem_generated(q1, db_path=db_path, provider=groq_provider)
            self.assertEqual(gen1_reopen.status, STATUS_GENERATED)
            self.assertFalse(gen1_reopen.api_called)
            self.assertEqual(groq_provider.problem_calls, 1)

            # 6 & 7. Create multiple code cells and designate Cell 2 as the submission cell.
            c1 = qs.list_cells(q1, db_path=db_path)[0]["id"]
            brute_code = (
                "def two_sum(nums, target):\n"
                "    for i in range(len(nums)):\n"
                "        for j in range(i + 1, len(nums)):\n"
                "            if nums[i] + nums[j] == target:\n"
                "                return [i, j]\n"
                "print('brute ok')\n"
            )
            opt_code = (
                "def two_sum(nums, target):\n"
                "    seen = {}\n"
                "    for i, x in enumerate(nums):\n"
                "        if target - x in seen:\n"
                "            return [seen[target - x], i]\n"
                "        seen[x] = i\n"
                "if __name__ == '__main__':\n"
                "    print('opt ok')\n"
            )
            qs.update_cell_code(c1, brute_code, db_path=db_path)
            c2 = qs.create_cell(q1, title="Cell 2", code=opt_code, db_path=db_path)
            set_submission_cell(q1, c2, db_path=db_path)

            # Non-submission Cell 1 cannot be judged.
            with self.assertRaises(JudgeEligibilityError):
                evaluate_submission(q1, c1, code=brute_code, db_path=db_path)

            # 8. Normal Python execution works on BOTH experimental and submission cells (0 LLM calls).
            norm1 = execute_python_code(brute_code)
            norm2 = execute_python_code(opt_code)
            self.assertEqual(norm1.status, STATUS_SUCCESS)
            self.assertIn("brute ok", norm1.stdout)
            self.assertEqual(norm2.status, STATUS_SUCCESS)
            self.assertIn("opt ok", norm2.stdout)

            # 9 & 10. Automated judge on Cell 2 passes all 3 hidden cases and NEVER leaks hidden values.
            judge_res = evaluate_submission(q1, c2, code=opt_code, db_path=db_path)
            self.assertEqual(judge_res.overall_status, JUDGE_STATUS_PASSED)
            self.assertEqual(judge_res.passed_count, 3)
            self.assertEqual(judge_res.failed_count, 0)
            self.assertEqual(groq_provider.problem_calls, 1)
            self.assertEqual(groq_provider.complexity_calls, 0)

            visible = get_visible_problem_details(q1, db_path=db_path)
            self.assertNotIn("10101", repr(visible))
            self.assertNotIn("40404", repr(visible))
            self.assertNotIn("10101", repr(judge_res))
            self.assertNotIn("40404", repr(judge_res))
            self.assertEqual(len(list_judge_executions(q1, c2, db_path=db_path)), 1)

            # 11. Analyze complexity in BOTH experimental Cell 1 and submission Cell 2.
            comp1 = analyze_code_complexity(q1, c1, code=brute_code, provider=groq_provider, db_path=db_path)
            comp2 = analyze_code_complexity(q1, c2, code=opt_code, provider=groq_provider, db_path=db_path)
            self.assertFalse(comp1.from_cache)
            self.assertFalse(comp2.from_cache)
            self.assertEqual(comp1.record.time_complexity, "O(n^2)")
            self.assertEqual(comp2.record.time_complexity, "O(n)")
            self.assertEqual(groq_provider.complexity_calls, 2)

            # 12 & 13. Caching, stale detection on edit, provider switch, Analyze Again, and preserved history.
            comp2_cached = analyze_code_complexity(q1, c2, code=opt_code, provider=groq_provider, db_path=db_path)
            self.assertTrue(comp2_cached.from_cache)
            self.assertEqual(groq_provider.complexity_calls, 2)

            # Code edit -> stale
            stale_edit = get_complexity_state(
                q1, c2, opt_code + "\n# edited", provider_name=PROVIDER_GROQ, model_name="openai/gpt-oss-20b", db_path=db_path
            )
            self.assertIsNone(stale_edit.current)
            self.assertTrue(stale_edit.is_stale)

            # Provider switch -> stale until analyzed with OpenAI
            stale_prov = get_complexity_state(
                q1, c2, opt_code, provider_name=PROVIDER_OPENAI, model_name="gpt-6-luna", db_path=db_path
            )
            self.assertIsNone(stale_prov.current)
            self.assertTrue(stale_prov.is_stale)

            comp2_openai = analyze_code_complexity(q1, c2, code=opt_code, provider=openai_provider, db_path=db_path)
            self.assertFalse(comp2_openai.from_cache)
            self.assertEqual(comp2_openai.record.provider, PROVIDER_OPENAI)

            # Force fresh analysis ("Analyze Again") preserves all prior history
            comp2_forced = analyze_code_complexity(
                q1, c2, code=opt_code, force_refresh=True, provider=groq_provider, db_path=db_path
            )
            self.assertFalse(comp2_forced.from_cache)
            self.assertEqual(groq_provider.complexity_calls, 3)

            history = list_complexity_analyses(q1, c2, limit=10, db_path=db_path)
            self.assertEqual(len(history), 3)


if __name__ == "__main__":
    unittest.main()
