from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from database.db import init_db
from services import question_service as qs
from services.prompt_service import (
    PROMPT_TEMPLATES,
    PromptContext,
    build_prompt,
    build_prompt_context_from_records,
    format_execution_context,
    get_execution_status_label,
    load_template,
)


class TestPromptTemplates(unittest.TestCase):
    def test_all_three_templates_exist_and_load(self) -> None:
        keys = [t.key for t in PROMPT_TEMPLATES]
        self.assertEqual(keys, ["debug", "optimize", "understand"])

        debug_text = load_template("debug")
        optimize_text = load_template("optimize")
        understand_text = load_template("understand")

        self.assertIn("Python debugging mentor", debug_text)
        self.assertIn("algorithm optimization mentor", optimize_text)
        self.assertIn("patient and experienced Python programming mentor", understand_text)

    def test_unknown_template_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            load_template("nonexistent")


class TestPromptGeneration(unittest.TestCase):
    def test_debug_prompt_with_error_and_remarks_and_instructions(self) -> None:
        ctx = PromptContext(
            question_title="Two Sum",
            question_description="Return indices of the two numbers that add up to target.",
            remarks="Remember to handle duplicate values carefully.",
            cell_title="Cell 1",
            code="def two_sum(nums, target):\n    return nums[10]\ntwo_sum([1, 2], 3)",
            stdout="",
            stderr="Traceback (most recent call last):\nIndexError: list index out of range",
            exit_code=1,
            last_run_at="2026-11-28 10:00:00",
            additional_instructions="Give me hints first without rewriting everything.",
        )

        prompt = build_prompt("debug", ctx)

        self.assertIn("## System Instructions", prompt)
        self.assertIn("Python debugging mentor", prompt)
        self.assertIn("## Question Context", prompt)
        self.assertIn("Title: Two Sum", prompt)
        self.assertIn("Return indices of the two numbers", prompt)
        self.assertIn("## User's Personal Remarks", prompt)
        self.assertIn("Remember to handle duplicate values carefully.", prompt)
        self.assertIn("## User's Code", prompt)
        self.assertIn("return nums[10]", prompt)
        self.assertIn("## Execution Context", prompt)
        self.assertIn("Execution failed (exit code 1)", prompt)
        self.assertIn("IndexError: list index out of range", prompt)
        self.assertIn("## Additional Instructions", prompt)
        self.assertIn("Give me hints first without rewriting everything.", prompt)

    def test_optimize_prompt_omits_empty_remarks_and_instructions(self) -> None:
        ctx = PromptContext(
            question_title="Reverse String",
            question_description="Reverse a string in place.",
            remarks="   ",
            code='s = "hello"\nprint(s[::-1])',
            stdout="olleh\n",
            stderr="",
            exit_code=0,
            last_run_at="2026-11-28 10:05:00",
            additional_instructions="",
        )

        prompt = build_prompt("optimize", ctx)

        self.assertIn("algorithm optimization mentor", prompt)
        self.assertNotIn("## User's Personal Remarks", prompt)
        self.assertNotIn("## Additional Instructions", prompt)
        self.assertIn("Executed successfully (exit code 0)", prompt)
        self.assertIn("olleh", prompt)

    def test_understand_prompt_not_executed_yet(self) -> None:
        ctx = PromptContext(
            question_title="Fibonacci",
            question_description="Compute the nth Fibonacci number.",
            code="def fib(n):\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)",
            stdout="",
            stderr="",
            exit_code=None,
            last_run_at=None,
        )

        prompt = build_prompt("understand", ctx)

        self.assertIn("patient and experienced Python programming mentor", prompt)
        self.assertIn(
            "No execution result is available. Please analyze the code based on its contents.",
            prompt,
        )
        self.assertEqual(
            get_execution_status_label("", "", None, None),
            "Not executed yet",
        )

    def test_empty_successful_output_distinguished_from_error(self) -> None:
        formatted = format_execution_context(
            stdout="",
            stderr="",
            exit_code=0,
            last_run_at="2026-11-28 10:10:00",
        )

        self.assertIn("Executed successfully", formatted)
        self.assertIn("produced no standard output", formatted)
        self.assertNotIn("failed", formatted.lower())
        self.assertNotIn("error", formatted.lower())
        self.assertEqual(
            get_execution_status_label("", "", 0, "2026-11-28 10:10:00"),
            "Executed (no output)",
        )


class TestCellIsolationAndLatestCode(unittest.TestCase):
    def test_uses_latest_editor_code_not_stale_db_code(self) -> None:
        question = {
            "id": 1,
            "title": "Palindrome Check",
            "description": "Check if a string is a palindrome.",
            "remarks": "Ignore case sensitivity.",
        }
        stale_cell = {
            "id": 10,
            "title": "Cell 1",
            "code": "print('old stale draft')",
            "stdout": "old output",
            "stderr": "",
            "exit_code": 0,
            "last_run_at": "2026-11-28 10:00:00",
        }
        latest_editor_code = "def is_pal(s):\n    return s.lower() == s.lower()[::-1]"

        ctx = build_prompt_context_from_records(
            question=question,
            cell=stale_cell,
            current_code=latest_editor_code,
        )
        prompt = build_prompt("understand", ctx)

        self.assertIn("def is_pal(s):", prompt)
        self.assertNotIn("old stale draft", prompt)
        self.assertIn("Ignore case sensitivity.", prompt)

    def test_multiple_cells_in_sqlite_remain_strictly_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_practice.db"
            init_db(db_path)

            group_id = qs.create_group("Strings", db_path=db_path)
            q_id = qs.create_question(
                group_id,
                "Count Vowels",
                "Count vowels in a given string.",
                db_path=db_path,
            )
            cells = qs.list_cells(q_id, db_path=db_path)
            cell_1_id = cells[0]["id"]
            cell_2_id = qs.create_cell(q_id, title="Cell 2", db_path=db_path)

            qs.update_cell_code(cell_1_id, "print('CELL_ONE_CODE')", db_path=db_path)
            qs.save_cell_execution(
                cell_id=cell_1_id,
                stdout="CELL_ONE_STDOUT\n",
                stderr="",
                exit_code=0,
                execution_time_ms=12,
                db_path=db_path,
            )

            qs.update_cell_code(cell_2_id, "raise ValueError('CELL_TWO_CODE')", db_path=db_path)
            qs.save_cell_execution(
                cell_id=cell_2_id,
                stdout="",
                stderr="ValueError: CELL_TWO_STDERR",
                exit_code=1,
                execution_time_ms=8,
                db_path=db_path,
            )

            question = qs.get_question(q_id, db_path=db_path)
            updated_cells = qs.list_cells(q_id, db_path=db_path)
            cell_1 = next(c for c in updated_cells if c["id"] == cell_1_id)
            cell_2 = next(c for c in updated_cells if c["id"] == cell_2_id)

            prompt_1 = build_prompt(
                "optimize",
                build_prompt_context_from_records(question, cell_1, cell_1["code"]),
            )
            prompt_2 = build_prompt(
                "debug",
                build_prompt_context_from_records(question, cell_2, cell_2["code"]),
            )

            # Cell 1 prompt contains only Cell 1 data
            self.assertIn("CELL_ONE_CODE", prompt_1)
            self.assertIn("CELL_ONE_STDOUT", prompt_1)
            self.assertNotIn("CELL_TWO_CODE", prompt_1)
            self.assertNotIn("CELL_TWO_STDERR", prompt_1)

            # Cell 2 prompt contains only Cell 2 data
            self.assertIn("CELL_TWO_CODE", prompt_2)
            self.assertIn("CELL_TWO_STDERR", prompt_2)
            self.assertNotIn("CELL_ONE_CODE", prompt_2)
            self.assertNotIn("CELL_ONE_STDOUT", prompt_2)


if __name__ == "__main__":
    unittest.main()
