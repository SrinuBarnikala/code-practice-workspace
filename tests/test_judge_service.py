from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from database.db import CURRENT_SCHEMA_VERSION, db_session, get_schema_version, init_db
from services import question_service as qs
from services.judge_service import (
    FAILURE_OUTPUT_FORMAT,
    FAILURE_RUNTIME_ERROR,
    FAILURE_TIME_LIMIT,
    FAILURE_WRONG_ANSWER,
    JUDGE_STATUS_ERROR,
    JUDGE_STATUS_FAILED,
    JUDGE_STATUS_PASSED,
    JUDGE_STATUS_TIMEOUT,
    JudgeEligibilityError,
    evaluate_submission,
    list_judge_executions,
)
from services.problem_generation_service import (
    EXECUTION_FORMAT_AMBIGUOUS,
    EXECUTION_FORMAT_FUNCTION,
    EXECUTION_FORMAT_STDIN_STDOUT,
)
from services.test_case_service import (
    HiddenTestCaseRecord,
    save_generated_problem_atomically,
    set_submission_cell,
)


def _setup_function_question(db_path: Path) -> tuple[int, int]:
    gid = qs.create_group("Arrays", db_path=db_path)
    qid = qs.create_question(gid, "Two Sum", "Find two indices summing to target.", db_path=db_path)
    cid = qs.list_cells(qid, db_path=db_path)[0]["id"]
    set_submission_cell(qid, cid, db_path=db_path)

    save_generated_problem_atomically(
        qid,
        title="Two Sum",
        description="Return indices [i, j] such that nums[i] + nums[j] == target.",
        input_format="nums: list[int], target: int",
        output_format="list[int]",
        examples=[{"input": "[2, 7, 11, 15], 9", "output": "[0, 1]", "explanation": "2 + 7 = 9"}],
        constraints=["2 <= len(nums) <= 10^4"],
        execution_format=EXECUTION_FORMAT_FUNCTION,
        entry_point={"function_name": "two_sum", "parameters": ["nums", "target"]},
        test_cases=[
            HiddenTestCaseRecord(None, qid, 1, "basic", {"args": [[2, 7, 11, 15], 9], "kwargs": {}}, [0, 1]),
            HiddenTestCaseRecord(None, qid, 2, "normal", {"args": [[3, 2, 4], 6], "kwargs": {}}, [1, 2]),
            HiddenTestCaseRecord(None, qid, 3, "edge", {"args": [[3, 3], 6], "kwargs": {}}, [0, 1]),
            HiddenTestCaseRecord(None, qid, 4, "boundary", {"args": [[-5, 0, 5], 0], "kwargs": {}}, [0, 2]),
        ],
        provider="groq",
        model="openai/gpt-oss-20b",
        prompt_version="v1",
        db_path=db_path,
    )
    return qid, cid


def _setup_stdin_question(db_path: Path) -> tuple[int, int]:
    gid = qs.create_group("IO", db_path=db_path)
    qid = qs.create_question(gid, "Sum Lines", "Read two integers and print sum.", db_path=db_path)
    cid = qs.list_cells(qid, db_path=db_path)[0]["id"]
    set_submission_cell(qid, cid, db_path=db_path)

    save_generated_problem_atomically(
        qid,
        title="Sum Lines",
        description="Read two integers from stdin and print their sum.",
        input_format="Two lines, each an integer.",
        output_format="Single integer sum.",
        examples=[{"input": "2\n3\n", "output": "5", "explanation": "2 + 3 = 5"}],
        constraints=["-10^9 <= a, b <= 10^9"],
        execution_format=EXECUTION_FORMAT_STDIN_STDOUT,
        entry_point={},
        test_cases=[
            HiddenTestCaseRecord(None, qid, 1, "basic", {"stdin": "2\n3\n"}, "5"),
            HiddenTestCaseRecord(None, qid, 2, "edge", {"stdin": "0\n0\n"}, "0"),
            HiddenTestCaseRecord(None, qid, 3, "boundary", {"stdin": "-10\n25\n"}, "15"),
        ],
        provider="groq",
        model="openai/gpt-oss-20b",
        prompt_version="v1",
        db_path=db_path,
    )
    return qid, cid


class TestJudgeMigration(unittest.TestCase):
    def test_v2_to_v3_migration_creates_judge_executions_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "v2_to_v3.db"
            init_db(db_path)

            # Simulate a v2 database by dropping judge_executions and setting user_version = 2.
            with db_session(db_path) as conn:
                conn.execute("DROP TABLE judge_executions;")
                conn.execute("PRAGMA user_version = 2;")
                self.assertEqual(get_schema_version(conn), 2)

            init_db(db_path)
            init_db(db_path)

            with db_session(db_path) as conn:
                self.assertEqual(get_schema_version(conn), CURRENT_SCHEMA_VERSION)
                tables = {
                    r[0]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                self.assertIn("judge_executions", tables)


class TestJudgeFunctionExecution(unittest.TestCase):
    def test_function_all_pass_partial_fail_and_repeated_submissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "fn_judge.db"
            init_db(db_path)
            qid, cid = _setup_function_question(db_path)

            # 1. Correct solution (even with print debugging inside __main__)
            correct_code = (
                "def two_sum(nums, target):\n"
                "    seen = {}\n"
                "    for i, n in enumerate(nums):\n"
                "        if target - n in seen:\n"
                "            return [seen[target - n], i]\n"
                "        seen[n] = i\n"
                "if __name__ == '__main__':\n"
                "    print('debug print should not break judge')\n"
            )
            res_pass = evaluate_submission(qid, cid, code=correct_code, db_path=db_path)
            self.assertEqual(res_pass.overall_status, JUDGE_STATUS_PASSED)
            self.assertEqual(res_pass.total_cases, 4)
            self.assertEqual(res_pass.passed_count, 4)
            self.assertEqual(res_pass.failed_count, 0)
            self.assertIsNotNone(res_pass.id)

            # 2. Partial pass solution (returns [0, 1] always -> passes 2/4)
            partial_code = "def two_sum(nums, target):\n    return [0, 1]\n"
            res_partial = evaluate_submission(qid, cid, code=partial_code, db_path=db_path)
            self.assertEqual(res_partial.overall_status, JUDGE_STATUS_FAILED)
            self.assertEqual(res_partial.passed_count, 2)
            self.assertEqual(res_partial.failed_count, 2)
            failed_cats = [c.failure_category for c in res_partial.case_results if not c.passed]
            self.assertEqual(failed_cats, [FAILURE_WRONG_ANSWER, FAILURE_WRONG_ANSWER])

            # 3. Repeated submissions persisted newest-first
            history = list_judge_executions(qid, cid, limit=5, db_path=db_path)
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0].id, res_partial.id)
            self.assertEqual(history[1].id, res_pass.id)

    def test_function_missing_name_runtime_error_and_non_serializable_return(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "fn_errors.db"
            init_db(db_path)
            qid, cid = _setup_function_question(db_path)

            # Wrong function name
            res_missing = evaluate_submission(
                qid, cid, code="def wrong_name(nums, target):\n    return [0, 1]\n", db_path=db_path
            )
            self.assertEqual(res_missing.overall_status, JUDGE_STATUS_ERROR)
            self.assertEqual(res_missing.case_results[0].failure_category, FAILURE_RUNTIME_ERROR)
            self.assertIn("two_sum", res_missing.case_results[0].error_message)

            # Runtime exception
            res_err = evaluate_submission(
                qid, cid, code="def two_sum(nums, target):\n    return 1 / 0\n", db_path=db_path
            )
            self.assertEqual(res_err.overall_status, JUDGE_STATUS_ERROR)
            self.assertIn("ZeroDivisionError", res_err.case_results[0].error_message)

            # Non-JSON-serializable return (e.g. a Python set)
            res_fmt = evaluate_submission(
                qid, cid, code="def two_sum(nums, target):\n    return {0, 1}\n", db_path=db_path
            )
            self.assertEqual(res_fmt.case_results[0].failure_category, FAILURE_OUTPUT_FORMAT)

    def test_state_isolation_between_hidden_test_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "isolation.db"
            init_db(db_path)

            gid = qs.create_group("Isolation", db_path=db_path)
            qid = qs.create_question(gid, "Counter", "Return count", db_path=db_path)
            cid = qs.list_cells(qid, db_path=db_path)[0]["id"]
            set_submission_cell(qid, cid, db_path=db_path)

            save_generated_problem_atomically(
                qid,
                title="Counter",
                description="Return [x].",
                input_format="int x",
                output_format="list[int]",
                examples=[{"input": "1", "output": "[1]", "explanation": ""}],
                constraints=["1 <= x <= 10"],
                execution_format=EXECUTION_FORMAT_FUNCTION,
                entry_point={"function_name": "append_val", "parameters": ["x"]},
                test_cases=[
                    HiddenTestCaseRecord(None, qid, 1, "basic", {"args": [1], "kwargs": {}}, [1]),
                    HiddenTestCaseRecord(None, qid, 2, "normal", {"args": [2], "kwargs": {}}, [2]),
                    HiddenTestCaseRecord(None, qid, 3, "edge", {"args": [3], "kwargs": {}}, [3]),
                ],
                db_path=db_path,
            )

            # Mutates module-level global state: only passes all 3 if each test runs in an isolated process!
            global_state_code = (
                "GLOBAL_BUCKET = []\n"
                "def append_val(x):\n"
                "    GLOBAL_BUCKET.append(x)\n"
                "    return GLOBAL_BUCKET\n"
            )
            res = evaluate_submission(qid, cid, code=global_state_code, db_path=db_path)
            self.assertEqual(res.overall_status, JUDGE_STATUS_PASSED)
            self.assertEqual(res.passed_count, 3)


class TestJudgeStdinAndSafety(unittest.TestCase):
    def test_stdin_stdout_pass_fail_and_output_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "stdin_judge.db"
            init_db(db_path)
            qid, cid = _setup_stdin_question(db_path)

            good_code = "a = int(input())\nb = int(input())\nprint(a + b)\n"
            res_ok = evaluate_submission(qid, cid, code=good_code, db_path=db_path)
            self.assertEqual(res_ok.overall_status, JUDGE_STATUS_PASSED)
            self.assertEqual(res_ok.passed_count, 3)

            bad_code = "a = int(input())\nb = int(input())\nprint(a - b)\n"
            res_bad = evaluate_submission(qid, cid, code=bad_code, db_path=db_path)
            self.assertEqual(res_bad.overall_status, JUDGE_STATUS_FAILED)
            # Case 2 (0 - 0 == 0) passes; Cases 1 and 3 fail.
            self.assertEqual(res_bad.passed_count, 1)
            self.assertEqual(res_bad.failed_count, 2)

            # Output size limit protection without deadlock
            spam_code = "for _ in range(200):\n    print('X' * 512)\n"
            res_limit = evaluate_submission(
                qid,
                cid,
                code=spam_code,
                max_output_bytes=4096,
                db_path=db_path,
            )
            self.assertEqual(res_limit.case_results[0].failure_category, FAILURE_OUTPUT_FORMAT)

    def test_infinite_loop_triggers_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "timeout.db"
            init_db(db_path)
            qid, cid = _setup_stdin_question(db_path)

            loop_code = "while True:\n    pass\n"
            res = evaluate_submission(qid, cid, code=loop_code, timeout_seconds=0.4, db_path=db_path)
            self.assertEqual(res.overall_status, JUDGE_STATUS_TIMEOUT)
            self.assertEqual(res.case_results[0].failure_category, FAILURE_TIME_LIMIT)

    def test_eligibility_missing_or_wrong_submission_cell(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "eligibility.db"
            init_db(db_path)

            gid = qs.create_group("Eligibility", db_path=db_path)
            q1 = qs.create_question(gid, "Q1", "D1", db_path=db_path)
            q2 = qs.create_question(gid, "Q2", "D2", db_path=db_path)
            c1 = qs.list_cells(q1, db_path=db_path)[0]["id"]
            c1_other = qs.create_cell(q1, title="Cell 2", db_path=db_path)
            c2 = qs.list_cells(q2, db_path=db_path)[0]["id"]

            # No submission cell designated
            with self.assertRaises(JudgeEligibilityError):
                evaluate_submission(q1, c1, code="pass", db_path=db_path)

            # Designate c1_other -> judging c1 must fail
            set_submission_cell(q1, c1_other, db_path=db_path)
            with self.assertRaises(JudgeEligibilityError):
                evaluate_submission(q1, c1, code="pass", db_path=db_path)

            # Cross-question cell must fail
            with self.assertRaises(JudgeEligibilityError):
                evaluate_submission(q1, c2, code="pass", db_path=db_path)

            # Ambiguous execution format must fail
            save_generated_problem_atomically(
                q1,
                title="Ambiguous",
                description="Open ended.",
                input_format="Any",
                output_format="Any",
                examples=[{"input": "a", "output": "b", "explanation": ""}],
                constraints=["none"],
                execution_format=EXECUTION_FORMAT_AMBIGUOUS,
                entry_point={},
                test_cases=[],
                needs_review=True,
                db_path=db_path,
            )
            with self.assertRaises(JudgeEligibilityError):
                evaluate_submission(q1, c1_other, code="pass", db_path=db_path)

    def test_hidden_data_never_leaks_in_errors_db_or_ui(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "no_leak.db"
            init_db(db_path)

            gid = qs.create_group("Security", db_path=db_path)
            qid = qs.create_question(gid, "Secret Echo", "Process secret", db_path=db_path)
            cid = qs.list_cells(qid, db_path=db_path)[0]["id"]
            set_submission_cell(qid, cid, db_path=db_path)

            secret_input = "TOP_SECRET_INPUT_VALUE_777"
            secret_expected = "TOP_SECRET_EXPECTED_888"

            save_generated_problem_atomically(
                qid,
                title="Secret Echo",
                description="Transform input.",
                input_format="string s",
                output_format="string",
                examples=[{"input": "'abc'", "output": "'ABC'", "explanation": ""}],
                constraints=["len(s) <= 100"],
                execution_format=EXECUTION_FORMAT_FUNCTION,
                entry_point={"function_name": "transform", "parameters": ["s"]},
                test_cases=[
                    HiddenTestCaseRecord(None, qid, 1, "edge", {"args": [secret_input], "kwargs": {}}, secret_expected),
                ],
                db_path=db_path,
            )

            # User code intentionally tries to exfiltrate the hidden argument via exception message.
            leaky_code = "def transform(s):\n    raise ValueError(f'Leak attempt: {s}')\n"
            res = evaluate_submission(qid, cid, code=leaky_code, db_path=db_path)

            # Secret input and expected output must NOT appear in returned result or persisted SQLite row.
            self.assertNotIn(secret_input, repr(res))
            self.assertNotIn(secret_expected, repr(res))
            self.assertIn("[HIDDEN]", res.case_results[0].error_message)

            with db_session(db_path) as conn:
                row = conn.execute("SELECT case_results_json, error_message FROM judge_executions WHERE id = ?", (res.id,)).fetchone()
                self.assertNotIn(secret_input, row["case_results_json"])
                self.assertNotIn(secret_expected, row["case_results_json"])

            # Verify judge_panel UI also never displays hidden values.
            script = f"""
from pathlib import Path
import database.db as db_mod
db_mod.DEFAULT_DB_PATH = Path({str(db_path)!r})
from components.judge_panel import render_judge_panel
render_judge_panel({qid}, {cid}, {leaky_code!r})
"""
            at = AppTest.from_string(script)
            at.run(timeout=10)
            self.assertFalse(at.exception)
            rendered = "\n".join(
                [m.value for m in at.markdown]
                + [e.value for e in at.error]
                + [c.value for c in at.caption]
            )
            self.assertIn("Submission Results", rendered)
            self.assertNotIn(secret_input, rendered)
            self.assertNotIn(secret_expected, rendered)


if __name__ == "__main__":
    unittest.main()
