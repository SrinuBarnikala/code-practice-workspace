from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from database.db import CURRENT_SCHEMA_VERSION, db_session, get_schema_version, init_db
from services import question_service as qs
from services.test_case_service import (
    STATUS_GENERATED,
    STATUS_NOT_GENERATED,
    HiddenTestCaseRecord,
    count_hidden_test_cases,
    get_generation_status,
    get_hidden_test_cases,
    get_visible_problem_details,
    save_generated_problem_atomically,
)

LEGACY_V0_SCHEMA = """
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


class TestDatabaseMigrationsAndPersistence(unittest.TestCase):
    def test_migrate_existing_v0_database_preserves_all_data_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy_v0.db"

            # Create a realistic legacy v0 database before Phase 2 tables existed.
            conn = sqlite3.connect(str(db_path))
            conn.executescript(LEGACY_V0_SCHEMA)
            conn.execute("INSERT INTO question_groups (id, title) VALUES (1, 'Arrays')")
            conn.execute(
                "INSERT INTO questions (id, group_id, title, description) VALUES (10, 1, 'Two Sum', 'Find two indices.')"
            )
            conn.execute(
                "INSERT INTO code_cells (id, question_id, title, code, stdout, exit_code, position) "
                "VALUES (100, 10, 'Cell 1', 'print(42)', '42\n', 0, 1)"
            )
            conn.execute("INSERT INTO app_state (key, value) VALUES ('last_question_id', '10')")
            conn.commit()
            self.assertEqual(get_schema_version(conn), 0)
            conn.close()

            # Run Phase 2 init_db() migration.
            init_db(db_path)

            # Running init_db() a second time must be completely idempotent.
            init_db(db_path)

            with db_session(db_path) as check_conn:
                self.assertEqual(get_schema_version(check_conn), CURRENT_SCHEMA_VERSION)
                tables = {
                    row[0]
                    for row in check_conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                self.assertIn("problem_details", tables)
                self.assertIn("problem_test_cases", tables)

            # Verify all pre-existing records are preserved intact.
            groups = qs.list_groups(db_path=db_path)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0]["title"], "Arrays")

            question = qs.get_question(10, db_path=db_path)
            self.assertIsNotNone(question)
            self.assertEqual(question["title"], "Two Sum")
            self.assertEqual(question["description"], "Find two indices.")

            cells = qs.list_cells(10, db_path=db_path)
            self.assertEqual(len(cells), 1)
            self.assertEqual(cells[0]["code"], "print(42)")
            self.assertEqual(qs.get_last_question_id(db_path=db_path), 10)

            # Pre-existing question starts in NOT_GENERATED status.
            status, err = get_generation_status(10, db_path=db_path)
            self.assertEqual(status, STATUS_NOT_GENERATED)
            self.assertEqual(err, "")

    def test_visible_details_and_hidden_cases_are_stored_separately_and_cascade_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "separation.db"
            init_db(db_path)

            gid = qs.create_group("Strings", db_path=db_path)
            qid = qs.create_question(gid, "Palindrome", "Check palindrome", db_path=db_path)

            cases = [
                HiddenTestCaseRecord(
                    id=None,
                    question_id=qid,
                    case_index=1,
                    category="basic",
                    input_data={"args": ["SECRET_PALINDROME_INPUT"], "kwargs": {}},
                    expected_output=False,
                    is_hidden=True,
                ),
                HiddenTestCaseRecord(
                    id=None,
                    question_id=qid,
                    case_index=2,
                    category="edge",
                    input_data={"args": ["radar"], "kwargs": {}},
                    expected_output=True,
                    is_hidden=True,
                ),
            ]

            visible = save_generated_problem_atomically(
                qid,
                title="Palindrome Check",
                description="Return True if s is a palindrome.",
                input_format="A string s.",
                output_format="Boolean.",
                examples=[{"input": "'radar'", "output": "True", "explanation": "Reads same backwards."}],
                constraints=["0 <= len(s) <= 10^5"],
                execution_format="function",
                entry_point={"function_name": "is_palindrome", "parameters": ["s"]},
                test_cases=cases,
                provider="groq",
                model="openai/gpt-oss-20b",
                prompt_version="v1",
                db_path=db_path,
            )

            self.assertEqual(visible.generation_status, STATUS_GENERATED)
            self.assertEqual(visible.hidden_test_case_count, 2)
            # Visible object must never contain hidden test inputs.
            self.assertNotIn("SECRET_PALINDROME_INPUT", repr(visible))

            # Reloading from SQLite preserves both visible details and hidden test cases.
            reloaded = get_visible_problem_details(qid, db_path=db_path)
            self.assertIsNotNone(reloaded)
            self.assertEqual(reloaded.title, "Palindrome Check")
            self.assertEqual(reloaded.hidden_test_case_count, 2)
            self.assertNotIn("SECRET_PALINDROME_INPUT", repr(reloaded))

            hidden = get_hidden_test_cases(qid, db_path=db_path)
            self.assertEqual(len(hidden), 2)
            self.assertEqual(hidden[0].input_data, {"args": ["SECRET_PALINDROME_INPUT"], "kwargs": {}})
            self.assertEqual(hidden[1].expected_output, True)

            # Deleting the question cascades to both problem_details and problem_test_cases.
            qs.delete_question(qid, db_path=db_path)
            self.assertIsNone(get_visible_problem_details(qid, db_path=db_path))
            self.assertEqual(count_hidden_test_cases(qid, db_path=db_path), 0)


if __name__ == "__main__":
    unittest.main()
