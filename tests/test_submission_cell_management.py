from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from database.db import CURRENT_SCHEMA_VERSION, db_session, get_schema_version, init_db
from services import question_service as qs
from services.test_case_service import (
    clear_submission_cell,
    get_submission_cell_id,
    is_submission_cell,
    set_submission_cell,
)

V1_SCHEMA_SQL = """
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
CREATE TABLE problem_details (
    question_id INTEGER PRIMARY KEY,
    generation_status TEXT NOT NULL DEFAULT 'NOT_GENERATED',
    generation_error TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    input_format TEXT NOT NULL DEFAULT '',
    output_format TEXT NOT NULL DEFAULT '',
    examples_json TEXT NOT NULL DEFAULT '[]',
    constraints_json TEXT NOT NULL DEFAULT '[]',
    execution_format TEXT NOT NULL DEFAULT 'function',
    entry_point_json TEXT NOT NULL DEFAULT '{}',
    needs_review INTEGER NOT NULL DEFAULT 0,
    review_reason TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    generated_at TEXT,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE
);
CREATE TABLE problem_test_cases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id INTEGER NOT NULL,
    case_index INTEGER NOT NULL,
    category TEXT NOT NULL DEFAULT 'normal',
    input_json TEXT NOT NULL,
    expected_output_json TEXT NOT NULL,
    is_hidden INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE
);
PRAGMA user_version = 1;
"""


class TestSubmissionCellMigrationAndService(unittest.TestCase):
    def test_migrate_v1_to_v2_preserves_existing_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "v1_upgrade.db"

            conn = sqlite3.connect(str(db_path))
            conn.executescript(V1_SCHEMA_SQL)
            conn.execute("INSERT INTO question_groups (id, title) VALUES (1, 'Graphs')")
            conn.execute("INSERT INTO questions (id, group_id, title, description) VALUES (5, 1, 'BFS', 'Traverse graph')")
            conn.execute("INSERT INTO code_cells (id, question_id, title, code, position) VALUES (50, 5, 'Cell 1', 'x = 1', 1)")
            conn.commit()
            self.assertEqual(get_schema_version(conn), 1)
            conn.close()

            init_db(db_path)
            init_db(db_path)  # idempotent

            with db_session(db_path) as check_conn:
                self.assertEqual(get_schema_version(check_conn), CURRENT_SCHEMA_VERSION)
                tables = {
                    r[0]
                    for r in check_conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                self.assertIn("question_submission_cells", tables)

            self.assertEqual(qs.get_question(5, db_path=db_path)["title"], "BFS")
            self.assertEqual(qs.get_cell(50, db_path=db_path)["code"], "x = 1")
            self.assertIsNone(get_submission_cell_id(5, db_path=db_path))

    def test_designate_switch_clear_and_delete_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "submission_cells.db"
            init_db(db_path)

            gid = qs.create_group("Arrays", db_path=db_path)
            q1 = qs.create_question(gid, "Two Sum", "Desc", db_path=db_path)
            c1 = qs.list_cells(q1, db_path=db_path)[0]["id"]
            c2 = qs.create_cell(q1, title="Cell 2", code="def two_sum(a, t): pass", db_path=db_path)

            # Initially unset
            self.assertIsNone(get_submission_cell_id(q1, db_path=db_path))
            self.assertFalse(is_submission_cell(q1, c1, db_path=db_path))

            # Designate Cell 1
            set_submission_cell(q1, c1, db_path=db_path)
            self.assertEqual(get_submission_cell_id(q1, db_path=db_path), c1)
            self.assertTrue(is_submission_cell(q1, c1, db_path=db_path))
            self.assertFalse(is_submission_cell(q1, c2, db_path=db_path))

            # Switch designation to Cell 2 (only one submission cell per question)
            set_submission_cell(q1, c2, db_path=db_path)
            self.assertEqual(get_submission_cell_id(q1, db_path=db_path), c2)
            self.assertFalse(is_submission_cell(q1, c1, db_path=db_path))
            self.assertTrue(is_submission_cell(q1, c2, db_path=db_path))

            # Deleting designated Cell 2 automatically cleans up designation
            qs.delete_cell(c2, db_path=db_path)
            self.assertIsNone(get_submission_cell_id(q1, db_path=db_path))

            # Re-designate Cell 1 and explicitly clear
            set_submission_cell(q1, c1, db_path=db_path)
            self.assertTrue(clear_submission_cell(q1, db_path=db_path))
            self.assertFalse(clear_submission_cell(q1, db_path=db_path))
            self.assertIsNone(get_submission_cell_id(q1, db_path=db_path))

    def test_cross_question_and_nonexistent_cell_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cross_question.db"
            init_db(db_path)

            gid = qs.create_group("Strings", db_path=db_path)
            q1 = qs.create_question(gid, "Q1", "Desc 1", db_path=db_path)
            q2 = qs.create_question(gid, "Q2", "Desc 2", db_path=db_path)
            q2_cell = qs.list_cells(q2, db_path=db_path)[0]["id"]

            # Cell from Q2 cannot be designated for Q1
            with self.assertRaises(ValueError):
                set_submission_cell(q1, q2_cell, db_path=db_path)
            self.assertIsNone(get_submission_cell_id(q1, db_path=db_path))

            # Nonexistent cell ID rejected
            with self.assertRaises(ValueError):
                set_submission_cell(q1, 999999, db_path=db_path)


class TestSubmissionCellUI(unittest.TestCase):
    def test_normal_and_maximized_submission_controls_preserve_editor_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ui_submission.db"
            init_db(db_path)

            gid = qs.create_group("Arrays", db_path=db_path)
            qid = qs.create_question(gid, "Two Sum", "Desc", db_path=db_path)
            c1 = qs.list_cells(qid, db_path=db_path)[0]["id"]
            qs.update_cell_code(c1, "def two_sum(nums, target):\n    return [0, 1]", db_path=db_path)
            c2 = qs.create_cell(qid, title="Cell 2", code="print('scratch')", db_path=db_path)

            # 1. Normal mode: designate Cell 1, then switch to Cell 2 while preserving _monaco_init keys.
            normal_script = f"""
from pathlib import Path
import streamlit as st
import database.db as db_mod
db_mod.DEFAULT_DB_PATH = Path({str(db_path)!r})
import app
st.session_state["_monaco_init_{c1}"] = "def two_sum(nums, target):\\n    return [0, 1]"
st.session_state["_monaco_init_{c2}"] = "print('scratch')"
app._render_code_cell(question_id={qid}, cell_id={c1}, index=1, is_active=True, is_maximized=False)
app._render_code_cell(question_id={qid}, cell_id={c2}, index=2, is_active=False, is_maximized=False)
"""
            with patch("app.render_code_editor", side_effect=lambda cell_id, saved_code, **kw: saved_code):
                at = AppTest.from_string(normal_script)
                at.run(timeout=10)
                self.assertFalse(at.exception)

                # Click "Set Submission" on Cell 1
                at.button(key=f"set_sub_cell_{c1}").click().run(timeout=10)
                self.assertFalse(at.exception)
                self.assertEqual(get_submission_cell_id(qid, db_path=db_path), c1)
                self.assertTrue(any("Submission" in m.value for m in at.markdown))
                # Monaco init state must remain untouched
                self.assertEqual(
                    at.session_state[f"_monaco_init_{c1}"],
                    "def two_sum(nums, target):\n    return [0, 1]",
                )

                # Switch designation to Cell 2
                at.button(key=f"set_sub_cell_{c2}").click().run(timeout=10)
                self.assertFalse(at.exception)
                self.assertEqual(get_submission_cell_id(qid, db_path=db_path), c2)

            # 2. Maximized mode: toggle Unset Submission on Cell 2
            max_script = f"""
from pathlib import Path
import streamlit as st
import database.db as db_mod
db_mod.DEFAULT_DB_PATH = Path({str(db_path)!r})
import app
st.session_state["_monaco_init_{c2}"] = "print('scratch')"
app._render_code_cell(question_id={qid}, cell_id={c2}, index=2, is_active=True, is_maximized=True)
"""
            with patch("app.render_code_editor", side_effect=lambda cell_id, saved_code, **kw: saved_code):
                at_max = AppTest.from_string(max_script)
                at_max.run(timeout=10)
                self.assertFalse(at_max.exception)
                self.assertTrue(any("Submission" in m.value for m in at_max.markdown))

                at_max.button(key=f"unset_sub_cell_{c2}").click().run(timeout=10)
                self.assertFalse(at_max.exception)
                self.assertIsNone(get_submission_cell_id(qid, db_path=db_path))
                self.assertEqual(at_max.session_state[f"_monaco_init_{c2}"], "print('scratch')")


if __name__ == "__main__":
    unittest.main()
