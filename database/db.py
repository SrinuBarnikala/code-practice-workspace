from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = Path(
    os.environ.get("CODING_TRACKER_DB_PATH") or (PROJECT_ROOT / "data" / "coding_practice.db")
)
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
CURRENT_SCHEMA_VERSION = 4

_MIGRATION_V1_SQL = """
CREATE TABLE IF NOT EXISTS problem_details (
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

CREATE TABLE IF NOT EXISTS problem_test_cases (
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

CREATE INDEX IF NOT EXISTS idx_problem_test_cases_question_id
    ON problem_test_cases(question_id, case_index, id);
""".strip()

_MIGRATION_V2_SQL = """
CREATE TABLE IF NOT EXISTS question_submission_cells (
    question_id INTEGER PRIMARY KEY,
    cell_id INTEGER NOT NULL UNIQUE,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE,
    FOREIGN KEY (cell_id) REFERENCES code_cells(id) ON DELETE CASCADE
);
""".strip()

_MIGRATION_V3_SQL = """
CREATE TABLE IF NOT EXISTS judge_executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id INTEGER NOT NULL,
    cell_id INTEGER NOT NULL,
    code_hash TEXT NOT NULL DEFAULT '',
    overall_status TEXT NOT NULL,
    total_cases INTEGER NOT NULL DEFAULT 0,
    passed_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    total_execution_time_ms INTEGER NOT NULL DEFAULT 0,
    case_results_json TEXT NOT NULL DEFAULT '[]',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE,
    FOREIGN KEY (cell_id) REFERENCES code_cells(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_judge_executions_question_cell
    ON judge_executions(question_id, cell_id, id DESC);
""".strip()

_MIGRATION_V4_SQL = """
CREATE TABLE IF NOT EXISTS complexity_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id INTEGER NOT NULL,
    cell_id INTEGER NOT NULL,
    code_hash TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    time_complexity TEXT NOT NULL,
    auxiliary_space TEXT NOT NULL,
    total_space TEXT NOT NULL DEFAULT '',
    explanation TEXT NOT NULL,
    assumptions_json TEXT NOT NULL DEFAULT '[]',
    analysis_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (question_id) REFERENCES questions(id) ON DELETE CASCADE,
    FOREIGN KEY (cell_id) REFERENCES code_cells(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_complexity_analyses_lookup
    ON complexity_analyses(question_id, cell_id, code_hash, provider, model, prompt_version, id DESC);
""".strip()


def get_schema_version(conn: sqlite3.Connection) -> int:
    """Return the current SQLite PRAGMA user_version integer."""
    row = conn.execute("PRAGMA user_version;").fetchone()
    return int(row[0]) if row is not None else 0


def apply_migrations(conn: sqlite3.Connection) -> int:
    """Apply additive, idempotent schema migrations using PRAGMA user_version.

    Never drops or recreates existing tables; preserves all existing data.
    """
    version = get_schema_version(conn)
    if version < 1:
        conn.executescript(_MIGRATION_V1_SQL)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA user_version = 1;")
        version = 1
    if version < 2:
        conn.executescript(_MIGRATION_V2_SQL)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA user_version = 2;")
        version = 2
    if version < 3:
        conn.executescript(_MIGRATION_V3_SQL)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA user_version = 3;")
        version = 3
    if version < 4:
        conn.executescript(_MIGRATION_V4_SQL)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA user_version = 4;")
        version = 4
    return version


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Create a configured SQLite connection with foreign keys and Row factory."""
    target_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success, rolls back on error, and closes."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    """Initialize the database schema, WAL mode, and additive migrations safely."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with db_session(db_path) as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON;")
        apply_migrations(conn)
