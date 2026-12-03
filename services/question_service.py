from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from database.db import db_session

STATE_LAST_QUESTION_ID = "last_question_id"
STATE_LAST_CELL_ID = "last_cell_id"
STATE_EXECUTION_TIMEOUT_SECONDS = "execution_timeout_seconds"
STATE_LLM_PROVIDER = "llm_provider"
STATE_LLM_MODEL = "llm_model"

SIDEBAR_PAGE_SIZE_ALL = "All"
SIDEBAR_PAGE_SIZE_OPTIONS: tuple[int | str, ...] = (5, 10, 15, 20, SIDEBAR_PAGE_SIZE_ALL)
SIDEBAR_DEFAULT_PAGE_SIZE: int = 10


@dataclass(frozen=True)
class SidebarPageSlice:
    page: int
    total_pages: int
    start_index: int
    end_index: int
    start_display: int
    end_display: int
    total_items: int
    has_prev: bool
    has_next: bool
    page_size: int | str


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


# ---------------------------------------------------------------------------
# Question Groups
# ---------------------------------------------------------------------------


def list_groups(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM question_groups ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def create_group(title: str, db_path: Path | str | None = None) -> int:
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Group title cannot be empty.")

    with db_session(db_path) as conn:
        try:
            cursor = conn.execute(
                "INSERT INTO question_groups (title) VALUES (?)",
                (clean_title,),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"A group named '{clean_title}' already exists.") from exc
        return int(cursor.lastrowid)


def rename_group(group_id: int, new_title: str, db_path: Path | str | None = None) -> None:
    clean_title = new_title.strip()
    if not clean_title:
        raise ValueError("Group title cannot be empty.")

    with db_session(db_path) as conn:
        try:
            conn.execute(
                "UPDATE question_groups SET title = ?, updated_at = datetime('now') WHERE id = ?",
                (clean_title, group_id),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"A group named '{clean_title}' already exists.") from exc


def delete_group(group_id: int, db_path: Path | str | None = None) -> None:
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM question_groups WHERE id = ?", (group_id,))
        _cleanup_stale_app_state(conn)


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------


def list_questions(
    group_id: int | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    with db_session(db_path) as conn:
        if group_id is None:
            rows = conn.execute(
                """
                SELECT id, group_id, title, description, created_at, updated_at
                FROM questions
                ORDER BY id ASC
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, group_id, title, description, created_at, updated_at
                FROM questions
                WHERE group_id = ?
                ORDER BY id ASC
                """,
                (group_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def list_questions_by_group(
    db_path: Path | str | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Fetch all questions in a single query and group them by group_id."""
    grouped: dict[int, list[dict[str, Any]]] = {}
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, group_id, title, description, created_at, updated_at
            FROM questions
            ORDER BY id ASC
            """
        ).fetchall()
        for r in rows:
            item = dict(r)
            grouped.setdefault(int(item["group_id"]), []).append(item)
    return grouped


def get_question(question_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT q.id, q.group_id, q.title, q.description, q.created_at, q.updated_at,
                   g.title AS group_title
            FROM questions q
            JOIN question_groups g ON g.id = q.group_id
            WHERE q.id = ?
            """,
            (question_id,),
        ).fetchone()
        return _row_to_dict(row)


def create_question(
    group_id: int,
    title: str,
    description: str = "",
    db_path: Path | str | None = None,
) -> int:
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Question title cannot be empty.")

    with db_session(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO questions (group_id, title, description) VALUES (?, ?, ?)",
            (group_id, clean_title, description.strip()),
        )
        question_id = int(cursor.lastrowid)

        # Create an initial default code cell so the user can start coding immediately.
        cell_cursor = conn.execute(
            """
            INSERT INTO code_cells (question_id, title, code, position)
            VALUES (?, ?, ?, ?)
            """,
            (question_id, "Cell 1", "", 1),
        )
        cell_id = int(cell_cursor.lastrowid)

        _set_app_state_in_conn(conn, STATE_LAST_QUESTION_ID, str(question_id))
        _set_app_state_in_conn(conn, STATE_LAST_CELL_ID, str(cell_id))
        return question_id


def update_question(
    question_id: int,
    title: str,
    description: str,
    group_id: int | None = None,
    db_path: Path | str | None = None,
) -> None:
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Question title cannot be empty.")

    with db_session(db_path) as conn:
        if group_id is not None:
            conn.execute(
                """
                UPDATE questions
                SET group_id = ?, title = ?, description = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (group_id, clean_title, description.strip(), question_id),
            )
        else:
            conn.execute(
                """
                UPDATE questions
                SET title = ?, description = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (clean_title, description.strip(), question_id),
            )


def delete_question(question_id: int, db_path: Path | str | None = None) -> None:
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM questions WHERE id = ?", (question_id,))
        _cleanup_stale_app_state(conn)


# ---------------------------------------------------------------------------
# Code Cells
# ---------------------------------------------------------------------------


def get_cell(cell_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, question_id, title, code, stdout, stderr, exit_code,
                   execution_time_ms, position, created_at, updated_at, last_run_at
            FROM code_cells
            WHERE id = ?
            """,
            (cell_id,),
        ).fetchone()
        return _row_to_dict(row)


def list_cells(question_id: int, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, question_id, title, code, stdout, stderr, exit_code,
                   execution_time_ms, position, created_at, updated_at, last_run_at
            FROM code_cells
            WHERE question_id = ?
            ORDER BY position ASC, id ASC
            """,
            (question_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def create_cell(
    question_id: int,
    title: str | None = None,
    code: str = "",
    db_path: Path | str | None = None,
) -> int:
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(position), 0) AS max_pos, COUNT(*) AS cnt FROM code_cells WHERE question_id = ?",
            (question_id,),
        ).fetchone()
        next_pos = int(row["max_pos"]) + 1
        cell_title = (title or "").strip() or f"Cell {int(row['cnt']) + 1}"

        cursor = conn.execute(
            """
            INSERT INTO code_cells (question_id, title, code, position)
            VALUES (?, ?, ?, ?)
            """,
            (question_id, cell_title, code, next_pos),
        )
        cell_id = int(cursor.lastrowid)
        _set_app_state_in_conn(conn, STATE_LAST_CELL_ID, str(cell_id))
        return cell_id


def update_cell_code(
    cell_id: int,
    code: str,
    db_path: Path | str | None = None,
) -> None:
    with db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE code_cells
            SET code = ?, updated_at = datetime('now')
            WHERE id = ?
            """,
            (code, cell_id),
        )


def update_cell_title(
    cell_id: int,
    title: str,
    db_path: Path | str | None = None,
) -> None:
    clean_title = title.strip()
    if not clean_title:
        return
    with db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE code_cells
            SET title = ?, updated_at = datetime('now')
            WHERE id = ?
            """,
            (clean_title, cell_id),
        )


def save_cell_execution(
    cell_id: int,
    stdout: str,
    stderr: str,
    exit_code: int,
    execution_time_ms: int,
    db_path: Path | str | None = None,
) -> None:
    with db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE code_cells
            SET stdout = ?,
                stderr = ?,
                exit_code = ?,
                execution_time_ms = ?,
                last_run_at = datetime('now'),
                updated_at = datetime('now')
            WHERE id = ?
            """,
            (stdout, stderr, exit_code, execution_time_ms, cell_id),
        )


def delete_cell(cell_id: int, db_path: Path | str | None = None) -> None:
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM code_cells WHERE id = ?", (cell_id,))
        _cleanup_stale_app_state(conn)


# ---------------------------------------------------------------------------
# App State (Last Opened Question & Last Selected Cell)
# ---------------------------------------------------------------------------


def _set_app_state_in_conn(conn: sqlite3.Connection, key: str, value: str | None) -> None:
    if value is None:
        conn.execute("DELETE FROM app_state WHERE key = ?", (key,))
    else:
        conn.execute(
            """
            INSERT INTO app_state (key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )


def _get_app_state_in_conn(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM app_state WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row is not None and row["value"] is not None else None


def _cleanup_stale_app_state(conn: sqlite3.Connection) -> None:
    last_q = _get_app_state_in_conn(conn, STATE_LAST_QUESTION_ID)
    if last_q is not None:
        exists = conn.execute("SELECT 1 FROM questions WHERE id = ?", (int(last_q),)).fetchone()
        if exists is None:
            _set_app_state_in_conn(conn, STATE_LAST_QUESTION_ID, None)

    last_c = _get_app_state_in_conn(conn, STATE_LAST_CELL_ID)
    if last_c is not None:
        exists = conn.execute("SELECT 1 FROM code_cells WHERE id = ?", (int(last_c),)).fetchone()
        if exists is None:
            _set_app_state_in_conn(conn, STATE_LAST_CELL_ID, None)


def set_last_question_id(question_id: int | None, db_path: Path | str | None = None) -> None:
    with db_session(db_path) as conn:
        _set_app_state_in_conn(
            conn,
            STATE_LAST_QUESTION_ID,
            str(question_id) if question_id is not None else None,
        )


def get_last_question_id(db_path: Path | str | None = None) -> int | None:
    with db_session(db_path) as conn:
        raw = _get_app_state_in_conn(conn, STATE_LAST_QUESTION_ID)
        if raw is None:
            return None
        try:
            question_id = int(raw)
        except ValueError:
            return None
        exists = conn.execute("SELECT 1 FROM questions WHERE id = ?", (question_id,)).fetchone()
        return question_id if exists is not None else None


def set_last_cell_id(cell_id: int | None, db_path: Path | str | None = None) -> None:
    with db_session(db_path) as conn:
        _set_app_state_in_conn(
            conn,
            STATE_LAST_CELL_ID,
            str(cell_id) if cell_id is not None else None,
        )


def get_last_cell_id(db_path: Path | str | None = None) -> int | None:
    with db_session(db_path) as conn:
        raw = _get_app_state_in_conn(conn, STATE_LAST_CELL_ID)
        if raw is None:
            return None
        try:
            cell_id = int(raw)
        except ValueError:
            return None
        exists = conn.execute("SELECT 1 FROM code_cells WHERE id = ?", (cell_id,)).fetchone()
        return cell_id if exists is not None else None


def get_execution_timeout_seconds(
    default: float = 10.0,
    db_path: Path | str | None = None,
) -> float:
    with db_session(db_path) as conn:
        raw = _get_app_state_in_conn(conn, STATE_EXECUTION_TIMEOUT_SECONDS)
        if raw is None:
            return default
        try:
            value = float(raw)
        except ValueError:
            return default
        return value if value > 0 else default


def set_execution_timeout_seconds(
    timeout_seconds: float,
    db_path: Path | str | None = None,
) -> None:
    with db_session(db_path) as conn:
        _set_app_state_in_conn(
            conn,
            STATE_EXECUTION_TIMEOUT_SECONDS,
            str(float(timeout_seconds)),
        )


def get_llm_settings(db_path: Path | str | None = None) -> tuple[str, str]:
    """Return persisted (provider_name, model_name), falling back to registry defaults."""
    from services.llm.base_provider import LLMConfigurationError
    from services.llm.model_registry import (
        get_default_provider_and_model,
        get_provider_spec,
        is_valid_provider,
        validate_model_for_provider,
    )

    default_provider, default_model = get_default_provider_and_model()
    with db_session(db_path) as conn:
        saved_provider = _get_app_state_in_conn(conn, STATE_LLM_PROVIDER)
        saved_model = _get_app_state_in_conn(conn, STATE_LLM_MODEL)

    provider = (
        saved_provider.strip().lower()
        if saved_provider and is_valid_provider(saved_provider)
        else default_provider
    )
    spec = get_provider_spec(provider)

    if saved_model and saved_model.strip():
        try:
            validated_model = validate_model_for_provider(
                provider,
                saved_model.strip(),
                allow_custom=True,
            )
            return provider, validated_model
        except LLMConfigurationError:
            pass

    fallback_model = default_model if provider == default_provider else spec.default_model
    return provider, fallback_model


def set_llm_settings(
    provider_name: str,
    model_name: str,
    db_path: Path | str | None = None,
) -> tuple[str, str]:
    """Validate and persist (provider_name, model_name) in SQLite app_state."""
    from services.llm.model_registry import (
        get_provider_spec,
        validate_model_for_provider,
    )

    spec = get_provider_spec(provider_name)
    validated_model = validate_model_for_provider(
        spec.name,
        model_name,
        allow_custom=True,
    )
    with db_session(db_path) as conn:
        _set_app_state_in_conn(conn, STATE_LLM_PROVIDER, spec.name)
        _set_app_state_in_conn(conn, STATE_LLM_MODEL, validated_model)
    return spec.name, validated_model


# ---------------------------------------------------------------------------
# Dynamic Numbering & Sidebar Pagination Helpers (UI-Independent)
# ---------------------------------------------------------------------------


def format_numbered_question_title(number: int, title: str) -> str:
    """Format a question title with its 1-based group display number."""
    return f"{int(number)}) {title}"


def get_question_number_in_group(
    question_id: int,
    group_questions: Sequence[dict[str, Any]],
) -> int | None:
    """Return the 1-based sequential number of `question_id` within its group."""
    for idx, q in enumerate(group_questions, start=1):
        if int(q["id"]) == int(question_id):
            return idx
    return None


def paginate_group_questions(
    questions: Sequence[dict[str, Any]],
    page: int = 1,
    page_size: int | str = SIDEBAR_DEFAULT_PAGE_SIZE,
) -> tuple[list[tuple[int, dict[str, Any]]], SidebarPageSlice]:
    """Slice a group's questions for sidebar pagination while keeping continuous 1-based numbering."""
    total = len(questions)
    if total == 0:
        return [], SidebarPageSlice(
            page=1,
            total_pages=1,
            start_index=0,
            end_index=0,
            start_display=0,
            end_display=0,
            total_items=0,
            has_prev=False,
            has_next=False,
            page_size=page_size,
        )

    if page_size == SIDEBAR_PAGE_SIZE_ALL:
        meta = SidebarPageSlice(
            page=1,
            total_pages=1,
            start_index=0,
            end_index=total,
            start_display=1,
            end_display=total,
            total_items=total,
            has_prev=False,
            has_next=False,
            page_size=SIDEBAR_PAGE_SIZE_ALL,
        )
        numbered = [(idx, q) for idx, q in enumerate(questions, start=1)]
        return numbered, meta

    numeric_size = int(page_size)
    if numeric_size <= 0:
        raise ValueError("Sidebar page size must be a positive integer or 'All'.")

    total_pages = max(1, math.ceil(total / numeric_size))
    safe_page = max(1, min(int(page), total_pages))
    start_idx = (safe_page - 1) * numeric_size
    end_idx = min(total, start_idx + numeric_size)

    meta = SidebarPageSlice(
        page=safe_page,
        total_pages=total_pages,
        start_index=start_idx,
        end_index=end_idx,
        start_display=start_idx + 1,
        end_display=end_idx,
        total_items=total,
        has_prev=safe_page > 1,
        has_next=safe_page < total_pages,
        page_size=numeric_size,
    )
    numbered = [
        (start_idx + offset + 1, q)
        for offset, q in enumerate(questions[start_idx:end_idx])
    ]
    return numbered, meta
