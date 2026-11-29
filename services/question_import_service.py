from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence, TypeVar

from database.db import db_session
from services.question_service import (
    STATE_LAST_CELL_ID,
    STATE_LAST_QUESTION_ID,
    _set_app_state_in_conn,
)

T = TypeVar("T")

PAGE_SIZE_ALL = "All"
PAGE_SIZE_OPTIONS: tuple[int | str, ...] = (5, 10, 15, 20, PAGE_SIZE_ALL)
DEFAULT_PAGE_SIZE: int = 5


@dataclass(frozen=True)
class ImportQuestionItem:
    title: str
    description: str = ""


@dataclass(frozen=True)
class BulkImportResult:
    group_id: int
    group_title: str
    created_new_group: bool
    imported_count: int
    question_ids: tuple[int, ...]
    first_cell_id: int | None


@dataclass(frozen=True)
class PaginationSlice:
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


def compute_pagination(
    total_items: int,
    page: int,
    page_size: int | str = DEFAULT_PAGE_SIZE,
) -> PaginationSlice:
    """Compute bounded pagination metadata for 5/10/15/20/'All' page sizes."""
    total = max(0, int(total_items))
    if total == 0:
        return PaginationSlice(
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

    if page_size == PAGE_SIZE_ALL:
        return PaginationSlice(
            page=1,
            total_pages=1,
            start_index=0,
            end_index=total,
            start_display=1,
            end_display=total,
            total_items=total,
            has_prev=False,
            has_next=False,
            page_size=PAGE_SIZE_ALL,
        )

    numeric_size = int(page_size)
    if numeric_size <= 0:
        raise ValueError("Page size must be a positive integer or 'All'.")

    total_pages = max(1, math.ceil(total / numeric_size))
    safe_page = max(1, min(int(page), total_pages))
    start_idx = (safe_page - 1) * numeric_size
    end_idx = min(total, start_idx + numeric_size)

    return PaginationSlice(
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


def slice_page_items(
    items: Sequence[T],
    page: int,
    page_size: int | str = DEFAULT_PAGE_SIZE,
) -> tuple[list[T], PaginationSlice]:
    """Return the items belonging to `page` without mutating or reordering `items`."""
    meta = compute_pagination(len(items), page=page, page_size=page_size)
    return list(items[meta.start_index : meta.end_index]), meta


def bulk_import_questions(
    questions: Sequence[ImportQuestionItem],
    *,
    group_mode: Literal["new", "existing"],
    new_group_title: str = "",
    existing_group_id: int | None = None,
    db_path: Path | str | None = None,
) -> BulkImportResult:
    """Atomically resolve/create a destination group and import questions with Code Cell 1.

    Uses a single SQLite transaction via `db_session`: if any validation or insert
    step fails, the entire operation (including newly created groups) is rolled back.
    """
    if not questions:
        raise ValueError("No questions selected for import.")

    cleaned_items: list[ImportQuestionItem] = []
    for idx, item in enumerate(questions, start=1):
        clean_title = (item.title or "").strip()
        if not clean_title:
            raise ValueError(f"Selected question #{idx} has an empty title.")
        cleaned_items.append(
            ImportQuestionItem(
                title=clean_title,
                description=(item.description or "").strip(),
            )
        )

    if group_mode not in ("new", "existing"):
        raise ValueError(f"Invalid group_mode '{group_mode}'. Expected 'new' or 'existing'.")

    with db_session(db_path) as conn:
        created_new_group = False
        if group_mode == "new":
            clean_group = new_group_title.strip()
            if not clean_group:
                raise ValueError("New group name cannot be empty.")
            try:
                cursor = conn.execute(
                    "INSERT INTO question_groups (title) VALUES (?)",
                    (clean_group,),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"A group named '{clean_group}' already exists.") from exc
            group_id = int(cursor.lastrowid)
            group_title = clean_group
            created_new_group = True
        else:
            if existing_group_id is None:
                raise ValueError("Please select an existing destination group.")
            row = conn.execute(
                "SELECT id, title FROM question_groups WHERE id = ?",
                (int(existing_group_id),),
            ).fetchone()
            if row is None:
                raise ValueError("The selected destination group no longer exists.")
            group_id = int(row["id"])
            group_title = str(row["title"])

        imported_question_ids: list[int] = []
        first_cell_id: int | None = None

        for item in cleaned_items:
            q_cursor = conn.execute(
                "INSERT INTO questions (group_id, title, description) VALUES (?, ?, ?)",
                (group_id, item.title, item.description),
            )
            question_id = int(q_cursor.lastrowid)
            imported_question_ids.append(question_id)

            c_cursor = conn.execute(
                """
                INSERT INTO code_cells (question_id, title, code, position)
                VALUES (?, ?, ?, ?)
                """,
                (question_id, "Cell 1", "", 1),
            )
            if first_cell_id is None:
                first_cell_id = int(c_cursor.lastrowid)

        if imported_question_ids:
            _set_app_state_in_conn(conn, STATE_LAST_QUESTION_ID, str(imported_question_ids[0]))
        if first_cell_id is not None:
            _set_app_state_in_conn(conn, STATE_LAST_CELL_ID, str(first_cell_id))

        return BulkImportResult(
            group_id=group_id,
            group_title=group_title,
            created_new_group=created_new_group,
            imported_count=len(imported_question_ids),
            question_ids=tuple(imported_question_ids),
            first_cell_id=first_cell_id,
        )
