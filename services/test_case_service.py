from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

from database.db import db_session

STATUS_NOT_GENERATED = "NOT_GENERATED"
STATUS_GENERATING = "GENERATING"
STATUS_GENERATED = "GENERATED"
STATUS_FAILED = "FAILED"

GenerationStatus = Literal[
    "NOT_GENERATED",
    "GENERATING",
    "GENERATED",
    "FAILED",
]

VALID_GENERATION_STATUSES: frozenset[str] = frozenset(
    {
        STATUS_NOT_GENERATED,
        STATUS_GENERATING,
        STATUS_GENERATED,
        STATUS_FAILED,
    }
)


@dataclass(frozen=True)
class VisibleProblemDetails:
    """User-visible generated problem specification (never includes hidden test I/O)."""

    question_id: int
    generation_status: GenerationStatus
    generation_error: str = ""
    title: str = ""
    description: str = ""
    input_format: str = ""
    output_format: str = ""
    examples: tuple[dict[str, str], ...] = ()
    constraints: tuple[str, ...] = ()
    execution_format: str = "function"
    entry_point: dict[str, Any] = None  # type: ignore[assignment]
    needs_review: bool = False
    review_reason: str = ""
    provider: str = ""
    model: str = ""
    prompt_version: str = ""
    generated_at: str | None = None
    updated_at: str | None = None
    hidden_test_case_count: int = 0

    def __post_init__(self) -> None:
        if self.entry_point is None:
            object.__setattr__(self, "entry_point", {})


@dataclass(frozen=True)
class HiddenTestCaseRecord:
    """Internal hidden test case record (for persistence and judge execution only)."""

    id: int | None
    question_id: int
    case_index: int
    category: str
    input_data: dict[str, Any]
    expected_output: Any
    is_hidden: bool = True


def _safe_json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return fallback


def get_generation_status(
    question_id: int,
    db_path: Path | str | None = None,
) -> tuple[GenerationStatus, str]:
    """Return (generation_status, generation_error) for a question."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT generation_status, generation_error FROM problem_details WHERE question_id = ?",
            (int(question_id),),
        ).fetchone()
        if row is None:
            return STATUS_NOT_GENERATED, ""
        status = str(row["generation_status"] or STATUS_NOT_GENERATED)
        if status not in VALID_GENERATION_STATUSES:
            status = STATUS_NOT_GENERATED
        return status, str(row["generation_error"] or "")  # type: ignore[return-value]


def get_visible_problem_details(
    question_id: int,
    db_path: Path | str | None = None,
) -> VisibleProblemDetails | None:
    """Return user-visible generated problem details without exposing hidden test I/O."""
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT question_id, generation_status, generation_error,
                   title, description, input_format, output_format,
                   examples_json, constraints_json, execution_format, entry_point_json,
                   needs_review, review_reason, provider, model, prompt_version,
                   generated_at, updated_at
            FROM problem_details
            WHERE question_id = ?
            """,
            (int(question_id),),
        ).fetchone()
        if row is None:
            return None

        count_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM problem_test_cases WHERE question_id = ?",
            (int(question_id),),
        ).fetchone()
        hidden_count = int(count_row["cnt"]) if count_row is not None else 0

    examples_raw = _safe_json_loads(row["examples_json"], [])
    examples = tuple(
        {
            "input": str(item.get("input", "")),
            "output": str(item.get("output", "")),
            "explanation": str(item.get("explanation", "")),
        }
        for item in examples_raw
        if isinstance(item, dict)
    )

    constraints_raw = _safe_json_loads(row["constraints_json"], [])
    constraints = tuple(str(c) for c in constraints_raw if str(c).strip())

    entry_point_raw = _safe_json_loads(row["entry_point_json"], {})
    entry_point = entry_point_raw if isinstance(entry_point_raw, dict) else {}

    status = str(row["generation_status"] or STATUS_NOT_GENERATED)
    if status not in VALID_GENERATION_STATUSES:
        status = STATUS_NOT_GENERATED

    return VisibleProblemDetails(
        question_id=int(row["question_id"]),
        generation_status=status,  # type: ignore[arg-type]
        generation_error=str(row["generation_error"] or ""),
        title=str(row["title"] or ""),
        description=str(row["description"] or ""),
        input_format=str(row["input_format"] or ""),
        output_format=str(row["output_format"] or ""),
        examples=examples,
        constraints=constraints,
        execution_format=str(row["execution_format"] or "function"),
        entry_point=entry_point,
        needs_review=bool(row["needs_review"]),
        review_reason=str(row["review_reason"] or ""),
        provider=str(row["provider"] or ""),
        model=str(row["model"] or ""),
        prompt_version=str(row["prompt_version"] or ""),
        generated_at=row["generated_at"],
        updated_at=row["updated_at"],
        hidden_test_case_count=hidden_count,
    )


def mark_generation_started(
    question_id: int,
    *,
    provider: str = "",
    model: str = "",
    db_path: Path | str | None = None,
) -> None:
    """Mark a question's problem details row as GENERATING without altering existing content."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO problem_details (
                question_id, generation_status, generation_error, provider, model, updated_at
            )
            VALUES (?, ?, '', ?, ?, datetime('now'))
            ON CONFLICT(question_id) DO UPDATE SET
                generation_status = excluded.generation_status,
                generation_error = '',
                provider = excluded.provider,
                model = excluded.model,
                updated_at = datetime('now')
            """,
            (int(question_id), STATUS_GENERATING, provider, model),
        )


def mark_generation_failed(
    question_id: int,
    error_message: str,
    *,
    provider: str = "",
    model: str = "",
    db_path: Path | str | None = None,
) -> None:
    """Record a FAILED generation status and safe error without writing partial test cases."""
    safe_error = (error_message or "Problem generation failed.").strip()[:1000]
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO problem_details (
                question_id, generation_status, generation_error, provider, model, updated_at
            )
            VALUES (?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(question_id) DO UPDATE SET
                generation_status = excluded.generation_status,
                generation_error = excluded.generation_error,
                provider = excluded.provider,
                model = excluded.model,
                updated_at = datetime('now')
            """,
            (int(question_id), STATUS_FAILED, safe_error, provider, model),
        )


def save_generated_problem_atomically(
    question_id: int,
    *,
    title: str,
    description: str,
    input_format: str,
    output_format: str,
    examples: Sequence[dict[str, str]],
    constraints: Sequence[str],
    execution_format: str,
    entry_point: dict[str, Any],
    test_cases: Sequence[HiddenTestCaseRecord],
    needs_review: bool = False,
    review_reason: str = "",
    provider: str = "",
    model: str = "",
    prompt_version: str = "",
    db_path: Path | str | None = None,
) -> VisibleProblemDetails:
    """Atomically save validated problem details and hidden test cases in one SQLite transaction."""
    qid = int(question_id)
    examples_json = json.dumps(list(examples), ensure_ascii=False)
    constraints_json = json.dumps(list(constraints), ensure_ascii=False)
    entry_point_json = json.dumps(entry_point or {}, ensure_ascii=False)

    with db_session(db_path) as conn:
        exists = conn.execute("SELECT 1 FROM questions WHERE id = ?", (qid,)).fetchone()
        if exists is None:
            raise ValueError(f"Question {qid} does not exist.")

        conn.execute(
            """
            INSERT INTO problem_details (
                question_id, generation_status, generation_error,
                title, description, input_format, output_format,
                examples_json, constraints_json, execution_format, entry_point_json,
                needs_review, review_reason, provider, model, prompt_version,
                generated_at, updated_at
            )
            VALUES (
                ?, ?, '',
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                datetime('now'), datetime('now')
            )
            ON CONFLICT(question_id) DO UPDATE SET
                generation_status = excluded.generation_status,
                generation_error = '',
                title = excluded.title,
                description = excluded.description,
                input_format = excluded.input_format,
                output_format = excluded.output_format,
                examples_json = excluded.examples_json,
                constraints_json = excluded.constraints_json,
                execution_format = excluded.execution_format,
                entry_point_json = excluded.entry_point_json,
                needs_review = excluded.needs_review,
                review_reason = excluded.review_reason,
                provider = excluded.provider,
                model = excluded.model,
                prompt_version = excluded.prompt_version,
                generated_at = datetime('now'),
                updated_at = datetime('now')
            """,
            (
                qid,
                STATUS_GENERATED,
                title,
                description,
                input_format,
                output_format,
                examples_json,
                constraints_json,
                execution_format,
                entry_point_json,
                1 if needs_review else 0,
                review_reason,
                provider,
                model,
                prompt_version,
            ),
        )

        # Replace hidden test cases atomically inside the same transaction.
        conn.execute("DELETE FROM problem_test_cases WHERE question_id = ?", (qid,))
        for idx, tc in enumerate(test_cases, start=1):
            conn.execute(
                """
                INSERT INTO problem_test_cases (
                    question_id, case_index, category, input_json, expected_output_json, is_hidden
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    qid,
                    idx,
                    tc.category,
                    json.dumps(tc.input_data, ensure_ascii=False),
                    json.dumps(tc.expected_output, ensure_ascii=False),
                    1 if tc.is_hidden else 0,
                ),
            )

    details = get_visible_problem_details(qid, db_path=db_path)
    assert details is not None
    return details


def get_hidden_test_cases(
    question_id: int,
    db_path: Path | str | None = None,
) -> list[HiddenTestCaseRecord]:
    """Internal accessor returning persisted hidden test cases for automated judging only."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, question_id, case_index, category, input_json, expected_output_json, is_hidden
            FROM problem_test_cases
            WHERE question_id = ?
            ORDER BY case_index ASC, id ASC
            """,
            (int(question_id),),
        ).fetchall()

    records: list[HiddenTestCaseRecord] = []
    for r in rows:
        input_data = _safe_json_loads(r["input_json"], {})
        expected_output = json.loads(r["expected_output_json"])
        records.append(
            HiddenTestCaseRecord(
                id=int(r["id"]),
                question_id=int(r["question_id"]),
                case_index=int(r["case_index"]),
                category=str(r["category"] or "normal"),
                input_data=input_data if isinstance(input_data, dict) else {},
                expected_output=expected_output,
                is_hidden=bool(r["is_hidden"]),
            )
        )
    return records


def count_hidden_test_cases(
    question_id: int,
    db_path: Path | str | None = None,
) -> int:
    """Return the number of persisted hidden test cases for a question."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM problem_test_cases WHERE question_id = ?",
            (int(question_id),),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0


# ---------------------------------------------------------------------------
# Submission-Cell Designation
# ---------------------------------------------------------------------------


def set_submission_cell(
    question_id: int,
    cell_id: int,
    db_path: Path | str | None = None,
) -> int:
    """Designate `cell_id` as the sole submission cell for `question_id`.

    Validates that `cell_id` exists and actually belongs to `question_id`.
    Automatically replaces any previously designated submission cell for that question.
    """
    qid = int(question_id)
    cid = int(cell_id)
    with db_session(db_path) as conn:
        cell_row = conn.execute(
            "SELECT id, question_id FROM code_cells WHERE id = ?",
            (cid,),
        ).fetchone()
        if cell_row is None:
            raise ValueError(f"Code cell {cid} does not exist.")
        if int(cell_row["question_id"]) != qid:
            raise ValueError(
                f"Code cell {cid} does not belong to question {qid} and cannot be designated as its submission cell."
            )

        conn.execute(
            """
            INSERT INTO question_submission_cells (question_id, cell_id, updated_at)
            VALUES (?, ?, datetime('now'))
            ON CONFLICT(question_id) DO UPDATE SET
                cell_id = excluded.cell_id,
                updated_at = datetime('now')
            """,
            (qid, cid),
        )
    return cid


def get_submission_cell_id(
    question_id: int,
    db_path: Path | str | None = None,
) -> int | None:
    """Return the designated submission cell ID for `question_id`, or None if unset."""
    qid = int(question_id)
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT s.cell_id
            FROM question_submission_cells s
            JOIN code_cells c ON c.id = s.cell_id
            WHERE s.question_id = ? AND c.question_id = s.question_id
            """,
            (qid,),
        ).fetchone()
        return int(row["cell_id"]) if row is not None else None


def clear_submission_cell(
    question_id: int,
    db_path: Path | str | None = None,
) -> bool:
    """Remove any submission-cell designation for `question_id`."""
    qid = int(question_id)
    with db_session(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM question_submission_cells WHERE question_id = ?",
            (qid,),
        )
        return cursor.rowcount > 0


def is_submission_cell(
    question_id: int,
    cell_id: int,
    db_path: Path | str | None = None,
) -> bool:
    """Return True if `cell_id` is currently designated as the submission cell for `question_id`."""
    return get_submission_cell_id(question_id, db_path=db_path) == int(cell_id)
