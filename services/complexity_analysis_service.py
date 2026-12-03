from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from database.db import db_session
from services import question_service as qs
from services.judge_service import compute_code_hash
from services.llm.base_provider import BaseLLMProvider
from services.llm.provider_factory import get_llm_provider
from services.test_case_service import get_visible_problem_details

COMPLEXITY_PROMPT_VERSION = "v1"

_PLACEHOLDER_STRINGS: frozenset[str] = frozenset(
    {"tbd", "todo", "n/a", "placeholder", "fixme", "..."}
)

COMPLEXITY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "time_complexity": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "best": {"type": "string"},
                "average": {"type": "string"},
                "worst": {"type": "string"},
            },
            "required": ["summary", "best", "average", "worst"],
            "additionalProperties": False,
        },
        "auxiliary_space": {"type": "string"},
        "output_space": {"type": "string"},
        "total_space": {"type": "string"},
        "explanation": {"type": "string"},
        "key_code_sections": {
            "type": "array",
            "items": {"type": "string"},
        },
        "assumptions": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": [
        "time_complexity",
        "auxiliary_space",
        "output_space",
        "total_space",
        "explanation",
        "key_code_sections",
        "assumptions",
    ],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = (
    "You are an expert Python algorithms and complexity analyst. "
    "Perform a careful static time and space complexity analysis of the EXACT Python code written by the user.\n\n"
    "Rules:\n"
    "1. Analyze the user's actual implementation as written—not the theoretically optimal algorithm for the problem.\n"
    "2. Identify loops, nested loops, recursion depth/branching, sorting (e.g., Timsort O(n log n)), "
    "slicing/copying, string concatenation, and Python data-structure operations (dict/set hash lookups, list pops/appends, heaps, etc.).\n"
    "3. Explain step by step how the time complexity is derived.\n"
    "4. Clearly distinguish auxiliary space (extra memory excluding input and output) from output space and total space.\n"
    "5. Leave best, average, output_space, or total_space as an empty string \"\" if not separately meaningful—do not invent artificial values.\n"
    "6. Explicitly list assumptions and caveats (input variable definitions like n/m, hash-table average vs worst case, library operations, recursion stack, or uncertainty).\n"
    "7. Never include placeholders like TBD or TODO."
)


class ComplexityValidationError(ValueError):
    """Raised when an LLM complexity analysis response fails strict local validation."""


@dataclass(frozen=True)
class ComplexityAnalysisRecord:
    """Persisted AI-assisted static complexity analysis for a specific code snapshot."""

    id: int | None
    question_id: int
    cell_id: int
    code_hash: str
    provider: str
    model: str
    prompt_version: str
    time_complexity: str
    time_best: str
    time_average: str
    time_worst: str
    auxiliary_space: str
    output_space: str
    total_space: str
    explanation: str
    key_code_sections: tuple[str, ...]
    assumptions: tuple[str, ...]
    created_at: str | None = None


@dataclass(frozen=True)
class ComplexityCacheState:
    """Cache and staleness state for a code cell's current code and active LLM config."""

    current: ComplexityAnalysisRecord | None
    latest_any: ComplexityAnalysisRecord | None
    is_stale: bool = False
    stale_reason: str = ""


@dataclass(frozen=True)
class ComplexityAnalysisOutcome:
    """Result of an explicit Analyze Complexity request."""

    record: ComplexityAnalysisRecord
    from_cache: bool


def _is_placeholder(text: str) -> bool:
    return text.strip().lower() in _PLACEHOLDER_STRINGS


def build_complexity_prompt(
    question: dict[str, Any],
    code: str,
    *,
    db_path: Path | str | None = None,
) -> str:
    """Build the static complexity analysis prompt from the user's actual cell code and visible problem context."""
    qid = int(question["id"])
    visible = get_visible_problem_details(qid, db_path=db_path)

    title = (visible.title if visible and visible.title else str(question.get("title") or "")).strip()
    description = (
        visible.description
        if visible and visible.description
        else str(question.get("description") or "")
    ).strip()

    lines = [
        "Analyze the time and space complexity of the following Python code as written.",
        "",
        f"Problem Title: {title or 'Untitled Question'}",
    ]
    if description:
        lines.extend(["", "Problem Description:", description])
    if visible and visible.constraints:
        lines.extend(["", "Constraints:"])
        lines.extend(f"- {c}" for c in visible.constraints)
    if visible and visible.execution_format:
        lines.extend(["", f"Execution Format: {visible.execution_format}"])

    lines.extend(["", "User's Python Code:", "```python", code.rstrip(), "```"])
    return "\n".join(lines)


def validate_complexity_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate an LLM complexity analysis JSON response before persisting."""
    if not isinstance(data, dict):
        raise ComplexityValidationError("Complexity analysis response must be a JSON object.")

    raw_time = data.get("time_complexity")
    if isinstance(raw_time, str):
        summary = raw_time.strip()
        time_best = ""
        time_average = ""
        time_worst = summary
    elif isinstance(raw_time, dict):
        time_best = str(raw_time.get("best") or "").strip()
        time_average = str(raw_time.get("average") or "").strip()
        time_worst = str(raw_time.get("worst") or "").strip()
        summary = str(raw_time.get("summary") or time_worst or time_average or time_best).strip()
    else:
        raise ComplexityValidationError("Response is missing a valid 'time_complexity' field.")

    if not summary or _is_placeholder(summary):
        raise ComplexityValidationError("Response is missing a valid time complexity summary.")
    if not time_worst:
        time_worst = summary

    auxiliary_space = str(data.get("auxiliary_space") or "").strip()
    if not auxiliary_space or _is_placeholder(auxiliary_space):
        raise ComplexityValidationError("Response is missing a valid 'auxiliary_space' complexity.")

    output_space = str(data.get("output_space") or "").strip()
    total_space = str(data.get("total_space") or "").strip()
    if _is_placeholder(output_space):
        output_space = ""
    if _is_placeholder(total_space):
        total_space = ""

    explanation = str(data.get("explanation") or "").strip()
    if not explanation or _is_placeholder(explanation):
        raise ComplexityValidationError("Response is missing a valid 'explanation'.")

    raw_sections = data.get("key_code_sections")
    if raw_sections is None:
        raw_sections = data.get("observations", [])
    if not isinstance(raw_sections, list):
        raise ComplexityValidationError("'key_code_sections' must be a list of strings.")
    key_sections = [
        str(s).strip()
        for s in raw_sections
        if isinstance(s, str) and str(s).strip() and not _is_placeholder(str(s))
    ]

    raw_assumptions = data.get("assumptions", [])
    if not isinstance(raw_assumptions, list):
        raise ComplexityValidationError("'assumptions' must be a list of strings.")
    assumptions = [
        str(a).strip()
        for a in raw_assumptions
        if isinstance(a, str) and str(a).strip() and not _is_placeholder(str(a))
    ]

    return {
        "time_complexity": summary,
        "time_best": "" if _is_placeholder(time_best) else time_best,
        "time_average": "" if _is_placeholder(time_average) else time_average,
        "time_worst": time_worst,
        "auxiliary_space": auxiliary_space,
        "output_space": output_space,
        "total_space": total_space,
        "explanation": explanation,
        "key_code_sections": key_sections,
        "assumptions": assumptions,
    }


def _row_to_record(row: Any) -> ComplexityAnalysisRecord:
    try:
        extra = json.loads(row["analysis_json"] or "{}")
    except (ValueError, TypeError):
        extra = {}
    if not isinstance(extra, dict):
        extra = {}

    try:
        assumptions_raw = json.loads(row["assumptions_json"] or "[]")
    except (ValueError, TypeError):
        assumptions_raw = []
    assumptions = tuple(str(a) for a in assumptions_raw if str(a).strip()) if isinstance(assumptions_raw, list) else ()

    sections_raw = extra.get("key_code_sections", [])
    sections = tuple(str(s) for s in sections_raw if str(s).strip()) if isinstance(sections_raw, list) else ()

    return ComplexityAnalysisRecord(
        id=int(row["id"]),
        question_id=int(row["question_id"]),
        cell_id=int(row["cell_id"]),
        code_hash=str(row["code_hash"]),
        provider=str(row["provider"]),
        model=str(row["model"]),
        prompt_version=str(row["prompt_version"]),
        time_complexity=str(row["time_complexity"]),
        time_best=str(extra.get("time_best") or ""),
        time_average=str(extra.get("time_average") or ""),
        time_worst=str(extra.get("time_worst") or row["time_complexity"]),
        auxiliary_space=str(row["auxiliary_space"]),
        output_space=str(extra.get("output_space") or ""),
        total_space=str(row["total_space"] or ""),
        explanation=str(row["explanation"]),
        key_code_sections=sections,
        assumptions=assumptions,
        created_at=row["created_at"],
    )


def get_cached_complexity_analysis(
    question_id: int,
    cell_id: int,
    code_hash: str,
    provider: str,
    model: str,
    *,
    prompt_version: str = COMPLEXITY_PROMPT_VERSION,
    db_path: Path | str | None = None,
) -> ComplexityAnalysisRecord | None:
    """Look up the newest cached analysis matching the exact cache key."""
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, question_id, cell_id, code_hash, provider, model, prompt_version,
                   time_complexity, auxiliary_space, total_space, explanation,
                   assumptions_json, analysis_json, created_at
            FROM complexity_analyses
            WHERE question_id = ?
              AND cell_id = ?
              AND code_hash = ?
              AND provider = ?
              AND model = ?
              AND prompt_version = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (int(question_id), int(cell_id), code_hash, provider, model, prompt_version),
        ).fetchone()
    return _row_to_record(row) if row is not None else None


def list_complexity_analyses(
    question_id: int,
    cell_id: int,
    *,
    limit: int = 5,
    db_path: Path | str | None = None,
) -> list[ComplexityAnalysisRecord]:
    """Return historical complexity analyses for a code cell, newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, question_id, cell_id, code_hash, provider, model, prompt_version,
                   time_complexity, auxiliary_space, total_space, explanation,
                   assumptions_json, analysis_json, created_at
            FROM complexity_analyses
            WHERE question_id = ? AND cell_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(question_id), int(cell_id), max(1, int(limit))),
        ).fetchall()
    return [_row_to_record(r) for r in rows]


def get_complexity_state(
    question_id: int,
    cell_id: int,
    current_code: str,
    *,
    provider_name: str | None = None,
    model_name: str | None = None,
    db_path: Path | str | None = None,
) -> ComplexityCacheState:
    """Return the current cached analysis or stale status for a cell (makes zero LLM calls)."""
    if provider_name and model_name:
        prov, mod = provider_name, model_name
    else:
        prov, mod = qs.get_llm_settings(db_path=db_path)

    code_hash = compute_code_hash(current_code)
    exact = get_cached_complexity_analysis(
        question_id,
        cell_id,
        code_hash,
        prov,
        mod,
        prompt_version=COMPLEXITY_PROMPT_VERSION,
        db_path=db_path,
    )
    if exact is not None:
        return ComplexityCacheState(
            current=exact,
            latest_any=exact,
            is_stale=False,
            stale_reason="",
        )

    history = list_complexity_analyses(question_id, cell_id, limit=1, db_path=db_path)
    if not history:
        return ComplexityCacheState(current=None, latest_any=None, is_stale=False, stale_reason="")

    latest = history[0]
    if latest.code_hash != code_hash:
        reason = "Code has changed since the previous complexity analysis. Click Analyze Complexity for an updated estimate."
    elif (latest.provider, latest.model) != (prov, mod):
        reason = (
            f"Active LLM changed from {latest.provider} · {latest.model} to {prov} · {mod}. "
            "Click Analyze Complexity to run with the selected model."
        )
    else:
        reason = "Previous complexity analysis is outdated. Click Analyze Complexity to refresh."

    return ComplexityCacheState(
        current=None,
        latest_any=latest,
        is_stale=True,
        stale_reason=reason,
    )


def save_complexity_analysis(
    question_id: int,
    cell_id: int,
    *,
    code_hash: str,
    provider: str,
    model: str,
    prompt_version: str,
    validated: dict[str, Any],
    db_path: Path | str | None = None,
) -> ComplexityAnalysisRecord:
    """Append a new complexity analysis record to SQLite without overwriting historical rows."""
    extra_json = json.dumps(
        {
            "time_best": validated["time_best"],
            "time_average": validated["time_average"],
            "time_worst": validated["time_worst"],
            "output_space": validated["output_space"],
            "key_code_sections": validated["key_code_sections"],
        },
        ensure_ascii=False,
    )
    assumptions_json = json.dumps(validated["assumptions"], ensure_ascii=False)

    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO complexity_analyses (
                question_id, cell_id, code_hash, provider, model, prompt_version,
                time_complexity, auxiliary_space, total_space, explanation,
                assumptions_json, analysis_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(question_id),
                int(cell_id),
                code_hash,
                provider,
                model,
                prompt_version,
                validated["time_complexity"],
                validated["auxiliary_space"],
                validated["total_space"],
                validated["explanation"],
                assumptions_json,
                extra_json,
            ),
        )
        new_id = int(cursor.lastrowid)
        row = conn.execute(
            """
            SELECT id, question_id, cell_id, code_hash, provider, model, prompt_version,
                   time_complexity, auxiliary_space, total_space, explanation,
                   assumptions_json, analysis_json, created_at
            FROM complexity_analyses
            WHERE id = ?
            """,
            (new_id,),
        ).fetchone()
    assert row is not None
    return _row_to_record(row)


def analyze_code_complexity(
    question_id: int,
    cell_id: int,
    *,
    code: str | None = None,
    force_refresh: bool = False,
    provider: BaseLLMProvider | None = None,
    provider_name: str | None = None,
    model_name: str | None = None,
    timeout_seconds: float = 45.0,
    db_path: Path | str | None = None,
) -> ComplexityAnalysisOutcome:
    """Explicitly analyze time and space complexity of a code cell's actual Python code.

    Works for any code cell (experimental or submission). Uses exact caching on
    (question_id, cell_id, code_hash, provider, model, prompt_version) unless
    `force_refresh=True`.
    """
    qid = int(question_id)
    cid = int(cell_id)

    question = qs.get_question(qid, db_path=db_path)
    if question is None:
        raise ValueError(f"Question {qid} does not exist.")

    cell = qs.get_cell(cid, db_path=db_path)
    if cell is None:
        raise ValueError(f"Code cell {cid} does not exist.")
    if int(cell["question_id"]) != qid:
        raise ValueError(f"Code cell {cid} does not belong to question {qid}.")

    source_code = code if code is not None else str(cell["code"] or "")
    if not source_code.strip():
        raise ValueError("Cannot analyze complexity of an empty code cell. Write some Python code first.")

    if provider is not None:
        resolved_provider = provider.provider_name
        resolved_model = provider.model_name
    elif provider_name and model_name:
        resolved_provider = provider_name
        resolved_model = model_name
    else:
        resolved_provider, resolved_model = qs.get_llm_settings(db_path=db_path)

    code_hash = compute_code_hash(source_code)

    if not force_refresh:
        cached = get_cached_complexity_analysis(
            qid,
            cid,
            code_hash,
            resolved_provider,
            resolved_model,
            prompt_version=COMPLEXITY_PROMPT_VERSION,
            db_path=db_path,
        )
        if cached is not None:
            return ComplexityAnalysisOutcome(record=cached, from_cache=True)

    active_provider = (
        provider
        if provider is not None
        else get_llm_provider(
            provider_name=resolved_provider,
            model_name=resolved_model,
        )
    )

    prompt = build_complexity_prompt(question, source_code, db_path=db_path)
    llm_response = active_provider.generate_structured(
        prompt=prompt,
        response_schema=COMPLEXITY_JSON_SCHEMA,
        schema_name="complexity_analysis",
        system_prompt=_SYSTEM_PROMPT,
        temperature=0.0,
        timeout_seconds=timeout_seconds,
    )

    validated = validate_complexity_payload(llm_response.data)
    saved = save_complexity_analysis(
        qid,
        cid,
        code_hash=code_hash,
        provider=resolved_provider,
        model=resolved_model,
        prompt_version=COMPLEXITY_PROMPT_VERSION,
        validated=validated,
        db_path=db_path,
    )
    return ComplexityAnalysisOutcome(record=saved, from_cache=False)
