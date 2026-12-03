from __future__ import annotations

import json
import keyword
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from database.db import DEFAULT_DB_PATH
from services import question_service as qs
from services.llm.base_provider import BaseLLMProvider, LLMError, sanitize_error_message
from services.llm.provider_factory import get_llm_provider
from services.test_case_service import (
    STATUS_FAILED,
    STATUS_GENERATED,
    STATUS_GENERATING,
    STATUS_NOT_GENERATED,
    GenerationStatus,
    HiddenTestCaseRecord,
    VisibleProblemDetails,
    get_generation_status,
    get_visible_problem_details,
    mark_generation_failed,
    mark_generation_started,
    save_generated_problem_atomically,
)

PROMPT_VERSION = "v1"

EXECUTION_FORMAT_FUNCTION = "function"
EXECUTION_FORMAT_STDIN_STDOUT = "stdin_stdout"
EXECUTION_FORMAT_AMBIGUOUS = "ambiguous"

VALID_EXECUTION_FORMATS: frozenset[str] = frozenset(
    {
        EXECUTION_FORMAT_FUNCTION,
        EXECUTION_FORMAT_STDIN_STDOUT,
        EXECUTION_FORMAT_AMBIGUOUS,
    }
)

VALID_TEST_CATEGORIES: frozenset[str] = frozenset(
    {"basic", "normal", "edge", "boundary", "large"}
)

_DISALLOWED_FUNCTION_NAMES: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "open", "__import__", "input", "print"}
)

_PLACEHOLDER_STRINGS: frozenset[str] = frozenset(
    {"tbd", "todo", "n/a", "none", "...", "placeholder", "fixme"}
)

# Strict JSON Schema compatible with OpenAI & Groq Structured Outputs (strict: true).
# Arbitrary-typed Python test inputs and expected outputs are carried as JSON-encoded
# strings (`input_json`, `expected_output_json`) and strictly parsed/validated locally.
PROBLEM_GENERATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "description": {"type": "string"},
        "input_format": {"type": "string"},
        "output_format": {"type": "string"},
        "examples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "input": {"type": "string"},
                    "output": {"type": "string"},
                    "explanation": {"type": "string"},
                },
                "required": ["input", "output", "explanation"],
                "additionalProperties": False,
            },
        },
        "constraints": {
            "type": "array",
            "items": {"type": "string"},
        },
        "execution_format": {
            "type": "string",
            "enum": [
                EXECUTION_FORMAT_FUNCTION,
                EXECUTION_FORMAT_STDIN_STDOUT,
                EXECUTION_FORMAT_AMBIGUOUS,
            ],
        },
        "entry_point": {
            "type": "object",
            "properties": {
                "function_name": {"type": "string"},
                "parameters": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["function_name", "parameters"],
            "additionalProperties": False,
        },
        "needs_review": {"type": "boolean"},
        "review_reason": {"type": "string"},
        "test_cases": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["basic", "normal", "edge", "boundary", "large"],
                    },
                    "input_json": {"type": "string"},
                    "expected_output_json": {"type": "string"},
                },
                "required": ["category", "input_json", "expected_output_json"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "title",
        "description",
        "input_format",
        "output_format",
        "examples",
        "constraints",
        "execution_format",
        "entry_point",
        "needs_review",
        "review_reason",
        "test_cases",
    ],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = (
    "You are an expert Python coding-problem author and test-case engineer. "
    "Given a coding practice question, produce a clean, unambiguous problem specification "
    "and deterministic hidden test cases.\n\n"
    "Rules:\n"
    "1. Prioritize execution_format='function' whenever the problem can be solved by a pure Python function.\n"
    "2. Use execution_format='stdin_stdout' only when the problem explicitly requires reading from standard input and printing to standard output.\n"
    "3. Use execution_format='ambiguous' and set needs_review=true (with a clear review_reason and empty test_cases=[]) if the problem cannot be reliably auto-judged (e.g., open-ended design, non-deterministic output without unique answer, or missing critical specification).\n"
    "4. For execution_format='function', provide a valid Python snake_case entry_point.function_name and parameter names, and encode each test case's input_json as a JSON object string: {\"args\": [...], \"kwargs\": {}}.\n"
    "5. For execution_format='stdin_stdout', encode each test case's input_json as a JSON object string: {\"stdin\": \"...\"}, and expected_output_json as a JSON string.\n"
    "6. Generate 8 to 12 diverse, non-duplicate, deterministic hidden test cases covering basic, normal, edge, boundary (including empty/minimum valid inputs where allowed), and larger inputs within constraints.\n"
    "7. Double-check every expected_output_json for mathematical and algorithmic correctness against the description and examples.\n"
    "8. Never include placeholders like TBD or TODO."
)


class ProblemValidationError(ValueError):
    """Raised when an LLM-generated problem payload fails strict local validation."""


@dataclass(frozen=True)
class ValidatedProblemPayload:
    title: str
    description: str
    input_format: str
    output_format: str
    examples: tuple[dict[str, str], ...]
    constraints: tuple[str, ...]
    execution_format: str
    entry_point: dict[str, Any]
    test_cases: tuple[HiddenTestCaseRecord, ...]
    needs_review: bool = False
    review_reason: str = ""


@dataclass(frozen=True)
class GenerationOutcome:
    status: GenerationStatus
    details: VisibleProblemDetails | None = None
    error: str = ""
    api_called: bool = False
    already_in_flight: bool = False


_GENERATION_LOCK = threading.Lock()
_IN_FLIGHT: set[tuple[str, int]] = set()
_ASYNC_THREADS: dict[tuple[str, int], threading.Thread] = {}


def _resolve_db_key(db_path: Path | str | None) -> str:
    target = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    try:
        return str(target.resolve())
    except OSError:
        return str(target)


def is_generation_in_flight(question_id: int, db_path: Path | str | None = None) -> bool:
    key = (_resolve_db_key(db_path), int(question_id))
    with _GENERATION_LOCK:
        if key in _IN_FLIGHT:
            return True
        t = _ASYNC_THREADS.get(key)
        return t is not None and t.is_alive()


def wait_for_generation(
    question_id: int,
    *,
    db_path: Path | str | None = None,
    timeout: float = 10.0,
) -> None:
    """Wait for any active background generation thread for `question_id` to complete."""
    key = (_resolve_db_key(db_path), int(question_id))
    with _GENERATION_LOCK:
        thread = _ASYNC_THREADS.get(key)
    if thread is not None:
        thread.join(timeout=timeout)


def start_problem_generation_async(
    question_id: int,
    *,
    force_regenerate: bool = False,
    retry_failed: bool = False,
    db_path: Path | str | None = None,
    provider: BaseLLMProvider | None = None,
    provider_name: str | None = None,
    model_name: str | None = None,
    min_test_cases: int = 3,
    timeout_seconds: float = 45.0,
) -> bool:
    """Trigger at most one background generation thread for a question.

    Returns True if a new background generation was started, False if already
    generated, failed without explicit retry, or already in flight.
    """
    qid = int(question_id)
    if qs.get_question(qid, db_path=db_path) is None:
        return False

    key = (_resolve_db_key(db_path), qid)
    with _GENERATION_LOCK:
        existing_thread = _ASYNC_THREADS.get(key)
        if key in _IN_FLIGHT or (existing_thread is not None and existing_thread.is_alive()):
            return False

        status, _ = get_generation_status(qid, db_path=db_path)
        if status == STATUS_GENERATED and not force_regenerate:
            return False
        if status == STATUS_FAILED and not retry_failed and not force_regenerate:
            return False
        if status == STATUS_GENERATING and not retry_failed and not force_regenerate:
            mark_generation_failed(
                qid,
                "Previous generation was interrupted. Click Retry to generate again.",
                db_path=db_path,
            )
            return False

        mark_generation_started(
            qid,
            provider=provider_name or (provider.provider_name if provider is not None else ""),
            model=model_name or (provider.model_name if provider is not None else ""),
            db_path=db_path,
        )

        def _runner() -> None:
            try:
                ensure_question_problem_generated(
                    qid,
                    force_regenerate=True if force_regenerate else False,
                    retry_failed=True,
                    db_path=db_path,
                    provider=provider,
                    provider_name=provider_name,
                    model_name=model_name,
                    min_test_cases=min_test_cases,
                    timeout_seconds=timeout_seconds,
                )
            finally:
                with _GENERATION_LOCK:
                    if _ASYNC_THREADS.get(key) is threading.current_thread():
                        _ASYNC_THREADS.pop(key, None)

        thread = threading.Thread(
            target=_runner,
            name=f"problem-gen-{qid}",
            daemon=True,
        )
        _ASYNC_THREADS[key] = thread
        thread.start()
        return True


def build_problem_generation_prompt(question: dict[str, Any]) -> str:
    """Build the single-question LLM prompt from an imported question record."""
    title = str(question.get("title") or "").strip()
    description = str(question.get("description") or "").strip()
    group_title = str(question.get("group_title") or "").strip()

    lines = [
        "Generate structured problem details and hidden test cases for this single Python coding question.",
        "",
        f"Question Title: {title or 'Untitled Question'}",
    ]
    if group_title:
        lines.append(f"Topic / Group: {group_title}")
    if description:
        lines.extend(["", "Original Imported Description:", description])
    else:
        lines.extend(
            [
                "",
                "Original Imported Description: (None provided — infer a standard, clear Python coding problem matching the title.)",
            ]
        )
    return "\n".join(lines)


def _is_placeholder(text: str) -> bool:
    return text.strip().lower() in _PLACEHOLDER_STRINGS


def _decode_json_field(raw: Any, field_name: str, case_num: int) -> Any:
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise ProblemValidationError(
                f"Hidden test case #{case_num} has an empty '{field_name}' field."
            )
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ProblemValidationError(
                f"Hidden test case #{case_num} has malformed JSON in '{field_name}'."
            ) from exc
    return raw


def _validate_test_cases(
    raw_cases: Any,
    *,
    question_id: int,
    execution_format: str,
    min_test_cases: int,
) -> tuple[HiddenTestCaseRecord, ...]:
    if not isinstance(raw_cases, list):
        raise ProblemValidationError("'test_cases' must be a list.")

    if execution_format == EXECUTION_FORMAT_AMBIGUOUS:
        return ()

    if len(raw_cases) < min_test_cases:
        raise ProblemValidationError(
            f"Generated problem must include at least {min_test_cases} valid hidden test cases "
            f"(received {len(raw_cases)})."
        )

    validated: list[HiddenTestCaseRecord] = []
    seen_input_keys: set[str] = set()
    arg_counts: list[int] = []
    bool_outputs: list[bool] = []

    for idx, item in enumerate(raw_cases, start=1):
        if not isinstance(item, dict):
            raise ProblemValidationError(f"Hidden test case #{idx} must be a JSON object.")

        raw_category = str(item.get("category") or "normal").strip().lower()
        category = raw_category if raw_category in VALID_TEST_CATEGORIES else "normal"

        # Support both strict wire format (`input_json` / `expected_output_json`)
        # and native JSON format (`input` / `expected_output`).
        if "input_json" in item:
            parsed_input = _decode_json_field(item["input_json"], "input_json", idx)
        elif "input" in item:
            parsed_input = item["input"]
        else:
            raise ProblemValidationError(f"Hidden test case #{idx} is missing input data.")

        if "expected_output_json" in item:
            parsed_expected = _decode_json_field(
                item["expected_output_json"], "expected_output_json", idx
            )
        elif "expected_output" in item:
            parsed_expected = item["expected_output"]
        else:
            raise ProblemValidationError(f"Hidden test case #{idx} is missing expected output.")

        if isinstance(parsed_expected, str) and _is_placeholder(parsed_expected):
            raise ProblemValidationError(
                f"Hidden test case #{idx} contains a placeholder expected output."
            )

        if execution_format == EXECUTION_FORMAT_FUNCTION:
            if not isinstance(parsed_input, dict):
                raise ProblemValidationError(
                    f"Hidden test case #{idx} input must be an object with 'args' and optional 'kwargs'."
                )
            args = parsed_input.get("args")
            kwargs = parsed_input.get("kwargs", {})
            if not isinstance(args, list):
                raise ProblemValidationError(
                    f"Hidden test case #{idx} input must contain a list in 'args'."
                )
            if not isinstance(kwargs, dict):
                raise ProblemValidationError(
                    f"Hidden test case #{idx} input 'kwargs' must be an object."
                )
            normalized_input: dict[str, Any] = {"args": args, "kwargs": kwargs}
            arg_counts.append(len(args) + len(kwargs))
        elif execution_format == EXECUTION_FORMAT_STDIN_STDOUT:
            if not isinstance(parsed_input, dict) or not isinstance(parsed_input.get("stdin"), str):
                raise ProblemValidationError(
                    f"Hidden test case #{idx} input must be an object with a string 'stdin' field."
                )
            if not isinstance(parsed_expected, str):
                raise ProblemValidationError(
                    f"Hidden test case #{idx} expected output must be a string for stdin_stdout format."
                )
            normalized_input = {"stdin": parsed_input["stdin"]}
        else:
            raise ProblemValidationError(f"Unsupported execution_format '{execution_format}'.")

        try:
            dedup_key = json.dumps(normalized_input, sort_keys=True, ensure_ascii=False)
        except TypeError as exc:
            raise ProblemValidationError(
                f"Hidden test case #{idx} contains non-JSON-serializable input data."
            ) from exc

        if dedup_key in seen_input_keys:
            raise ProblemValidationError(
                f"Duplicate hidden test case detected at case #{idx}."
            )
        seen_input_keys.add(dedup_key)

        if isinstance(parsed_expected, bool):
            bool_outputs.append(parsed_expected)

        validated.append(
            HiddenTestCaseRecord(
                id=None,
                question_id=question_id,
                case_index=idx,
                category=category,
                input_data=normalized_input,
                expected_output=parsed_expected,
                is_hidden=True,
            )
        )

    # Suspicious arity invariant check for function problems.
    if execution_format == EXECUTION_FORMAT_FUNCTION and arg_counts:
        if min(arg_counts) == 0 and max(arg_counts) > 0:
            raise ProblemValidationError(
                "Suspicious hidden test suite: some test cases supply zero arguments while others require arguments."
            )

    # Suspicious degenerate boolean suite check (all True or all False on >= 4 cases).
    if len(bool_outputs) == len(validated) and len(validated) >= 4:
        if len(set(bool_outputs)) == 1:
            raise ProblemValidationError(
                "Suspicious hidden test suite: all boolean test cases have the identical expected output."
            )

    return tuple(validated)


def validate_generated_problem_payload(
    data: dict[str, Any],
    *,
    question_id: int,
    min_test_cases: int = 3,
) -> ValidatedProblemPayload:
    """Strictly validate an LLM-generated problem payload before persisting."""
    if not isinstance(data, dict):
        raise ProblemValidationError("Generated payload must be a JSON object.")

    title = str(data.get("title") or "").strip()
    description = str(data.get("description") or "").strip()
    input_format = str(data.get("input_format") or "").strip()
    output_format = str(data.get("output_format") or "").strip()

    for field_name, val in (
        ("title", title),
        ("description", description),
        ("input_format", input_format),
        ("output_format", output_format),
    ):
        if not val or _is_placeholder(val):
            raise ProblemValidationError(f"Generated problem is missing a valid '{field_name}'.")

    raw_examples = data.get("examples")
    if not isinstance(raw_examples, list) or not raw_examples:
        raise ProblemValidationError("Generated problem must include at least one example.")

    examples: list[dict[str, str]] = []
    for idx, ex in enumerate(raw_examples, start=1):
        if not isinstance(ex, dict):
            raise ProblemValidationError(f"Example #{idx} must be an object.")
        ex_in = str(ex.get("input") if ex.get("input") is not None else "").strip()
        ex_out = str(ex.get("output") if ex.get("output") is not None else "").strip()
        ex_exp = str(ex.get("explanation") or "").strip()
        if not ex_in or not ex_out:
            raise ProblemValidationError(f"Example #{idx} is missing 'input' or 'output'.")
        examples.append({"input": ex_in, "output": ex_out, "explanation": ex_exp})

    raw_constraints = data.get("constraints")
    if not isinstance(raw_constraints, list):
        raise ProblemValidationError("'constraints' must be a list of strings.")
    constraints = [
        str(c).strip()
        for c in raw_constraints
        if isinstance(c, str) and str(c).strip() and not _is_placeholder(str(c))
    ]
    if not constraints:
        raise ProblemValidationError("Generated problem must include at least one valid constraint.")

    execution_format = str(data.get("execution_format") or "").strip().lower()
    if execution_format not in VALID_EXECUTION_FORMATS:
        raise ProblemValidationError(
            f"Invalid execution_format '{execution_format}'. "
            f"Expected one of: {', '.join(sorted(VALID_EXECUTION_FORMATS))}."
        )

    raw_entry = data.get("entry_point")
    entry_point: dict[str, Any] = {}
    needs_review = bool(data.get("needs_review", False))
    review_reason = str(data.get("review_reason") or "").strip()

    if execution_format == EXECUTION_FORMAT_FUNCTION:
        if not isinstance(raw_entry, dict):
            raise ProblemValidationError("Function-based problem must include an 'entry_point' object.")
        fn_name = str(raw_entry.get("function_name") or "").strip()
        if (
            not fn_name
            or not fn_name.isidentifier()
            or keyword.iskeyword(fn_name)
            or fn_name in _DISALLOWED_FUNCTION_NAMES
        ):
            raise ProblemValidationError(
                f"Invalid entry_point.function_name '{fn_name}' for Python function execution."
            )
        raw_params = raw_entry.get("parameters", [])
        params = [str(p).strip() for p in raw_params if isinstance(p, str) and str(p).strip()] if isinstance(raw_params, list) else []
        entry_point = {"function_name": fn_name, "parameters": params}
    elif execution_format == EXECUTION_FORMAT_STDIN_STDOUT:
        entry_point = {}
    else:
        # Ambiguous problems are explicitly flagged for user review without unreliable test cases.
        needs_review = True
        if not review_reason:
            review_reason = "Execution format could not be reliably determined for automated judging."
        entry_point = {}

    test_cases = _validate_test_cases(
        data.get("test_cases"),
        question_id=question_id,
        execution_format=execution_format,
        min_test_cases=min_test_cases,
    )

    return ValidatedProblemPayload(
        title=title,
        description=description,
        input_format=input_format,
        output_format=output_format,
        examples=tuple(examples),
        constraints=tuple(constraints),
        execution_format=execution_format,
        entry_point=entry_point,
        test_cases=test_cases,
        needs_review=needs_review,
        review_reason=review_reason,
    )


def ensure_question_problem_generated(
    question_id: int,
    *,
    force_regenerate: bool = False,
    retry_failed: bool = False,
    db_path: Path | str | None = None,
    provider: BaseLLMProvider | None = None,
    provider_name: str | None = None,
    model_name: str | None = None,
    min_test_cases: int = 3,
    timeout_seconds: float = 45.0,
) -> GenerationOutcome:
    """Ensure a single question has generated problem details on demand.

    Enforces:
    - One question = one LLM API request.
    - Zero API calls when details already exist (`GENERATED`) unless `force_regenerate=True`.
    - Zero automatic retries when `FAILED` unless `retry_failed=True` or `force_regenerate=True`.
    - Process-wide deduplication against concurrent requests and Streamlit reruns.
    - Atomic SQLite persistence; preserves the imported question on failure.
    """
    qid = int(question_id)
    question = qs.get_question(qid, db_path=db_path)
    if question is None:
        raise ValueError(f"Question {qid} does not exist.")

    db_key = _resolve_db_key(db_path)
    flight_key = (db_key, qid)

    with _GENERATION_LOCK:
        if flight_key in _IN_FLIGHT:
            current = get_visible_problem_details(qid, db_path=db_path)
            return GenerationOutcome(
                status=STATUS_GENERATING,
                details=current,
                api_called=False,
                already_in_flight=True,
            )

        status, existing_error = get_generation_status(qid, db_path=db_path)

        if status == STATUS_GENERATED and not force_regenerate:
            return GenerationOutcome(
                status=STATUS_GENERATED,
                details=get_visible_problem_details(qid, db_path=db_path),
                api_called=False,
            )

        if status == STATUS_FAILED and not retry_failed and not force_regenerate:
            return GenerationOutcome(
                status=STATUS_FAILED,
                details=get_visible_problem_details(qid, db_path=db_path),
                error=existing_error,
                api_called=False,
            )

        if status == STATUS_GENERATING and not retry_failed and not force_regenerate:
            # Stale GENERATING row left behind by a previously terminated process.
            stale_msg = "Previous generation was interrupted. Click Retry to generate again."
            mark_generation_failed(qid, stale_msg, db_path=db_path)
            return GenerationOutcome(
                status=STATUS_FAILED,
                details=get_visible_problem_details(qid, db_path=db_path),
                error=stale_msg,
                api_called=False,
            )

        # Claim the in-flight slot before releasing the lock.
        _IN_FLIGHT.add(flight_key)

    resolved_provider_name = ""
    resolved_model_name = ""
    api_called = False
    try:
        if provider is not None:
            active_provider = provider
            resolved_provider_name = active_provider.provider_name
            resolved_model_name = active_provider.model_name
        else:
            if provider_name and model_name:
                resolved_provider_name = provider_name
                resolved_model_name = model_name
            else:
                resolved_provider_name, resolved_model_name = qs.get_llm_settings(db_path=db_path)
            active_provider = get_llm_provider(
                provider_name=resolved_provider_name,
                model_name=resolved_model_name,
            )

        mark_generation_started(
            qid,
            provider=resolved_provider_name,
            model=resolved_model_name,
            db_path=db_path,
        )

        prompt = build_problem_generation_prompt(question)
        api_called = True
        llm_response = active_provider.generate_structured(
            prompt=prompt,
            response_schema=PROBLEM_GENERATION_JSON_SCHEMA,
            schema_name="coding_problem_specification",
            system_prompt=_SYSTEM_PROMPT,
            temperature=0.0,
            timeout_seconds=timeout_seconds,
        )

        validated = validate_generated_problem_payload(
            llm_response.data,
            question_id=qid,
            min_test_cases=min_test_cases,
        )

        saved_details = save_generated_problem_atomically(
            qid,
            title=validated.title,
            description=validated.description,
            input_format=validated.input_format,
            output_format=validated.output_format,
            examples=validated.examples,
            constraints=validated.constraints,
            execution_format=validated.execution_format,
            entry_point=validated.entry_point,
            test_cases=validated.test_cases,
            needs_review=validated.needs_review,
            review_reason=validated.review_reason,
            provider=llm_response.provider,
            model=llm_response.model,
            prompt_version=PROMPT_VERSION,
            db_path=db_path,
        )

        return GenerationOutcome(
            status=STATUS_GENERATED,
            details=saved_details,
            api_called=api_called,
        )
    except (LLMError, ProblemValidationError) as exc:
        safe_error = sanitize_error_message(str(exc))
        mark_generation_failed(
            qid,
            safe_error,
            provider=resolved_provider_name,
            model=resolved_model_name,
            db_path=db_path,
        )
        return GenerationOutcome(
            status=STATUS_FAILED,
            details=get_visible_problem_details(qid, db_path=db_path),
            error=safe_error,
            api_called=api_called,
        )
    except Exception as exc:
        safe_error = sanitize_error_message(f"Unexpected problem generation error: {exc}")
        mark_generation_failed(
            qid,
            safe_error,
            provider=resolved_provider_name,
            model=resolved_model_name,
            db_path=db_path,
        )
        return GenerationOutcome(
            status=STATUS_FAILED,
            details=get_visible_problem_details(qid, db_path=db_path),
            error=safe_error,
            api_called=api_called,
        )
    finally:
        with _GENERATION_LOCK:
            _IN_FLIGHT.discard(flight_key)
