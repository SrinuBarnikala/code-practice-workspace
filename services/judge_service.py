from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from database.db import db_session
from services import question_service as qs
from services.execution_service import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_TIMEOUT_SECONDS,
    _READ_CHUNK_SIZE,
    _READER_JOIN_TIMEOUT_SECONDS,
    _SharedOutputBudget,
    _build_popen_kwargs,
    _terminate_process_tree,
)
from services.problem_generation_service import (
    EXECUTION_FORMAT_FUNCTION,
    EXECUTION_FORMAT_STDIN_STDOUT,
)
from services.test_case_service import (
    STATUS_GENERATED,
    HiddenTestCaseRecord,
    get_hidden_test_cases,
    get_submission_cell_id,
    get_visible_problem_details,
)

JUDGE_STATUS_PASSED = "passed"
JUDGE_STATUS_FAILED = "failed"
JUDGE_STATUS_ERROR = "error"
JUDGE_STATUS_TIMEOUT = "timeout"

JudgeOverallStatus = Literal["passed", "failed", "error", "timeout"]

FAILURE_WRONG_ANSWER = "Wrong Answer"
FAILURE_RUNTIME_ERROR = "Runtime Error"
FAILURE_TIME_LIMIT = "Time Limit Exceeded"
FAILURE_OUTPUT_FORMAT = "Output Format Error"
FAILURE_INTERNAL_JUDGE = "Internal Judge Error"

_SENSITIVE_ENV_SUBSTRINGS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "PRIVATE_KEY",
)

_TEMP_PATH_RE = re.compile(r'File "[^"]+"')

# Isolated runner for function-based hidden test cases.
# Runs in a fresh child process per test case; never prints hidden inputs or expected outputs.
_FUNCTION_CASE_RUNNER = r"""
import json
import sys
from pathlib import Path

code_path = Path(sys.argv[1])
input_path = Path(sys.argv[2])
fn_name = sys.argv[3]
result_path = Path(sys.argv[4])

def _write(payload):
    result_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

try:
    source = code_path.read_text(encoding="utf-8")
    test_in = json.loads(input_path.read_text(encoding="utf-8"))
except Exception:
    _write({"ok": False, "category": "Internal Judge Error", "error_type": "JudgeIOError", "message": "Could not load test harness inputs."})
    sys.exit(0)

namespace = {"__name__": "__submission__"}
try:
    compiled = compile(source, filename="<submission>", mode="exec")
    exec(compiled, namespace)
except SyntaxError as exc:
    _write({"ok": False, "category": "Runtime Error", "error_type": "SyntaxError", "message": f"SyntaxError on line {exc.lineno}: {exc.msg}"})
    sys.exit(0)
except BaseException as exc:
    _write({"ok": False, "category": "Runtime Error", "error_type": type(exc).__name__, "message": f"{type(exc).__name__}: {exc}"})
    sys.exit(0)

target_fn = namespace.get(fn_name)
if not callable(target_fn):
    _write({"ok": False, "category": "Runtime Error", "error_type": "NameError", "message": f"Function '{fn_name}' is not defined or not callable."})
    sys.exit(0)

args = test_in.get("args", [])
kwargs = test_in.get("kwargs", {})
try:
    actual = target_fn(*args, **kwargs)
except BaseException as exc:
    _write({"ok": False, "category": "Runtime Error", "error_type": type(exc).__name__, "message": f"{type(exc).__name__}: {exc}"})
    sys.exit(0)

try:
    _write({"ok": True, "result": actual})
except TypeError:
    _write({"ok": False, "category": "Output Format Error", "error_type": "TypeError", "message": f"Return value of type '{type(actual).__name__}' is not JSON-serializable."})
""".strip()


class JudgeError(ValueError):
    """Base error for judge eligibility or configuration failures."""


class JudgeEligibilityError(JudgeError):
    """Raised when a cell or question is not eligible for automated judging."""


@dataclass(frozen=True)
class JudgeCaseResult:
    """Safe per-test-case evaluation outcome (contains NO hidden inputs or expected outputs)."""

    case_index: int
    category: str
    passed: bool
    failure_category: str = ""
    execution_time_ms: int = 0
    error_message: str = ""


@dataclass(frozen=True)
class JudgeExecutionResult:
    """Safe aggregated evaluation result for a submission cell run."""

    id: int | None
    question_id: int
    cell_id: int
    code_hash: str
    overall_status: JudgeOverallStatus
    total_cases: int
    passed_count: int
    failed_count: int
    total_execution_time_ms: int
    case_results: tuple[JudgeCaseResult, ...]
    error_message: str = ""
    created_at: str | None = None


def compute_code_hash(code: str) -> str:
    """Return a deterministic SHA-256 hex digest for user code."""
    return hashlib.sha256((code or "").encode("utf-8")).hexdigest()


def _build_judge_env() -> dict[str, str]:
    """Build a reduced subprocess environment stripping API keys and secret-like vars.

    Note: A local Python subprocess is NOT a complete OS security sandbox; user code
    still executes with the local user's filesystem and network permissions.
    """
    env: dict[str, str] = {}
    for key, val in os.environ.items():
        upper = key.upper()
        if any(tok in upper for tok in _SENSITIVE_ENV_SUBSTRINGS):
            continue
        env[key] = val
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _collect_sensitive_strings(value: Any, out: set[str]) -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        s = value.strip()
        if len(s) >= 3:
            out.add(s)
        for line in s.splitlines():
            ls = line.strip()
            if len(ls) >= 3:
                out.add(ls)
    elif isinstance(value, (int, float)):
        s = str(value)
        if len(s) >= 4:
            out.add(s)
    elif isinstance(value, (list, tuple)):
        if len(value) > 0:
            try:
                serialized = json.dumps(value, ensure_ascii=False)
                if len(serialized) >= 4:
                    out.add(serialized)
            except TypeError:
                pass
        for item in value:
            _collect_sensitive_strings(item, out)
    elif isinstance(value, dict):
        for k, v in value.items():
            _collect_sensitive_strings(k, out)
            _collect_sensitive_strings(v, out)


def _sanitize_case_error(message: str, test_case: HiddenTestCaseRecord | None) -> str:
    """Scrub any hidden test input/expected output values and temp file paths from error messages."""
    cleaned = (message or "").strip()
    if not cleaned:
        return ""
    cleaned = _TEMP_PATH_RE.sub('File "<submission>"', cleaned)
    if test_case is not None:
        sensitive: set[str] = set()
        _collect_sensitive_strings(test_case.input_data, sensitive)
        _collect_sensitive_strings(test_case.expected_output, sensitive)
        # Replace longest tokens first to avoid partial masking.
        for token in sorted(sensitive, key=len, reverse=True):
            if token in cleaned:
                cleaned = cleaned.replace(token, "[HIDDEN]")
    if len(cleaned) > 300:
        cleaned = cleaned[:300].rstrip() + "..."
    return cleaned


def _compare_function_outputs(actual: Any, expected: Any) -> bool:
    """Compare Python function return values with strict bool/int separation and float tolerance."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if expected is None or actual is None:
        return actual is None and expected is None
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(expected, float) or isinstance(actual, float):
            if math.isnan(float(expected)) or math.isnan(float(actual)):
                return False
            return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-6)
        return actual == expected
    if isinstance(expected, str) and isinstance(actual, str):
        return actual == expected
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(actual) != len(expected):
            return False
        return all(_compare_function_outputs(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_compare_function_outputs(actual[k], expected[k]) for k in expected)
    return actual == expected


def _normalize_stdout(text: str) -> str:
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _run_bounded_subprocess(
    cmd: list[str],
    *,
    stdin_text: str | None,
    timeout_seconds: float,
    max_output_bytes: int,
) -> tuple[int | None, str, str, bool, bool, int]:
    """Run an isolated subprocess with bounded output, controlled stdin, and tree termination.

    Returns (returncode, stdout_text, stderr_text, timed_out, output_truncated, elapsed_ms).
    """
    started_at = time.perf_counter()
    env = _build_judge_env()
    budget = _SharedOutputBudget(max_output_bytes)
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    stdout_trunc = False
    stderr_trunc = False
    stream_lock = threading.Lock()

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        env=env,
        **_build_popen_kwargs(),
    )

    def _drain(stream: Any, is_stdout: bool) -> None:
        nonlocal stdout_trunc, stderr_trunc
        if stream is None:
            return
        read_fn = getattr(stream, "read1", stream.read)
        try:
            while True:
                data = read_fn(_READ_CHUNK_SIZE)
                if not data:
                    break
                kept, trunc = budget.consume(data)
                if kept or trunc:
                    with stream_lock:
                        if kept:
                            (stdout_chunks if is_stdout else stderr_chunks).append(kept)
                        if trunc:
                            if is_stdout:
                                stdout_trunc = True
                            else:
                                stderr_trunc = True
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _feed_stdin() -> None:
        if proc.stdin is None or stdin_text is None:
            return
        try:
            proc.stdin.write(stdin_text.encode("utf-8"))
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, True), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, False), daemon=True)
    t_out.start()
    t_err.start()

    t_in: threading.Thread | None = None
    if stdin_text is not None:
        t_in = threading.Thread(target=_feed_stdin, daemon=True)
        t_in.start()

    timed_out = False
    try:
        proc.wait(timeout=max(0.05, float(timeout_seconds)))
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_tree(proc)

    t_out.join(timeout=_READER_JOIN_TIMEOUT_SECONDS)
    t_err.join(timeout=_READER_JOIN_TIMEOUT_SECONDS)
    if t_in is not None:
        t_in.join(timeout=1.0)

    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass

    elapsed_ms = int((time.perf_counter() - started_at) * 1000)
    with stream_lock:
        out_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
        err_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        any_trunc = stdout_trunc or stderr_trunc

    return proc.returncode, out_text, err_text, timed_out, any_trunc, elapsed_ms


def _run_single_function_case(
    code_path: Path,
    function_name: str,
    test_case: HiddenTestCaseRecord,
    *,
    timeout_seconds: float,
    max_output_bytes: int,
) -> JudgeCaseResult:
    if not isinstance(test_case.input_data, dict) or not isinstance(test_case.input_data.get("args"), list):
        return JudgeCaseResult(
            case_index=test_case.case_index,
            category=test_case.category,
            passed=False,
            failure_category=FAILURE_INTERNAL_JUDGE,
            execution_time_ms=0,
            error_message="Stored hidden test case has invalid function input structure.",
        )

    input_path: Path | None = None
    result_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as f_in:
            json.dump(
                {
                    "args": test_case.input_data.get("args", []),
                    "kwargs": test_case.input_data.get("kwargs", {}),
                },
                f_in,
                ensure_ascii=False,
            )
            input_path = Path(f_in.name)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as f_res:
            result_path = Path(f_res.name)

        returncode, _stdout, stderr, timed_out, output_truncated, elapsed_ms = _run_bounded_subprocess(
            [
                sys.executable,
                "-u",
                "-c",
                _FUNCTION_CASE_RUNNER,
                str(code_path),
                str(input_path),
                function_name,
                str(result_path),
            ],
            stdin_text=None,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
        )

        if timed_out:
            return JudgeCaseResult(
                case_index=test_case.case_index,
                category=test_case.category,
                passed=False,
                failure_category=FAILURE_TIME_LIMIT,
                execution_time_ms=elapsed_ms,
                error_message=f"Execution timed out after {timeout_seconds:g} seconds.",
            )

        if output_truncated:
            return JudgeCaseResult(
                case_index=test_case.case_index,
                category=test_case.category,
                passed=False,
                failure_category=FAILURE_OUTPUT_FORMAT,
                execution_time_ms=elapsed_ms,
                error_message="Output exceeded the maximum allowed size limit.",
            )

        raw_result = result_path.read_text(encoding="utf-8").strip() if result_path.exists() else ""
        if not raw_result:
            safe_err = _sanitize_case_error(stderr, test_case) or f"Process exited unexpectedly (code {returncode})."
            return JudgeCaseResult(
                case_index=test_case.case_index,
                category=test_case.category,
                passed=False,
                failure_category=FAILURE_RUNTIME_ERROR,
                execution_time_ms=elapsed_ms,
                error_message=safe_err,
            )

        try:
            payload = json.loads(raw_result)
        except ValueError:
            return JudgeCaseResult(
                case_index=test_case.case_index,
                category=test_case.category,
                passed=False,
                failure_category=FAILURE_INTERNAL_JUDGE,
                execution_time_ms=elapsed_ms,
                error_message="Judge harness produced an unreadable result.",
            )

        if not payload.get("ok"):
            cat = str(payload.get("category") or FAILURE_RUNTIME_ERROR)
            msg = _sanitize_case_error(str(payload.get("message") or ""), test_case)
            return JudgeCaseResult(
                case_index=test_case.case_index,
                category=test_case.category,
                passed=False,
                failure_category=cat,
                execution_time_ms=elapsed_ms,
                error_message=msg or "Submission raised an error during execution.",
            )

        actual = payload.get("result")
        if _compare_function_outputs(actual, test_case.expected_output):
            return JudgeCaseResult(
                case_index=test_case.case_index,
                category=test_case.category,
                passed=True,
                execution_time_ms=elapsed_ms,
            )

        return JudgeCaseResult(
            case_index=test_case.case_index,
            category=test_case.category,
            passed=False,
            failure_category=FAILURE_WRONG_ANSWER,
            execution_time_ms=elapsed_ms,
            error_message="Actual output did not match expected output.",
        )
    except Exception as exc:
        return JudgeCaseResult(
            case_index=test_case.case_index,
            category=test_case.category,
            passed=False,
            failure_category=FAILURE_INTERNAL_JUDGE,
            execution_time_ms=0,
            error_message=_sanitize_case_error(f"Internal judge error: {type(exc).__name__}", test_case),
        )
    finally:
        for p in (input_path, result_path):
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass


def _run_single_stdin_case(
    code_path: Path,
    test_case: HiddenTestCaseRecord,
    *,
    timeout_seconds: float,
    max_output_bytes: int,
) -> JudgeCaseResult:
    if not isinstance(test_case.input_data, dict) or not isinstance(test_case.input_data.get("stdin"), str):
        return JudgeCaseResult(
            case_index=test_case.case_index,
            category=test_case.category,
            passed=False,
            failure_category=FAILURE_INTERNAL_JUDGE,
            execution_time_ms=0,
            error_message="Stored hidden test case has invalid stdin input structure.",
        )
    if not isinstance(test_case.expected_output, str):
        return JudgeCaseResult(
            case_index=test_case.case_index,
            category=test_case.category,
            passed=False,
            failure_category=FAILURE_INTERNAL_JUDGE,
            execution_time_ms=0,
            error_message="Stored hidden test case has invalid expected output format.",
        )

    stdin_text = test_case.input_data["stdin"]
    returncode, stdout, stderr, timed_out, output_truncated, elapsed_ms = _run_bounded_subprocess(
        [sys.executable, "-u", str(code_path)],
        stdin_text=stdin_text,
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
    )

    if timed_out:
        return JudgeCaseResult(
            case_index=test_case.case_index,
            category=test_case.category,
            passed=False,
            failure_category=FAILURE_TIME_LIMIT,
            execution_time_ms=elapsed_ms,
            error_message=f"Execution timed out after {timeout_seconds:g} seconds.",
        )

    if output_truncated:
        return JudgeCaseResult(
            case_index=test_case.case_index,
            category=test_case.category,
            passed=False,
            failure_category=FAILURE_OUTPUT_FORMAT,
            execution_time_ms=elapsed_ms,
            error_message="Output exceeded the maximum allowed size limit.",
        )

    if returncode != 0:
        last_line = next(
            (ln.strip() for ln in reversed(stderr.splitlines()) if ln.strip()),
            f"Process exited with code {returncode}.",
        )
        safe_err = _sanitize_case_error(last_line, test_case)
        return JudgeCaseResult(
            case_index=test_case.case_index,
            category=test_case.category,
            passed=False,
            failure_category=FAILURE_RUNTIME_ERROR,
            execution_time_ms=elapsed_ms,
            error_message=safe_err,
        )

    if _normalize_stdout(stdout) == _normalize_stdout(test_case.expected_output):
        return JudgeCaseResult(
            case_index=test_case.case_index,
            category=test_case.category,
            passed=True,
            execution_time_ms=elapsed_ms,
        )

    return JudgeCaseResult(
        case_index=test_case.case_index,
        category=test_case.category,
        passed=False,
        failure_category=FAILURE_WRONG_ANSWER,
        execution_time_ms=elapsed_ms,
        error_message="Standard output did not match expected output.",
    )


def save_judge_execution(
    result: JudgeExecutionResult,
    db_path: Path | str | None = None,
) -> JudgeExecutionResult:
    """Persist a safe judge execution summary to SQLite (never stores hidden test I/O)."""
    safe_cases = [
        {
            "case_index": c.case_index,
            "category": c.category,
            "passed": c.passed,
            "failure_category": c.failure_category,
            "execution_time_ms": c.execution_time_ms,
            "error_message": c.error_message,
        }
        for c in result.case_results
    ]
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO judge_executions (
                question_id, cell_id, code_hash, overall_status,
                total_cases, passed_count, failed_count,
                total_execution_time_ms, case_results_json, error_message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.question_id,
                result.cell_id,
                result.code_hash,
                result.overall_status,
                result.total_cases,
                result.passed_count,
                result.failed_count,
                result.total_execution_time_ms,
                json.dumps(safe_cases, ensure_ascii=False),
                result.error_message,
            ),
        )
        new_id = int(cursor.lastrowid)
        row = conn.execute(
            "SELECT created_at FROM judge_executions WHERE id = ?",
            (new_id,),
        ).fetchone()
        created_at = str(row["created_at"]) if row is not None else None

    return JudgeExecutionResult(
        id=new_id,
        question_id=result.question_id,
        cell_id=result.cell_id,
        code_hash=result.code_hash,
        overall_status=result.overall_status,
        total_cases=result.total_cases,
        passed_count=result.passed_count,
        failed_count=result.failed_count,
        total_execution_time_ms=result.total_execution_time_ms,
        case_results=result.case_results,
        error_message=result.error_message,
        created_at=created_at,
    )


def list_judge_executions(
    question_id: int,
    cell_id: int,
    *,
    limit: int = 5,
    db_path: Path | str | None = None,
) -> list[JudgeExecutionResult]:
    """Return recent persisted safe judge results for a submission cell."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, question_id, cell_id, code_hash, overall_status,
                   total_cases, passed_count, failed_count,
                   total_execution_time_ms, case_results_json, error_message, created_at
            FROM judge_executions
            WHERE question_id = ? AND cell_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(question_id), int(cell_id), max(1, int(limit))),
        ).fetchall()

    results: list[JudgeExecutionResult] = []
    for r in rows:
        raw_cases = json.loads(r["case_results_json"] or "[]")
        parsed_cases = tuple(
            JudgeCaseResult(
                case_index=int(c.get("case_index", i)),
                category=str(c.get("category", "normal")),
                passed=bool(c.get("passed", False)),
                failure_category=str(c.get("failure_category", "")),
                execution_time_ms=int(c.get("execution_time_ms", 0)),
                error_message=str(c.get("error_message", "")),
            )
            for i, c in enumerate(raw_cases, start=1)
            if isinstance(c, dict)
        )
        results.append(
            JudgeExecutionResult(
                id=int(r["id"]),
                question_id=int(r["question_id"]),
                cell_id=int(r["cell_id"]),
                code_hash=str(r["code_hash"] or ""),
                overall_status=str(r["overall_status"]),  # type: ignore[arg-type]
                total_cases=int(r["total_cases"]),
                passed_count=int(r["passed_count"]),
                failed_count=int(r["failed_count"]),
                total_execution_time_ms=int(r["total_execution_time_ms"]),
                case_results=parsed_cases,
                error_message=str(r["error_message"] or ""),
                created_at=r["created_at"],
            )
        )
    return results


def evaluate_submission(
    question_id: int,
    cell_id: int,
    *,
    code: str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    db_path: Path | str | None = None,
) -> JudgeExecutionResult:
    """Evaluate a designated submission cell against persisted hidden test cases.

    Makes zero LLM calls. Runs each hidden test case in an isolated subprocess.
    Never exposes hidden inputs or expected outputs.
    """
    qid = int(question_id)
    cid = int(cell_id)

    cell = qs.get_cell(cid, db_path=db_path)
    if cell is None:
        raise JudgeEligibilityError(f"Code cell {cid} does not exist.")
    if int(cell["question_id"]) != qid:
        raise JudgeEligibilityError(
            f"Code cell {cid} does not belong to question {qid}."
        )

    designated_id = get_submission_cell_id(qid, db_path=db_path)
    if designated_id is None:
        raise JudgeEligibilityError(
            "No submission cell is designated for this question. Mark a code cell as Submission first."
        )
    if designated_id != cid:
        raise JudgeEligibilityError(
            "Only the designated submission cell can run automated hidden tests."
        )

    details = get_visible_problem_details(qid, db_path=db_path)
    if details is None or details.generation_status != STATUS_GENERATED:
        raise JudgeEligibilityError(
            "Problem details and hidden test cases have not been generated for this question yet."
        )

    if details.execution_format not in (EXECUTION_FORMAT_FUNCTION, EXECUTION_FORMAT_STDIN_STDOUT):
        raise JudgeEligibilityError(
            "Automated judging is unavailable because this problem's execution format requires manual review."
        )

    hidden_cases = get_hidden_test_cases(qid, db_path=db_path)
    if not hidden_cases:
        raise JudgeEligibilityError(
            "No hidden test cases are available for this question."
        )

    function_name = ""
    if details.execution_format == EXECUTION_FORMAT_FUNCTION:
        function_name = str(details.entry_point.get("function_name") or "").strip()
        if not function_name:
            raise JudgeEligibilityError(
                "Function-based problem is missing a configured entry-point function name."
            )

    source_code = code if code is not None else str(cell["code"] or "")
    code_hash = compute_code_hash(source_code)

    if not source_code.strip():
        empty_cases = tuple(
            JudgeCaseResult(
                case_index=tc.case_index,
                category=tc.category,
                passed=False,
                failure_category=FAILURE_RUNTIME_ERROR,
                execution_time_ms=0,
                error_message="Submission code is empty.",
            )
            for tc in hidden_cases
        )
        res = JudgeExecutionResult(
            id=None,
            question_id=qid,
            cell_id=cid,
            code_hash=code_hash,
            overall_status=JUDGE_STATUS_ERROR,
            total_cases=len(empty_cases),
            passed_count=0,
            failed_count=len(empty_cases),
            total_execution_time_ms=0,
            case_results=empty_cases,
            error_message="Submission code is empty.",
        )
        return save_judge_execution(res, db_path=db_path)

    code_path: Path | None = None
    case_results: list[JudgeCaseResult] = []
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", encoding="utf-8", delete=False) as f_code:
            f_code.write(source_code)
            code_path = Path(f_code.name)

        for tc in hidden_cases:
            if details.execution_format == EXECUTION_FORMAT_FUNCTION:
                case_res = _run_single_function_case(
                    code_path,
                    function_name,
                    tc,
                    timeout_seconds=timeout_seconds,
                    max_output_bytes=max_output_bytes,
                )
            else:
                case_res = _run_single_stdin_case(
                    code_path,
                    tc,
                    timeout_seconds=timeout_seconds,
                    max_output_bytes=max_output_bytes,
                )
            case_results.append(case_res)
    finally:
        if code_path is not None:
            try:
                code_path.unlink(missing_ok=True)
            except OSError:
                pass

    total_cases = len(case_results)
    passed_count = sum(1 for c in case_results if c.passed)
    failed_count = total_cases - passed_count
    total_time_ms = sum(c.execution_time_ms for c in case_results)

    if passed_count == total_cases:
        overall_status: JudgeOverallStatus = JUDGE_STATUS_PASSED
        overall_err = ""
    elif any(c.failure_category == FAILURE_TIME_LIMIT for c in case_results):
        overall_status = JUDGE_STATUS_TIMEOUT
        overall_err = "One or more hidden test cases exceeded the time limit."
    elif any(
        c.failure_category in (FAILURE_RUNTIME_ERROR, FAILURE_INTERNAL_JUDGE, FAILURE_OUTPUT_FORMAT)
        for c in case_results
    ) and not any(c.failure_category == FAILURE_WRONG_ANSWER for c in case_results):
        overall_status = JUDGE_STATUS_ERROR
        overall_err = "Submission encountered an error on one or more hidden test cases."
    else:
        overall_status = JUDGE_STATUS_FAILED
        overall_err = ""

    result = JudgeExecutionResult(
        id=None,
        question_id=qid,
        cell_id=cid,
        code_hash=code_hash,
        overall_status=overall_status,
        total_cases=total_cases,
        passed_count=passed_count,
        failed_count=failed_count,
        total_execution_time_ms=total_time_ms,
        case_results=tuple(case_results),
        error_message=overall_err,
    )
    return save_judge_execution(result, db_path=db_path)
