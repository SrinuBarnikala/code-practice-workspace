from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TIMEOUT_SECONDS = 10

_CELL_RUNNER_SCRIPT = r"""
import ast
import sys
import traceback
from pathlib import Path

code_path = Path(sys.argv[1])
source = code_path.read_text(encoding="utf-8")

try:
    tree = ast.parse(source, filename="<cell>", mode="exec")
except SyntaxError:
    traceback.print_exc()
    sys.exit(1)

namespace = {"__name__": "__main__"}

try:
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = tree.body.pop()
        if tree.body:
            exec(compile(tree, filename="<cell>", mode="exec"), namespace)
        expr_code = compile(ast.Expression(last_expr.value), filename="<cell>", mode="eval")
        result = eval(expr_code, namespace)
        if result is not None:
            print(repr(result))
    else:
        exec(compile(tree, filename="<cell>", mode="exec"), namespace)
except BaseException:
    traceback.print_exc()
    sys.exit(1)
""".strip()


@dataclass(frozen=True)
class ExecutionResult:
    stdout: str
    stderr: str
    exit_code: int
    execution_time_ms: int
    timed_out: bool = False


def execute_python_code(
    code: str,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> ExecutionResult:
    """Execute Python code in an isolated local subprocess and capture output."""
    if not code.strip():
        return ExecutionResult(
            stdout="",
            stderr="",
            exit_code=0,
            execution_time_ms=0,
            timed_out=False,
        )

    temp_path: Path | None = None
    start = time.perf_counter()

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            encoding="utf-8",
            delete=False,
        ) as temp_file:
            temp_file.write(code)
            temp_path = Path(temp_file.name)

        completed = subprocess.run(
            [sys.executable, "-u", "-c", _CELL_RUNNER_SCRIPT, str(temp_path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        return ExecutionResult(
            stdout=completed.stdout,
            stderr=completed.stderr,
            exit_code=completed.returncode,
            execution_time_ms=elapsed_ms,
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        partial_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        partial_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        timeout_msg = f"Execution timed out after {timeout_seconds} seconds."
        stderr = f"{partial_err.rstrip()}\n{timeout_msg}".strip() if partial_err else timeout_msg

        return ExecutionResult(
            stdout=partial_out,
            stderr=stderr,
            exit_code=124,
            execution_time_ms=elapsed_ms,
            timed_out=True,
        )
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return ExecutionResult(
            stdout="",
            stderr=f"Failed to start Python subprocess: {exc}",
            exit_code=1,
            execution_time_ms=elapsed_ms,
            timed_out=False,
        )
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
