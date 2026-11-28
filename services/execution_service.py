from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

DEFAULT_TIMEOUT_SECONDS: float = 10.0
MIN_TIMEOUT_SECONDS: float = 1.0
MAX_TIMEOUT_SECONDS: float = 300.0
DEFAULT_MAX_OUTPUT_BYTES: int = 1024 * 1024  # 1 MB per execution

STATUS_RUNNING = "running"
STATUS_SUCCESS = "success"
STATUS_ERROR = "error"
STATUS_TIMEOUT = "timeout"
STATUS_STOPPED = "stopped"
STATUS_OUTPUT_LIMITED = "output_limited"

ExecutionStatus = Literal[
    "running",
    "success",
    "error",
    "timeout",
    "stopped",
    "output_limited",
]

EXIT_CODE_TIMEOUT = 124
EXIT_CODE_STOPPED = 130

_READ_CHUNK_SIZE = 8192
_READER_JOIN_TIMEOUT_SECONDS = 2.0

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
    exit_code: int | None
    execution_time_ms: int
    status: ExecutionStatus = STATUS_SUCCESS
    timed_out: bool = False
    stopped: bool = False
    output_truncated: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    execution_id: str = ""


class _SharedOutputBudget:
    """Thread-safe byte budget shared across stdout and stderr for one execution."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max(0, int(max_bytes))
        self._remaining = self._max_bytes
        self._truncated = False
        self._lock = threading.Lock()

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def truncated(self) -> bool:
        with self._lock:
            return self._truncated

    def consume(self, data: bytes) -> tuple[bytes, bool]:
        """Return (bytes_to_keep, was_truncated_by_this_chunk)."""
        if not data:
            return b"", False
        with self._lock:
            if self._remaining <= 0:
                self._truncated = True
                return b"", True
            if len(data) <= self._remaining:
                self._remaining -= len(data)
                return data, False
            kept = data[: self._remaining]
            self._remaining = 0
            self._truncated = True
            return kept, True


def _format_truncation_notice(max_output_bytes: int) -> str:
    if max_output_bytes >= 1024 * 1024 and max_output_bytes % (1024 * 1024) == 0:
        limit_str = f"{max_output_bytes // (1024 * 1024)} MB"
    elif max_output_bytes >= 1024 and max_output_bytes % 1024 == 0:
        limit_str = f"{max_output_bytes // 1024} KB"
    else:
        limit_str = f"{max_output_bytes:,} bytes"
    return f"[Output truncated: exceeded {limit_str} limit]"


def _build_popen_kwargs() -> dict[str, Any]:
    """Return platform-specific subprocess.Popen isolation arguments."""
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": flags}
    return {"start_new_session": True}


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Safely terminate a subprocess and its entire descendant process tree.

    Handles already-finished processes and termination races without raising.
    On Windows, uses `taskkill /F /T /PID <pid>` with a `proc.kill()` fallback.
    On POSIX, terminates the process group via `os.killpg` with a `proc.kill()` fallback.
    """
    if proc.poll() is not None:
        return

    pid = proc.pid
    if sys.platform == "win32":
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=no_window,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass

        if proc.poll() is None:
            try:
                proc.kill()
            except (ProcessLookupError, PermissionError, OSError):
                pass
    else:
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            if proc.poll() is None:
                try:
                    proc.kill()
                except (ProcessLookupError, PermissionError, OSError):
                    pass

    try:
        proc.wait(timeout=3.0)
    except (subprocess.TimeoutExpired, OSError):
        pass


class ExecutionHandle:
    """Tracks a single asynchronous Python subprocess execution for a code cell."""

    def __init__(
        self,
        code: str,
        cell_id: int | str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> None:
        self.execution_id: str = uuid.uuid4().hex
        self.cell_id = cell_id
        self.code = code
        self.timeout_seconds = max(0.05, float(timeout_seconds))
        self.max_output_bytes = max(64, int(max_output_bytes))

        self._lock = threading.Lock()
        self._done_event = threading.Event()
        self._started_at = time.perf_counter()

        self._proc: subprocess.Popen[bytes] | None = None
        self._temp_path: Path | None = None
        self._stop_requested = False
        self._timed_out = False
        self._persisted = False
        self._result: ExecutionResult | None = None

        self._budget = _SharedOutputBudget(self.max_output_bytes)
        self._stdout_chunks: list[bytes] = []
        self._stderr_chunks: list[bytes] = []
        self._stdout_truncated = False
        self._stderr_truncated = False
        self._streams_lock = threading.Lock()

        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._monitor_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return not self._done_event.is_set()

    @property
    def pid(self) -> int | None:
        with self._lock:
            return self._proc.pid if self._proc is not None else None

    def mark_persisted(self) -> bool:
        """Atomically mark a finished execution as persisted to SQLite.

        Returns True at most once per completed execution.
        """
        with self._lock:
            if self._result is None or self._persisted:
                return False
            self._persisted = True
            return True

    def start(self) -> None:
        """Launch the subprocess and background monitoring/reader threads."""
        self._started_at = time.perf_counter()

        if not self.code.strip():
            self._finalize(
                ExecutionResult(
                    stdout="",
                    stderr="",
                    exit_code=0,
                    execution_time_ms=0,
                    status=STATUS_SUCCESS,
                    timed_out=False,
                    stopped=False,
                    output_truncated=False,
                    max_output_bytes=self.max_output_bytes,
                    execution_id=self.execution_id,
                )
            )
            return

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".py",
                encoding="utf-8",
                delete=False,
            ) as temp_file:
                temp_file.write(self.code)
                self._temp_path = Path(temp_file.name)

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            proc = subprocess.Popen(
                [sys.executable, "-u", "-c", _CELL_RUNNER_SCRIPT, str(self._temp_path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=env,
                **_build_popen_kwargs(),
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - self._started_at) * 1000)
            self._cleanup_temp_file()
            self._finalize(
                ExecutionResult(
                    stdout="",
                    stderr=f"Failed to start Python subprocess: {exc}",
                    exit_code=1,
                    execution_time_ms=elapsed_ms,
                    status=STATUS_ERROR,
                    timed_out=False,
                    stopped=False,
                    output_truncated=False,
                    max_output_bytes=self.max_output_bytes,
                    execution_id=self.execution_id,
                )
            )
            return

        terminate_immediately = False
        with self._lock:
            self._proc = proc
            if self._stop_requested:
                terminate_immediately = True

        self._stdout_thread = threading.Thread(
            target=self._drain_stream,
            args=(proc.stdout, True),
            name=f"exec-stdout-{self.execution_id[:8]}",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stream,
            args=(proc.stderr, False),
            name=f"exec-stderr-{self.execution_id[:8]}",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        if terminate_immediately:
            _terminate_process_tree(proc)

        self._monitor_thread = threading.Thread(
            target=self._monitor_execution,
            args=(proc,),
            name=f"exec-monitor-{self.execution_id[:8]}",
            daemon=True,
        )
        self._monitor_thread.start()

    def stop(self) -> bool:
        """Request immediate termination of this execution's process tree.

        Returns True if a running execution was signaled to stop, False if already finished.
        """
        with self._lock:
            if self._result is not None or self._done_event.is_set():
                return False
            self._stop_requested = True
            proc = self._proc

        if proc is not None:
            _terminate_process_tree(proc)
        return True

    def wait(self, timeout: float | None = None) -> ExecutionResult:
        """Wait for execution to finish (or up to `timeout` seconds) and return snapshot."""
        self._done_event.wait(timeout=timeout)
        return self.snapshot()

    def snapshot(self) -> ExecutionResult:
        """Return the final result if completed, or a live running snapshot."""
        with self._lock:
            if self._result is not None:
                return self._result

        elapsed_ms = int((time.perf_counter() - self._started_at) * 1000)
        stdout_text, stderr_text, stdout_trunc, stderr_trunc = self._collect_decoded_streams(
            include_truncation_notice=False
        )
        return ExecutionResult(
            stdout=stdout_text,
            stderr=stderr_text,
            exit_code=None,
            execution_time_ms=elapsed_ms,
            status=STATUS_RUNNING,
            timed_out=False,
            stopped=False,
            output_truncated=(stdout_trunc or stderr_trunc),
            stdout_truncated=stdout_trunc,
            stderr_truncated=stderr_trunc,
            max_output_bytes=self.max_output_bytes,
            execution_id=self.execution_id,
        )

    def _drain_stream(self, stream: Any, is_stdout: bool) -> None:
        """Continuously read a pipe until EOF to prevent child pipe deadlocks.

        Once the shared byte budget is exhausted, remaining bytes are drained
        and discarded so memory stays bounded without blocking the child.
        """
        if stream is None:
            return
        read_chunk = getattr(stream, "read1", stream.read)
        try:
            while True:
                data = read_chunk(_READ_CHUNK_SIZE)
                if not data:
                    break
                kept, was_truncated = self._budget.consume(data)
                if kept or was_truncated:
                    with self._streams_lock:
                        if kept:
                            if is_stdout:
                                self._stdout_chunks.append(kept)
                            else:
                                self._stderr_chunks.append(kept)
                        if was_truncated:
                            if is_stdout:
                                self._stdout_truncated = True
                            else:
                                self._stderr_truncated = True
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _collect_decoded_streams(
        self,
        include_truncation_notice: bool = True,
    ) -> tuple[str, str, bool, bool]:
        with self._streams_lock:
            stdout_bytes = b"".join(self._stdout_chunks)
            stderr_bytes = b"".join(self._stderr_chunks)
            stdout_trunc = self._stdout_truncated
            stderr_trunc = self._stderr_truncated

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace")

        if include_truncation_notice:
            notice = _format_truncation_notice(self.max_output_bytes)
            if stdout_trunc:
                stdout_text = f"{stdout_text.rstrip()}\n{notice}".strip() if stdout_text else notice
            if stderr_trunc:
                stderr_text = f"{stderr_text.rstrip()}\n{notice}".strip() if stderr_text else notice

        return stdout_text, stderr_text, stdout_trunc, stderr_trunc

    def _monitor_execution(self, proc: subprocess.Popen[bytes]) -> None:
        """Wait for completion or timeout, clean up process/streams/files, and finalize."""
        try:
            try:
                proc.wait(timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired:
                with self._lock:
                    if not self._stop_requested:
                        self._timed_out = True
                _terminate_process_tree(proc)

            # Ensure reader threads finish draining buffered pipe data.
            if self._stdout_thread is not None:
                self._stdout_thread.join(timeout=_READER_JOIN_TIMEOUT_SECONDS)
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=_READER_JOIN_TIMEOUT_SECONDS)

            # Close pipes defensively in case a reader thread timed out.
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

            elapsed_ms = int((time.perf_counter() - self._started_at) * 1000)
            stdout_text, stderr_text, stdout_trunc, stderr_trunc = self._collect_decoded_streams(
                include_truncation_notice=True
            )
            any_truncated = stdout_trunc or stderr_trunc

            with self._lock:
                stop_requested = self._stop_requested
                timed_out = self._timed_out

            if stop_requested:
                stop_msg = "Execution stopped by user."
                final_stderr = (
                    f"{stderr_text.rstrip()}\n{stop_msg}".strip() if stderr_text else stop_msg
                )
                result = ExecutionResult(
                    stdout=stdout_text,
                    stderr=final_stderr,
                    exit_code=EXIT_CODE_STOPPED,
                    execution_time_ms=elapsed_ms,
                    status=STATUS_STOPPED,
                    timed_out=False,
                    stopped=True,
                    output_truncated=any_truncated,
                    stdout_truncated=stdout_trunc,
                    stderr_truncated=stderr_trunc,
                    max_output_bytes=self.max_output_bytes,
                    execution_id=self.execution_id,
                )
            elif timed_out:
                timeout_display = (
                    int(self.timeout_seconds)
                    if float(self.timeout_seconds).is_integer()
                    else self.timeout_seconds
                )
                timeout_msg = f"Execution timed out after {timeout_display} seconds."
                final_stderr = (
                    f"{stderr_text.rstrip()}\n{timeout_msg}".strip() if stderr_text else timeout_msg
                )
                result = ExecutionResult(
                    stdout=stdout_text,
                    stderr=final_stderr,
                    exit_code=EXIT_CODE_TIMEOUT,
                    execution_time_ms=elapsed_ms,
                    status=STATUS_TIMEOUT,
                    timed_out=True,
                    stopped=False,
                    output_truncated=any_truncated,
                    stdout_truncated=stdout_trunc,
                    stderr_truncated=stderr_trunc,
                    max_output_bytes=self.max_output_bytes,
                    execution_id=self.execution_id,
                )
            else:
                returncode = proc.returncode if proc.returncode is not None else 1
                if returncode != 0:
                    status: ExecutionStatus = STATUS_ERROR
                elif any_truncated:
                    status = STATUS_OUTPUT_LIMITED
                else:
                    status = STATUS_SUCCESS

                result = ExecutionResult(
                    stdout=stdout_text,
                    stderr=stderr_text,
                    exit_code=returncode,
                    execution_time_ms=elapsed_ms,
                    status=status,
                    timed_out=False,
                    stopped=False,
                    output_truncated=any_truncated,
                    stdout_truncated=stdout_trunc,
                    stderr_truncated=stderr_trunc,
                    max_output_bytes=self.max_output_bytes,
                    execution_id=self.execution_id,
                )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - self._started_at) * 1000)
            _terminate_process_tree(proc)
            result = ExecutionResult(
                stdout="",
                stderr=f"Execution monitor error: {exc}",
                exit_code=1,
                execution_time_ms=elapsed_ms,
                status=STATUS_ERROR,
                timed_out=False,
                stopped=False,
                output_truncated=False,
                max_output_bytes=self.max_output_bytes,
                execution_id=self.execution_id,
            )
        finally:
            self._cleanup_temp_file()

        self._finalize(result)

    def _finalize(self, result: ExecutionResult) -> None:
        with self._lock:
            self._result = result
        self._done_event.set()

    def _cleanup_temp_file(self) -> None:
        temp_path = self._temp_path
        self._temp_path = None
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


class ExecutionManager:
    """Manages independent per-cell Python subprocess executions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handles: dict[int | str, ExecutionHandle] = {}

    def start_execution(
        self,
        cell_id: int | str,
        code: str,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> ExecutionHandle:
        """Start a new subprocess execution for `cell_id`.

        If `cell_id` already has a running execution, stops only that cell's previous
        execution before launching the new one. Never affects other cells.
        """
        previous: ExecutionHandle | None = None
        handle = ExecutionHandle(
            code=code,
            cell_id=cell_id,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
        )
        with self._lock:
            previous = self._handles.get(cell_id)
            self._handles[cell_id] = handle

        if previous is not None and previous.is_running:
            previous.stop()

        handle.start()
        return handle

    def stop_execution(self, cell_id: int | str) -> bool:
        """Stop only the execution associated with `cell_id`."""
        with self._lock:
            handle = self._handles.get(cell_id)
        if handle is None:
            return False
        return handle.stop()

    def get_handle(self, cell_id: int | str) -> ExecutionHandle | None:
        with self._lock:
            return self._handles.get(cell_id)

    def get_result(self, cell_id: int | str) -> ExecutionResult | None:
        handle = self.get_handle(cell_id)
        return handle.snapshot() if handle is not None else None

    def is_running(self, cell_id: int | str) -> bool:
        handle = self.get_handle(cell_id)
        return handle.is_running if handle is not None else False

    def clear_cell(self, cell_id: int | str) -> None:
        """Stop any running execution for `cell_id` and remove its handle."""
        with self._lock:
            handle = self._handles.pop(cell_id, None)
        if handle is not None and handle.is_running:
            handle.stop()

    def stop_all(self) -> None:
        """Stop all currently running executions managed by this instance."""
        with self._lock:
            handles = list(self._handles.values())
        for handle in handles:
            if handle.is_running:
                handle.stop()


def execute_python_code(
    code: str,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> ExecutionResult:
    """Synchronously execute Python code in an isolated local subprocess."""
    handle = ExecutionHandle(
        code=code,
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
    )
    handle.start()
    return handle.wait()
