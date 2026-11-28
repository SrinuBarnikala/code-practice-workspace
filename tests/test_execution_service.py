from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from database.db import init_db
from services import question_service as qs
from services.execution_service import (
    DEFAULT_MAX_OUTPUT_BYTES,
    EXIT_CODE_STOPPED,
    EXIT_CODE_TIMEOUT,
    STATUS_ERROR,
    STATUS_OUTPUT_LIMITED,
    STATUS_RUNNING,
    STATUS_STOPPED,
    STATUS_SUCCESS,
    STATUS_TIMEOUT,
    ExecutionManager,
    _build_popen_kwargs,
    execute_python_code,
)


def _is_pid_alive(pid: int | None) -> bool:
    """Return True if an OS process with `pid` is currently still running."""
    if pid is None or pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_until(predicate, timeout: float = 5.0, interval: float = 0.05) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


class TestExecutionService(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = ExecutionManager()

    def tearDown(self) -> None:
        self.manager.stop_all()

    def test_1_normal_successful_execution(self) -> None:
        result = execute_python_code("x = 2 + 3\nprint('hello')\nx * 10")
        self.assertEqual(result.status, STATUS_SUCCESS)
        self.assertEqual(result.exit_code, 0)
        self.assertFalse(result.timed_out)
        self.assertFalse(result.stopped)
        self.assertFalse(result.output_truncated)
        self.assertIn("hello", result.stdout)
        self.assertIn("50", result.stdout)
        self.assertEqual(result.stderr, "")
        self.assertGreaterEqual(result.execution_time_ms, 0)

        empty_result = execute_python_code("   \n  ")
        self.assertEqual(empty_result.status, STATUS_SUCCESS)
        self.assertEqual(empty_result.exit_code, 0)
        self.assertEqual(empty_result.stdout, "")
        self.assertEqual(empty_result.stderr, "")

    def test_2_python_runtime_exception(self) -> None:
        code = "print('before error')\n1 / 0"
        result = execute_python_code(code)
        self.assertEqual(result.status, STATUS_ERROR)
        self.assertNotEqual(result.exit_code, 0)
        self.assertFalse(result.timed_out)
        self.assertFalse(result.stopped)
        self.assertIn("before error", result.stdout)
        self.assertIn("ZeroDivisionError", result.stderr)

    def test_3_infinite_loop_timeout(self) -> None:
        start = time.perf_counter()
        result = execute_python_code("while True:\n    pass", timeout_seconds=0.8)
        elapsed = time.perf_counter() - start

        self.assertEqual(result.status, STATUS_TIMEOUT)
        self.assertTrue(result.timed_out)
        self.assertFalse(result.stopped)
        self.assertEqual(result.exit_code, EXIT_CODE_TIMEOUT)
        self.assertIn("timed out", result.stderr.lower())
        self.assertLess(elapsed, 6.0)

    def test_4_manual_cancellation_and_already_finished_stop(self) -> None:
        handle = self.manager.start_execution(
            cell_id=101,
            code="import time\nprint('started', flush=True)\ntime.sleep(30)",
            timeout_seconds=15.0,
        )
        self.assertTrue(
            _wait_until(lambda: "started" in handle.snapshot().stdout, timeout=5.0),
            "Expected subprocess to start and flush initial stdout",
        )
        self.assertEqual(handle.snapshot().status, STATUS_RUNNING)
        self.assertTrue(self.manager.is_running(101))

        stopped = self.manager.stop_execution(101)
        self.assertTrue(stopped)

        final = handle.wait(timeout=5.0)
        self.assertEqual(final.status, STATUS_STOPPED)
        self.assertTrue(final.stopped)
        self.assertFalse(final.timed_out)
        self.assertEqual(final.exit_code, EXIT_CODE_STOPPED)
        self.assertIn("started", final.stdout)
        self.assertIn("stopped", final.stderr.lower())
        self.assertFalse(self.manager.is_running(101))

        # Stopping an already-finished execution must be a safe no-op returning False.
        self.assertFalse(self.manager.stop_execution(101))
        self.assertFalse(handle.stop())

    def test_5_partial_output_preserved_before_timeout(self) -> None:
        code = (
            "import time\n"
            "for i in range(3):\n"
            "    print(f'line-{i}', flush=True)\n"
            "time.sleep(10)\n"
        )
        result = execute_python_code(code, timeout_seconds=1.0)
        self.assertEqual(result.status, STATUS_TIMEOUT)
        self.assertTrue(result.timed_out)
        self.assertIn("line-0", result.stdout)
        self.assertIn("line-1", result.stdout)
        self.assertIn("line-2", result.stdout)
        self.assertIn("timed out", result.stderr.lower())

    def test_6_large_output_protection_without_deadlock(self) -> None:
        limit_bytes = 8 * 1024  # 8 KB limit for fast deterministic test
        # Emit ~256 KB (> 30x the limit and larger than OS pipe buffers) and exit cleanly.
        code = "for i in range(256):\n    print('A' * 1024)\n"
        result = execute_python_code(
            code,
            timeout_seconds=10.0,
            max_output_bytes=limit_bytes,
        )
        self.assertEqual(result.status, STATUS_OUTPUT_LIMITED)
        self.assertEqual(result.exit_code, 0)
        self.assertTrue(result.output_truncated)
        self.assertTrue(result.stdout_truncated)
        self.assertIn("Output truncated", result.stdout)
        # Captured content must stay strictly near the configured limit (+ small notice).
        self.assertLessEqual(len(result.stdout.encode("utf-8")), limit_bytes + 256)

        # Default limit should be 1 MB.
        self.assertEqual(DEFAULT_MAX_OUTPUT_BYTES, 1024 * 1024)

    def test_7_two_independent_cells_no_cross_cancellation(self) -> None:
        handle_a = self.manager.start_execution(
            cell_id="cell_a",
            code="import time\nprint('A-start', flush=True)\ntime.sleep(30)",
            timeout_seconds=15.0,
        )
        handle_b = self.manager.start_execution(
            cell_id="cell_b",
            code="import time\nprint('B-start', flush=True)\ntime.sleep(1.0)\nprint('B-done', flush=True)",
            timeout_seconds=15.0,
        )

        self.assertTrue(_wait_until(lambda: "A-start" in handle_a.snapshot().stdout, timeout=5.0))
        self.assertTrue(_wait_until(lambda: "B-start" in handle_b.snapshot().stdout, timeout=5.0))

        # Stop only cell A.
        self.assertTrue(self.manager.stop_execution("cell_a"))
        res_a = handle_a.wait(timeout=5.0)
        self.assertEqual(res_a.status, STATUS_STOPPED)
        self.assertTrue(res_a.stopped)

        # Cell B must remain unaffected and finish successfully.
        res_b = handle_b.wait(timeout=6.0)
        self.assertEqual(res_b.status, STATUS_SUCCESS)
        self.assertEqual(res_b.exit_code, 0)
        self.assertIn("B-start", res_b.stdout)
        self.assertIn("B-done", res_b.stdout)

    def test_8_process_cleanup_across_all_terminal_states(self) -> None:
        # 1. Success
        h_ok = self.manager.start_execution("cleanup_ok", "print('ok')", timeout_seconds=5.0)
        res_ok = h_ok.wait(timeout=5.0)
        self.assertEqual(res_ok.status, STATUS_SUCCESS)
        self.assertTrue(_wait_until(lambda: not _is_pid_alive(h_ok.pid), timeout=3.0))

        # 2. Error
        h_err = self.manager.start_execution("cleanup_err", "raise RuntimeError('boom')", timeout_seconds=5.0)
        res_err = h_err.wait(timeout=5.0)
        self.assertEqual(res_err.status, STATUS_ERROR)
        self.assertTrue(_wait_until(lambda: not _is_pid_alive(h_err.pid), timeout=3.0))

        # 3. Timeout
        h_to = self.manager.start_execution("cleanup_to", "import time; time.sleep(30)", timeout_seconds=0.6)
        res_to = h_to.wait(timeout=5.0)
        self.assertEqual(res_to.status, STATUS_TIMEOUT)
        self.assertTrue(_wait_until(lambda: not _is_pid_alive(h_to.pid), timeout=3.0))

        # 4. Manual stop
        h_stop = self.manager.start_execution(
            "cleanup_stop",
            "import time\nprint('ready', flush=True)\ntime.sleep(30)",
            timeout_seconds=15.0,
        )
        self.assertTrue(_wait_until(lambda: "ready" in h_stop.snapshot().stdout, timeout=5.0))
        stop_pid = h_stop.pid
        self.assertTrue(_is_pid_alive(stop_pid))
        self.manager.stop_execution("cleanup_stop")
        res_stop = h_stop.wait(timeout=5.0)
        self.assertEqual(res_stop.status, STATUS_STOPPED)
        self.assertTrue(_wait_until(lambda: not _is_pid_alive(stop_pid), timeout=3.0))

        # Verify mark_persisted() is strictly idempotent (at most once).
        self.assertTrue(h_stop.mark_persisted())
        self.assertFalse(h_stop.mark_persisted())

    @unittest.skipUnless(sys.platform == "win32", "Windows-specific process-tree test")
    def test_9_windows_process_tree_termination(self) -> None:
        # Verify Windows Popen uses CREATE_NEW_PROCESS_GROUP.
        popen_kwargs = _build_popen_kwargs()
        self.assertIn("creationflags", popen_kwargs)
        self.assertTrue(
            bool(popen_kwargs["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP)
        )

        # Launch a cell that spawns a grandchild Python subprocess, records its PID, and sleeps.
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = Path(tmpdir) / "grandchild.pid"
            code = (
                "import subprocess, sys, time\n"
                "from pathlib import Path\n"
                f"pid_file = Path({str(pid_file)!r})\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "pid_file.write_text(str(child.pid), encoding='utf-8')\n"
                "print(f'grandchild={child.pid}', flush=True)\n"
                "time.sleep(60)\n"
            )

            handle = self.manager.start_execution(
                cell_id="win_tree",
                code=code,
                timeout_seconds=20.0,
            )

            self.assertTrue(
                _wait_until(lambda: pid_file.exists() and pid_file.read_text(encoding="utf-8").strip().isdigit(), timeout=6.0),
                "Grandchild PID file was not created in time",
            )
            grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
            parent_pid = handle.pid

            self.assertTrue(_is_pid_alive(parent_pid))
            self.assertTrue(_is_pid_alive(grandchild_pid))

            # Stop the cell and confirm BOTH parent and grandchild processes are terminated.
            self.assertTrue(self.manager.stop_execution("win_tree"))
            result = handle.wait(timeout=6.0)
            self.assertEqual(result.status, STATUS_STOPPED)

            self.assertTrue(
                _wait_until(lambda: not _is_pid_alive(parent_pid), timeout=4.0),
                f"Parent process {parent_pid} is still alive after Stop",
            )
            self.assertTrue(
                _wait_until(lambda: not _is_pid_alive(grandchild_pid), timeout=4.0),
                f"Grandchild process {grandchild_pid} leaked after Windows process-tree termination",
            )

    def test_timeout_setting_persistence_in_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "timeout_setting.db"
            init_db(db_path)

            self.assertEqual(qs.get_execution_timeout_seconds(default=10.0, db_path=db_path), 10.0)
            qs.set_execution_timeout_seconds(25.0, db_path=db_path)
            self.assertEqual(qs.get_execution_timeout_seconds(default=10.0, db_path=db_path), 25.0)


if __name__ == "__main__":
    unittest.main()
