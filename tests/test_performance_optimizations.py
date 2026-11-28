from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from database.db import get_connection, init_db
from services import completion_service as cs
from services import question_service as qs


class TestPerformanceOptimizations(unittest.TestCase):
    def test_list_questions_by_group_and_get_cell(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "perf_test.db"
            init_db(db_path)

            g1 = qs.create_group("Arrays", db_path=db_path)
            g2 = qs.create_group("Strings", db_path=db_path)
            q1 = qs.create_question(g1, "Two Sum", "Desc 1", db_path=db_path)
            q2 = qs.create_question(g1, "Max Subarray", "Desc 2", db_path=db_path)
            q3 = qs.create_question(g2, "Valid Anagram", "Desc 3", db_path=db_path)

            grouped = qs.list_questions_by_group(db_path=db_path)
            self.assertEqual([q["id"] for q in grouped[g1]], [q1, q2])
            self.assertEqual([q["id"] for q in grouped[g2]], [q3])

            cells = qs.list_cells(q1, db_path=db_path)
            self.assertEqual(len(cells), 1)
            fetched = qs.get_cell(cells[0]["id"], db_path=db_path)
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched["id"], cells[0]["id"])
            self.assertIsNone(qs.get_cell(999999, db_path=db_path))

    def test_wal_mode_persists_after_init_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "wal_test.db"
            init_db(db_path)

            conn = get_connection(db_path)
            try:
                mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            finally:
                conn.close()

            self.assertEqual(str(mode).lower(), "wal")
            self.assertEqual(int(fk), 1)

    def test_stale_queued_jedi_request_is_skipped(self) -> None:
        before_skipped = int(cs.get_completion_metrics()["skipped_stale"])
        results: dict[str, list[dict[str, str]]] = {}

        # Hold _JEDI_LOCK briefly while queueing two requests so the first becomes stale.
        with cs._JEDI_LOCK:
            t1 = threading.Thread(
                target=lambda: results.__setitem__(
                    "first", cs.get_python_completions("nums = [1]\nnums.", 2, 5)
                )
            )
            t2 = threading.Thread(
                target=lambda: results.__setitem__(
                    "second", cs.get_python_completions("nums = [1]\nnums.ap", 2, 7)
                )
            )
            t1.start()
            # Ensure t1 registers its sequence number before t2.
            threading.Event().wait(0.05)
            t2.start()
            threading.Event().wait(0.05)

        t1.join(timeout=10)
        t2.join(timeout=10)

        after_metrics = cs.get_completion_metrics()
        self.assertGreater(int(after_metrics["skipped_stale"]), before_skipped)
        self.assertEqual(results["first"], [])
        self.assertIn("append", {item["label"] for item in results["second"]})


if __name__ == "__main__":
    unittest.main()
