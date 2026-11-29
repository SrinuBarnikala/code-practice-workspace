from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from database.db import init_db
from services import question_service as qs
from services.question_import_service import (
    PAGE_SIZE_ALL,
    ImportQuestionItem,
    bulk_import_questions,
    compute_pagination,
    slice_page_items,
)


class TestImportPagination(unittest.TestCase):
    def setUp(self) -> None:
        self.items_30 = [{"uid": i, "title": f"Q{i}", "description": f"D{i}"} for i in range(1, 31)]

    def test_30_questions_page_size_5(self) -> None:
        p1, meta1 = slice_page_items(self.items_30, page=1, page_size=5)
        self.assertEqual([x["uid"] for x in p1], [1, 2, 3, 4, 5])
        self.assertEqual(meta1.total_pages, 6)
        self.assertEqual((meta1.start_display, meta1.end_display), (1, 5))
        self.assertFalse(meta1.has_prev)
        self.assertTrue(meta1.has_next)

        p6, meta6 = slice_page_items(self.items_30, page=6, page_size=5)
        self.assertEqual([x["uid"] for x in p6], [26, 27, 28, 29, 30])
        self.assertTrue(meta6.has_prev)
        self.assertFalse(meta6.has_next)

    def test_30_questions_page_sizes_10_15_20_and_all(self) -> None:
        for size, expected_pages, expected_p1_len in [
            (10, 3, 10),
            (15, 2, 15),
            (20, 2, 20),
            (PAGE_SIZE_ALL, 1, 30),
        ]:
            sliced, meta = slice_page_items(self.items_30, page=1, page_size=size)
            self.assertEqual(meta.total_pages, expected_pages)
            self.assertEqual(len(sliced), expected_p1_len)

        # Page 2 of 20 should have the remaining 10 items (21-30).
        p2_20, meta_p2 = slice_page_items(self.items_30, page=2, page_size=20)
        self.assertEqual([x["uid"] for x in p2_20], list(range(21, 31)))
        self.assertEqual((meta_p2.start_display, meta_p2.end_display), (21, 30))
        self.assertFalse(meta_p2.has_next)

    def test_incomplete_final_page_and_clamping(self) -> None:
        items_23 = self.items_30[:23]
        p5, meta5 = slice_page_items(items_23, page=5, page_size=5)
        self.assertEqual([x["uid"] for x in p5], [21, 22, 23])
        self.assertEqual(meta5.total_pages, 5)
        self.assertEqual((meta5.start_display, meta5.end_display), (21, 23))

        # Out-of-range page numbers clamp cleanly.
        clamped_low = compute_pagination(23, page=-2, page_size=5)
        self.assertEqual(clamped_low.page, 1)
        clamped_high = compute_pagination(23, page=99, page_size=5)
        self.assertEqual(clamped_high.page, 5)

    def test_edits_persist_across_navigation_and_page_size_changes(self) -> None:
        # Simulate canonical draft list edited on page 1, navigating to page 2,
        # changing page size to 10 (resetting to page 1), and returning.
        draft = [dict(item) for item in self.items_30]
        p1, _ = slice_page_items(draft, page=1, page_size=5)
        p1[1]["title"] = "Edited Question 2"
        p1[1]["description"] = "Updated description"

        # Navigate to page 2 (size 5)
        p2, meta2 = slice_page_items(draft, page=2, page_size=5)
        self.assertEqual(p2[0]["uid"], 6)
        self.assertEqual(meta2.page, 2)

        # Change page size to 10 and reset to page 1
        p1_10, meta10 = slice_page_items(draft, page=1, page_size=10)
        self.assertEqual(meta10.page, 1)
        self.assertEqual(p1_10[1]["title"], "Edited Question 2")
        self.assertEqual(p1_10[1]["description"], "Updated description")


class TestBulkDatabaseImport(unittest.TestCase):
    def test_import_into_new_group_preserves_order_and_creates_cell_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "import_new.db"
            init_db(db_path)

            items = [
                ImportQuestionItem(title="Zebra Question", description="First in doc"),
                ImportQuestionItem(title="Alpha Question", description="Second in doc"),
                ImportQuestionItem(title="Middle Question", description=""),
            ]
            result = bulk_import_questions(
                items,
                group_mode="new",
                new_group_title="Python Basics",
                db_path=db_path,
            )

            self.assertTrue(result.created_new_group)
            self.assertEqual(result.group_title, "Python Basics")
            self.assertEqual(result.imported_count, 3)
            self.assertEqual(len(result.question_ids), 3)

            stored_qs = qs.list_questions(group_id=result.group_id, db_path=db_path)
            self.assertEqual(
                [q["title"] for q in stored_qs],
                ["Zebra Question", "Alpha Question", "Middle Question"],
            )

            for q in stored_qs:
                cells = qs.list_cells(q["id"], db_path=db_path)
                self.assertEqual(len(cells), 1)
                self.assertEqual(cells[0]["title"], "Cell 1")
                self.assertEqual(cells[0]["position"], 1)
                self.assertEqual(cells[0]["code"], "")

            self.assertEqual(qs.get_last_question_id(db_path=db_path), result.question_ids[0])
            self.assertEqual(qs.get_last_cell_id(db_path=db_path), result.first_cell_id)

    def test_import_into_existing_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "import_existing.db"
            init_db(db_path)

            gid = qs.create_group("Strings", db_path=db_path)
            existing_qid = qs.create_question(gid, "Existing Q", "Desc", db_path=db_path)

            result = bulk_import_questions(
                [
                    ImportQuestionItem(title="Palindrome", description="Check palindrome"),
                    ImportQuestionItem(title="Anagram", description="Check anagram"),
                ],
                group_mode="existing",
                existing_group_id=gid,
                db_path=db_path,
            )

            self.assertFalse(result.created_new_group)
            self.assertEqual(result.group_id, gid)
            stored_qs = qs.list_questions(group_id=gid, db_path=db_path)
            self.assertEqual(
                [q["id"] for q in stored_qs],
                [existing_qid, result.question_ids[0], result.question_ids[1]],
            )

    def test_transaction_rollback_on_failure_leaves_no_partial_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "rollback.db"
            init_db(db_path)

            # Invalid empty title on second item must fail before committing anything.
            with self.assertRaises(ValueError):
                bulk_import_questions(
                    [
                        ImportQuestionItem(title="Valid Q1", description="OK"),
                        ImportQuestionItem(title="   ", description="Bad"),
                    ],
                    group_mode="new",
                    new_group_title="Should Not Exist",
                    db_path=db_path,
                )

            self.assertEqual(qs.list_groups(db_path=db_path), [])
            self.assertEqual(qs.list_questions(db_path=db_path), [])

            # Duplicate group name on new mode must fail cleanly without partial inserts.
            qs.create_group("Existing Group", db_path=db_path)
            with self.assertRaises(ValueError):
                bulk_import_questions(
                    [ImportQuestionItem(title="Q1", description="D1")],
                    group_mode="new",
                    new_group_title="Existing Group",
                    db_path=db_path,
                )
            self.assertEqual(qs.list_questions(db_path=db_path), [])


if __name__ == "__main__":
    unittest.main()
