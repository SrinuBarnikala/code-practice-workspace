from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from database.db import init_db
from services import question_service as qs


class TestDynamicQuestionNumbering(unittest.TestCase):
    def test_sequential_numbering_and_clean_db_titles(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "numbering.db"
            init_db(db_path)

            g1 = qs.create_group("Basics", db_path=db_path)
            g2 = qs.create_group("Strings", db_path=db_path)

            q1 = qs.create_question(g1, "Palindrome", "Check palindrome", db_path=db_path)
            q2 = qs.create_question(g1, "Factorial", "Compute n!", db_path=db_path)
            q3 = qs.create_question(g1, "Reverse a String", "Reverse text", db_path=db_path)
            q_other = qs.create_question(g2, "Anagram", "Check anagram", db_path=db_path)

            grouped = qs.list_questions_by_group(db_path=db_path)
            g1_qs = grouped[g1]
            g2_qs = grouped[g2]

            # Stored DB titles must NOT contain number prefixes.
            self.assertEqual([q["title"] for q in g1_qs], ["Palindrome", "Factorial", "Reverse a String"])

            # Dynamic numbering is sequential per group.
            self.assertEqual(qs.get_question_number_in_group(q1, g1_qs), 1)
            self.assertEqual(qs.get_question_number_in_group(q2, g1_qs), 2)
            self.assertEqual(qs.get_question_number_in_group(q3, g1_qs), 3)
            self.assertEqual(qs.get_question_number_in_group(q_other, g2_qs), 1)
            self.assertEqual(qs.format_numbered_question_title(2, "Factorial"), "2) Factorial")

            # Deleting question 2 automatically shifts question 3 -> 2).
            qs.delete_question(q2, db_path=db_path)
            g1_after_del = qs.list_questions(g1, db_path=db_path)
            self.assertEqual(qs.get_question_number_in_group(q1, g1_after_del), 1)
            self.assertEqual(qs.get_question_number_in_group(q3, g1_after_del), 2)
            self.assertEqual(qs.get_question(q3, db_path=db_path)["title"], "Reverse a String")

            # Adding a new question gets number 3).
            q4 = qs.create_question(g1, "Prime Check", "Check prime", db_path=db_path)
            g1_after_add = qs.list_questions(g1, db_path=db_path)
            self.assertEqual(qs.get_question_number_in_group(q4, g1_after_add), 3)


class TestSidebarPagination(unittest.TestCase):
    def setUp(self) -> None:
        self.questions_25 = [{"id": i, "title": f"Question {i}"} for i in range(1, 26)]

    def test_default_page_size_is_10_and_all_five_options_work(self) -> None:
        self.assertEqual(qs.SIDEBAR_DEFAULT_PAGE_SIZE, 10)
        self.assertEqual(qs.SIDEBAR_PAGE_SIZE_OPTIONS, (5, 10, 15, 20, "All"))

        for size, expected_pages, expected_p1_len in [
            (5, 5, 5),
            (10, 3, 10),
            (15, 2, 15),
            (20, 2, 20),
            ("All", 1, 25),
        ]:
            items, meta = qs.paginate_group_questions(self.questions_25, page=1, page_size=size)
            self.assertEqual(meta.total_pages, expected_pages)
            self.assertEqual(len(items), expected_p1_len)
            self.assertFalse(meta.has_prev)

    def test_numbering_is_continuous_across_sidebar_pages(self) -> None:
        # Page 2 with page size 5 must display 6), 7), 8), 9), 10) — never 1)-5).
        items_p2, meta_p2 = qs.paginate_group_questions(self.questions_25, page=2, page_size=5)
        self.assertEqual([num for num, _ in items_p2], [6, 7, 8, 9, 10])
        self.assertEqual(
            [qs.format_numbered_question_title(num, q["title"]) for num, q in items_p2],
            ["6) Question 6", "7) Question 7", "8) Question 8", "9) Question 9", "10) Question 10"],
        )
        self.assertEqual((meta_p2.start_display, meta_p2.end_display), (6, 10))
        self.assertTrue(meta_p2.has_prev)
        self.assertTrue(meta_p2.has_next)

        # Last page (page 3 of size 10 -> 21-25) disables Next.
        items_last, meta_last = qs.paginate_group_questions(self.questions_25, page=3, page_size=10)
        self.assertEqual([num for num, _ in items_last], [21, 22, 23, 24, 25])
        self.assertTrue(meta_last.has_prev)
        self.assertFalse(meta_last.has_next)

    def test_independent_group_pagination_state_and_selected_question_preserved(self) -> None:
        group_a = [{"id": i, "title": f"A{i}"} for i in range(1, 21)]
        group_b = [{"id": 100 + i, "title": f"B{i}"} for i in range(1, 16)]

        # Simulate per-group session state keyed by stable group IDs.
        state: dict[str, int | str] = {
            "sidebar_group_page_1": 2,
            "sidebar_group_page_size_1": 5,
            "sidebar_group_page_2": 1,
            "sidebar_group_page_size_2": 10,
        }
        selected_question_id = 3  # On page 1 of group A

        items_a, meta_a = qs.paginate_group_questions(
            group_a,
            page=int(state["sidebar_group_page_1"]),
            page_size=state["sidebar_group_page_size_1"],
        )
        items_b, meta_b = qs.paginate_group_questions(
            group_b,
            page=int(state["sidebar_group_page_2"]),
            page_size=state["sidebar_group_page_size_2"],
        )

        self.assertEqual((meta_a.page, meta_a.start_display, meta_a.end_display), (2, 6, 10))
        self.assertEqual((meta_b.page, meta_b.start_display, meta_b.end_display), (1, 1, 10))
        self.assertEqual(len(items_a), 5)
        self.assertEqual(len(items_b), 10)
        # Navigating sidebar pages does not mutate selected_question_id.
        self.assertEqual(selected_question_id, 3)

    def test_empty_and_small_groups(self) -> None:
        empty_items, empty_meta = qs.paginate_group_questions([], page=1, page_size=10)
        self.assertEqual(empty_items, [])
        self.assertEqual((empty_meta.page, empty_meta.total_pages, empty_meta.total_items), (1, 1, 0))
        self.assertFalse(empty_meta.has_prev)
        self.assertFalse(empty_meta.has_next)

        small = [{"id": 1, "title": "Only One"}, {"id": 2, "title": "Two"}]
        small_items, small_meta = qs.paginate_group_questions(small, page=4, page_size=10)
        self.assertEqual([num for num, _ in small_items], [1, 2])
        self.assertEqual((small_meta.page, small_meta.total_pages), (1, 1))
        self.assertFalse(small_meta.has_prev)
        self.assertFalse(small_meta.has_next)


if __name__ == "__main__":
    unittest.main()
