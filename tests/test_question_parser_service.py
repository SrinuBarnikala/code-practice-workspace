from __future__ import annotations

import unittest

from services.question_parser_service import parse_questions, suggest_group_name


class TestQuestionParserNumbering(unittest.TestCase):
    def test_all_supported_numbering_formats(self) -> None:
        sample = "\n".join(
            [
                "1) Palindrome",
                "2) Reverse a string",
                "3. Find factorial",
                "4.Check whether a number is prime",
                "5 Find duplicate elements",
                "10) Find the largest element",
                "10. Find the smallest element",
            ]
        )
        res = parse_questions(sample)
        titles = [q.title for q in res.questions]
        self.assertEqual(
            titles,
            [
                "Palindrome",
                "Reverse a string",
                "Find factorial",
                "Check whether a number is prime",
                "Find duplicate elements",
                "Find the largest element",
                "Find the smallest element",
            ],
        )

    def test_no_space_after_dot_and_space_only(self) -> None:
        sample = "1.Palindrome\n2. Reverse\n3 Factorial"
        res = parse_questions(sample)
        self.assertEqual([q.title for q in res.questions], ["Palindrome", "Reverse", "Factorial"])

    def test_no_space_paren_q_prefix_and_markdown_headings(self) -> None:
        sample = "\n".join(
            [
                "1)factorial",
                "2)palindrome",
                "Q3) Reverse a String",
                "### 4) Check Prime Number",
                "10) Find Max",
                "11) Find Min",
            ]
        )
        res = parse_questions(sample)
        self.assertEqual(
            [q.title for q in res.questions],
            [
                "factorial",
                "palindrome",
                "Reverse a String",
                "Check Prime Number",
                "Find Max",
                "Find Min",
            ],
        )


class TestQuestionParserDescriptions(unittest.TestCase):
    def test_multiline_and_multi_paragraph_descriptions(self) -> None:
        sample = """
1) Palindrome

Write a program to check whether
a given string is a palindrome.

Example:
Input: "radar"
Output: True

2) Reverse a String

Write a program to reverse a string
without using built-in functions.

Constraints:
- Time complexity: O(n)
- Ignore leading/trailing spaces

3) Factorial

Write a program to calculate the
factorial of a number using recursion.
"""
        res = parse_questions(sample)
        self.assertEqual(len(res.questions), 3)
        self.assertEqual(res.questions[0].title, "Palindrome")
        self.assertIn("a given string is a palindrome.", res.questions[0].description)
        self.assertIn('Input: "radar"', res.questions[0].description)

        self.assertEqual(res.questions[1].title, "Reverse a String")
        self.assertIn("Constraints:", res.questions[1].description)
        self.assertIn("Time complexity: O(n)", res.questions[1].description)

        self.assertEqual(res.questions[2].title, "Factorial")
        self.assertIn("factorial of a number using recursion.", res.questions[2].description)

    def test_numbered_subpoints_do_not_split_into_false_questions(self) -> None:
        sample = """
1) Find the sum of two numbers.

Requirements:
1. Take input from the user.
2. Validate the input.
3. Print the result.

2) Find factorial.
Calculate n! iteratively.
"""
        res = parse_questions(sample)
        self.assertEqual(len(res.questions), 2)
        self.assertEqual(res.questions[0].title, "Find the sum of two numbers.")
        self.assertIn("Requirements:", res.questions[0].description)
        self.assertIn("1. Take input from the user.", res.questions[0].description)
        self.assertIn("2. Validate the input.", res.questions[0].description)
        self.assertIn("3. Print the result.", res.questions[0].description)
        self.assertEqual(res.questions[1].title, "Find factorial.")
        self.assertEqual(res.questions[1].description, "Calculate n! iteratively.")

    def test_code_snippets_inside_descriptions_are_preserved(self) -> None:
        sample = """
1) Fix the loop
Given the snippet below, fix the off-by-one bug:

```python
# 1) Not a question
# 2) Also not a question
for i in range(1, 5):
    print(i)
```

2) Next problem
Simple description.
"""
        res = parse_questions(sample)
        self.assertEqual(len(res.questions), 2)
        self.assertIn("```python", res.questions[0].description)
        self.assertIn("for i in range(1, 5):", res.questions[0].description)

    def test_requirements_example_io_and_double_spaced_steps_stay_in_parent_question(self) -> None:
        sample = """
1) Find the sum of two numbers.

Requirements:
1. Take input from the user.
2. Validate the input.
3. Print the result.

Example:
Input: 10, 20
Output: 30

2) Find the factorial of a number.
"""
        res = parse_questions(sample)
        self.assertEqual(len(res.questions), 2)
        self.assertEqual(res.questions[0].title, "Find the sum of two numbers.")
        self.assertIn("1. Take input from the user.", res.questions[0].description)
        self.assertIn("Input: 10, 20", res.questions[0].description)
        self.assertIn("Output: 30", res.questions[0].description)
        self.assertEqual(res.questions[1].title, "Find the factorial of a number.")

        # Same delimiter (".") with double-spaced Steps inside Question 1 before Question 2
        same_delim = """
1. Sum two numbers

Steps:

1. Read input

2. Compute sum

3. Print output

2. Factorial of a number
Compute n! iteratively.
"""
        res2 = parse_questions(same_delim)
        self.assertEqual(len(res2.questions), 2)
        self.assertEqual(res2.questions[0].title, "Sum two numbers")
        self.assertIn("2. Compute sum", res2.questions[0].description)
        self.assertEqual(res2.questions[1].title, "Factorial of a number")


class TestQuestionParserOrderingAndBoilerplate(unittest.TestCase):
    def test_preserves_original_order_even_with_non_sequential_numbers(self) -> None:
        sample = """
10) Zebra Problem
Desc Z

2) Apple Problem
Desc A

5) Middle Problem
Desc M
"""
        res = parse_questions(sample)
        self.assertEqual(
            [q.title for q in res.questions],
            ["Zebra Problem", "Apple Problem", "Middle Problem"],
        )
        self.assertEqual([q.index for q in res.questions], [1, 2, 3])

    def test_excludes_intro_and_closing_boilerplate(self) -> None:
        sample = """
Here are 30 Python questions for beginners.
Practice these questions to improve your skills.

1) Two Sum
Find two numbers that sum to target.

2) Valid Anagram
Check if two strings are anagrams.

Hope these questions help you!
"""
        res = parse_questions(sample)
        self.assertEqual(len(res.questions), 2)
        self.assertEqual([q.title for q in res.questions], ["Two Sum", "Valid Anagram"])
        self.assertNotIn("Hope these questions help you!", res.questions[1].description)
        self.assertIn("Hope these questions help you!", res.outro_text)

    def test_group_name_suggestion(self) -> None:
        self.assertEqual(
            suggest_group_name(document_title="Python Programming Practice"),
            "Python Basics",
        )
        self.assertEqual(
            suggest_group_name(source_name="dynamic_programming_problems.pdf"),
            "Dynamic Programming",
        )
        self.assertEqual(
            suggest_group_name(intro_text="Here are 20 Python Strings questions"),
            "Python Strings",
        )


class TestQuestionParserEdgeCases(unittest.TestCase):
    def test_empty_and_no_detectable_questions(self) -> None:
        empty = parse_questions("   ")
        self.assertEqual(empty.questions, [])
        self.assertTrue(empty.warnings)

        unstructured = parse_questions("This is just an essay with no numbered questions at all.")
        self.assertEqual(unstructured.questions, [])
        self.assertEqual(len(unstructured.unclassified_blocks), 1)
        self.assertTrue(unstructured.warnings)

    def test_duplicate_numbering_flagged_not_dropped(self) -> None:
        sample = "1) First\n2) Second\n2) Duplicate Second\n3) Third"
        res = parse_questions(sample)
        self.assertEqual(len(res.questions), 4)
        self.assertTrue(res.questions[2].needs_review)
        self.assertIn("Duplicate numbering", res.questions[2].review_reason)

    def test_missing_descriptions_allowed(self) -> None:
        sample = "1) Reverse string\n2) Check prime"
        res = parse_questions(sample)
        self.assertEqual(len(res.questions), 2)
        self.assertEqual(res.questions[0].description, "")
        self.assertEqual(res.questions[1].description, "")

    def test_large_collection_100_questions(self) -> None:
        blocks = [f"{i}) Question {i}\nSolve problem number {i}." for i in range(1, 101)]
        res = parse_questions("\n\n".join(blocks))
        self.assertEqual(len(res.questions), 100)
        self.assertEqual(res.questions[0].title, "Question 1")
        self.assertEqual(res.questions[99].title, "Question 100")

    def test_unclassified_substantial_intro_preserved_for_review(self) -> None:
        long_block = (
            "This is a long unclassified block of problem notes that does not match any "
            "boilerplate phrase and exceeds eighty characters so the parser should preserve "
            "it in unclassified_blocks for the user to review instead of discarding it."
        )
        sample = f"{long_block}\n\n1) Actual Question\nSolve it."
        res = parse_questions(sample)
        self.assertEqual(len(res.questions), 1)
        self.assertEqual(len(res.unclassified_blocks), 1)
        self.assertIn("long unclassified block", res.unclassified_blocks[0])


if __name__ == "__main__":
    unittest.main()
