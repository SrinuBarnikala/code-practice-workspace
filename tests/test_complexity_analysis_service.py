from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest

from components.complexity_panel import (
    format_math_notation,
    format_reasoning_steps,
    split_complexity_expression,
)
from database.db import CURRENT_SCHEMA_VERSION, db_session, get_schema_version, init_db
from services import question_service as qs
from services.complexity_analysis_service import (
    ComplexityValidationError,
    analyze_code_complexity,
    get_complexity_state,
    list_complexity_analyses,
    validate_complexity_payload,
)
from services.llm.base_provider import BaseLLMProvider, LLMAPIError, LLMResponse
from services.test_case_service import set_submission_cell


def _make_payload(
    *,
    summary: str = "O(n)",
    best: str = "O(1)",
    average: str = "O(n)",
    worst: str = "O(n)",
    aux: str = "O(n)",
    output: str = "O(1)",
    total: str = "O(n)",
    explanation: str = "Single pass over nums with O(1) average hash-map lookups.",
    sections: list[str] | None = None,
    assumptions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "time_complexity": {
            "summary": summary,
            "best": best,
            "average": average,
            "worst": worst,
        },
        "auxiliary_space": aux,
        "output_space": output,
        "total_space": total,
        "explanation": explanation,
        "key_code_sections": sections if sections is not None else ["for i, num in enumerate(nums): single loop"],
        "assumptions": assumptions if assumptions is not None else ["Python dict lookups are O(1) on average."],
    }


class _MockComplexityProvider(BaseLLMProvider):
    def __init__(
        self,
        provider_name: str,
        model_name: str,
        responses: list[dict[str, Any] | Exception],
    ) -> None:
        self.provider_name = provider_name
        super().__init__(model_name=model_name)
        self._responses = list(responses)
        self.call_count = 0
        self.prompts: list[str] = []

    def generate_structured(
        self,
        prompt: str,
        response_schema: dict[str, Any],
        *,
        schema_name: str = "structured_response",
        system_prompt: str = "",
        temperature: float | None = None,
        timeout_seconds: float = 45.0,
    ) -> LLMResponse:
        idx = self.call_count
        self.call_count += 1
        self.prompts.append(prompt)
        item = self._responses[min(idx, len(self._responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            data=item,
            raw_text=json.dumps(item),
            provider=self.provider_name,
            model=self.model_name,
        )


class TestComplexityMigration(unittest.TestCase):
    def test_v3_to_v4_migration_creates_complexity_analyses_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "v3_to_v4.db"
            init_db(db_path)

            with db_session(db_path) as conn:
                conn.execute("DROP TABLE complexity_analyses;")
                conn.execute("PRAGMA user_version = 3;")
                self.assertEqual(get_schema_version(conn), 3)

            init_db(db_path)
            init_db(db_path)

            with db_session(db_path) as conn:
                self.assertEqual(get_schema_version(conn), CURRENT_SCHEMA_VERSION)
                tables = {
                    r[0]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                self.assertIn("complexity_analyses", tables)


class TestComplexityAnalysisService(unittest.TestCase):
    def test_compare_experimental_and_submission_cells_on_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "compare.db"
            init_db(db_path)

            gid = qs.create_group("Algorithms", db_path=db_path)
            qid = qs.create_question(gid, "Two Sum", "Find two indices.", db_path=db_path)
            c1 = qs.list_cells(qid, db_path=db_path)[0]["id"]  # Experimental nested-loop cell
            c2 = qs.create_cell(qid, title="Cell 2", db_path=db_path)  # Submission hash-map cell
            c3 = qs.create_cell(qid, title="Cell 3", db_path=db_path)  # Sorting / recursion cell
            set_submission_cell(qid, c2, db_path=db_path)

            brute_code = (
                "def two_sum(nums, target):\n"
                "    for i in range(len(nums)):\n"
                "        for j in range(i + 1, len(nums)):\n"
                "            if nums[i] + nums[j] == target:\n"
                "                return [i, j]\n"
            )
            opt_code = (
                "def two_sum(nums, target):\n"
                "    seen = {}\n"
                "    for i, x in enumerate(nums):\n"
                "        if target - x in seen:\n"
                "            return [seen[target - x], i]\n"
                "        seen[x] = i\n"
            )
            sort_rec_code = (
                "def merge_sort(arr):\n"
                "    if len(arr) <= 1:\n"
                "        return arr\n"
                "    arr = sorted(arr)\n"
                "    return arr\n"
            )

            provider = _MockComplexityProvider(
                "groq",
                "openai/gpt-oss-20b",
                [
                    _make_payload(
                        summary="O(n^2)",
                        best="O(1)",
                        average="O(n^2)",
                        worst="O(n^2)",
                        aux="O(1)",
                        output="O(1)",
                        total="O(1)",
                        explanation="Nested loops check all pairs.",
                        sections=["Nested for loops over nums"],
                    ),
                    _make_payload(
                        summary="O(n)",
                        aux="O(n)",
                        output="O(1)",
                        total="O(n)",
                        explanation="Single pass with hash map.",
                    ),
                    _make_payload(
                        summary="O(n log n)",
                        best="O(n)",
                        average="O(n log n)",
                        worst="O(n log n)",
                        aux="O(n)",
                        output="O(n)",
                        total="O(n)",
                        explanation="Timsort uses O(n log n) time and O(n) auxiliary + output space.",
                        sections=["sorted(arr) Timsort call", "Recursive base case check"],
                    ),
                ],
            )

            # Experimental cell (not submission cell) can be analyzed
            out1 = analyze_code_complexity(qid, c1, code=brute_code, provider=provider, db_path=db_path)
            self.assertFalse(out1.from_cache)
            self.assertEqual(out1.record.time_complexity, "O(n^2)")
            self.assertEqual(out1.record.auxiliary_space, "O(1)")
            self.assertIn("for j in range", provider.prompts[0])

            # Submission cell analyzed independently
            out2 = analyze_code_complexity(qid, c2, code=opt_code, provider=provider, db_path=db_path)
            self.assertEqual(out2.record.time_complexity, "O(n)")
            self.assertEqual(out2.record.auxiliary_space, "O(n)")

            # Sorting/recursion + auxiliary vs output space
            out3 = analyze_code_complexity(qid, c3, code=sort_rec_code, provider=provider, db_path=db_path)
            self.assertEqual(out3.record.time_complexity, "O(n log n)")
            self.assertEqual(out3.record.auxiliary_space, "O(n)")
            self.assertEqual(out3.record.output_space, "O(n)")
            self.assertEqual(out3.record.total_space, "O(n)")
            self.assertEqual(provider.call_count, 3)

    def test_caching_stale_detection_provider_switch_and_force_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cache.db"
            init_db(db_path)

            gid = qs.create_group("Cache", db_path=db_path)
            qid = qs.create_question(gid, "Linear Scan", "Scan list", db_path=db_path)
            cid = qs.list_cells(qid, db_path=db_path)[0]["id"]

            code_v1 = "def f(a):\n    return sum(a)\n"
            code_v2 = "def f(a):\n    return sum(x * y for x in a for y in a)\n"

            groq_p = _MockComplexityProvider(
                "groq",
                "openai/gpt-oss-20b",
                [_make_payload(summary="O(n)"), _make_payload(summary="O(n) refreshed")],
            )
            openai_p = _MockComplexityProvider(
                "openai",
                "gpt-6-luna",
                [_make_payload(summary="O(n) via OpenAI")],
            )

            # 0. Before any analysis, get_complexity_state makes zero LLM calls
            init_state = get_complexity_state(
                qid, cid, code_v1, provider_name="groq", model_name="openai/gpt-oss-20b", db_path=db_path
            )
            self.assertIsNone(init_state.current)
            self.assertFalse(init_state.is_stale)

            # 1. First explicit analysis -> cache miss (1 LLM call)
            res1 = analyze_code_complexity(qid, cid, code=code_v1, provider=groq_p, db_path=db_path)
            self.assertFalse(res1.from_cache)
            self.assertEqual(groq_p.call_count, 1)

            # 2. Same code + same provider/model -> cache hit (0 new LLM calls)
            res2 = analyze_code_complexity(qid, cid, code=code_v1, provider=groq_p, db_path=db_path)
            self.assertTrue(res2.from_cache)
            self.assertEqual(res2.record.id, res1.record.id)
            self.assertEqual(groq_p.call_count, 1)

            # 3. Editing the code marks previous analysis as STALE and does not return it as current
            stale_code_state = get_complexity_state(
                qid, cid, code_v2, provider_name="groq", model_name="openai/gpt-oss-20b", db_path=db_path
            )
            self.assertIsNone(stale_code_state.current)
            self.assertTrue(stale_code_state.is_stale)
            self.assertIn("Code has changed", stale_code_state.stale_reason)

            # 4. Switching provider/model invalidates current cache entry
            stale_model_state = get_complexity_state(
                qid, cid, code_v1, provider_name="openai", model_name="gpt-6-luna", db_path=db_path
            )
            self.assertIsNone(stale_model_state.current)
            self.assertTrue(stale_model_state.is_stale)

            res_openai = analyze_code_complexity(qid, cid, code=code_v1, provider=openai_p, db_path=db_path)
            self.assertFalse(res_openai.from_cache)
            self.assertEqual(res_openai.record.provider, "openai")
            self.assertEqual(res_openai.record.model, "gpt-6-luna")

            # 5. Force refresh calls LLM again AND preserves historical rows
            res_forced = analyze_code_complexity(
                qid, cid, code=code_v1, force_refresh=True, provider=groq_p, db_path=db_path
            )
            self.assertFalse(res_forced.from_cache)
            self.assertEqual(groq_p.call_count, 2)
            self.assertEqual(res_forced.record.time_complexity, "O(n) refreshed")

            # All 3 historical rows preserved (initial groq, openai, refreshed groq)
            history = list_complexity_analyses(qid, cid, limit=10, db_path=db_path)
            self.assertEqual(len(history), 3)

    def test_errors_malformed_responses_and_empty_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "errors.db"
            init_db(db_path)

            gid = qs.create_group("Errors", db_path=db_path)
            qid = qs.create_question(gid, "Q1", "Desc", db_path=db_path)
            cid = qs.list_cells(qid, db_path=db_path)[0]["id"]

            # Empty code rejected before calling LLM
            p_empty = _MockComplexityProvider("groq", "openai/gpt-oss-20b", [_make_payload()])
            with self.assertRaises(ValueError):
                analyze_code_complexity(qid, cid, code="   ", provider=p_empty, db_path=db_path)
            self.assertEqual(p_empty.call_count, 0)

            # Malformed / placeholder payload rejected
            with self.assertRaises(ComplexityValidationError):
                validate_complexity_payload({"time_complexity": {"summary": "TBD"}, "auxiliary_space": "O(1)", "explanation": "x"})

            # LLM API error propagated cleanly without saving partial record
            p_err = _MockComplexityProvider("groq", "openai/gpt-oss-20b", [LLMAPIError("Rate limited", status_code=429)])
            with self.assertRaises(LLMAPIError):
                analyze_code_complexity(qid, cid, code="x = 1", provider=p_err, db_path=db_path)
            self.assertEqual(list_complexity_analyses(qid, cid, db_path=db_path), [])

    def test_complexity_panel_ui_renders_current_and_stale_without_llm_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ui_comp.db"
            init_db(db_path)

            qs.set_llm_settings("groq", "openai/gpt-oss-20b", db_path=db_path)
            gid = qs.create_group("UI", db_path=db_path)
            qid = qs.create_question(gid, "Two Sum", "Desc", db_path=db_path)
            cid = qs.list_cells(qid, db_path=db_path)[0]["id"]
            code_v1 = "def two_sum(a, t):\n    return [0, 1]\n"

            p = _MockComplexityProvider("groq", "openai/gpt-oss-20b", [_make_payload()])
            analyze_code_complexity(qid, cid, code=code_v1, provider=p, db_path=db_path)

            # 1. Current analysis renders metrics, reasoning, assumptions, and static-estimate disclaimer
            script_ok = f"""
from pathlib import Path
import database.db as db_mod
db_mod.DEFAULT_DB_PATH = Path({str(db_path)!r})
from components.complexity_panel import render_complexity_panel
render_complexity_panel({qid}, {cid}, {code_v1!r})
"""
            at = AppTest.from_string(script_ok)
            at.run(timeout=10)
            self.assertFalse(at.exception)
            rendered = "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])
            expander_labels = [e.label for e in at.expander]
            self.assertIn("AI-assisted static complexity estimate", rendered)
            self.assertIn("Step-by-Step Reasoning", rendered)
            self.assertTrue(any("Key Code Sections" in lbl for lbl in expander_labels))
            self.assertTrue(any("Assumptions & Caveats" in lbl for lbl in expander_labels))
            self.assertIsNotNone(at.button(key=f"force_complexity_cell_{cid}"))

            # 2. Edited code shows stale warning and hides stale analysis as current
            script_stale = f"""
from pathlib import Path
import database.db as db_mod
db_mod.DEFAULT_DB_PATH = Path({str(db_path)!r})
from components.complexity_panel import render_complexity_panel
render_complexity_panel({qid}, {cid}, "def two_sum(a, t):\\n    return []\\n")
"""
            at_stale = AppTest.from_string(script_stale)
            at_stale.run(timeout=10)
            self.assertFalse(at_stale.exception)
            self.assertTrue(any("Outdated" in w.value for w in at_stale.warning))

    def test_presentation_math_formatting_splitting_reasoning_and_html_safety(self) -> None:
        # Math notation formatting
        self.assertEqual(format_math_notation("O(N^2)"), "O(N²)")
        self.assertEqual(format_math_notation("Theta(N^(3/2) sqrt(log N))"), "Θ(N^(3/2) √(log N))")
        self.assertEqual(format_math_notation("O((N log N)^(3/2))"), "O((N log N)^(3/2))")

        # Splitting expression vs secondary qualification without losing text
        expr, note = split_complexity_expression("O((N log N)^(3/2)) — where N is the number of elements")
        self.assertEqual(expr, "O((N log N)^(3/2))")
        self.assertEqual(note, "where N is the number of elements")

        expr2, note2 = split_complexity_expression("O(N^2) due to nested loops")
        self.assertEqual(expr2, "O(N²)")
        self.assertEqual(note2, "due to nested loops")

        # Reasoning split preserves all text and separates derivation block
        dense = (
            "The outer loop iterates N times over the input array. "
            "Inside it, a dictionary lookup runs in O(1) average time. "
            "Therefore total time is O(N) with O(N) auxiliary space.\n\n"
            "Mathematical derivation: T(N) = c * N + d = Θ(N)."
        )
        steps, deriv = format_reasoning_steps(dense)
        self.assertEqual(len(steps), 3)
        self.assertEqual(len(deriv), 1)
        self.assertIn("Θ(N)", deriv[0])

        # HTML escaping safety in rendered summary cards against untrusted LLM output
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "xss_safe.db"
            init_db(db_path)
            qs.set_llm_settings("groq", "openai/gpt-oss-20b", db_path=db_path)
            gid = qs.create_group("Safety", db_path=db_path)
            qid = qs.create_question(gid, "XSS Test", "Desc", db_path=db_path)
            cid = qs.list_cells(qid, db_path=db_path)[0]["id"]
            code = "def f(x):\n    return x\n"
            p = _MockComplexityProvider(
                "groq",
                "openai/gpt-oss-20b",
                [
                    _make_payload(
                        summary="O(N^2) <script>alert(1)</script>",
                        aux="O(1)",
                        explanation="Step 1: Runs in O(N^2).\n\nDerivation: T(N) = N^2.",
                    )
                ],
            )
            analyze_code_complexity(qid, cid, code=code, provider=p, db_path=db_path)

            script_xss = f"""
from pathlib import Path
import database.db as db_mod
db_mod.DEFAULT_DB_PATH = Path({str(db_path)!r})
from components.complexity_panel import render_complexity_panel
render_complexity_panel({qid}, {cid}, {code!r})
"""
            at_xss = AppTest.from_string(script_xss)
            at_xss.run(timeout=10)
            self.assertFalse(at_xss.exception)
            all_md = "\n".join(m.value for m in at_xss.markdown)
            self.assertIn("O(N²)", all_md)
            self.assertNotIn("<script>alert(1)</script>", all_md)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", all_md)
            self.assertTrue(any("Detailed Mathematical Derivation" in e.label for e in at_xss.expander))


if __name__ == "__main__":
    unittest.main()
