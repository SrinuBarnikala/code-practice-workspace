from __future__ import annotations

import json
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from services.completion_service import (
    TOKEN_HEADER,
    get_python_completions,
    get_python_hover,
    get_python_signatures,
    start_completion_server,
)


def _labels(items: list[dict[str, str]]) -> set[str]:
    return {item["label"] for item in items}


class TestJediCompletions(unittest.TestCase):
    def test_list_methods(self) -> None:
        code = "nums = [1, 2, 3]\nnums."
        items = get_python_completions(code, line=2, column=5)
        labels = _labels(items)
        self.assertTrue({"append", "extend", "pop", "sort", "reverse"}.issubset(labels))

    def test_string_methods(self) -> None:
        code = 's = "hello"\ns.'
        items = get_python_completions(code, line=2, column=2)
        labels = _labels(items)
        self.assertTrue({"split", "strip", "upper", "lower", "replace"}.issubset(labels))

    def test_dict_methods(self) -> None:
        code = 'd = {"a": 1}\nd.'
        items = get_python_completions(code, line=2, column=2)
        labels = _labels(items)
        self.assertTrue({"keys", "values", "items", "get", "update"}.issubset(labels))

    def test_tuple_methods(self) -> None:
        code = "t = (1, 2, 3)\nt."
        items = get_python_completions(code, line=2, column=2)
        labels = _labels(items)
        self.assertTrue({"count", "index"}.issubset(labels))

    def test_builtin_functions(self) -> None:
        code = "pri"
        items = get_python_completions(code, line=1, column=3)
        self.assertIn("print", _labels(items))

        code2 = "len"
        items2 = get_python_completions(code2, line=1, column=3)
        self.assertIn("len", _labels(items2))

    def test_stdlib_math_module(self) -> None:
        code = "import math\nmath."
        items = get_python_completions(code, line=2, column=5)
        labels = _labels(items)
        self.assertTrue({"sqrt", "ceil", "floor", "pi", "sin"}.issubset(labels))

    def test_user_defined_function_and_class(self) -> None:
        code = (
            "def compute_score(x):\n"
            "    return x * 2\n\n"
            "class PracticeSession:\n"
            "    def mark_solved(self):\n"
            "        pass\n\n"
            "sess = PracticeSession()\n"
            "sess."
        )
        items = get_python_completions(code, line=9, column=5)
        self.assertIn("mark_solved", _labels(items))

        code_fn = code[:-5] + "comp"
        fn_items = get_python_completions(code_fn, line=9, column=4)
        self.assertIn("compute_score", _labels(fn_items))

    def test_multiple_independent_cells_do_not_mix(self) -> None:
        cell_a = "def alpha_only_fn():\n    return 1\nalpha_"
        cell_b = "def beta_only_fn():\n    return 2\nalpha_"

        a_labels = _labels(get_python_completions(cell_a, line=3, column=6))
        b_labels = _labels(get_python_completions(cell_b, line=3, column=6))

        self.assertIn("alpha_only_fn", a_labels)
        self.assertNotIn("alpha_only_fn", b_labels)

    def test_out_of_bounds_position_safe(self) -> None:
        items = get_python_completions("x = 1", line=99, column=99)
        self.assertIsInstance(items, list)

    def test_signature_help_list_append(self) -> None:
        code = "nums = [1, 3, 5, 7]\nnums.append("
        data = get_python_signatures(code, line=2, column=12)
        self.assertGreater(len(data["signatures"]), 0)
        sig = data["signatures"][0]
        self.assertIn("append(", sig["label"])
        self.assertIn("Append object", sig["documentation"])

    def test_hover_list_append(self) -> None:
        code = "nums = [1, 3, 5, 7]\nnums.append"
        data = get_python_hover(code, line=2, column=11)
        self.assertIn("append(", data["contents"])
        self.assertIn("Append object", data["contents"])


class TestCompletionHTTPServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = start_completion_server()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()

    def test_server_binds_localhost_ephemeral_daemon(self) -> None:
        self.assertEqual(self.server.host, "127.0.0.1")
        self.assertGreater(self.server.port, 0)
        self.assertTrue(self.server.thread.daemon)
        self.assertTrue(self.server.thread.is_alive())

    def test_options_cors_preflight(self) -> None:
        req = Request(self.server.url, method="OPTIONS")
        with urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 204)
            self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")
            self.assertIn("POST", resp.headers.get("Access-Control-Allow-Methods", ""))
            self.assertIn(TOKEN_HEADER, resp.headers.get("Access-Control-Allow-Headers", ""))

    def test_rejects_missing_or_invalid_token(self) -> None:
        payload = json.dumps({"code": "import math\nmath.", "line": 2, "column": 5}).encode("utf-8")
        req = Request(
            self.server.url,
            data=payload,
            headers={"Content-Type": "application/json", TOKEN_HEADER: "wrong-token"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 403)

    def test_post_returns_jedi_completions(self) -> None:
        payload = json.dumps({"code": "nums = [1, 2]\nnums.", "line": 2, "column": 5}).encode("utf-8")
        req = Request(
            self.server.url,
            data=payload,
            headers={"Content-Type": "application/json", TOKEN_HEADER: self.server.token},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "*")
            body = json.loads(resp.read().decode("utf-8"))

        items = body["items"]
        self.assertIsInstance(items, list)
        labels = _labels(items)
        self.assertIn("append", labels)

        append_item = next(item for item in items if item["label"] == "append")
        self.assertIn("kind", append_item)
        self.assertIn("detail", append_item)
        self.assertIn("documentation", append_item)
        self.assertIn("insertText", append_item)

    def test_post_signature_and_hover_endpoints(self) -> None:
        sig_url = self.server.url.replace("/complete", "/signature")
        sig_payload = json.dumps(
            {"code": "nums = [1, 2]\nnums.append(", "line": 2, "column": 12}
        ).encode("utf-8")
        req = Request(
            sig_url,
            data=sig_payload,
            headers={"Content-Type": "application/json", TOKEN_HEADER: self.server.token},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            sig_body = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(sig_body["signatures"])
        self.assertIn("append(", sig_body["signatures"][0]["label"])

        hover_url = self.server.url.replace("/complete", "/hover")
        hover_payload = json.dumps(
            {"code": "nums = [1, 2]\nnums.append", "line": 2, "column": 11}
        ).encode("utf-8")
        req2 = Request(
            hover_url,
            data=hover_payload,
            headers={"Content-Type": "application/json", TOKEN_HEADER: self.server.token},
            method="POST",
        )
        with urlopen(req2, timeout=5) as resp2:
            self.assertEqual(resp2.status, 200)
            hover_body = json.loads(resp2.read().decode("utf-8"))
        self.assertIn("append(", hover_body["contents"])


if __name__ == "__main__":
    unittest.main()
