from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import jedi
from jedi.api.environment import InterpreterEnvironment

MAX_COMPLETIONS = 150
MAX_DOC_ITEMS = 25
MAX_DOC_CHARS = 500
COMPLETION_PATH = "/complete"
SIGNATURE_PATH = "/signature"
HOVER_PATH = "/hover"
TOKEN_HEADER = "X-Completion-Token"

_JEDI_LOCK = threading.Lock()
_JEDI_ENV = InterpreterEnvironment()

_SEQ_LOCK = threading.Lock()
_LATEST_SEQ: dict[str, int] = {
    COMPLETION_PATH: 0,
    SIGNATURE_PATH: 0,
    HOVER_PATH: 0,
}
_METRICS: dict[str, float | int] = {
    "requests": 0,
    "skipped_stale": 0,
    "last_lock_wait_ms": 0.0,
    "last_jedi_ms": 0.0,
}


def _next_request_seq(kind: str) -> int:
    with _SEQ_LOCK:
        _LATEST_SEQ[kind] = _LATEST_SEQ.get(kind, 0) + 1
        _METRICS["requests"] = int(_METRICS["requests"]) + 1
        return _LATEST_SEQ[kind]


def _is_stale_request(kind: str, seq: int) -> bool:
    with _SEQ_LOCK:
        if seq != _LATEST_SEQ.get(kind, 0):
            _METRICS["skipped_stale"] = int(_METRICS["skipped_stale"]) + 1
            return True
        return False


def _record_timing(lock_wait_ms: float, jedi_ms: float) -> None:
    with _SEQ_LOCK:
        _METRICS["last_lock_wait_ms"] = round(lock_wait_ms, 2)
        _METRICS["last_jedi_ms"] = round(jedi_ms, 2)


def get_completion_metrics() -> dict[str, float | int]:
    """Return a snapshot of Jedi lock-wait, processing time, and skipped stale requests."""
    with _SEQ_LOCK:
        return dict(_METRICS)


def _sort_prefix(name: str) -> str:
    if name.startswith("__") and name.endswith("__"):
        return "2_"
    if name.startswith("_"):
        return "1_"
    return "0_"


def _format_completion(completion: Any, include_doc: bool = True) -> dict[str, str]:
    name = str(completion.name)
    kind = str(completion.type or "text")
    detail = str(completion.description or kind)
    insert_text = str(completion.name_with_symbols) if kind == "param" else name

    doc = ""
    if include_doc and not (name.startswith("__") and name.endswith("__")):
        try:
            raw_doc = completion.docstring(fast=True) or ""
            if raw_doc:
                doc = raw_doc.strip()
                if len(doc) > MAX_DOC_CHARS:
                    doc = doc[:MAX_DOC_CHARS].rstrip() + "..."
        except Exception:
            doc = ""

    return {
        "label": name,
        "kind": kind,
        "detail": detail,
        "documentation": doc,
        "insertText": insert_text,
        "sortText": f"{_sort_prefix(name)}{name.lower()}",
    }


def get_python_completions(
    code: str,
    line: int,
    column: int,
    max_items: int = MAX_COMPLETIONS,
) -> list[dict[str, str]]:
    """Return Python-aware autocomplete suggestions using Jedi.

    `line` is 1-based and `column` is 0-based (matching Jedi's API).
    """
    lines = code.splitlines() or [""]
    safe_line = max(1, min(int(line), len(lines)))
    line_text = lines[safe_line - 1]
    safe_column = max(0, min(int(column), len(line_text)))

    seq = _next_request_seq(COMPLETION_PATH)
    wait_start = time.perf_counter()
    try:
        with _JEDI_LOCK:
            lock_wait_ms = (time.perf_counter() - wait_start) * 1000.0
            if _is_stale_request(COMPLETION_PATH, seq):
                return []
            jedi_start = time.perf_counter()
            script = jedi.Script(code=code, environment=_JEDI_ENV)
            completions = script.complete(safe_line, safe_column)
            limited = completions[:max_items]
            include_doc = len(limited) <= MAX_DOC_ITEMS
            items = [_format_completion(c, include_doc=include_doc) for c in limited]
            _record_timing(lock_wait_ms, (time.perf_counter() - jedi_start) * 1000.0)
    except Exception:
        return []

    items.sort(key=lambda item: item["sortText"])
    return items


def _clamp_position(code: str, line: int, column: int) -> tuple[int, int]:
    lines = code.splitlines() or [""]
    safe_line = max(1, min(int(line), len(lines)))
    line_text = lines[safe_line - 1]
    safe_column = max(0, min(int(column), len(line_text)))
    return safe_line, safe_column


def get_python_signatures(code: str, line: int, column: int) -> dict[str, Any]:
    """Return Monaco-compatible SignatureHelp data using Jedi."""
    safe_line, safe_column = _clamp_position(code, line, column)
    seq = _next_request_seq(SIGNATURE_PATH)
    wait_start = time.perf_counter()
    try:
        with _JEDI_LOCK:
            lock_wait_ms = (time.perf_counter() - wait_start) * 1000.0
            if _is_stale_request(SIGNATURE_PATH, seq):
                return {"signatures": [], "activeSignature": 0, "activeParameter": 0}
            jedi_start = time.perf_counter()
            script = jedi.Script(code=code, environment=_JEDI_ENV)
            sigs = script.get_signatures(safe_line, safe_column)
            result_sigs: list[dict[str, Any]] = []
            active_param = 0
            for idx, sig in enumerate(sigs[:5]):
                label = str(sig.to_string())
                raw_doc = ""
                try:
                    raw_doc = (sig.docstring(raw=True) or "").strip()
                    if not raw_doc and sig.bracket_start:
                        b_line, b_col = sig.bracket_start
                        help_names = script.help(b_line, max(0, b_col - 1))
                        if help_names:
                            full_doc = (help_names[0].docstring(fast=True) or "").strip()
                            parts = full_doc.split("\n\n", 1)
                            raw_doc = parts[1].strip() if len(parts) == 2 else ""
                    if len(raw_doc) > MAX_DOC_CHARS:
                        raw_doc = raw_doc[:MAX_DOC_CHARS].rstrip() + "..."
                except Exception:
                    raw_doc = ""

                params = []
                for p in sig.params:
                    p_desc = str(p.description or p.name)
                    if p_desc.startswith("param "):
                        p_desc = p_desc[len("param ") :]
                    params.append({"label": p_desc})

                sig_active_param = int(sig.index) if sig.index is not None else 0
                if idx == 0:
                    active_param = sig_active_param

                result_sigs.append(
                    {
                        "label": label,
                        "documentation": raw_doc,
                        "parameters": params,
                        "activeParameter": sig_active_param,
                    }
                )
            _record_timing(lock_wait_ms, (time.perf_counter() - jedi_start) * 1000.0)
    except Exception:
        return {"signatures": [], "activeSignature": 0, "activeParameter": 0}

    return {
        "signatures": result_sigs,
        "activeSignature": 0,
        "activeParameter": active_param,
    }


def get_python_hover(code: str, line: int, column: int) -> dict[str, Any]:
    """Return Markdown hover info (signature + docstring) using Jedi."""
    safe_line, safe_column = _clamp_position(code, line, column)
    seq = _next_request_seq(HOVER_PATH)
    wait_start = time.perf_counter()
    try:
        with _JEDI_LOCK:
            lock_wait_ms = (time.perf_counter() - wait_start) * 1000.0
            if _is_stale_request(HOVER_PATH, seq):
                return {"contents": ""}
            jedi_start = time.perf_counter()
            script = jedi.Script(code=code, environment=_JEDI_ENV)
            names = script.help(safe_line, safe_column)
            blocks: list[str] = []
            for item in names[:2]:
                doc = ""
                try:
                    doc = (item.docstring(fast=True) or "").strip()
                except Exception:
                    doc = ""
                if not doc:
                    doc = str(item.description or item.name)
                if len(doc) > MAX_DOC_CHARS:
                    doc = doc[:MAX_DOC_CHARS].rstrip() + "..."
                parts = doc.split("\n\n", 1)
                if len(parts) == 2:
                    blocks.append(f"```python\n{parts[0].strip()}\n```\n\n{parts[1].strip()}")
                else:
                    blocks.append(f"```python\n{parts[0].strip()}\n```")
            _record_timing(lock_wait_ms, (time.perf_counter() - jedi_start) * 1000.0)
    except Exception:
        return {"contents": ""}

    return {"contents": "\n\n---\n\n".join(blocks)}


@dataclass(frozen=True)
class CompletionServer:
    host: str
    port: int
    token: str
    server: ThreadingHTTPServer
    thread: threading.Thread

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}{COMPLETION_PATH}"

    def shutdown(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _make_handler(secret_token: str) -> type[BaseHTTPRequestHandler]:
    class CompletionRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress per-keystroke HTTP access logs in the Streamlit console.
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                f"Content-Type, {TOKEN_HEADER}",
            )
            self.send_header("Access-Control-Max-Age", "600")

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(int(status))
                self._send_cors_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                # Client cancelled the in-flight request via AbortController (e.g. fast typing).
                return

        def do_OPTIONS(self) -> None:
            try:
                self.send_response(int(HTTPStatus.NO_CONTENT))
                self._send_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return

        def do_POST(self) -> None:
            if self.path not in (COMPLETION_PATH, SIGNATURE_PATH, HOVER_PATH):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            provided_token = self.headers.get(TOKEN_HEADER, "")
            if not provided_token or not hmac.compare_digest(provided_token, secret_token):
                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                    if 0 < content_length <= 65536:
                        self.rfile.read(content_length)
                except (ValueError, OSError):
                    pass
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid token"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
                data = json.loads(raw_body.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON payload"})
                return

            if not isinstance(data, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Payload must be an object"})
                return

            code = data.get("code", "")
            line = data.get("line", 1)
            column = data.get("column", 0)

            if not isinstance(code, str) or not isinstance(line, int) or not isinstance(column, int):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "'code' must be str, 'line' and 'column' must be int"},
                )
                return

            if self.path == COMPLETION_PATH:
                items = get_python_completions(code=code, line=line, column=column)
                self._send_json(HTTPStatus.OK, {"items": items})
            elif self.path == SIGNATURE_PATH:
                sig_data = get_python_signatures(code=code, line=line, column=column)
                self._send_json(HTTPStatus.OK, sig_data)
            elif self.path == HOVER_PATH:
                hover_data = get_python_hover(code=code, line=line, column=column)
                self._send_json(HTTPStatus.OK, hover_data)

    return CompletionRequestHandler


def start_completion_server() -> CompletionServer:
    """Start a local-only ThreadingHTTPServer for Jedi completions in a daemon thread."""
    host = "127.0.0.1"
    token = secrets.token_urlsafe(32)
    handler_cls = _make_handler(token)

    server = ThreadingHTTPServer((host, 0), handler_cls)
    server.daemon_threads = True
    port = int(server.server_address[1])

    thread = threading.Thread(
        target=server.serve_forever,
        name="jedi-completion-server",
        daemon=True,
    )
    thread.start()

    return CompletionServer(
        host=host,
        port=port,
        token=token,
        server=server,
        thread=thread,
    )
