from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"


@dataclass(frozen=True)
class TemplateInfo:
    key: str
    label: str
    filename: str
    description: str


PROMPT_TEMPLATES: tuple[TemplateInfo, ...] = (
    TemplateInfo(
        key="debug",
        label="Debug",
        filename="debug.txt",
        description="Identify, understand, and fix errors in your code.",
    ),
    TemplateInfo(
        key="optimize",
        label="Optimize",
        filename="optimize.txt",
        description="Improve time/space complexity and code quality.",
    ),
    TemplateInfo(
        key="understand",
        label="Understand",
        filename="understand.txt",
        description="Walk through the solution and Python concepts step by step.",
    ),
)

TEMPLATES_BY_KEY: dict[str, TemplateInfo] = {t.key: t for t in PROMPT_TEMPLATES}


@dataclass(frozen=True)
class PromptContext:
    question_title: str
    question_description: str = ""
    remarks: str = ""
    cell_title: str = ""
    code: str = ""
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    last_run_at: str | None = None
    additional_instructions: str = ""


def load_template(template_key: str, templates_dir: Path | None = None) -> str:
    """Load a predefined system prompt template from the local templates directory."""
    normalized = template_key.strip().lower()
    if normalized not in TEMPLATES_BY_KEY:
        valid = ", ".join(TEMPLATES_BY_KEY.keys())
        raise ValueError(f"Unknown prompt template '{template_key}'. Expected one of: {valid}.")

    base_dir = templates_dir if templates_dir is not None else TEMPLATES_DIR
    template_path = base_dir / TEMPLATES_BY_KEY[normalized].filename
    if not template_path.is_file():
        raise FileNotFoundError(f"Prompt template file not found: {template_path}")

    return template_path.read_text(encoding="utf-8").strip()


def _is_not_executed(
    stdout: str,
    stderr: str,
    exit_code: int | None,
    last_run_at: str | None,
) -> bool:
    return (
        last_run_at is None
        and exit_code is None
        and not stdout
        and not stderr
    )


def _is_execution_error(stderr: str, exit_code: int | None) -> bool:
    return bool(stderr.strip()) or (exit_code is not None and exit_code != 0)


def get_execution_status_label(
    stdout: str = "",
    stderr: str = "",
    exit_code: int | None = None,
    last_run_at: str | None = None,
) -> str:
    """Return a concise status label for the selected code cell's latest execution."""
    if _is_not_executed(stdout, stderr, exit_code, last_run_at):
        return "Not executed yet"
    if _is_execution_error(stderr, exit_code):
        return "Execution error"
    if stdout:
        return "Executed successfully"
    return "Executed (no output)"


def format_execution_context(
    stdout: str = "",
    stderr: str = "",
    exit_code: int | None = None,
    last_run_at: str | None = None,
) -> str:
    """Format the latest execution state of a single code cell."""
    if _is_not_executed(stdout, stderr, exit_code, last_run_at):
        return "No execution result is available. Please analyze the code based on its contents."

    if _is_execution_error(stderr, exit_code):
        parts: list[str] = []
        if exit_code is not None:
            parts.append(f"Status: Execution failed (exit code {exit_code}).")
        else:
            parts.append("Status: Execution failed.")

        if stdout:
            parts.append(f"Standard Output (before error):\n```text\n{stdout.rstrip()}\n```")

        error_text = stderr.rstrip() if stderr.strip() else f"Process exited with non-zero status ({exit_code})."
        parts.append(f"Error / Traceback:\n```text\n{error_text}\n```")
        return "\n\n".join(parts)

    if stdout:
        status_line = (
            f"Status: Executed successfully (exit code {exit_code})."
            if exit_code is not None
            else "Status: Executed successfully."
        )
        return f"{status_line}\n\nStandard Output:\n```text\n{stdout.rstrip()}\n```"

    status_line = (
        f"Status: Executed successfully (exit code {exit_code})."
        if exit_code is not None
        else "Status: Executed successfully."
    )
    return f"{status_line}\nThe code executed successfully and produced no standard output."


def build_prompt_context_from_records(
    question: dict[str, Any],
    cell: dict[str, Any],
    current_code: str,
    additional_instructions: str = "",
) -> PromptContext:
    """Build an isolated PromptContext for a single code cell.

    Always uses `current_code` (the latest Monaco editor value) rather than
    potentially stale persisted code in `cell["code"]`.
    """
    remarks = str(question.get("remarks") or question.get("notes") or "")
    return PromptContext(
        question_title=str(question.get("title") or ""),
        question_description=str(question.get("description") or ""),
        remarks=remarks,
        cell_title=str(cell.get("title") or ""),
        code=current_code,
        stdout=str(cell.get("stdout") or ""),
        stderr=str(cell.get("stderr") or ""),
        exit_code=cell.get("exit_code"),
        last_run_at=cell.get("last_run_at"),
        additional_instructions=additional_instructions,
    )


def build_prompt(
    template_key: str,
    context: PromptContext,
    templates_dir: Path | None = None,
) -> str:
    """Assemble the complete contextual AI prompt from a template and cell context."""
    system_prompt = load_template(template_key, templates_dir=templates_dir)
    sections: list[str] = []

    # Section 1: System Instructions
    sections.append(f"## System Instructions\n\n{system_prompt}")

    # Section 2: Question Context
    q_lines = [f"Title: {context.question_title.strip() or 'Untitled Question'}"]
    if context.question_description.strip():
        q_lines.append(f"Description:\n{context.question_description.strip()}")
    sections.append("## Question Context\n\n" + "\n\n".join(q_lines))

    # Section 3: User's Personal Remarks (omitted if empty)
    if context.remarks.strip():
        sections.append(f"## User's Personal Remarks\n\n{context.remarks.strip()}")

    # Section 4: User's Code
    if context.code.strip():
        code_block = f"```python\n{context.code.rstrip()}\n```"
    else:
        code_block = "(No code written in this cell yet.)"
    sections.append(f"## User's Code\n\n{code_block}")

    # Section 5: Execution Context
    exec_text = format_execution_context(
        stdout=context.stdout,
        stderr=context.stderr,
        exit_code=context.exit_code,
        last_run_at=context.last_run_at,
    )
    sections.append(f"## Execution Context\n\n{exec_text}")

    # Section 6: Additional Instructions (optional)
    if context.additional_instructions.strip():
        sections.append(
            f"## Additional Instructions\n\n{context.additional_instructions.strip()}"
        )

    return "\n\n".join(sections)
