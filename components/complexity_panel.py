from __future__ import annotations

import html
import re

import streamlit as st

from services.complexity_analysis_service import (
    ComplexityAnalysisRecord,
    ComplexityValidationError,
    analyze_code_complexity,
    get_complexity_state,
    list_complexity_analyses,
)
from services.llm.base_provider import LLMError

_SUPERSCRIPT_MAP = str.maketrans("0123456789nk", "⁰¹²³⁴⁵⁶⁷⁸⁹ⁿᵏ")
_COMPLEXITY_START_RE = re.compile(
    r"(?:\\?(?:Theta|Omega)|[OΘΩoθω])\s*\(",
    re.IGNORECASE,
)
_EXPLICIT_STEP_RE = re.compile(r"^(?:\d+[\.\)]\s+|[-*•]\s+|Step\s+\d+\s*[:\-]\s+)", re.IGNORECASE)
_DERIVATION_CUE_RE = re.compile(
    r"^(?:detailed\s+mathematical\s+derivation|mathematical\s+derivation|derivation|recurrence(?:\s+relation)?|proof)\s*[:\-]",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9ΘΩ\(])")


def format_math_notation(text: str) -> str:
    """Convert common ASCII/LaTeX complexity expressions into clean Unicode math typography.

    Operates purely on plain text (no raw HTML emitted); safe to HTML-escape afterwards.
    """
    if not text:
        return ""

    out = text.strip()
    # Strip surrounding inline LaTeX delimiters if an LLM included them.
    if len(out) >= 2 and out.startswith("$") and out.endswith("$"):
        out = out[1:-1].strip()
    out = out.replace("\\left(", "(").replace("\\right)", ")")
    out = re.sub(r"\\?Theta\s*\(", "Θ(", out)
    out = re.sub(r"\\?Omega\s*\(", "Ω(", out)
    out = re.sub(r"\\cdot\b", "·", out)
    out = re.sub(r"\\times\b", "×", out)
    out = re.sub(r"\\log\b", "log", out)
    out = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", out)
    out = re.sub(r"\bsqrt\(([^()]+)\)", r"√(\1)", out)

    # Convert simple single-token exponents (e.g. N^2 -> N², 2^n -> 2ⁿ) while keeping
    # fractional/compound exponents like ^(3/2) intact and unambiguous.
    out = re.sub(
        r"\^([0-9]+|[nk])(?![A-Za-z0-9_/])",
        lambda m: m.group(1).translate(_SUPERSCRIPT_MAP),
        out,
    )
    out = re.sub(r"\s{2,}", " ", out)
    return out


def _extract_balanced_complexity(text: str, start_idx: int) -> int:
    """Given the start of an O(...)/Θ(...)/Ω(...) expression, return its exclusive end index."""
    open_paren = text.find("(", start_idx)
    if open_paren == -1:
        return start_idx
    depth = 0
    for i in range(open_paren, len(text)):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(text)


def split_complexity_expression(raw: str) -> tuple[str, str]:
    """Split a complexity string into (primary_notation, secondary_qualification).

    Never truncates or discards text. Handles nested parentheses like O((N log N)^(3/2))
    and trailing explanations cleanly.
    """
    cleaned = format_math_notation(raw or "")
    if not cleaned:
        return "", ""

    match = _COMPLEXITY_START_RE.search(cleaned)
    if not match:
        # No Big-O notation found; keep the full text readable without truncation.
        return cleaned, ""

    prefix = cleaned[: match.start()].strip(" :-—–,;")
    end_idx = _extract_balanced_complexity(cleaned, match.start())
    expr = cleaned[match.start() : end_idx].strip()
    # Normalize lowercase leading o( -> O( unless explicitly little-o? Standard Big-O is uppercase.
    if expr.startswith("o("):
        expr = "O" + expr[1:]

    suffix = cleaned[end_idx:].strip()
    # Clean leading punctuation/dashes from the secondary note.
    suffix = re.sub(r"^(?:[:\-—–,;]+|\band\b)\s*", "", suffix, flags=re.IGNORECASE).strip()

    note_parts = [p for p in (prefix, suffix) if p]
    secondary = " · ".join(note_parts)
    return expr, secondary


def format_reasoning_steps(explanation: str) -> tuple[list[str], list[str]]:
    """Structure reasoning into readable steps/paragraphs and optional derivation paragraphs.

    Preserves 100% of the original reasoning and mathematical details without truncation.
    Returns (main_steps, derivation_paragraphs).
    """
    raw = (explanation or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return [], []

    blocks = [b.strip() for b in re.split(r"\n\s*\n+", raw) if b.strip()]
    main_blocks: list[str] = []
    derivation_blocks: list[str] = []

    for block in blocks:
        if _DERIVATION_CUE_RE.match(block):
            derivation_blocks.append(format_math_notation(block))
        else:
            main_blocks.append(block)

    main_steps: list[str] = []
    for block in main_blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if len(lines) > 1 and all(_EXPLICIT_STEP_RE.match(ln) for ln in lines):
            for ln in lines:
                stripped_item = _EXPLICIT_STEP_RE.sub("", ln).strip()
                if stripped_item:
                    main_steps.append(format_math_notation(stripped_item))
        elif len(main_blocks) == 1 and len(lines) == 1 and len(block) > 120:
            # Single dense paragraph: split cleanly at sentence boundaries for readability.
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(block) if s.strip()]
            if len(sentences) >= 2:
                for sent in sentences:
                    main_steps.append(format_math_notation(sent))
            else:
                main_steps.append(format_math_notation(block))
        else:
            joined = " ".join(lines)
            if _EXPLICIT_STEP_RE.match(joined):
                joined = _EXPLICIT_STEP_RE.sub("", joined).strip()
            main_steps.append(format_math_notation(joined))

    return main_steps, derivation_blocks


def _render_summary_cards(cards: list[tuple[str, str]]) -> None:
    """Render responsive, non-truncating complexity summary cards with strict HTML escaping."""
    card_html_parts: list[str] = []
    for label, raw_value in cards:
        expr, note = split_complexity_expression(raw_value)
        safe_label = html.escape(label)
        safe_expr = html.escape(expr or raw_value)
        note_html = (
            f'<div class="cx-card-note">{html.escape(note)}</div>'
            if note
            else ""
        )
        card_html_parts.append(
            f'<div class="cx-card">'
            f'<div class="cx-card-label">{safe_label}</div>'
            f'<div class="cx-card-expr">{safe_expr}</div>'
            f"{note_html}"
            f"</div>"
        )

    grid_html = f"""
    <style>
    .cx-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        gap: 0.7rem;
        margin: 0.5rem 0 0.75rem 0;
    }}
    .cx-card {{
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(139, 148, 158, 0.25);
        border-radius: 8px;
        padding: 0.75rem 0.9rem;
        min-width: 0;
    }}
    .cx-card-label {{
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        color: #8b949e;
        margin-bottom: 0.35rem;
    }}
    .cx-card-expr {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 1.12rem;
        font-weight: 600;
        line-height: 1.35;
        color: #e6edf3;
        white-space: normal;
        overflow-wrap: break-word;
        word-break: normal;
    }}
    .cx-card-note {{
        font-size: 0.78rem;
        line-height: 1.4;
        color: #9da7b3;
        margin-top: 0.3rem;
        white-space: normal;
        overflow-wrap: break-word;
    }}
    .cx-cases-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.85rem;
        margin: 0.1rem 0 0.7rem 0;
        font-size: 0.82rem;
        color: #9da7b3;
    }}
    .cx-case-pill {{
        white-space: nowrap;
    }}
    .cx-case-pill code {{
        color: #e6edf3;
        background: rgba(110, 118, 129, 0.2);
        padding: 0.1rem 0.35rem;
        border-radius: 4px;
        font-size: 0.82rem;
    }}
    </style>
    <div class="cx-grid">{''.join(card_html_parts)}</div>
    """
    st.markdown(grid_html, unsafe_allow_html=True)


def _render_cases_breakdown(record: ComplexityAnalysisRecord) -> None:
    """Render Best / Average / Worst case notation cleanly without awkward line breaks."""
    case_items: list[tuple[str, str]] = []
    for label, raw in (
        ("Best", record.time_best),
        ("Average", record.time_average),
        ("Worst", record.time_worst),
    ):
        if raw and raw.strip():
            expr, _ = split_complexity_expression(raw)
            case_items.append((label, expr or format_math_notation(raw)))

    if len(case_items) < 2:
        return

    pills = "".join(
        f'<span class="cx-case-pill"><strong>{html.escape(lbl)}:</strong> '
        f"<code>{html.escape(val)}</code></span>"
        for lbl, val in case_items
    )
    st.markdown(f'<div class="cx-cases-row">{pills}</div>', unsafe_allow_html=True)


def _render_analysis_details(
    record: ComplexityAnalysisRecord,
    *,
    question_id: int,
    cell_id: int,
    current_code: str,
) -> None:
    header_col, refresh_col = st.columns([7.8, 2.2], vertical_alignment="center")
    with header_col:
        st.markdown("**Complexity Analysis** · *AI-assisted static estimate*")
        st.caption(f"Provider: `{record.provider}` · Model: `{record.model}` · Cached for current code")
    with refresh_col:
        if st.button(
            "Analyze Again",
            key=f"force_complexity_cell_{cell_id}",
            use_container_width=True,
            help="Run a fresh complexity analysis using the active LLM (preserves prior history).",
        ):
            try:
                with st.spinner("Running fresh complexity analysis..."):
                    analyze_code_complexity(
                        question_id=question_id,
                        cell_id=cell_id,
                        code=current_code,
                        force_refresh=True,
                    )
                st.rerun(scope="fragment")
            except (LLMError, ComplexityValidationError, ValueError) as exc:
                st.error(str(exc))

    # Responsive, non-truncating complexity summary cards
    cards: list[tuple[str, str]] = [
        ("Time Complexity", record.time_complexity),
        ("Auxiliary Space", record.auxiliary_space),
    ]
    if record.output_space.strip():
        cards.append(("Output Space", record.output_space))
    if record.total_space.strip():
        cards.append(("Total Space", record.total_space))

    _render_summary_cards(cards)
    _render_cases_breakdown(record)

    # Step-by-Step Reasoning (cleanly separated numbered steps/paragraphs; full content preserved)
    main_steps, derivation_blocks = format_reasoning_steps(record.explanation)
    if main_steps:
        st.markdown("**Step-by-Step Reasoning**")
        if len(main_steps) == 1:
            st.markdown(main_steps[0])
        else:
            st.markdown("\n\n".join(f"{idx}. {step}" for idx, step in enumerate(main_steps, start=1)))

    # Secondary sections: collapsed by default so primary view stays focused and scannable
    if record.key_code_sections:
        with st.expander(f"Key Code Sections ({len(record.key_code_sections)})", expanded=False):
            st.markdown(
                "\n".join(f"- {format_math_notation(item)}" for item in record.key_code_sections)
            )

    if derivation_blocks:
        with st.expander("Detailed Mathematical Derivation", expanded=False):
            st.markdown("\n\n".join(derivation_blocks))

    if record.assumptions:
        with st.expander(f"Assumptions & Caveats ({len(record.assumptions)})", expanded=False):
            st.markdown(
                "\n".join(f"- {format_math_notation(item)}" for item in record.assumptions)
            )

    st.caption(
        "Note: This is an AI-assisted static complexity estimate based on your code as written, "
        "not a formal mathematical proof."
    )


def render_complexity_panel(
    question_id: int,
    cell_id: int,
    current_code: str,
    *,
    history_limit: int = 5,
) -> ComplexityAnalysisRecord | None:
    """Render the current cached complexity analysis or stale notice (never triggers LLM automatically)."""
    state = get_complexity_state(question_id, cell_id, current_code)

    if state.current is None and not state.is_stale:
        return None

    with st.container(border=True):
        if state.is_stale:
            st.warning(f"**Complexity Analysis Outdated:** {state.stale_reason}")
        elif state.current is not None:
            _render_analysis_details(
                state.current,
                question_id=question_id,
                cell_id=cell_id,
                current_code=current_code,
            )

        history = list_complexity_analyses(question_id, cell_id, limit=history_limit)
        prior = [
            h
            for h in history
            if state.current is None or h.id != state.current.id
        ]
        if prior:
            with st.expander(f"Previous Complexity Analyses ({len(prior)})", expanded=False):
                for item in prior:
                    ts = item.created_at or ""
                    t_expr, _ = split_complexity_expression(item.time_complexity)
                    s_expr, _ = split_complexity_expression(item.auxiliary_space)
                    st.caption(
                        f"{ts} · Time: **{t_expr or item.time_complexity}** · "
                        f"Aux Space: **{s_expr or item.auxiliary_space}** · "
                        f"`{item.provider}` / `{item.model}`"
                    )

    return state.current
