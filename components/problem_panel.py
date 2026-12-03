from __future__ import annotations

import html
from typing import Any

import streamlit as st

from services.problem_generation_service import (
    EXECUTION_FORMAT_AMBIGUOUS,
    EXECUTION_FORMAT_FUNCTION,
    EXECUTION_FORMAT_STDIN_STDOUT,
    is_generation_in_flight,
    start_problem_generation_async,
)
from services.test_case_service import (
    STATUS_FAILED,
    STATUS_GENERATED,
    STATUS_GENERATING,
    STATUS_NOT_GENERATED,
    VisibleProblemDetails,
    get_generation_status,
    get_visible_problem_details,
)

_POLL_INTERVAL_SECONDS = 0.5
_CONFIRM_REGEN_KEY = "confirm_regenerate_problem"

_STATUS_BADGE_META: dict[str, tuple[str, str, str]] = {
    STATUS_NOT_GENERATED: ("Not Generated", "rgba(128,128,128,0.16)", "#8b949e"),
    STATUS_GENERATING: ("Generating...", "rgba(56,139,253,0.16)", "#388bfd"),
    STATUS_GENERATED: ("Generated", "rgba(46,160,67,0.16)", "#2ea043"),
    STATUS_FAILED: ("Failed", "rgba(248,81,73,0.16)", "#f85149"),
}


def format_entry_point_display(details: VisibleProblemDetails) -> str:
    """Format execution format and entry-point info cleanly for user display."""
    if details.execution_format == EXECUTION_FORMAT_FUNCTION:
        fn_name = str(details.entry_point.get("function_name") or "").strip()
        params = details.entry_point.get("parameters")
        param_str = ", ".join(str(p) for p in params) if isinstance(params, list) else ""
        if fn_name:
            return f"Function · `def {fn_name}({param_str})`"
        return "Function"
    if details.execution_format == EXECUTION_FORMAT_STDIN_STDOUT:
        return "Standard Input / Output (`stdin` → `stdout`)"
    if details.execution_format == EXECUTION_FORMAT_AMBIGUOUS:
        return "Needs Review (Ambiguous execution format)"
    return details.execution_format


def _render_status_badge(status: str) -> str:
    label, bg, fg = _STATUS_BADGE_META.get(
        status, (status, "rgba(128,128,128,0.16)", "#8b949e")
    )
    safe_label = html.escape(label)
    return (
        f'<span style="display:inline-block;padding:0.12rem 0.55rem;border-radius:999px;'
        f'font-size:0.75rem;font-weight:600;background-color:{bg};color:{fg};'
        f'border:1px solid {fg}55;vertical-align:middle;">{safe_label}</span>'
    )


def _render_original_description(original_description: str, *, collapsible: bool) -> None:
    clean = (original_description or "").strip()
    if collapsible:
        if clean:
            with st.expander("Original Imported Description", expanded=False):
                st.markdown(clean)
    else:
        if clean:
            st.markdown(clean)
        else:
            st.caption("No description added yet. Click **Edit** to add problem details.")


@st.fragment(run_every=_POLL_INTERVAL_SECONDS)
def _render_generation_monitor(question_id: int) -> None:
    """Poll background problem generation without disturbing Monaco editors below."""
    in_flight = is_generation_in_flight(question_id)
    status, _ = get_generation_status(question_id)

    if not in_flight and status != STATUS_GENERATING:
        st.rerun(scope="app")
        return

    st.info("Generating structured problem details and hidden test cases...")


def _render_generated_details(
    question: dict[str, Any],
    details: VisibleProblemDetails,
) -> None:
    qid = int(question["id"])
    badge_html = _render_status_badge(STATUS_GENERATED)

    meta_parts = [f"Hidden test cases: **{details.hidden_test_case_count}**"]
    if details.provider and details.model:
        meta_parts.append(f"`{details.provider}` · `{details.model}`")
    meta_text = " · ".join(meta_parts)

    status_col, regen_col = st.columns([8.2, 1.8], vertical_alignment="center")
    with status_col:
        st.markdown(f"{badge_html} &nbsp; {meta_text}", unsafe_allow_html=True)
    with regen_col:
        if st.button(
            "Regenerate",
            key=f"toggle_regen_problem_{qid}",
            use_container_width=True,
        ):
            st.session_state[_CONFIRM_REGEN_KEY] = (
                None if st.session_state.get(_CONFIRM_REGEN_KEY) == qid else qid
            )
            st.rerun()

    if st.session_state.get(_CONFIRM_REGEN_KEY) == qid:
        with st.container(border=True):
            st.warning(
                "Regenerate problem details and replace existing hidden test cases for this question?"
            )
            c1, c2, _ = st.columns([1.8, 1.4, 6.8])
            with c1:
                if st.button(
                    "Confirm Regenerate",
                    key=f"confirm_regen_problem_{qid}",
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state[_CONFIRM_REGEN_KEY] = None
                    start_problem_generation_async(qid, force_regenerate=True)
                    st.rerun()
            with c2:
                if st.button(
                    "Cancel",
                    key=f"cancel_regen_problem_{qid}",
                    use_container_width=True,
                ):
                    st.session_state[_CONFIRM_REGEN_KEY] = None
                    st.rerun()

    if details.needs_review:
        reason = details.review_reason or "This problem was flagged for manual review."
        st.warning(f"**Needs Review:** {reason}")

    # Generated Problem Title (if distinct from imported title) & Description
    orig_title = str(question.get("title") or "").strip()
    if details.title and details.title.strip().lower() != orig_title.lower():
        st.markdown(f"**Problem:** {details.title}")

    if details.description:
        st.markdown(details.description)

    # Execution Format & Entry Point
    st.markdown(f"**Execution Format:** {format_entry_point_display(details)}")

    # Input & Output Format
    fmt_col1, fmt_col2 = st.columns(2)
    with fmt_col1:
        if details.input_format:
            st.markdown("**Input Format**")
            st.markdown(details.input_format)
    with fmt_col2:
        if details.output_format:
            st.markdown("**Output Format**")
            st.markdown(details.output_format)

    # Examples
    if details.examples:
        st.markdown("**Examples**")
        for idx, ex in enumerate(details.examples, start=1):
            with st.container(border=True):
                st.markdown(f"**Example {idx}**")
                st.code(f"Input:  {ex.get('input', '')}\nOutput: {ex.get('output', '')}", language="text")
                explanation = str(ex.get("explanation") or "").strip()
                if explanation:
                    st.caption(f"Explanation: {explanation}")

    # Constraints
    if details.constraints:
        st.markdown("**Constraints**")
        st.markdown("\n".join(f"- {c}" for c in details.constraints))

    # Always preserve and keep the original imported description accessible.
    _render_original_description(str(question.get("description") or ""), collapsible=True)


def render_problem_panel(
    question: dict[str, Any],
    *,
    auto_trigger: bool = True,
) -> VisibleProblemDetails | None:
    """Render structured AI problem details and manage on-demand generation for a question.

    Never exposes hidden test inputs or expected outputs.
    """
    qid = int(question["id"])
    details = get_visible_problem_details(qid)
    status = details.generation_status if details is not None else STATUS_NOT_GENERATED
    in_flight = is_generation_in_flight(qid)

    # Trigger exactly once on first open when status is NOT_GENERATED.
    if status == STATUS_NOT_GENERATED and not in_flight and auto_trigger:
        started = start_problem_generation_async(qid)
        if started:
            in_flight = True
            status = STATUS_GENERATING

    # Recover stale GENERATING DB state if no thread is actually running in this process.
    if status == STATUS_GENERATING and not in_flight:
        # start_problem_generation_async with default flags converts stale GENERATING -> FAILED cleanly.
        start_problem_generation_async(qid)
        details = get_visible_problem_details(qid)
        status = details.generation_status if details is not None else STATUS_FAILED

    if in_flight or status == STATUS_GENERATING:
        st.markdown(_render_status_badge(STATUS_GENERATING), unsafe_allow_html=True)
        _render_generation_monitor(qid)
        _render_original_description(str(question.get("description") or ""), collapsible=False)
        return details

    if status == STATUS_GENERATED and details is not None:
        _render_generated_details(question, details)
        return details

    if status == STATUS_FAILED:
        error_msg = (
            details.generation_error
            if details is not None and details.generation_error
            else "Problem generation failed."
        )
        badge_col, retry_col = st.columns([8.0, 2.0], vertical_alignment="center")
        with badge_col:
            st.markdown(_render_status_badge(STATUS_FAILED), unsafe_allow_html=True)
        with retry_col:
            if st.button(
                "Retry Generation",
                key=f"retry_gen_problem_{qid}",
                type="primary",
                use_container_width=True,
            ):
                start_problem_generation_async(qid, retry_failed=True)
                st.rerun()
        st.error(error_msg)
        _render_original_description(str(question.get("description") or ""), collapsible=False)
        return details

    # NOT_GENERATED (e.g. if auto_trigger=False)
    badge_col, gen_col = st.columns([8.0, 2.0], vertical_alignment="center")
    with badge_col:
        st.markdown(_render_status_badge(STATUS_NOT_GENERATED), unsafe_allow_html=True)
    with gen_col:
        if st.button(
            "Generate Details",
            key=f"manual_gen_problem_{qid}",
            type="primary",
            use_container_width=True,
        ):
            start_problem_generation_async(qid)
            st.rerun()
    _render_original_description(str(question.get("description") or ""), collapsible=False)
    return details
