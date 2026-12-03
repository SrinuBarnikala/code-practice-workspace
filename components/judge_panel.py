from __future__ import annotations

import html

import streamlit as st

from services.judge_service import (
    JUDGE_STATUS_ERROR,
    JUDGE_STATUS_FAILED,
    JUDGE_STATUS_PASSED,
    JUDGE_STATUS_TIMEOUT,
    JudgeExecutionResult,
    compute_code_hash,
    list_judge_executions,
)

_STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    JUDGE_STATUS_PASSED: ("Passed", "rgba(46,160,67,0.16)", "#2ea043"),
    JUDGE_STATUS_FAILED: ("Failed", "rgba(248,81,73,0.16)", "#f85149"),
    JUDGE_STATUS_ERROR: ("Error", "rgba(248,81,73,0.16)", "#f85149"),
    JUDGE_STATUS_TIMEOUT: ("Time Limit Exceeded", "rgba(210,153,34,0.18)", "#d29922"),
}


def _status_badge_html(status: str) -> str:
    label, bg, fg = _STATUS_STYLE.get(status, (status.title(), "rgba(128,128,128,0.16)", "#8b949e"))
    safe_label = html.escape(label)
    return (
        f'<span style="display:inline-block;padding:0.12rem 0.55rem;border-radius:999px;'
        f'font-size:0.78rem;font-weight:600;background-color:{bg};color:{fg};'
        f'border:1px solid {fg}55;vertical-align:middle;">{safe_label}</span>'
    )


def _render_single_result(result: JudgeExecutionResult, current_code_hash: str) -> None:
    st.markdown(
        f"**Submission Results** &nbsp; {_status_badge_html(result.overall_status)}",
        unsafe_allow_html=True,
    )

    if current_code_hash and result.code_hash and current_code_hash != result.code_hash:
        st.caption("Code has been edited since this submission — click **Submit / Run Tests** to re-evaluate.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Passed", f"{result.passed_count} / {result.total_cases}")
    m2.metric("Failed", result.failed_count)
    m3.metric("Status", _STATUS_STYLE.get(result.overall_status, (result.overall_status.title(), "", ""))[0])
    m4.metric("Total Time", f"{result.total_execution_time_ms} ms")

    if result.overall_status == JUDGE_STATUS_PASSED:
        st.success(f"All {result.total_cases} hidden test cases passed!")
    elif result.error_message:
        st.error(result.error_message)

    if result.case_results:
        with st.expander(
            f"Test Case Breakdown ({result.passed_count}/{result.total_cases} passed)",
            expanded=(result.failed_count > 0),
        ):
            for case in result.case_results:
                if case.passed:
                    st.markdown(
                        f"- **Case {case.case_index}** (`{case.category}`) — **Passed** · {case.execution_time_ms} ms"
                    )
                else:
                    reason = case.failure_category or "Failed"
                    detail = f": {case.error_message}" if case.error_message else ""
                    st.markdown(
                        f"- **Case {case.case_index}** (`{case.category}`) — **{reason}** · {case.execution_time_ms} ms{detail}"
                    )


def render_judge_panel(
    question_id: int,
    cell_id: int,
    current_code: str,
    *,
    history_limit: int = 5,
) -> JudgeExecutionResult | None:
    """Render the latest automated judge result and previous submission history for a submission cell.

    Displays only safe aggregated and per-case metadata; hidden inputs and expected outputs
    are never exposed.
    """
    history = list_judge_executions(question_id, cell_id, limit=history_limit)
    if not history:
        return None

    latest = history[0]
    current_hash = compute_code_hash(current_code)

    with st.container(border=True):
        _render_single_result(latest, current_hash)

        if len(history) > 1:
            with st.expander(f"Previous Submissions ({len(history) - 1})", expanded=False):
                for prev in history[1:]:
                    status_label = _STATUS_STYLE.get(
                        prev.overall_status, (prev.overall_status.title(), "", "")
                    )[0]
                    ts = prev.created_at or ""
                    st.caption(
                        f"{ts} · **{status_label}** · "
                        f"{prev.passed_count}/{prev.total_cases} passed · "
                        f"{prev.total_execution_time_ms} ms"
                    )

    return latest
