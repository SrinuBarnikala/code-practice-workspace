from __future__ import annotations

import atexit
import html

import streamlit as st

from components.code_editor import cleanup_unmounted_editor_state, render_code_editor
from components.complexity_panel import render_complexity_panel
from components.import_workspace import render_import_workspace
from components.judge_panel import render_judge_panel
from components.llm_settings import render_llm_settings_sidebar
from components.problem_panel import render_problem_panel
from components.prompt_dialog import open_prompt_dialog, prepare_prompt_dialog_state
from database.db import init_db
from services import question_service as qs
from services.complexity_analysis_service import (
    ComplexityValidationError,
    analyze_code_complexity,
)
from services.judge_service import JudgeEligibilityError, evaluate_submission
from services.llm.base_provider import LLMError
from services.test_case_service import (
    STATUS_GENERATED,
    clear_submission_cell,
    get_submission_cell_id,
    get_visible_problem_details,
    set_submission_cell,
)
from services.execution_service import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_TIMEOUT_SECONDS,
    EXIT_CODE_STOPPED,
    EXIT_CODE_TIMEOUT,
    MAX_TIMEOUT_SECONDS,
    MIN_TIMEOUT_SECONDS,
    STATUS_ERROR,
    STATUS_OUTPUT_LIMITED,
    STATUS_RUNNING,
    STATUS_STOPPED,
    STATUS_SUCCESS,
    STATUS_TIMEOUT,
    ExecutionHandle,
    ExecutionManager,
    ExecutionResult,
)

_FAST_EXECUTION_WAIT_SECONDS = 0.15
_POLL_INTERVAL_SECONDS = 0.25

_STATUS_LABELS: dict[str, str] = {
    STATUS_RUNNING: "Running",
    STATUS_SUCCESS: "Success",
    STATUS_ERROR: "Error",
    STATUS_TIMEOUT: "Timed out",
    STATUS_STOPPED: "Stopped",
    STATUS_OUTPUT_LIMITED: "Output limited",
}


def _inject_minimal_styles(is_focused: bool = False) -> None:
    focus_css = (
        """
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="collapsedControl"] {
            display: none !important;
        }
        .block-container {
            padding-top: 3.5rem;
            padding-bottom: 1.5rem;
            max-width: 1180px;
        }
        """
        if is_focused
        else """
        .block-container {
            padding-top: 4rem;
            padding-bottom: 2.5rem;
            max-width: 1100px;
        }
        """
    )
    st.markdown(
        f"""
        <style>
        {focus_css}
        iframe {{
            display: block;
        }}
        [data-testid="stSidebar"] .block-container {{
            padding-top: 1.5rem;
        }}
        .active-cell-badge {{
            display: inline-block;
            padding: 0.1rem 0.5rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: rgba(46, 160, 67, 0.16);
            color: #2ea043;
            border: 1px solid rgba(46, 160, 67, 0.35);
            margin-left: 0.5rem;
            vertical-align: middle;
        }}
        .submission-cell-badge {{
            display: inline-block;
            padding: 0.1rem 0.5rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: rgba(137, 87, 229, 0.18);
            color: #a371f7;
            border: 1px solid rgba(163, 113, 247, 0.45);
            margin-left: 0.45rem;
            vertical-align: middle;
        }}
        .group-pill {{
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 500;
            background-color: rgba(128, 128, 128, 0.15);
            margin-bottom: 0.35rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def _ensure_db_initialized() -> bool:
    """Initialize SQLite schema and WAL mode once per Streamlit process."""
    init_db()
    return True


@st.cache_resource
def _get_execution_manager() -> ExecutionManager:
    """Create a single process-wide ExecutionManager for non-blocking cell runs."""
    manager = ExecutionManager()
    atexit.register(manager.stop_all)
    return manager


def _get_configured_timeout_seconds() -> float:
    if "execution_timeout_seconds" not in st.session_state:
        saved = qs.get_execution_timeout_seconds(default=DEFAULT_TIMEOUT_SECONDS)
        clamped = min(MAX_TIMEOUT_SECONDS, max(MIN_TIMEOUT_SECONDS, float(saved)))
        st.session_state["execution_timeout_seconds"] = clamped
    return float(st.session_state["execution_timeout_seconds"])


def _persist_execution_if_needed(cell_id: int, handle: ExecutionHandle | None) -> bool:
    """Persist a completed execution result to SQLite at most once."""
    if handle is None or handle.is_running:
        return False
    if not handle.mark_persisted():
        return False
    result = handle.snapshot()
    qs.save_cell_execution(
        cell_id=cell_id,
        stdout=result.stdout,
        stderr=result.stderr,
        exit_code=result.exit_code if result.exit_code is not None else 1,
        execution_time_ms=result.execution_time_ms,
    )
    return True


def _select_question(question_id: int | None) -> None:
    st.session_state["selected_question_id"] = question_id
    st.session_state["editing_question"] = False
    st.session_state["confirm_delete_question"] = False
    st.session_state["confirm_regenerate_problem"] = None
    st.session_state["maximized_cell_id"] = None
    st.session_state["show_import_workspace"] = False
    qs.set_last_question_id(question_id)


def _select_cell(cell_id: int | None) -> None:
    if st.session_state.get("selected_cell_id") == cell_id:
        return
    st.session_state["selected_cell_id"] = cell_id
    qs.set_last_cell_id(cell_id)


def _restore_workspace_state() -> tuple[int | None, int | None]:
    """Restore last opened question and last selected cell from SQLite."""
    if "selected_question_id" not in st.session_state:
        last_q = qs.get_last_question_id()
        if last_q is None:
            all_questions = qs.list_questions()
            if all_questions:
                last_q = all_questions[0]["id"]
                qs.set_last_question_id(last_q)
        st.session_state["selected_question_id"] = last_q

    if "selected_cell_id" not in st.session_state:
        st.session_state["selected_cell_id"] = qs.get_last_cell_id()

    # Verify the currently selected question still exists in SQLite.
    selected_q = st.session_state.get("selected_question_id")
    if selected_q is not None and qs.get_question(selected_q) is None:
        remaining = qs.list_questions()
        selected_q = remaining[0]["id"] if remaining else None
        _select_question(selected_q)

    return selected_q, st.session_state.get("selected_cell_id")


def _set_sidebar_group_page(group_id: int, target_page: int) -> None:
    st.session_state[f"sidebar_group_page_{group_id}"] = max(1, int(target_page))


def _on_sidebar_page_size_change(group_id: int, widget_key: str) -> None:
    st.session_state[f"sidebar_group_page_size_{group_id}"] = st.session_state[widget_key]
    st.session_state[f"sidebar_group_page_{group_id}"] = 1


def _render_sidebar(
    groups: list[dict],
    selected_question_id: int | None,
    questions_by_group: dict[int, list[dict]],
) -> None:
    with st.sidebar:
        st.title("Python Practice")
        st.caption("Local SQLite workspace")

        # --- Add Group ---
        with st.expander("Add Group", expanded=False):
            with st.form("add_group_form", clear_on_submit=True):
                group_title = st.text_input(
                    "Group title",
                    placeholder="e.g. Basic Python, Strings, Lists",
                )
                submitted = st.form_submit_button("Create Group", use_container_width=True)
                if submitted:
                    try:
                        qs.create_group(group_title)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

        # --- Add Question ---
        with st.expander("Add Question", expanded=False):
            if not groups:
                st.caption("Create a group first to add questions.")
            else:
                group_options = {g["id"]: g["title"] for g in groups}
                with st.form("add_question_form", clear_on_submit=True):
                    target_group_id = st.selectbox(
                        "Group",
                        options=list(group_options.keys()),
                        format_func=lambda gid: group_options[gid],
                    )
                    q_title = st.text_input(
                        "Question title",
                        placeholder="e.g. Reverse a String",
                    )
                    q_desc = st.text_area(
                        "Description",
                        placeholder="Write the problem statement, examples, or constraints...",
                        height=110,
                    )
                    submitted = st.form_submit_button("Create Question", use_container_width=True)
                    if submitted:
                        try:
                            new_q_id = qs.create_question(target_group_id, q_title, q_desc)
                            new_cells = qs.list_cells(new_q_id)
                            _select_question(new_q_id)
                            if new_cells:
                                _select_cell(new_cells[0]["id"])
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

        # --- Import Questions ---
        is_importing = bool(st.session_state.get("show_import_workspace", False))
        if st.button(
            "Import Questions",
            key="open_import_workspace",
            type="primary" if is_importing else "secondary",
            use_container_width=True,
        ):
            st.session_state["show_import_workspace"] = True
            st.session_state["maximized_cell_id"] = None
            st.rerun()

        # --- Execution Settings ---
        with st.expander("Execution Settings", expanded=False):
            current_timeout = int(round(_get_configured_timeout_seconds()))
            new_timeout = st.number_input(
                "Timeout (seconds)",
                min_value=int(MIN_TIMEOUT_SECONDS),
                max_value=int(MAX_TIMEOUT_SECONDS),
                value=current_timeout,
                step=1,
                key="execution_timeout_input",
                help="Maximum time a code cell can run before being terminated.",
            )
            if float(new_timeout) != float(st.session_state.get("execution_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)):
                st.session_state["execution_timeout_seconds"] = float(new_timeout)
                qs.set_execution_timeout_seconds(float(new_timeout))
            st.caption(f"Output limit: {DEFAULT_MAX_OUTPUT_BYTES // (1024 * 1024)} MB per run")

        # --- LLM Settings ---
        render_llm_settings_sidebar()

        st.divider()
        st.subheader("Question Groups")

        if not groups:
            st.caption("No groups yet. Use **Add Group** above to get started.")
            return

        active_group_id = None
        if selected_question_id is not None:
            for gid, group_qs in questions_by_group.items():
                if any(q["id"] == selected_question_id for q in group_qs):
                    active_group_id = gid
                    break

        for group in groups:
            gid = int(group["id"])
            questions = questions_by_group.get(gid, [])
            is_expanded = gid == active_group_id or len(groups) == 1
            label = f"{group['title']} ({len(questions)})"

            with st.expander(label, expanded=is_expanded):
                if not questions:
                    st.caption("No questions in this group.")
                else:
                    page_key = f"sidebar_group_page_{gid}"
                    size_key = f"sidebar_group_page_size_{gid}"
                    size_widget_key = f"sidebar_group_size_select_{gid}"

                    current_page = int(st.session_state.get(page_key, 1))
                    current_size = st.session_state.get(size_key, qs.SIDEBAR_DEFAULT_PAGE_SIZE)
                    if current_size not in qs.SIDEBAR_PAGE_SIZE_OPTIONS:
                        current_size = qs.SIDEBAR_DEFAULT_PAGE_SIZE

                    numbered_items, page_meta = qs.paginate_group_questions(
                        questions,
                        page=current_page,
                        page_size=current_size,
                    )
                    st.session_state[page_key] = page_meta.page
                    st.session_state[size_key] = page_meta.page_size

                    range_caption = (
                        f"Showing {page_meta.start_display}–{page_meta.end_display} "
                        f"of {page_meta.total_items} questions"
                    )
                    if page_meta.total_pages > 1:
                        range_caption += f" · Page {page_meta.page}/{page_meta.total_pages}"
                    st.caption(range_caption)

                    for display_num, question in numbered_items:
                        is_selected = question["id"] == selected_question_id
                        btn_type = "primary" if is_selected else "secondary"
                        btn_label = qs.format_numbered_question_title(
                            display_num, question["title"]
                        )
                        if st.button(
                            btn_label,
                            key=f"nav_question_{question['id']}",
                            type=btn_type,
                            use_container_width=True,
                        ):
                            if not is_selected:
                                _select_question(question["id"])
                                q_cells = qs.list_cells(question["id"])
                                _select_cell(q_cells[0]["id"] if q_cells else None)
                                st.rerun()

                    # Compact per-group pagination controls (independent per group_id).
                    size_idx = qs.SIDEBAR_PAGE_SIZE_OPTIONS.index(page_meta.page_size)
                    st.selectbox(
                        "Per page",
                        options=list(qs.SIDEBAR_PAGE_SIZE_OPTIONS),
                        index=size_idx,
                        format_func=lambda opt: (
                            "All questions"
                            if opt == qs.SIDEBAR_PAGE_SIZE_ALL
                            else f"{opt} per page"
                        ),
                        key=size_widget_key,
                        label_visibility="collapsed",
                        on_change=_on_sidebar_page_size_change,
                        args=(gid, size_widget_key),
                    )
                    prev_col, next_col = st.columns(2)
                    with prev_col:
                        st.button(
                            "Previous",
                            key=f"sidebar_prev_{gid}",
                            disabled=not page_meta.has_prev,
                            use_container_width=True,
                            on_click=_set_sidebar_group_page,
                            args=(gid, page_meta.page - 1),
                        )
                    with next_col:
                        st.button(
                            "Next",
                            key=f"sidebar_next_{gid}",
                            disabled=not page_meta.has_next,
                            use_container_width=True,
                            on_click=_set_sidebar_group_page,
                            args=(gid, page_meta.page + 1),
                        )

                # Subtle option to remove an empty group to keep sidebar tidy.
                if not questions:
                    if st.button(
                        "Delete empty group",
                        key=f"delete_group_{gid}",
                        type="tertiary",
                    ):
                        st.session_state.pop(f"sidebar_group_page_{gid}", None)
                        st.session_state.pop(f"sidebar_group_page_size_{gid}", None)
                        qs.delete_group(gid)
                        st.rerun()


def _render_question_header(
    question: dict,
    groups: list[dict],
    display_number: int | None = None,
) -> None:
    st.markdown(f'<span class="group-pill">{question["group_title"]}</span>', unsafe_allow_html=True)

    heading_text = (
        qs.format_numbered_question_title(display_number, question["title"])
        if display_number is not None
        else question["title"]
    )
    title_col, edit_col, del_col = st.columns([8, 1.2, 1.2], vertical_alignment="center")
    with title_col:
        st.header(heading_text)
    with edit_col:
        if st.button("Edit", key="toggle_edit_question", use_container_width=True):
            st.session_state["editing_question"] = not st.session_state.get("editing_question", False)
            st.session_state["confirm_delete_question"] = False
            st.rerun()
    with del_col:
        if st.button("Delete", key="toggle_delete_question", use_container_width=True):
            st.session_state["confirm_delete_question"] = not st.session_state.get(
                "confirm_delete_question", False
            )
            st.session_state["editing_question"] = False
            st.rerun()

    if st.session_state.get("confirm_delete_question", False):
        with st.container(border=True):
            st.warning(
                f"Delete **{question['title']}** and all of its code cells? This cannot be undone."
            )
            c1, c2, _ = st.columns([1.5, 1.5, 6])
            with c1:
                if st.button("Confirm Delete", type="primary", use_container_width=True):
                    manager = _get_execution_manager()
                    for c in qs.list_cells(question["id"]):
                        manager.clear_cell(c["id"])
                    qs.delete_question(question["id"])
                    remaining = qs.list_questions()
                    next_q = remaining[0]["id"] if remaining else None
                    _select_question(next_q)
                    if next_q is not None:
                        next_cells = qs.list_cells(next_q)
                        _select_cell(next_cells[0]["id"] if next_cells else None)
                    else:
                        _select_cell(None)
                    st.rerun()
            with c2:
                if st.button("Cancel", use_container_width=True):
                    st.session_state["confirm_delete_question"] = False
                    st.rerun()

    if st.session_state.get("editing_question", False):
        group_options = {g["id"]: g["title"] for g in groups}
        group_ids = list(group_options.keys())
        current_idx = group_ids.index(question["group_id"]) if question["group_id"] in group_ids else 0

        with st.form("edit_question_form"):
            new_group_id = st.selectbox(
                "Group",
                options=group_ids,
                index=current_idx,
                format_func=lambda gid: group_options[gid],
            )
            new_title = st.text_input("Question title", value=question["title"])
            new_description = st.text_area(
                "Description",
                value=question["description"],
                height=140,
            )
            save_col, cancel_col, _ = st.columns([1.5, 1.5, 6])
            with save_col:
                save_clicked = st.form_submit_button("Save Changes", type="primary", use_container_width=True)
            with cancel_col:
                cancel_clicked = st.form_submit_button("Cancel", use_container_width=True)

            if save_clicked:
                try:
                    qs.update_question(
                        question_id=question["id"],
                        title=new_title,
                        description=new_description,
                        group_id=new_group_id,
                    )
                    st.session_state["editing_question"] = False
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            elif cancel_clicked:
                st.session_state["editing_question"] = False
                st.rerun()
    else:
        render_problem_panel(question)


def _derive_persisted_status(cell: dict) -> str:
    exit_code = cell.get("exit_code")
    stderr = str(cell.get("stderr") or "")
    if exit_code == EXIT_CODE_TIMEOUT:
        return STATUS_TIMEOUT
    if exit_code == EXIT_CODE_STOPPED:
        return STATUS_STOPPED
    if exit_code not in (None, 0) or stderr.strip():
        return STATUS_ERROR
    return STATUS_SUCCESS


def _render_output_panel(
    cell: dict,
    live_result: ExecutionResult | None = None,
    show_meta: bool = True,
) -> None:
    if live_result is not None and live_result.status != STATUS_RUNNING:
        status = live_result.status
        stdout = live_result.stdout
        stderr = live_result.stderr
        exit_code = live_result.exit_code
        execution_time_ms = live_result.execution_time_ms
        output_truncated = live_result.output_truncated
    else:
        if cell["last_run_at"] is None:
            return
        status = _derive_persisted_status(cell)
        stdout = str(cell["stdout"] or "")
        stderr = str(cell["stderr"] or "")
        exit_code = cell["exit_code"]
        execution_time_ms = cell["execution_time_ms"]
        output_truncated = False

    if show_meta:
        meta_parts = [f"Status: {_STATUS_LABELS.get(status, status)}"]
        if exit_code is not None:
            meta_parts.append(f"Exit code: {exit_code}")
        if execution_time_ms is not None:
            meta_parts.append(f"{execution_time_ms} ms")
        st.caption(" · ".join(meta_parts))

    if output_truncated or status == STATUS_OUTPUT_LIMITED:
        st.warning("Output exceeded the 1 MB limit and was truncated.")

    if stdout:
        st.markdown("**Output**")
        st.code(stdout, language="text")
    elif not stderr and status == STATUS_SUCCESS:
        st.markdown("**Output**")
        st.caption("Program finished with no output.")

    if status == STATUS_STOPPED:
        st.warning(stderr or "Execution stopped by user.")
    elif status == STATUS_TIMEOUT:
        st.markdown("**Error**")
        st.error(stderr or "Execution timed out.")
    elif stderr:
        st.markdown("**Error**")
        st.error(stderr)
    elif exit_code not in (None, 0):
        st.markdown("**Error**")
        st.error(f"Process exited with non-zero status ({exit_code}).")


@st.fragment(run_every=_POLL_INTERVAL_SECONDS)
def _render_running_monitor(cell_id: int, timeout_seconds: float) -> None:
    """Poll only this running cell's status without disturbing Monaco or other cells."""
    manager = _get_execution_manager()
    handle = manager.get_handle(cell_id)
    if handle is None:
        return

    snapshot = handle.snapshot()
    if snapshot.status != STATUS_RUNNING:
        _persist_execution_if_needed(cell_id, handle)
        st.rerun(scope="app")
        return

    elapsed_s = snapshot.execution_time_ms / 1000.0
    st.info(f"Running... ({elapsed_s:.1f}s / {timeout_seconds:g}s)")
    if snapshot.output_truncated:
        st.warning("Output limit reached. Additional output is being discarded.")
    if snapshot.stdout:
        st.markdown("**Output (live)**")
        st.code(snapshot.stdout, language="text")
    if snapshot.stderr:
        st.markdown("**Error (live)**")
        st.error(snapshot.stderr)


@st.fragment
def _render_code_cell(
    question_id: int,
    cell_id: int,
    index: int,
    is_active: bool,
    is_maximized: bool = False,
) -> None:
    cell = qs.get_cell(cell_id)
    if cell is None:
        return
    cell_label = cell["title"] or f"Cell {index}"

    manager = _get_execution_manager()
    timeout_seconds = _get_configured_timeout_seconds()
    handle = manager.get_handle(cell_id)
    if handle is not None and not handle.is_running:
        if _persist_execution_if_needed(cell_id, handle):
            cell = qs.get_cell(cell_id) or cell

    is_running = handle is not None and handle.is_running
    live_result = handle.snapshot() if handle is not None else None
    is_submission = get_submission_cell_id(question_id) == cell_id
    problem_details = get_visible_problem_details(question_id) if is_submission else None
    can_judge = bool(
        is_submission
        and problem_details is not None
        and problem_details.generation_status == STATUS_GENERATED
        and problem_details.execution_format in ("function", "stdin_stdout")
        and problem_details.hidden_test_case_count > 0
    )

    if is_maximized:
        # Ultra-clean focused view: cell label, Submission toggle, Submit/Run Tests (if submission), Run/Stop, AI Help, Minimize.
        if is_submission:
            label_col, sub_col, judge_col, run_col, ai_col, min_col = st.columns(
                [3.4, 1.6, 1.9, 1.0, 1.1, 1.0],
                vertical_alignment="center",
            )
        else:
            label_col, sub_col, run_col, ai_col, min_col = st.columns(
                [4.5, 1.9, 1.1, 1.3, 1.2],
                vertical_alignment="center",
            )
            judge_col = None

        with label_col:
            sub_badge_html = (
                '<span class="submission-cell-badge">Submission</span>' if is_submission else ""
            )
            st.markdown(f"**{html.escape(cell_label)}**{sub_badge_html}", unsafe_allow_html=True)
        set_sub_clicked = False
        unset_sub_clicked = False
        with sub_col:
            if is_submission:
                unset_sub_clicked = st.button(
                    "Unset Submission",
                    key=f"unset_sub_cell_{cell_id}",
                    use_container_width=True,
                )
            else:
                set_sub_clicked = st.button(
                    "Set Submission",
                    key=f"set_sub_cell_{cell_id}",
                    use_container_width=True,
                )

        submit_tests_clicked = False
        if judge_col is not None:
            with judge_col:
                submit_tests_clicked = st.button(
                    "Submit / Run Tests",
                    key=f"submit_tests_cell_{cell_id}",
                    type="primary",
                    disabled=not can_judge,
                    use_container_width=True,
                    help=(
                        "Evaluate this submission against hidden test cases."
                        if can_judge
                        else "Hidden test cases must be generated before submitting."
                    ),
                )
        with run_col:
            if is_running:
                run_clicked = False
                stop_clicked = st.button(
                    "Stop",
                    key=f"stop_cell_{cell_id}",
                    type="secondary",
                    use_container_width=True,
                )
            else:
                stop_clicked = False
                run_clicked = st.button(
                    "Run",
                    key=f"run_cell_{cell_id}",
                    type="secondary" if is_submission else "primary",
                    use_container_width=True,
                )
        with ai_col:
            ai_help_clicked = st.button(
                "AI Help",
                key=f"ai_help_cell_{cell_id}",
                use_container_width=True,
            )
        with min_col:
            if st.button("Minimize", key=f"minimize_cell_{cell_id}", use_container_width=True):
                st.session_state["maximized_cell_id"] = None
                st.rerun(scope="app")

        current_code = render_code_editor(
            cell_id=cell_id,
            saved_code=cell["code"],
            is_maximized=True,
            theme="vs-dark",
        )

        if current_code != cell["code"]:
            qs.update_cell_code(cell_id, current_code)
            _select_cell(cell_id)

        if unset_sub_clicked:
            clear_submission_cell(question_id)
            st.rerun(scope="app")

        if set_sub_clicked:
            set_submission_cell(question_id, cell_id)
            st.rerun(scope="app")

        if ai_help_clicked:
            _select_cell(cell_id)
            question = qs.get_question(question_id)
            if question is not None:
                nonce = prepare_prompt_dialog_state()
                open_prompt_dialog(
                    question=question,
                    cell=cell,
                    current_code=current_code,
                    nonce=nonce,
                )

        if stop_clicked:
            manager.stop_execution(cell_id)
            if handle is not None:
                handle.wait(timeout=1.0)
                _persist_execution_if_needed(cell_id, handle)
            st.rerun(scope="fragment")

        if run_clicked:
            _select_cell(cell_id)
            if current_code != cell["code"]:
                qs.update_cell_code(cell_id, current_code)
            new_handle = manager.start_execution(
                cell_id=cell_id,
                code=current_code,
                timeout_seconds=timeout_seconds,
                max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
            )
            new_handle.wait(timeout=_FAST_EXECUTION_WAIT_SECONDS)
            if not new_handle.is_running:
                _persist_execution_if_needed(cell_id, new_handle)
            st.rerun(scope="fragment")

        if submit_tests_clicked:
            _select_cell(cell_id)
            if current_code != cell["code"]:
                qs.update_cell_code(cell_id, current_code)
            try:
                with st.spinner("Running hidden test cases..."):
                    evaluate_submission(
                        question_id=question_id,
                        cell_id=cell_id,
                        code=current_code,
                        timeout_seconds=timeout_seconds,
                        max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
                    )
                st.rerun(scope="fragment")
            except JudgeEligibilityError as exc:
                st.error(str(exc))

        comp_col, _ = st.columns([2.4, 7.6], vertical_alignment="center")
        with comp_col:
            analyze_complexity_clicked = st.button(
                "Analyze Complexity",
                key=f"analyze_complexity_cell_{cell_id}",
                use_container_width=True,
                help="On-demand AI-assisted static time & space complexity analysis of this cell's code.",
            )

        if analyze_complexity_clicked:
            _select_cell(cell_id)
            if current_code != cell["code"]:
                qs.update_cell_code(cell_id, current_code)
            try:
                with st.spinner("Analyzing time and space complexity..."):
                    analyze_code_complexity(
                        question_id=question_id,
                        cell_id=cell_id,
                        code=current_code,
                    )
                st.rerun(scope="fragment")
            except (LLMError, ComplexityValidationError, ValueError) as exc:
                st.error(str(exc))

        if is_running:
            _render_running_monitor(cell_id=cell_id, timeout_seconds=timeout_seconds)
        else:
            _render_output_panel(cell, live_result=live_result, show_meta=True)

        if is_submission:
            render_judge_panel(question_id, cell_id, current_code)

        render_complexity_panel(question_id, cell_id, current_code)
        return

    with st.container(border=True):
        title_col, sub_col, select_col, max_col, run_col, ai_col, del_col = st.columns(
            [3.0, 1.6, 1.0, 1.2, 1.0, 1.2, 1.0],
            vertical_alignment="center",
        )
        with title_col:
            badge_html = '<span class="active-cell-badge">Selected</span>' if is_active else ""
            sub_badge_html = (
                '<span class="submission-cell-badge">Submission</span>' if is_submission else ""
            )
            st.markdown(f"**{html.escape(cell_label)}**{badge_html}{sub_badge_html}", unsafe_allow_html=True)
        set_sub_clicked = False
        unset_sub_clicked = False
        with sub_col:
            if is_submission:
                unset_sub_clicked = st.button(
                    "Unset Submission",
                    key=f"unset_sub_cell_{cell_id}",
                    use_container_width=True,
                )
            else:
                set_sub_clicked = st.button(
                    "Set Submission",
                    key=f"set_sub_cell_{cell_id}",
                    use_container_width=True,
                )
        with select_col:
            if not is_active:
                if st.button("Select", key=f"select_cell_{cell_id}", use_container_width=True):
                    _select_cell(cell_id)
                    st.rerun(scope="app")
        with max_col:
            if st.button("Maximize", key=f"maximize_cell_{cell_id}", use_container_width=True):
                _select_cell(cell_id)
                st.session_state["maximized_cell_id"] = cell_id
                st.rerun(scope="app")

        with run_col:
            if is_running:
                run_clicked = False
                stop_clicked = st.button(
                    "Stop",
                    key=f"stop_cell_{cell_id}",
                    type="secondary",
                    use_container_width=True,
                )
            else:
                stop_clicked = False
                run_clicked = st.button(
                    "Run",
                    key=f"run_cell_{cell_id}",
                    type="primary",
                    use_container_width=True,
                )

        with ai_col:
            ai_help_clicked = st.button(
                "AI Help",
                key=f"ai_help_cell_{cell_id}",
                use_container_width=True,
            )

        with del_col:
            delete_clicked = st.button(
                "Delete",
                key=f"delete_cell_{cell_id}",
                use_container_width=True,
            )

        # Monaco Code Editor (auto-saves to SQLite on debounced change/blur, auto-sizes to code)
        current_code = render_code_editor(
            cell_id=cell_id,
            saved_code=cell["code"],
            is_maximized=False,
            theme="vs-dark",
        )

        if current_code != cell["code"]:
            qs.update_cell_code(cell_id, current_code)
            _select_cell(cell_id)

        if unset_sub_clicked:
            clear_submission_cell(question_id)
            st.rerun(scope="app")

        if set_sub_clicked:
            set_submission_cell(question_id, cell_id)
            st.rerun(scope="app")

        if ai_help_clicked:
            _select_cell(cell_id)
            question = qs.get_question(question_id)
            if question is not None:
                nonce = prepare_prompt_dialog_state()
                open_prompt_dialog(
                    question=question,
                    cell=cell,
                    current_code=current_code,
                    nonce=nonce,
                )

        if delete_clicked:
            manager.clear_cell(cell_id)
            qs.delete_cell(cell_id)
            if st.session_state.get("maximized_cell_id") == cell_id:
                st.session_state["maximized_cell_id"] = None
            if st.session_state.get("selected_cell_id") == cell_id:
                remaining_cells = qs.list_cells(cell["question_id"])
                _select_cell(remaining_cells[0]["id"] if remaining_cells else None)
            st.rerun(scope="app")

        if stop_clicked:
            manager.stop_execution(cell_id)
            if handle is not None:
                handle.wait(timeout=1.0)
                _persist_execution_if_needed(cell_id, handle)
            st.rerun(scope="fragment")

        if run_clicked:
            _select_cell(cell_id)
            if current_code != cell["code"]:
                qs.update_cell_code(cell_id, current_code)
            new_handle = manager.start_execution(
                cell_id=cell_id,
                code=current_code,
                timeout_seconds=timeout_seconds,
                max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
            )
            new_handle.wait(timeout=_FAST_EXECUTION_WAIT_SECONDS)
            if not new_handle.is_running:
                _persist_execution_if_needed(cell_id, new_handle)
            st.rerun(scope="fragment")

        submit_tests_clicked = False
        if is_submission:
            sub_action_col, comp_action_col, sub_hint_col = st.columns(
                [2.2, 2.2, 5.6],
                vertical_alignment="center",
            )
            with sub_action_col:
                submit_tests_clicked = st.button(
                    "Submit / Run Tests",
                    key=f"submit_tests_cell_{cell_id}",
                    type="primary",
                    disabled=not can_judge,
                    use_container_width=True,
                )
            with comp_action_col:
                analyze_complexity_clicked = st.button(
                    "Analyze Complexity",
                    key=f"analyze_complexity_cell_{cell_id}",
                    use_container_width=True,
                    help="On-demand AI-assisted static time & space complexity analysis of this cell's code.",
                )
            with sub_hint_col:
                if can_judge and problem_details is not None:
                    st.caption(
                        f"Runs {problem_details.hidden_test_case_count} hidden test cases in isolated subprocesses. "
                        "Use **Run** above for normal print-debugging."
                    )
                else:
                    st.caption(
                        "Hidden test cases are not ready for automated judging on this question yet."
                    )
        else:
            comp_action_col, _ = st.columns([2.2, 7.8], vertical_alignment="center")
            with comp_action_col:
                analyze_complexity_clicked = st.button(
                    "Analyze Complexity",
                    key=f"analyze_complexity_cell_{cell_id}",
                    use_container_width=True,
                    help="On-demand AI-assisted static time & space complexity analysis of this cell's code.",
                )

        if submit_tests_clicked:
            _select_cell(cell_id)
            if current_code != cell["code"]:
                qs.update_cell_code(cell_id, current_code)
            try:
                with st.spinner("Running hidden test cases..."):
                    evaluate_submission(
                        question_id=question_id,
                        cell_id=cell_id,
                        code=current_code,
                        timeout_seconds=timeout_seconds,
                        max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES,
                    )
                st.rerun(scope="fragment")
            except JudgeEligibilityError as exc:
                st.error(str(exc))

        if analyze_complexity_clicked:
            _select_cell(cell_id)
            if current_code != cell["code"]:
                qs.update_cell_code(cell_id, current_code)
            try:
                with st.spinner("Analyzing time and space complexity..."):
                    analyze_code_complexity(
                        question_id=question_id,
                        cell_id=cell_id,
                        code=current_code,
                    )
                st.rerun(scope="fragment")
            except (LLMError, ComplexityValidationError, ValueError) as exc:
                st.error(str(exc))

        if is_running:
            _render_running_monitor(cell_id=cell_id, timeout_seconds=timeout_seconds)
        else:
            _render_output_panel(cell, live_result=live_result, show_meta=True)

        if is_submission:
            render_judge_panel(question_id, cell_id, current_code)

        render_complexity_panel(question_id, cell_id, current_code)


def _render_workspace(
    question_id: int | None,
    selected_cell_id: int | None,
    groups: list[dict],
    questions_by_group: dict[int, list[dict]],
) -> None:
    if question_id is None:
        cleanup_unmounted_editor_state(set())
        st.header("Welcome to Python Practice")
        if not groups:
            st.info("Create a question group in the sidebar, then add your first coding question.")
        else:
            st.info("Select a question from the sidebar or create a new one under **Add Question**.")
        return

    question = qs.get_question(question_id)
    if question is None:
        cleanup_unmounted_editor_state(set())
        st.info("Select a question from the sidebar.")
        return

    cells = qs.list_cells(question_id)
    cell_ids = {c["id"] for c in cells}

    # Check if a cell of this question is currently maximized (focused mode).
    maximized_cell_id = st.session_state.get("maximized_cell_id")
    if maximized_cell_id is not None and maximized_cell_id not in cell_ids:
        st.session_state["maximized_cell_id"] = None
        maximized_cell_id = None

    if maximized_cell_id is not None:
        cleanup_unmounted_editor_state({maximized_cell_id})
        for idx, cell in enumerate(cells, start=1):
            if cell["id"] == maximized_cell_id:
                _render_code_cell(
                    question_id=question["id"],
                    cell_id=cell["id"],
                    index=idx,
                    is_active=True,
                    is_maximized=True,
                )
                break
        return

    group_questions = questions_by_group.get(int(question["group_id"]), [])
    display_number = qs.get_question_number_in_group(question["id"], group_questions)
    _render_question_header(question, groups, display_number=display_number)
    st.divider()

    cleanup_unmounted_editor_state(cell_ids)

    # Ensure selected_cell_id points to one of this question's cells when available.
    active_cell_id = selected_cell_id if selected_cell_id in cell_ids else (cells[0]["id"] if cells else None)
    if active_cell_id != selected_cell_id and active_cell_id is not None:
        _select_cell(active_cell_id)

    header_col, add_col = st.columns([8, 2], vertical_alignment="center")
    with header_col:
        st.subheader("Code Cells")
    with add_col:
        if st.button("+ Add Code Cell", use_container_width=True):
            new_cell_id = qs.create_cell(question_id)
            _select_cell(new_cell_id)
            st.rerun()

    submission_cell_id = get_submission_cell_id(question_id)
    if cells:
        if submission_cell_id is None:
            st.caption(
                "Automated judging is not enabled yet — click **Set Submission** on a code cell to designate your final solution."
            )
        else:
            sub_label = next(
                (c["title"] or f"Cell {i}" for i, c in enumerate(cells, start=1) if c["id"] == submission_cell_id),
                f"Cell {submission_cell_id}",
            )
            st.caption(f"Designated submission cell: **{sub_label}**")

    if not cells:
        st.caption("No code cells yet. Click **+ Add Code Cell** to start coding.")
        return

    for idx, cell in enumerate(cells, start=1):
        _render_code_cell(
            question_id=question["id"],
            cell_id=cell["id"],
            index=idx,
            is_active=(cell["id"] == active_cell_id),
            is_maximized=False,
        )


def main() -> None:
    st.set_page_config(
        page_title="Python Coding Practice",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _ensure_db_initialized()

    selected_question_id, selected_cell_id = _restore_workspace_state()
    groups = qs.list_groups()
    questions_by_group = qs.list_questions_by_group()

    show_import = bool(st.session_state.get("show_import_workspace", False))

    # Determine if focused (maximized) single-cell mode is active for this question.
    maximized_cell_id = st.session_state.get("maximized_cell_id")
    is_focused = False
    if not show_import and selected_question_id is not None and maximized_cell_id is not None:
        cell_ids = {c["id"] for c in qs.list_cells(selected_question_id)}
        if maximized_cell_id in cell_ids:
            is_focused = True
        else:
            st.session_state["maximized_cell_id"] = None

    _inject_minimal_styles(is_focused=is_focused)
    if not is_focused:
        _render_sidebar(groups, selected_question_id, questions_by_group)

    if show_import:
        cleanup_unmounted_editor_state(set())

        def _exit_import() -> None:
            st.session_state["show_import_workspace"] = False

        def _open_imported_question(question_id: int, cell_id: int | None) -> None:
            _select_question(question_id)
            _select_cell(cell_id)

        render_import_workspace(
            groups=groups,
            on_exit=_exit_import,
            on_navigate_to_question=_open_imported_question,
        )
    else:
        _render_workspace(selected_question_id, selected_cell_id, groups, questions_by_group)


if __name__ == "__main__":
    main()
