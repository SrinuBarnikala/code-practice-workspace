from __future__ import annotations

import streamlit as st

from components.code_editor import cleanup_unmounted_editor_state, render_code_editor
from components.prompt_dialog import open_prompt_dialog, prepare_prompt_dialog_state
from database.db import init_db
from services import question_service as qs
from services.execution_service import DEFAULT_TIMEOUT_SECONDS, execute_python_code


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


def _select_question(question_id: int | None) -> None:
    st.session_state["selected_question_id"] = question_id
    st.session_state["editing_question"] = False
    st.session_state["confirm_delete_question"] = False
    st.session_state["maximized_cell_id"] = None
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


def _render_sidebar(groups: list[dict], selected_question_id: int | None) -> None:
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

        st.divider()
        st.subheader("Question Groups")

        if not groups:
            st.caption("No groups yet. Use **Add Group** above to get started.")
            return

        questions_by_group = qs.list_questions_by_group()
        active_group_id = None
        if selected_question_id is not None:
            for gid, group_qs in questions_by_group.items():
                if any(q["id"] == selected_question_id for q in group_qs):
                    active_group_id = gid
                    break

        for group in groups:
            questions = questions_by_group.get(group["id"], [])
            is_expanded = group["id"] == active_group_id or len(groups) == 1
            label = f"{group['title']} ({len(questions)})"

            with st.expander(label, expanded=is_expanded):
                if not questions:
                    st.caption("No questions in this group.")
                else:
                    for question in questions:
                        is_selected = question["id"] == selected_question_id
                        btn_type = "primary" if is_selected else "secondary"
                        if st.button(
                            question["title"],
                            key=f"nav_question_{question['id']}",
                            type=btn_type,
                            use_container_width=True,
                        ):
                            if not is_selected:
                                _select_question(question["id"])
                                q_cells = qs.list_cells(question["id"])
                                _select_cell(q_cells[0]["id"] if q_cells else None)
                                st.rerun()

                # Subtle option to remove an empty group to keep sidebar tidy.
                if not questions:
                    if st.button(
                        "Delete empty group",
                        key=f"delete_group_{group['id']}",
                        type="tertiary",
                    ):
                        qs.delete_group(group["id"])
                        st.rerun()


def _render_question_header(question: dict, groups: list[dict]) -> None:
    st.markdown(f'<span class="group-pill">{question["group_title"]}</span>', unsafe_allow_html=True)

    title_col, edit_col, del_col = st.columns([8, 1.2, 1.2], vertical_alignment="center")
    with title_col:
        st.header(question["title"])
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
        if question["description"]:
            st.markdown(question["description"])
        else:
            st.caption("No description added yet. Click **Edit** to add problem details.")


def _render_output_panel(cell: dict, show_meta: bool = True) -> None:
    has_run = cell["last_run_at"] is not None
    if not has_run:
        return

    if show_meta:
        meta_parts = []
        if cell["exit_code"] is not None:
            meta_parts.append(f"Exit code: {cell['exit_code']}")
        if cell["execution_time_ms"] is not None:
            meta_parts.append(f"{cell['execution_time_ms']} ms")
        if meta_parts:
            st.caption(" · ".join(meta_parts))

    if cell["stdout"]:
        st.markdown("**Output**")
        st.code(cell["stdout"], language="text")
    elif not cell["stderr"] and cell["exit_code"] == 0:
        st.markdown("**Output**")
        st.caption("Program finished with no output.")

    if cell["stderr"]:
        st.markdown("**Error**")
        st.error(cell["stderr"])
    elif cell["exit_code"] not in (None, 0):
        st.markdown("**Error**")
        st.error(f"Process exited with non-zero status ({cell['exit_code']}).")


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

    if is_maximized:
        # Ultra-clean focused view: cell label, Run, AI Help, Minimize, code editor, output.
        label_col, run_col, ai_col, min_col = st.columns(
            [6.0, 1.3, 1.4, 1.3],
            vertical_alignment="center",
        )
        with label_col:
            st.markdown(f"**{cell_label}**")
        with run_col:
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

        if run_clicked:
            _select_cell(cell_id)
            if current_code != cell["code"]:
                qs.update_cell_code(cell_id, current_code)
            with st.spinner("Running..."):
                result = execute_python_code(
                    current_code,
                    timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
                )
            qs.save_cell_execution(
                cell_id=cell_id,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.exit_code,
                execution_time_ms=result.execution_time_ms,
            )
            st.rerun(scope="fragment")

        _render_output_panel(cell, show_meta=False)
        return

    with st.container(border=True):
        title_col, select_col, max_col, run_col, ai_col, del_col = st.columns(
            [4.0, 1.1, 1.3, 1.0, 1.3, 1.1],
            vertical_alignment="center",
        )
        with title_col:
            badge_html = '<span class="active-cell-badge">Selected</span>' if is_active else ""
            st.markdown(f"**{cell_label}**{badge_html}", unsafe_allow_html=True)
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
            qs.delete_cell(cell_id)
            if st.session_state.get("maximized_cell_id") == cell_id:
                st.session_state["maximized_cell_id"] = None
            if st.session_state.get("selected_cell_id") == cell_id:
                remaining_cells = qs.list_cells(cell["question_id"])
                _select_cell(remaining_cells[0]["id"] if remaining_cells else None)
            st.rerun(scope="app")

        if run_clicked:
            _select_cell(cell_id)
            if current_code != cell["code"]:
                qs.update_cell_code(cell_id, current_code)
            with st.spinner("Running Python code..."):
                result = execute_python_code(
                    current_code,
                    timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
                )
            qs.save_cell_execution(
                cell_id=cell_id,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.exit_code,
                execution_time_ms=result.execution_time_ms,
            )
            st.rerun(scope="fragment")

        _render_output_panel(cell, show_meta=True)


def _render_workspace(
    question_id: int | None,
    selected_cell_id: int | None,
    groups: list[dict],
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

    _render_question_header(question, groups)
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

    # Determine if focused (maximized) single-cell mode is active for this question.
    maximized_cell_id = st.session_state.get("maximized_cell_id")
    is_focused = False
    if selected_question_id is not None and maximized_cell_id is not None:
        cell_ids = {c["id"] for c in qs.list_cells(selected_question_id)}
        if maximized_cell_id in cell_ids:
            is_focused = True
        else:
            st.session_state["maximized_cell_id"] = None

    _inject_minimal_styles(is_focused=is_focused)
    if not is_focused:
        _render_sidebar(groups, selected_question_id)
    _render_workspace(selected_question_id, selected_cell_id, groups)


if __name__ == "__main__":
    main()
