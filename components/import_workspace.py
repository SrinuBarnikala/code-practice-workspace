from __future__ import annotations

import uuid
from typing import Any, Callable

import streamlit as st

from services import question_service as qs
from services.document_extraction_service import (
    DocumentExtractionError,
    ScannedPDFError,
    extract_from_docx,
    extract_from_pasted_text,
    extract_from_pdf,
)
from services.question_import_service import (
    DEFAULT_PAGE_SIZE,
    PAGE_SIZE_ALL,
    PAGE_SIZE_OPTIONS,
    BulkImportResult,
    ImportQuestionItem,
    bulk_import_questions,
    slice_page_items,
)
from services.question_parser_service import parse_questions

_STATE_SESSION_ID = "import_session_id"
_STATE_DRAFT_ITEMS = "import_draft_items"
_STATE_PARSE_META = "import_parse_meta"
_STATE_PAGE = "import_page"
_STATE_PAGE_SIZE = "import_page_size"
_STATE_GROUP_MODE = "import_group_mode"
_STATE_NEW_GROUP_NAME = "import_new_group_name"
_STATE_EXISTING_GROUP_ID = "import_existing_group_id"
_STATE_COMPLETED_SESSION = "import_completed_session_id"
_STATE_LAST_RESULT = "import_last_result"
_STATE_IN_PROGRESS = "import_in_progress"


def reset_import_workspace_state() -> None:
    """Clear all import preview, pagination, and confirmation state."""
    keys = [
        _STATE_SESSION_ID,
        _STATE_DRAFT_ITEMS,
        _STATE_PARSE_META,
        _STATE_PAGE,
        _STATE_PAGE_SIZE,
        _STATE_GROUP_MODE,
        _STATE_NEW_GROUP_NAME,
        _STATE_EXISTING_GROUP_ID,
        _STATE_COMPLETED_SESSION,
        _STATE_LAST_RESULT,
        _STATE_IN_PROGRESS,
    ]
    for key in keys:
        st.session_state.pop(key, None)

    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("_imp_"):
            del st.session_state[key]


def _sync_item_field(uid: int, field_name: str, widget_key: str) -> None:
    """Persist a widget edit immediately into the canonical draft list."""
    items = st.session_state.get(_STATE_DRAFT_ITEMS)
    if not items or widget_key not in st.session_state:
        return
    new_val = st.session_state[widget_key]
    for item in items:
        if item["uid"] == uid:
            item[field_name] = new_val
            break


def _on_page_size_change(widget_key: str) -> None:
    """Update page size and reset pagination to page 1 without re-extracting."""
    st.session_state[_STATE_PAGE_SIZE] = st.session_state[widget_key]
    st.session_state[_STATE_PAGE] = 1


def _go_to_page(target_page: int) -> None:
    st.session_state[_STATE_PAGE] = max(1, int(target_page))


def _set_all_selected(selected: bool) -> None:
    session_id = st.session_state.get(_STATE_SESSION_ID, "")
    items = st.session_state.get(_STATE_DRAFT_ITEMS, [])
    for item in items:
        item["selected"] = selected
        sel_key = f"_imp_sel_{session_id}_{item['uid']}"
        if sel_key in st.session_state:
            st.session_state[sel_key] = selected


def _store_extraction_result(
    raw_text: str,
    *,
    document_title: str,
    source_name: str,
    extraction_warnings: tuple[str, ...] = (),
) -> None:
    parsed = parse_questions(
        raw_text,
        document_title=document_title,
        source_name=source_name,
    )

    session_id = uuid.uuid4().hex[:10]
    draft_items: list[dict[str, Any]] = [
        {
            "uid": idx,
            "original_index": q.index,
            "raw_number": q.raw_number,
            "title": q.title,
            "description": q.description,
            "selected": True,
            "needs_review": q.needs_review,
            "review_reason": q.review_reason,
        }
        for idx, q in enumerate(parsed.questions, start=1)
    ]

    # Clear old per-item widget keys before storing new extraction.
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("_imp_"):
            del st.session_state[key]

    all_warnings = list(extraction_warnings) + list(parsed.warnings)
    st.session_state[_STATE_SESSION_ID] = session_id
    st.session_state[_STATE_DRAFT_ITEMS] = draft_items
    st.session_state[_STATE_PARSE_META] = {
        "source_name": source_name,
        "suggested_group_name": parsed.suggested_group_name,
        "intro_text": parsed.intro_text,
        "outro_text": parsed.outro_text,
        "unclassified_blocks": parsed.unclassified_blocks,
        "warnings": all_warnings,
    }
    st.session_state[_STATE_PAGE] = 1
    st.session_state[_STATE_PAGE_SIZE] = DEFAULT_PAGE_SIZE
    st.session_state[_STATE_GROUP_MODE] = "new"
    st.session_state[_STATE_NEW_GROUP_NAME] = parsed.suggested_group_name
    st.session_state.pop(_STATE_COMPLETED_SESSION, None)
    st.session_state.pop(_STATE_LAST_RESULT, None)
    st.session_state[_STATE_IN_PROGRESS] = False


def _render_pagination_bar(
    *,
    position_suffix: str,
    session_id: str,
    page: int,
    total_pages: int,
    start_display: int,
    end_display: int,
    total_items: int,
    selected_count: int,
    has_prev: bool,
    has_next: bool,
    page_size: int | str,
    show_size_selector: bool,
) -> None:
    if show_size_selector:
        info_col, size_col, prev_col, next_col = st.columns(
            [4.5, 2.3, 1.4, 1.4],
            vertical_alignment="bottom",
        )
    else:
        info_col, prev_col, next_col = st.columns(
            [6.8, 1.4, 1.4],
            vertical_alignment="center",
        )
        size_col = None

    with info_col:
        st.markdown(
            f"**Showing {start_display}–{end_display} of {total_items} questions** "
            f"· Page **{page}** of **{total_pages}** "
            f"· Selected: **{selected_count}** / {total_items}"
        )

    if size_col is not None:
        with size_col:
            size_key = f"_imp_page_size_{session_id}_{position_suffix}"
            current_idx = (
                PAGE_SIZE_OPTIONS.index(page_size)
                if page_size in PAGE_SIZE_OPTIONS
                else 0
            )
            st.selectbox(
                "Questions per page",
                options=list(PAGE_SIZE_OPTIONS),
                index=current_idx,
                format_func=lambda opt: "All questions" if opt == PAGE_SIZE_ALL else f"{opt} per page",
                key=size_key,
                on_change=_on_page_size_change,
                args=(size_key,),
            )

    with prev_col:
        st.button(
            "Previous",
            key=f"_imp_prev_{session_id}_{position_suffix}",
            disabled=not has_prev,
            use_container_width=True,
            on_click=_go_to_page,
            args=(page - 1,),
        )

    with next_col:
        st.button(
            "Next",
            key=f"_imp_next_{session_id}_{position_suffix}",
            disabled=not has_next,
            use_container_width=True,
            on_click=_go_to_page,
            args=(page + 1,),
        )


def render_import_workspace(
    groups: list[dict[str, Any]],
    on_exit: Callable[[], None],
    on_navigate_to_question: Callable[[int, int | None], None],
) -> None:
    """Render the complete local Bulk Coding Question Importer workflow."""
    header_col, back_col = st.columns([8, 2], vertical_alignment="center")
    with header_col:
        st.header("Import Questions")
        st.caption(
            "Extract and import multiple Python coding questions locally from PDF, DOCX, or pasted text."
        )
    with back_col:
        if st.button("Back to Workspace", key="exit_import_workspace", use_container_width=True):
            on_exit()
            st.rerun()

    st.divider()

    # ------------------------------------------------------------------
    # Step 1: Select Input Method & Extract
    # ------------------------------------------------------------------
    st.subheader("1. Choose Input Source")

    input_method = st.segmented_control(
        "Input method",
        options=["Paste Text", "Upload PDF", "Upload DOCX"],
        default="Paste Text",
        selection_mode="single",
        key="import_input_method",
    )
    if input_method is None:
        input_method = "Paste Text"

    uploaded_pdf = None
    uploaded_docx = None
    pasted_text = ""

    if input_method == "Upload PDF":
        uploaded_pdf = st.file_uploader(
            "Upload a text-based PDF containing coding questions",
            type=["pdf"],
            key="import_pdf_uploader",
            help="Scanned/image-only PDFs are not supported (no OCR).",
        )
    elif input_method == "Upload DOCX":
        uploaded_docx = st.file_uploader(
            "Upload a Microsoft Word (.docx) document",
            type=["docx"],
            key="import_docx_uploader",
        )
    else:
        pasted_text = st.text_area(
            "Paste coding questions",
            height=220,
            key="import_pasted_text",
            placeholder=(
                "1) Palindrome\n"
                "Write a program to check whether a given string is a palindrome.\n\n"
                "2) Reverse a String\n"
                "Write a program to reverse a string without using built-in functions."
            ),
        )

    extract_col, clear_col, _ = st.columns([2.2, 1.8, 6])
    with extract_col:
        extract_clicked = st.button(
            "Extract Questions",
            key="run_question_extraction",
            type="primary",
            use_container_width=True,
        )
    with clear_col:
        if _STATE_DRAFT_ITEMS in st.session_state:
            if st.button("Clear Preview", key="clear_import_preview", use_container_width=True):
                reset_import_workspace_state()
                st.rerun()

    if extract_clicked:
        try:
            if input_method == "Upload PDF":
                if uploaded_pdf is None:
                    st.error("Please upload a PDF file first.")
                else:
                    doc_result = extract_from_pdf(uploaded_pdf.getvalue(), filename=uploaded_pdf.name)
                    _store_extraction_result(
                        doc_result.text,
                        document_title=doc_result.document_title,
                        source_name=doc_result.source_name,
                        extraction_warnings=doc_result.warnings,
                    )
                    st.rerun()
            elif input_method == "Upload DOCX":
                if uploaded_docx is None:
                    st.error("Please upload a DOCX file first.")
                else:
                    doc_result = extract_from_docx(uploaded_docx.getvalue(), filename=uploaded_docx.name)
                    _store_extraction_result(
                        doc_result.text,
                        document_title=doc_result.document_title,
                        source_name=doc_result.source_name,
                        extraction_warnings=doc_result.warnings,
                    )
                    st.rerun()
            else:
                doc_result = extract_from_pasted_text(pasted_text)
                _store_extraction_result(
                    doc_result.text,
                    document_title=doc_result.document_title,
                    source_name=doc_result.source_name,
                    extraction_warnings=doc_result.warnings,
                )
                st.rerun()
        except ScannedPDFError as exc:
            st.error(str(exc))
        except DocumentExtractionError as exc:
            st.error(str(exc))

    # Stop here until an extraction has been run.
    if _STATE_DRAFT_ITEMS not in st.session_state:
        return

    session_id: str = st.session_state[_STATE_SESSION_ID]
    draft_items: list[dict[str, Any]] = st.session_state[_STATE_DRAFT_ITEMS]
    meta: dict[str, Any] = st.session_state.get(_STATE_PARSE_META, {})

    st.divider()

    # Show post-import success banner if this extraction session was already imported.
    last_result: BulkImportResult | None = st.session_state.get(_STATE_LAST_RESULT)
    already_imported = st.session_state.get(_STATE_COMPLETED_SESSION) == session_id
    if already_imported and last_result is not None:
        with st.container(border=True):
            st.success(
                f"Imported **{last_result.imported_count}** question(s) into group "
                f"**{last_result.group_title}**. Every imported question has its default **Cell 1** ready."
            )
            nav_col, again_col, _ = st.columns([2.5, 2.2, 5.3])
            with nav_col:
                if st.button(
                    f"Open '{last_result.group_title}'",
                    key="navigate_to_imported_group",
                    type="primary",
                    use_container_width=True,
                ):
                    first_q_id = last_result.question_ids[0]
                    first_c_id = last_result.first_cell_id
                    reset_import_workspace_state()
                    on_navigate_to_question(first_q_id, first_c_id)
                    st.rerun()
            with again_col:
                if st.button("Start New Import", key="start_new_import", use_container_width=True):
                    reset_import_workspace_state()
                    st.rerun()

    # Display extraction warnings and any unclassified content so nothing is silently discarded.
    for warning in meta.get("warnings", []):
        st.warning(warning)

    unclassified = meta.get("unclassified_blocks", [])
    if unclassified:
        with st.expander(f"Unclassified text for review ({len(unclassified)} block(s))", expanded=False):
            st.caption(
                "This text could not be confidently matched as a coding question and will not be imported unless you copy it into a question below."
            )
            for block in unclassified:
                st.code(block, language="text")

    if not draft_items:
        st.info("No coding questions were extracted. Adjust the input text or document and try again.")
        return

    # ------------------------------------------------------------------
    # Step 2: Destination Group Configuration
    # ------------------------------------------------------------------
    st.subheader("2. Destination Group")

    mode_options = ["new", "existing"] if groups else ["new"]
    current_mode = st.session_state.get(_STATE_GROUP_MODE, "new")
    if current_mode not in mode_options:
        current_mode = "new"

    group_mode = st.radio(
        "Where should these questions be imported?",
        options=mode_options,
        index=mode_options.index(current_mode),
        format_func=lambda m: "Create a new group" if m == "new" else "Select an existing group",
        horizontal=True,
        key=f"_imp_group_mode_{session_id}",
    )
    st.session_state[_STATE_GROUP_MODE] = group_mode

    destination_group_name = ""
    selected_existing_group_id: int | None = None

    if group_mode == "new":
        new_group_key = f"_imp_new_group_{session_id}"
        if new_group_key not in st.session_state:
            st.session_state[new_group_key] = st.session_state.get(
                _STATE_NEW_GROUP_NAME,
                meta.get("suggested_group_name", "Imported Questions"),
            )
        destination_group_name = st.text_input(
            "New group name (suggested automatically — editable)",
            key=new_group_key,
            placeholder="e.g. Python Basics",
        )
        st.session_state[_STATE_NEW_GROUP_NAME] = destination_group_name
    else:
        group_map = {g["id"]: g["title"] for g in groups}
        group_ids = list(group_map.keys())
        existing_key = f"_imp_existing_group_{session_id}"
        selected_existing_group_id = st.selectbox(
            "Existing group",
            options=group_ids,
            format_func=lambda gid: group_map[gid],
            key=existing_key,
        )
        st.session_state[_STATE_EXISTING_GROUP_ID] = selected_existing_group_id
        destination_group_name = group_map[selected_existing_group_id]

    st.divider()

    # ------------------------------------------------------------------
    # Step 3: Paginated Preview, Editing & Selection
    # ------------------------------------------------------------------
    st.subheader("3. Review & Edit Extracted Questions")

    total_count = len(draft_items)
    selected_count = sum(1 for item in draft_items if item["selected"])
    current_page = int(st.session_state.get(_STATE_PAGE, 1))
    current_page_size = st.session_state.get(_STATE_PAGE_SIZE, DEFAULT_PAGE_SIZE)

    page_items, page_meta = slice_page_items(
        draft_items,
        page=current_page,
        page_size=current_page_size,
    )
    st.session_state[_STATE_PAGE] = page_meta.page

    sel_all_col, desel_all_col, _ = st.columns([1.6, 1.8, 6.6])
    with sel_all_col:
        st.button(
            "Select All",
            key=f"_imp_select_all_{session_id}",
            use_container_width=True,
            on_click=_set_all_selected,
            args=(True,),
        )
    with desel_all_col:
        st.button(
            "Deselect All",
            key=f"_imp_deselect_all_{session_id}",
            use_container_width=True,
            on_click=_set_all_selected,
            args=(False,),
        )

    _render_pagination_bar(
        position_suffix="top",
        session_id=session_id,
        page=page_meta.page,
        total_pages=page_meta.total_pages,
        start_display=page_meta.start_display,
        end_display=page_meta.end_display,
        total_items=page_meta.total_items,
        selected_count=selected_count,
        has_prev=page_meta.has_prev,
        has_next=page_meta.has_next,
        page_size=page_meta.page_size,
        show_size_selector=True,
    )

    for item in page_items:
        uid = item["uid"]
        orig_idx = item["original_index"]
        title_key = f"_imp_title_{session_id}_{uid}"
        desc_key = f"_imp_desc_{session_id}_{uid}"
        sel_key = f"_imp_sel_{session_id}_{uid}"

        # Restore preserved values into widget keys whenever navigating back to a page.
        if title_key not in st.session_state:
            st.session_state[title_key] = item["title"]
        if desc_key not in st.session_state:
            st.session_state[desc_key] = item["description"]
        if sel_key not in st.session_state:
            st.session_state[sel_key] = item["selected"]

        with st.container(border=True):
            top_left, top_right = st.columns([7.5, 2.5], vertical_alignment="center")
            with top_left:
                num_tag = f" (source #{item['raw_number']})" if item["raw_number"] is not None else ""
                st.markdown(f"**Question {orig_idx}**{num_tag}")
            with top_right:
                st.checkbox(
                    "Include in import",
                    key=sel_key,
                    on_change=_sync_item_field,
                    args=(uid, "selected", sel_key),
                )

            if item.get("needs_review") and item.get("review_reason"):
                st.caption(f"Needs review: {item['review_reason']}")

            st.text_input(
                "Title",
                key=title_key,
                on_change=_sync_item_field,
                args=(uid, "title", title_key),
            )
            st.text_area(
                "Description",
                key=desc_key,
                height=110,
                on_change=_sync_item_field,
                args=(uid, "description", desc_key),
            )

    if page_meta.total_pages > 1:
        _render_pagination_bar(
            position_suffix="bottom",
            session_id=session_id,
            page=page_meta.page,
            total_pages=page_meta.total_pages,
            start_display=page_meta.start_display,
            end_display=page_meta.end_display,
            total_items=page_meta.total_items,
            selected_count=selected_count,
            has_prev=page_meta.has_prev,
            has_next=page_meta.has_next,
            page_size=page_meta.page_size,
            show_size_selector=False,
        )

    st.divider()

    # ------------------------------------------------------------------
    # Step 4: Explicit Import Confirmation
    # ------------------------------------------------------------------
    st.subheader("4. Confirm Import")

    selected_items = [item for item in draft_items if item["selected"]]
    clean_dest_name = destination_group_name.strip() or "(unnamed group)"
    dest_mode_label = "new group" if group_mode == "new" else "existing group"

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Destination Group", clean_dest_name)
        c2.metric("Extracted", total_count)
        c3.metric("Selected", len(selected_items))
        c4.metric("To Import", len(selected_items))
        st.caption(f"Target: **{clean_dest_name}** ({dest_mode_label}). Each question will be created with a default **Cell 1**.")

        import_disabled = (
            len(selected_items) == 0
            or already_imported
            or bool(st.session_state.get(_STATE_IN_PROGRESS, False))
        )

        if st.button(
            "Import Questions",
            key=f"confirm_bulk_import_{session_id}",
            type="primary",
            disabled=import_disabled,
            use_container_width=True,
        ):
            # Guard against duplicate imports on rapid clicks or reruns.
            if st.session_state.get(_STATE_COMPLETED_SESSION) == session_id:
                st.rerun()

            st.session_state[_STATE_IN_PROGRESS] = True
            try:
                payload = [
                    ImportQuestionItem(
                        title=str(item["title"]),
                        description=str(item["description"]),
                    )
                    for item in selected_items
                ]
                result = bulk_import_questions(
                    payload,
                    group_mode=group_mode,
                    new_group_title=destination_group_name,
                    existing_group_id=selected_existing_group_id,
                )
                st.session_state[_STATE_COMPLETED_SESSION] = session_id
                st.session_state[_STATE_LAST_RESULT] = result
                st.session_state[_STATE_IN_PROGRESS] = False
                st.rerun()
            except ValueError as exc:
                st.session_state[_STATE_IN_PROGRESS] = False
                st.error(str(exc))
            except Exception as exc:
                st.session_state[_STATE_IN_PROGRESS] = False
                st.error(f"Import failed and was rolled back: {exc}")
