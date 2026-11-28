from __future__ import annotations

import json
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from services.prompt_service import (
    PROMPT_TEMPLATES,
    TEMPLATES_BY_KEY,
    build_prompt,
    build_prompt_context_from_records,
    get_execution_status_label,
)

_NONCE_KEY = "_ai_prompt_dialog_nonce"
_STATE_PREFIX = "_ai_prompt_dlg_"
_PROMPT_TEXTAREA_LABEL = "Generated Prompt"


def prepare_prompt_dialog_state() -> int:
    """Allocate a fresh dialog session nonce and clear stale prompt dialog keys.

    Ensures switching cells or reopening AI Help never leaks prompt text or
    template selections from another code cell.
    """
    next_nonce = int(st.session_state.get(_NONCE_KEY, 0)) + 1
    st.session_state[_NONCE_KEY] = next_nonce

    stale_keys = [
        key
        for key in st.session_state.keys()
        if isinstance(key, str) and key.startswith(_STATE_PREFIX)
    ]
    for key in stale_keys:
        del st.session_state[key]

    return next_nonce


def _render_copy_button(prompt_text: str, textarea_aria_label: str) -> None:
    """Render a local clipboard copy button with live textarea read and confirmation."""
    fallback_json = json.dumps(prompt_text)
    label_json = json.dumps(textarea_aria_label)

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        html, body {{
          margin: 0;
          padding: 0;
          background: transparent;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}
        .copy-row {{
          display: flex;
          align-items: center;
          gap: 12px;
          padding: 2px 0;
        }}
        #copy-prompt-btn {{
          background-color: #ff4b4b;
          color: #ffffff;
          border: none;
          border-radius: 0.5rem;
          padding: 0.48rem 1.05rem;
          font-size: 0.88rem;
          font-weight: 600;
          cursor: pointer;
          transition: background-color 0.15s ease, transform 0.05s ease;
        }}
        #copy-prompt-btn:hover {{
          background-color: #e03e3e;
        }}
        #copy-prompt-btn:active {{
          transform: translateY(1px);
        }}
        #copy-status {{
          font-size: 0.85rem;
          font-weight: 500;
          color: #2ea043;
          opacity: 0;
          transition: opacity 0.2s ease;
        }}
        #copy-status.visible {{
          opacity: 1;
        }}
        #copy-status.error {{
          color: #f85149;
        }}
      </style>
    </head>
    <body>
      <div class="copy-row">
        <button id="copy-prompt-btn" type="button">Copy Prompt</button>
        <span id="copy-status" role="status" aria-live="polite"></span>
      </div>
      <script>
        (function () {{
          const fallbackText = {fallback_json};
          const targetAriaLabel = {label_json};
          const btn = document.getElementById("copy-prompt-btn");
          const statusEl = document.getElementById("copy-status");
          let statusTimer = null;

          function getLatestPromptText() {{
            try {{
              const parentDoc = window.parent && window.parent.document;
              if (parentDoc) {{
                const dialog = parentDoc.querySelector('[role="dialog"]');
                const root = dialog || parentDoc;
                const textareas = root.querySelectorAll("textarea");
                for (const ta of textareas) {{
                  if (ta.getAttribute("aria-label") === targetAriaLabel) {{
                    return ta.value;
                  }}
                }}
              }}
            }} catch (e) {{
              // Fall back to Python-rendered text if parent DOM is not accessible.
            }}
            return fallbackText;
          }}

          function fallbackCopy(text) {{
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.focus();
            ta.select();
            let ok = false;
            try {{
              ok = document.execCommand("copy");
            }} catch (e) {{
              ok = false;
            }}
            document.body.removeChild(ta);
            return ok;
          }}

          function showStatus(message, isError) {{
            clearTimeout(statusTimer);
            statusEl.textContent = message;
            statusEl.className = isError ? "visible error" : "visible";
            statusTimer = setTimeout(function () {{
              statusEl.className = "";
            }}, 3500);
          }}

          btn.addEventListener("click", async function () {{
            const textToCopy = getLatestPromptText();
            try {{
              if (navigator.clipboard && navigator.clipboard.writeText) {{
                await navigator.clipboard.writeText(textToCopy);
                showStatus("Prompt copied to clipboard!", false);
                return;
              }}
            }} catch (e) {{
              // Fall through to execCommand fallback.
            }}

            if (fallbackCopy(textToCopy)) {{
              showStatus("Prompt copied to clipboard!", false);
            }} else {{
              showStatus("Could not copy automatically. Press Ctrl+C in the text box.", true);
            }}
          }});
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html, height=44)


@st.dialog("AI Prompt Generator", width="large")
def open_prompt_dialog(
    question: dict[str, Any],
    cell: dict[str, Any],
    current_code: str,
    nonce: int,
) -> None:
    """Display the contextual AI Prompt Generator modal for a single code cell."""
    cell_id = cell["id"]
    cell_label = cell.get("title") or f"Cell {cell_id}"
    exec_status = get_execution_status_label(
        stdout=str(cell.get("stdout") or ""),
        stderr=str(cell.get("stderr") or ""),
        exit_code=cell.get("exit_code"),
        last_run_at=cell.get("last_run_at"),
    )

    st.caption(f"**{cell_label}** · {question.get('title', 'Untitled Question')} · {exec_status}")

    template_keys = [t.key for t in PROMPT_TEMPLATES]
    template_widget_key = f"{_STATE_PREFIX}template_{nonce}"
    instructions_widget_key = f"{_STATE_PREFIX}instructions_{nonce}"
    prompt_widget_key = f"{_STATE_PREFIX}prompt_{nonce}"
    signature_key = f"{_STATE_PREFIX}sig_{nonce}"

    selected_template = st.segmented_control(
        "Choose a prompt template",
        options=template_keys,
        format_func=lambda k: TEMPLATES_BY_KEY[k].label,
        selection_mode="single",
        key=template_widget_key,
    )

    if selected_template is not None:
        st.caption(TEMPLATES_BY_KEY[selected_template].description)
    else:
        st.caption(
            "**Debug**: Fix errors · **Optimize**: Improve efficiency · **Understand**: Learn concepts"
        )

    additional_instructions = st.text_input(
        "Additional instructions (optional)",
        placeholder="e.g., Explain step by step, give me hints first, don't give the full solution...",
        key=instructions_widget_key,
    )

    if selected_template is None:
        st.info("Select **Debug**, **Optimize**, or **Understand** above to generate your prompt.")
        return

    current_signature = (cell_id, selected_template, additional_instructions)
    if st.session_state.get(signature_key) != current_signature:
        context = build_prompt_context_from_records(
            question=question,
            cell=cell,
            current_code=current_code,
            additional_instructions=additional_instructions,
        )
        st.session_state[prompt_widget_key] = build_prompt(selected_template, context)
        st.session_state[signature_key] = current_signature

    edited_prompt = st.text_area(
        _PROMPT_TEXTAREA_LABEL,
        key=prompt_widget_key,
        height=320,
        help="You can review and edit any part of the prompt before copying.",
    )

    def _request_reset() -> None:
        st.session_state.pop(signature_key, None)

    copy_col, reset_col = st.columns([4, 1.3], vertical_alignment="center")
    with copy_col:
        _render_copy_button(edited_prompt, _PROMPT_TEXTAREA_LABEL)
    with reset_col:
        st.button(
            "Reset Prompt",
            key=f"{_STATE_PREFIX}reset_{nonce}",
            on_click=_request_reset,
            use_container_width=True,
        )
