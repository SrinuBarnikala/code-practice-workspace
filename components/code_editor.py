from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component

from services.completion_service import CompletionServer, start_completion_server

_FRONTEND_DIR = (Path(__file__).resolve().parent / "monaco_frontend").resolve()
_monaco_component = declare_component("python_monaco_editor", path=str(_FRONTEND_DIR))


@st.cache_resource
def _get_completion_server() -> CompletionServer:
    """Start the local Jedi completion server once per Streamlit process."""
    return start_completion_server()


def compute_editor_bounds(is_maximized: bool = False) -> tuple[int, int]:
    """Return (min_height_px, max_height_px) for content-aware editor sizing.

    Empty cells stay compact (~2 lines, 52px) with zero extra scroll space,
    and grow live with the code up to the mode's max height.
    """
    if is_maximized:
        return (52, 680)
    return (52, 420)


def render_code_editor(
    cell_id: int,
    saved_code: str,
    is_maximized: bool = False,
    theme: str = "vs-dark",
) -> str:
    """Render an independent, content-sized Monaco Python editor for a code cell.

    Uses a stable per-cell component key and keeps the initial `value` prop
    stable while mounted so Monaco never resets the cursor during reruns.
    """
    init_key = f"_monaco_init_{cell_id}"
    editor_key = f"monaco_cell_{cell_id}"

    if init_key not in st.session_state:
        st.session_state[init_key] = saved_code

    min_height, max_height = compute_editor_bounds(is_maximized=is_maximized)
    completion_server = _get_completion_server()

    returned = _monaco_component(
        value=st.session_state[init_key],
        language="python",
        theme=theme,
        minHeight=min_height,
        maxHeight=max_height,
        completionUrl=completion_server.url,
        completionToken=completion_server.token,
        key=editor_key,
        default=st.session_state[init_key],
    )

    if returned is None:
        return saved_code
    return str(returned)


def cleanup_unmounted_editor_state(active_cell_ids: set[int]) -> None:
    """Drop cached initial values for cells not currently mounted.

    Ensures that returning to another question always reloads its latest code
    fresh from SQLite.
    """
    prefix = "_monaco_init_"
    stale_keys = []
    for key in st.session_state.keys():
        if isinstance(key, str) and key.startswith(prefix):
            try:
                cid = int(key[len(prefix) :])
            except ValueError:
                continue
            if cid not in active_cell_ids:
                stale_keys.append(key)

    for key in stale_keys:
        del st.session_state[key]
