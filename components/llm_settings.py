from __future__ import annotations

import streamlit as st

from services import question_service as qs
from services.llm.base_provider import LLMAPIError, LLMConfigurationError, LLMError
from services.llm.model_registry import (
    get_models_for_provider,
    get_provider_spec,
    is_api_key_configured,
    list_providers,
    validate_model_for_provider,
)
from services.llm.provider_factory import discover_provider_models

_CUSTOM_MODEL_OPTION = "__custom__"
_STATE_PROVIDER = "llm_provider"
_STATE_MODEL = "llm_model"
_STATE_DISCOVERED_PREFIX = "_llm_discovered_models_"


def get_active_llm_selection() -> tuple[str, str]:
    """Return the active (provider, model) from session state, restoring from SQLite once."""
    if _STATE_PROVIDER not in st.session_state or _STATE_MODEL not in st.session_state:
        provider, model = qs.get_llm_settings()
        st.session_state[_STATE_PROVIDER] = provider
        st.session_state[_STATE_MODEL] = model
    return str(st.session_state[_STATE_PROVIDER]), str(st.session_state[_STATE_MODEL])


def render_llm_settings_sidebar() -> tuple[str, str]:
    """Render the sidebar LLM Settings expander and persist provider/model selection."""
    current_provider, current_model = get_active_llm_selection()
    providers = list_providers()
    provider_names = [p.name for p in providers]
    provider_labels = {p.name: p.label for p in providers}

    with st.expander("LLM Settings", expanded=False):
        selected_provider = st.selectbox(
            "Provider",
            options=provider_names,
            index=provider_names.index(current_provider) if current_provider in provider_names else 0,
            format_func=lambda name: provider_labels[name],
            key="llm_provider_select",
        )

        spec = get_provider_spec(selected_provider)

        # If provider changed, switch to that provider's default model if current model is incompatible.
        if selected_provider != current_provider:
            try:
                next_model = validate_model_for_provider(
                    selected_provider,
                    current_model,
                    allow_custom=True,
                )
            except LLMConfigurationError:
                next_model = spec.default_model
            qs.set_llm_settings(selected_provider, next_model)
            st.session_state[_STATE_PROVIDER] = selected_provider
            st.session_state[_STATE_MODEL] = next_model
            current_provider = selected_provider
            current_model = next_model

        # API Key Status (never displays or logs the key; never silently switches provider).
        has_key = is_api_key_configured(selected_provider)
        if has_key:
            st.success(f"{spec.label} API key configured (`{spec.api_key_env}`)")
        else:
            st.warning(
                f"{spec.label} API key not found. Set `{spec.api_key_env}` in your "
                f"environment or local `.env` file."
            )

        # Merge registry models + any optional live-discovered models for this provider.
        discovered_key = f"{_STATE_DISCOVERED_PREFIX}{selected_provider}"
        discovered_ids: list[str] = list(st.session_state.get(discovered_key, []))
        model_specs = get_models_for_provider(
            selected_provider,
            discovered_models=discovered_ids,
        )
        model_ids = [m.id for m in model_specs]
        model_labels = {m.id: m.label for m in model_specs}

        options = [*model_ids, _CUSTOM_MODEL_OPTION]
        is_current_custom = current_model not in model_ids
        default_option = _CUSTOM_MODEL_OPTION if is_current_custom else current_model

        selected_option = st.selectbox(
            "Model",
            options=options,
            index=options.index(default_option) if default_option in options else 0,
            format_func=lambda opt: (
                "Custom model ID..." if opt == _CUSTOM_MODEL_OPTION else model_labels.get(opt, opt)
            ),
            key=f"llm_model_select_{selected_provider}",
        )

        if selected_option == _CUSTOM_MODEL_OPTION:
            custom_key = f"llm_custom_model_input_{selected_provider}"
            if custom_key not in st.session_state:
                st.session_state[custom_key] = current_model if is_current_custom else ""
            custom_raw = st.text_input(
                "Custom model ID",
                key=custom_key,
                placeholder=f"e.g. {spec.default_model}",
                help="Enter a valid API model ID supported by the selected provider.",
            ).strip()

            if custom_raw and custom_raw != current_model:
                try:
                    validated = validate_model_for_provider(
                        selected_provider,
                        custom_raw,
                        allow_custom=True,
                    )
                    qs.set_llm_settings(selected_provider, validated)
                    st.session_state[_STATE_PROVIDER] = selected_provider
                    st.session_state[_STATE_MODEL] = validated
                    current_model = validated
                except LLMConfigurationError as exc:
                    st.error(str(exc))
            elif not custom_raw:
                st.caption(f"Enter a custom {spec.label} model ID to apply.")
        else:
            if selected_option != current_model:
                qs.set_llm_settings(selected_provider, selected_option)
                st.session_state[_STATE_PROVIDER] = selected_provider
                st.session_state[_STATE_MODEL] = selected_option
                current_model = selected_option

        # Optional live model discovery button (only makes an API call when explicitly clicked).
        if st.button(
            "Refresh Models",
            key=f"llm_discover_models_{selected_provider}",
            disabled=not has_key,
            use_container_width=True,
            help=f"Query {spec.label}'s /models API to discover additional available models.",
        ):
            try:
                found = discover_provider_models(selected_provider)
                st.session_state[discovered_key] = found
                st.caption(f"Discovered {len(found)} model(s) from {spec.label}.")
                st.rerun()
            except (LLMConfigurationError, LLMAPIError, LLMError) as exc:
                st.error(str(exc))

        st.caption(f"Active: **{spec.label}** · `{current_model}`")

    return current_provider, current_model
