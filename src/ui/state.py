from __future__ import annotations

from typing import Any

import streamlit as st

STEP_ORDER = [
    "loading",
    "normalization",
    "chunking",
    "embedding",
    "indexing",
    "query_processing",
    "retrieval",
    "reranking",
    "context",
    "prompt",
    "generation",
    "citation",
]

OUTPUT_KEYS = {
    "loading": "loaded_document",
    "normalization": "normalized_document",
    "chunking": "chunk_set",
    "embedding": "embedding_set",
    "indexing": "indexing_result",
    "query_processing": "query_set",
    "retrieval": "candidate_set",
    "reranking": "reranked_set",
    "context": "selected_context",
    "prompt": "prompt",
    "generation": "answer",
    "citation": "citations",
}

DEFAULT_SELECTED_STEP = "loading"
SIDEBAR_EXPANDER_PREFIX = "sidebar_step_open_"
DETAIL_EXPANDER_PREFIX = "detail_step_open_"


def get_state(key: str, default: Any = None) -> Any:
    return st.session_state.get(key, default)


def set_state(key: str, value: Any) -> None:
    st.session_state[key] = value


def clear_pipeline_state() -> None:
    for key in (
        *OUTPUT_KEYS.values(),
        "generation_result",
        "step_traces",
        "step_errors",
    ):
        st.session_state.pop(key, None)
    reset_expander_state()


def invalidate_from(step: str) -> None:
    start = STEP_ORDER.index(step)
    traces = dict(st.session_state.get("step_traces", {}))
    errors = dict(st.session_state.get("step_errors", {}))
    for downstream_step in STEP_ORDER[start:]:
        st.session_state.pop(OUTPUT_KEYS[downstream_step], None)
        traces.pop(downstream_step, None)
        errors.pop(downstream_step, None)
    st.session_state.pop("generation_result", None)
    st.session_state["step_traces"] = traces
    st.session_state["step_errors"] = errors


def store_step_result(step: str, output: Any, trace: Any) -> None:
    st.session_state[OUTPUT_KEYS[step]] = output
    traces = dict(st.session_state.get("step_traces", {}))
    traces[step] = trace
    st.session_state["step_traces"] = traces
    errors = dict(st.session_state.get("step_errors", {}))
    errors.pop(step, None)
    st.session_state["step_errors"] = errors


def store_step_error(step: str, error: Exception) -> None:
    errors = dict(st.session_state.get("step_errors", {}))
    errors[step] = str(error)
    st.session_state["step_errors"] = errors


def select_step(step: str) -> None:
    if step not in STEP_ORDER:
        raise ValueError(f"Unknown pipeline step: {step}")
    st.session_state["selected_step"] = step


def sidebar_expander_key(step: str) -> str:
    return f"{SIDEBAR_EXPANDER_PREFIX}{step}"


def detail_expander_key(step: str) -> str:
    return f"{DETAIL_EXPANDER_PREFIX}{step}"


def initialize_expander_state() -> None:
    st.session_state.setdefault("selected_step", DEFAULT_SELECTED_STEP)
    for step in STEP_ORDER:
        initially_open = step == DEFAULT_SELECTED_STEP
        st.session_state.setdefault(sidebar_expander_key(step), initially_open)
        st.session_state.setdefault(detail_expander_key(step), initially_open)


def reset_expander_state() -> None:
    st.session_state["selected_step"] = DEFAULT_SELECTED_STEP
    for step in STEP_ORDER:
        initially_open = step == DEFAULT_SELECTED_STEP
        st.session_state[sidebar_expander_key(step)] = initially_open
        st.session_state[detail_expander_key(step)] = initially_open


def focus_detail(step: str) -> None:
    select_step(step)
    for candidate in STEP_ORDER:
        st.session_state[detail_expander_key(candidate)] = candidate == step


def focus_sidebar(step: str) -> None:
    if step not in STEP_ORDER:
        raise ValueError(f"Unknown pipeline step: {step}")
    for candidate in STEP_ORDER:
        st.session_state[sidebar_expander_key(candidate)] = candidate == step
