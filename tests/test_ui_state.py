from __future__ import annotations

from types import SimpleNamespace

from src.ui import state


def test_invalidate_from_removes_only_current_and_downstream(monkeypatch) -> None:
    session = {
        "loaded_document": "loaded",
        "normalized_document": "normalized",
        "chunk_set": "chunks",
        "embedding_set": "embeddings",
        "step_traces": {
            "loading": "load trace",
            "normalization": "normalize trace",
            "chunking": "chunk trace",
        },
        "step_errors": {"chunking": "old error"},
    }
    monkeypatch.setattr(state, "st", SimpleNamespace(session_state=session))

    state.invalidate_from("chunking")

    assert session["loaded_document"] == "loaded"
    assert session["normalized_document"] == "normalized"
    assert "chunk_set" not in session
    assert "embedding_set" not in session
    assert session["step_traces"] == {
        "loading": "load trace",
        "normalization": "normalize trace",
    }
    assert session["step_errors"] == {}


def test_clear_pipeline_state_resets_selected_step(monkeypatch) -> None:
    session = {
        "loaded_document": "loaded",
        "generation_result": "result",
        "selected_step": "generation",
    }
    monkeypatch.setattr(state, "st", SimpleNamespace(session_state=session))

    state.clear_pipeline_state()

    assert "loaded_document" not in session
    assert "generation_result" not in session
    assert session["selected_step"] == "loading"
    assert session[state.sidebar_expander_key("loading")]
    assert session[state.detail_expander_key("loading")]
    assert not session[state.sidebar_expander_key("generation")]
    assert not session[state.detail_expander_key("generation")]


def test_select_step_stores_known_step(monkeypatch) -> None:
    session = {}
    monkeypatch.setattr(state, "st", SimpleNamespace(session_state=session))

    state.select_step("context")

    assert session["selected_step"] == "context"


def test_focus_detail_opens_only_target(monkeypatch) -> None:
    session = {}
    monkeypatch.setattr(state, "st", SimpleNamespace(session_state=session))
    state.initialize_expander_state()

    state.focus_detail("context")

    assert session["selected_step"] == "context"
    assert session[state.detail_expander_key("context")]
    assert all(
        not session[state.detail_expander_key(step)]
        for step in state.STEP_ORDER
        if step != "context"
    )


def test_initialize_expander_state_preserves_current_sidebar_step(monkeypatch) -> None:
    session = {
        state.sidebar_expander_key("loading"): False,
        state.sidebar_expander_key("chunking"): True,
    }
    monkeypatch.setattr(state, "st", SimpleNamespace(session_state=session))

    state.initialize_expander_state()

    state.initialize_expander_state()

    assert not session[state.sidebar_expander_key("loading")]
    assert session[state.sidebar_expander_key("chunking")]
    assert not session[state.sidebar_expander_key("normalization")]
