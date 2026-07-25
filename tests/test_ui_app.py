from __future__ import annotations

from streamlit.testing.v1 import AppTest

from src.models import CandidateSet, SearchQuerySet
from src.ui.app import _get_container


def test_app_renders_all_step_controls_without_provider_key(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))

    app = AppTest.from_file("streamlit_app.py").run(timeout=30)

    assert not app.exception
    run_buttons = [
        button
        for button in app.button
        if button.key and button.key.startswith("run_") and not button.key.startswith("run_group_")
    ]
    group_run_buttons = [
        button for button in app.button if button.key and button.key.startswith("run_group_")
    ]
    view_buttons = [
        button for button in app.button if button.key and button.key.startswith("view_")
    ]
    assert [button.key for button in run_buttons] == [
        "run_loading",
        "run_normalization",
        "run_chunking",
        "run_embedding",
        "run_indexing",
        "run_query_processing",
        "run_retrieval",
        "run_reranking",
        "run_context",
        "run_prompt",
        "run_generation",
        "run_citation",
    ]
    assert len(view_buttons) == 12
    assert [button.key for button in group_run_buttons] == [
        "run_group_indexing",
        "run_group_retrieval",
        "run_group_generation",
    ]
    assert [button.label for button in group_run_buttons] == [
        "Run Indexing",
        "Run Retrieval",
        "Run Generation",
    ]
    assert all(button.disabled for button in group_run_buttons)
    assert all(button.disabled for button in run_buttons)
    assert all(button.disabled for button in view_buttons)
    assert [button.label for button in app.button[:2]] == ["Reset pipeline", "Clear cache"]
    assert app.sidebar.header[0].value == "Pipeline"
    assert app.title[0].value == "Modular RAG Visualizer"
    assert len(app.sidebar.expander) == 12
    assert len(app.expander) == 24
    retriever_select = next(select for select in app.selectbox if select.label == "Retriever")
    assert retriever_select.options == ["Dense", "Sparse", "Hybrid"]
    assert retriever_select.value == "Dense"
    assert all(not select.disabled for select in app.selectbox)
    assert all(not value.disabled for value in app.number_input)
    assert all(not value.disabled for value in app.text_input)
    assert {value.key: (value.value, value.min, value.max) for value in app.number_input} == {
        "_recursive_chunk_size_input": (1_200, 100.0, 20_000.0),
        "_recursive_chunk_overlap_input": (150, 0.0, 1_199.0),
        "top_k": (5, 1.0, 50.0),
        "context_max_chunks": (5, 1.0, 50.0),
        "context_max_characters": (12_000, 1_000.0, 200_000.0),
    }
    assert {value.key: value.value for value in app.text_input} == {
        "embedding_model": "text-embedding-3-small",
        "query_text": "",
        "generation_model": "gpt-5.6-luna",
    }

    session = app.session_state.filtered_state
    sidebar_states = {
        key: value for key, value in session.items() if key.startswith("sidebar_step_open_")
    }
    detail_states = {
        key: value for key, value in session.items() if key.startswith("detail_step_open_")
    }
    assert [key for key, value in sidebar_states.items() if value] == ["sidebar_step_open_loading"]
    assert [key for key, value in detail_states.items() if value] == ["detail_step_open_loading"]


def test_chunker_configuration_preserves_strategy_values_and_clamps_overlap(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    _get_container.clear()
    app = AppTest.from_file("streamlit_app.py").run(timeout=30)

    recursive_overlap = next(
        value for value in app.number_input if value.key == "_recursive_chunk_overlap_input"
    )
    recursive_overlap.set_value(1_000).run(timeout=30)
    recursive_size = next(
        value for value in app.number_input if value.key == "_recursive_chunk_size_input"
    )
    recursive_size.set_value(500).run(timeout=30)

    assert app.session_state["recursive_chunk_overlap"] == 499
    chunker_select = next(select for select in app.selectbox if select.label == "Chunker")
    chunker_select.select("Format-aware").run(timeout=30)
    assert app.session_state["format_aware_chunk_size"] == 800
    assert app.session_state["format_aware_chunk_overlap"] == 100
    assert app.session_state["format_aware_min_chunk_size"] == 150

    format_size = next(
        value for value in app.number_input if value.key == "_format_aware_chunk_size_input"
    )
    format_size.set_value(900).run(timeout=30)
    chunker_select = next(select for select in app.selectbox if select.label == "Chunker")
    chunker_select.select("Recursive").run(timeout=30)

    assert app.session_state["recursive_chunk_size"] == 500
    assert app.session_state["recursive_chunk_overlap"] == 499
    assert app.session_state["format_aware_chunk_size"] == 900


def test_clear_cache_button_removes_cache_and_session_outputs(monkeypatch, tmp_path) -> None:
    cache_directory = tmp_path / "cache"
    chroma_directory = tmp_path / "chroma"
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CACHE_DIR", str(cache_directory))
    monkeypatch.setenv("CHROMA_DIR", str(chroma_directory))
    cache_directory.mkdir()
    chroma_directory.mkdir()
    cache_file = cache_directory / "cached.pkl"
    chroma_marker = chroma_directory / "index.bin"
    cache_file.write_bytes(b"cached")
    chroma_marker.write_bytes(b"indexed")
    _get_container.clear()

    app = AppTest.from_file("streamlit_app.py").run(timeout=30)
    app.session_state["generation_result"] = "old result"
    app.session_state["query_text"] = "preserved query"

    clear_button = next(button for button in app.button if button.label == "Clear cache")
    clear_button.click().run(timeout=30)

    assert not app.exception
    assert not cache_file.exists()
    assert chroma_marker.exists()
    assert "generation_result" not in app.session_state.filtered_state
    assert app.session_state["query_text"] == "preserved query"
    assert app.sidebar.success[0].value == "Cleared 1 cache entries."


def test_sparse_retrieval_is_available_without_openai_key(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    _get_container.clear()

    app = AppTest.from_file("streamlit_app.py").run(timeout=30)
    app.session_state["query_set"] = SearchQuerySet(
        original_query="query",
        queries=["query"],
    )
    app.session_state["candidate_set"] = CandidateSet(candidates=[], query="query")
    retriever_select = next(select for select in app.selectbox if select.label == "Retriever")

    retriever_select.select("Sparse").run(timeout=30)

    assert not app.exception
    assert app.session_state["query_set"].queries == ["query"]
    assert "candidate_set" not in app.session_state.filtered_state
    retrieval_button = next(button for button in app.button if button.key == "run_retrieval")
    assert not retrieval_button.disabled

    app.session_state["indexing_result"] = "indexed"
    app.session_state["query_text"] = "query"
    app = app.run(timeout=30)
    retrieval_group_button = next(
        button for button in app.button if button.key == "run_group_retrieval"
    )
    assert not retrieval_group_button.disabled

    retriever_select = next(select for select in app.selectbox if select.label == "Retriever")
    retriever_select.select("Hybrid").run(timeout=30)

    retrieval_button = next(button for button in app.button if button.key == "run_retrieval")
    assert retrieval_button.disabled
    retrieval_group_button = next(
        button for button in app.button if button.key == "run_group_retrieval"
    )
    assert retrieval_group_button.disabled
