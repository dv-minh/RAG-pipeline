from __future__ import annotations

from dataclasses import dataclass

from src.models import create_chunk_document
from src.orchestration import LocalCache, StepExecutor, build_fingerprint


@dataclass
class Component:
    name: str = "component"
    version: str = "1"


def test_fingerprint_is_deterministic_for_mapping_order() -> None:
    first = build_fingerprint(
        step="test",
        implementation="fake",
        version="1",
        input_value={"a": 1, "b": [2, 3]},
    )
    second = build_fingerprint(
        step="test",
        implementation="fake",
        version="1",
        input_value={"b": [2, 3], "a": 1},
    )
    assert first == second


def test_fingerprint_canonicalizes_langchain_document_metadata_order() -> None:
    first_document = create_chunk_document(
        chunk_id="chunk-1",
        document_id="document-1",
        content="Canonical content",
        index=0,
        source_block_ids=["block-1"],
        strategy="recursive",
        metadata={"page_numbers": [1], "settings": {"size": 800, "overlap": 100}},
    )
    second_document = first_document.model_copy(
        update={
            "metadata": {
                "settings": {"overlap": 100, "size": 800},
                "page_numbers": [1],
                "strategy": "recursive",
                "source_block_ids": ["block-1"],
                "chunk_index": 0,
                "unit_type": "chunk",
                "document_id": "document-1",
            }
        }
    )

    first = build_fingerprint(
        step="chunking",
        implementation="recursive",
        version="2",
        input_value=first_document,
    )
    second = build_fingerprint(
        step="chunking",
        implementation="recursive",
        version="2",
        input_value=second_document,
    )

    assert first == second


def test_fingerprint_changes_when_component_version_changes() -> None:
    first = build_fingerprint(
        step="loading",
        implementation="marker_pdf",
        version="3",
        input_value={"document_id": "document-1"},
    )
    second = build_fingerprint(
        step="loading",
        implementation="marker_pdf",
        version="4",
        input_value={"document_id": "document-1"},
    )

    assert first != second


def test_fingerprint_changes_when_component_configuration_changes() -> None:
    first = build_fingerprint(
        step="chunking",
        implementation="recursive",
        version="2",
        input_value={"document_id": "document-1"},
        configuration={"chunk_size": 1_200, "chunk_overlap": 150},
    )
    second = build_fingerprint(
        step="chunking",
        implementation="recursive",
        version="2",
        input_value={"document_id": "document-1"},
        configuration={"chunk_overlap": 150, "chunk_size": 800},
    )

    assert first != second


def test_local_cache_round_trip(tmp_path) -> None:
    cache = LocalCache(tmp_path)
    cache.set("key", {"value": 42})
    assert cache.get("key") == {"value": 42}
    assert cache.get("missing") is None


def test_local_cache_clear_removes_owned_artifacts_only(tmp_path) -> None:
    cache_directory = tmp_path / "cache"
    chroma_directory = tmp_path / "chroma"
    cache = LocalCache(cache_directory)
    cache.set("key", {"value": 42})
    (cache_directory / "interrupted.tmp").write_text("temporary", encoding="utf-8")
    (cache_directory / "notes.txt").write_text("keep", encoding="utf-8")
    chroma_directory.mkdir()
    chroma_marker = chroma_directory / "index.bin"
    chroma_marker.write_text("keep", encoding="utf-8")

    assert cache.clear() == 2
    assert cache.clear() == 0
    assert (cache_directory / "notes.txt").exists()
    assert chroma_marker.exists()


def test_step_executor_uses_and_validates_cache(tmp_path) -> None:
    executor = StepExecutor(LocalCache(tmp_path))
    calls = 0

    def action(value: int) -> int:
        nonlocal calls
        calls += 1
        return value * 2

    output, first_trace = executor.execute(
        step="double",
        component=Component(),
        input_value=4,
        action=action,
    )
    cached_output, cached_trace = executor.execute(
        step="double",
        component=Component(),
        input_value=4,
        action=action,
    )
    refreshed_output, refreshed_trace = executor.execute(
        step="double",
        component=Component(),
        input_value=4,
        action=action,
        validate_cached=lambda _: False,
    )

    assert output == cached_output == refreshed_output == 8
    assert calls == 2
    assert first_trace.cache_hit is False
    assert cached_trace.cache_hit is True
    assert refreshed_trace.cache_hit is False


def test_step_executor_uses_configuration_in_cache_and_trace(tmp_path) -> None:
    executor = StepExecutor(LocalCache(tmp_path))
    calls = 0

    def action(value: int) -> int:
        nonlocal calls
        calls += 1
        return value * 2

    _, first_trace = executor.execute(
        step="double",
        component=Component(),
        input_value=4,
        action=action,
        configuration={"size": 800},
    )
    _, cached_trace = executor.execute(
        step="double",
        component=Component(),
        input_value=4,
        action=action,
        configuration={"size": 800},
    )
    _, changed_trace = executor.execute(
        step="double",
        component=Component(),
        input_value=4,
        action=action,
        configuration={"size": 1_200},
    )

    assert calls == 2
    assert first_trace.cache_hit is False
    assert cached_trace.cache_hit is True
    assert changed_trace.cache_hit is False
    assert first_trace.metadata["configuration"] == {"size": 800}
