from __future__ import annotations

import pytest

from src.bootstrap import build_app
from src.m01_indexing.s03_chunking import FormatAwareChunker, RecursiveChunker
from src.m02_retrieval.s01_query_processing import NormalizedQueryProcessor
from src.m02_retrieval.s02_retrieval import DenseRetriever, HybridRetriever, SparseRetriever
from src.settings import Settings


def _settings(tmp_path) -> Settings:
    return Settings(
        openai_api_key=None,
        openai_embedding_model="text-embedding-3-small",
        openai_generation_model="test-generation-model",
        upload_dir=tmp_path / "uploads",
        cache_dir=tmp_path / "cache",
        chroma_dir=tmp_path / "chroma",
    )


@pytest.mark.parametrize(
    ("retriever_name", "retriever_type"),
    [
        ("dense", DenseRetriever),
        ("sparse", SparseRetriever),
        ("hybrid", HybridRetriever),
    ],
)
def test_build_app_selects_retrieval_strategy(
    tmp_path,
    retriever_name: str,
    retriever_type: type,
) -> None:
    container = build_app(
        settings=_settings(tmp_path),
        retriever_name=retriever_name,
    )

    assert isinstance(container.retrieval_pipeline.query_processor, NormalizedQueryProcessor)
    assert isinstance(container.retrieval_pipeline.retriever, retriever_type)


def test_build_app_rejects_unknown_retriever(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unknown retriever"):
        build_app(settings=_settings(tmp_path), retriever_name="unknown")


def test_build_app_wires_runtime_pipeline_configuration(tmp_path) -> None:
    container = build_app(
        settings=_settings(tmp_path),
        chunker_name="recursive",
        chunk_size=1_600,
        chunk_overlap=200,
        embedding_model="custom-embedding-model",
        context_max_chunks=8,
        context_max_characters=24_000,
        generation_model="custom-generation-model",
    )

    chunker = container.indexing_pipeline.chunker
    context_builder = container.retrieval_pipeline.context_builder
    generator = container.generation_pipeline.generator
    assert isinstance(chunker, RecursiveChunker)
    assert (chunker.chunk_size, chunker.chunk_overlap) == (1_600, 200)
    assert container.indexing_pipeline.embedder.model == "custom-embedding-model"
    assert (context_builder.max_chunks, context_builder.max_characters) == (8, 24_000)
    assert generator.model == "custom-generation-model"
    assert container.settings.openai_embedding_model == "custom-embedding-model"
    assert container.settings.openai_generation_model == "custom-generation-model"


def test_build_app_isolates_chroma_collections_by_embedding_model(tmp_path) -> None:
    first = build_app(
        settings=_settings(tmp_path),
        embedding_model="embedding-model-a",
    )
    same_model = build_app(
        settings=_settings(tmp_path),
        embedding_model="embedding-model-a",
    )
    different_model = build_app(
        settings=_settings(tmp_path),
        embedding_model="embedding-model-b",
    )

    first_name = first.indexing_pipeline.index.collection_name
    assert same_model.indexing_pipeline.index.collection_name == first_name
    assert different_model.indexing_pipeline.index.collection_name != first_name


def test_build_app_wires_format_aware_minimum_chunk_size(tmp_path) -> None:
    container = build_app(
        settings=_settings(tmp_path),
        chunker_name="format_aware",
        chunk_size=900,
        chunk_overlap=125,
        min_chunk_size=175,
    )

    chunker = container.indexing_pipeline.chunker
    assert isinstance(chunker, FormatAwareChunker)
    assert (chunker.chunk_size, chunker.chunk_overlap, chunker.min_chunk_size) == (
        900,
        125,
        175,
    )
