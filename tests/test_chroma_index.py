from __future__ import annotations

import math

import pytest

from src.m01_indexing.s05_indexing import ChromaIndex
from src.models import ChunkSet, EmbeddingRecord, EmbeddingSet, create_chunk_document


def test_chroma_round_trip_preserves_canonical_chunk(tmp_path) -> None:
    index = ChromaIndex(tmp_path, "test_collection")
    chunk = create_chunk_document(
        chunk_id="chunk",
        document_id="doc",
        content="Stored content",
        index=0,
        source_block_ids=["block"],
        strategy="test",
        metadata={
            "page_numbers": [1],
            "heading_path": ["Title"],
            "section_heading_paths": [["Title"], ["Title", "Details"]],
            "chunk_settings": {"size": 800, "overlap": 100},
        },
    )
    chunks = ChunkSet(chunks=[chunk], strategy="test")
    embeddings = EmbeddingSet(
        records=[EmbeddingRecord(chunk_id="chunk", vector=[1.0, 0.0])],
        model="fake",
        dimensions=2,
    )

    result = index.write(chunks, embeddings)
    hits = index.search([1.0, 0.0], top_k=1)

    assert result.chunk_count == 1
    assert index.is_valid(result)
    assert hits[0].chunk == chunk
    assert hits[0].score == 1.0


def test_chroma_persists_records_across_index_instances(tmp_path) -> None:
    chunk = create_chunk_document(
        chunk_id="chunk",
        document_id="doc",
        content="Persistent content",
        index=0,
        source_block_ids=["block"],
        strategy="test",
    )
    writer = ChromaIndex(tmp_path, "test_collection")
    writer.write(
        ChunkSet(chunks=[chunk], strategy="test"),
        EmbeddingSet(
            records=[EmbeddingRecord(chunk_id="chunk", vector=[1.0, 0.0])],
            model="fake",
            dimensions=2,
        ),
    )

    reader = ChromaIndex(tmp_path, "test_collection")

    assert reader.search([1.0, 0.0], top_k=1)[0].chunk == chunk


def test_chroma_lists_canonical_chunks_in_deterministic_order(tmp_path) -> None:
    index = ChromaIndex(tmp_path, "test_collection")
    later = create_chunk_document(
        chunk_id="later",
        document_id="document-b",
        content="Later",
        index=1,
        source_block_ids=["block-b"],
        strategy="test",
    )
    earlier = create_chunk_document(
        chunk_id="earlier",
        document_id="document-a",
        content="Earlier",
        index=0,
        source_block_ids=["block-a"],
        strategy="test",
    )
    for chunk, vector in ((later, [0.0, 1.0]), (earlier, [1.0, 0.0])):
        index.write(
            ChunkSet(chunks=[chunk], strategy="test"),
            EmbeddingSet(
                records=[EmbeddingRecord(chunk_id=chunk.id or "", vector=vector)],
                model="fake",
                dimensions=2,
            ),
        )

    assert index.list_chunks() == [earlier, later]


def test_chroma_lists_empty_collection_without_error(tmp_path) -> None:
    assert ChromaIndex(tmp_path, "missing_collection").list_chunks() == []


def test_chroma_list_chunks_rejects_missing_canonical_payload(tmp_path) -> None:
    index = ChromaIndex(tmp_path, "test_collection")
    collection = index.client.get_or_create_collection(
        name="test_collection",
        metadata={"hnsw:space": "cosine"},
    )
    collection.upsert(
        ids=["chunk"],
        embeddings=[[1.0, 0.0]],
        documents=["Content"],
        metadatas=[{"document_id": "doc"}],
    )

    with pytest.raises(ValueError, match="missing canonical chunk data"):
        index.list_chunks()


def test_chroma_reindex_replaces_records_for_the_same_document(tmp_path) -> None:
    index = ChromaIndex(tmp_path, "test_collection")
    first_chunks = [
        create_chunk_document(
            chunk_id=f"old-{item}",
            document_id="doc",
            content=f"Old content {item}",
            index=item,
            source_block_ids=[f"block-{item}"],
            strategy="test",
        )
        for item in range(2)
    ]
    first_result = index.write(
        ChunkSet(chunks=first_chunks, strategy="test"),
        EmbeddingSet(
            records=[
                EmbeddingRecord(chunk_id="old-0", vector=[1.0, 0.0]),
                EmbeddingRecord(chunk_id="old-1", vector=[0.0, 1.0]),
            ],
            model="fake",
            dimensions=2,
        ),
    )
    replacement = create_chunk_document(
        chunk_id="new-0",
        document_id="doc",
        content="Replacement content",
        index=0,
        source_block_ids=["block-new"],
        strategy="test",
    )

    second_result = index.write(
        ChunkSet(chunks=[replacement], strategy="test"),
        EmbeddingSet(
            records=[EmbeddingRecord(chunk_id="new-0", vector=[1.0, 0.0])],
            model="fake",
            dimensions=2,
        ),
    )

    assert not index.is_valid(first_result)
    assert index.is_valid(second_result)
    assert index.search([1.0, 0.0], top_k=10)[0].chunk == replacement


def test_chroma_cache_validation_rejects_extra_document_records(tmp_path) -> None:
    index = ChromaIndex(tmp_path, "test_collection")
    shared = create_chunk_document(
        chunk_id="shared",
        document_id="doc",
        content="Shared content",
        index=0,
        source_block_ids=["block-shared"],
        strategy="test",
    )
    cached_result = index.write(
        ChunkSet(chunks=[shared], strategy="test"),
        EmbeddingSet(
            records=[EmbeddingRecord(chunk_id="shared", vector=[1.0, 0.0])],
            model="fake",
            dimensions=2,
        ),
    )
    extra = create_chunk_document(
        chunk_id="extra",
        document_id="doc",
        content="Extra content",
        index=1,
        source_block_ids=["block-extra"],
        strategy="test",
    )
    index.write(
        ChunkSet(chunks=[shared, extra], strategy="test"),
        EmbeddingSet(
            records=[
                EmbeddingRecord(chunk_id="shared", vector=[1.0, 0.0]),
                EmbeddingRecord(chunk_id="extra", vector=[0.0, 1.0]),
            ],
            model="fake",
            dimensions=2,
        ),
    )

    assert not index.is_valid(cached_result)


def test_chroma_empty_reindex_removes_existing_document_records(tmp_path) -> None:
    index = ChromaIndex(tmp_path, "test_collection")
    chunk = create_chunk_document(
        chunk_id="chunk",
        document_id="doc",
        content="Content",
        index=0,
        source_block_ids=["block"],
        strategy="test",
    )
    first_result = index.write(
        ChunkSet(chunks=[chunk], strategy="test"),
        EmbeddingSet(
            records=[EmbeddingRecord(chunk_id="chunk", vector=[1.0, 0.0])],
            model="fake",
            dimensions=2,
        ),
    )

    empty_result = index.write(
        ChunkSet(chunks=[], strategy="test", metadata={"document_id": "doc"}),
        EmbeddingSet(records=[], model="fake", dimensions=0),
    )

    assert not index.is_valid(first_result)
    assert index.is_valid(empty_result)
    assert index.search([1.0, 0.0], top_k=1) == []


@pytest.mark.parametrize(
    ("chunks", "embeddings", "message"),
    [
        (
            ChunkSet(chunks=[], strategy="test"),
            EmbeddingSet(records=[], model="fake", dimensions=0),
            "must include a document_id",
        ),
        (
            ChunkSet(
                chunks=[
                    create_chunk_document(
                        chunk_id="chunk",
                        document_id="doc",
                        content="Content",
                        index=0,
                        source_block_ids=["block"],
                        strategy="test",
                    )
                ],
                strategy="test",
            ),
            EmbeddingSet(records=[], model="fake", dimensions=2),
            "one-to-one mapping",
        ),
        (
            ChunkSet(
                chunks=[
                    create_chunk_document(
                        chunk_id="chunk",
                        document_id="doc",
                        content="Content",
                        index=0,
                        source_block_ids=["block"],
                        strategy="test",
                    )
                ],
                strategy="test",
            ),
            EmbeddingSet(
                records=[EmbeddingRecord(chunk_id="chunk", vector=[math.nan, 0.0])],
                model="fake",
                dimensions=2,
            ),
            "finite values",
        ),
    ],
)
def test_chroma_rejects_invalid_index_inputs(
    tmp_path,
    chunks: ChunkSet,
    embeddings: EmbeddingSet,
    message: str,
) -> None:
    index = ChromaIndex(tmp_path, "test_collection")

    with pytest.raises(ValueError, match=message):
        index.write(chunks, embeddings)


def test_chroma_cache_validation_checks_collection_model_and_dimensions(tmp_path) -> None:
    index = ChromaIndex(tmp_path, "test_collection")
    chunk = create_chunk_document(
        chunk_id="chunk",
        document_id="doc",
        content="Content",
        index=0,
        source_block_ids=["block"],
        strategy="test",
    )
    result = index.write(
        ChunkSet(chunks=[chunk], strategy="test"),
        EmbeddingSet(
            records=[EmbeddingRecord(chunk_id="chunk", vector=[1.0, 0.0])],
            model="fake",
            dimensions=2,
        ),
    )

    result.metadata["embedding_model"] = "different"
    assert not index.is_valid(result)

    result.metadata["embedding_model"] = "fake"
    result.metadata["dimensions"] = 3
    assert not index.is_valid(result)

    result.metadata["dimensions"] = 2
    result.collection_name = "different_collection"
    assert not index.is_valid(result)


@pytest.mark.parametrize(
    ("vector", "top_k", "message"),
    [
        ([], 1, "must not be empty"),
        ([math.inf, 0.0], 1, "finite values"),
        ([1.0, 0.0], 0, "greater than zero"),
    ],
)
def test_chroma_rejects_invalid_search_inputs(
    tmp_path,
    vector: list[float],
    top_k: int,
    message: str,
) -> None:
    index = ChromaIndex(tmp_path, "test_collection")

    with pytest.raises(ValueError, match=message):
        index.search(vector, top_k)
