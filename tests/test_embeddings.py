from __future__ import annotations

import pytest

from src.m01_indexing.s04_embedding import OpenAIEmbedder
from src.models import ChunkSet, EmbeddingRequest, create_chunk_document


class FakeEmbeddings:
    def __init__(self, document_vectors: list[list[float]] | None = None) -> None:
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []
        self.document_vectors = document_vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(texts)
        if self.document_vectors is not None:
            return self.document_vectors
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return [float(len(text)), 1.0]


def test_openai_embedder_adds_heading_context_without_mutating_chunk_content() -> None:
    embeddings = FakeEmbeddings()
    embedder = OpenAIEmbedder(embeddings, "test-model")
    chunks = [
        create_chunk_document(
            chunk_id="with-headings",
            document_id="doc",
            content="Original Markdown content.",
            index=0,
            source_block_ids=["block"],
            strategy="format_aware",
            metadata={
                "heading_path": ["Chapter"],
                "section_heading_paths": [
                    ["Chapter", "Architecture"],
                    ["Chapter", "Backbone"],
                ],
            },
        ),
        create_chunk_document(
            chunk_id="without-headings",
            document_id="doc",
            content="Plain content.",
            index=1,
            source_block_ids=["block"],
            strategy="format_aware",
        ),
    ]

    result = embedder.embed(EmbeddingRequest(ChunkSet(chunks=chunks, strategy="format_aware")))

    assert embeddings.document_calls == [
        [
            ("Chapter > Architecture\nChapter > Backbone\n\nOriginal Markdown content."),
            "Plain content.",
        ]
    ]
    assert [record.chunk_id for record in result.records] == [
        "with-headings",
        "without-headings",
    ]
    assert result.model == "test-model"
    assert result.dimensions == 2
    assert result.metadata == {"batch_size": 100}
    assert chunks[0].page_content == "Original Markdown content."


def test_openai_embedder_falls_back_to_heading_path() -> None:
    chunk = create_chunk_document(
        chunk_id="legacy",
        document_id="doc",
        content="Legacy content.",
        index=0,
        source_block_ids=["block"],
        strategy="format_aware",
        metadata={"heading_path": ["Chapter", "Legacy"]},
    )

    assert OpenAIEmbedder._embedding_text(chunk) == ("Chapter > Legacy\n\nLegacy content.")


def test_openai_embedder_skips_provider_for_empty_chunk_set() -> None:
    embeddings = FakeEmbeddings()
    embedder = OpenAIEmbedder(embeddings, "test-model")

    result = embedder.embed(EmbeddingRequest(ChunkSet(chunks=[], strategy="recursive")))

    assert result.records == []
    assert result.dimensions == 0
    assert embeddings.document_calls == []


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        ([[1.0, 2.0]], "different number"),
        ([[], []], "empty embedding vector"),
        ([[1.0], [1.0, 2.0]], "inconsistent dimensions"),
    ],
)
def test_openai_embedder_rejects_invalid_provider_output(
    vectors: list[list[float]],
    message: str,
) -> None:
    embeddings = FakeEmbeddings(vectors)
    embedder = OpenAIEmbedder(embeddings, "test-model")
    chunks = [
        create_chunk_document(
            chunk_id=f"chunk-{index}",
            document_id="doc",
            content=f"Content {index}",
            index=index,
            source_block_ids=["block"],
            strategy="recursive",
        )
        for index in range(2)
    ]

    with pytest.raises(ValueError, match=message):
        embedder.embed(EmbeddingRequest(ChunkSet(chunks=chunks, strategy="recursive")))


def test_openai_embedder_uses_same_provider_for_query_embeddings() -> None:
    embeddings = FakeEmbeddings()
    embedder = OpenAIEmbedder(embeddings, "test-model")

    assert embedder.embed_query("search query") == [12.0, 1.0]
    assert embeddings.query_calls == ["search query"]
    with pytest.raises(ValueError, match="must not be empty"):
        embedder.embed_query("   ")
