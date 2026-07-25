from __future__ import annotations

from src.m01_indexing.pipeline import IndexingPipeline
from src.m01_indexing.s02_normalization import DefaultNormalizer
from src.m01_indexing.s03_chunking import RecursiveChunker
from src.models import (
    DocumentSource,
    EmbeddingRecord,
    EmbeddingSet,
    IndexingResult,
    StructuredDocument,
    create_block_document,
    get_document_id,
    get_unit_id,
)
from src.orchestration import LocalCache, StepExecutor


class Loader:
    name = "fake_loader"
    version = "1"

    def load(self, source: DocumentSource) -> StructuredDocument:
        return StructuredDocument(
            document_id=source.document_id,
            loader=self.name,
            blocks=[
                create_block_document(
                    block_id="block",
                    document_id=source.document_id,
                    content="Test content for indexing.",
                )
            ],
        )


class Embedder:
    name = "fake_embedder"
    version = "1"

    def embed(self, request) -> EmbeddingSet:
        return EmbeddingSet(
            records=[
                EmbeddingRecord(chunk_id=get_unit_id(chunk), vector=[1.0, 0.0])
                for chunk in request.chunk_set.chunks
            ],
            model="fake",
            dimensions=2,
        )

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0]


class Index:
    name = "fake_index"
    version = "1"

    def __init__(self) -> None:
        self.valid = True
        self.writes = 0

    def write(self, chunks, embeddings) -> IndexingResult:
        self.writes += 1
        return IndexingResult(
            "test",
            get_document_id(chunks.chunks[0]),
            len(chunks.chunks),
        )

    def search(self, vector, top_k):
        return []

    def is_valid(self, result: IndexingResult) -> bool:
        return self.valid


def test_indexing_pipeline_runs_typed_steps_and_reuses_cache(tmp_path) -> None:
    index = Index()
    pipeline = IndexingPipeline(
        loader=Loader(),
        normalizer=DefaultNormalizer(),
        chunker=RecursiveChunker(),
        embedder=Embedder(),
        index=index,
        executor=StepExecutor(LocalCache(tmp_path / "cache")),
    )
    source = DocumentSource("doc", tmp_path / "unused.pdf", "unused.pdf", "application/pdf")

    first = pipeline.run(source)
    second = pipeline.run(source)

    assert first.output.chunk_count == 1
    assert [trace.step for trace in first.traces] == [
        "loading",
        "normalization",
        "chunking",
        "embedding",
        "indexing",
    ]
    assert all(trace.cache_hit for trace in second.traces)
    assert index.writes == 1

    index.valid = False
    third = pipeline.run(source)
    assert third.traces[-1].cache_hit is False
    assert index.writes == 2
