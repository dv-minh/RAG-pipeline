from __future__ import annotations

from src.m02_retrieval.pipeline import RetrievalPipeline
from src.m02_retrieval.s01_query_processing import IdentityQueryProcessor
from src.m02_retrieval.s02_retrieval import DenseRetriever
from src.m02_retrieval.s03_reranking import NoOpReranker
from src.m02_retrieval.s04_context import DefaultContextBuilder
from src.models import (
    CandidateSet,
    RetrievalCandidate,
    RetrievalRequest,
    SearchHit,
    create_chunk_document,
    get_unit_id,
)
from src.orchestration import LocalCache, StepExecutor


class Embedder:
    def embed_query(self, query: str) -> list[float]:
        return [float(len(query))]


class Index:
    def search(self, vector, top_k):
        return [
            SearchHit(
                chunk=create_chunk_document(
                    chunk_id="chunk-1",
                    document_id="doc",
                    content="Relevant context",
                    index=0,
                    source_block_ids=["block-1"],
                    strategy="test",
                    metadata={"page_numbers": [3]},
                ),
                score=0.9,
            )
        ]


def test_retrieval_pipeline_exposes_each_step(tmp_path) -> None:
    pipeline = RetrievalPipeline(
        query_processor=IdentityQueryProcessor(),
        retriever=DenseRetriever(Embedder(), Index()),
        reranker=NoOpReranker(),
        context_builder=DefaultContextBuilder(),
        executor=StepExecutor(LocalCache(tmp_path)),
    )

    result = pipeline.run(RetrievalRequest(query="What is relevant?", top_k=3))

    assert result.output.query == "What is relevant?"
    assert [get_unit_id(chunk) for chunk in result.output.chunks] == ["chunk-1"]
    assert [trace.step for trace in result.traces] == [
        "query_processing",
        "retrieval",
        "reranking",
        "context",
    ]
    assert all(trace.cache_hit is False for trace in result.traces)


def test_context_builder_skips_an_oversized_first_candidate() -> None:
    oversized = create_chunk_document(
        chunk_id="oversized",
        document_id="doc",
        content="x" * 11,
        index=0,
        source_block_ids=["block-1"],
        strategy="test",
    )
    fitting = create_chunk_document(
        chunk_id="fitting",
        document_id="doc",
        content="fits",
        index=1,
        source_block_ids=["block-2"],
        strategy="test",
    )
    candidates = CandidateSet(
        candidates=[
            RetrievalCandidate(chunk=oversized, score=1.0, source="test"),
            RetrievalCandidate(chunk=fitting, score=0.9, source="test"),
        ],
        query="query",
    )

    context = DefaultContextBuilder(max_chunks=2, max_characters=10).build(candidates)

    assert [get_unit_id(chunk) for chunk in context.chunks] == ["fitting"]
    assert context.metadata["character_count"] == len(fitting.page_content)
