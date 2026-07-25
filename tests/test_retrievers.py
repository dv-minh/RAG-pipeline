from __future__ import annotations

import pytest

from src.m02_retrieval.s02_retrieval import (
    DenseRetriever,
    HybridRetriever,
    SparseRetriever,
    tokenize_for_sparse,
)
from src.models import (
    CandidateSet,
    RetrievalCandidate,
    SearchHit,
    SearchQuerySet,
    create_chunk_document,
    get_unit_id,
)


def _chunk(chunk_id: str, content: str, index: int = 0):
    return create_chunk_document(
        chunk_id=chunk_id,
        document_id="doc",
        content=content,
        index=index,
        source_block_ids=[f"block-{index}"],
        strategy="test",
    )


class QueryEmbedder:
    def embed_query(self, query: str) -> list[float]:
        return [float(len(query))]


class DenseIndex:
    def search(self, vector: list[float], top_k: int) -> list[SearchHit]:
        shared = _chunk("shared", "Shared")
        if vector == [5.0]:
            return [
                SearchHit(chunk=shared, score=0.7),
                SearchHit(chunk=_chunk("alpha", "Alpha", 1), score=0.9),
            ]
        return [
            SearchHit(chunk=shared, score=0.95),
            SearchHit(chunk=_chunk("beta", "Beta", 2), score=0.8),
        ]


class CorpusIndex:
    def __init__(self, documents) -> None:
        self.documents = documents

    def list_chunks(self):
        return self.documents


class StaticRetriever:
    def __init__(self, name: str, candidates: list[RetrievalCandidate]) -> None:
        self.name = name
        self.candidates = candidates

    def retrieve(self, queries: SearchQuerySet, top_k: int) -> CandidateSet:
        return CandidateSet(
            candidates=self.candidates[:top_k],
            query=queries.original_query,
            metadata={"retriever": self.name},
        )


def test_dense_retriever_deduplicates_multi_query_results_by_best_score() -> None:
    retriever = DenseRetriever(QueryEmbedder(), DenseIndex())
    queries = SearchQuerySet(original_query="original", queries=["alpha", "longer"])

    result = retriever.retrieve(queries, top_k=3)

    assert [get_unit_id(candidate.chunk) for candidate in result.candidates] == [
        "shared",
        "alpha",
        "beta",
    ]
    assert result.candidates[0].score == 0.95
    assert result.candidates[0].metadata["search_query"] == "longer"
    assert result.metadata == {"retriever": "dense", "query_count": 2}


def test_sparse_retriever_ranks_bm25_matches_and_preserves_unicode() -> None:
    documents = [
        _chunk("solar", "Điện năng mặt trời và điện mặt trời", 0),
        _chunk("wind", "Năng lượng gió ngoài khơi", 1),
        _chunk("other", "Tài chính doanh nghiệp", 2),
    ]
    retriever = SparseRetriever(CorpusIndex(documents))

    result = retriever.retrieve(
        SearchQuerySet(original_query="ĐIỆN mặt trời", queries=["ĐIỆN mặt trời"]),
        top_k=3,
    )

    assert tokenize_for_sparse("ĐIỆN Mặt Trời") == ["điện", "mặt", "trời"]
    assert [get_unit_id(candidate.chunk) for candidate in result.candidates] == ["solar"]
    assert result.candidates[0].source == "sparse"
    assert result.candidates[0].metadata["retrieval_type"] == "sparse"
    assert result.metadata["corpus_size"] == 3


def test_sparse_retriever_returns_empty_for_no_overlap_or_empty_corpus() -> None:
    queries = SearchQuerySet(original_query="missing", queries=["missing"])

    no_overlap = SparseRetriever(CorpusIndex([_chunk("chunk", "available text")]))
    empty = SparseRetriever(CorpusIndex([]))

    assert no_overlap.retrieve(queries, top_k=5).candidates == []
    assert empty.retrieve(queries, top_k=5).candidates == []
    assert empty.retrieve(queries, top_k=5).metadata["corpus_size"] == 0


def test_hybrid_retriever_fuses_branch_ranks_and_metadata() -> None:
    shared = _chunk("shared", "Shared")
    dense_only = _chunk("dense-only", "Dense")
    sparse_only = _chunk("sparse-only", "Sparse")
    dense = StaticRetriever(
        "dense",
        [
            RetrievalCandidate(shared, 0.9, "dense"),
            RetrievalCandidate(dense_only, 0.8, "dense"),
        ],
    )
    sparse = StaticRetriever(
        "sparse",
        [
            RetrievalCandidate(shared, 4.2, "sparse"),
            RetrievalCandidate(sparse_only, 3.1, "sparse"),
        ],
    )
    retriever = HybridRetriever(dense, sparse)

    result = retriever.retrieve(
        SearchQuerySet(original_query="query", queries=["query"]),
        top_k=3,
    )

    assert [get_unit_id(candidate.chunk) for candidate in result.candidates] == [
        "shared",
        "dense-only",
        "sparse-only",
    ]
    shared_candidate = result.candidates[0]
    assert shared_candidate.metadata["dense_rank"] == 1
    assert shared_candidate.metadata["sparse_rank"] == 1
    assert shared_candidate.metadata["dense_score"] == 0.9
    assert shared_candidate.metadata["sparse_score"] == 4.2
    assert result.metadata["fusion"] == "weighted_rrf"
    assert result.metadata["dense_weight"] == 0.5
    assert result.metadata["sparse_weight"] == 0.5


@pytest.mark.parametrize("top_k", [0, -1])
def test_retrievers_reject_invalid_top_k(top_k: int) -> None:
    queries = SearchQuerySet(original_query="query", queries=["query"])

    with pytest.raises(ValueError, match="greater than zero"):
        SparseRetriever(CorpusIndex([])).retrieve(queries, top_k)
