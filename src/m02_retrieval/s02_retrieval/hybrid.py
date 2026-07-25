from __future__ import annotations

from typing import Any

from src.models import CandidateSet, RetrievalCandidate, SearchQuerySet, get_unit_id

from .base import BaseRetriever, validate_retrieval_input
from .dense import DenseRetriever
from .sparse import SparseRetriever


class HybridRetriever(BaseRetriever):
    name = "hybrid"
    version = "1"

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: SparseRetriever,
        *,
        dense_weight: float = 0.5,
        rrf_constant: int = 60,
    ) -> None:
        if not 0 <= dense_weight <= 1:
            raise ValueError("dense_weight must be between zero and one.")
        if rrf_constant <= 0:
            raise ValueError("rrf_constant must be greater than zero.")
        self.dense = dense
        self.sparse = sparse
        self.dense_weight = dense_weight
        self.sparse_weight = 1.0 - dense_weight
        self.rrf_constant = rrf_constant

    def retrieve(self, queries: SearchQuerySet, top_k: int) -> CandidateSet:
        validate_retrieval_input(queries, top_k)
        dense_set = self.dense.retrieve(queries, top_k)
        sparse_set = self.sparse.retrieve(queries, top_k)
        fused: dict[str, dict[str, Any]] = {}

        for branch, weight, candidate_set in (
            ("dense", self.dense_weight, dense_set),
            ("sparse", self.sparse_weight, sparse_set),
        ):
            for rank, candidate in enumerate(candidate_set.candidates, start=1):
                chunk_id = get_unit_id(candidate.chunk)
                entry = fused.setdefault(
                    chunk_id,
                    {
                        "chunk": candidate.chunk,
                        "score": 0.0,
                        "metadata": {},
                    },
                )
                entry["score"] += weight / (self.rrf_constant + rank)
                entry["metadata"][f"{branch}_rank"] = rank
                entry["metadata"][f"{branch}_score"] = candidate.score

        candidates = [
            RetrievalCandidate(
                chunk=entry["chunk"],
                score=entry["score"],
                source=self.name,
                metadata={
                    **entry["metadata"],
                    "retrieval_type": self.name,
                    "fusion": "weighted_rrf",
                    "rrf_constant": self.rrf_constant,
                    "dense_weight": self.dense_weight,
                    "sparse_weight": self.sparse_weight,
                },
            )
            for entry in fused.values()
        ]
        candidates.sort(
            key=lambda candidate: (
                -candidate.score,
                min(
                    candidate.metadata.get("dense_rank", top_k + 1),
                    candidate.metadata.get("sparse_rank", top_k + 1),
                ),
                get_unit_id(candidate.chunk),
            )
        )
        return CandidateSet(
            candidates=candidates[:top_k],
            query=queries.original_query,
            metadata={
                "retriever": self.name,
                "query_count": len(queries.queries),
                "fusion": "weighted_rrf",
                "rrf_constant": self.rrf_constant,
                "dense_weight": self.dense_weight,
                "sparse_weight": self.sparse_weight,
                "dense_candidates": len(dense_set.candidates),
                "sparse_candidates": len(sparse_set.candidates),
            },
        )
