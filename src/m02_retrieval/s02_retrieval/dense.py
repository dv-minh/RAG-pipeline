from __future__ import annotations

from src.m01_indexing.s04_embedding import BaseEmbedder
from src.m01_indexing.s05_indexing import BaseIndex
from src.models import CandidateSet, RetrievalCandidate, SearchQuerySet, get_unit_id

from .base import BaseRetriever, validate_retrieval_input


class DenseRetriever(BaseRetriever):
    name = "dense"
    version = "3"

    def __init__(self, embedder: BaseEmbedder, index: BaseIndex) -> None:
        self.embedder = embedder
        self.index = index

    def retrieve(self, queries: SearchQuerySet, top_k: int) -> CandidateSet:
        validate_retrieval_input(queries, top_k)

        by_chunk: dict[str, RetrievalCandidate] = {}
        for query in queries.queries:
            vector = self.embedder.embed_query(query)
            for hit in self.index.search(vector, top_k):
                candidate = RetrievalCandidate(
                    chunk=hit.chunk,
                    score=hit.score,
                    source=self.name,
                    metadata={
                        **hit.metadata,
                        "search_query": query,
                        "retrieval_type": self.name,
                    },
                )
                chunk_id = get_unit_id(hit.chunk)
                existing = by_chunk.get(chunk_id)
                if existing is None or candidate.score > existing.score:
                    by_chunk[chunk_id] = candidate

        candidates = sorted(
            by_chunk.values(),
            key=lambda candidate: (-candidate.score, get_unit_id(candidate.chunk)),
        )[:top_k]
        return CandidateSet(
            candidates=candidates,
            query=queries.original_query,
            metadata={
                "retriever": self.name,
                "query_count": len(queries.queries),
            },
        )
