from __future__ import annotations

import math
import re

from rank_bm25 import BM25Okapi

from src.m01_indexing.s05_indexing import BaseIndex
from src.models import CandidateSet, RetrievalCandidate, SearchQuerySet, get_unit_id

from .base import BaseRetriever, validate_retrieval_input

WORD_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


def tokenize_for_sparse(text: str) -> list[str]:
    return [token.casefold() for token in WORD_PATTERN.findall(text)]


class SparseRetriever(BaseRetriever):
    name = "sparse"
    version = "1"

    def __init__(self, index: BaseIndex) -> None:
        self.index = index

    def retrieve(self, queries: SearchQuerySet, top_k: int) -> CandidateSet:
        validate_retrieval_input(queries, top_k)
        documents = [
            document
            for document in self.index.list_chunks()
            if tokenize_for_sparse(document.page_content)
        ]
        if not documents:
            return CandidateSet(
                candidates=[],
                query=queries.original_query,
                metadata={
                    "retriever": self.name,
                    "query_count": len(queries.queries),
                    "corpus_size": 0,
                },
            )

        tokenized_documents = [tokenize_for_sparse(document.page_content) for document in documents]
        vectorizer = BM25Okapi(tokenized_documents)
        document_tokens = [set(tokens) for tokens in tokenized_documents]
        by_chunk: dict[str, RetrievalCandidate] = {}
        for query in queries.queries:
            query_tokens = tokenize_for_sparse(query)
            if not query_tokens:
                continue
            scores = vectorizer.get_scores(query_tokens)
            for document, tokens, raw_score in zip(
                documents,
                document_tokens,
                scores,
                strict=True,
            ):
                if not tokens.intersection(query_tokens):
                    continue
                score = float(raw_score)
                if not math.isfinite(score):
                    continue
                candidate = RetrievalCandidate(
                    chunk=document,
                    score=score,
                    source=self.name,
                    metadata={
                        "raw_score": score,
                        "search_query": query,
                        "retrieval_type": self.name,
                    },
                )
                chunk_id = get_unit_id(document)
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
                "corpus_size": len(documents),
            },
        )
