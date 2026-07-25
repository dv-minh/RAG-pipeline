from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import CandidateSet, SearchQuerySet


def validate_retrieval_input(queries: SearchQuerySet, top_k: int) -> None:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not queries.queries:
        raise ValueError("SearchQuerySet must contain at least one query.")
    if any(not query.strip() for query in queries.queries):
        raise ValueError("Search queries must not be empty.")


class BaseRetriever(ABC):
    name: str
    version: str

    @abstractmethod
    def retrieve(self, queries: SearchQuerySet, top_k: int) -> CandidateSet:
        raise NotImplementedError
