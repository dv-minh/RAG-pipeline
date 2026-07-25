from __future__ import annotations

from src.models import SearchQuerySet

from .base import BaseQueryProcessor


class NormalizedQueryProcessor(BaseQueryProcessor):
    name = "normalized"
    version = "1"

    def process(self, query: str) -> SearchQuerySet:
        normalized = " ".join(query.split())
        if not normalized:
            raise ValueError("Query must not be empty.")
        return SearchQuerySet(
            original_query=query,
            queries=[normalized],
            metadata={
                "strategy": self.name,
                "changed": normalized != query,
            },
        )
