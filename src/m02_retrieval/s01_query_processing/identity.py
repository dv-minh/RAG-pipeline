from __future__ import annotations

from src.models import SearchQuerySet

from .base import BaseQueryProcessor


class IdentityQueryProcessor(BaseQueryProcessor):
    name = "identity"
    version = "1"

    def process(self, query: str) -> SearchQuerySet:
        return SearchQuerySet(original_query=query, queries=[query])
