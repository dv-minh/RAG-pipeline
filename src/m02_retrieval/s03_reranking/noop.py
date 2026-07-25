from __future__ import annotations

from src.models import CandidateSet

from .base import BaseReranker


class NoOpReranker(BaseReranker):
    name = "noop"
    version = "2"

    def rerank(self, query: str, candidates: CandidateSet) -> CandidateSet:
        return candidates
