from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import CandidateSet


class BaseReranker(ABC):
    name: str
    version: str

    @abstractmethod
    def rerank(self, query: str, candidates: CandidateSet) -> CandidateSet:
        raise NotImplementedError
