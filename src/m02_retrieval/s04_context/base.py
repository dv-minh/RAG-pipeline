from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import CandidateSet, SelectedContext


class BaseContextBuilder(ABC):
    name: str
    version: str

    def fingerprint_config(self) -> dict[str, object]:
        return {}

    @abstractmethod
    def build(self, candidates: CandidateSet) -> SelectedContext:
        raise NotImplementedError
