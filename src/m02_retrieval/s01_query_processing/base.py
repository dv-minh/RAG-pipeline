from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import SearchQuerySet


class BaseQueryProcessor(ABC):
    name: str
    version: str

    @abstractmethod
    def process(self, query: str) -> SearchQuerySet:
        raise NotImplementedError
