from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import EmbeddingRequest, EmbeddingSet


class BaseEmbedder(ABC):
    name: str
    version: str

    def fingerprint_config(self) -> dict[str, object]:
        return {}

    @abstractmethod
    def embed(self, request: EmbeddingRequest) -> EmbeddingSet:
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        raise NotImplementedError
