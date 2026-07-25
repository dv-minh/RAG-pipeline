from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import ChunkingRequest, ChunkSet


class BaseChunker(ABC):
    name: str
    version: str

    def fingerprint_config(self) -> dict[str, object]:
        return {}

    @abstractmethod
    def chunk(self, request: ChunkingRequest) -> ChunkSet:
        raise NotImplementedError
