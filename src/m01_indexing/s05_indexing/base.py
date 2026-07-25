from __future__ import annotations

from abc import ABC, abstractmethod

from langchain_core.documents import Document

from src.models import ChunkSet, EmbeddingSet, IndexingResult, SearchHit


class BaseIndex(ABC):
    name: str
    version: str

    @abstractmethod
    def write(
        self,
        chunks: ChunkSet,
        embeddings: EmbeddingSet,
    ) -> IndexingResult:
        raise NotImplementedError

    @abstractmethod
    def search(self, vector: list[float], top_k: int) -> list[SearchHit]:
        raise NotImplementedError

    @abstractmethod
    def list_chunks(self) -> list[Document]:
        """Return every canonical chunk currently stored in the index."""
        raise NotImplementedError

    @abstractmethod
    def is_valid(self, result: IndexingResult) -> bool:
        """Return whether a cached indexing result still exists in the backing index."""
        raise NotImplementedError
