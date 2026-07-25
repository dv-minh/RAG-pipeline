from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import DocumentSource, StructuredDocument


class BaseLoader(ABC):
    name: str
    version: str

    @abstractmethod
    def load(self, source: DocumentSource) -> StructuredDocument:
        raise NotImplementedError
