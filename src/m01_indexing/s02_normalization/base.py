from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import StructuredDocument


class BaseNormalizer(ABC):
    name: str
    version: str

    @abstractmethod
    def normalize(self, document: StructuredDocument) -> StructuredDocument:
        raise NotImplementedError
