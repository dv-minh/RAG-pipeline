from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import Citation, SelectedContext


class BaseCitationBuilder(ABC):
    name: str
    version: str

    @abstractmethod
    def build(self, context: SelectedContext) -> list[Citation]:
        raise NotImplementedError
