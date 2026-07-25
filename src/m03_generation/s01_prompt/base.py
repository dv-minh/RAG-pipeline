from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import GenerationRequest


class BasePromptBuilder(ABC):
    name: str
    version: str

    @abstractmethod
    def build(self, request: GenerationRequest) -> str:
        raise NotImplementedError
