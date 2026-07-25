from __future__ import annotations

from abc import ABC, abstractmethod


class BaseGenerator(ABC):
    name: str
    version: str

    def fingerprint_config(self) -> dict[str, object]:
        return {}

    @abstractmethod
    def generate(self, prompt: str) -> str:
        raise NotImplementedError
