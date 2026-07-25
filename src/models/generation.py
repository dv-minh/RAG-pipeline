from __future__ import annotations

from dataclasses import dataclass

from .retrieval import SelectedContext


@dataclass(slots=True)
class GenerationRequest:
    query: str
    context: SelectedContext


@dataclass(slots=True)
class Citation:
    chunk_id: str
    document_id: str
    page_number: int | None = None


@dataclass(slots=True)
class GenerationResult:
    answer: str
    citations: list[Citation]
