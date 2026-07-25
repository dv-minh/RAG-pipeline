from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document


@dataclass(slots=True)
class RetrievalRequest:
    query: str
    top_k: int = 5


@dataclass(slots=True)
class SearchQuerySet:
    original_query: str
    queries: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalCandidate:
    chunk: Document
    score: float
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CandidateSet:
    candidates: list[RetrievalCandidate]
    query: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SelectedContext:
    query: str
    chunks: list[Document]
    metadata: dict[str, Any] = field(default_factory=dict)
