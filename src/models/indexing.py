from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document


@dataclass(slots=True)
class IndexingResult:
    collection_name: str
    document_id: str
    chunk_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchHit:
    chunk: Document
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
