from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


@dataclass(slots=True)
class DocumentSource:
    document_id: str
    uri: Path
    file_name: str
    mime_type: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StructuredDocument:
    document_id: str
    blocks: list[Document]
    loader: str
    metadata: dict[str, Any] = field(default_factory=dict)
