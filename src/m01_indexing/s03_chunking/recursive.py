from __future__ import annotations

from src.models import ChunkingRequest, ChunkSet

from .base import BaseChunker

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150

from .utils import build_splitter, make_chunk, validate_splitter_settings


class RecursiveChunker(BaseChunker):
    name = "recursive"
    version = "2"

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        validate_splitter_settings(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = build_splitter(chunk_size, chunk_overlap)

    def fingerprint_config(self) -> dict[str, object]:
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }

    def chunk(self, request: ChunkingRequest) -> ChunkSet:
        chunks = []
        for block in request.document.blocks:
            for split_document in self.splitter.split_documents([block]):
                cleaned = split_document.page_content.strip()
                if not cleaned:
                    continue
                chunks.append(
                    make_chunk(
                        block=block,
                        content=cleaned,
                        index=len(chunks),
                        strategy=self.name,
                        chunk_size=self.chunk_size,
                        chunk_overlap=self.chunk_overlap,
                        section_type="block",
                    )
                )
        return ChunkSet(
            chunks=chunks,
            strategy=self.name,
            metadata={
                "document_id": request.document.document_id,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
            },
        )
