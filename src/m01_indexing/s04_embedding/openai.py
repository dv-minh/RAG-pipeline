from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.models import EmbeddingRecord, EmbeddingRequest, EmbeddingSet, get_unit_id

from .base import BaseEmbedder


class OpenAIEmbedder(BaseEmbedder):
    name = "openai"
    version = "3"

    def __init__(
        self,
        embeddings: Embeddings,
        model: str,
        batch_size: int = 100,
    ) -> None:
        self.embeddings = embeddings
        self.model = model
        self.batch_size = batch_size

    def fingerprint_config(self) -> dict[str, object]:
        return {
            "model": self.model,
            "batch_size": self.batch_size,
        }

    def embed(self, request: EmbeddingRequest) -> EmbeddingSet:
        chunks = request.chunk_set.chunks
        if not chunks:
            return EmbeddingSet(records=[], model=self.model, dimensions=0)

        vectors = self.embeddings.embed_documents([self._embedding_text(chunk) for chunk in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("OpenAI returned a different number of embeddings than requested.")

        dimensions = len(vectors[0])
        if dimensions == 0:
            raise ValueError("OpenAI returned an empty embedding vector.")
        if any(len(vector) != dimensions for vector in vectors):
            raise ValueError("OpenAI returned embedding vectors with inconsistent dimensions.")

        records = [
            EmbeddingRecord(chunk_id=get_unit_id(chunk), vector=list(vector))
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        return EmbeddingSet(
            records=records,
            model=self.model,
            dimensions=dimensions,
            metadata={"batch_size": self.batch_size},
        )

    @staticmethod
    def _embedding_text(chunk: Document) -> str:
        raw_paths = chunk.metadata.get("section_heading_paths")
        if not isinstance(raw_paths, list):
            raw_paths = [chunk.metadata.get("heading_path", [])]

        context_lines: list[str] = []
        for raw_path in raw_paths:
            if not isinstance(raw_path, list) or not all(
                isinstance(part, str) for part in raw_path
            ):
                continue
            context = " > ".join(part.strip() for part in raw_path if part.strip())
            if context and context not in context_lines:
                context_lines.append(context)
        if not context_lines:
            return chunk.page_content
        heading_context = "\n".join(context_lines)
        return f"{heading_context}\n\n{chunk.page_content}"

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("Query must not be empty.")
        vector = list(self.embeddings.embed_query(query))
        if not vector:
            raise ValueError("OpenAI returned an empty query embedding vector.")
        return vector
