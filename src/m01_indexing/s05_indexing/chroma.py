from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb
from chromadb.errors import ChromaError
from langchain_core.documents import Document

from src.models import (
    ChunkSet,
    EmbeddingSet,
    IndexingResult,
    SearchHit,
    get_chunk_index,
    get_document_id,
    get_unit_id,
)

from .base import BaseIndex


class ChromaIndex(BaseIndex):
    name = "chroma"
    version = "4"

    def __init__(self, directory: Path, collection_name: str) -> None:
        self.directory = directory
        self.collection_name = collection_name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(directory))

    def _collection(self) -> Any:
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _document_id(chunks: ChunkSet) -> str:
        document_ids = {get_document_id(chunk) for chunk in chunks.chunks}
        if len(document_ids) > 1:
            raise ValueError("A ChunkSet may contain chunks from only one document.")

        metadata_document_id = chunks.metadata.get("document_id")
        if document_ids:
            document_id = next(iter(document_ids))
            if metadata_document_id is not None and metadata_document_id != document_id:
                raise ValueError("ChunkSet document metadata does not match its chunks.")
            return document_id
        if not isinstance(metadata_document_id, str) or not metadata_document_id:
            raise ValueError("An empty ChunkSet must include a document_id in metadata.")
        return metadata_document_id

    @staticmethod
    def _vector_by_chunk(
        chunks: ChunkSet,
        embeddings: EmbeddingSet,
    ) -> dict[str, list[float]]:
        chunk_ids = [get_unit_id(chunk) for chunk in chunks.chunks]
        embedding_ids = [record.chunk_id for record in embeddings.records]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Chunk IDs must be unique.")
        if len(set(embedding_ids)) != len(embedding_ids):
            raise ValueError("Embedding record chunk IDs must be unique.")
        if set(chunk_ids) != set(embedding_ids):
            raise ValueError("Embedding records and chunks must have a one-to-one mapping.")

        if not chunks.chunks:
            if embeddings.dimensions != 0:
                raise ValueError("An empty EmbeddingSet must have zero dimensions.")
            return {}
        if embeddings.dimensions <= 0:
            raise ValueError("Embedding dimensions must be greater than zero.")

        vector_by_chunk = {}
        for record in embeddings.records:
            if len(record.vector) != embeddings.dimensions:
                raise ValueError(
                    "Embedding vector dimensions do not match EmbeddingSet dimensions."
                )
            if not all(math.isfinite(value) for value in record.vector):
                raise ValueError("Embedding vectors must contain only finite values.")
            vector_by_chunk[record.chunk_id] = record.vector
        return vector_by_chunk

    def write(
        self,
        chunks: ChunkSet,
        embeddings: EmbeddingSet,
    ) -> IndexingResult:
        document_id = self._document_id(chunks)
        vector_by_chunk = self._vector_by_chunk(chunks, embeddings)
        collection = self._collection()
        existing = collection.get(where={"document_id": document_id}, include=[])
        existing_ids = set(existing["ids"])
        chunk_ids = [get_unit_id(chunk) for chunk in chunks.chunks]

        if chunks.chunks:
            collection.upsert(
                ids=chunk_ids,
                embeddings=[vector_by_chunk[chunk_id] for chunk_id in chunk_ids],
                documents=[chunk.page_content for chunk in chunks.chunks],
                metadatas=[
                    {
                        "document_id": get_document_id(chunk),
                        "chunk_index": get_chunk_index(chunk),
                        "embedding_model": embeddings.model,
                        "dimensions": embeddings.dimensions,
                        "chunk_json": json.dumps(
                            chunk.model_dump(mode="python"),
                            ensure_ascii=False,
                        ),
                    }
                    for chunk in chunks.chunks
                ],
            )
        obsolete_ids = sorted(existing_ids - set(chunk_ids))
        if obsolete_ids:
            collection.delete(ids=obsolete_ids)

        return IndexingResult(
            collection_name=self.collection_name,
            document_id=document_id,
            chunk_count=len(chunks.chunks),
            metadata={
                "chunk_ids": chunk_ids,
                "embedding_model": embeddings.model,
                "dimensions": embeddings.dimensions,
            },
        )

    def search(self, vector: list[float], top_k: int) -> list[SearchHit]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not vector:
            raise ValueError("Search vector must not be empty.")
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Search vector must contain only finite values.")
        try:
            collection = self.client.get_collection(self.collection_name)
        except ChromaError:
            return []
        if collection.count() == 0:
            return []

        result = collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, collection.count()),
            include=["metadatas", "distances"],
        )
        metadatas = result["metadatas"][0] if result["metadatas"] else []
        distances = result["distances"][0] if result["distances"] else []
        hits = []
        for metadata, distance in zip(metadatas, distances, strict=True):
            payload = json.loads(metadata["chunk_json"])
            chunk = Document.model_validate(payload)
            hits.append(
                SearchHit(
                    chunk=chunk,
                    score=1.0 - float(distance),
                    metadata={"distance": float(distance)},
                )
            )
        return hits

    def list_chunks(self) -> list[Document]:
        try:
            collection = self.client.get_collection(self.collection_name)
        except ChromaError:
            return []
        result = collection.get(include=["metadatas"])
        metadatas = result["metadatas"] or []
        if len(result["ids"]) != len(metadatas):
            raise ValueError("Chroma returned inconsistent chunk metadata.")

        chunks = []
        for metadata in metadatas:
            if metadata is None or "chunk_json" not in metadata:
                raise ValueError("Stored Chroma metadata is missing canonical chunk data.")
            chunks.append(Document.model_validate(json.loads(metadata["chunk_json"])))
        return sorted(
            chunks,
            key=lambda chunk: (
                get_document_id(chunk),
                get_chunk_index(chunk),
                get_unit_id(chunk),
            ),
        )

    def is_valid(self, result: IndexingResult) -> bool:
        try:
            if result.collection_name != self.collection_name:
                return False
            chunk_ids = result.metadata.get("chunk_ids")
            embedding_model = result.metadata.get("embedding_model")
            dimensions = result.metadata.get("dimensions")
            if not isinstance(chunk_ids, Sequence) or isinstance(chunk_ids, (str, bytes)):
                return False
            if not all(isinstance(chunk_id, str) for chunk_id in chunk_ids):
                return False
            if len(chunk_ids) != result.chunk_count or len(set(chunk_ids)) != len(chunk_ids):
                return False
            if not isinstance(embedding_model, str) or not isinstance(dimensions, int):
                return False

            collection = self.client.get_collection(result.collection_name)
            existing = collection.get(
                where={"document_id": result.document_id},
                include=["metadatas"],
            )
            if set(existing["ids"]) != set(chunk_ids):
                return False
            metadatas = existing["metadatas"] or []
            if not chunk_ids:
                return not metadatas and dimensions == 0
            return len(metadatas) == result.chunk_count and all(
                metadata is not None
                and metadata.get("document_id") == result.document_id
                and metadata.get("embedding_model") == embedding_model
                and metadata.get("dimensions") == dimensions
                for metadata in metadatas
            )
        except (ChromaError, KeyError, TypeError, ValueError):
            return False
