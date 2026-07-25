from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

from langchain_openai import OpenAIEmbeddings
from openai import OpenAI

from src.m01_indexing.pipeline import IndexingPipeline
from src.m01_indexing.s01_loading import MarkerPDFLoader, PyMuPDFLoader
from src.m01_indexing.s02_normalization import DefaultNormalizer
from src.m01_indexing.s03_chunking import FormatAwareChunker, RecursiveChunker
from src.m01_indexing.s03_chunking.format_aware import (
    DEFAULT_CHUNK_OVERLAP as DEFAULT_FORMAT_AWARE_CHUNK_OVERLAP,
)
from src.m01_indexing.s03_chunking.format_aware import (
    DEFAULT_CHUNK_SIZE as DEFAULT_FORMAT_AWARE_CHUNK_SIZE,
)
from src.m01_indexing.s03_chunking.format_aware import (
    DEFAULT_MIN_CHUNK_SIZE as DEFAULT_FORMAT_AWARE_MIN_CHUNK_SIZE,
)
from src.m01_indexing.s03_chunking.recursive import (
    DEFAULT_CHUNK_OVERLAP as DEFAULT_RECURSIVE_CHUNK_OVERLAP,
)
from src.m01_indexing.s03_chunking.recursive import (
    DEFAULT_CHUNK_SIZE as DEFAULT_RECURSIVE_CHUNK_SIZE,
)
from src.m01_indexing.s04_embedding import OpenAIEmbedder
from src.m01_indexing.s05_indexing import ChromaIndex
from src.m02_retrieval.pipeline import RetrievalPipeline
from src.m02_retrieval.s01_query_processing import NormalizedQueryProcessor
from src.m02_retrieval.s02_retrieval import DenseRetriever, HybridRetriever, SparseRetriever
from src.m02_retrieval.s03_reranking import NoOpReranker
from src.m02_retrieval.s04_context import DefaultContextBuilder
from src.m02_retrieval.s04_context.default import (
    DEFAULT_MAX_CHARACTERS as DEFAULT_CONTEXT_MAX_CHARACTERS,
)
from src.m02_retrieval.s04_context.default import (
    DEFAULT_MAX_CHUNKS as DEFAULT_CONTEXT_MAX_CHUNKS,
)
from src.m03_generation.pipeline import GenerationPipeline
from src.m03_generation.s01_prompt import DefaultPromptBuilder
from src.m03_generation.s02_generation import OpenAIGenerator
from src.m03_generation.s03_citation import DefaultCitationBuilder
from src.orchestration import BaseCache, LocalCache, StepExecutor
from src.settings import Settings

__all__ = [
    "DEFAULT_CONTEXT_MAX_CHARACTERS",
    "DEFAULT_CONTEXT_MAX_CHUNKS",
    "DEFAULT_FORMAT_AWARE_CHUNK_OVERLAP",
    "DEFAULT_FORMAT_AWARE_CHUNK_SIZE",
    "DEFAULT_FORMAT_AWARE_MIN_CHUNK_SIZE",
    "DEFAULT_RECURSIVE_CHUNK_OVERLAP",
    "DEFAULT_RECURSIVE_CHUNK_SIZE",
    "AppContainer",
    "build_app",
]


@dataclass(slots=True)
class AppContainer:
    indexing_pipeline: IndexingPipeline
    retrieval_pipeline: RetrievalPipeline
    generation_pipeline: GenerationPipeline
    cache: BaseCache
    settings: Settings


def _embedding_collection_name(embedding_model: str) -> str:
    model_fingerprint = hashlib.sha256(embedding_model.encode("utf-8")).hexdigest()[:16]
    return f"rag_documents_{model_fingerprint}"


def build_app(
    settings: Settings | None = None,
    loader_name: str = "pymupdf",
    chunker_name: str = "recursive",
    retriever_name: str = "dense",
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_chunk_size: int | None = None,
    embedding_model: str | None = None,
    context_max_chunks: int = DEFAULT_CONTEXT_MAX_CHUNKS,
    context_max_characters: int = DEFAULT_CONTEXT_MAX_CHARACTERS,
    generation_model: str | None = None,
) -> AppContainer:
    """Build provider-neutral pipelines from selected concrete components."""
    settings = settings or Settings.from_env()
    effective_embedding_model = (
        embedding_model.strip() if embedding_model is not None else settings.openai_embedding_model
    )
    effective_generation_model = (
        generation_model.strip()
        if generation_model is not None
        else settings.openai_generation_model
    )
    if not effective_embedding_model:
        raise ValueError("embedding_model must not be empty")
    if not effective_generation_model:
        raise ValueError("generation_model must not be empty")
    settings = replace(
        settings,
        openai_embedding_model=effective_embedding_model,
        openai_generation_model=effective_generation_model,
    )
    settings.ensure_directories()

    loaders = {
        "marker_pdf": MarkerPDFLoader,
        "pymupdf": PyMuPDFLoader,
    }
    chunkers = {
        "format_aware": FormatAwareChunker,
        "recursive": RecursiveChunker,
    }
    if loader_name not in loaders:
        raise ValueError(f"Unknown loader: {loader_name}")
    if chunker_name not in chunkers:
        raise ValueError(f"Unknown chunker: {chunker_name}")
    if retriever_name not in {"dense", "sparse", "hybrid"}:
        raise ValueError(f"Unknown retriever: {retriever_name}")

    chunker_kwargs: dict[str, int] = {}
    if chunk_size is not None:
        chunker_kwargs["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        chunker_kwargs["chunk_overlap"] = chunk_overlap
    if min_chunk_size is not None:
        if chunker_name != "format_aware":
            raise ValueError("min_chunk_size is only supported by the format-aware chunker")
        chunker_kwargs["min_chunk_size"] = min_chunk_size
    chunker = chunkers[chunker_name](**chunker_kwargs)

    client = OpenAI(api_key=settings.openai_api_key or "missing-api-key")
    embedding_client = OpenAIEmbeddings(
        api_key=settings.openai_api_key or "missing-api-key",
        model=settings.openai_embedding_model,
        chunk_size=100,
    )
    cache = LocalCache(settings.cache_dir)
    executor = StepExecutor(cache)
    embedder = OpenAIEmbedder(
        embedding_client,
        settings.openai_embedding_model,
        batch_size=100,
    )
    index = ChromaIndex(
        settings.chroma_dir,
        _embedding_collection_name(settings.openai_embedding_model),
    )
    dense_retriever = DenseRetriever(embedder, index)
    sparse_retriever = SparseRetriever(index)
    retrievers = {
        "dense": dense_retriever,
        "sparse": sparse_retriever,
        "hybrid": HybridRetriever(dense_retriever, sparse_retriever),
    }

    indexing_pipeline = IndexingPipeline(
        loader=loaders[loader_name](),
        normalizer=DefaultNormalizer(),
        chunker=chunker,
        embedder=embedder,
        index=index,
        executor=executor,
    )
    retrieval_pipeline = RetrievalPipeline(
        query_processor=NormalizedQueryProcessor(),
        retriever=retrievers[retriever_name],
        reranker=NoOpReranker(),
        context_builder=DefaultContextBuilder(
            max_chunks=context_max_chunks,
            max_characters=context_max_characters,
        ),
        executor=executor,
    )
    generation_pipeline = GenerationPipeline(
        prompt_builder=DefaultPromptBuilder(),
        generator=OpenAIGenerator(client, settings.openai_generation_model),
        citation_builder=DefaultCitationBuilder(),
        executor=executor,
    )
    return AppContainer(
        indexing_pipeline=indexing_pipeline,
        retrieval_pipeline=retrieval_pipeline,
        generation_pipeline=generation_pipeline,
        cache=cache,
        settings=settings,
    )
