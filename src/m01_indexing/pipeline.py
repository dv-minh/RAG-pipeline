from __future__ import annotations

from src.m01_indexing.s01_loading import BaseLoader
from src.m01_indexing.s02_normalization import BaseNormalizer
from src.m01_indexing.s03_chunking import BaseChunker
from src.m01_indexing.s04_embedding import BaseEmbedder
from src.m01_indexing.s05_indexing import BaseIndex
from src.models import (
    ChunkingRequest,
    ChunkSet,
    DocumentSource,
    EmbeddingRequest,
    EmbeddingSet,
    IndexingResult,
    PipelineResult,
    StepResult,
    StructuredDocument,
)
from src.orchestration import StepExecutor, get_fingerprint_config


class IndexingPipeline:
    """DocumentSource -> IndexingResult with independently executable steps."""

    def __init__(
        self,
        *,
        loader: BaseLoader,
        normalizer: BaseNormalizer,
        chunker: BaseChunker,
        embedder: BaseEmbedder,
        index: BaseIndex,
        executor: StepExecutor,
    ) -> None:
        self.loader = loader
        self.normalizer = normalizer
        self.chunker = chunker
        self.embedder = embedder
        self.index = index
        self.executor = executor

    def load(self, source: DocumentSource) -> StepResult[StructuredDocument]:
        output, trace = self.executor.execute(
            step="loading",
            component=self.loader,
            input_value=source,
            action=self.loader.load,
        )
        return StepResult(output=output, trace=trace)

    def normalize(self, document: StructuredDocument) -> StepResult[StructuredDocument]:
        output, trace = self.executor.execute(
            step="normalization",
            component=self.normalizer,
            input_value=document,
            action=self.normalizer.normalize,
        )
        return StepResult(output=output, trace=trace)

    def chunk(self, document: StructuredDocument) -> StepResult[ChunkSet]:
        request = ChunkingRequest(document=document)
        output, trace = self.executor.execute(
            step="chunking",
            component=self.chunker,
            input_value=request,
            action=self.chunker.chunk,
            configuration=get_fingerprint_config(self.chunker),
        )
        return StepResult(output=output, trace=trace)

    def embed(self, chunk_set: ChunkSet) -> StepResult[EmbeddingSet]:
        request = EmbeddingRequest(chunk_set=chunk_set)
        output, trace = self.executor.execute(
            step="embedding",
            component=self.embedder,
            input_value=request,
            action=self.embedder.embed,
            configuration=get_fingerprint_config(self.embedder),
        )
        return StepResult(output=output, trace=trace)

    def write_index(
        self,
        chunk_set: ChunkSet,
        embedding_set: EmbeddingSet,
    ) -> StepResult[IndexingResult]:
        input_value = (chunk_set, embedding_set)
        output, trace = self.executor.execute(
            step="indexing",
            component=self.index,
            input_value=input_value,
            action=lambda values: self.index.write(values[0], values[1]),
            validate_cached=self.index.is_valid,
        )
        return StepResult(output=output, trace=trace)

    def run(self, source: DocumentSource) -> PipelineResult[IndexingResult]:
        loaded = self.load(source)
        normalized = self.normalize(loaded.output)
        chunked = self.chunk(normalized.output)
        embedded = self.embed(chunked.output)
        indexed = self.write_index(chunked.output, embedded.output)
        return PipelineResult(
            pipeline="indexing",
            output=indexed.output,
            traces=[
                loaded.trace,
                normalized.trace,
                chunked.trace,
                embedded.trace,
                indexed.trace,
            ],
        )
