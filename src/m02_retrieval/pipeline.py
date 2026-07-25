from __future__ import annotations

from src.m02_retrieval.s01_query_processing import BaseQueryProcessor
from src.m02_retrieval.s02_retrieval import BaseRetriever
from src.m02_retrieval.s03_reranking import BaseReranker
from src.m02_retrieval.s04_context import BaseContextBuilder
from src.models import (
    CandidateSet,
    PipelineResult,
    RetrievalRequest,
    SearchQuerySet,
    SelectedContext,
    StepResult,
)
from src.orchestration import StepExecutor, get_fingerprint_config


class RetrievalPipeline:
    """RetrievalRequest -> SelectedContext."""

    def __init__(
        self,
        *,
        query_processor: BaseQueryProcessor,
        retriever: BaseRetriever,
        reranker: BaseReranker,
        context_builder: BaseContextBuilder,
        executor: StepExecutor,
    ) -> None:
        self.query_processor = query_processor
        self.retriever = retriever
        self.reranker = reranker
        self.context_builder = context_builder
        self.executor = executor

    def process_query(self, query: str) -> StepResult[SearchQuerySet]:
        if not query.strip():
            raise ValueError("Query must not be empty.")
        output, trace = self.executor.execute(
            step="query_processing",
            component=self.query_processor,
            input_value=query,
            action=self.query_processor.process,
            use_cache=False,
        )
        return StepResult(output=output, trace=trace)

    def retrieve(
        self,
        queries: SearchQuerySet,
        top_k: int,
    ) -> StepResult[CandidateSet]:
        input_value = (queries, top_k)
        output, trace = self.executor.execute(
            step="retrieval",
            component=self.retriever,
            input_value=input_value,
            action=lambda values: self.retriever.retrieve(values[0], values[1]),
            use_cache=False,
        )
        return StepResult(output=output, trace=trace)

    def rerank(self, query: str, candidates: CandidateSet) -> StepResult[CandidateSet]:
        input_value = (query, candidates)
        output, trace = self.executor.execute(
            step="reranking",
            component=self.reranker,
            input_value=input_value,
            action=lambda values: self.reranker.rerank(values[0], values[1]),
            use_cache=False,
        )
        return StepResult(output=output, trace=trace)

    def build_context(self, candidates: CandidateSet) -> StepResult[SelectedContext]:
        output, trace = self.executor.execute(
            step="context",
            component=self.context_builder,
            input_value=candidates,
            action=self.context_builder.build,
            use_cache=False,
            configuration=get_fingerprint_config(self.context_builder),
        )
        return StepResult(output=output, trace=trace)

    def run(self, request: RetrievalRequest) -> PipelineResult[SelectedContext]:
        processed = self.process_query(request.query)
        retrieved = self.retrieve(processed.output, request.top_k)
        reranked = self.rerank(request.query, retrieved.output)
        context = self.build_context(reranked.output)
        return PipelineResult(
            pipeline="retrieval",
            output=context.output,
            traces=[
                processed.trace,
                retrieved.trace,
                reranked.trace,
                context.trace,
            ],
        )
