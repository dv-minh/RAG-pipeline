from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import mean
from typing import Any

import streamlit as st

from src.models import (
    CandidateSet,
    ChunkSet,
    Citation,
    EmbeddingSet,
    IndexingResult,
    SearchQuerySet,
    SelectedContext,
    StepTrace,
    StructuredDocument,
    get_page_number,
)
from src.ui.renderers import (
    render_answer,
    render_candidate_set,
    render_chunk_set,
    render_citations,
    render_embedding_set,
    render_indexing_result,
    render_prompt,
    render_search_query_set,
    render_selected_context,
    render_structured_document,
)

DetailRenderer = Callable[[Any, StepTrace], None]
SummaryBuilder = Callable[[Any, StepTrace], list[tuple[str, object]]]


@dataclass(frozen=True, slots=True)
class StepDefinition:
    key: str
    number: int
    group: str
    title: str
    description: str
    output_key: str
    summary_builder: SummaryBuilder
    detail_renderer: DetailRenderer


@dataclass(frozen=True, slots=True)
class PipelineGroupDefinition:
    key: str
    title: str
    step_keys: tuple[str, ...]


def _document_counts(document: StructuredDocument) -> tuple[int, int, int]:
    page_count = document.metadata.get("page_count")
    if not isinstance(page_count, int):
        page_count = len(
            {
                page_number
                for block in document.blocks
                if (page_number := get_page_number(block)) is not None
            }
        )
    return (
        page_count,
        len(document.blocks),
        sum(len(block.page_content) for block in document.blocks),
    )


def _loading_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    document = output
    page_count, block_count, character_count = _document_counts(document)
    return [
        ("PDF pages", page_count),
        ("Blocks", block_count),
        ("Characters", f"{character_count:,}"),
    ]


def _normalization_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    document = output
    input_document = trace.input if isinstance(trace.input, StructuredDocument) else document
    _, before_blocks, before_characters = _document_counts(input_document)
    _, after_blocks, after_characters = _document_counts(document)
    return [
        ("Blocks", f"{before_blocks:,} → {after_blocks:,}"),
        ("Characters", f"{before_characters:,} → {after_characters:,}"),
        ("Empty blocks removed", max(before_blocks - after_blocks, 0)),
    ]


def _chunking_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    chunk_set: ChunkSet = output
    lengths = [len(chunk.page_content) for chunk in chunk_set.chunks]
    size = chunk_set.metadata.get("chunk_size", "—")
    overlap = chunk_set.metadata.get("chunk_overlap", "—")
    return [
        ("Chunks", len(lengths)),
        ("Strategy", chunk_set.strategy),
        ("Average chars", round(mean(lengths)) if lengths else 0),
        ("Min–max chars", f"{min(lengths, default=0):,}–{max(lengths, default=0):,}"),
        ("Size / overlap", f"{size} / {overlap}"),
    ]


def _embedding_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    embedding_set: EmbeddingSet = output
    return [
        ("Vectors", len(embedding_set.records)),
        ("Dimensions", f"{embedding_set.dimensions:,}"),
        ("Model", embedding_set.model),
        ("Batch size", embedding_set.metadata.get("batch_size", "—")),
    ]


def _indexing_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    result: IndexingResult = output
    return [
        ("Indexed chunks", result.chunk_count),
        ("Collection", result.collection_name),
        ("Dimensions", result.metadata.get("dimensions", "—")),
    ]


def _query_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    query_set: SearchQuerySet = output
    return [
        ("Processed queries", len(query_set.queries)),
        ("Strategy", query_set.metadata.get("strategy", "—")),
        ("Changed", "Yes" if query_set.metadata.get("changed") else "No"),
        ("Original characters", len(query_set.original_query)),
    ]


def _candidate_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    candidate_set: CandidateSet = output
    return [
        ("Candidates", len(candidate_set.candidates)),
        ("Retriever", candidate_set.metadata.get("retriever", "—")),
        (
            "Top score",
            f"{max((item.score for item in candidate_set.candidates), default=0):.4f}",
        ),
        ("Query characters", len(candidate_set.query)),
    ]


def _context_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    context: SelectedContext = output
    character_count = context.metadata.get(
        "character_count",
        sum(len(chunk.page_content) for chunk in context.chunks),
    )
    return [
        ("Selected chunks", len(context.chunks)),
        ("Characters", f"{character_count:,}"),
        ("Chunk limit", context.metadata.get("max_chunks", "—")),
        ("Character limit", context.metadata.get("max_characters", "—")),
    ]


def _prompt_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    prompt = str(output)
    return [
        ("Characters", f"{len(prompt):,}"),
        ("Lines", f"{len(prompt.splitlines()):,}"),
    ]


def _generation_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    answer = str(output)
    return [
        ("Characters", f"{len(answer):,}"),
        ("Model", st.session_state.get("_generation_model", "Unknown")),
    ]


def _citation_summary(output: Any, trace: StepTrace) -> list[tuple[str, object]]:
    citations: list[Citation] = output
    return [
        ("Citations", len(citations)),
        (
            "Referenced pages",
            len({item.page_number for item in citations if item.page_number is not None}),
        ),
        ("Referenced documents", len({item.document_id for item in citations})),
    ]


def _render_loading(output: Any, trace: StepTrace) -> None:
    render_structured_document(output, key_prefix=trace.step)


def _render_normalization(output: Any, trace: StepTrace) -> None:
    render_structured_document(output, key_prefix=trace.step)


def _render_chunking(output: Any, trace: StepTrace) -> None:
    render_chunk_set(output, key_prefix=trace.step)


def _render_embedding(output: Any, trace: StepTrace) -> None:
    render_embedding_set(output, key_prefix=trace.step)


def _render_indexing(output: Any, trace: StepTrace) -> None:
    render_indexing_result(output, key_prefix=trace.step)


def _render_query_processing(output: Any, trace: StepTrace) -> None:
    render_search_query_set(output, key_prefix=trace.step)


def _render_candidates(output: Any, trace: StepTrace) -> None:
    render_candidate_set(output, key_prefix=trace.step)


def _render_context(output: Any, trace: StepTrace) -> None:
    render_selected_context(output, key_prefix=trace.step)


def _render_prompt(output: Any, trace: StepTrace) -> None:
    render_prompt(output)


def _render_generation(output: Any, trace: StepTrace) -> None:
    render_answer(output, model=st.session_state.get("_generation_model"))


def _render_citation(output: Any, trace: StepTrace) -> None:
    render_citations(
        output,
        answer=st.session_state.get("answer"),
        context=st.session_state.get("selected_context"),
        key_prefix=trace.step,
    )


STEP_DEFINITIONS = (
    StepDefinition(
        "loading",
        1,
        "Indexing",
        "Load",
        "Extract ordered text or Markdown blocks from the uploaded PDF.",
        "loaded_document",
        _loading_summary,
        _render_loading,
    ),
    StepDefinition(
        "normalization",
        2,
        "Indexing",
        "Normalize",
        "Clean whitespace conservatively while preserving document identity and provenance.",
        "normalized_document",
        _normalization_summary,
        _render_normalization,
    ),
    StepDefinition(
        "chunking",
        3,
        "Indexing",
        "Chunk",
        "Split normalized content into retrieval units with deterministic provenance.",
        "chunk_set",
        _chunking_summary,
        _render_chunking,
    ),
    StepDefinition(
        "embedding",
        4,
        "Indexing",
        "Embed",
        "Create one provider-neutral embedding record for every chunk.",
        "embedding_set",
        _embedding_summary,
        _render_embedding,
    ),
    StepDefinition(
        "indexing",
        5,
        "Indexing",
        "Index",
        "Write chunks and vectors to the local Chroma collection.",
        "indexing_result",
        _indexing_summary,
        _render_indexing,
    ),
    StepDefinition(
        "query_processing",
        6,
        "Retrieval",
        "Process Query",
        "Convert the user question into one or more canonical search queries.",
        "query_set",
        _query_summary,
        _render_query_processing,
    ),
    StepDefinition(
        "retrieval",
        7,
        "Retrieval",
        "Retrieve",
        "Search the vector index and return ranked canonical candidates.",
        "candidate_set",
        _candidate_summary,
        _render_candidates,
    ),
    StepDefinition(
        "reranking",
        8,
        "Retrieval",
        "Rerank",
        "Apply the configured reranker while preserving candidate provenance.",
        "reranked_set",
        _candidate_summary,
        _render_candidates,
    ),
    StepDefinition(
        "context",
        9,
        "Retrieval",
        "Build Context",
        "Select the final chunks that will ground the generation prompt.",
        "selected_context",
        _context_summary,
        _render_context,
    ),
    StepDefinition(
        "prompt",
        10,
        "Generation",
        "Build Prompt",
        "Combine the query, selected context, and grounding instructions.",
        "prompt",
        _prompt_summary,
        _render_prompt,
    ),
    StepDefinition(
        "generation",
        11,
        "Generation",
        "Generate",
        "Generate an answer from the grounded prompt.",
        "answer",
        _generation_summary,
        _render_generation,
    ),
    StepDefinition(
        "citation",
        12,
        "Generation",
        "Build Citations",
        "Build citations from selected chunk provenance and assemble the final result.",
        "citations",
        _citation_summary,
        _render_citation,
    ),
)

STEP_BY_KEY = {definition.key: definition for definition in STEP_DEFINITIONS}

PIPELINE_GROUPS = (
    PipelineGroupDefinition(
        key="indexing",
        title="Indexing",
        step_keys=("loading", "normalization", "chunking", "embedding", "indexing"),
    ),
    PipelineGroupDefinition(
        key="retrieval",
        title="Retrieval",
        step_keys=("query_processing", "retrieval", "reranking", "context"),
    ),
    PipelineGroupDefinition(
        key="generation",
        title="Generation",
        step_keys=("prompt", "generation", "citation"),
    ),
)

PIPELINE_GROUP_BY_KEY = {group.key: group for group in PIPELINE_GROUPS}
