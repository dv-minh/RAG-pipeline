from __future__ import annotations

from src.m03_generation.pipeline import GenerationPipeline
from src.m03_generation.s01_prompt import DefaultPromptBuilder
from src.m03_generation.s03_citation import DefaultCitationBuilder
from src.models import GenerationRequest, SelectedContext, create_chunk_document
from src.orchestration import LocalCache, StepExecutor
from tests.fakes import FakeGenerator


def test_generation_pipeline_builds_prompt_answer_and_citations(tmp_path) -> None:
    context = SelectedContext(
        query="Question?",
        chunks=[
            create_chunk_document(
                chunk_id="chunk-1",
                document_id="doc",
                content="Grounded context.",
                index=0,
                source_block_ids=["block"],
                strategy="test",
                metadata={"page_numbers": [2]},
            )
        ],
    )
    pipeline = GenerationPipeline(
        prompt_builder=DefaultPromptBuilder(),
        generator=FakeGenerator(),
        citation_builder=DefaultCitationBuilder(),
        executor=StepExecutor(LocalCache(tmp_path)),
    )

    result = pipeline.run(GenerationRequest(query="Question?", context=context))

    assert result.output.answer.startswith("Generated from prompt length:")
    assert result.output.citations[0].chunk_id == "chunk-1"
    assert result.output.citations[0].page_number == 2
    assert [trace.step for trace in result.traces] == [
        "prompt",
        "generation",
        "citation",
    ]
