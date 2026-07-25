from __future__ import annotations

from src.m03_generation.s01_prompt import BasePromptBuilder
from src.m03_generation.s02_generation import BaseGenerator
from src.m03_generation.s03_citation import BaseCitationBuilder
from src.models import (
    Citation,
    GenerationRequest,
    GenerationResult,
    PipelineResult,
    SelectedContext,
    StepResult,
)
from src.orchestration import StepExecutor, get_fingerprint_config


class GenerationPipeline:
    """GenerationRequest -> GenerationResult."""

    def __init__(
        self,
        *,
        prompt_builder: BasePromptBuilder,
        generator: BaseGenerator,
        citation_builder: BaseCitationBuilder,
        executor: StepExecutor,
    ) -> None:
        self.prompt_builder = prompt_builder
        self.generator = generator
        self.citation_builder = citation_builder
        self.executor = executor

    def build_prompt(self, request: GenerationRequest) -> StepResult[str]:
        output, trace = self.executor.execute(
            step="prompt",
            component=self.prompt_builder,
            input_value=request,
            action=self.prompt_builder.build,
            use_cache=False,
        )
        return StepResult(output=output, trace=trace)

    def generate(self, prompt: str) -> StepResult[str]:
        output, trace = self.executor.execute(
            step="generation",
            component=self.generator,
            input_value=prompt,
            action=self.generator.generate,
            use_cache=False,
            configuration=get_fingerprint_config(self.generator),
        )
        return StepResult(output=output, trace=trace)

    def build_citations(
        self,
        context: SelectedContext,
    ) -> StepResult[list[Citation]]:
        output, trace = self.executor.execute(
            step="citation",
            component=self.citation_builder,
            input_value=context,
            action=self.citation_builder.build,
            use_cache=False,
        )
        return StepResult(output=output, trace=trace)

    def run(self, request: GenerationRequest) -> PipelineResult[GenerationResult]:
        prompt = self.build_prompt(request)
        answer = self.generate(prompt.output)
        citations = self.build_citations(request.context)
        return PipelineResult(
            pipeline="generation",
            output=GenerationResult(answer=answer.output, citations=citations.output),
            traces=[prompt.trace, answer.trace, citations.trace],
        )
