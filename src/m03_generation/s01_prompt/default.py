from __future__ import annotations

from src.models import GenerationRequest, get_unit_id

from .base import BasePromptBuilder


class DefaultPromptBuilder(BasePromptBuilder):
    name = "default"
    version = "1"

    def build(self, request: GenerationRequest) -> str:
        context_parts = []
        for chunk in request.context.chunks:
            pages = chunk.metadata.get("page_numbers", [])
            location = f", pages={pages}" if pages else ""
            context_parts.append(f"[chunk_id={get_unit_id(chunk)}{location}]\n{chunk.page_content}")
        context = "\n\n---\n\n".join(context_parts) or "(No context was selected.)"
        return (
            "Answer the user's question using only the supplied context. "
            "If the context is insufficient, say so explicitly. Do not invent sources.\n\n"
            f"Question:\n{request.query}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )
