from __future__ import annotations

from src.models import Citation, SelectedContext, get_document_id, get_page_numbers, get_unit_id

from .base import BaseCitationBuilder


class DefaultCitationBuilder(BaseCitationBuilder):
    name = "default"
    version = "1"

    def build(self, context: SelectedContext) -> list[Citation]:
        citations = []
        seen: set[str] = set()
        for chunk in context.chunks:
            chunk_id = get_unit_id(chunk)
            if chunk_id in seen:
                continue
            pages = get_page_numbers(chunk)
            citations.append(
                Citation(
                    chunk_id=chunk_id,
                    document_id=get_document_id(chunk),
                    page_number=pages[0] if pages else None,
                )
            )
            seen.add(chunk_id)
        return citations
