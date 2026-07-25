from __future__ import annotations

import re
from typing import Any

from langchain_core.documents import Document

from src.models import DocumentSource, StructuredDocument, create_block_document

from .base import BaseLoader

PAGE_SEPARATOR = "-" * 48
PAGE_PATTERN = re.compile(
    rf"^\{{(\d+)\}}{re.escape(PAGE_SEPARATOR)}[ \t]*\r?$",
    re.MULTILINE,
)


class MarkerPDFLoader(BaseLoader):
    name = "marker_pdf"
    version = "4"

    def __init__(self, converter: Any | None = None) -> None:
        self.converter = converter

    def _get_converter(self) -> Any:
        if self.converter is None:
            from marker.converters.pdf import PdfConverter
            from marker.models import create_model_dict

            self.converter = PdfConverter(
                artifact_dict=create_model_dict(),
                config={
                    "disable_ocr": True,
                    "extract_images": False,
                    "mode": "fast",
                    "paginate_output": True,
                    "page_separator": PAGE_SEPARATOR,
                    "use_llm": False,
                },
            )
        return self.converter

    def load(self, source: DocumentSource) -> StructuredDocument:
        if not source.uri.is_file():
            raise FileNotFoundError(f"PDF source does not exist: {source.uri}")

        from marker.output import text_from_rendered

        try:
            converter = self._get_converter()
            rendered = converter(str(source.uri))
            markdown, extension, _images = text_from_rendered(rendered)
        except Exception as exc:
            raise ValueError(f"Marker could not process '{source.file_name}': {exc}") from exc

        blocks = self._to_blocks(source.document_id, markdown)
        marker_count = len(PAGE_PATTERN.findall(markdown))
        converter_page_count = getattr(converter, "page_count", None)
        if isinstance(converter_page_count, int) and converter_page_count >= 0:
            page_count = converter_page_count
        elif marker_count:
            page_count = marker_count
        else:
            page_count = 1 if markdown.strip() else 0

        rendered_metadata = getattr(rendered, "metadata", {}) or {}
        metadata = {
            **source.metadata,
            "file_name": source.file_name,
            "mime_type": source.mime_type,
            "output_format": extension,
            "marker": rendered_metadata,
            "page_count": page_count,
        }
        if not blocks:
            metadata["warnings"] = ["Marker returned no textual Markdown content."]
        return StructuredDocument(
            document_id=source.document_id,
            blocks=blocks,
            loader=self.name,
            metadata=metadata,
        )

    @staticmethod
    def _to_blocks(document_id: str, markdown: str) -> list[Document]:
        if not markdown.strip():
            return []
        return [
            create_block_document(
                block_id=f"{document_id}:marker",
                document_id=document_id,
                content=markdown,
                block_type="markdown",
                page_number=None,
                metadata={
                    "page_separator": PAGE_SEPARATOR,
                    "page_markers_preserved": True,
                },
            )
        ]
