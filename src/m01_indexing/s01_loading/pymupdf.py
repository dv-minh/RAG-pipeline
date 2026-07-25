from __future__ import annotations

import pymupdf
from langchain_core.documents import Document

from src.models import DocumentSource, StructuredDocument, create_block_document

from .base import BaseLoader


class PyMuPDFLoader(BaseLoader):
    name = "pymupdf"
    version = "2"

    def load(self, source: DocumentSource) -> StructuredDocument:
        if not source.uri.is_file():
            raise FileNotFoundError(f"PDF source does not exist: {source.uri}")

        blocks: list[Document] = []
        try:
            with pymupdf.open(source.uri) as pdf:
                if pdf.needs_pass:
                    raise ValueError("The PDF is encrypted and requires a password.")

                page_count = pdf.page_count
                pdf_metadata = {
                    key: value
                    for key, value in (pdf.metadata or {}).items()
                    if value not in (None, "")
                }
                for page_index, page in enumerate(pdf):
                    extracted = page.get_text("blocks", sort=True)
                    for order, raw_block in enumerate(extracted):
                        x0, y0, x1, y1, text, block_number, block_type = raw_block[:7]
                        content = str(text).strip()
                        if not content:
                            continue
                        blocks.append(
                            create_block_document(
                                block_id=(
                                    f"{source.document_id}:p{page_index + 1}:b{int(block_number)}"
                                ),
                                document_id=source.document_id,
                                content=content,
                                block_type="text" if int(block_type) == 0 else "other",
                                page_number=page_index + 1,
                                metadata={
                                    "bbox": [
                                        round(float(x0), 2),
                                        round(float(y0), 2),
                                        round(float(x1), 2),
                                        round(float(y1), 2),
                                    ],
                                    "block_number": int(block_number),
                                    "page_order": order,
                                },
                            )
                        )
        except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
            raise ValueError(f"Unable to read PDF '{source.file_name}': {exc}") from exc

        metadata = {
            **source.metadata,
            "file_name": source.file_name,
            "mime_type": source.mime_type,
            "page_count": page_count,
            "pdf_metadata": pdf_metadata,
        }
        if not blocks:
            metadata["warnings"] = [
                "No extractable text was found. Try the Marker PDF loader for scanned PDFs."
            ]
        return StructuredDocument(
            document_id=source.document_id,
            blocks=blocks,
            loader=self.name,
            metadata=metadata,
        )
