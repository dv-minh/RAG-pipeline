from __future__ import annotations

import pytest

from src.models import StructuredDocument, create_block_document


@pytest.fixture
def structured_document() -> StructuredDocument:
    return StructuredDocument(
        document_id="document-1",
        loader="test",
        blocks=[
            create_block_document(
                block_id="block-1",
                document_id="document-1",
                content="# Introduction\n\n" + ("Alpha beta gamma. " * 80),
                block_type="markdown",
                page_number=1,
            ),
            create_block_document(
                block_id="block-2",
                document_id="document-1",
                content="## Details\n\nA short second section.",
                block_type="markdown",
                page_number=2,
            ),
        ],
    )
