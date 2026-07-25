from __future__ import annotations

import re

from src.models import StructuredDocument

from .base import BaseNormalizer


class DefaultNormalizer(BaseNormalizer):
    name = "default"
    version = "2"

    def normalize(self, document: StructuredDocument) -> StructuredDocument:
        normalized_blocks = []
        removed_empty = 0
        for block in document.blocks:
            content = block.page_content.replace("\r\n", "\n").replace("\r", "\n")
            lines = [line.rstrip() for line in content.splitlines()]
            content = "\n".join(lines)
            content = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", content).strip()
            if not content:
                removed_empty += 1
                continue
            normalized_blocks.append(block.model_copy(update={"page_content": content}, deep=True))

        metadata = {
            **document.metadata,
            "normalization": {
                "strategy": self.name,
                "removed_empty_blocks": removed_empty,
            },
        }
        return StructuredDocument(
            document_id=document.document_id,
            blocks=normalized_blocks,
            loader=document.loader,
            metadata=metadata,
        )
