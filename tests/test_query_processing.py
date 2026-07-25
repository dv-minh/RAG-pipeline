from __future__ import annotations

import pytest

from src.m02_retrieval.s01_query_processing import NormalizedQueryProcessor


def test_normalized_query_processor_preserves_original_and_collapses_whitespace() -> None:
    processor = NormalizedQueryProcessor()

    result = processor.process("  Điện năng\n\t tái tạo  ")

    assert result.original_query == "  Điện năng\n\t tái tạo  "
    assert result.queries == ["Điện năng tái tạo"]
    assert result.metadata == {"strategy": "normalized", "changed": True}


def test_normalized_query_processor_reports_unchanged_query() -> None:
    result = NormalizedQueryProcessor().process("Already normalized")

    assert result.queries == ["Already normalized"]
    assert result.metadata["changed"] is False


def test_normalized_query_processor_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        NormalizedQueryProcessor().process(" \n\t ")
