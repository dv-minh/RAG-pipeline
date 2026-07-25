from __future__ import annotations

from types import SimpleNamespace

import pymupdf
import pytest

from src.m01_indexing.s01_loading import MarkerPDFLoader, PyMuPDFLoader
from src.models import (
    DocumentSource,
    get_heading_path,
    get_page_number,
    get_unit_id,
    get_unit_type,
)


def source_for(path) -> DocumentSource:
    return DocumentSource(
        document_id="doc",
        uri=path,
        file_name=path.name,
        mime_type="application/pdf",
    )


def create_pdf(path, pages: list[str]) -> None:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.save(path)
    document.close()


def test_pymupdf_loader_extracts_ordered_blocks_and_pages(tmp_path) -> None:
    path = tmp_path / "two-pages.pdf"
    create_pdf(path, ["First page", "Second page"])

    result = PyMuPDFLoader().load(source_for(path))

    assert result.loader == "pymupdf"
    assert [get_page_number(block) for block in result.blocks] == [1, 2]
    assert [block.page_content for block in result.blocks] == ["First page", "Second page"]
    assert get_unit_id(result.blocks[0]) == "doc:p1:b0"
    assert get_unit_type(result.blocks[0]) == "block"
    assert len(result.blocks[0].metadata["bbox"]) == 4
    assert result.metadata["page_count"] == 2


def test_pymupdf_loader_warns_when_pdf_has_no_text(tmp_path) -> None:
    path = tmp_path / "blank.pdf"
    create_pdf(path, [""])

    result = PyMuPDFLoader().load(source_for(path))

    assert result.blocks == []
    assert "Marker PDF loader" in result.metadata["warnings"][0]


def test_pymupdf_loader_rejects_invalid_pdf(tmp_path) -> None:
    path = tmp_path / "invalid.pdf"
    path.write_text("not a PDF", encoding="utf-8")

    with pytest.raises(ValueError, match="Unable to read PDF"):
        PyMuPDFLoader().load(source_for(path))


def test_marker_loader_preserves_paginated_markdown_in_one_block(monkeypatch, tmp_path) -> None:
    path = tmp_path / "marker.pdf"
    create_pdf(path, ["placeholder"])
    separator = "-" * 48
    markdown = (
        f"{{0}}{separator}\n# Introduction\n\nText and $x$.\n\n"
        f"{{1}}{separator}\n## Details\n\n| A | B |\n|---|---|"
    )
    rendered = SimpleNamespace(metadata={"pages": 2})

    class Converter:
        page_count = 4

        def __call__(self, file_path: str):
            assert file_path == str(path)
            return rendered

    monkeypatch.setattr(
        "marker.output.text_from_rendered",
        lambda value: (markdown, "md", {"image": object()}),
    )
    result = MarkerPDFLoader(converter=Converter()).load(source_for(path))

    assert len(result.blocks) == 1
    assert get_unit_id(result.blocks[0]) == "doc:marker"
    assert result.blocks[0].page_content == markdown
    assert get_page_number(result.blocks[0]) is None
    assert get_heading_path(result.blocks[0]) == []
    assert result.blocks[0].metadata["page_separator"] == separator
    assert result.blocks[0].metadata["page_markers_preserved"] is True
    assert get_unit_type(result.blocks[0]) == "block"
    assert result.metadata["page_count"] == 4
    assert "image_count" not in result.metadata


def test_marker_page_pattern_requires_a_complete_line() -> None:
    separator = "-" * 48
    markdown = f"Before {{7}}{separator} after\n\nStill the same page."

    blocks = MarkerPDFLoader._to_blocks("doc", markdown)

    assert len(blocks) == 1
    assert get_page_number(blocks[0]) is None
    assert blocks[0].page_content == markdown


def test_marker_page_pattern_supports_crlf_and_marker_count_fallback(
    monkeypatch,
    tmp_path,
) -> None:
    path = tmp_path / "marker-crlf.pdf"
    create_pdf(path, ["placeholder"])
    separator = "-" * 48
    markdown = f"{{0}}{separator}\r\nFirst\r\n{{1}}{separator}\r\nSecond"
    rendered = SimpleNamespace(metadata={})

    class Converter:
        def __call__(self, file_path: str):
            return rendered

    monkeypatch.setattr(
        "marker.output.text_from_rendered",
        lambda value: (markdown, "md", {}),
    )
    result = MarkerPDFLoader(converter=Converter()).load(source_for(path))

    assert len(result.blocks) == 1
    assert result.blocks[0].page_content == markdown
    assert result.metadata["page_count"] == 2


def test_marker_loader_warns_when_markdown_is_empty(monkeypatch, tmp_path) -> None:
    path = tmp_path / "marker-empty.pdf"
    create_pdf(path, ["placeholder"])
    rendered = SimpleNamespace(metadata={})

    class Converter:
        page_count = 1

        def __call__(self, file_path: str):
            return rendered

    monkeypatch.setattr(
        "marker.output.text_from_rendered",
        lambda value: (" \r\n", "md", {}),
    )
    result = MarkerPDFLoader(converter=Converter()).load(source_for(path))

    assert result.blocks == []
    assert result.metadata["page_count"] == 1
    assert result.metadata["warnings"] == ["Marker returned no textual Markdown content."]


def test_marker_converter_disables_ocr_and_image_extraction(monkeypatch) -> None:
    captured = {}

    class Converter:
        def __init__(self, *, artifact_dict, config):
            captured["artifact_dict"] = artifact_dict
            captured["config"] = config

    monkeypatch.setattr("marker.converters.pdf.PdfConverter", Converter)
    monkeypatch.setattr("marker.models.create_model_dict", lambda: {"models": "fake"})

    converter = MarkerPDFLoader()._get_converter()

    assert isinstance(converter, Converter)
    assert captured["config"]["disable_ocr"] is True
    assert captured["config"]["extract_images"] is False
