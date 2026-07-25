from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.documents import Document

from src.models import (
    ChunkingRequest,
    ChunkSet,
    get_block_type,
    get_page_number,
    get_unit_id,
)

from .base import BaseChunker

DEFAULT_MIN_CHUNK_SIZE = 150
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100

from .utils import build_splitter, make_chunk_from_provenance, validate_splitter_settings

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE_PATTERN = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True, slots=True)
class ContentSpan:
    start: int
    end: int
    source_block_id: str
    page_number: int | None


@dataclass(slots=True)
class LogicalDocument:
    content: str
    spans: list[ContentSpan]
    has_markdown: bool


@dataclass(slots=True)
class MarkdownSection:
    content: str
    heading_paths: list[list[str]]
    start: int
    end: int


class FormatAwareChunker(BaseChunker):
    name = "format_aware"
    version = "5"

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        min_chunk_size: int = DEFAULT_MIN_CHUNK_SIZE,
    ) -> None:
        validate_splitter_settings(chunk_size, chunk_overlap, min_chunk_size)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.length_function: Callable[[str], int] = len
        self.splitter = build_splitter(
            chunk_size,
            chunk_overlap,
            add_start_index=True,
            length_function=self.length_function,
        )

    def fingerprint_config(self) -> dict[str, object]:
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "min_chunk_size": self.min_chunk_size,
        }

    def chunk(self, request: ChunkingRequest) -> ChunkSet:
        chunks = []
        logical_document = self._build_logical_document(request.document.blocks)
        sections = self._sections(logical_document.content)
        sections = self._attach_heading_only_sections(
            sections,
            logical_document.content,
        )
        sections = self._merge_small_sections(
            sections,
            logical_document.content,
        )
        for section in sections:
            heading_path = self._common_heading_path(section.heading_paths)
            section_heading_paths = self._unique_heading_paths(section.heading_paths)
            for content, start, end in self._split_section(section):
                if self._is_heading_only_content(content):
                    continue
                source_block_ids, page_numbers = self._provenance(
                    logical_document.spans,
                    start,
                    end,
                )
                chunks.append(
                    make_chunk_from_provenance(
                        document_id=request.document.document_id,
                        source_block_ids=source_block_ids,
                        page_numbers=page_numbers,
                        content=content,
                        index=len(chunks),
                        strategy=self.name,
                        chunk_size=self.chunk_size,
                        chunk_overlap=self.chunk_overlap,
                        min_chunk_size=self.min_chunk_size,
                        heading_path=heading_path,
                        section_heading_paths=section_heading_paths,
                        section_type=(
                            "markdown_section" if logical_document.has_markdown else "block"
                        ),
                    )
                )
        return ChunkSet(
            chunks=chunks,
            strategy=self.name,
            metadata={
                "document_id": request.document.document_id,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "min_chunk_size": self.min_chunk_size,
            },
        )

    @staticmethod
    def _page_marker(line: str, page_separator: str | None) -> int | None:
        if not page_separator:
            return None
        marker = re.fullmatch(
            rf"\{{(\d+)\}}{re.escape(page_separator)}[ \t]*",
            line.rstrip("\r\n"),
        )
        return int(marker.group(1)) + 1 if marker else None

    @classmethod
    def _build_logical_document(cls, blocks: list[Document]) -> LogicalDocument:
        content_parts: list[str] = []
        spans: list[ContentSpan] = []
        position = 0

        def append_content(
            content: str,
            source_block_id: str | None = None,
            page_number: int | None = None,
        ) -> None:
            nonlocal position
            content_parts.append(content)
            if source_block_id is not None and content:
                spans.append(
                    ContentSpan(
                        start=position,
                        end=position + len(content),
                        source_block_id=source_block_id,
                        page_number=page_number,
                    )
                )
            position += len(content)

        has_content = False
        for block in blocks:
            if not block.page_content:
                continue
            if has_content:
                append_content("\n\n")
            has_content = True

            page_separator = block.metadata.get("page_separator")
            if not isinstance(page_separator, str):
                page_separator = None
            lines = block.page_content.splitlines(keepends=True)
            page_markers = [cls._page_marker(line, page_separator) for line in lines]
            current_page = get_page_number(block)
            if current_page is None and any(page is not None for page in page_markers):
                current_page = 1

            for line, marker_page in zip(lines, page_markers, strict=True):
                if marker_page is not None:
                    current_page = marker_page
                    continue
                append_content(line, get_unit_id(block), current_page)

        return LogicalDocument(
            content="".join(content_parts),
            spans=spans,
            has_markdown=any(get_block_type(block) == "markdown" for block in blocks),
        )

    @staticmethod
    def _sections(content: str) -> list[MarkdownSection]:
        heading_path: list[str] = []
        section_heading: list[str] = []
        section_start = 0
        sections: list[MarkdownSection] = []
        in_fence = False

        def flush(end: int) -> None:
            raw_content = content[section_start:end]
            leading_whitespace = len(raw_content) - len(raw_content.lstrip())
            trailing_whitespace = len(raw_content) - len(raw_content.rstrip())
            start = section_start + leading_whitespace
            trimmed_end = end - trailing_whitespace
            text = content[start:trimmed_end]
            if text:
                sections.append(
                    MarkdownSection(
                        content=text,
                        heading_paths=[list(section_heading)],
                        start=start,
                        end=trimmed_end,
                    )
                )

        position = 0
        for line in content.splitlines(keepends=True):
            line_without_ending = line.rstrip("\r\n")
            heading = None if in_fence else HEADING_PATTERN.match(line_without_ending)
            if heading:
                flush(position)
                level = len(heading.group(1))
                heading_path = heading_path[: level - 1]
                heading_path.append(heading.group(2).strip())
                section_heading = list(heading_path)
                section_start = position
            if FENCE_PATTERN.match(line_without_ending):
                in_fence = not in_fence
            position += len(line)
        flush(len(content))
        return sections

    @staticmethod
    def _is_heading_only_content(content: str) -> bool:
        lines = content.splitlines()
        if not lines or HEADING_PATTERN.match(lines[0]) is None:
            return False
        return not "\n".join(lines[1:]).strip()

    @staticmethod
    def _is_ancestor(ancestor: list[str], descendant: list[str]) -> bool:
        return len(ancestor) < len(descendant) and descendant[: len(ancestor)] == ancestor

    @classmethod
    def _attach_heading_only_sections(
        cls,
        sections: list[MarkdownSection],
        logical_content: str,
    ) -> list[MarkdownSection]:
        normalized: list[MarkdownSection] = []
        pending: list[MarkdownSection] = []
        for section in sections:
            if cls._is_heading_only_content(section.content):
                pending.append(section)
                continue

            section_path = section.heading_paths[-1]
            compatible = [
                candidate
                for candidate in pending
                if cls._is_ancestor(candidate.heading_paths[-1], section_path)
            ]
            if compatible:
                start = compatible[0].start
                heading_paths = [
                    path for candidate in compatible for path in candidate.heading_paths
                ]
                section = MarkdownSection(
                    content=logical_content[start : section.end],
                    heading_paths=[*heading_paths, *section.heading_paths],
                    start=start,
                    end=section.end,
                )
            pending.clear()
            normalized.append(section)
        return normalized

    @staticmethod
    def _first_heading_path(section: MarkdownSection) -> list[str]:
        return section.heading_paths[0] if section.heading_paths else []

    @staticmethod
    def _last_heading_path(section: MarkdownSection) -> list[str]:
        return section.heading_paths[-1] if section.heading_paths else []

    @classmethod
    def _can_merge(cls, left: MarkdownSection, right: MarkdownSection) -> bool:
        left_path = cls._last_heading_path(left)
        right_path = cls._first_heading_path(right)

        if left_path and right_path and left_path[0] != right_path[0]:
            return False
        if cls._is_ancestor(left_path, right_path) or cls._is_ancestor(
            right_path,
            left_path,
        ):
            return True
        return (
            len(left_path) > 1
            and len(left_path) == len(right_path)
            and left_path[:-1] == right_path[:-1]
        )

    @staticmethod
    def _merge_sections(
        left: MarkdownSection,
        right: MarkdownSection,
        logical_content: str,
    ) -> MarkdownSection:
        return MarkdownSection(
            content=logical_content[left.start : right.end],
            heading_paths=[*left.heading_paths, *right.heading_paths],
            start=left.start,
            end=right.end,
        )

    def _merge_small_sections(
        self,
        sections: list[MarkdownSection],
        logical_content: str,
    ) -> list[MarkdownSection]:
        merged = list(sections)
        index = 0
        while index < len(merged):
            section = merged[index]
            if self.length_function(section.content) >= self.min_chunk_size:
                index += 1
                continue

            if index + 1 < len(merged) and self._can_merge(section, merged[index + 1]):
                candidate = self._merge_sections(section, merged[index + 1], logical_content)
                if self.length_function(candidate.content) <= self.chunk_size:
                    merged[index : index + 2] = [candidate]
                    continue

            if index > 0 and self._can_merge(merged[index - 1], section):
                candidate = self._merge_sections(merged[index - 1], section, logical_content)
                if self.length_function(candidate.content) <= self.chunk_size:
                    merged[index - 1 : index + 1] = [candidate]
                    index -= 1
                    continue

            index += 1
        return merged

    @staticmethod
    def _unique_heading_paths(heading_paths: list[list[str]]) -> list[list[str]]:
        unique: list[list[str]] = []
        for path in heading_paths:
            if path and path not in unique:
                unique.append(list(path))
        return unique

    @staticmethod
    def _common_heading_path(heading_paths: list[list[str]]) -> list[str]:
        if not heading_paths:
            return []
        common = list(heading_paths[0])
        for path in heading_paths[1:]:
            common_length = 0
            for left, right in zip(common, path, strict=False):
                if left != right:
                    break
                common_length += 1
            common = common[:common_length]
            if not common:
                break
        return common

    def _split_section(self, section: MarkdownSection) -> list[tuple[str, int, int]]:
        if self.length_function(section.content) <= self.chunk_size:
            return [(section.content, section.start, section.end)]

        parts: list[tuple[str, int, int]] = []
        for document in self.splitter.create_documents([section.content]):
            raw_content = document.page_content
            leading_whitespace = len(raw_content) - len(raw_content.lstrip())
            content = raw_content.strip()
            if not content:
                continue
            relative_start = document.metadata["start_index"] + leading_whitespace
            start = section.start + relative_start
            parts.append((content, start, start + len(content)))
        return parts

    @staticmethod
    def _provenance(
        spans: list[ContentSpan],
        start: int,
        end: int,
    ) -> tuple[list[str], list[int]]:
        source_block_ids: list[str] = []
        page_numbers: list[int] = []
        for span in spans:
            if span.start >= end:
                break
            if span.end <= start:
                continue
            if span.source_block_id not in source_block_ids:
                source_block_ids.append(span.source_block_id)
            if span.page_number is not None and span.page_number not in page_numbers:
                page_numbers.append(span.page_number)
        return source_block_ids, page_numbers
