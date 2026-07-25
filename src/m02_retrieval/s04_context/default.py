from __future__ import annotations

from src.models import CandidateSet, SelectedContext

from .base import BaseContextBuilder

DEFAULT_MAX_CHUNKS = 5
DEFAULT_MAX_CHARACTERS = 12_000


class DefaultContextBuilder(BaseContextBuilder):
    name = "default"
    version = "3"

    def __init__(
        self,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        max_characters: int = DEFAULT_MAX_CHARACTERS,
    ) -> None:
        if max_chunks <= 0:
            raise ValueError("max_chunks must be greater than zero.")
        if max_characters <= 0:
            raise ValueError("max_characters must be greater than zero.")
        self.max_chunks = max_chunks
        self.max_characters = max_characters

    def fingerprint_config(self) -> dict[str, object]:
        return {
            "max_chunks": self.max_chunks,
            "max_characters": self.max_characters,
        }

    def build(self, candidates: CandidateSet) -> SelectedContext:
        selected = []
        selected_scores = []
        character_count = 0
        for candidate in candidates.candidates:
            if len(selected) >= self.max_chunks:
                break
            next_count = character_count + len(candidate.chunk.page_content)
            if next_count > self.max_characters:
                if selected:
                    break
                continue
            selected.append(candidate.chunk)
            selected_scores.append(candidate.score)
            character_count = next_count

        return SelectedContext(
            query=candidates.query,
            chunks=selected,
            metadata={
                "scores": selected_scores,
                "character_count": character_count,
                "max_chunks": self.max_chunks,
                "max_characters": self.max_characters,
            },
        )
