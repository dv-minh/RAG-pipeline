from __future__ import annotations


class FakeGenerator:
    name = "fake"
    version = "1"

    def generate(self, prompt: str) -> str:
        return f"Generated from prompt length: {len(prompt)}"


class FakeEmbedder:
    name = "fake"
    version = "1"

    def embed_query(self, query: str) -> list[float]:
        return [float(len(query))]
