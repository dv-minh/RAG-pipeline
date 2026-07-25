from __future__ import annotations

from typing import Any

from .base import BaseGenerator


class OpenAIGenerator(BaseGenerator):
    name = "openai"
    version = "1"

    def __init__(self, client: Any, model: str) -> None:
        self.client = client
        self.model = model

    def fingerprint_config(self) -> dict[str, object]:
        return {"model": self.model}

    def generate(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("Prompt must not be empty.")
        response = self.client.responses.create(model=self.model, input=prompt)
        answer = str(response.output_text).strip()
        if not answer:
            raise ValueError("OpenAI returned an empty answer.")
        return answer
