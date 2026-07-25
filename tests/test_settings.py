from __future__ import annotations

from src.settings import Settings


def test_embedding_model_defaults_to_text_embedding_3_small(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_EMBEDDING_MODEL", raising=False)

    settings = Settings.from_env()

    assert settings.openai_embedding_model == "text-embedding-3-small"


def test_embedding_model_can_be_overridden(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "custom-embedding-model")

    settings = Settings.from_env()

    assert settings.openai_embedding_model == "custom-embedding-model"
