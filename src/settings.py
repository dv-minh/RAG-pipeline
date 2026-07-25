from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _path_from_env(name: str, default: Path) -> Path:
    raw_value = os.getenv(name)
    return Path(raw_value).expanduser().resolve() if raw_value else default.resolve()


@dataclass(frozen=True, slots=True)
class Settings:
    openai_api_key: str | None
    openai_embedding_model: str
    openai_generation_model: str
    upload_dir: Path
    cache_dir: Path
    chroma_dir: Path

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_embedding_model=(
                os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
            ),
            openai_generation_model=(os.getenv("OPENAI_GENERATION_MODEL") or "gpt-5.6-luna"),
            upload_dir=_path_from_env(
                "UPLOAD_DIR",
                PROJECT_ROOT / "data" / "uploads",
            ),
            cache_dir=_path_from_env(
                "CACHE_DIR",
                PROJECT_ROOT / "data" / "cache",
            ),
            chroma_dir=_path_from_env(
                "CHROMA_DIR",
                PROJECT_ROOT / "data" / "chroma",
            ),
        )

    def ensure_directories(self) -> None:
        for directory in (self.upload_dir, self.cache_dir, self.chroma_dir):
            directory.mkdir(parents=True, exist_ok=True)
