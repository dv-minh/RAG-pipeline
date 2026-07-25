from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseCache(ABC):
    @abstractmethod
    def get(self, key: str) -> Any | None:
        raise NotImplementedError

    @abstractmethod
    def set(self, key: str, value: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> int:
        raise NotImplementedError


class LocalCache(BaseCache):
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path_for(self, key: str) -> Path:
        return self.directory / f"{key}.pkl"

    def get(self, key: str) -> Any | None:
        path = self._path_for(key)
        if not path.exists():
            return None
        try:
            with path.open("rb") as cache_file:
                return pickle.load(cache_file)
        except (OSError, pickle.PickleError, EOFError):
            return None

    def set(self, key: str, value: Any) -> None:
        path = self._path_for(key)
        temporary_path = path.with_suffix(".tmp")
        with temporary_path.open("wb") as cache_file:
            pickle.dump(value, cache_file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(path)

    def clear(self) -> int:
        removed = 0
        for path in self.directory.iterdir():
            if path.is_file() and path.suffix in {".pkl", ".tmp"}:
                path.unlink()
                removed += 1
        return removed
