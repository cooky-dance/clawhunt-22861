"""On-disk cache of decoded storages."""

from __future__ import annotations

import os
from typing import Optional, Union


class StorageCache:
    """Cache decoded storages in ``cache_dir``, keyed by their SHA-256."""

    def __init__(self, cache_dir: Union[str, os.PathLike]) -> None:
        self.cache_dir = os.fspath(cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)

    def _entry_path(self, sha256: str) -> str:
        return os.path.join(self.cache_dir, f"{sha256}.bin")

    def get(self, sha256: str) -> Optional[bytes]:
        """Return the cached storage, or None if there is no entry for it."""
        try:
            with open(self._entry_path(sha256), "rb") as stream:
                return stream.read()
        except FileNotFoundError:
            return None

    def put(self, sha256: str, data: bytes) -> None:
        """Store ``data`` under its digest."""
        with open(self._entry_path(sha256), "wb") as stream:
            stream.write(data)

    def purge(self) -> int:
        """Delete all entries and return how many there were."""
        removed = 0
        for entry in os.listdir(self.cache_dir):
            if entry.endswith(".bin"):
                os.remove(os.path.join(self.cache_dir, entry))
                removed += 1
        return removed
