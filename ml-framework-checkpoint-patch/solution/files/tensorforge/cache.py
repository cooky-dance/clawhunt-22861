"""On-disk cache of decoded storages."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from contextlib import suppress
from typing import Optional, Sequence, Union

from .codecs import count_unknown_sizes
from .fileio import open_regular, replace_file


def cache_key(encoded: bytes, codecs: Sequence[str], nbytes: int, sha256: str) -> str:
    """Return the key of a storage, which covers everything its validity depends on."""
    parts = [hashlib.sha256(encoded).hexdigest(), list(codecs), nbytes, sha256]
    return hashlib.sha256(json.dumps(parts).encode("ascii")).hexdigest()


def _pack_sizes(key: str, sizes: Sequence[int]) -> bytes:
    if not sizes:
        return b""
    packed = struct.pack(f"<{len(sizes)}I", *sizes)
    return packed + hashlib.sha256(key.encode("ascii") + packed).digest()


class StorageCache:
    """Cache of storages that were decoded successfully.

    An entry shows that one particular encoded member decodes to its content.
    It is not used for the same content in another encoding, because that
    encoding may be invalid.

    The file ``<key>.bin`` holds the decoded bytes. Output sizes of decoding
    steps that do not follow from the codecs come after them, with a checksum:
    they count towards the work limit of a load.

    The cache is only an optimisation, so no failure to use it is an error.
    """

    def __init__(self, cache_dir: Union[str, os.PathLike]) -> None:
        self.cache_dir = os.fsdecode(cache_dir)
        with suppress(OSError):
            os.makedirs(self.cache_dir, exist_ok=True)

    def _entry_path(self, key: str) -> str:
        return os.path.join(self.cache_dir, f"{key}.bin")

    def get(
        self, key: str, codecs: Sequence[str], nbytes: int, sha256: str
    ) -> Optional[tuple[bytes, list[int]]]:
        """Return the storage and the output sizes of its decoding steps.

        Returns None if there is no intact entry.
        """
        unknown = count_unknown_sizes(codecs)
        tail_bytes = len(_pack_sizes(key, [0] * unknown))
        try:
            with open_regular(self._entry_path(key)) as stream:
                data = stream.read(nbytes)
                tail = stream.read(tail_bytes + 1)
        except OSError:
            return None
        if len(tail) != tail_bytes or hashlib.sha256(data).hexdigest() != sha256:
            return None
        sizes = list(struct.unpack_from(f"<{unknown}I", tail))
        if tail != _pack_sizes(key, sizes):
            return None
        return data, sizes + [nbytes] * (len(codecs) - unknown)

    def put(self, key: str, codecs: Sequence[str], data: bytes, sizes: Sequence[int]) -> None:
        """Store a decoded storage with the output sizes of its decoding steps."""
        path = self._entry_path(key)
        content = data + _pack_sizes(key, sizes[: count_unknown_sizes(codecs)])
        with suppress(OSError):
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            replace_file(path, content)

    def purge(self) -> int:
        """Delete all entries and return how many there were."""
        removed = 0
        for entry in os.listdir(self.cache_dir):
            if entry.endswith(".bin"):
                os.remove(os.path.join(self.cache_dir, entry))
                removed += 1
        return removed
