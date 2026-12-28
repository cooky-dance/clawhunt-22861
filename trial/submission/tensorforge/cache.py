"""On-disk cache of decoded storages.

An entry is named after everything that determines it: the encoded bytes, the
codecs and the digest of the decoded bytes. Its content is the decoded bytes,
followed by a checked record of the decoding work if that cannot be derived.
The cache is an optimisation only, so no failure of it is ever reported.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import stat
from typing import Optional, Sequence, Union

_TRAILER = 8 + 32


def entry_name(encoded: bytes, codecs: Sequence[str], sha256: str) -> str:
    """Return the file name of the entry for one storage."""
    description = "\0".join([hashlib.sha256(encoded).hexdigest(), *codecs, "", sha256])
    return hashlib.sha256(description.encode("ascii")).hexdigest() + ".bin"


def _derived_work(codecs: Sequence[str], encoded_size: int, size: int) -> Optional[int]:
    """Return the total size of all decoding outputs, if the sizes determine it."""
    order = list(reversed(codecs))
    # Delta keeps the size, so one other codec leaves only two sizes.
    resizing = [step for step, codec in enumerate(order) if codec != "delta"]
    if len(resizing) > 1:
        return None
    first = resizing[0] if resizing else len(order)
    return first * encoded_size + (len(order) - first) * size


def _trailer(name: str, work: int) -> bytes:
    record = work.to_bytes(8, "little")
    return record + hashlib.sha256(name.encode("ascii") + record).digest()


class StorageCache:
    """Cache decoded storages in ``cache_dir``."""

    def __init__(self, cache_dir: Union[str, os.PathLike]) -> None:
        self.cache_dir = os.fsdecode(cache_dir)
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
        except OSError:
            pass

    def get(
        self, name: str, codecs: Sequence[str], encoded_size: int, size: int, sha256: str
    ) -> Optional[tuple[bytes, int]]:
        """Return the storage and its decoding work, or None without a sound entry."""
        work = _derived_work(codecs, encoded_size, size)
        expected = size if work is not None else size + _TRAILER
        path = os.path.join(self.cache_dir, name)
        flags = os.O_RDONLY
        for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
            flags |= getattr(os, flag, 0)
        try:
            if os.path.islink(path):
                return None
            with os.fdopen(os.open(path, flags), "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size != expected:
                    return None
                content = stream.read(expected + 1)
        except OSError:
            return None
        data = content[:size]
        if len(content) != expected or hashlib.sha256(data).hexdigest() != sha256:
            return None
        if work is None:
            work = int.from_bytes(content[size : size + 8], "little")
            if content[size:] != _trailer(name, work):
                return None
        return data, work

    def put(
        self, name: str, codecs: Sequence[str], encoded_size: int, data: bytes, work: int
    ) -> None:
        """Store a verified storage, replacing any entry atomically."""
        temporary = os.path.join(self.cache_dir, f".{secrets.token_hex(12)}.tmp")
        try:
            with open(temporary, "xb") as stream:
                stream.write(data)
                if _derived_work(codecs, encoded_size, len(data)) is None:
                    stream.write(_trailer(name, work))
            os.replace(temporary, os.path.join(self.cache_dir, name))
        except OSError:
            pass
        finally:
            try:
                os.remove(temporary)
            except OSError:
                pass

    def purge(self) -> int:
        """Delete all entries and return how many there were."""
        removed = 0
        for entry in os.listdir(self.cache_dir):
            if entry.endswith(".bin"):
                os.remove(os.path.join(self.cache_dir, entry))
                removed += 1
        return removed
