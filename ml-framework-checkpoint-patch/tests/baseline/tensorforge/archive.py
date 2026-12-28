"""Access to the members of a format 2 package."""

from __future__ import annotations

import os
import zipfile
from typing import Iterator, Optional, Union

from .errors import CheckpointError
from .limits import MAX_MEMBERS

_COMPRESSION = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
_FLAG_ENCRYPTED = 0x1


class PackageReader:
    """Read members of the package at ``path``.

    ``key`` is the signing key supplied by the caller, if any.
    """

    def __init__(self, path: Union[str, os.PathLike], key: Optional[bytes] = None) -> None:
        self.path = os.fspath(path)
        self.key = key
        self._zip = zipfile.ZipFile(self.path)
        try:
            self._check_members()
        except CheckpointError:
            self._zip.close()
            raise

    def _check_members(self) -> None:
        infos = self._zip.infolist()
        if len(infos) > MAX_MEMBERS:
            raise CheckpointError(f"package has more than {MAX_MEMBERS} members")
        for info in infos:
            if info.compress_type not in _COMPRESSION or info.flag_bits & _FLAG_ENCRYPTED:
                raise CheckpointError(f"unsupported member encoding: {info.filename!r}")

    def __enter__(self) -> "PackageReader":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._zip.close()

    def members(self) -> Iterator[zipfile.ZipInfo]:
        """Iterate over the members in directory order."""
        return iter(self._zip.infolist())

    def has(self, name: str) -> bool:
        """Tell whether the package has a member called ``name``."""
        return name in self._zip.NameToInfo

    def read(self, member: Union[str, zipfile.ZipInfo], limit: int) -> bytes:
        """Return the content of ``member``, which may hold at most ``limit`` bytes."""
        if isinstance(member, str):
            if not self.has(member):
                raise CheckpointError(f"package has no member {member!r}")
            member = self._zip.getinfo(member)
        if member.file_size > limit:
            raise CheckpointError(f"member {member.filename!r} is larger than {limit} bytes")
        with self._zip.open(member) as stream:
            return stream.read(limit + 1)
