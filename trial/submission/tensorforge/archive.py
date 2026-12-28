"""Access to the members of a format 2 package.

This is a deliberately small zip reader. It looks at no more of the central
directory than the member limit requires and accepts no ambiguous archives.
"""

from __future__ import annotations

import encodings.cp437  # noqa: F401 - so that loading a package imports nothing
import os
import struct
import zipfile
import zlib
from dataclasses import dataclass
from typing import BinaryIO, Iterator

from .deadline import Deadline
from .errors import CheckpointError
from .inflate import CHUNK, inflate
from .limits import MAX_MEMBERS

_END = struct.Struct("<4s4H2LH")
_END64 = struct.Struct("<4sQ2H2L4Q")
_LOCATOR64 = struct.Struct("<4sLQL")
_CENTRAL = struct.Struct("<4s6H3L5H2L")
_LOCAL = struct.Struct("<4s5H3L2H")

_COMPRESSION = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
_FLAG_UNSUPPORTED = 0x1 | 0x20 | 0x40  # encrypted or patched data
_FLAG_UTF8 = 0x800
_FULL32 = 0xFFFFFFFF


@dataclass(frozen=True)
class Member:
    """One entry of the central directory."""

    method: int
    crc: int
    compressed: int
    size: int
    start: int


class PackageReader:
    """Read members of the package in the open file ``stream``.

    The reader does not close the stream.
    """

    def __init__(self, stream: BinaryIO, deadline: Deadline) -> None:
        self._stream = stream
        self._deadline = deadline
        self._size = stream.seek(0, os.SEEK_END)
        # Keyed by the UTF-8 name: a long ``str`` can take four times the memory.
        self._members: dict[bytes, Member] = {}
        self._read_directory()

    def _read_at(self, position: int, size: int) -> bytes:
        if position < 0 or position + size > self._size:
            raise CheckpointError("package is truncated or has invalid offsets")
        self._stream.seek(position)
        data = self._stream.read(size)
        if len(data) != size:
            raise CheckpointError("package is truncated")
        return data

    def _find_end(self) -> tuple[int, int, int, int]:
        """Return the entry count, size, offset and end of the central directory."""
        length = min(self._size, _END.size + 0xFFFF)
        base = self._size - length
        tail = self._read_at(base, length)
        found = tail.rfind(b"PK\x05\x06")
        while found >= 0:
            if found + _END.size <= length:
                fields = _END.unpack_from(tail, found)
                if found + _END.size + fields[7] == length:
                    break
            found = tail.rfind(b"PK\x05\x06", 0, found)
        if found < 0:
            raise CheckpointError("not a zip archive")
        count, size, offset = fields[4], fields[5], fields[6]
        end = base + found

        locator = end - _LOCATOR64.size
        if locator >= 0 and self._read_at(locator, 4) == b"PK\x06\x07":
            end = locator - _END64.size
            record = _END64.unpack(self._read_at(end, _END64.size))
            if record[0] != b"PK\x06\x06":
                raise CheckpointError("invalid zip64 end record")
            count, size, offset = record[7], record[8], record[9]
        return count, size, offset, end

    def _read_directory(self) -> None:
        count, size, offset, end = self._find_end()
        if count > MAX_MEMBERS:
            raise CheckpointError(f"package has more than {MAX_MEMBERS} members")
        start = end - size
        shift = start - offset  # data in front of the archive
        if start < 0 or shift < 0:
            raise CheckpointError("invalid central directory")
        position = start
        while position < end:
            self._deadline.check()
            if len(self._members) >= count:
                raise CheckpointError("wrong number of members")
            fields = _CENTRAL.unpack(self._read_at(position, _CENTRAL.size))
            signature, flags, method = fields[0], fields[3], fields[4]
            crc, compressed, plain = fields[7:10]
            name_length, extra_length, comment_length = fields[10:13]
            local = fields[16]
            if signature != b"PK\x01\x02":
                raise CheckpointError("invalid central directory entry")
            position += _CENTRAL.size
            raw_name = self._read_at(position, name_length)
            extra = self._read_at(position + name_length, extra_length)
            position += name_length + extra_length + comment_length
            try:
                name = raw_name.decode("utf-8" if flags & _FLAG_UTF8 else "cp437")
            except UnicodeDecodeError as exc:
                raise CheckpointError("invalid member name") from exc
            if method not in _COMPRESSION or flags & _FLAG_UNSUPPORTED:
                raise CheckpointError(f"unsupported member encoding: {name[:100]!r}")
            key = name.encode("utf-8")
            if key in self._members:
                raise CheckpointError(f"duplicate member {name[:100]!r}")
            plain, compressed, local = _zip64_values(extra, [plain, compressed, local])

            header_at = local + shift
            header = _LOCAL.unpack(self._read_at(header_at, _LOCAL.size))
            if (
                header[0] != b"PK\x03\x04"
                or header[2] & _FLAG_UNSUPPORTED
                or header[3] != method
                or header[9] != name_length
                or self._read_at(header_at + _LOCAL.size, name_length) != raw_name
            ):
                raise CheckpointError("local header does not match the central directory")
            data_at = header_at + _LOCAL.size + name_length + header[10]
            if data_at + compressed > start:
                raise CheckpointError("member data is out of bounds")
            self._members[key] = Member(method, crc, compressed, plain, data_at)
        if position != end or len(self._members) != count:
            raise CheckpointError("invalid central directory")

    def count(self, prefix: str) -> int:
        """Return the number of members whose names start with ``prefix``."""
        start = prefix.encode("utf-8")
        return sum(key.startswith(start) for key in self._members)

    def _find(self, name: str) -> Member:
        member = self._members.get(name.encode("utf-8", "surrogatepass"))
        if member is None:
            raise CheckpointError(f"package has no member {name[:100]!r}")
        return member

    def has(self, name: str) -> bool:
        """Tell whether the package has a member called ``name``."""
        return name.encode("utf-8", "surrogatepass") in self._members

    def size(self, name: str, limit: int) -> int:
        """Return the size of a member, which may be at most ``limit`` bytes."""
        member = self._find(name)
        if member.size > limit:
            raise CheckpointError(f"member {name[:100]!r} is larger than {limit} bytes")
        return member.size

    def _chunks(self, member: Member) -> Iterator[bytes]:
        for done in range(0, member.compressed, CHUNK):
            yield self._read_at(member.start + done, min(CHUNK, member.compressed - done))

    def read(self, name: str, limit: int) -> bytes:
        """Return the content of a member, which may hold at most ``limit`` bytes."""
        size = self.size(name, limit)
        member = self._find(name)
        self._deadline.check()
        if member.method == zipfile.ZIP_STORED:
            if member.compressed != size:
                raise CheckpointError("stored member has inconsistent sizes")
            data = self._read_at(member.start, size)
        else:
            # Far more than any compressor produces; bounds the time spent.
            if member.compressed > 2 * size + 1024:
                raise CheckpointError("compressed member is implausibly large")
            data = inflate(self._chunks(member), size, -15, self._deadline)
        if len(data) != size or zlib.crc32(data) != member.crc:
            raise CheckpointError(f"member {name[:100]!r} is damaged")
        return data


def _zip64_values(extra: bytes, values: list[int]) -> list[int]:
    """Replace saturated 32-bit values with those of the zip64 extra field."""
    if _FULL32 not in values:
        return values
    position = 0
    while position + 4 <= len(extra):
        kind, length = struct.unpack_from("<2H", extra, position)
        body = extra[position + 4 : position + 4 + length]
        if kind == 1:
            result, used = [], 0
            for value in values:
                if value == _FULL32:
                    if used + 8 > len(body):
                        raise CheckpointError("truncated zip64 field")
                    value = int.from_bytes(body[used : used + 8], "little")
                    used += 8
                result.append(value)
            return result
        position += 4 + length
    return values
