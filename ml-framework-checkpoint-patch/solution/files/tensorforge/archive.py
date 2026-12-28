"""Access to the members of a format 2 package.

This does not use zipfile, which loads the whole directory of an archive at
once: names, extra fields and comments can add up to hundreds of megabytes.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from typing import BinaryIO, NamedTuple

from .errors import CheckpointError
from .limits import MAX_MEMBERS

PACKAGE_MAGIC = b"PK\x03\x04"
ASSET_PREFIX = "assets/"

# Signature, flags, method, CRC, compressed size, size, the lengths of name,
# extra field and comment, and the position of the local header.
_ENTRY = struct.Struct("<4s4xHH4xIIIHHH8xI")
_ENTRY_SIGNATURE = b"PK\x01\x02"
# Signature and the lengths of name and extra field.
_LOCAL_HEADER = struct.Struct("<4s22xHH")
# Signature, size and position of the directory.
_END = struct.Struct("<4s8xII2x")
_END_SIGNATURE = b"PK\x05\x06"
_MAX_COMMENT_BYTES = 0xFFFF
_END64 = struct.Struct("<4s36xQQ")
_END64_SIGNATURE = b"PK\x06\x06"
_LOCATOR64_BYTES = 20
_LOCATOR64_SIGNATURE = b"PK\x06\x07"

_EXTRA_HEADER = struct.Struct("<HH")
_EXTRA_ZIP64 = 1
_MAX_EXTRA_FIELDS = 100
# A size or position with this value is in the zip64 extra field instead.
_IN_EXTRA = 0xFFFFFFFF

_STORED = 0
_DEFLATED = 8
# Traditional encryption, compressed patch data and strong encryption.
_UNSUPPORTED_FLAGS = 0x1 | 0x20 | 0x40
_UTF8_FLAG = 0x800


class Member(NamedTuple):
    """Where a member is and what its data must look like."""

    raw_name_digest: bytes
    method: int
    crc: int
    compressed_size: int
    size: int
    position: int


def is_package(stream: BinaryIO) -> bool:
    """Tell whether ``stream`` holds a format 2 file, as opposed to format 1."""
    stream.seek(0)
    return stream.read(len(PACKAGE_MAGIC)) == PACKAGE_MAGIC


def _digest(name: bytes) -> bytes:
    return hashlib.sha256(name).digest()


def _name_key(name: str) -> bytes:
    return _digest(name.encode("utf-8", "surrogatepass"))


def _resolve_zip64(extra: bytes, values: list[int]) -> list[int]:
    """Replace the numbers in ``values`` that are stored in the zip64 extra field."""
    position = 0
    for _ in range(_MAX_EXTRA_FIELDS):
        if position + _EXTRA_HEADER.size > len(extra):
            break
        field, size = _EXTRA_HEADER.unpack_from(extra, position)
        position += _EXTRA_HEADER.size
        if field == _EXTRA_ZIP64:
            count = values.count(_IN_EXTRA)
            if size < 8 * count or position + size > len(extra):
                break
            numbers = iter(struct.unpack_from(f"<{count}Q", extra, position))
            return [next(numbers) if value == _IN_EXTRA else value for value in values]
        position += size
    raise CheckpointError("damaged package: invalid zip64 field")


class PackageReader:
    """Read members of the package in ``stream``, which the caller closes.

    Raises CheckpointError if it is not an acceptable archive.
    """

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self._file_size = stream.seek(0, 2)
        # Names can be long, so the members are kept under digests of them.
        self._members: dict[bytes, Member] = {}
        self.asset_count = 0
        self._read_directory()

    def _read_at(self, position: int, size: int) -> bytes:
        if not 0 <= position <= self._file_size - size:
            raise CheckpointError("damaged package: data outside the file")
        self._stream.seek(position)
        data = self._stream.read(size)
        if len(data) != size:
            raise CheckpointError("damaged package: unexpected end of file")
        return data

    def _find_directory(self) -> tuple[int, int, int]:
        """Return start and end of the directory and what to add to its positions."""
        tail_start = max(0, self._file_size - _END.size - _MAX_COMMENT_BYTES)
        tail = self._read_at(tail_start, self._file_size - tail_start)
        index = tail.rfind(_END_SIGNATURE)
        if index < 0 or index + _END.size > len(tail):
            raise CheckpointError("damaged package: no directory")
        end = tail_start + index
        _, size, position = _END.unpack_from(tail, index)

        record = end - _LOCATOR64_BYTES - _END64.size
        if record >= 0 and self._read_at(end - _LOCATOR64_BYTES, 4) == _LOCATOR64_SIGNATURE:
            signature, size64, position64 = _END64.unpack(self._read_at(record, _END64.size))
            if signature == _END64_SIGNATURE:
                end, size, position = record, size64, position64
        # Positions are off by the same amount if something precedes the archive.
        shift = end - size - position
        if shift < 0:
            raise CheckpointError("damaged package: invalid directory position")
        return end - size, end, shift

    def _read_directory(self) -> None:
        position, end, shift = self._find_directory()
        while position < end:
            if len(self._members) == MAX_MEMBERS:
                raise CheckpointError(f"package has more than {MAX_MEMBERS} members")
            entry = _ENTRY.unpack(self._read_at(position, _ENTRY.size))
            signature, flags, method, crc, compressed_size, size = entry[:6]
            name_size, extra_size, comment_size, header = entry[6:]
            if signature != _ENTRY_SIGNATURE:
                raise CheckpointError("damaged package: invalid directory entry")
            if method not in (_STORED, _DEFLATED) or flags & _UNSUPPORTED_FLAGS:
                raise CheckpointError("package has a member with an unsupported encoding")
            position += _ENTRY.size
            raw_name = self._read_at(position, name_size)
            position += name_size
            if _IN_EXTRA in (size, compressed_size, header):
                size, compressed_size, header = _resolve_zip64(
                    self._read_at(position, extra_size), [size, compressed_size, header]
                )
            position += extra_size + comment_size
            self._add_member(
                raw_name,
                "utf-8" if flags & _UTF8_FLAG else "cp437",
                Member(_digest(raw_name), method, crc, compressed_size, size, header + shift),
            )
        if position != end:
            raise CheckpointError("damaged package: invalid directory size")

    def _add_member(self, raw_name: bytes, encoding: str, member: Member) -> None:
        try:
            name = raw_name.decode(encoding)
        except UnicodeDecodeError as exc:
            raise CheckpointError("package has a member name that is not UTF-8") from exc
        if "\0" in name:
            raise CheckpointError("package has a member name with a NUL character")
        key = _name_key(name)
        if key in self._members:
            raise CheckpointError(f"duplicate member {name[:100]!r}")
        self._members[key] = member
        self.asset_count += name.startswith(ASSET_PREFIX)

    def has(self, name: str) -> bool:
        """Tell whether the package has a member called ``name``."""
        return _name_key(name) in self._members

    def check(self, name: str, limit: int) -> Member:
        """Return the entry of member ``name`` if its declared size is within ``limit``."""
        member = self._members.get(_name_key(name))
        if member is None:
            raise CheckpointError(f"package has no member {name!r}")
        if member.size > limit:
            raise CheckpointError(f"member {name!r} is larger than {limit} bytes")
        if member.method == _STORED:
            plausible = member.compressed_size == member.size
        else:
            # Deflate can encode nothing at all in any number of bytes.
            plausible = member.compressed_size <= 2 * member.size + 1024
        if not plausible:
            raise CheckpointError(f"member {name!r} has implausible sizes")
        return member

    def read(self, name: str, limit: int) -> bytes:
        """Return the content of member ``name``, which may hold at most ``limit`` bytes."""
        member = self.check(name, limit)
        start = member.position + _LOCAL_HEADER.size
        signature, name_size, extra_size = _LOCAL_HEADER.unpack(
            self._read_at(member.position, _LOCAL_HEADER.size)
        )
        if (
            signature != PACKAGE_MAGIC
            or _digest(self._read_at(start, name_size)) != member.raw_name_digest
        ):
            raise CheckpointError(f"member {name!r} has a damaged header")
        data = self._read_at(start + name_size + extra_size, member.compressed_size)
        if member.method == _DEFLATED:
            stream = zlib.decompressobj(-zlib.MAX_WBITS)
            try:
                data = stream.decompress(data, member.size + 1)
            except zlib.error as exc:
                raise CheckpointError(f"member {name!r} is damaged: {exc}") from exc
            if not stream.eof or stream.unused_data:
                raise CheckpointError(f"member {name!r} does not have its declared size")
        if len(data) != member.size or zlib.crc32(data) != member.crc:
            raise CheckpointError(f"member {name!r} is damaged")
        return data
