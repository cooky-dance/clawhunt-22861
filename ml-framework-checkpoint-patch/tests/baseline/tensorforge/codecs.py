"""Storage codecs: zlib, run-length and delta encoding."""

from __future__ import annotations

import struct
import zlib
from itertools import accumulate, groupby
from typing import Callable, Iterable

from .errors import CheckpointError

_RLE_RECORD = struct.Struct("<IB")


def _zlib_encode(data: bytes) -> bytes:
    return zlib.compress(data, 6)


def _zlib_decode(data: bytes) -> bytes:
    try:
        return zlib.decompress(data)
    except zlib.error as exc:
        raise CheckpointError(f"invalid zlib stream: {exc}") from exc


def _rle_encode(data: bytes) -> bytes:
    return b"".join(
        _RLE_RECORD.pack(sum(1 for _ in run), value) for value, run in groupby(data)
    )


def _rle_decode(data: bytes) -> bytes:
    if len(data) % _RLE_RECORD.size:
        raise CheckpointError("truncated rle record")
    out = bytearray()
    for count, value in _RLE_RECORD.iter_unpack(data):
        out += bytes((value,)) * count
    return bytes(out)


def _delta_encode(data: bytes) -> bytes:
    return bytes((cur - prev) & 0xFF for prev, cur in zip(b"\0" + data, data))


def _delta_decode(data: bytes) -> bytes:
    return bytes(accumulate(data, lambda prev, step: (prev + step) & 0xFF))


ENCODERS: dict[str, Callable[[bytes], bytes]] = {
    "zlib": _zlib_encode,
    "rle": _rle_encode,
    "delta": _delta_encode,
}

DECODERS: dict[str, Callable[[bytes], bytes]] = {
    "zlib": _zlib_decode,
    "rle": _rle_decode,
    "delta": _delta_decode,
}


def encode(data: bytes, codecs: Iterable[str]) -> bytes:
    """Apply ``codecs`` to ``data`` in order."""
    for codec in codecs:
        if codec not in ENCODERS:
            raise CheckpointError(f"unknown codec {codec!r}")
        data = ENCODERS[codec](data)
    return data


def decode(data: bytes, codecs: Iterable[str], nbytes: int) -> bytes:
    """Undo ``codecs``, given in the order the writer applied them.

    ``nbytes`` is the size the decoded storage must have.
    """
    for codec in reversed(list(codecs)):
        if codec not in DECODERS:
            raise CheckpointError(f"unknown codec {codec!r}")
        data = DECODERS[codec](data)
    if len(data) != nbytes:
        raise CheckpointError(f"storage decodes to {len(data)} bytes, expected {nbytes}")
    return data
