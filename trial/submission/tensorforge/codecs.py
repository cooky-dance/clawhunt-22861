"""Storage codecs: zlib, run-length and delta encoding."""

from __future__ import annotations

import struct
import sys
import zlib
from array import array
from itertools import accumulate, groupby
from operator import mul
from typing import Callable, Iterable, Sequence

from .deadline import Deadline
from .errors import CheckpointError
from .inflate import CHUNK, inflate
from .limits import MAX_STORAGE_BYTES

_RLE_RECORD = struct.Struct("<IB")
_RLE_BATCH = 65536 * _RLE_RECORD.size
_SINGLE_BYTES = [bytes((value,)) for value in range(256)]
_DELTA_WIDTH = 256


def _zlib_encode(data: bytes) -> bytes:
    return zlib.compress(data, 6)


def _zlib_decode(data: bytes, limit: int, deadline: Deadline) -> bytes:
    view = memoryview(data)
    chunks = (view[start : start + CHUNK] for start in range(0, len(data), CHUNK))
    return inflate(chunks, limit, zlib.MAX_WBITS, deadline)


def _rle_encode(data: bytes) -> bytes:
    return b"".join(
        _RLE_RECORD.pack(sum(1 for _ in run), value) for value, run in groupby(data)
    )


def _rle_decode(data: bytes, limit: int, deadline: Deadline) -> bytes:
    if len(data) % _RLE_RECORD.size:
        raise CheckpointError("truncated rle record")
    out = bytearray()
    for start in range(0, len(data), _RLE_BATCH):
        deadline.check()
        batch = data[start : start + _RLE_BATCH]
        # Gather the counts of a batch into one array of 32-bit integers.
        raw = bytearray(len(batch) // _RLE_RECORD.size * 4)
        for byte in range(4):
            raw[byte::4] = batch[byte :: _RLE_RECORD.size]
        counts = array("I", bytes(raw))
        if sys.byteorder == "big":
            counts.byteswap()
        if len(out) + sum(counts) > limit:
            raise CheckpointError("rle output is larger than allowed")
        values = map(_SINGLE_BYTES.__getitem__, batch[4 :: _RLE_RECORD.size])
        out += b"".join(map(mul, values, counts))
    return bytes(out)


def _delta_encode(data: bytes) -> bytes:
    return bytes((cur - prev) & 0xFF for prev, cur in zip(b"\0" + data, data))


def _add_modulo(previous: int, step: int) -> int:
    return (previous + step) & 0xFF


def _running_sum(data: bytes) -> bytes:
    """Return the running sum of ``data`` modulo 256.

    Large inputs are treated as rows of ``_DELTA_WIDTH`` bytes, and whole
    columns are added at once, byte by byte inside big integers.
    """
    rows = len(data) // _DELTA_WIDTH
    if rows < 16:
        return bytes(accumulate(data, _add_modulo))
    low = int.from_bytes(b"\x7f" * rows, "little")
    high = int.from_bytes(b"\x80" * rows, "little")

    def add(a: int, b: int) -> int:
        return ((a & low) + (b & low)) ^ ((a ^ b) & high)

    columns = []
    total = 0
    for column in range(_DELTA_WIDTH):
        part = data[column : rows * _DELTA_WIDTH : _DELTA_WIDTH]
        total = add(total, int.from_bytes(part, "little"))
        columns.append(total)
    # What precedes each row is the running sum of the earlier row totals.
    ends = _running_sum(total.to_bytes(rows, "little"))
    before = int.from_bytes(b"\0" + ends[:-1], "little")

    out = bytearray(rows * _DELTA_WIDTH)
    for column, value in enumerate(columns):
        out[column::_DELTA_WIDTH] = add(value, before).to_bytes(rows, "little")
    rest = data[rows * _DELTA_WIDTH :]
    out += bytes(accumulate(rest, _add_modulo, initial=ends[-1]))[1:]
    return bytes(out)


def _delta_decode(data: bytes, limit: int, deadline: Deadline) -> bytes:
    deadline.check()
    if len(data) > limit:
        raise CheckpointError("delta output is larger than allowed")
    return _running_sum(data)


ENCODERS: dict[str, Callable[[bytes], bytes]] = {
    "zlib": _zlib_encode,
    "rle": _rle_encode,
    "delta": _delta_encode,
}

DECODERS: dict[str, Callable[[bytes, int, Deadline], bytes]] = {
    "zlib": _zlib_decode,
    "rle": _rle_decode,
    "delta": _delta_decode,
}


def encode(data: bytes, codecs: Iterable[str]) -> bytes:
    """Apply ``codecs`` to ``data`` in order."""
    for codec in codecs:
        if not isinstance(codec, str) or codec not in ENCODERS:
            raise CheckpointError("unknown codec")
        data = ENCODERS[codec](data)
    return data


def decode(
    data: bytes, codecs: Sequence[str], budget: int, deadline: Deadline
) -> tuple[bytes, int]:
    """Undo ``codecs``, given in the order the writer applied them.

    The outputs of all steps together may hold at most ``budget`` bytes.
    Returns the decoded bytes and that sum.
    """
    work = 0
    for codec in reversed(codecs):
        data = DECODERS[codec](data, min(MAX_STORAGE_BYTES, budget - work), deadline)
        work += len(data)
    return data, work
