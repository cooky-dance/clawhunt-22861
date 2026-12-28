"""Storage codecs: zlib, run-length and delta encoding."""

from __future__ import annotations

import struct
import zlib
from itertools import accumulate, groupby
from operator import mul
from typing import Any, Callable, Sequence

from .errors import CheckpointError
from .limits import MAX_CODECS, MAX_STORAGE_BYTES

_RLE_RECORD = struct.Struct("<IB")
_RLE_BATCH = 4096
_SINGLE_BYTES = [bytes((value,)) for value in range(256)]


def _zlib_encode(data: bytes) -> bytes:
    return zlib.compress(data, 6)


def _zlib_decode(data: bytes, limit: int) -> bytes:
    stream = zlib.decompressobj()
    try:
        out = stream.decompress(data, limit + 1)
    except zlib.error as exc:
        raise CheckpointError(f"invalid zlib stream: {exc}") from exc
    if len(out) > limit:
        raise CheckpointError(f"zlib stream decodes to more than {limit} bytes")
    if not stream.eof:
        raise CheckpointError("truncated zlib stream")
    if stream.unused_data:
        raise CheckpointError("data after the end of the zlib stream")
    return out


def _rle_encode(data: bytes) -> bytes:
    return b"".join(
        _RLE_RECORD.pack(sum(1 for _ in run), value) for value, run in groupby(data)
    )


def _rle_decode(data: bytes, limit: int) -> bytes:
    if len(data) % _RLE_RECORD.size:
        raise CheckpointError("truncated rle record")
    out = bytearray()
    # Millions of records can be tiny, so they are not handled one by one.
    for start in range(0, len(data), _RLE_BATCH * _RLE_RECORD.size):
        batch = data[start : start + _RLE_BATCH * _RLE_RECORD.size]
        fields = struct.unpack("<" + "IB" * (len(batch) // _RLE_RECORD.size), batch)
        counts, values = fields[::2], fields[1::2]
        if sum(counts) > limit - len(out):
            raise CheckpointError(f"rle records decode to more than {limit} bytes")
        out += b"".join(map(mul, map(_SINGLE_BYTES.__getitem__, values), counts))
    return bytes(out)


def _delta_encode(data: bytes) -> bytes:
    return bytes((cur - prev) & 0xFF for prev, cur in zip(b"\0" + data, data))


def _add_bytes(left: bytes, right: bytes, subtract: bool = False) -> bytes:
    """Add or subtract two equally long strings byte by byte, modulo 256.

    All bytes are handled at once as one large integer. The top bit of every
    byte is kept out of the sum, where it stops carries, and added separately.
    """
    size = len(left)
    a, b = int.from_bytes(left, "little"), int.from_bytes(right, "little")
    top = int.from_bytes(b"\x80" * size, "little")
    rest = int.from_bytes(b"\x7f" * size, "little")
    if subtract:
        result = ((a | top) - (b & rest)) ^ ((a ^ b ^ top) & top)
    else:
        result = ((a & rest) + (b & rest)) ^ ((a ^ b) & top)
    return result.to_bytes(size, "little")


def _running_sums(data: bytes) -> bytes:
    """Return the sums, modulo 256, of the first 1, 2, 3... bytes of ``data``.

    The running sums over pairs of bytes give every second result; the others
    differ from those by one input byte. For large inputs this is several times
    faster than adding up the bytes one by one.
    """
    if len(data) < 4096:
        return bytes(map((0xFF).__and__, accumulate(data)))
    if len(data) % 2:
        sums = _running_sums(data[:-1])
        return sums + _SINGLE_BYTES[(sums[-1] + data[-1]) & 0xFF]
    second = data[1::2]
    after_second = _running_sums(_add_bytes(data[::2], second))
    out = bytearray(len(data))
    out[::2] = _add_bytes(after_second, second, subtract=True)
    out[1::2] = after_second
    return bytes(out)


def _delta_decode(data: bytes, limit: int) -> bytes:
    if len(data) > limit:
        raise CheckpointError(f"delta decodes to more than {limit} bytes")
    return _running_sums(data)


ENCODERS: dict[str, Callable[[bytes], bytes]] = {
    "zlib": _zlib_encode,
    "rle": _rle_encode,
    "delta": _delta_encode,
}

DECODERS: dict[str, Callable[[bytes, int], bytes]] = {
    "zlib": _zlib_decode,
    "rle": _rle_decode,
    "delta": _delta_decode,
}


def check_codecs(codecs: Any) -> list[str]:
    """Validate the codec list of a storage entry."""
    if not isinstance(codecs, list) or len(codecs) > MAX_CODECS:
        raise CheckpointError(f"codecs must be a list of at most {MAX_CODECS} names")
    for codec in codecs:
        if not isinstance(codec, str) or codec not in DECODERS:
            raise CheckpointError("unknown codec")
    return codecs


def encode(data: bytes, codecs: Sequence[str]) -> tuple[bytes, int]:
    """Apply ``codecs`` to ``data`` in order.

    Returns the encoded bytes and the work of a reader that decodes them.
    """
    work = len(data)
    for codec in codecs:
        data = ENCODERS[codec](data)
        if len(data) > MAX_STORAGE_BYTES:
            raise CheckpointError(f"encoded storage is larger than {MAX_STORAGE_BYTES} bytes")
        work += len(data)
    return data, work


def decode(
    data: bytes, codecs: Sequence[str], nbytes: int, max_work: int
) -> tuple[bytes, list[int]]:
    """Undo ``codecs``, given in the order the writer applied them.

    ``nbytes`` is the size the decoded storage must have. No step produces
    more than MAX_STORAGE_BYTES, the last one no more than ``nbytes``, and all
    together no more than ``max_work``. Returns the decoded storage and the
    output sizes of the steps.
    """
    sizes: list[int] = []
    for codec in reversed(codecs):
        limit = nbytes if len(sizes) == len(codecs) - 1 else MAX_STORAGE_BYTES
        data = DECODERS[codec](data, min(limit, max_work - sum(sizes)))
        sizes.append(len(data))
    if len(data) != nbytes:
        raise CheckpointError(f"storage decodes to {len(data)} bytes, expected {nbytes}")
    return data, sizes


def count_unknown_sizes(codecs: Sequence[str]) -> int:
    """Return how many decoding steps have an output size that depends on the data.

    These are the first ones. The last step must give the decoded size, and so
    must the steps before it that are only followed by delta decoding.
    """
    unknown = max(len(codecs) - 1, 0)
    for codec in codecs[:unknown]:
        if codec != "delta":
            break
        unknown -= 1
    return unknown
