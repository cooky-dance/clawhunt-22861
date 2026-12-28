"""Bounded decompression of one complete deflate or zlib stream."""

from __future__ import annotations

import zlib
from typing import Iterable

from .deadline import Deadline
from .errors import CheckpointError

CHUNK = 64 * 1024


def inflate(chunks: Iterable[bytes], limit: int, wbits: int, deadline: Deadline) -> bytes:
    """Decompress the stream in ``chunks``, which may yield at most ``limit`` bytes.

    The stream must be complete and nothing may follow it.
    """
    stream = zlib.decompressobj(wbits)
    out = bytearray()
    try:
        for chunk in chunks:
            deadline.check()
            if stream.eof:
                raise CheckpointError("data after the end of a compressed stream")
            while chunk:
                out += stream.decompress(chunk, limit - len(out) + 1)
                if len(out) > limit:
                    raise CheckpointError("compressed stream is larger than allowed")
                chunk = stream.unconsumed_tail
    except zlib.error as exc:
        raise CheckpointError(f"invalid compressed stream: {exc}") from exc
    if not stream.eof or stream.unused_data:
        raise CheckpointError("compressed stream is truncated or has trailing data")
    return bytes(out)
