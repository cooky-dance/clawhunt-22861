"""Strided tensor views over immutable byte storages."""

from __future__ import annotations

from math import prod
from typing import Any, Iterable, Optional

from .errors import CheckpointError
from .limits import MAX_RANK

DTYPE_SIZES: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "int64": 8,
    "int32": 4,
    "uint8": 1,
}


def contiguous_strides(shape: Iterable[int]) -> tuple[int, ...]:
    """Return row-major strides, in elements, for ``shape``."""
    strides: list[int] = []
    step = 1
    for size in reversed(tuple(shape)):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))


class Tensor:
    """A view of ``storage``; ``strides`` and ``offset`` count elements."""

    def __init__(
        self,
        storage: bytes,
        dtype: str,
        shape: Iterable[int],
        strides: Optional[Iterable[int]] = None,
        offset: int = 0,
    ) -> None:
        self.storage = storage
        self.dtype = dtype
        self.shape = tuple(shape)
        self.strides = contiguous_strides(self.shape) if strides is None else tuple(strides)
        self.offset = offset

    @property
    def numel(self) -> int:
        """Number of logical elements."""
        return prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Logical size in bytes."""
        return self.numel * DTYPE_SIZES[self.dtype]

    def tobytes(self) -> bytes:
        """Return the logical content in row-major order."""
        if self.numel == 0:
            return b""
        itemsize = DTYPE_SIZES[self.dtype]
        # Dimensions of size one never advance, so their strides are irrelevant.
        dims = [(n, s) for n, s in zip(self.shape, self.strides) if n != 1]
        packed = contiguous_strides(n for n, _ in dims)

        # Everything from ``tail`` on is one contiguous run.
        tail = len(dims)
        while tail > 0 and dims[tail - 1][1] == packed[tail - 1]:
            tail -= 1
        run = prod(n for n, _ in dims[tail:]) * itemsize

        def collect(axis: int, start: int) -> bytes:
            if axis == tail:
                return bytes(self.storage[start * itemsize : start * itemsize + run])
            size, stride = dims[axis]
            if stride == 0:
                return collect(axis + 1, start) * size
            return b"".join(collect(axis + 1, start + i * stride) for i in range(size))

        return collect(0, self.offset)

    def __repr__(self) -> str:
        return f"Tensor(dtype={self.dtype!r}, shape={self.shape}, strides={self.strides}, offset={self.offset})"


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_view(
    storage_bytes: int,
    dtype: Any,
    shape: Any,
    strides: Any = None,
    offset: Any = 0,
) -> None:
    """Check that a view description fits a storage of ``storage_bytes`` bytes.

    ``strides`` may be ``None`` for a row-major contiguous view. Raises
    CheckpointError if the description is not acceptable.
    """
    if dtype not in DTYPE_SIZES:
        raise CheckpointError(f"unsupported dtype {dtype!r}")
    if not isinstance(shape, (list, tuple)) or len(shape) > MAX_RANK:
        raise CheckpointError(f"shape must be a list of at most {MAX_RANK} sizes")
    if not all(_is_integer(size) and size >= 0 for size in shape):
        raise CheckpointError("shape must contain non-negative integers")
    if not _is_integer(offset):
        raise CheckpointError("offset must be an integer")

    if strides is None:
        needed = prod(shape)
    else:
        if not isinstance(strides, (list, tuple)) or len(strides) != len(shape):
            raise CheckpointError("strides must have one entry per dimension")
        if not all(_is_integer(stride) for stride in strides):
            raise CheckpointError("strides must contain integers")
        if 0 in shape:
            needed = 0
        else:
            # Elements may be shared between dimensions, so the longest
            # non-broadcast dimension determines how many are needed.
            needed = max((n for n, s in zip(shape, strides) if s != 0), default=1)

    capacity = storage_bytes // DTYPE_SIZES[dtype]
    if offset + needed > capacity:
        raise CheckpointError(
            f"tensor needs {needed} elements at offset {offset}, storage holds {capacity}"
        )


def _rebuild_tensor(
    storage: bytes, dtype: str, shape: tuple[int, ...], strides: tuple[int, ...], offset: int
) -> Tensor:
    """Reconstruct a tensor from its format 1 representation."""
    return Tensor(storage, dtype, shape, strides, offset)
