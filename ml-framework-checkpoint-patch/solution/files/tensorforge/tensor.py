"""Strided tensor views over immutable byte storages."""

from __future__ import annotations

from math import prod
from typing import Any, Iterable, Optional

from .errors import CheckpointError
from .limits import MAX_RANK, MAX_STORAGE_BYTES, MAX_TENSOR_BYTES

DTYPE_SIZES: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "int64": 8,
    "int32": 4,
    "uint8": 1,
}

# An unsigned memoryview format for every element size.
_ELEMENT_FORMATS = {1: "B", 2: "H", 4: "I", 8: "Q"}


def contiguous_strides(shape: Iterable[int]) -> tuple[int, ...]:
    """Return row-major strides, in elements, for ``shape``."""
    strides: list[int] = []
    step = 1
    for size in reversed(tuple(shape)):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))


def _starts(axes: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
    """Return the source and target positions of all index combinations of ``axes``.

    An axis is a size, the stride in the source and the stride in the target.
    """
    starts = [(0, 0)]
    for size, source, target in axes:
        starts = [(s + i * source, t + i * target) for s, t in starts for i in range(size)]
    return starts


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
        return 0 if 0 in self.shape else prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Logical size in bytes."""
        return self.numel * DTYPE_SIZES[self.dtype]

    def tobytes(self) -> bytes:
        """Return the logical content in row-major order."""
        numel = self.numel
        if numel == 0:
            return b""
        itemsize = DTYPE_SIZES[self.dtype]

        # Axes as (size, source stride, target stride). Axes of size one never
        # advance, and neighbours that step through the source like a single
        # axis are merged.
        axes: list[tuple[int, int, int]] = []
        for size, source, target in zip(self.shape, self.strides, contiguous_strides(self.shape)):
            if size == 1:
                continue
            if axes and axes[-1][1] == size * source:
                axes[-1] = (axes[-1][0] * size, source, target)
            else:
                axes.append((size, source, target))
        if not axes or (len(axes) == 1 and axes[0][1] == 1):
            start = self.offset * itemsize
            return bytes(self.storage[start : start + numel * itemsize])

        # The longest axis is copied with one slice assignment per combination
        # of the others. Those are split in two groups to keep the lists short.
        axes.sort()
        length, step, target_step = axes.pop()
        outer, inner = _starts(axes[1::2]), _starts(axes[::2])

        form = _ELEMENT_FORMATS[itemsize]
        whole = len(self.storage) // itemsize * itemsize
        source_view = memoryview(self.storage)[:whole].cast(form)
        result = bytearray(numel * itemsize)
        target_view = memoryview(result).cast(form)
        span = (length - 1) * target_step + 1
        for outer_source, outer_target in outer:
            for inner_source, inner_target in inner:
                first = self.offset + outer_source + inner_source
                if step == 0:
                    item = source_view[first : first + 1].tobytes()
                    run = memoryview(item * length).cast(form)
                else:
                    run = source_view[first : first + (length - 1) * step + 1 : step]
                position = outer_target + inner_target
                target_view[position : position + span : target_step] = run
        return bytes(result)

    def __repr__(self) -> str:
        return f"Tensor(dtype={self.dtype!r}, shape={self.shape}, strides={self.strides}, offset={self.offset})"


def _is_size(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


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
    # Messages do not repeat the values: they can be arbitrarily large.
    if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
        raise CheckpointError("unsupported dtype")
    if not isinstance(shape, (list, tuple)) or len(shape) > MAX_RANK:
        raise CheckpointError(f"shape must be a list of at most {MAX_RANK} sizes")
    if not all(map(_is_size, shape)):
        raise CheckpointError("shape must contain non-negative integers")
    if strides is not None:
        if not isinstance(strides, (list, tuple)) or len(strides) != len(shape):
            raise CheckpointError("strides must have one entry per dimension")
        if not all(map(_is_size, strides)):
            raise CheckpointError("strides must contain non-negative integers")
    if not _is_size(offset):
        raise CheckpointError("offset must be a non-negative integer")

    itemsize = DTYPE_SIZES[dtype]
    capacity = storage_bytes // itemsize
    if 0 in shape:
        if offset > capacity:
            raise CheckpointError(f"offset is outside the storage of {capacity} elements")
        return

    # Checking the sizes one by one first keeps the products small.
    if (
        any(size > MAX_TENSOR_BYTES for size in shape)
        or prod(shape) * itemsize > MAX_TENSOR_BYTES
    ):
        raise CheckpointError(f"tensor is larger than {MAX_TENSOR_BYTES} bytes")
    if strides is None:
        strides = contiguous_strides(shape)
    last = offset + sum((size - 1) * stride for size, stride in zip(shape, strides))
    if last >= capacity:
        raise CheckpointError(f"tensor exceeds its storage of {capacity} elements")


def _rebuild_tensor(
    storage: bytes, dtype: str, shape: tuple[int, ...], strides: tuple[int, ...], offset: int
) -> Tensor:
    """Reconstruct a tensor from its format 1 representation."""
    if type(storage) is not bytes or len(storage) > MAX_STORAGE_BYTES:
        raise CheckpointError(f"storage must be at most {MAX_STORAGE_BYTES} bytes")
    if type(shape) is not tuple or type(strides) is not tuple:
        raise CheckpointError("shape and strides must be tuples")
    check_view(len(storage), dtype, shape, strides, offset)
    return Tensor(storage, dtype, shape, strides, offset)
