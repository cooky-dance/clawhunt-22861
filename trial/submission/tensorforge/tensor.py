"""Strided tensor views over immutable byte storages."""

from __future__ import annotations

from array import array
from itertools import product
from math import prod
from operator import itemgetter
from typing import Any, Iterable, Optional

from .errors import CheckpointError
from .limits import MAX_RANK, MAX_TENSOR_BYTES

DTYPE_SIZES: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "int64": 8,
    "int32": 4,
    "uint8": 1,
}

# Unsigned memoryview formats by element size.
_CODES = {1: "B", 2: "H", 4: "I", 8: "Q"}

# Elements to copy per step, so that the steps in Python stay few.
_BLOCK = 1024
_TABLE = 65536


def contiguous_strides(shape: Iterable[int]) -> tuple[int, ...]:
    """Return row-major strides, in elements, for ``shape``."""
    strides: list[int] = []
    step = 1
    for size in reversed(tuple(shape)):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))


def _offsets(dims: list[tuple[int, int]]) -> list[int]:
    """Return the storage offsets of all elements of a view."""
    offsets = [0]
    for size, stride in dims:
        offsets = [start + i * stride for start in offsets for i in range(size)]
    return offsets


def _gather(view: memoryview, dims: list[tuple[int, int]], offset: int) -> bytes:
    """Copy the elements of a non-empty view in row-major order."""
    split, block = len(dims), 1
    while split > 0 and block < _BLOCK:
        split -= 1
        block *= dims[split][0]
    if not dims:
        return view[offset : offset + 1].tobytes()
    steps = [[i * stride for i in range(size)] for size, stride in dims[:split]]
    outer = (offset + sum(chosen) for chosen in product(*steps))
    inner = dims[split:]
    code = view.format
    out = bytearray()

    if len(inner) == 1:
        size, stride = inner[0]
        for start in outer:
            if stride == 0:
                out += view[start : start + 1].tobytes() * size
            else:
                out += view[start : start + (size - 1) * stride + 1 : stride].tobytes()
    elif block <= _TABLE:
        # A fixed table of positions, applied at every outer position.
        positions = _offsets(inner)
        pick = itemgetter(*positions)
        span = positions[-1] + 1
        for start in outer:
            picked = pick(view[start : start + span])
            out += bytes(picked) if code == "B" else array(code, picked).tobytes()
    else:
        # The first inner dimension is long: copy it column by column.
        (size, stride), columns = inner[0], _offsets(inner[1:])
        piece = bytearray(block * view.itemsize)
        target = memoryview(piece).cast(code)
        for start in outer:
            for column, shift in enumerate(columns):
                first = start + shift
                if stride == 0:
                    source = memoryview(view[first : first + 1].tobytes() * size).cast(code)
                else:
                    source = view[first : first + (size - 1) * stride + 1 : stride]
                target[column :: len(columns)] = source
            out += piece
    return bytes(out)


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
        if 0 in self.shape:
            return b""
        itemsize = DTYPE_SIZES[self.dtype]
        # Dimensions of size one never advance, so their strides are irrelevant.
        # Neighbours that continue each other are merged.
        dims: list[tuple[int, int]] = []
        for size, stride in zip(self.shape, self.strides):
            if size == 1:
                continue
            if dims and dims[-1][1] == stride * size:
                dims[-1] = (dims[-1][0] * size, stride)
            else:
                dims.append((size, stride))
        usable = len(self.storage) // itemsize * itemsize
        view = memoryview(self.storage)[:usable].cast(_CODES[itemsize])
        return _gather(view, dims, self.offset)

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
    if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
        raise CheckpointError("unsupported dtype")
    if not isinstance(shape, (list, tuple)) or len(shape) > MAX_RANK:
        raise CheckpointError(f"shape must be a list of at most {MAX_RANK} sizes")
    if not all(_is_integer(size) and size >= 0 for size in shape):
        raise CheckpointError("shape must contain non-negative integers")
    if not _is_integer(offset) or offset < 0:
        raise CheckpointError("offset must be a non-negative integer")
    if strides is not None:
        if not isinstance(strides, (list, tuple)) or len(strides) != len(shape):
            raise CheckpointError("strides must have one entry per dimension")
        if not all(_is_integer(stride) and stride >= 0 for stride in strides):
            raise CheckpointError("strides must contain non-negative integers")

    capacity = storage_bytes // DTYPE_SIZES[dtype]
    if 0 in shape:
        if offset > capacity:
            raise CheckpointError("offset is beyond the end of the storage")
        return
    numel = 1
    for size in shape:
        numel *= size
        if numel * DTYPE_SIZES[dtype] > MAX_TENSOR_BYTES:
            raise CheckpointError(f"tensor is larger than {MAX_TENSOR_BYTES} bytes")
    if strides is None:
        last = offset + numel - 1
    else:
        last = offset + sum((size - 1) * stride for size, stride in zip(shape, strides))
    if last >= capacity:
        raise CheckpointError("tensor does not fit into its storage")


def _rebuild_tensor(
    storage: bytes, dtype: str, shape: tuple[int, ...], strides: tuple[int, ...], offset: int
) -> Tensor:
    """Reconstruct a tensor from its format 1 representation."""
    return Tensor(storage, dtype, shape, strides, offset)
