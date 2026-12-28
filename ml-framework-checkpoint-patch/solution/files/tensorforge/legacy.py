"""Reader for format 1 checkpoints."""

from __future__ import annotations

import pickle
import struct
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, BinaryIO, Callable

from .errors import CheckpointError
from .graph import build_layers
from .limits import MAX_LEGACY_BYTES, MAX_LEGACY_OPCODES
from .manifest import check_label, check_text
from .tensor import Tensor, _rebuild_tensor

# The only two globals of the format.
_GLOBALS: dict[tuple[str, str], Callable[..., Any]] = {
    ("collections", "OrderedDict"): OrderedDict,
    ("tensorforge.tensor", "_rebuild_tensor"): _rebuild_tensor,
}

# What unpickling damaged data raises. UnicodeDecodeError is a ValueError.
_PICKLE_ERRORS = (
    pickle.UnpicklingError,
    struct.error,
    AttributeError,
    EOFError,
    IndexError,
    KeyError,
    MemoryError,
    OverflowError,
    TypeError,
    ValueError,
)

_REQUIRED_FIELDS = {"name", "version", "tensors"}
_FIELDS = _REQUIRED_FIELDS | {"graph"}

# Longer reads are checked against the file size first.
_SMALL_READ = 2**16
# No number that is written as text needs more.
_MAX_NUMBER_BYTES = 2**16

# Opcodes that only carry plain data or move it around.
_DATA_OPCODES = (
    "PROTO STOP MARK POP POP_MARK DUP "
    "NONE NEWTRUE NEWFALSE INT BININT BININT1 BININT2 LONG LONG1 LONG4 BINFLOAT "
    "STRING BINSTRING SHORT_BINSTRING BINBYTES SHORT_BINBYTES BINBYTES8 "
    "UNICODE BINUNICODE SHORT_BINUNICODE BINUNICODE8 "
    "EMPTY_TUPLE TUPLE TUPLE1 TUPLE2 TUPLE3 EMPTY_LIST LIST APPEND APPENDS EMPTY_DICT "
    "PUT BINPUT LONG_BINPUT MEMOIZE GET BINGET LONG_BINGET GLOBAL STACK_GLOBAL"
).split()


@dataclass(frozen=True)
class LegacyContent:
    """The validated content of a format 1 file."""

    name: str
    version: str
    tensors: dict[str, Tensor]
    layers: list[Any]


class CheckpointUnpickler(pickle._Unpickler):
    """Unpickler limited to the types that occur in checkpoints.

    This extends the Python implementation, because the C implementation can
    neither leave out or count opcodes nor be kept from allocating whatever
    size the file claims. Dictionary keys must be strings: hashing nested
    tuples can take exponential time or exhaust the stack.
    """

    def __init__(self, stream: BinaryIO, size: int) -> None:
        super().__init__(stream)
        self._stream = stream
        self._size = size
        self._pairs_left = MAX_LEGACY_OPCODES
        # What the inherited handlers of the opcodes use.
        self.read = self._read
        self.readline = stream.readline
        self.stack: list[Any] = []
        self.metastack: list[list[Any]] = []
        self.append = self.stack.append
        self.proto = 0

    def _read(self, size: int) -> bytes:
        if size > _SMALL_READ and size > self._size - self._stream.tell():
            raise EOFError("unexpected end of file")
        return self._stream.read(size)

    def load(self) -> Any:
        try:
            for _ in range(MAX_LEGACY_OPCODES):
                self.dispatch[self._stream.read(1)[0]](self)
        except pickle._Stop as stop:
            if self._stream.read(1):
                raise CheckpointError("data after the end of the pickle") from None
            return stop.value
        raise CheckpointError(f"checkpoint has more than {MAX_LEGACY_OPCODES} opcodes")

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _GLOBALS:
            raise CheckpointError(
                f"checkpoint refers to unsupported global {module[:100]!r}, {name[:100]!r}"
            )
        return _GLOBALS[module, name]

    def _load_frame(self) -> None:
        # Frames only help to read ahead. Like the C implementation, this
        # ignores where they end.
        (size,) = struct.unpack("<Q", self.read(8))
        if size > self._size - self._stream.tell():
            raise EOFError("unexpected end of file")

    def _load_float(self) -> None:
        line = self._stream.readline(_MAX_NUMBER_BYTES)
        self.append(float(line[:-1]))

    @staticmethod
    def _set_items(target: Any, items: list[Any]) -> None:
        if type(target) not in (dict, OrderedDict) or len(items) % 2:
            raise CheckpointError("checkpoint sets items of something else than a dictionary")
        for key, value in zip(items[::2], items[1::2]):
            if type(key) is not str:
                raise CheckpointError("dictionary keys must be strings")
            target[key] = value

    def _load_setitem(self) -> None:
        value, key = self.stack.pop(), self.stack.pop()
        self._set_items(self.stack[-1], [key, value])

    def _load_setitems(self) -> None:
        items = self.pop_mark()
        self._set_items(self.stack[-1], items)

    def _load_dict(self) -> None:
        items = self.pop_mark()
        target: dict[str, Any] = {}
        self._set_items(target, items)
        self.append(target)

    def _load_reduce(self) -> None:
        args = self.stack.pop()
        function = self.stack[-1]
        if type(args) is not tuple:
            raise CheckpointError("call without an argument tuple")
        if function is _rebuild_tensor:
            self.stack[-1] = _rebuild_tensor(*args)
        elif function is OrderedDict:
            self.stack[-1] = self._make_ordered_dict(*args)
        else:
            raise CheckpointError("call of something else than a permitted global")

    def _make_ordered_dict(self, pairs: Any = ()) -> OrderedDict[str, Any]:
        """Create an OrderedDict, optionally from a sequence of pairs."""
        if type(pairs) not in (list, tuple):
            raise CheckpointError("OrderedDict takes a list of pairs")
        # The same long list can be used again and again.
        self._pairs_left -= len(pairs)
        if self._pairs_left < 0:
            raise CheckpointError("checkpoint contains too many pairs")
        result: OrderedDict[str, Any] = OrderedDict()
        for pair in pairs:
            if type(pair) not in (list, tuple) or len(pair) != 2:
                raise CheckpointError("OrderedDict takes a list of pairs")
            self._set_items(result, list(pair))
        return result

    dispatch = {
        getattr(pickle, opcode)[0]: pickle._Unpickler.dispatch[getattr(pickle, opcode)[0]]
        for opcode in _DATA_OPCODES
    }
    dispatch[pickle.FRAME[0]] = _load_frame
    dispatch[pickle.FLOAT[0]] = _load_float
    dispatch[pickle.SETITEM[0]] = _load_setitem
    dispatch[pickle.SETITEMS[0]] = _load_setitems
    dispatch[pickle.DICT[0]] = _load_dict
    dispatch[pickle.REDUCE[0]] = _load_reduce


def _check_tensors(tensors: Any) -> dict[str, Tensor]:
    if not isinstance(tensors, dict):
        raise CheckpointError("tensors must be a dictionary")
    for name, tensor in tensors.items():
        check_text("tensor name", name)
        # Only _rebuild_tensor, which checks everything, can have made it.
        if type(tensor) is not Tensor:
            raise CheckpointError(f"tensor {name[:100]!r} is not a tensor")
    return dict(tensors)


def read_legacy(stream: BinaryIO) -> LegacyContent:
    """Read the format 1 checkpoint in ``stream``."""
    size = stream.seek(0, 2)
    if size > MAX_LEGACY_BYTES:
        raise CheckpointError(f"checkpoint is larger than {MAX_LEGACY_BYTES} bytes")
    stream.seek(0)
    try:
        content = CheckpointUnpickler(stream, size).load()
    except CheckpointError:
        raise
    except _PICKLE_ERRORS as exc:
        # The message of the exception can contain large parts of the file.
        raise CheckpointError(f"not a checkpoint: {type(exc).__name__}") from exc
    if not isinstance(content, dict):
        raise CheckpointError("checkpoint must contain a dictionary")
    if not _REQUIRED_FIELDS <= content.keys() <= _FIELDS:
        raise CheckpointError("checkpoint has missing or unknown fields")
    return LegacyContent(
        name=check_label("name", content["name"]),
        version=check_label("version", content["version"]),
        tensors=_check_tensors(content["tensors"]),
        layers=build_layers(content.get("graph", []), {}),
    )
