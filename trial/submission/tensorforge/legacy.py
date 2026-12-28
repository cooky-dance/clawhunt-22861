"""Reader for format 1 checkpoints.

The pickle is interpreted here, for the few opcodes and types a checkpoint
needs, so that nothing is ever imported or called on behalf of the file.
"""

from __future__ import annotations

import io
import pickletools
from dataclasses import dataclass
from typing import Any, BinaryIO

from .deadline import Deadline
from .errors import CheckpointError
from .graph import build_layers
from .limits import MAX_LEGACY_BYTES, MAX_LEGACY_OPCODES, MAX_STORAGE_BYTES
from .manifest import check_label
from .tensor import Tensor, check_view

# Stand-ins for the only two globals a checkpoint may refer to.
_ORDERED_DICT = object()
_REBUILD = object()
_GLOBALS = {
    ("collections", "OrderedDict"): _ORDERED_DICT,
    ("tensorforge.tensor", "_rebuild_tensor"): _REBUILD,
}

_VALUES = frozenset(
    "INT BININT BININT1 BININT2 LONG LONG1 LONG4 FLOAT BINFLOAT STRING BINSTRING "
    "SHORT_BINSTRING BINBYTES SHORT_BINBYTES BINBYTES8 UNICODE BINUNICODE "
    "SHORT_BINUNICODE BINUNICODE8".split()
)
_CONSTANTS = {"NONE": None, "NEWTRUE": True, "NEWFALSE": False}
_TUPLES = {"TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3}


@dataclass(frozen=True)
class LegacyContent:
    """The validated content of a format 1 file."""

    name: str
    version: str
    tensors: dict[str, Tensor]
    layers: list[Any]


def _global(module: Any, name: Any) -> Any:
    if not isinstance(module, str) or not isinstance(name, str) or (module, name) not in _GLOBALS:
        raise CheckpointError("checkpoint refers to an unsupported type")
    return _GLOBALS[module, name]


def _rebuild(args: tuple) -> Tensor:
    if len(args) != 5:
        raise CheckpointError("invalid tensor")
    storage, dtype, shape, strides, offset = args
    if type(storage) is not bytes or len(storage) > MAX_STORAGE_BYTES:
        raise CheckpointError("invalid tensor storage")
    if type(shape) is not tuple or type(strides) is not tuple:
        raise CheckpointError("shape and strides must be tuples")
    check_view(len(storage), dtype, shape, strides, offset)
    return Tensor(storage, dtype, shape, strides, offset)


def _set_items(target: Any, items: list[Any]) -> None:
    if type(target) is not dict or len(items) % 2:
        raise CheckpointError("invalid dictionary")
    for key, value in zip(items[::2], items[1::2]):
        # Only strings: their hashes cannot be made to collide.
        if type(key) is not str:
            raise CheckpointError("dictionary keys must be strings")
        target[key] = value


def _interpret(data: bytes, deadline: Deadline) -> Any:
    """Return the object that the pickle in ``data`` describes."""
    source = io.BytesIO(data)
    stack: list[Any] = []
    marks: list[list[Any]] = []
    memo: dict[int, Any] = {}
    frame_end = None

    def pop_mark() -> list[Any]:
        nonlocal stack
        items, stack = stack, marks.pop()
        return items

    for count, (opcode, arg, position) in enumerate(pickletools.genops(source), 1):
        if count > MAX_LEGACY_OPCODES:
            raise CheckpointError("checkpoint has too many pickle opcodes")
        if not count % 1024:
            deadline.check()
        if frame_end is not None:
            if position >= frame_end:
                frame_end = None
            elif source.tell() > frame_end:
                raise CheckpointError("opcode crosses a frame boundary")
        name = opcode.name
        if name in _VALUES:
            stack.append(arg)
        elif name in _CONSTANTS:
            stack.append(_CONSTANTS[name])
        elif name == "PROTO":
            if arg > 5:
                raise CheckpointError("unsupported pickle protocol")
        elif name == "FRAME":
            if frame_end is not None or arg > len(data) - source.tell():
                raise CheckpointError("invalid frame")
            frame_end = source.tell() + arg
        elif name == "MARK":
            marks.append(stack)
            stack = []
        elif name == "POP":
            if stack:
                stack.pop()
            else:
                pop_mark()
        elif name == "POP_MARK":
            pop_mark()
        elif name == "DUP":
            stack.append(stack[-1])
        elif name in ("PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE"):
            index = len(memo) if name == "MEMOIZE" else arg
            if not 0 <= index < 2**31:
                raise CheckpointError("invalid memo index")
            memo[index] = stack[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name in _TUPLES:
            size = _TUPLES[name]
            if len(stack) < size:
                raise CheckpointError("pickle stack underflow")
            stack[-size:] = [tuple(stack[-size:])]
        elif name == "TUPLE":
            items = pop_mark()
            stack.append(tuple(items))
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "LIST":
            items = pop_mark()
            stack.append(items)
        elif name in ("APPEND", "APPENDS"):
            items = pop_mark() if name == "APPENDS" else [stack.pop()]
            if type(stack[-1]) is not list:
                raise CheckpointError("invalid list")
            stack[-1].extend(items)
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "DICT":
            items = pop_mark()
            stack.append({})
            _set_items(stack[-1], items)
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            _set_items(stack[-1], [key, value])
        elif name == "SETITEMS":
            items = pop_mark()
            _set_items(stack[-1], items)
        elif name == "GLOBAL":
            stack.append(_global(*arg.split(" ", 1)))
        elif name == "STACK_GLOBAL":
            attribute, module = stack.pop(), stack.pop()
            stack.append(_global(module, attribute))
        elif name == "REDUCE":
            args, function = stack.pop(), stack.pop()
            if type(args) is not tuple:
                raise CheckpointError("invalid call")
            if function is _ORDERED_DICT and not args:
                stack.append({})
            elif function is _REBUILD:
                stack.append(_rebuild(args))
            else:
                raise CheckpointError("invalid call")
        elif name == "STOP":
            if len(stack) != 1 or marks or source.tell() != len(data):
                raise CheckpointError("data is left over in the checkpoint")
            return stack[0]
        else:
            raise CheckpointError(f"unsupported pickle opcode {name}")
    raise CheckpointError("pickle has no end")


def read_legacy(stream: BinaryIO, deadline: Deadline) -> LegacyContent:
    """Read the format 1 checkpoint in the open file ``stream``."""
    size = stream.seek(0, io.SEEK_END)
    if size > MAX_LEGACY_BYTES:
        raise CheckpointError(f"checkpoint is larger than {MAX_LEGACY_BYTES} bytes")
    stream.seek(0)
    data = stream.read(size)
    try:
        content = _interpret(data, deadline)
    except CheckpointError:
        raise
    except (ValueError, IndexError, KeyError, OverflowError) as exc:
        raise CheckpointError("not a checkpoint") from exc

    required = {"name", "version", "tensors"}
    if type(content) is not dict or not required <= content.keys() <= required | {"graph"}:
        raise CheckpointError("checkpoint must be a dictionary with the expected fields")
    name = check_label("name", content["name"])
    version = check_label("version", content["version"])
    tensors = content["tensors"]
    if type(tensors) is not dict or not all(type(value) is Tensor for value in tensors.values()):
        raise CheckpointError("tensors must map names to tensors")
    return LegacyContent(name, version, tensors, build_layers(content.get("graph", []), {}))
