"""Reader for format 1 checkpoints."""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Any, Union

from .errors import CheckpointError
from .graph import build_layers
from .limits import MAX_LEGACY_BYTES
from .manifest import check_label
from .tensor import Tensor


@dataclass(frozen=True)
class LegacyContent:
    """The validated content of a format 1 file."""

    name: str
    version: str
    tensors: dict[str, Tensor]
    layers: list[Any]


class CheckpointUnpickler(pickle.Unpickler):
    """Unpickler limited to the types that occur in checkpoints."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" or module.startswith("tensorforge"):
            return super().find_class(module, name)
        raise CheckpointError(f"checkpoint refers to unsupported type {module}.{name}")


def read_legacy(path: Union[str, os.PathLike]) -> LegacyContent:
    """Read the format 1 checkpoint at ``path``."""
    with open(path, "rb") as stream:
        if os.fstat(stream.fileno()).st_size > MAX_LEGACY_BYTES:
            raise CheckpointError(f"checkpoint is larger than {MAX_LEGACY_BYTES} bytes")
        try:
            content = CheckpointUnpickler(stream).load()
        except (pickle.UnpicklingError, EOFError) as exc:
            raise CheckpointError(f"not a checkpoint: {exc}") from exc
    if not isinstance(content, dict):
        raise CheckpointError("checkpoint must contain a dictionary")

    name = check_label("name", content["name"])
    version = check_label("version", content["version"])

    tensors = content["tensors"]
    if not isinstance(tensors, dict):
        raise CheckpointError("tensors must be a dictionary")
    for key, tensor in tensors.items():
        if not isinstance(key, str) or not isinstance(tensor, Tensor):
            raise CheckpointError("tensors must map names to tensors")

    return LegacyContent(
        name=name,
        version=version,
        tensors=dict(tensors),
        layers=build_layers(content.get("graph", []), {}),
    )
