"""Loading of checkpoints."""

from __future__ import annotations

import hashlib
import os
import zipfile
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from .archive import PackageReader
from .cache import StorageCache
from .codecs import decode
from .errors import CheckpointError
from .graph import build_layers
from .legacy import read_legacy
from .limits import MAX_STORAGE_BYTES
from .manifest import Manifest, StorageEntry, read_manifest
from .signing import verify_package
from .tensor import Tensor, check_view


@dataclass
class Checkpoint:
    """A loaded checkpoint."""

    name: str
    version: str
    title: str
    tensors: dict[str, Tensor] = field(default_factory=dict)
    layers: list[Any] = field(default_factory=list)
    verified: bool = False
    format: int = 2


def _load_storage(
    reader: PackageReader, entry: StorageEntry, cache: Optional[StorageCache]
) -> bytes:
    """Return the decoded bytes of one storage, using the cache if there is one."""
    if not reader.has(entry.file):
        raise CheckpointError(f"package has no member {entry.file!r}")
    if cache is not None and entry.sha256 is not None:
        cached = cache.get(entry.sha256)
        if cached is not None:
            return cached

    data = decode(reader.read(entry.file, MAX_STORAGE_BYTES), entry.codecs, entry.nbytes)
    if entry.sha256 is not None:
        if cache is not None:
            cache.put(entry.sha256, data)
        if hashlib.sha256(data).hexdigest() != entry.sha256:
            raise CheckpointError(f"digest of {entry.file!r} does not match")
    return data


def _load_tensors(
    reader: PackageReader, manifest: Manifest, cache: Optional[StorageCache]
) -> dict[str, Tensor]:
    """Decode the storages of a package and create its tensors."""
    storages = {
        storage_id: _load_storage(reader, entry, cache)
        for storage_id, entry in manifest.storages.items()
    }
    tensors: dict[str, Tensor] = {}
    for name, entry in manifest.tensors.items():
        if entry.storage not in storages:
            raise CheckpointError(f"tensor {name!r} refers to unknown storage {entry.storage!r}")
        storage = storages[entry.storage]
        check_view(len(storage), entry.dtype, entry.shape, entry.strides, entry.offset)
        tensors[name] = Tensor(storage, entry.dtype, entry.shape, entry.strides, entry.offset)
    return tensors


def _load_base(path: str, base: str, cache: Optional[StorageCache]) -> dict[str, Tensor]:
    """Load the tensors of the base package that the package at ``path`` names."""
    base_path = os.path.join(os.path.dirname(path), base)
    if not os.path.isfile(base_path):
        raise CheckpointError(f"base package {base!r} not found")
    return _load(base_path, None, cache).tensors


def _load_package(
    path: str, key: Optional[bytes], cache: Optional[StorageCache]
) -> Checkpoint:
    """Load a format 2 package together with its bases."""
    with PackageReader(path, key) as reader:
        verified = verify_package(reader)
        manifest = read_manifest(reader)
        layers = build_layers(manifest.graph, manifest.blocks)
        tensors: dict[str, Tensor] = {}
        if manifest.base is not None:
            tensors.update(_load_base(path, manifest.base, cache))
        tensors.update(_load_tensors(reader, manifest, cache))
    return Checkpoint(
        name=manifest.name,
        version=manifest.version,
        title=manifest.title,
        tensors=tensors,
        layers=layers,
        verified=verified,
        format=2,
    )


def _load(path: str, key: Optional[bytes], cache: Optional[StorageCache]) -> Checkpoint:
    """Load the checkpoint at ``path`` in whichever format it has."""
    if zipfile.is_zipfile(path):
        return _load_package(path, key, cache)
    content = read_legacy(path)
    return Checkpoint(
        name=content.name,
        version=content.version,
        title=f"{content.name} {content.version}",
        tensors=content.tensors,
        layers=content.layers,
        verified=False,
        format=1,
    )


def load_checkpoint(
    path: Union[str, os.PathLike],
    *,
    key: Optional[bytes] = None,
    cache_dir: Union[str, os.PathLike, None] = None,
) -> Checkpoint:
    """Load a checkpoint of either format.

    With ``key`` the signature of the package is verified. With ``cache_dir``
    decoded storages are kept in that directory and reused by later loads.
    Raises CheckpointError if the checkpoint is not acceptable.
    """
    cache = StorageCache(cache_dir) if cache_dir is not None else None
    return _load(os.fspath(path), key, cache)
