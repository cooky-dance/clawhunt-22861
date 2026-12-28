"""Loading of checkpoints."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Iterable, Optional, Union

from .archive import PackageReader, is_package
from .cache import StorageCache, cache_key
from .codecs import decode
from .errors import CheckpointError
from .fileio import open_regular
from .legacy import read_legacy
from .limits import (
    MAX_BASES,
    MAX_STORAGE_BYTES,
    MAX_TOTAL_STORAGE_BYTES,
    MAX_TOTAL_WORK_BYTES,
)
from .manifest import Manifest, StorageEntry, read_assets, read_manifest
from .tensor import Tensor

_OPEN_ATTEMPTS = 5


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


@dataclass
class LoadState:
    """What a checkpoint and its bases have in common during one load."""

    key: Optional[bytes] = None
    cache: Optional[StorageCache] = None
    bases: int = 0
    storage_bytes: int = 0
    work_left: int = MAX_TOTAL_WORK_BYTES

    def add_storages(self, sizes: Iterable[int]) -> None:
        self.storage_bytes += sum(sizes)
        if self.storage_bytes > MAX_TOTAL_STORAGE_BYTES:
            raise CheckpointError(f"storages are larger than {MAX_TOTAL_STORAGE_BYTES} bytes")

    def add_work(self, sizes: Iterable[int]) -> None:
        self.work_left -= sum(sizes)
        if self.work_left < 0:
            raise CheckpointError(f"storages take more than {MAX_TOTAL_WORK_BYTES} bytes of work")

    def add_base(self) -> None:
        self.bases += 1
        if self.bases > MAX_BASES:
            raise CheckpointError(f"checkpoint has more than {MAX_BASES} bases")


def _load_storage(reader: PackageReader, entry: StorageEntry, state: LoadState) -> bytes:
    """Return the decoded bytes of one storage, using the cache if there is one."""
    encoded = reader.read(entry.file, MAX_STORAGE_BYTES)
    state.add_work([len(encoded)])
    cache = state.cache
    if cache is not None:
        key = cache_key(encoded, entry.codecs, entry.nbytes, entry.sha256)
        cached = cache.get(key, entry.codecs, entry.nbytes, entry.sha256)
        if cached is not None:
            data, sizes = cached
            state.add_work(sizes)
            return data

    try:
        data, sizes = decode(encoded, entry.codecs, entry.nbytes, state.work_left)
    except CheckpointError as exc:
        raise CheckpointError(f"{entry.file!r}: {exc}") from exc
    state.add_work(sizes)
    if hashlib.sha256(data).hexdigest() != entry.sha256:
        raise CheckpointError(f"digest of {entry.file!r} does not match")
    if cache is not None:
        cache.put(key, entry.codecs, data, sizes)
    return data


def _open_base(directory: str, base: str) -> BinaryIO:
    """Open the base package ``base``, which must really be in ``directory``."""
    path = os.path.join(directory, base)
    for attempt in range(_OPEN_ATTEMPTS):
        resolved = os.path.realpath(path)
        if os.path.dirname(resolved) != os.path.realpath(directory):
            raise CheckpointError(f"base package {base!r} is a link to another directory")
        try:
            return open_regular(resolved)
        except OSError as exc:
            # It may have become a link since it was resolved.
            if attempt == _OPEN_ATTEMPTS - 1:
                raise CheckpointError(f"base package {base!r} cannot be opened: {exc}") from exc
    raise AssertionError("unreachable")


def _load_base(directory: str, base: str, state: LoadState) -> dict[str, Tensor]:
    """Load the tensors of the base package called ``base``."""
    state.add_base()
    with _open_base(directory, base) as stream:
        try:
            return _load(stream, directory, state).tensors
        except OSError as exc:
            raise CheckpointError(f"base package {base!r} cannot be read: {exc}") from exc


def load_tensors(
    reader: PackageReader, manifest: Manifest, directory: str, state: LoadState
) -> dict[str, Tensor]:
    """Load the tensors of a package in ``directory`` and of its bases."""
    state.add_storages(entry.nbytes for entry in manifest.storages.values())
    tensors: dict[str, Tensor] = {}
    if manifest.base is not None:
        tensors.update(_load_base(directory, manifest.base, state))
    storages = {
        storage_id: _load_storage(reader, entry, state)
        for storage_id, entry in manifest.storages.items()
    }
    # The views were checked against the sizes of the storages with the manifest.
    for name, entry in manifest.tensors.items():
        tensors[name] = Tensor(
            storages[entry.storage], entry.dtype, entry.shape, entry.strides, entry.offset
        )
    return tensors


def _load(stream: BinaryIO, directory: str, state: LoadState) -> Checkpoint:
    """Load the checkpoint in ``stream``, a file in ``directory``, in whichever format it has.

    The file may be replaced at any time, so it is never opened a second time.
    """
    if is_package(stream):
        reader = PackageReader(stream)
        manifest = read_manifest(reader, state.key)
        for _ in read_assets(reader, manifest):
            pass  # Only the checks matter here.
        return Checkpoint(
            name=manifest.name,
            version=manifest.version,
            title=manifest.title,
            tensors=load_tensors(reader, manifest, directory, state),
            layers=manifest.layers,
            verified=manifest.verified,
            format=2,
        )
    if state.key is not None:
        raise CheckpointError("format 1 checkpoints are not signed")
    content = read_legacy(stream)
    storages = {id(tensor.storage): tensor.storage for tensor in content.tensors.values()}
    sizes = [len(storage) for storage in storages.values()]
    state.add_storages(sizes)
    state.add_work(sizes)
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

    With ``key`` the package and all of its bases must be signed with it.
    With ``cache_dir`` decoded storages are kept in that directory and reused
    by later loads. Raises CheckpointError if the checkpoint is not acceptable.
    """
    path = os.fsdecode(path)
    with open(path, "rb") as stream:
        cache = StorageCache(cache_dir) if cache_dir is not None else None
        return _load(stream, os.path.dirname(path), LoadState(key, cache))
