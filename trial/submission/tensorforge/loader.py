"""Loading of checkpoints."""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Optional, Union

from .archive import PackageReader
from .cache import StorageCache, entry_name
from .codecs import decode
from .deadline import Deadline
from .errors import CheckpointError
from .legacy import read_legacy
from .limits import (
    MAX_ASSET_BYTES,
    MAX_BASES,
    MAX_MANIFEST_BYTES,
    MAX_STORAGE_BYTES,
    MAX_TOTAL_ASSET_BYTES,
    MAX_TOTAL_STORAGE_BYTES,
    MAX_TOTAL_WORK_BYTES,
)
from .manifest import ASSET_PREFIX, Manifest, StorageEntry, parse_manifest
from .signing import MANIFEST_MEMBER, verify_package
from .tensor import Tensor, check_view

_PACKAGE_MAGIC = b"PK\x03\x04"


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


def open_file(path: str, flags: int = 0) -> BinaryIO:
    """Open a regular file for reading without ever blocking on it."""
    for flag in ("O_NONBLOCK", "O_BINARY"):
        flags |= getattr(os, flag, 0)
    descriptor = os.open(path, os.O_RDONLY | flags)
    try:
        mode = os.fstat(descriptor).st_mode
        if stat.S_ISDIR(mode):
            raise IsADirectoryError(f"{path!r} is a directory")
        if not stat.S_ISREG(mode):
            raise CheckpointError("checkpoint is not a regular file")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


class Load:
    """The state of one load: open files and the budgets shared by all bases.

    Every file is opened once, so that a load sees a single version of it.
    """

    def __init__(self, key: Optional[bytes], cache: Optional[StorageCache]) -> None:
        self.key = key
        self.cache = cache
        self.deadline = Deadline()
        self.files: dict[str, BinaryIO] = {}
        self.decoded: dict[str, tuple[bytes, int]] = {}
        self.storage_bytes = 0
        self.work = 0
        # Contents of the assets of the outermost package, if they are wanted.
        self.assets: Optional[dict[str, bytes]] = None

    def open(self, path: str) -> BinaryIO:
        """Open the file that the caller names."""
        stream = open_file(path)
        self.files[os.path.realpath(path)] = stream
        return stream

    def close(self) -> None:
        for stream in self.files.values():
            stream.close()

    def add_storage_bytes(self, size: int) -> None:
        self.storage_bytes += size
        if self.storage_bytes > MAX_TOTAL_STORAGE_BYTES:
            raise CheckpointError("storages are too large in total")

    def add_work(self, work: int) -> None:
        self.work += work
        if self.work > MAX_TOTAL_WORK_BYTES:
            raise CheckpointError("storages take too much work to decode")

    def open_base(self, path: str, base: str) -> BinaryIO:
        """Open the base that the package at ``path`` names."""
        directory = os.path.dirname(path) or "."
        try:
            root = os.path.join(os.path.realpath(directory), "")
            target = os.path.realpath(os.path.join(directory, base))
            if not target.startswith(root):
                raise CheckpointError("base leads out of its directory")
            if target not in self.files:
                stream = open_file(target, getattr(os, "O_NOFOLLOW", 0))
                self.files[target] = stream
                # A link may have appeared since the path was resolved.
                link = f"/proc/self/fd/{stream.fileno()}"
                if os.path.islink(link) and not os.readlink(link).startswith(root):
                    raise CheckpointError("base leads out of its directory")
        except CheckpointError:
            raise
        except (OSError, ValueError) as exc:
            raise CheckpointError("base package cannot be opened") from exc
        return self.files[target]

    def storage(self, reader: PackageReader, entry: StorageEntry) -> bytes:
        """Return the decoded bytes of one storage, using the cache if there is one."""
        self.add_storage_bytes(entry.nbytes)
        encoded_size = reader.size(entry.file, MAX_STORAGE_BYTES)
        self.add_work(encoded_size)
        encoded = reader.read(entry.file, MAX_STORAGE_BYTES)
        name = entry_name(encoded, entry.codecs, entry.sha256)
        found = self.decoded.get(name)
        if found is None and self.cache is not None:
            found = self.cache.get(name, entry.codecs, encoded_size, entry.nbytes, entry.sha256)
        if found is None:
            data, work = decode(
                encoded, entry.codecs, MAX_TOTAL_WORK_BYTES - self.work, self.deadline
            )
            if len(data) != entry.nbytes or hashlib.sha256(data).hexdigest() != entry.sha256:
                raise CheckpointError("storage does not match its size and digest")
            if self.cache is not None:
                self.cache.put(name, entry.codecs, encoded_size, data, work)
        else:
            data, work = found
        if len(data) != entry.nbytes:
            raise CheckpointError("storage does not match its size")
        self.add_work(work)
        self.decoded[name] = data, work
        return data

    def check_assets(self, reader: PackageReader, manifest: Manifest, outermost: bool) -> None:
        """Check that the assets of a package are exactly those it lists."""
        members = [ASSET_PREFIX + path for path in manifest.assets]
        if reader.count(ASSET_PREFIX) != len(members) or not all(map(reader.has, members)):
            raise CheckpointError("asset members do not match the manifest")
        if sum(reader.size(name, MAX_ASSET_BYTES) for name in members) > MAX_TOTAL_ASSET_BYTES:
            raise CheckpointError("assets are too large in total")
        for path, digest in manifest.assets.items():
            data = reader.read(ASSET_PREFIX + path, MAX_ASSET_BYTES)
            if hashlib.sha256(data).hexdigest() != digest:
                raise CheckpointError("asset does not match its digest")
            if outermost and self.assets is not None:
                self.assets[path] = data

    def load(
        self, stream: BinaryIO, path: str, depth: int = 0, follow_base: bool = True
    ) -> Checkpoint:
        """Load the checkpoint in ``stream``, which was found at ``path``."""
        stream.seek(0)
        if stream.read(len(_PACKAGE_MAGIC)) != _PACKAGE_MAGIC:
            return self.load_legacy(stream)

        manifest, tensors = self.load_package(stream, depth == 0)
        # The base comes after the package itself, so that the directory of
        # only one package is in memory at any time.
        if manifest.base is not None and follow_base:
            if depth >= MAX_BASES:
                raise CheckpointError(f"more than {MAX_BASES} bases")
            base = self.open_base(path, manifest.base)
            tensors = {**self.load(base, path, depth + 1).tensors, **tensors}
        return Checkpoint(
            name=manifest.name,
            version=manifest.version,
            title=manifest.title,
            tensors=tensors,
            layers=manifest.layers,
            verified=self.key is not None,
            format=2,
        )

    def load_package(
        self, stream: BinaryIO, outermost: bool
    ) -> tuple[Manifest, dict[str, Tensor]]:
        """Read one package, without its base."""
        reader = PackageReader(stream, self.deadline)
        data = reader.read(MANIFEST_MEMBER, MAX_MANIFEST_BYTES)
        if self.key is not None:
            verify_package(reader, data, self.key)
        manifest = parse_manifest(data)
        self.check_assets(reader, manifest, outermost)

        storages = {
            storage_id: self.storage(reader, entry)
            for storage_id, entry in manifest.storages.items()
        }
        tensors: dict[str, Tensor] = {}
        for name, entry in manifest.tensors.items():
            if entry.storage not in storages:
                raise CheckpointError("tensor refers to an unknown storage")
            storage = storages[entry.storage]
            check_view(len(storage), entry.dtype, entry.shape, entry.strides, entry.offset)
            tensors[name] = Tensor(storage, entry.dtype, entry.shape, entry.strides, entry.offset)
        return manifest, tensors

    def load_legacy(self, stream: BinaryIO) -> Checkpoint:
        """Load a format 1 checkpoint."""
        if self.key is not None:
            raise CheckpointError("format 1 checkpoints cannot be verified")
        content = read_legacy(stream, self.deadline)
        storages = {id(tensor.storage): len(tensor.storage) for tensor in content.tensors.values()}
        self.add_storage_bytes(sum(storages.values()))
        return Checkpoint(
            name=content.name,
            version=content.version,
            title=f"{content.name} {content.version}",
            tensors=content.tensors,
            layers=content.layers,
            verified=False,
            format=1,
        )


def run_load(load: Load, stream: BinaryIO, path: str, follow_base: bool = True) -> Checkpoint:
    """Run a load, reporting every failure to parse as CheckpointError."""
    try:
        return load.load(stream, path, follow_base=follow_base)
    except (CheckpointError, OSError):
        raise
    except Exception as exc:
        raise CheckpointError(f"invalid checkpoint ({type(exc).__name__})") from exc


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
    path = os.fsdecode(path)
    load = Load(key, StorageCache(cache_dir) if cache_dir is not None else None)
    try:
        return run_load(load, load.open(path), path)
    finally:
        load.close()
