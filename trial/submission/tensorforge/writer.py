"""Writing of format 2 checkpoints."""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import stat
import zipfile
from typing import Any, Mapping, Optional, Sequence, Union

from .codecs import encode
from .errors import CheckpointError
from .limits import MAX_CODECS, MAX_STORAGE_BYTES
from .loader import Load, run_load
from .manifest import (
    ASSET_PREFIX,
    FORMAT_VERSION,
    STORAGE_PREFIX,
    check_asset_path,
    check_base_name,
    check_label,
)
from .signing import MANIFEST_MEMBER, SIGNATURE_MEMBER, sign
from .tensor import Tensor, check_view


def _describe_tensors(
    tensors: Mapping[str, Tensor], codecs: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, bytes]]:
    """Return the tensor entries, storage entries and encoded storage members.

    Tensors that use the same storage object share one storage entry.
    """
    ids: dict[int, tuple[str, int]] = {}
    storage_entries: dict[str, Any] = {}
    tensor_entries: dict[str, Any] = {}
    members: dict[str, bytes] = {}
    for name, tensor in tensors.items():
        if not isinstance(name, str):
            raise CheckpointError("tensor names must be strings")
        if id(tensor.storage) not in ids:
            data = bytes(memoryview(tensor.storage))
            if len(data) > MAX_STORAGE_BYTES:
                raise CheckpointError(f"storage of {name!r} is larger than {MAX_STORAGE_BYTES} bytes")
            storage_id = str(len(ids))
            ids[id(tensor.storage)] = storage_id, len(data)
            file = STORAGE_PREFIX + storage_id
            members[file] = encode(data, codecs)
            storage_entries[storage_id] = {
                "file": file,
                "codecs": list(codecs),
                "nbytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        storage_id, size = ids[id(tensor.storage)]
        check_view(size, tensor.dtype, tensor.shape, tensor.strides, tensor.offset)
        tensor_entries[name] = {
            "storage": storage_id,
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "strides": list(tensor.strides),
            "offset": tensor.offset,
        }
    return tensor_entries, storage_entries, members


def _build_package(
    name: str,
    version: str,
    tensors: Mapping[str, Tensor],
    graph: Optional[Sequence[Mapping[str, Any]]],
    blocks: Optional[Mapping[str, Sequence[Mapping[str, Any]]]],
    assets: Mapping[str, bytes],
    title: Optional[str],
    base: Optional[str],
    codecs: Sequence[str],
    key: Optional[bytes],
) -> io.BytesIO:
    """Return the package in memory."""
    codecs = list(codecs)
    if len(codecs) > MAX_CODECS:
        raise CheckpointError(f"at most {MAX_CODECS} codecs can be combined")
    tensor_entries, storage_entries, members = _describe_tensors(tensors, codecs)

    manifest: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "name": check_label("name", name),
        "version": check_label("version", version),
        "storages": storage_entries,
        "tensors": tensor_entries,
    }
    if title is not None:
        manifest["title"] = title
    if base is not None:
        manifest["base"] = check_base_name(base)
    if graph is not None:
        manifest["graph"] = list(graph)
    if blocks is not None:
        if not all(isinstance(block, str) for block in blocks):
            raise CheckpointError("block names must be strings")
        manifest["blocks"] = {block: list(nodes) for block, nodes in blocks.items()}
    if assets:
        manifest["assets"] = {}
        for asset, content in assets.items():
            data = bytes(memoryview(content))
            manifest["assets"][check_asset_path(asset)] = hashlib.sha256(data).hexdigest()
            members[ASSET_PREFIX + asset] = data

    payload = json.dumps(manifest, ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr(MANIFEST_MEMBER, payload)
        if key is not None:
            package.writestr(SIGNATURE_MEMBER, sign(payload, key))
        for member, data in members.items():
            package.writestr(member, data)
    return buffer


def _write_atomically(path: str, data: bytes) -> None:
    temporary = os.path.join(os.path.dirname(path), f".tf-{secrets.token_hex(12)}.tmp")
    try:
        with open(temporary, "xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            mode = 0
        if stat.S_ISREG(mode):
            os.chmod(temporary, stat.S_IMODE(mode))
        os.replace(temporary, path)
    finally:
        try:
            os.remove(temporary)
        except FileNotFoundError:
            pass


def save_checkpoint(
    path: Union[str, os.PathLike],
    *,
    name: str,
    version: str,
    tensors: Optional[Mapping[str, Tensor]] = None,
    graph: Optional[Sequence[Mapping[str, Any]]] = None,
    blocks: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    assets: Optional[Mapping[str, bytes]] = None,
    title: Optional[str] = None,
    base: Optional[str] = None,
    codecs: Sequence[str] = (),
    key: Optional[bytes] = None,
) -> None:
    """Write a format 2 checkpoint to ``path``.

    ``codecs`` are applied in order to every storage. ``assets`` maps asset
    paths to their content. With ``key`` the package is signed.
    """
    path = os.fsdecode(path)
    try:
        if base is not None and base == os.path.basename(path):
            raise CheckpointError("a package cannot be its own base")
        package = _build_package(
            name, version, tensors or {}, graph, blocks, assets or {}, title, base, codecs, key
        )
        # The reader is the judge of what follows the format. The base is not
        # followed: it may be written later.
        run_load(Load(None, None), package, path, follow_base=False)
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"cannot write this checkpoint: {type(exc).__name__}: {exc}") from exc
    _write_atomically(path, package.getvalue())
