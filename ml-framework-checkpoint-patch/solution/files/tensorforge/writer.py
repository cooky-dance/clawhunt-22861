"""Writing of format 2 checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import zipfile
from typing import Any, BinaryIO, Mapping, Optional, Sequence, Union

from .archive import ASSET_PREFIX, PackageReader
from .codecs import check_codecs, encode
from .errors import CheckpointError
from .fileio import replacing
from .limits import MAX_MANIFEST_BYTES, MAX_STORAGE_BYTES
from .loader import LoadState
from .manifest import (
    FORMAT_VERSION,
    STORAGE_PREFIX,
    check_asset_path,
    check_label,
    read_assets,
    read_manifest,
)
from .signing import MANIFEST_MEMBER, SIGNATURE_MEMBER, sign
from .tensor import Tensor, check_view


def _to_json(value: Any) -> Any:
    """Convert mappings and sequences for ``json``, which would accept keys of other types."""
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise CheckpointError("names and keys must be strings")
        return {key: _to_json(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, memoryview)):
        return [_to_json(item) for item in value]
    return value


def _get_bytes(owner: str, data: Any) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise CheckpointError(f"{owner} must be bytes")
    return bytes(data)


def _describe_tensors(
    tensors: Mapping[str, Tensor], codecs: list[str], state: LoadState
) -> tuple[dict[str, Any], dict[str, Any], dict[str, bytes]]:
    """Return the tensor entries, storage entries and encoded storage members.

    Tensors that use the same storage object share one storage entry. What a
    reader has to do for the storages is charged to ``state``.
    """
    ids: dict[int, str] = {}
    storage_entries: dict[str, Any] = {}
    tensor_entries: dict[str, Any] = {}
    members: dict[str, bytes] = {}
    for name, tensor in tensors.items():
        if not isinstance(tensor, Tensor):
            raise CheckpointError(f"{name!r} is not a tensor")
        storage = _get_bytes("storage", tensor.storage)
        check_view(len(storage), tensor.dtype, tensor.shape, tensor.strides, tensor.offset)
        storage_id = ids.get(id(tensor.storage))
        if storage_id is None:
            if len(storage) > MAX_STORAGE_BYTES:
                raise CheckpointError(f"storage of {name!r} is larger than {MAX_STORAGE_BYTES} bytes")
            state.add_storages([len(storage)])
            storage_id = ids[id(tensor.storage)] = str(len(ids))
            file = STORAGE_PREFIX + storage_id
            members[file], work = encode(storage, codecs)
            state.add_work([work])
            storage_entries[storage_id] = {
                "file": file,
                "codecs": codecs,
                "nbytes": len(storage),
                "sha256": hashlib.sha256(storage).hexdigest(),
            }
        tensor_entries[name] = {
            "storage": storage_id,
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "strides": list(tensor.strides),
            "offset": tensor.offset,
        }
    return tensor_entries, storage_entries, members


def _encode_manifest(manifest: dict[str, Any]) -> bytes:
    try:
        text = json.dumps(_to_json(manifest), ensure_ascii=False, indent=1, allow_nan=False)
        payload = text.encode("utf-8")
    except CheckpointError:
        raise
    except (TypeError, ValueError, RecursionError) as exc:
        # ValueError covers NaN, circular references and unpaired surrogates.
        raise CheckpointError(f"manifest cannot be written as JSON: {exc}") from exc
    if len(payload) > MAX_MANIFEST_BYTES:
        raise CheckpointError(f"manifest is larger than {MAX_MANIFEST_BYTES} bytes")
    return payload


def _write_package(stream: BinaryIO, members: Mapping[str, bytes], key: Optional[bytes]) -> None:
    """Write ``members`` to ``stream`` and check the result like a reader does."""
    try:
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as package:
            for member, data in members.items():
                package.writestr(member, data)
    except (struct.error, zipfile.LargeZipFile) as exc:
        # A member name can be too long.
        raise CheckpointError(f"package cannot be written: {exc}") from exc
    reader = PackageReader(stream)
    for _ in read_assets(reader, read_manifest(reader, key)):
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

    Raises CheckpointError if the package would violate the format. A file
    that exists at ``path`` is only replaced by a complete package. The base
    is not examined: limits that include it are up to the reader.
    """
    codecs = check_codecs(list(codecs))
    tensor_entries, storage_entries, members = _describe_tensors(
        tensors or {}, codecs, LoadState()
    )
    manifest: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "name": check_label("name", name),
        "version": check_label("version", version),
        "storages": storage_entries,
        "tensors": tensor_entries,
    }
    optional = {"title": title, "base": base, "graph": graph, "blocks": blocks}
    manifest.update((field, value) for field, value in optional.items() if value is not None)
    if assets:
        manifest["assets"] = {}
        for asset, data in assets.items():
            if not isinstance(asset, str):
                raise CheckpointError("asset paths must be strings")
            content = _get_bytes(f"asset {asset!r}", data)
            manifest["assets"][check_asset_path(asset)] = hashlib.sha256(content).hexdigest()
            members[ASSET_PREFIX + asset] = content

    payload = _encode_manifest(manifest)
    first = {MANIFEST_MEMBER: payload}
    if key is not None:
        first[SIGNATURE_MEMBER] = sign(payload, key)
    with replacing(os.fsdecode(path)) as stream:
        _write_package(stream, {**first, **members}, key)
