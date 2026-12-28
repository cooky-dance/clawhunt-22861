"""Writing of format 2 checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from typing import Any, Mapping, Optional, Sequence, Union

from .codecs import encode
from .errors import CheckpointError
from .limits import MAX_CODECS, MAX_MANIFEST_BYTES, MAX_STORAGE_BYTES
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
    ids: dict[int, str] = {}
    storage_entries: dict[str, Any] = {}
    tensor_entries: dict[str, Any] = {}
    members: dict[str, bytes] = {}
    for name, tensor in tensors.items():
        check_view(
            len(tensor.storage), tensor.dtype, tensor.shape, tensor.strides, tensor.offset
        )
        storage_id = ids.get(id(tensor.storage))
        if storage_id is None:
            if len(tensor.storage) > MAX_STORAGE_BYTES:
                raise CheckpointError(f"storage of {name!r} is larger than {MAX_STORAGE_BYTES} bytes")
            storage_id = ids[id(tensor.storage)] = str(len(ids))
            file = STORAGE_PREFIX + storage_id
            members[file] = encode(tensor.storage, codecs)
            storage_entries[storage_id] = {
                "file": file,
                "codecs": list(codecs),
                "nbytes": len(tensor.storage),
                "sha256": hashlib.sha256(tensor.storage).hexdigest(),
            }
        tensor_entries[name] = {
            "storage": storage_id,
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "strides": list(tensor.strides),
            "offset": tensor.offset,
        }
    return tensor_entries, storage_entries, members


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
    if len(codecs) > MAX_CODECS:
        raise CheckpointError(f"at most {MAX_CODECS} codecs can be combined")
    tensor_entries, storage_entries, members = _describe_tensors(tensors or {}, codecs)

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
        manifest["blocks"] = {block: list(nodes) for block, nodes in blocks.items()}
    if assets:
        manifest["assets"] = {}
        for asset, data in assets.items():
            manifest["assets"][check_asset_path(asset)] = hashlib.sha256(data).hexdigest()
            members[ASSET_PREFIX + asset] = data

    payload = json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8")
    if len(payload) > MAX_MANIFEST_BYTES:
        raise CheckpointError(f"manifest is larger than {MAX_MANIFEST_BYTES} bytes")

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr(MANIFEST_MEMBER, payload)
        if key is not None:
            package.writestr(SIGNATURE_MEMBER, sign(payload, key))
        for member, data in members.items():
            package.writestr(member, data)
