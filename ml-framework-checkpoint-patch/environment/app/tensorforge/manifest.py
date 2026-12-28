"""Parsing and validation of package manifests."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional

from .archive import PackageReader
from .errors import CheckpointError
from .limits import MAX_LABEL_CHARS, MAX_MANIFEST_BYTES, MAX_STORAGE_BYTES, MAX_TITLE_CHARS
from .signing import MANIFEST_MEMBER

FORMAT_VERSION = 2
DEFAULT_TITLE = "{name} {version}"
STORAGE_PREFIX = "storages/"
ASSET_PREFIX = "assets/"


@dataclass(frozen=True)
class StorageEntry:
    """Where a storage is kept and what it decodes to."""

    file: str
    codecs: list[str]
    nbytes: int
    sha256: Optional[str]


@dataclass(frozen=True)
class TensorEntry:
    """A view of one storage."""

    storage: str
    dtype: str
    shape: list[int]
    strides: Optional[list[int]]
    offset: int


@dataclass(frozen=True)
class Manifest:
    """The content of ``manifest.json`` with the title already rendered."""

    name: str
    version: str
    title: str
    base: Optional[str]
    storages: dict[str, StorageEntry]
    tensors: dict[str, TensorEntry]
    graph: list[Any]
    blocks: dict[str, Any]
    assets: dict[str, str]


def check_label(field: str, value: Any) -> str:
    """Validate a checkpoint name or version."""
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_LABEL_CHARS:
        raise CheckpointError(f"{field} must be a string of 1 to {MAX_LABEL_CHARS} characters")
    return value


def check_asset_path(path: str) -> str:
    """Validate the path of an asset as it appears in a manifest."""
    if not path or path.startswith("/") or any(char in path for char in "\\:\0"):
        raise CheckpointError(f"invalid asset path {path!r}")
    return path


def check_base_name(base: Any) -> str:
    """Validate the reference to a base package."""
    if not isinstance(base, str) or not base or os.path.isabs(base):
        raise CheckpointError("base must be a relative file name")
    return base


def render_title(template: Any, name: str, version: str, reader: PackageReader) -> str:
    """Fill in the title template of the package behind ``reader``."""
    if not isinstance(template, str):
        raise CheckpointError("title must be a string")
    try:
        title = template.format(name=name, version=version, package=reader)
    except (KeyError, IndexError, ValueError) as exc:
        raise CheckpointError(f"invalid title template: {exc}") from exc
    if len(title) > MAX_TITLE_CHARS:
        raise CheckpointError(f"title is longer than {MAX_TITLE_CHARS} characters")
    return title


def _parse_storage(storage_id: str, entry: dict[str, Any]) -> StorageEntry:
    file, codecs, nbytes = entry["file"], entry["codecs"], entry["nbytes"]
    if not isinstance(file, str) or not file.startswith(STORAGE_PREFIX):
        raise CheckpointError(f"storage {storage_id!r}: file must be under {STORAGE_PREFIX}")
    if not isinstance(codecs, list):
        raise CheckpointError(f"storage {storage_id!r}: codecs must be a list")
    if type(nbytes) is not int or not 0 <= nbytes <= MAX_STORAGE_BYTES:
        raise CheckpointError(f"storage {storage_id!r}: invalid nbytes")
    return StorageEntry(file, codecs, nbytes, entry.get("sha256"))


def _parse_tensor(entry: dict[str, Any]) -> TensorEntry:
    # The view itself is checked against its storage by check_view().
    strides = entry.get("strides")
    if strides is None and "strides" in entry:
        raise CheckpointError("strides must be a list")
    return TensorEntry(
        storage=entry["storage"],
        dtype=entry["dtype"],
        shape=entry["shape"],
        strides=strides,
        offset=entry.get("offset", 0),
    )


def read_manifest(reader: PackageReader) -> Manifest:
    """Read and validate the manifest of an open package."""
    text = reader.read(MANIFEST_MEMBER, MAX_MANIFEST_BYTES).decode("utf-8")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"manifest is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise CheckpointError("manifest must be an object")
    if type(raw["format"]) is not int or raw["format"] != FORMAT_VERSION:
        raise CheckpointError(f"unsupported format {raw['format']!r}")

    name = check_label("name", raw["name"])
    version = check_label("version", raw["version"])

    graph = raw.get("graph", [])
    if not isinstance(graph, list):
        raise CheckpointError("graph must be a list")
    blocks = raw.get("blocks", {})
    if not isinstance(blocks, dict):
        raise CheckpointError("blocks must be an object")

    assets = {check_asset_path(path): digest for path, digest in raw.get("assets", {}).items()}
    for path in assets:
        if not reader.has(ASSET_PREFIX + path):
            raise CheckpointError(f"asset {path!r} is missing from the package")

    return Manifest(
        name=name,
        version=version,
        title=render_title(raw.get("title", DEFAULT_TITLE), name, version, reader),
        base=check_base_name(raw["base"]) if "base" in raw else None,
        storages={
            storage_id: _parse_storage(storage_id, entry)
            for storage_id, entry in raw.get("storages", {}).items()
        },
        tensors={key: _parse_tensor(entry) for key, entry in raw.get("tensors", {}).items()},
        graph=graph,
        blocks=blocks,
        assets=assets,
    )
