"""Parsing and validation of package manifests."""

from __future__ import annotations

import decimal
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from .errors import CheckpointError
from .graph import build_layers
from .limits import MAX_CODECS, MAX_LABEL_CHARS, MAX_STORAGE_BYTES, MAX_TITLE_CHARS

FORMAT_VERSION = 2
DEFAULT_TITLE = "{name} {version}"
STORAGE_PREFIX = "storages/"
ASSET_PREFIX = "assets/"

_CODECS = ("zlib", "rle", "delta")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_TITLE_TOKEN = re.compile(r"\{\{|\}\}|\{name\}|\{version\}|[{}]")


@dataclass(frozen=True)
class StorageEntry:
    """Where a storage is kept and what it decodes to."""

    file: str
    codecs: tuple[str, ...]
    nbytes: int
    sha256: str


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
    """The content of ``manifest.json`` with title and layers already built."""

    name: str
    version: str
    title: str
    base: Optional[str]
    storages: dict[str, StorageEntry]
    tensors: dict[str, TensorEntry]
    layers: list[Any]
    assets: dict[str, str]


def check_label(field: str, value: Any) -> str:
    """Validate a checkpoint name or version."""
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_LABEL_CHARS:
        raise CheckpointError(f"{field} must be a string of 1 to {MAX_LABEL_CHARS} characters")
    return value


def check_asset_path(path: Any) -> str:
    """Validate the path of an asset as it appears in a manifest."""
    if (
        not isinstance(path, str)
        or any(char in path for char in "\\:\0")
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise CheckpointError("invalid asset path")
    return path


def check_base_name(base: Any) -> str:
    """Validate the reference to a base package."""
    if not isinstance(base, str) or base in ("", ".", "..") or "/" in base or "\0" in base:
        raise CheckpointError("base must be a plain file name")
    try:
        base.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CheckpointError("base must be a plain file name") from exc
    return base


def render_title(template: Any, name: str, version: str) -> str:
    """Fill in a title template."""
    if not isinstance(template, str):
        raise CheckpointError("title must be a string")
    values = {"{{": "{", "}}": "}", "{name}": name, "{version}": version}
    pieces: list[str] = []
    length = done = 0

    def append(piece: str) -> None:
        nonlocal length
        length += len(piece)
        if length > MAX_TITLE_CHARS:
            raise CheckpointError(f"title is longer than {MAX_TITLE_CHARS} characters")
        pieces.append(piece)

    for match in _TITLE_TOKEN.finditer(template):
        if match.group() not in values:
            raise CheckpointError("invalid title template")
        append(template[done : match.start()])
        append(values[match.group()])
        done = match.end()
    append(template[done:])
    return "".join(pieces)


def _object(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CheckpointError(f"{what} must be an object")
    return value


def _check_fields(
    value: Any, what: str, required: set[str], optional: frozenset[str] = frozenset()
) -> None:
    if not required <= _object(value, what).keys() <= required | optional:
        raise CheckpointError(f"{what} has missing or unknown fields")


def _check_digest(value: Any) -> str:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise CheckpointError("a digest must be 64 lowercase hex digits")
    return value


def _parse_storage(entry: Any) -> StorageEntry:
    _check_fields(entry, "storage", {"file", "codecs", "nbytes", "sha256"})
    file, codecs, nbytes = entry["file"], entry["codecs"], entry["nbytes"]
    if not isinstance(file, str) or not file.startswith(STORAGE_PREFIX) or file == STORAGE_PREFIX:
        raise CheckpointError(f"storage file must be under {STORAGE_PREFIX}")
    if (
        not isinstance(codecs, list)
        or len(codecs) > MAX_CODECS
        or not all(isinstance(codec, str) and codec in _CODECS for codec in codecs)
    ):
        raise CheckpointError("invalid codec list")
    if type(nbytes) is not int or not 0 <= nbytes <= MAX_STORAGE_BYTES:
        raise CheckpointError("invalid storage size")
    return StorageEntry(file, tuple(codecs), nbytes, _check_digest(entry["sha256"]))


def _parse_tensor(entry: Any) -> TensorEntry:
    # The view itself is checked against its storage by check_view().
    _check_fields(
        entry, "tensor", {"storage", "dtype", "shape"}, frozenset({"strides", "offset"})
    )
    if not isinstance(entry["storage"], str):
        raise CheckpointError("tensor storage must be a storage id")
    if not isinstance(entry["shape"], list):
        raise CheckpointError("shape must be a list")
    if "strides" in entry and not isinstance(entry["strides"], list):
        raise CheckpointError("strides must be a list")
    return TensorEntry(
        storage=entry["storage"],
        dtype=entry["dtype"],
        shape=entry["shape"],
        strides=entry.get("strides"),
        offset=entry.get("offset", 0),
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise CheckpointError("manifest has a duplicate key")
    return result


def _reject_constant(text: str) -> Any:
    raise CheckpointError("manifest contains a number that is not JSON")


def _parse_int(text: str) -> int:
    # Huge strides of dimensions that never advance are valid.
    return int(text) if len(text) <= 4000 else int(decimal.Decimal(text))


def parse_manifest(data: bytes) -> Manifest:
    """Parse and validate the bytes of a manifest."""
    try:
        raw = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_int=_parse_int,
        )
    except CheckpointError:
        raise
    except (ValueError, RecursionError) as exc:
        raise CheckpointError("manifest is not valid JSON") from exc
    _check_fields(
        raw,
        "manifest",
        {"format", "name", "version"},
        frozenset({"title", "base", "storages", "tensors", "graph", "blocks", "assets"}),
    )
    if type(raw["format"]) is not int or raw["format"] != FORMAT_VERSION:
        raise CheckpointError("unsupported format")

    name = check_label("name", raw["name"])
    version = check_label("version", raw["version"])
    assets = {
        check_asset_path(path): _check_digest(digest)
        for path, digest in _object(raw.get("assets", {}), "assets").items()
    }
    # With a slash appended, a directory of a path sorts directly before
    # something inside it.
    ordered = sorted(path + "/" for path in assets)
    if any(later.startswith(earlier) for earlier, later in zip(ordered, ordered[1:])):
        raise CheckpointError("an asset path is a directory of another one")

    return Manifest(
        name=name,
        version=version,
        title=render_title(raw.get("title", DEFAULT_TITLE), name, version),
        base=check_base_name(raw["base"]) if "base" in raw else None,
        storages={
            storage_id: _parse_storage(entry)
            for storage_id, entry in _object(raw.get("storages", {}), "storages").items()
        },
        tensors={
            key: _parse_tensor(entry)
            for key, entry in _object(raw.get("tensors", {}), "tensors").items()
        },
        layers=build_layers(raw.get("graph", []), raw.get("blocks", {})),
        assets=assets,
    )
