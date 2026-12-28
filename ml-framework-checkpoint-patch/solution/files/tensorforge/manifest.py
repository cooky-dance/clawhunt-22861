"""Parsing and validation of package manifests."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, NoReturn, Optional

from .archive import ASSET_PREFIX, PackageReader
from .codecs import check_codecs
from .errors import CheckpointError
from .graph import build_layers
from .limits import (
    MAX_ASSET_BYTES,
    MAX_LABEL_CHARS,
    MAX_MANIFEST_BYTES,
    MAX_STORAGE_BYTES,
    MAX_TITLE_CHARS,
    MAX_TOTAL_ASSET_BYTES,
)
from .signing import MANIFEST_MEMBER, verify_package
from .tensor import check_view

FORMAT_VERSION = 2
DEFAULT_TITLE = "{name} {version}"
STORAGE_PREFIX = "storages/"

_MANIFEST_FIELDS = frozenset(
    "format name version title base storages tensors graph blocks assets".split()
)
_STORAGE_FIELDS = frozenset({"file", "codecs", "nbytes", "sha256"})
_TENSOR_FIELDS = frozenset({"storage", "dtype", "shape", "strides", "offset"})

_DIGEST = re.compile(r"[0-9a-f]{64}")
# These are not characters, and strings with them cannot be written as UTF-8.
_SURROGATE = re.compile("[\ud800-\udfff]")
# Escaped braces, placeholders, and any other brace, which is an error.
_TITLE_TOKEN = re.compile(r"\{\{|\}\}|\{name\}|\{version\}|[{}]")


@dataclass(frozen=True)
class StorageEntry:
    """Where a storage is kept and what it decodes to."""

    file: str
    codecs: list[str]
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
    """The content of ``manifest.json`` with title and graph already processed.

    ``verified`` tells whether the manifest was signed with the caller's key.
    """

    name: str
    version: str
    title: str
    base: Optional[str]
    storages: dict[str, StorageEntry]
    tensors: dict[str, TensorEntry]
    layers: list[Any]
    assets: dict[str, str]
    verified: bool


def check_text(field: str, value: str) -> str:
    """Check that ``value`` consists of Unicode characters."""
    if _SURROGATE.search(value):
        raise CheckpointError(f"{field} contains an unpaired surrogate")
    return value


def check_label(field: str, value: Any) -> str:
    """Validate a checkpoint name or version."""
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_LABEL_CHARS:
        raise CheckpointError(f"{field} must be a string of 1 to {MAX_LABEL_CHARS} characters")
    return check_text(field, value)


def check_asset_path(path: str) -> str:
    """Validate the path of an asset as it appears in a manifest."""
    if any(char in path for char in "\\:\0") or any(
        part in ("", ".", "..") for part in path.split("/")
    ):
        raise CheckpointError(f"invalid asset path {path!r}")
    return path


def check_base_name(base: Any) -> str:
    """Validate the reference to a base package."""
    if (
        not isinstance(base, str)
        or base in ("", ".", "..")
        or any(char in base for char in "/\\:\0")
    ):
        raise CheckpointError("base must be a plain file name")
    return base


def render_title(template: Any, name: str, version: str) -> str:
    """Fill in a title template."""
    if not isinstance(template, str):
        raise CheckpointError("title must be a string")
    values = {"{{": "{", "}}": "}", "{name}": name, "{version}": version}
    parts: list[str] = []
    length = position = 0
    for token in _TITLE_TOKEN.finditer(template):
        if token[0] not in values:
            raise CheckpointError("title has a brace that is not part of a placeholder")
        parts += template[position : token.start()], values[token[0]]
        length += len(parts[-2]) + len(parts[-1])
        if length > MAX_TITLE_CHARS:
            break
        position = token.end()
    parts.append(template[position:])
    if length + len(parts[-1]) > MAX_TITLE_CHARS:
        raise CheckpointError(f"title is longer than {MAX_TITLE_CHARS} characters")
    return "".join(parts)


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _require(entry: dict[str, Any], field: str, owner: str) -> Any:
    if field not in entry:
        raise CheckpointError(f"{owner} has no field {field!r}")
    return entry[field]


def _check_fields(entry: Any, allowed: frozenset[str], owner: str) -> None:
    if not isinstance(entry, dict):
        raise CheckpointError(f"{owner} must be an object")
    if not entry.keys() <= allowed:
        raise CheckpointError(f"{owner} has an unknown field")


def _get_object(raw: dict[str, Any], field: str) -> dict[str, Any]:
    value = raw.get(field, {})
    if not isinstance(value, dict):
        raise CheckpointError(f"{field} must be an object")
    return value


def _parse_storage(storage_id: str, entry: Any) -> StorageEntry:
    owner = f"storage {storage_id!r}"
    _check_fields(entry, _STORAGE_FIELDS, owner)
    file, codecs, nbytes, sha256 = (
        _require(entry, field, owner) for field in ("file", "codecs", "nbytes", "sha256")
    )
    if not isinstance(file, str) or not file.startswith(STORAGE_PREFIX) or file == STORAGE_PREFIX:
        raise CheckpointError(f"{owner}: file must be under {STORAGE_PREFIX}")
    try:
        check_codecs(codecs)
    except CheckpointError as exc:
        raise CheckpointError(f"{owner}: {exc}") from exc
    if type(nbytes) is not int or not 0 <= nbytes <= MAX_STORAGE_BYTES:
        raise CheckpointError(f"{owner}: invalid nbytes")
    if not _is_digest(sha256):
        raise CheckpointError(f"{owner}: sha256 must be 64 lowercase hex digits")
    return StorageEntry(file, codecs, nbytes, sha256)


def _parse_tensor(name: str, entry: Any, storages: dict[str, StorageEntry]) -> TensorEntry:
    owner = f"tensor {name!r}"
    _check_fields(entry, _TENSOR_FIELDS, owner)
    storage, dtype, shape = (
        _require(entry, field, owner) for field in ("storage", "dtype", "shape")
    )
    if not isinstance(storage, str) or storage not in storages:
        raise CheckpointError(f"{owner} refers to an unknown storage")
    strides = entry.get("strides")
    if strides is None and "strides" in entry:
        raise CheckpointError(f"{owner}: strides must be a list")
    offset = entry.get("offset", 0)
    # The decoded storage is later required to have exactly ``nbytes`` bytes.
    try:
        check_view(storages[storage].nbytes, dtype, shape, strides, offset)
    except CheckpointError as exc:
        raise CheckpointError(f"{owner}: {exc}") from exc
    return TensorEntry(storage, dtype, shape, strides, offset)


def _reject_constant(constant: str) -> NoReturn:
    raise CheckpointError(f"manifest is not valid JSON: {constant}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise CheckpointError("manifest has an object with a repeated key")
    return result


def _parse_json(payload: bytes) -> dict[str, Any]:
    try:
        raw = json.loads(
            payload.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
        check_text("manifest", json.dumps(raw, ensure_ascii=False))
    except CheckpointError:
        raise
    except (ValueError, RecursionError) as exc:
        # ValueError covers bad UTF-8, bad syntax and integers that are too long.
        raise CheckpointError(f"manifest is not valid JSON: {exc}") from exc
    _check_fields(raw, _MANIFEST_FIELDS, "manifest")
    return raw


def _check_asset_tree(paths: Iterable[str]) -> None:
    """Check that no asset path is a directory of another one."""
    # NUL does not occur in paths and sorts first, so with it as the separator
    # a path is directly followed by the paths below it.
    ordered = sorted(path.replace("/", "\0") for path in paths)
    for path, following in zip(ordered, ordered[1:]):
        if following.startswith(path + "\0"):
            raise CheckpointError("an asset path is a directory of another one")


def _parse_assets(raw: dict[str, Any], reader: PackageReader) -> dict[str, str]:
    """Validate the asset list and compare it with the members of the package."""
    assets = _get_object(raw, "assets")
    for path, digest in assets.items():
        check_asset_path(path)
        if not _is_digest(digest):
            raise CheckpointError(f"asset {path!r}: digest must be 64 lowercase hex digits")
        reader.check(ASSET_PREFIX + path, MAX_ASSET_BYTES)
    # All listed assets exist, and member names are unique.
    if reader.asset_count != len(assets):
        raise CheckpointError("package has an asset that is not listed in the manifest")
    _check_asset_tree(assets)
    return assets


def read_assets(reader: PackageReader, manifest: Manifest) -> Iterator[tuple[str, bytes]]:
    """Yield the path and content of every asset, checking sizes and digests."""
    total = 0
    for name, digest in sorted(manifest.assets.items()):
        data = reader.read(ASSET_PREFIX + name, MAX_ASSET_BYTES)
        total += len(data)
        if total > MAX_TOTAL_ASSET_BYTES:
            raise CheckpointError(f"assets are larger than {MAX_TOTAL_ASSET_BYTES} bytes")
        if hashlib.sha256(data).hexdigest() != digest:
            raise CheckpointError(f"digest of asset {name!r} does not match")
        yield name, data


def read_manifest(reader: PackageReader, key: Optional[bytes]) -> Manifest:
    """Read and validate the manifest of an open package.

    With ``key`` the package must be signed with it. The signature is checked
    on the same bytes that are parsed, before they are parsed.
    """
    payload = reader.read(MANIFEST_MEMBER, MAX_MANIFEST_BYTES)
    verified = verify_package(reader, payload, key)
    raw = _parse_json(payload)

    version_number = _require(raw, "format", "manifest")
    if type(version_number) is not int or version_number != FORMAT_VERSION:
        raise CheckpointError("unsupported format")
    name = check_label("name", _require(raw, "name", "manifest"))
    version = check_label("version", _require(raw, "version", "manifest"))

    storages = {
        storage_id: _parse_storage(storage_id, entry)
        for storage_id, entry in _get_object(raw, "storages").items()
    }
    for entry in storages.values():
        reader.check(entry.file, MAX_STORAGE_BYTES)

    return Manifest(
        name=name,
        version=version,
        title=render_title(raw.get("title", DEFAULT_TITLE), name, version),
        base=check_base_name(raw["base"]) if "base" in raw else None,
        storages=storages,
        tensors={
            tensor: _parse_tensor(tensor, entry, storages)
            for tensor, entry in _get_object(raw, "tensors").items()
        },
        layers=build_layers(raw.get("graph", []), raw.get("blocks", {})),
        assets=_parse_assets(raw, reader),
        verified=verified,
    )
