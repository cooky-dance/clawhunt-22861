"""Extraction of the asset files in a package."""

from __future__ import annotations

import os
import stat
from typing import Optional, Union

from .archive import PackageReader, is_package
from .errors import CheckpointError
from .fileio import DirectoryUpdate
from .loader import LoadState, load_tensors
from .manifest import read_assets, read_manifest

# Common file system limits, in bytes.
_MAX_COMPONENT_BYTES = 255
_MAX_PATH_BYTES = 4095


def _check_target(root: str, name: str) -> str:
    """Return the target file of asset ``name`` below ``root``.

    Raises CheckpointError if it cannot be written, or not without following
    a symbolic link below ``root``.
    """
    parts = name.split("/")
    target = os.path.join(root, *parts)
    try:
        if (
            any(len(os.fsencode(part)) > _MAX_COMPONENT_BYTES for part in parts)
            or len(os.fsencode(target)) > _MAX_PATH_BYTES
        ):
            raise CheckpointError(f"asset path {name!r} is too long")
        for count in range(1, len(parts) + 1):
            mode = os.lstat(os.path.join(root, *parts[:count])).st_mode
            expected = stat.S_ISREG(mode) if count == len(parts) else stat.S_ISDIR(mode)
            if not expected:
                raise CheckpointError(f"asset {name!r} conflicts with an existing file")
    except FileNotFoundError:
        pass  # Nothing exists from here on.
    except (OSError, UnicodeEncodeError) as exc:
        raise CheckpointError(f"asset {name!r} cannot be written: {exc}") from exc
    return target


def _read_verified_assets(
    path: Union[str, os.PathLike], key: Optional[bytes]
) -> dict[str, bytes]:
    """Return all assets of the package at ``path`` if every part of it is acceptable."""
    path = os.fsdecode(path)
    with open(path, "rb") as stream:
        if not is_package(stream):
            raise CheckpointError("only format 2 packages contain assets")
        reader = PackageReader(stream)
        manifest = read_manifest(reader, key)
        load_tensors(reader, manifest, os.path.dirname(path), LoadState(key))
        return dict(read_assets(reader, manifest))


def export_assets(
    path: Union[str, os.PathLike],
    dest: Union[str, os.PathLike],
    *,
    key: Optional[bytes] = None,
) -> list[str]:
    """Write the assets of the package at ``path`` below the directory ``dest``.

    The directory is created if necessary. Returns the sorted asset paths.
    Raises CheckpointError if any part of the package or its bases is not
    acceptable. If this raises, the directory is as it was before.
    """
    assets = _read_verified_assets(path, key)
    root = os.path.abspath(os.fsdecode(dest))
    with DirectoryUpdate(root) as update:
        targets = {name: _check_target(root, name) for name in assets}
        for name, data in assets.items():
            # One level at a time: os.makedirs is recursive, and paths can be deep.
            directory = root
            for part in name.split("/")[:-1]:
                directory = os.path.join(directory, part)
                update.make_directory(directory)
            update.write(targets[name], data)
    return list(assets)
