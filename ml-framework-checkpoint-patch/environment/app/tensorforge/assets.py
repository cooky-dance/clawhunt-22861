"""Extraction of the asset files in a package."""

from __future__ import annotations

import os
import zipfile
from typing import Optional, Union

from .archive import PackageReader
from .errors import CheckpointError
from .limits import MAX_ASSET_BYTES
from .manifest import ASSET_PREFIX, read_manifest
from .signing import verify_package


def export_assets(
    path: Union[str, os.PathLike],
    dest: Union[str, os.PathLike],
    *,
    key: Optional[bytes] = None,
) -> list[str]:
    """Write the assets of the package at ``path`` below the directory ``dest``.

    The directory is created if necessary. Returns the sorted asset paths.
    """
    if not zipfile.is_zipfile(path):
        raise CheckpointError("only format 2 packages contain assets")
    root = os.path.abspath(dest)
    with PackageReader(path, key) as reader:
        verify_package(reader)
        names = sorted(read_manifest(reader).assets)
        os.makedirs(root, exist_ok=True)
        for name in names:
            target = os.path.abspath(os.path.join(root, name))
            if not target.startswith(root):
                raise CheckpointError(f"asset {name!r} is outside the destination")
            data = reader.read(ASSET_PREFIX + name, MAX_ASSET_BYTES)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as stream:
                stream.write(data)
    return names
