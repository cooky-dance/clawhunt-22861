"""Extraction of the asset files in a package."""

from __future__ import annotations

import os
import secrets
import stat
import threading
from contextlib import contextmanager
from typing import Callable, Iterator, Optional, Union

try:
    import fcntl
except ImportError:  # not available outside POSIX
    fcntl = None

from .errors import CheckpointError
from .loader import Load, run_load

_PROCESS_LOCK = threading.Lock()


@contextmanager
def _locked(root: str) -> Iterator[None]:
    """Keep other exports out of ``root``, also those into directories around it.

    The destination is locked exclusively and every directory above it shared,
    always from the top down. Locks on directories create no files.
    """
    if fcntl is None:
        with _PROCESS_LOCK:
            yield
        return
    chain = [root]
    while os.path.dirname(chain[-1]) != chain[-1]:
        chain.append(os.path.dirname(chain[-1]))
    descriptors: list[int] = []
    try:
        for directory in reversed(chain):
            try:
                descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            except PermissionError:
                if directory == root:
                    raise
                continue
            descriptors.append(descriptor)
            fcntl.flock(descriptor, fcntl.LOCK_EX if directory == root else fcntl.LOCK_SH)
        # A failed export may have removed the destination while we waited.
        if not os.path.samestat(os.fstat(descriptors[-1]), os.stat(root)):
            raise FileNotFoundError(f"{root!r} was replaced")
        yield
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def _temporary_name(directory: str) -> str:
    return os.path.join(directory, f".tf-{secrets.token_hex(12)}.tmp")


def _make_directory(path: str, created: list[str]) -> None:
    """Create one directory unless it exists. Links are not accepted."""
    try:
        os.mkdir(path)
        created.append(path)
    except FileExistsError:
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            raise NotADirectoryError(f"{path!r} is not a directory") from None


def _make_destination(root: str, created: list[str]) -> None:
    """Create the destination and its parents, recording what was created."""
    missing = []
    while not os.path.lexists(root):
        missing.append(root)
        root = os.path.dirname(root)
    for directory in reversed(missing):
        try:
            os.mkdir(directory)
            created.append(directory)
        except FileExistsError:
            pass


@contextmanager
def _destination(root: str, created: list[str]) -> Iterator[None]:
    """Create the destination if necessary and lock it."""
    for attempt in range(1000):
        try:
            _make_destination(root, created)
            lock = _locked(os.path.realpath(root))
            lock.__enter__()
            break
        except FileNotFoundError:
            # Removed by the rollback of another export: create it again.
            if attempt == 999:
                raise
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def _stage(target: str, data: bytes, staged: list[str]) -> str:
    """Write ``data`` next to ``target`` and return the name of that file."""
    try:
        info = os.lstat(target)
    except FileNotFoundError:
        info = None
    if info is not None and stat.S_ISDIR(info.st_mode):
        raise IsADirectoryError(f"{target!r} is a directory")
    temporary = _temporary_name(os.path.dirname(target))
    with open(temporary, "xb") as stream:
        staged.append(temporary)
        stream.write(data)
    if info is not None and stat.S_ISREG(info.st_mode):
        os.chmod(temporary, stat.S_IMODE(info.st_mode))
    return temporary


def _replace(temporary: str, target: str, replaced: list[tuple[str, Optional[str]]]) -> None:
    """Move a staged file into place, keeping what was there before."""
    if not os.path.lexists(target):
        os.replace(temporary, target)
        replaced.append((target, None))
        return
    backup = _temporary_name(os.path.dirname(target))
    try:
        # A second name for the old file, so that the target never vanishes.
        os.link(target, backup, follow_symlinks=False)
        linked = True
    except (OSError, NotImplementedError):
        os.rename(target, backup)
        linked = False
    try:
        os.replace(temporary, target)
    except BaseException:
        if linked:
            _attempt(os.remove, backup)
        else:
            _attempt(os.replace, backup, target)
        raise
    replaced.append((target, backup))


def _attempt(action: Callable[..., object], *args: str) -> None:
    try:
        action(*args)
    except OSError:
        pass


def _write_all(root: str, assets: dict[str, bytes]) -> None:
    """Write all assets below ``root``, or change nothing."""
    created: list[str] = []
    staged: list[str] = []
    replaced: list[tuple[str, Optional[str]]] = []
    try:
        with _destination(root, created):
            try:
                moves = []
                for name in sorted(assets):
                    *parts, leaf = name.split("/")
                    directory = root
                    for part in parts:
                        directory = os.path.join(directory, part)
                        _make_directory(directory, created)
                    target = os.path.join(directory, leaf)
                    moves.append((_stage(target, assets[name], staged), target))
                for temporary, target in moves:
                    _replace(temporary, target, replaced)
            except BaseException:
                for target, backup in reversed(replaced):
                    if backup is None:
                        _attempt(os.remove, target)
                    else:
                        _attempt(os.replace, backup, target)
                for temporary in staged:
                    _attempt(os.remove, temporary)
                for directory in reversed(created):
                    _attempt(os.rmdir, directory)
                created.clear()
                raise
            for _, backup in replaced:
                if backup is not None:
                    _attempt(os.remove, backup)
    except BaseException:
        for directory in reversed(created):
            _attempt(os.rmdir, directory)
        raise


def export_assets(
    path: Union[str, os.PathLike],
    dest: Union[str, os.PathLike],
    *,
    key: Optional[bytes] = None,
) -> list[str]:
    """Write the assets of the package at ``path`` below the directory ``dest``.

    The directory is created if necessary. Returns the sorted asset paths.
    """
    path = os.fsdecode(path)
    load = Load(key, None)
    assets = load.assets = {}
    try:
        # The whole checkpoint is validated before anything is written.
        if run_load(load, load.open(path), path).format != 2:
            raise CheckpointError("only format 2 packages contain assets")
    finally:
        load.close()
    try:
        _write_all(os.path.abspath(os.fsdecode(dest)), assets)
    except UnicodeError as exc:
        raise OSError("an asset name cannot be used on this file system") from exc
    return sorted(assets)
