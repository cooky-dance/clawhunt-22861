"""Opening and replacing files in directories that others use as well."""

from __future__ import annotations

import errno
import os
import secrets
import stat
from contextlib import contextmanager, suppress
from typing import BinaryIO, Iterator, Optional

try:
    import fcntl
except ImportError:  # Not a POSIX system.
    fcntl = None

_OPEN_FLAGS = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_LOCK_ATTEMPTS = 100


def open_regular(path: str) -> BinaryIO:
    """Open a regular file for reading; raises OSError if it is a link or anything else."""
    stream = open(path, "rb", opener=lambda name, flags: os.open(name, flags | _OPEN_FLAGS))
    if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
        stream.close()
        raise OSError(errno.EINVAL, "not a regular file", path)
    return stream


def _temporary_name(path: str) -> str:
    return os.path.join(os.path.dirname(path), f".tensorforge-{secrets.token_hex(8)}.tmp")


def _remove(path: str) -> None:
    with suppress(OSError):
        os.unlink(path)


@contextmanager
def replacing(path: str) -> Iterator[BinaryIO]:
    """Open a temporary file that becomes ``path`` if the block succeeds.

    An existing file or link of that name is replaced, never written through,
    and a partially written file is never visible under that name.
    """
    temporary = _temporary_name(path)
    # Mode "x" fails if the name exists, even as a dangling symbolic link.
    stream = open(temporary, "x+b")
    try:
        with stream:
            yield stream
        os.replace(temporary, path)
    except BaseException:
        _remove(temporary)
        raise


def replace_file(path: str, data: bytes) -> None:
    """Make ``path`` a new regular file that contains ``data``."""
    with replacing(path) as stream:
        stream.write(data)


class DirectoryUpdate:
    """Context manager that writes several files below ``root``, or none of them.

    The files appear when the block ends. If it raises, or a file cannot be put
    in place, everything is undone, including the creation of ``root``. Updates
    of the same directory wait for each other, also across processes.
    """

    def __init__(self, root: str) -> None:
        self._root = root
        self._lock: Optional[int] = None
        self._directories: list[str] = []
        self._staged: list[tuple[str, str]] = []
        # Replaced paths with the name the previous file is kept under, if any.
        self._replaced: list[tuple[str, Optional[str]]] = []

    def __enter__(self) -> "DirectoryUpdate":
        try:
            for _ in range(_LOCK_ATTEMPTS):
                # Another update can remove the directory again if it fails.
                with suppress(FileNotFoundError):
                    self._make_root()
                    if self._acquire_lock():
                        return self
            raise OSError(errno.EBUSY, "directory keeps disappearing", self._root)
        except BaseException:
            self._undo()
            raise

    def __exit__(self, exc_type: Optional[type], *exc_info: object) -> None:
        if exc_type is not None:
            self._undo()
            return
        try:
            self._commit()
        except BaseException:
            self._undo()
            raise
        self._release_lock()

    def _make_root(self) -> None:
        missing = [self._root]
        while not os.path.lexists(missing[-1]):
            missing.append(os.path.dirname(missing[-1]))
        for path in reversed(missing):
            self.make_directory(path)

    def _acquire_lock(self) -> bool:
        """Lock the root directory; returns False if it has been removed meanwhile."""
        if fcntl is None:
            return True
        self._lock = os.open(self._root, os.O_RDONLY)
        with suppress(OSError):  # Not every file system has locks.
            fcntl.flock(self._lock, fcntl.LOCK_EX)
        with suppress(FileNotFoundError):
            if os.path.samestat(os.fstat(self._lock), os.stat(self._root)):
                return True
        self._release_lock()
        return False

    def _release_lock(self) -> None:
        if self._lock is not None:
            # Closing is not enough if the process has been forked meanwhile.
            with suppress(OSError):
                fcntl.flock(self._lock, fcntl.LOCK_UN)
            os.close(self._lock)
            self._lock = None

    def make_directory(self, path: str) -> None:
        """Create the directory ``path`` unless it exists."""
        try:
            os.mkdir(path)
        except FileExistsError:
            # If it has been removed meanwhile, this raises FileNotFoundError.
            if not stat.S_ISDIR(os.stat(path).st_mode):
                raise
        else:
            self._directories.append(path)

    def write(self, path: str, data: bytes) -> None:
        """Stage ``data`` as the new content of the file ``path``."""
        temporary = _temporary_name(path)
        self._staged.append((temporary, path))
        with open(temporary, "xb") as stream:
            stream.write(data)

    @staticmethod
    def _keep(path: str) -> Optional[str]:
        """Give the file ``path`` a second name; returns None if there is no such file."""
        kept = _temporary_name(path)
        try:
            os.link(path, kept)
        except FileNotFoundError:
            return None
        except OSError:
            # No hard links here, so ``path`` is missing for a moment.
            os.rename(path, kept)
        return kept

    def _commit(self) -> None:
        for temporary, path in self._staged:
            self._replaced.append((path, self._keep(path)))
            os.replace(temporary, path)
        for _, kept in self._replaced:
            if kept is not None:
                _remove(kept)

    def _undo(self) -> None:
        for path, kept in reversed(self._replaced):
            if kept is None:
                _remove(path)
                continue
            with suppress(OSError):
                os.replace(kept, path)
                # If both are still the same file, that did nothing.
                _remove(kept)
        for temporary, _ in self._staged:
            _remove(temporary)
        for path in reversed(self._directories):
            with suppress(OSError):
                os.rmdir(path)
        self._release_lock()
