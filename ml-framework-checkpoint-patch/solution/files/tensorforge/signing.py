"""Manifest signatures (HMAC-SHA256)."""

from __future__ import annotations

import hashlib
import hmac
import re
from typing import Optional

from .archive import PackageReader
from .errors import CheckpointError

MANIFEST_MEMBER = "manifest.json"
SIGNATURE_MEMBER = "manifest.sig"

_PREFIX = b"hmac-sha256:"
_SIGNATURE = re.compile(_PREFIX + rb"([0-9a-f]{64})\n?")
_MAX_SIGNATURE_BYTES = 256


def sign(manifest: bytes, key: bytes) -> bytes:
    """Return the content of ``manifest.sig`` for the given manifest bytes."""
    digest = hmac.new(key, manifest, hashlib.sha256).hexdigest()
    return _PREFIX + digest.encode("ascii") + b"\n"


def verify(manifest: bytes, signature: bytes, key: bytes) -> bool:
    """Check the content of ``manifest.sig`` against the manifest bytes."""
    match = _SIGNATURE.fullmatch(signature)
    if match is None:
        return False
    expected = hmac.new(key, manifest, hashlib.sha256).hexdigest().encode("ascii")
    return hmac.compare_digest(expected, match[1])


def verify_package(reader: PackageReader, manifest: bytes, key: Optional[bytes]) -> bool:
    """Verify the signature of an open package whose manifest bytes are ``manifest``.

    Returns False without a key, which means that the signature is ignored.
    With a key, raises CheckpointError unless the package is signed with it.
    """
    if key is None:
        return False
    if not reader.has(SIGNATURE_MEMBER):
        raise CheckpointError("package is not signed")
    if not verify(manifest, reader.read(SIGNATURE_MEMBER, _MAX_SIGNATURE_BYTES), key):
        raise CheckpointError("package signature does not match")
    return True
