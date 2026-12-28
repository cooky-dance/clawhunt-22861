"""Manifest signatures (HMAC-SHA256)."""

from __future__ import annotations

import hashlib
import hmac

from .archive import PackageReader
from .errors import CheckpointError

MANIFEST_MEMBER = "manifest.json"
SIGNATURE_MEMBER = "manifest.sig"

_PREFIX = b"hmac-sha256:"
_MAX_SIGNATURE_BYTES = 256


def sign(manifest: bytes, key: bytes) -> bytes:
    """Return the content of ``manifest.sig`` for the given manifest bytes."""
    digest = hmac.new(key, manifest, hashlib.sha256).hexdigest()
    return _PREFIX + digest.encode("ascii") + b"\n"


def verify(manifest: bytes, signature: bytes, key: bytes) -> bool:
    """Check the content of ``manifest.sig`` against the manifest bytes."""
    if not signature.endswith(b"\n"):
        signature += b"\n"
    return hmac.compare_digest(sign(manifest, key), signature)


def verify_package(reader: PackageReader, manifest: bytes, key: bytes) -> None:
    """Require that ``manifest``, read from ``reader``, is signed with ``key``."""
    if not reader.has(SIGNATURE_MEMBER):
        raise CheckpointError("package is not signed")
    if not verify(manifest, reader.read(SIGNATURE_MEMBER, _MAX_SIGNATURE_BYTES), key):
        raise CheckpointError("package signature does not match")
