"""Manifest signatures (HMAC-SHA256)."""

from __future__ import annotations

import hashlib
import hmac

from .archive import PackageReader
from .errors import CheckpointError
from .limits import MAX_MANIFEST_BYTES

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
    if not signature.startswith(_PREFIX):
        return False
    given = signature[len(_PREFIX) :].removesuffix(b"\n")
    expected = hmac.new(key, manifest, hashlib.sha256).hexdigest().encode("ascii")
    return hmac.compare_digest(expected[: len(given)], given)


def verify_package(reader: PackageReader) -> bool:
    """Verify the signature of an open package with the key of its reader.

    Returns True if the package is signed with the key and False if there is
    nothing to verify. Raises CheckpointError if the signature does not match.
    """
    if reader.key is None or not reader.has(SIGNATURE_MEMBER):
        return False
    signature = reader.read(SIGNATURE_MEMBER, _MAX_SIGNATURE_BYTES)
    for info in reader.members():
        if info.filename == MANIFEST_MEMBER:
            if not verify(reader.read(info, MAX_MANIFEST_BYTES), signature, reader.key):
                raise CheckpointError("package signature does not match")
            return True
    raise CheckpointError(f"package has no {MANIFEST_MEMBER}")
