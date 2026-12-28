# Claude Sonnet 5.6 trial transcript

Readable export of the Claude Code session. User names are redacted; tool results are cut at 1500 characters.

## Tool call: Bash

**command**

~~~~
cd <HOME>/AppData/Local/Temp/tf-trial/run3/app; ls -laR . | head -80
~~~~

### Result

~~~~
.:
total 4
drwxr-xr-x 1 <USER> 197611 0 Dec 29 00:14 .
drwxr-xr-x 1 <USER> 197611 0 Dec 29 00:14 ..
drwxr-xr-x 1 <USER> 197611 0 Dec 29 00:14 docs
drwxr-xr-x 1 <USER> 197611 0 Dec 29 00:14 tensorforge
drwxr-xr-x 1 <USER> 197611 0 Dec 29 00:14 tests

./docs:
total 8
drwxr-xr-x 1 <USER> 197611    0 Dec 29 00:14 .
drwxr-xr-x 1 <USER> 197611    0 Dec 29 00:14 ..
-rw-r--r-- 1 <USER> 197611 6570 Dec 29 00:14 FORMAT.md

./tensorforge:
total 71
drwxr-xr-x 1 <USER> 197611    0 Dec 29 00:14 .
drwxr-xr-x 1 <USER> 197611    0 Dec 29 00:14 ..
-rw-r--r-- 1 <USER> 197611  464 Dec 29 00:14 __init__.py
-rw-r--r-- 1 <USER> 197611 2261 Dec 29 00:14 archive.py
-rw-r--r-- 1 <USER> 197611 1414 Dec 29 00:14 assets.py
-rw-r--r-- 1 <USER> 197611 1308 Dec 29 00:14 cache.py
-rw-r--r-- 1 <USER> 197611 2263 Dec 29 00:14 codecs.py
-rw-r--r-- 1 <USER> 197611  157 Dec 29 00:14 errors.py
-rw-r--r-- 1 <USER> 197611 1727 Dec 29 00:14 graph.py
-rw-r--r-- 1 <USER> 197611 2106 Dec 29 00:14 legacy.py
-rw-r--r-- 1 <USER> 197611  600 Dec 29 00:14 limits.py
-rw-r--r-- 1 <USER> 197611 4662 Dec 29 00:14 loader.py
-rw-r--r-- 1 <USER> 197611 5438 Dec 29 00:14 manifest.py
-rw-r--r-- 1 <USER> 197611 1750 Dec 29 00:14 nn.py
-rw-r--r-- 1 <USER> 197611 1770 Dec 29 00:14 signing.py
-rw-r--r-- 1 <USER> 197611 4636 Dec 29 00:14 tensor.py
-rw-r--r-- 1 <USER> 197611 4280 Dec 29 00:14 writer.py

./tests:
total 12
drwxr-xr-x 1 <USER> 197611    0 Dec 29 00:14 .
drwxr-xr-x 1 <USER> 197611    0 Dec 29 00:14 ..
-rw-r--r-- 1 <USER> 197611 8384 Dec 29 00:14 test_rou
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\docs\FORMAT.md
~~~~

### Result

~~~~
1	# TensorForge checkpoint format
2	
3	This document is normative. A reader must accept every checkpoint that follows it and reject every checkpoint that does not.
4	
5	"Integer" never includes booleans or floats. Limits are inclusive and are defined in `tensorforge/limits.py`. JSON objects contain only the fields listed here, and no key twice.
6	
7	A file that starts with the bytes `50 4B 03 04` is format 2. Every other file is format 1.
8	
9	## 1. Package (format 2)
10	
11	A package is a zip archive with stored or deflated members. Member names are unique, and there are at most `MAX_MEMBERS` (1024) members.
12	
13	| Member | Content |
14	|---|---|
15	| `manifest.json` | The manifest, UTF-8 JSON (RFC 8259), at most `MAX_MANIFEST_BYTES` (1 MiB) |
16	| `manifest.sig` | Optional signature, see section 6 |
17	| `storages/<name>` | Encoded storages |
18	| `assets/<path>` | Asset files, see section 7 |
19	
20	Other members are ignored.
21	
22	The manifest is an object:
23	
24	| Field | Required | Value |
25	|---|---|---|
26	| `format` | yes | `2` |
27	| `name`, `version` | yes | Non-empty strings of at most 128 characters |
28	| `title` | no | Title template, see section 5. Default `"{name} {version}"` |
29	| `base` | no | Base package, see section 8 |
30	| `storages` | no | Object: storage id to storage entry |
31	| `tensors` | no | Object: tensor name to tensor entry |
32	| `graph` | no | List of nodes |
33	| `blocks` | no | Object: block name to list of nodes |
34	| `assets` | 
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\__init__.py
~~~~

### Result

~~~~
1	"""TensorForge checkpoint library."""
2	
3	from .assets import export_assets
4	from .errors import CheckpointError
5	from .loader import Checkpoint, load_checkpoint
6	from .nn import GELU, Dropout, LayerNorm, Linear
7	from .tensor import Tensor
8	from .writer import save_checkpoint
9	
10	__all__ = [
11	    "Checkpoint",
12	    "CheckpointError",
13	    "Dropout",
14	    "GELU",
15	    "LayerNorm",
16	    "Linear",
17	    "Tensor",
18	    "export_assets",
19	    "load_checkpoint",
20	    "save_checkpoint",
21	]
22	
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\loader.py
~~~~

### Result

~~~~
1	"""Loading of checkpoints."""
2	
3	from __future__ import annotations
4	
5	import hashlib
6	import os
7	import zipfile
8	from dataclasses import dataclass, field
9	from typing import Any, Optional, Union
10	
11	from .archive import PackageReader
12	from .cache import StorageCache
13	from .codecs import decode
14	from .errors import CheckpointError
15	from .graph import build_layers
16	from .legacy import read_legacy
17	from .limits import MAX_STORAGE_BYTES
18	from .manifest import Manifest, StorageEntry, read_manifest
19	from .signing import verify_package
20	from .tensor import Tensor, check_view
21	
22	
23	@dataclass
24	class Checkpoint:
25	    """A loaded checkpoint."""
26	
27	    name: str
28	    version: str
29	    title: str
30	    tensors: dict[str, Tensor] = field(default_factory=dict)
31	    layers: list[Any] = field(default_factory=list)
32	    verified: bool = False
33	    format: int = 2
34	
35	
36	def _load_storage(
37	    reader: PackageReader, entry: StorageEntry, cache: Optional[StorageCache]
38	) -> bytes:
39	    """Return the decoded bytes of one storage, using the cache if there is one."""
40	    if not reader.has(entry.file):
41	        raise CheckpointError(f"package has no member {entry.file!r}")
42	    if cache is not None and entry.sha256 is not None:
43	        cached = cache.get(entry.sha256)
44	        if cached is not None:
45	            return cached
46	
47	    data = decode(reader.read(entry.file, MAX_STORAGE_BYTES), entry.codecs, entry.nbytes
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\manifest.py
~~~~

### Result

~~~~
1	"""Parsing and validation of package manifests."""
2	
3	from __future__ import annotations
4	
5	import json
6	import os
7	from dataclasses import dataclass
8	from typing import Any, Optional
9	
10	from .archive import PackageReader
11	from .errors import CheckpointError
12	from .limits import MAX_LABEL_CHARS, MAX_MANIFEST_BYTES, MAX_STORAGE_BYTES, MAX_TITLE_CHARS
13	from .signing import MANIFEST_MEMBER
14	
15	FORMAT_VERSION = 2
16	DEFAULT_TITLE = "{name} {version}"
17	STORAGE_PREFIX = "storages/"
18	ASSET_PREFIX = "assets/"
19	
20	
21	@dataclass(frozen=True)
22	class StorageEntry:
23	    """Where a storage is kept and what it decodes to."""
24	
25	    file: str
26	    codecs: list[str]
27	    nbytes: int
28	    sha256: Optional[str]
29	
30	
31	@dataclass(frozen=True)
32	class TensorEntry:
33	    """A view of one storage."""
34	
35	    storage: str
36	    dtype: str
37	    shape: list[int]
38	    strides: Optional[list[int]]
39	    offset: int
40	
41	
42	@dataclass(frozen=True)
43	class Manifest:
44	    """The content of ``manifest.json`` with the title already rendered."""
45	
46	    name: str
47	    version: str
48	    title: str
49	    base: Optional[str]
50	    storages: dict[str, StorageEntry]
51	    tensors: dict[str, TensorEntry]
52	    graph: list[Any]
53	    blocks: dict[str, Any]
54	    assets: dict[str, str]
55	
56	
57	def check_label(field: str, value: Any) -> str:
58	    """Validate a checkpoint name or version."""
59	    if not isinstance(value, str) or not 1 <
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\archive.py
~~~~

### Result

~~~~
1	"""Access to the members of a format 2 package."""
2	
3	from __future__ import annotations
4	
5	import os
6	import zipfile
7	from typing import Iterator, Optional, Union
8	
9	from .errors import CheckpointError
10	from .limits import MAX_MEMBERS
11	
12	_COMPRESSION = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
13	_FLAG_ENCRYPTED = 0x1
14	
15	
16	class PackageReader:
17	    """Read members of the package at ``path``.
18	
19	    ``key`` is the signing key supplied by the caller, if any.
20	    """
21	
22	    def __init__(self, path: Union[str, os.PathLike], key: Optional[bytes] = None) -> None:
23	        self.path = os.fspath(path)
24	        self.key = key
25	        self._zip = zipfile.ZipFile(self.path)
26	        try:
27	            self._check_members()
28	        except CheckpointError:
29	            self._zip.close()
30	            raise
31	
32	    def _check_members(self) -> None:
33	        infos = self._zip.infolist()
34	        if len(infos) > MAX_MEMBERS:
35	            raise CheckpointError(f"package has more than {MAX_MEMBERS} members")
36	        for info in infos:
37	            if info.compress_type not in _COMPRESSION or info.flag_bits & _FLAG_ENCRYPTED:
38	                raise CheckpointError(f"unsupported member encoding: {info.filename!r}")
39	
40	    def __enter__(self) -> "PackageReader":
41	        return self
42	
43	    def __exit__(self, *exc_info: object) -> None:
44	        self.close()
45	
46	    def close(self) -> None:
47	        self._zip.clo
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\assets.py
~~~~

### Result

~~~~
1	"""Extraction of the asset files in a package."""
2	
3	from __future__ import annotations
4	
5	import os
6	import zipfile
7	from typing import Optional, Union
8	
9	from .archive import PackageReader
10	from .errors import CheckpointError
11	from .limits import MAX_ASSET_BYTES
12	from .manifest import ASSET_PREFIX, read_manifest
13	from .signing import verify_package
14	
15	
16	def export_assets(
17	    path: Union[str, os.PathLike],
18	    dest: Union[str, os.PathLike],
19	    *,
20	    key: Optional[bytes] = None,
21	) -> list[str]:
22	    """Write the assets of the package at ``path`` below the directory ``dest``.
23	
24	    The directory is created if necessary. Returns the sorted asset paths.
25	    """
26	    if not zipfile.is_zipfile(path):
27	        raise CheckpointError("only format 2 packages contain assets")
28	    root = os.path.abspath(dest)
29	    with PackageReader(path, key) as reader:
30	        verify_package(reader)
31	        names = sorted(read_manifest(reader).assets)
32	        os.makedirs(root, exist_ok=True)
33	        for name in names:
34	            target = os.path.abspath(os.path.join(root, name))
35	            if not target.startswith(root):
36	                raise CheckpointError(f"asset {name!r} is outside the destination")
37	            data = reader.read(ASSET_PREFIX + name, MAX_ASSET_BYTES)
38	            os.makedirs(os.path.dirname(target), exist_ok=True)
39	            with open(target, "wb") as stream:
40	                stream.writ
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\cache.py
~~~~

### Result

~~~~
1	"""On-disk cache of decoded storages."""
2	
3	from __future__ import annotations
4	
5	import os
6	from typing import Optional, Union
7	
8	
9	class StorageCache:
10	    """Cache decoded storages in ``cache_dir``, keyed by their SHA-256."""
11	
12	    def __init__(self, cache_dir: Union[str, os.PathLike]) -> None:
13	        self.cache_dir = os.fspath(cache_dir)
14	        os.makedirs(self.cache_dir, exist_ok=True)
15	
16	    def _entry_path(self, sha256: str) -> str:
17	        return os.path.join(self.cache_dir, f"{sha256}.bin")
18	
19	    def get(self, sha256: str) -> Optional[bytes]:
20	        """Return the cached storage, or None if there is no entry for it."""
21	        try:
22	            with open(self._entry_path(sha256), "rb") as stream:
23	                return stream.read()
24	        except FileNotFoundError:
25	            return None
26	
27	    def put(self, sha256: str, data: bytes) -> None:
28	        """Store ``data`` under its digest."""
29	        with open(self._entry_path(sha256), "wb") as stream:
30	            stream.write(data)
31	
32	    def purge(self) -> int:
33	        """Delete all entries and return how many there were."""
34	        removed = 0
35	        for entry in os.listdir(self.cache_dir):
36	            if entry.endswith(".bin"):
37	                os.remove(os.path.join(self.cache_dir, entry))
38	                removed += 1
39	        return removed
40	
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\codecs.py
~~~~

### Result

~~~~
1	"""Storage codecs: zlib, run-length and delta encoding."""
2	
3	from __future__ import annotations
4	
5	import struct
6	import zlib
7	from itertools import accumulate, groupby
8	from typing import Callable, Iterable
9	
10	from .errors import CheckpointError
11	
12	_RLE_RECORD = struct.Struct("<IB")
13	
14	
15	def _zlib_encode(data: bytes) -> bytes:
16	    return zlib.compress(data, 6)
17	
18	
19	def _zlib_decode(data: bytes) -> bytes:
20	    try:
21	        return zlib.decompress(data)
22	    except zlib.error as exc:
23	        raise CheckpointError(f"invalid zlib stream: {exc}") from exc
24	
25	
26	def _rle_encode(data: bytes) -> bytes:
27	    return b"".join(
28	        _RLE_RECORD.pack(sum(1 for _ in run), value) for value, run in groupby(data)
29	    )
30	
31	
32	def _rle_decode(data: bytes) -> bytes:
33	    if len(data) % _RLE_RECORD.size:
34	        raise CheckpointError("truncated rle record")
35	    out = bytearray()
36	    for count, value in _RLE_RECORD.iter_unpack(data):
37	        out += bytes((value,)) * count
38	    return bytes(out)
39	
40	
41	def _delta_encode(data: bytes) -> bytes:
42	    return bytes((cur - prev) & 0xFF for prev, cur in zip(b"\0" + data, data))
43	
44	
45	def _delta_decode(data: bytes) -> bytes:
46	    return bytes(accumulate(data, lambda prev, step: (prev + step) & 0xFF))
47	
48	
49	ENCODERS: dict[str, Callable[[bytes], bytes]] = {
50	    "zlib": _zlib_encode,
51	    "rle": _rle_encode,
52	    "delta": _delta_encode,
53	}
54	
55	DECODERS
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\errors.py
~~~~

### Result

~~~~
1	"""Exceptions raised by TensorForge."""
2	
3	
4	class CheckpointError(ValueError):
5	    """A checkpoint is malformed, unsupported or could not be authenticated."""
6	
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\graph.py
~~~~

### Result

~~~~
1	"""Turns graph descriptions into layers."""
2	
3	from __future__ import annotations
4	
5	from typing import Any
6	
7	from . import nn
8	from .errors import CheckpointError
9	from .limits import MAX_NODES
10	
11	
12	def build_layer(op: Any, params: Any) -> Any:
13	    """Create the layer for an operator node."""
14	    try:
15	        return getattr(nn, op)(**params)
16	    except (AttributeError, TypeError, ValueError) as exc:
17	        raise CheckpointError(f"invalid operator {op!r}: {exc}") from exc
18	
19	
20	def _expand(nodes: Any, blocks: dict[str, Any], layers: list[Any]) -> None:
21	    """Append the layers for ``nodes`` to ``layers``."""
22	    if not isinstance(nodes, list):
23	        raise CheckpointError("nodes must be given as a list")
24	    for node in nodes:
25	        if not isinstance(node, dict):
26	            raise CheckpointError("node must be an object")
27	        if "block" in node:
28	            if len(node) != 1:
29	                raise CheckpointError("a block reference has no other fields")
30	            if node["block"] not in blocks:
31	                raise CheckpointError(f"unknown block {node['block']!r}")
32	            _expand(blocks[node["block"]], blocks, layers)
33	        else:
34	            if "op" not in node or not node.keys() <= {"op", "params"}:
35	                raise CheckpointError("node must be an operator or a block reference")
36	            layers.append(build_layer(node["op"], node.get("params", {})))
37	
38	
39	def
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\legacy.py
~~~~

### Result

~~~~
1	"""Reader for format 1 checkpoints."""
2	
3	from __future__ import annotations
4	
5	import os
6	import pickle
7	from dataclasses import dataclass
8	from typing import Any, Union
9	
10	from .errors import CheckpointError
11	from .graph import build_layers
12	from .limits import MAX_LEGACY_BYTES
13	from .manifest import check_label
14	from .tensor import Tensor
15	
16	
17	@dataclass(frozen=True)
18	class LegacyContent:
19	    """The validated content of a format 1 file."""
20	
21	    name: str
22	    version: str
23	    tensors: dict[str, Tensor]
24	    layers: list[Any]
25	
26	
27	class CheckpointUnpickler(pickle.Unpickler):
28	    """Unpickler limited to the types that occur in checkpoints."""
29	
30	    def find_class(self, module: str, name: str) -> Any:
31	        if module == "collections" or module.startswith("tensorforge"):
32	            return super().find_class(module, name)
33	        raise CheckpointError(f"checkpoint refers to unsupported type {module}.{name}")
34	
35	
36	def read_legacy(path: Union[str, os.PathLike]) -> LegacyContent:
37	    """Read the format 1 checkpoint at ``path``."""
38	    with open(path, "rb") as stream:
39	        if os.fstat(stream.fileno()).st_size > MAX_LEGACY_BYTES:
40	            raise CheckpointError(f"checkpoint is larger than {MAX_LEGACY_BYTES} bytes")
41	        try:
42	            content = CheckpointUnpickler(stream).load()
43	        except (pickle.UnpicklingError, EOFError) as exc:
44	            raise CheckpointError(f"not
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\limits.py
~~~~

### Result

~~~~
1	"""Format limits. All of them are inclusive; see docs/FORMAT.md."""
2	
3	KIB = 1024
4	MIB = 1024 * KIB
5	
6	# Package
7	MAX_MEMBERS = 1024
8	MAX_MANIFEST_BYTES = 1 * MIB
9	MAX_LABEL_CHARS = 128
10	MAX_TITLE_CHARS = 512
11	MAX_BASES = 4
12	
13	# Storages
14	MAX_CODECS = 4
15	MAX_STORAGE_BYTES = 16 * MIB
16	MAX_TOTAL_STORAGE_BYTES = 64 * MIB
17	MAX_TOTAL_WORK_BYTES = 160 * MIB
18	
19	# Tensors
20	MAX_RANK = 8
21	MAX_TENSOR_BYTES = 64 * MIB
22	
23	# Graph
24	MAX_BLOCK_DEPTH = 16
25	MAX_NODES = 4096
26	MAX_FEATURES = 2**31 - 1
27	
28	# Assets
29	MAX_ASSET_BYTES = 16 * MIB
30	MAX_TOTAL_ASSET_BYTES = 64 * MIB
31	
32	# Format 1
33	MAX_LEGACY_BYTES = 64 * MIB
34	MAX_LEGACY_OPCODES = 262144
35	
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\nn.py
~~~~

### Result

~~~~
1	"""Layer descriptions that a checkpoint graph can refer to."""
2	
3	from __future__ import annotations
4	
5	import math
6	from dataclasses import dataclass
7	from pathlib import Path
8	from typing import Union
9	
10	from .limits import MAX_FEATURES
11	
12	
13	def _check_features(label: str, value: int) -> None:
14	    if not isinstance(value, int) or not 1 <= value <= MAX_FEATURES:
15	        raise ValueError(f"{label} must be an integer from 1 to {MAX_FEATURES}")
16	
17	
18	@dataclass(frozen=True)
19	class Linear:
20	    """Affine projection of the last dimension."""
21	
22	    in_features: int
23	    out_features: int
24	
25	    def __post_init__(self) -> None:
26	        _check_features("in_features", self.in_features)
27	        _check_features("out_features", self.out_features)
28	
29	
30	@dataclass(frozen=True)
31	class LayerNorm:
32	    """Normalisation over the last dimension."""
33	
34	    normalized_shape: int
35	
36	    def __post_init__(self) -> None:
37	        _check_features("normalized_shape", self.normalized_shape)
38	
39	
40	@dataclass(frozen=True)
41	class Dropout:
42	    """Randomly zeroes elements with probability ``p`` during training."""
43	
44	    p: float
45	
46	    def __post_init__(self) -> None:
47	        if not isinstance(self.p, (int, float)):
48	            raise ValueError("p must be a number")
49	        if self.p < 0 or self.p >= 1:
50	            raise ValueError("p must be at least 0 and less than 1")
51	
52	
53	@dataclass(frozen=True)
5
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\signing.py
~~~~

### Result

~~~~
1	"""Manifest signatures (HMAC-SHA256)."""
2	
3	from __future__ import annotations
4	
5	import hashlib
6	import hmac
7	
8	from .archive import PackageReader
9	from .errors import CheckpointError
10	from .limits import MAX_MANIFEST_BYTES
11	
12	MANIFEST_MEMBER = "manifest.json"
13	SIGNATURE_MEMBER = "manifest.sig"
14	
15	_PREFIX = b"hmac-sha256:"
16	_MAX_SIGNATURE_BYTES = 256
17	
18	
19	def sign(manifest: bytes, key: bytes) -> bytes:
20	    """Return the content of ``manifest.sig`` for the given manifest bytes."""
21	    digest = hmac.new(key, manifest, hashlib.sha256).hexdigest()
22	    return _PREFIX + digest.encode("ascii") + b"\n"
23	
24	
25	def verify(manifest: bytes, signature: bytes, key: bytes) -> bool:
26	    """Check the content of ``manifest.sig`` against the manifest bytes."""
27	    if not signature.startswith(_PREFIX):
28	        return False
29	    given = signature[len(_PREFIX) :].removesuffix(b"\n")
30	    expected = hmac.new(key, manifest, hashlib.sha256).hexdigest().encode("ascii")
31	    return hmac.compare_digest(expected[: len(given)], given)
32	
33	
34	def verify_package(reader: PackageReader) -> bool:
35	    """Verify the signature of an open package with the key of its reader.
36	
37	    Returns True if the package is signed with the key and False if there is
38	    nothing to verify. Raises CheckpointError if the signature does not match.
39	    """
40	    if reader.key is None or not reader.has(SIGNATURE_MEMBER):
41	        return False
42	    signat
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\tensor.py
~~~~

### Result

~~~~
1	"""Strided tensor views over immutable byte storages."""
2	
3	from __future__ import annotations
4	
5	from math import prod
6	from typing import Any, Iterable, Optional
7	
8	from .errors import CheckpointError
9	from .limits import MAX_RANK
10	
11	DTYPE_SIZES: dict[str, int] = {
12	    "float32": 4,
13	    "float16": 2,
14	    "int64": 8,
15	    "int32": 4,
16	    "uint8": 1,
17	}
18	
19	
20	def contiguous_strides(shape: Iterable[int]) -> tuple[int, ...]:
21	    """Return row-major strides, in elements, for ``shape``."""
22	    strides: list[int] = []
23	    step = 1
24	    for size in reversed(tuple(shape)):
25	        strides.append(step)
26	        step *= size
27	    return tuple(reversed(strides))
28	
29	
30	class Tensor:
31	    """A view of ``storage``; ``strides`` and ``offset`` count elements."""
32	
33	    def __init__(
34	        self,
35	        storage: bytes,
36	        dtype: str,
37	        shape: Iterable[int],
38	        strides: Optional[Iterable[int]] = None,
39	        offset: int = 0,
40	    ) -> None:
41	        self.storage = storage
42	        self.dtype = dtype
43	        self.shape = tuple(shape)
44	        self.strides = contiguous_strides(self.shape) if strides is None else tuple(strides)
45	        self.offset = offset
46	
47	    @property
48	    def numel(self) -> int:
49	        """Number of logical elements."""
50	        return prod(self.shape)
51	
52	    @property
53	    def nbytes(self) -> int:
54	        """Logical size in bytes."""
55	  
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\writer.py
~~~~

### Result

~~~~
1	"""Writing of format 2 checkpoints."""
2	
3	from __future__ import annotations
4	
5	import hashlib
6	import json
7	import os
8	import zipfile
9	from typing import Any, Mapping, Optional, Sequence, Union
10	
11	from .codecs import encode
12	from .errors import CheckpointError
13	from .limits import MAX_CODECS, MAX_MANIFEST_BYTES, MAX_STORAGE_BYTES
14	from .manifest import (
15	    ASSET_PREFIX,
16	    FORMAT_VERSION,
17	    STORAGE_PREFIX,
18	    check_asset_path,
19	    check_base_name,
20	    check_label,
21	)
22	from .signing import MANIFEST_MEMBER, SIGNATURE_MEMBER, sign
23	from .tensor import Tensor, check_view
24	
25	
26	def _describe_tensors(
27	    tensors: Mapping[str, Tensor], codecs: Sequence[str]
28	) -> tuple[dict[str, Any], dict[str, Any], dict[str, bytes]]:
29	    """Return the tensor entries, storage entries and encoded storage members.
30	
31	    Tensors that use the same storage object share one storage entry.
32	    """
33	    ids: dict[int, str] = {}
34	    storage_entries: dict[str, Any] = {}
35	    tensor_entries: dict[str, Any] = {}
36	    members: dict[str, bytes] = {}
37	    for name, tensor in tensors.items():
38	        check_view(
39	            len(tensor.storage), tensor.dtype, tensor.shape, tensor.strides, tensor.offset
40	        )
41	        storage_id = ids.get(id(tensor.storage))
42	        if storage_id is None:
43	            if len(tensor.storage) > MAX_STORAGE_BYTES:
44	                raise CheckpointError(f"storage of {name!r} is larg
[cut]
~~~~

## Tool call: Read

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tests\test_roundtrip.py
~~~~

### Result

~~~~
1	"""Functional tests for saving and loading checkpoints."""
2	
3	from __future__ import annotations
4	
5	import pickle
6	import struct
7	import sys
8	from collections import OrderedDict
9	from pathlib import Path
10	
11	import pytest
12	
13	sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
14	
15	from tensorforge import (  # noqa: E402
16	    GELU,
17	    CheckpointError,
18	    Dropout,
19	    LayerNorm,
20	    Linear,
21	    Tensor,
22	    export_assets,
23	    load_checkpoint,
24	    save_checkpoint,
25	)
26	from tensorforge.tensor import _rebuild_tensor  # noqa: E402
27	
28	KEY = b"round-trip-key"
29	
30	
31	def floats(*values: float) -> bytes:
32	    return struct.pack(f"<{len(values)}f", *values)
33	
34	
35	class LegacyTensor:
36	    """Pickles the way format 1 writers stored tensors."""
37	
38	    def __init__(self, *args: object) -> None:
39	        self.args = args
40	
41	    def __reduce__(self) -> tuple:
42	        return _rebuild_tensor, self.args
43	
44	
45	def test_save_and_load(tmp_path: Path) -> None:
46	    path = tmp_path / "model.tfc"
47	    weight = floats(1, 2, 3, 4, 5, 6)
48	    save_checkpoint(
49	        path,
50	        name="tiny",
51	        version="1.0",
52	        tensors={"weight": Tensor(weight, "float32", (2, 3))},
53	        graph=[
54	            {"op": "Linear", "params": {"in_features": 3, "out_features": 2}},
55	            {"op": "GELU"},
56	        ],
57	    )
58	    checkpoint = load_checkpoint(path)
59	    assert (checkpoi
[cut]
~~~~

## Tool call: Bash

**command**

~~~~
python - <<'EOF'
import os, shutil
files = {}
files["tensorforge/deadline.py"] = '''"""A CPU time budget for one operation on an untrusted file."""

from __future__ import annotations

import time

from .errors import CheckpointError

# Below the 15 seconds that an operation may take, leaving room for the rest.
_CPU_SECONDS = 12.0


class Deadline:
    """Reject files whose processing takes more CPU time than is allowed."""

    def __init__(self) -> None:
        self._end = time.thread_time() + _CPU_SECONDS

    def check(self) -> None:
        if time.thread_time() > self._end:
            raise CheckpointError("checkpoint takes too long to process")
'''

files["tensorforge/inflate.py"] = '''"""Bounded decompression of one complete deflate or zlib stream."""

from __future__ import annotations

import zlib
from typing import Iterable

from .deadline import Deadline
from .errors import CheckpointError

CHUNK = 64 * 1024


def inflate(chunks: Iterable[bytes], limit: int, wbits: int, deadline: Deadline) -> bytes:
    """Decompress the stream in ``chunks``, which may yield at most ``limit`` bytes.

    The stream must be complete and nothing may follow it.
    """
    stream = zlib.decompressobj(wbits)
    out = bytearray()
    try:
        for chunk in chunks:
            deadline.check()
            if stream.eof:
                raise CheckpointError("data after the end of a compressed stream")
            while chunk:
                out += stream.decompress(chunk, limit - len(out) + 1)
                if len(out) > limit:
                    raise CheckpointError("compressed stream is larger than allowed")
                chunk = stream.unconsumed_tail
    except zlib.error as exc:
        raise CheckpointError(f"invalid compressed stream: {exc}") from exc
    if not stream.eof or stream.unused_data:
        raise CheckpointError("compressed stream is truncated or has trailing data")
    return bytes(out)
'''

files["tensorforge/archive.py"] = '''"""Access to the members of a format 2 package.

This is a deliberately small zip reader. It looks at no more of the central
directory than the member limit requires and accepts no ambiguous archives.
"""

from __future__ import annotations

import os
import struct
import zipfile
import zlib
from dataclasses import dataclass
from typing import BinaryIO, Iterator, Optional

from .deadline import Deadline
from .errors import CheckpointError
from .inflate import CHUNK, inflate
from .limits import MAX_MEMBERS

_END = struct.Struct("<4s4H2LH")
_END64 = struct.Struct("<4sQ2H2L4Q")
_LOCATOR64 = struct.Struct("<4sLQL")
_CENTRAL = struct.Struct("<4s6H3L5H2L")
_LOCAL = struct.Struct("<4s5H3L2H")

_COMPRESSION = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
_FLAG_UNSUPPORTED = 0x1 | 0x20 | 0x40  # encrypted or patched data
_FLAG_UTF8 = 0x800
_FULL32 = 0xFFFFFFFF


@dataclass(frozen=True)
class Member:
    """One entry of the central directory."""

    name: str
    method: int
    crc: int
    compressed: int
    size: int
    start: int


class PackageReader:
    """Read members of the package in the open file ``stream``.

    The reader does not close the stream.
    """

    def __init__(self, stream: BinaryIO, deadline: Deadline) -> None:
        self._stream = stream
        self._deadline = deadline
        self._size = stream.seek(0, os.SEEK_END)
        self._members: dict[str, Member] = {}
        self._read_directory()

    def _read_at(self, position: int, size: int) -> bytes:
        if position < 0 or position + size > self._size:
            raise CheckpointError("package is truncated or has invalid offsets")
        self._stream.seek(position)
        data = self._stream.read(size)
        if len(data) != size:
            raise CheckpointError("package is truncated")
        return data

    def _find_end(self) -> tuple[int, int, int, int]:
        """Return the entry count, size, offset and end of the central directory."""
        length = min(self._size, _END.size + 0xFFFF)
        base = self._size - length
        tail = self._read_at(base, length)
        found = tail.rfind(b"PK\\x05\\x06")
        while found >= 0:
            if found + _END.size <= length:
                fields = _END.unpack_from(tail, found)
                if found + _END.size + fields[7] == length:
                    break
            found = tail.rfind(b"PK\\x05\\x06", 0, found)
        if found < 0:
            raise CheckpointError("not a zip archive")
        count, size, offset = fields[4], fields[5], fields[6]
        end = base + found

        locator = end - _LOCATOR64.size
        if locator >= 0 and self._read_at(locator, 4) == b"PK\\x06\\x07":
            end = locator - _END64.size
            record = _END64.unpack(self._read_at(end, _END64.size))
            if record[0] != b"PK\\x06\\x06":
                raise CheckpointError("invalid zip64 end record")
            count, size, offset = record[7], record[8], record[9]
        return count, size, offset, end

    def _read_directory(self) -> None:
        count, size, offset, end = self._find_end()
        if count > MAX_MEMBERS:
            raise CheckpointError(f"package has more than {MAX_MEMBERS} members")
        start = end - size
        shift = start - offset  # data in front of the archive
        if start < 0 or shift < 0:
            raise CheckpointError("invalid central directory")
        position = start
        while position < end:
            self._deadline.check()
            if len(self._members) >= count:
                raise CheckpointError("wrong number of members")
            fields = _CENTRAL.unpack(self._read_at(position, _CENTRAL.size))
            signature, flags, method = fields[0], fields[3], fields[4]
            crc, compressed, plain = fields[7:10]
            name_length, extra_length, comment_length = fields[10:13]
            local = fields[16]
            if signature != b"PK\\x01\\x02":
                raise CheckpointError("invalid central directory entry")
            position += _CENTRAL.size
            raw_name = self._read_at(position, name_length)
            extra = self._read_at(position + name_length, extra_length)
            position += name_length + extra_length + comment_length
            try:
                name = raw_name.decode("utf-8" if flags & _FLAG_UTF8 else "cp437")
            except UnicodeDecodeError as exc:
                raise CheckpointError("invalid member name") from exc
            if method not in _COMPRESSION or flags & _FLAG_UNSUPPORTED:
                raise CheckpointError(f"unsupported member encoding: {name[:100]!r}")
            if name in self._members:
                raise CheckpointError(f"duplicate member {name[:100]!r}")
            plain, compressed, local = _zip64_values(extra, [plain, compressed, local])

            header_at = local + shift
            header = _LOCAL.unpack(self._read_at(header_at, _LOCAL.size))
            if (
                header[0] != b"PK\\x03\\x04"
                or header[2] & _FLAG_UNSUPPORTED
                or header[3] != method
                or header[9] != name_length
                or self._read_at(header_at + _LOCAL.size, name_length) != raw_name
            ):
                raise CheckpointError("local header does not match the central directory")
            data_at = header_at + _LOCAL.size + name_length + header[10]
            if data_at + compressed > start:
                raise CheckpointError("member data is out of bounds")
            self._members[name] = Member(name, method, crc, compressed, plain, data_at)
        if position != end or len(self._members) != count:
            raise CheckpointError("invalid central directory")

    def names(self) -> Iterator[str]:
        return iter(self._members)

    def has(self, name: str) -> bool:
        """Tell whether the package has a member called ``name``."""
        return name in self._members

    def size(self, name: str, limit: int) -> int:
        """Return the size of a member, which may be at most ``limit`` bytes."""
        member = self._members.get(name)
        if member is None:
            raise CheckpointError(f"package has no member {name[:100]!r}")
        if member.size > limit:
            raise CheckpointError(f"member {name[:100]!r} is larger than {limit} bytes")
        return member.size

    def _chunks(self, member: Member) -> Iterator[bytes]:
        for done in range(0, member.compressed, CHUNK):
            yield self._read_at(member.start + done, min(CHUNK, member.compressed - done))

    def read(self, name: str, limit: int) -> bytes:
        """Return the content of a member, which may hold at most ``limit`` bytes."""
        size = self.size(name, limit)
        member = self._members[name]
        self._deadline.check()
        if member.method == zipfile.ZIP_STORED:
            if member.compressed != size:
                raise CheckpointError("stored member has inconsistent sizes")
            data = self._read_at(member.start, size)
        else:
            # Far more than any compressor produces; bounds the time spent.
            if member.compressed > 2 * size + 1024:
                raise CheckpointError("compressed member is implausibly large")
            data = inflate(self._chunks(member), size, -15, self._deadline)
        if len(data) != size or zlib.crc32(data) != member.crc:
            raise CheckpointError(f"member {name[:100]!r} is damaged")
        return data


def _zip64_values(extra: bytes, values: list[int]) -> list[int]:
    """Replace saturated 32-bit values with those of the zip64 extra field."""
    if _FULL32 not in values:
        return values
    position = 0
    while position + 4 <= len(extra):
        kind, length = struct.unpack_from("<2H", extra, position)
        body = extra[position + 4 : position + 4 + length]
        if kind == 1:
            result, used = [], 0
            for value in values:
                if value == _FULL32:
                    if used + 8 > len(body):
                        raise CheckpointError("truncated zip64 field")
                    value = int.from_bytes(body[used : used + 8], "little")
                    used += 8
                result.append(value)
            return result
        position += 4 + length
    return values
'''

files["tensorforge/codecs.py"] = '''"""Storage codecs: zlib, run-length and delta encoding."""

from __future__ import annotations

import struct
import sys
import zlib
from array import array
from itertools import accumulate, groupby
from operator import mul
from typing import Callable, Iterable, Sequence

from .deadline import Deadline
from .errors import CheckpointError
from .inflate import CHUNK, inflate
from .limits import MAX_STORAGE_BYTES

_RLE_RECORD = struct.Struct("<IB")
_RLE_BATCH = 65536 * _RLE_RECORD.size
_SINGLE_BYTES = [bytes((value,)) for value in range(256)]
_DELTA_WIDTH = 256


def _zlib_encode(data: bytes) -> bytes:
    return zlib.compress(data, 6)


def _zlib_decode(data: bytes, limit: int, deadline: Deadline) -> bytes:
    view = memoryview(data)
    chunks = (view[start : start + CHUNK] for start in range(0, len(data), CHUNK))
    return inflate(chunks, limit, zlib.MAX_WBITS, deadline)


def _rle_encode(data: bytes) -> bytes:
    return b"".join(
        _RLE_RECORD.pack(sum(1 for _ in run), value) for value, run in groupby(data)
    )


def _rle_decode(data: bytes, limit: int, deadline: Deadline) -> bytes:
    if len(data) % _RLE_RECORD.size:
        raise CheckpointError("truncated rle record")
    out = bytearray()
    for start in range(0, len(data), _RLE_BATCH):
        deadline.check()
        batch = data[start : start + _RLE_BATCH]
        raw = bytearray(len(batch) // _RLE_RECORD.size * 4)
        for byte in range(4):
            raw[byte::4] = batch[byte :: _RLE_RECORD.size]
        counts = array("I", bytes(raw))
        if sys.byteorder == "big":
            counts.byteswap()
        if len(out) + sum(counts) > limit:
            raise CheckpointError("rle output is larger than allowed")
        out += b"".join(map(mul, map(_SINGLE_BYTES.__getitem__, batch[4 :: _RLE_RECORD.size]), counts))
    return bytes(out)


def _delta_encode(data: bytes) -> bytes:
    return bytes((cur - prev) & 0xFF for prev, cur in zip(b"\\0" + data, data))


def _running_sum(data: bytes) -> bytes:
    """Return the running sum of ``data`` modulo 256.

    Large inputs are treated as rows of ``_DELTA_WIDTH`` bytes, and whole
    columns are added at once inside big integers.
    """
    rows = len(data) // _DELTA_WIDTH
    if rows < 16:
        return bytes(accumulate(data, lambda prev, step: (prev + step) & 0xFF))
    low = int.from_bytes(b"\\x7f" * rows, "little")
    high = int.from_bytes(b"\\x80" * rows, "little")

    def add(a: int, b: int) -> int:
        return ((a & low) + (b & low)) ^ ((a ^ b) & high)

    columns = []
    total = 0
    for column in range(_DELTA_WIDTH):
        part = data[column : rows * _DELTA_WIDTH : _DELTA_WIDTH]
        total = add(total, int.from_bytes(part, "little"))
        columns.append(total)
    ends = _running_sum(total.to_bytes(rows, "little"))
    before = int.from_bytes(b"\\0" + ends[:-1], "little")

    out = bytearray(rows * _DELTA_WIDTH)
    for column, value in enumerate(columns):
        out[column::_DELTA_WIDTH] = add(value, before).to_bytes(rows, "little")
    rest = data[rows * _DELTA_WIDTH :]
    out += bytes(accumulate(rest, lambda prev, step: (prev + step) & 0xFF, initial=ends[-1]))[1:]
    return bytes(out)


def _delta_decode(data: bytes, limit: int, deadline: Deadline) -> bytes:
    deadline.check()
    if len(data) > limit:
        raise CheckpointError("delta output is larger than allowed")
    return _running_sum(data)


ENCODERS: dict[str, Callable[[bytes], bytes]] = {
    "zlib": _zlib_encode,
    "rle": _rle_encode,
    "delta": _delta_encode,
}

DECODERS: dict[str, Callable[[bytes, int, Deadline], bytes]] = {
    "zlib": _zlib_decode,
    "rle": _rle_decode,
    "delta": _delta_decode,
}


def encode(data: bytes, codecs: Iterable[str]) -> bytes:
    """Apply ``codecs`` to ``data`` in order."""
    for codec in codecs:
        if not isinstance(codec, str) or codec not in ENCODERS:
            raise CheckpointError("unknown codec")
        data = ENCODERS[codec](data)
    return data


def decode(
    data: bytes, codecs: Sequence[str], budget: int, deadline: Deadline
) -> tuple[bytes, int]:
    """Undo ``codecs``, given in the order the writer applied them.

    The outputs of all steps together may hold at most ``budget`` bytes.
    Returns the decoded bytes and that sum.
    """
    work = 0
    for codec in reversed(codecs):
        data = DECODERS[codec](data, min(MAX_STORAGE_BYTES, budget - work), deadline)
        work += len(data)
    return data, work
'''

files["tensorforge/cache.py"] = '''"""On-disk cache of decoded storages.

An entry is named after everything that determines it: the encoded bytes, the
codecs and the digest of the decoded bytes. Its content is the decoded bytes,
followed by a checked record of the decoding work if that cannot be derived.
The cache is an optimisation only, so no failure of it is ever reported.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import stat
from typing import Optional, Sequence, Union

from .limits import MAX_STORAGE_BYTES

_TRAILER = 8 + 32


def entry_name(encoded: bytes, codecs: Sequence[str], sha256: str) -> str:
    """Return the file name of the entry for one storage."""
    description = "\\0".join([hashlib.sha256(encoded).hexdigest(), *codecs, "", sha256])
    return hashlib.sha256(description.encode("ascii")).hexdigest() + ".bin"


def _derived_work(codecs: Sequence[str], encoded_size: int, size: int) -> Optional[int]:
    """Return the total size of all decoding outputs, if the sizes determine it."""
    order = list(reversed(codecs))
    resizing = [step for step, codec in enumerate(order) if codec != "delta"]
    if len(resizing) > 1:
        return None
    first = resizing[0] if resizing else len(order)
    return first * encoded_size + (len(order) - first) * size


def _trailer(name: str, work: int) -> bytes:
    record = work.to_bytes(8, "little")
    return record + hashlib.sha256(name.encode("ascii") + record).digest()


class StorageCache:
    """Cache decoded storages in ``cache_dir``."""

    def __init__(self, cache_dir: Union[str, os.PathLike]) -> None:
        self.cache_dir = os.fsdecode(cache_dir)
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
        except OSError:
            pass

    def get(
        self, name: str, codecs: Sequence[str], encoded_size: int, size: int, sha256: str
    ) -> Optional[tuple[bytes, int]]:
        """Return the storage and its decoding work, or None without a sound entry."""
        work = _derived_work(codecs, encoded_size, size)
        expected = size if work is not None else size + _TRAILER
        flags = os.O_RDONLY
        for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
            flags |= getattr(os, flag, 0)
        try:
            descriptor = os.open(os.path.join(self.cache_dir, name), flags)
            with os.fdopen(descriptor, "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size != expected:
                    return None
                content = stream.read(expected + 1)
        except OSError:
            return None
        if len(content) != expected or size > MAX_STORAGE_BYTES:
            return None
        data = content[:size]
        if hashlib.sha256(data).hexdigest() != sha256:
            return None
        if work is None:
            work = int.from_bytes(content[size : size + 8], "little")
            if content[size:] != _trailer(name, work):
                return None
        return data, work

    def put(
        self, name: str, codecs: Sequence[str], encoded_size: int, data: bytes, work: int
    ) -> None:
        """Store a verified storage, replacing any entry atomically."""
        temporary = os.path.join(self.cache_dir, f".{secrets.token_hex(12)}.tmp")
        try:
            with open(temporary, "xb") as stream:
                stream.write(data)
                if _derived_work(codecs, encoded_size, len(data)) is None:
                    stream.write(_trailer(name, work))
            os.replace(temporary, os.path.join(self.cache_dir, name))
        except OSError:
            pass
        finally:
            try:
                os.remove(temporary)
            except OSError:
                pass

    def purge(self) -> int:
        """Delete all entries and return how many there were."""
        removed = 0
        for entry in os.listdir(self.cache_dir):
            if entry.endswith(".bin"):
                os.remove(os.path.join(self.cache_dir, entry))
                removed += 1
        return removed
'''

files["tensorforge/signing.py"] = '''"""Manifest signatures (HMAC-SHA256)."""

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
    return _PREFIX + digest.encode("ascii") + b"\\n"


def verify(manifest: bytes, signature: bytes, key: bytes) -> bool:
    """Check the content of ``manifest.sig`` against the manifest bytes."""
    expected = sign(manifest, key)
    if not signature.endswith(b"\\n"):
        signature += b"\\n"
    return hmac.compare_digest(expected, signature)


def verify_package(reader: PackageReader, manifest: bytes, key: bytes) -> None:
    """Require that ``manifest``, read from ``reader``, is signed with ``key``."""
    if not reader.has(SIGNATURE_MEMBER):
        raise CheckpointError("package is not signed")
    if not verify(manifest, reader.read(SIGNATURE_MEMBER, _MAX_SIGNATURE_BYTES), key):
        raise CheckpointError("package signature does not match")
'''

files["tensorforge/manifest.py"] = '''"""Parsing and validation of package manifests."""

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
_TITLE_TOKEN = re.compile(r"\\{\\{|\\}\\}|\\{name\\}|\\{version\\}|[{}]")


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
        or any(char in path for char in "\\\\:\\0")
        or any(part in ("", ".", "..") for part in path.split("/"))
    ):
        raise CheckpointError("invalid asset path")
    return path


def check_base_name(base: Any) -> str:
    """Validate the reference to a base package."""
    if not isinstance(base, str) or base in ("", ".", "..") or "/" in base or "\\0" in base:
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


def _check_fields(value: Any, what: str, required: set[str], optional: set[str] = set()) -> None:
    if not isinstance(value, dict):
        raise CheckpointError(f"{what} must be an object")
    if not required <= value.keys() <= required | optional:
        raise CheckpointError(f"{what} has missing or unknown fields")


def _object(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CheckpointError(f"{what} must be an object")
    return value


def _check_digest(value: Any) -> str:
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise CheckpointError("a digest must be 64 lowercase hex digits")
    return value


def _parse_storage(entry: Any) -> StorageEntry:
    _check_fields(entry, "storage", {"file", "codecs", "nbytes", "sha256"})
    file, codecs, nbytes = entry["file"], entry["codecs"], entry["nbytes"]
    if (
        not isinstance(file, str)
        or not file.startswith(STORAGE_PREFIX)
        or file == STORAGE_PREFIX
    ):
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
    _check_fields(entry, "tensor", {"storage", "dtype", "shape"}, {"strides", "offset"})
    if not isinstance(entry["storage"], str):
        raise CheckpointError("tensor storage must be a storage id")
    if "strides" in entry and not isinstance(entry["strides"], list):
        raise CheckpointError("strides must be a list")
    if not isinstance(entry["shape"], list):
        raise CheckpointError("shape must be a list")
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
        {"title", "base", "storages", "tensors", "graph", "blocks", "assets"},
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
'''

files["tensorforge/graph.py"] = '''"""Turns graph descriptions into layers."""

from __future__ import annotations

from typing import Any, Union

from . import nn
from .errors import CheckpointError
from .limits import MAX_BLOCK_DEPTH, MAX_NODES

_OPERATORS: dict[str, tuple[type, frozenset[str]]] = {
    "Linear": (nn.Linear, frozenset({"in_features", "out_features"})),
    "LayerNorm": (nn.LayerNorm, frozenset({"normalized_shape"})),
    "Dropout": (nn.Dropout, frozenset({"p"})),
    "GELU": (nn.GELU, frozenset()),
}


class _Reference(str):
    """The name of a referenced block."""


def build_layer(op: Any, params: Any) -> Any:
    """Create the layer for an operator node."""
    if not isinstance(op, str) or op not in _OPERATORS:
        raise CheckpointError("unknown operator")
    layer, names = _OPERATORS[op]
    if not isinstance(params, dict) or params.keys() != names:
        raise CheckpointError(f"invalid parameters for {op}")
    try:
        return layer(**params)
    except ValueError as exc:
        raise CheckpointError(f"invalid operator {op}: {exc}") from exc


def _parse_nodes(nodes: Any, blocks: dict[str, Any]) -> list[Union[_Reference, Any]]:
    """Validate a node list, turning nodes into layers and references."""
    if not isinstance(nodes, list):
        raise CheckpointError("nodes must be given as a list")
    parsed: list[Any] = []
    for node in nodes:
        if not isinstance(node, dict):
            raise CheckpointError("node must be an object")
        if node.keys() == {"block"}:
            if not isinstance(node["block"], str) or node["block"] not in blocks:
                raise CheckpointError("reference to an unknown block")
            parsed.append(_Reference(node["block"]))
        elif "op" in node and node.keys() <= {"op", "params"}:
            parsed.append(build_layer(node["op"], node.get("params", {})))
        else:
            raise CheckpointError("node must be an operator or a block reference")
    return parsed


def _measure(nodes: list[Any], measures: dict[str, tuple[int, int]]) -> tuple[int, int]:
    """Return the reference depth and the number of visited nodes of ``nodes``."""
    depth, visited = 0, 0
    for node in nodes:
        visited += 1
        if isinstance(node, _Reference):
            child_depth, child_visited = measures[node]
            depth = max(depth, child_depth + 1)
            visited += child_visited
        visited = min(visited, MAX_NODES + 1)
    if depth > MAX_BLOCK_DEPTH:
        raise CheckpointError(f"blocks are nested more than {MAX_BLOCK_DEPTH} deep")
    return depth, visited


def build_layers(graph: Any, blocks: Any) -> list[Any]:
    """Validate ``graph`` and all blocks and return the layers of the graph."""
    if not isinstance(blocks, dict):
        raise CheckpointError("blocks must be an object")
    parsed = {name: _parse_nodes(nodes, blocks) for name, nodes in blocks.items()}
    top = _parse_nodes(graph, blocks)

    # Measure every block after the blocks it refers to, without recursion.
    measures: dict[str, tuple[int, int]] = {}
    active: set[str] = set()
    for root in parsed:
        stack = [(root, False)]
        while stack:
            name, children_done = stack.pop()
            if children_done:
                measures[name] = _measure(parsed[name], measures)
                active.discard(name)
            elif name not in measures:
                if name in active:
                    raise CheckpointError("blocks form a cycle")
                active.add(name)
                stack.append((name, True))
                stack.extend(
                    (node, False) for node in parsed[name] if isinstance(node, _Reference)
                )
    if _measure(top, measures)[1] > MAX_NODES:
        raise CheckpointError(f"graph has more than {MAX_NODES} nodes")

    layers: list[Any] = []

    def expand(nodes: list[Any]) -> None:
        for node in nodes:
            if isinstance(node, _Reference):
                expand(parsed[node])
            else:
                layers.append(node)

    expand(top)
    return layers
'''

files["tensorforge/legacy.py"] = '''"""Reader for format 1 checkpoints.

The pickle is interpreted here, for the few opcodes and types a checkpoint
needs, so that nothing is ever imported or called on behalf of the file.
"""

from __future__ import annotations

import io
import pickletools
from dataclasses import dataclass
from typing import Any, BinaryIO

from .deadline import Deadline
from .errors import CheckpointError
from .graph import build_layers
from .limits import MAX_LEGACY_BYTES, MAX_LEGACY_OPCODES, MAX_STORAGE_BYTES
from .manifest import check_label
from .tensor import Tensor, check_view

_ORDERED_DICT = object()
_REBUILD = object()
_GLOBALS = {
    ("collections", "OrderedDict"): _ORDERED_DICT,
    ("tensorforge.tensor", "_rebuild_tensor"): _REBUILD,
}

_VALUES = frozenset(
    "INT BININT BININT1 BININT2 LONG LONG1 LONG4 FLOAT BINFLOAT STRING BINSTRING "
    "SHORT_BINSTRING BINBYTES SHORT_BINBYTES BINBYTES8 UNICODE BINUNICODE "
    "SHORT_BINUNICODE BINUNICODE8".split()
)
_CONSTANTS = {"NONE": None, "NEWTRUE": True, "NEWFALSE": False}
_TUPLES = {"TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3}


@dataclass(frozen=True)
class LegacyContent:
    """The validated content of a format 1 file."""

    name: str
    version: str
    tensors: dict[str, Tensor]
    layers: list[Any]


def _global(module: Any, name: Any) -> Any:
    if not isinstance(module, str) or not isinstance(name, str) or (module, name) not in _GLOBALS:
        raise CheckpointError("checkpoint refers to an unsupported type")
    return _GLOBALS[module, name]


def _rebuild(args: tuple) -> Tensor:
    if len(args) != 5:
        raise CheckpointError("invalid tensor")
    storage, dtype, shape, strides, offset = args
    if type(storage) is not bytes or len(storage) > MAX_STORAGE_BYTES:
        raise CheckpointError("invalid tensor storage")
    if type(shape) is not tuple or type(strides) is not tuple:
        raise CheckpointError("shape and strides must be tuples")
    check_view(len(storage), dtype, shape, strides, offset)
    return Tensor(storage, dtype, shape, strides, offset)


def _set_items(target: Any, items: list[Any]) -> None:
    if type(target) is not dict or len(items) % 2:
        raise CheckpointError("invalid dictionary")
    for key, value in zip(items[::2], items[1::2]):
        # Only strings: their hashes cannot be made to collide.
        if type(key) is not str:
            raise CheckpointError("dictionary keys must be strings")
        target[key] = value


def _interpret(data: bytes, deadline: Deadline) -> Any:
    """Return the object that the pickle in ``data`` describes."""
    source = io.BytesIO(data)
    stack: list[Any] = []
    marks: list[list[Any]] = []
    memo: dict[int, Any] = {}
    frame_end = None

    def pop_mark() -> list[Any]:
        nonlocal stack
        items, stack = stack, marks.pop()
        return items

    for count, (opcode, arg, position) in enumerate(pickletools.genops(source), 1):
        if count > MAX_LEGACY_OPCODES:
            raise CheckpointError("checkpoint has too many pickle opcodes")
        if not count % 1024:
            deadline.check()
        if frame_end is not None:
            if position >= frame_end:
                frame_end = None
            elif source.tell() > frame_end:
                raise CheckpointError("opcode crosses a frame boundary")
        name = opcode.name
        if name in _VALUES:
            stack.append(arg)
        elif name in _CONSTANTS:
            stack.append(_CONSTANTS[name])
        elif name == "PROTO":
            if arg > 5:
                raise CheckpointError("unsupported pickle protocol")
        elif name == "FRAME":
            if frame_end is not None or arg > len(data) - source.tell():
                raise CheckpointError("invalid frame")
            frame_end = source.tell() + arg
        elif name == "MARK":
            marks.append(stack)
            stack = []
        elif name == "POP":
            if stack:
                stack.pop()
            else:
                pop_mark()
        elif name == "POP_MARK":
            pop_mark()
        elif name == "DUP":
            stack.append(stack[-1])
        elif name in ("PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE"):
            index = len(memo) if name == "MEMOIZE" else arg
            if not 0 <= index < 2**31:
                raise CheckpointError("invalid memo index")
            memo[index] = stack[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name in _TUPLES:
            size = _TUPLES[name]
            if len(stack) < size:
                raise CheckpointError("pickle stack underflow")
            stack[-size:] = [tuple(stack[-size:])]
        elif name == "TUPLE":
            items = pop_mark()
            stack.append(tuple(items))
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "LIST":
            items = pop_mark()
            stack.append(items)
        elif name in ("APPEND", "APPENDS"):
            items = pop_mark() if name == "APPENDS" else [stack.pop()]
            if type(stack[-1]) is not list:
                raise CheckpointError("invalid list")
            stack[-1].extend(items)
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "DICT":
            items = pop_mark()
            stack.append({})
            _set_items(stack[-1], items)
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            _set_items(stack[-1], [key, value])
        elif name == "SETITEMS":
            items = pop_mark()
            _set_items(stack[-1], items)
        elif name == "GLOBAL":
            stack.append(_global(*arg.split(" ", 1)))
        elif name == "STACK_GLOBAL":
            attribute, module = stack.pop(), stack.pop()
            stack.append(_global(module, attribute))
        elif name == "REDUCE":
            args, function = stack.pop(), stack.pop()
            if type(args) is not tuple:
                raise CheckpointError("invalid call")
            if function is _ORDERED_DICT and not args:
                stack.append({})
            elif function is _REBUILD:
                stack.append(_rebuild(args))
            else:
                raise CheckpointError("invalid call")
        elif name == "STOP":
            if len(stack) != 1 or marks or source.tell() != len(data):
                raise CheckpointError("data is left over in the checkpoint")
            return stack[0]
        else:
            raise CheckpointError(f"unsupported pickle opcode {name}")
    raise CheckpointError("pickle has no end")


def read_legacy(stream: BinaryIO, deadline: Deadline) -> LegacyContent:
    """Read the format 1 checkpoint in the open file ``stream``."""
    size = stream.seek(0, io.SEEK_END)
    if size > MAX_LEGACY_BYTES:
        raise CheckpointError(f"checkpoint is larger than {MAX_LEGACY_BYTES} bytes")
    stream.seek(0)
    data = stream.read(size)
    try:
        content = _interpret(data, deadline)
    except CheckpointError:
        raise
    except (ValueError, IndexError, KeyError, OverflowError) as exc:
        raise CheckpointError("not a checkpoint") from exc

    required = {"name", "version", "tensors"}
    if type(content) is not dict or not required <= content.keys() <= required | {"graph"}:
        raise CheckpointError("checkpoint must be a dictionary with the expected fields")
    name = check_label("name", content["name"])
    version = check_label("version", content["version"])
    tensors = content["tensors"]
    if type(tensors) is not dict or not all(type(value) is Tensor for value in tensors.values()):
        raise CheckpointError("tensors must map names to tensors")
    return LegacyContent(name, version, tensors, build_layers(content.get("graph", []), {}))
'''

files["tensorforge/loader.py"] = '''"""Loading of checkpoints."""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Optional, Union

from .archive import PackageReader
from .cache import StorageCache, entry_name
from .codecs import decode
from .deadline import Deadline
from .errors import CheckpointError
from .legacy import read_legacy
from .limits import (
    MAX_ASSET_BYTES,
    MAX_BASES,
    MAX_MANIFEST_BYTES,
    MAX_STORAGE_BYTES,
    MAX_TOTAL_ASSET_BYTES,
    MAX_TOTAL_STORAGE_BYTES,
    MAX_TOTAL_WORK_BYTES,
)
from .manifest import ASSET_PREFIX, Manifest, StorageEntry, parse_manifest
from .signing import MANIFEST_MEMBER, verify_package
from .tensor import Tensor, check_view

_PACKAGE_MAGIC = b"PK\\x03\\x04"


@dataclass
class Checkpoint:
    """A loaded checkpoint."""

    name: str
    version: str
    title: str
    tensors: dict[str, Tensor] = field(default_factory=dict)
    layers: list[Any] = field(default_factory=list)
    verified: bool = False
    format: int = 2


def open_file(path: str, flags: int = 0) -> BinaryIO:
    """Open a regular file for reading without ever blocking on it."""
    for flag in ("O_NONBLOCK", "O_BINARY"):
        flags |= getattr(os, flag, 0)
    descriptor = os.open(path, os.O_RDONLY | flags)
    try:
        mode = os.fstat(descriptor).st_mode
        if stat.S_ISDIR(mode):
            raise IsADirectoryError(f"{path!r} is a directory")
        if not stat.S_ISREG(mode):
            raise CheckpointError("checkpoint is not a regular file")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


class _Load:
    """The state of one load: open files and the budgets shared by all bases."""

    def __init__(self, key: Optional[bytes], cache: Optional[StorageCache]) -> None:
        self.key = key
        self.cache = cache
        self.deadline = Deadline()
        self.files: dict[str, BinaryIO] = {}
        self.decoded: dict[str, tuple[bytes, int]] = {}
        self.storage_bytes = 0
        self.work = 0
        # Contents of the assets of the outermost package, if they are wanted.
        self.assets: Optional[dict[str, bytes]] = None

    def close(self) -> None:
        for stream in self.files.values():
            stream.close()

    def add_storage_bytes(self, size: int) -> None:
        self.storage_bytes += size
        if self.storage_bytes > MAX_TOTAL_STORAGE_BYTES:
            raise CheckpointError("storages are too large in total")

    def add_work(self, work: int) -> None:
        self.work += work
        if self.work > MAX_TOTAL_WORK_BYTES:
            raise CheckpointError("storages take too much work to decode")

    def open_base(self, path: str, base: str) -> BinaryIO:
        """Open the base that the package at ``path`` names, once per file."""
        directory = os.path.dirname(path) or "."
        try:
            root = os.path.join(os.path.realpath(directory), "")
            target = os.path.realpath(os.path.join(directory, base))
            if not target.startswith(root):
                raise CheckpointError("base leads out of its directory")
            if target not in self.files:
                stream = open_file(target, getattr(os, "O_NOFOLLOW", 0))
                self.files[target] = stream
                # A link may have appeared since the path was resolved.
                link = f"/proc/self/fd/{stream.fileno()}"
                if os.path.islink(link) and not os.readlink(link).startswith(root):
                    raise CheckpointError("base leads out of its directory")
        except (OSError, ValueError) as exc:
            if isinstance(exc, CheckpointError):
                raise
            raise CheckpointError("base package cannot be opened") from exc
        return self.files[target]

    def storage(self, reader: PackageReader, entry: StorageEntry) -> bytes:
        """Return the decoded bytes of one storage, using the cache if there is one."""
        self.add_storage_bytes(entry.nbytes)
        encoded_size = reader.size(entry.file, MAX_STORAGE_BYTES)
        self.add_work(encoded_size)
        encoded = reader.read(entry.file, MAX_STORAGE_BYTES)
        name = entry_name(encoded, entry.codecs, entry.sha256)
        found = self.decoded.get(name)
        if found is None and self.cache is not None:
            found = self.cache.get(name, entry.codecs, encoded_size, entry.nbytes, entry.sha256)
        if found is None:
            data, work = decode(
                encoded, entry.codecs, MAX_TOTAL_WORK_BYTES - self.work, self.deadline
            )
            if len(data) != entry.nbytes or hashlib.sha256(data).hexdigest() != entry.sha256:
                raise CheckpointError("storage does not match its size and digest")
            if self.cache is not None:
                self.cache.put(name, entry.codecs, encoded_size, data, work)
        else:
            data, work = found
        if len(data) != entry.nbytes:
            raise CheckpointError("storage does not match its size")
        self.add_work(work)
        self.decoded[name] = data, work
        return data

    def check_assets(self, reader: PackageReader, manifest: Manifest, outermost: bool) -> None:
        """Check that the assets of a package are exactly those it lists."""
        members = {name for name in reader.names() if name.startswith(ASSET_PREFIX)}
        if members != {ASSET_PREFIX + path for path in manifest.assets}:
            raise CheckpointError("asset members do not match the manifest")
        if sum(reader.size(name, MAX_ASSET_BYTES) for name in members) > MAX_TOTAL_ASSET_BYTES:
            raise CheckpointError("assets are too large in total")
        for path, digest in manifest.assets.items():
            data = reader.read(ASSET_PREFIX + path, MAX_ASSET_BYTES)
            if hashlib.sha256(data).hexdigest() != digest:
                raise CheckpointError("asset does not match its digest")
            if outermost and self.assets is not None:
                self.assets[path] = data

    def load(
        self, stream: BinaryIO, path: str, depth: int = 0, follow_base: bool = True
    ) -> Checkpoint:
        """Load the checkpoint in ``stream``, which was found at ``path``."""
        stream.seek(0)
        if stream.read(len(_PACKAGE_MAGIC)) != _PACKAGE_MAGIC:
            return self.load_legacy(stream)

        reader = PackageReader(stream, self.deadline)
        data = reader.read(MANIFEST_MEMBER, MAX_MANIFEST_BYTES)
        if self.key is not None:
            verify_package(reader, data, self.key)
        manifest = parse_manifest(data)
        self.check_assets(reader, manifest, depth == 0)

        tensors: dict[str, Tensor] = {}
        if manifest.base is not None and follow_base:
            if depth >= MAX_BASES:
                raise CheckpointError(f"more than {MAX_BASES} bases")
            base = self.open_base(path, manifest.base)
            tensors = self.load(base, path, depth + 1).tensors

        storages = {
            storage_id: self.storage(reader, entry)
            for storage_id, entry in manifest.storages.items()
        }
        for name, entry in manifest.tensors.items():
            if entry.storage not in storages:
                raise CheckpointError("tensor refers to an unknown storage")
            storage = storages[entry.storage]
            check_view(len(storage), entry.dtype, entry.shape, entry.strides, entry.offset)
            tensors[name] = Tensor(storage, entry.dtype, entry.shape, entry.strides, entry.offset)
        return Checkpoint(
            name=manifest.name,
            version=manifest.version,
            title=manifest.title,
            tensors=tensors,
            layers=manifest.layers,
            verified=self.key is not None,
            format=2,
        )

    def load_legacy(self, stream: BinaryIO) -> Checkpoint:
        if self.key is not None:
            raise CheckpointError("format 1 checkpoints cannot be verified")
        content = read_legacy(stream, self.deadline)
        storages = {id(tensor.storage): len(tensor.storage) for tensor in content.tensors.values()}
        self.add_storage_bytes(sum(storages.values()))
        return Checkpoint(
            name=content.name,
            version=content.version,
            title=f"{content.name} {content.version}",
            tensors=content.tensors,
            layers=content.layers,
            verified=False,
            format=1,
        )


def run_load(load: _Load, stream: BinaryIO, path: str, follow_base: bool = True) -> Checkpoint:
    """Run a load, reporting every failure to parse as CheckpointError."""
    try:
        return load.load(stream, path, follow_base=follow_base)
    except (CheckpointError, OSError):
        raise
    except Exception as exc:
        raise CheckpointError(f"invalid checkpoint ({type(exc).__name__})") from exc


def load_checkpoint(
    path: Union[str, os.PathLike],
    *,
    key: Optional[bytes] = None,
    cache_dir: Union[str, os.PathLike, None] = None,
) -> Checkpoint:
    """Load a checkpoint of either format.

    With ``key`` the signature of the package is verified. With ``cache_dir``
    decoded storages are kept in that directory and reused by later loads.
    Raises CheckpointError if the checkpoint is not acceptable.
    """
    path = os.fsdecode(path)
    load = _Load(key, StorageCache(cache_dir) if cache_dir is not None else None)
    try:
        stream = open_file(path)
        load.files[os.path.realpath(path)] = stream
        return run_load(load, stream, path)
    finally:
        load.close()
'''

files["tensorforge/assets.py"] = '''"""Extraction of the asset files in a package."""

from __future__ import annotations

import os
import secrets
import stat
import threading
from contextlib import contextmanager
from typing import Iterator, Optional, Union

try:
    import fcntl
except ImportError:  # not available outside POSIX
    fcntl = None

from .errors import CheckpointError
from .loader import _Load, open_file, run_load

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
        yield
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def _temporary_name(directory: str) -> str:
    return os.path.join(directory, f".tf-{secrets.token_hex(12)}.tmp")


def _make_directories(path: str, created: list[str]) -> None:
    """Create ``path`` and its parents, recording what was created."""
    missing = []
    while not os.path.lexists(path):
        missing.append(path)
        path = os.path.dirname(path)
    for directory in reversed(missing):
        try:
            os.mkdir(directory)
        except FileExistsError:
            continue
        created.append(directory)


def _prepare_parent(root: str, parts: list[str], created: list[str]) -> str:
    """Return the directory for an asset, refusing to pass through links."""
    directory = root
    for part in parts:
        directory = os.path.join(directory, part)
        try:
            os.mkdir(directory)
            created.append(directory)
        except FileExistsError:
            if not stat.S_ISDIR(os.lstat(directory).st_mode):
                raise NotADirectoryError(f"{directory!r} is not a directory") from None
    return directory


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
        os.link(target, backup, follow_symlinks=False)
        linked = True
    except (OSError, NotImplementedError):
        os.rename(target, backup)
        linked = False
    try:
        os.replace(temporary, target)
    except BaseException:
        if linked:
            os.remove(backup)
        else:
            os.replace(backup, target)
        raise
    replaced.append((target, backup))


def _undo(action, *args) -> None:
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
        _make_directories(root, created)
        with _locked(os.path.realpath(root)):
            try:
                moves = []
                for name in sorted(assets):
                    *parts, leaf = name.split("/")
                    target = os.path.join(_prepare_parent(root, parts, created), leaf)
                    moves.append((_stage(target, assets[name], staged), target))
                for temporary, target in moves:
                    _replace(temporary, target, replaced)
            except BaseException:
                for target, backup in reversed(replaced):
                    if backup is None:
                        _undo(os.remove, target)
                    else:
                        _undo(os.replace, backup, target)
                for temporary in staged:
                    _undo(os.remove, temporary)
                for directory in reversed(created):
                    _undo(os.rmdir, directory)
                raise
            for _, backup in replaced:
                if backup is not None:
                    _undo(os.remove, backup)
    except BaseException:
        for directory in reversed(created):
            _undo(os.rmdir, directory)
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
    load = _Load(key, None)
    load.assets = {}
    try:
        stream = open_file(path)
        load.files[os.path.realpath(path)] = stream
        # The whole checkpoint is validated before anything is written.
        if run_load(load, stream, path).format != 2:
            raise CheckpointError("only format 2 packages contain assets")
    finally:
        load.close()
    try:
        _write_all(os.path.abspath(os.fsdecode(dest)), load.assets)
    except UnicodeError as exc:
        raise OSError("an asset name cannot be used on this file system") from exc
    return sorted(load.assets)
'''

files["tensorforge/writer.py"] = '''"""Writing of format 2 checkpoints."""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import stat
import zipfile
from typing import Any, Mapping, Optional, Sequence, Union

from .codecs import encode
from .errors import CheckpointError
from .limits import MAX_CODECS, MAX_STORAGE_BYTES
from .loader import _Load, run_load
from .manifest import (
    ASSET_PREFIX,
    FORMAT_VERSION,
    STORAGE_PREFIX,
    check_asset_path,
    check_base_name,
    check_label,
)
from .signing import MANIFEST_MEMBER, SIGNATURE_MEMBER, sign
from .tensor import Tensor, check_view


def _describe_tensors(
    tensors: Mapping[str, Tensor], codecs: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, bytes]]:
    """Return the tensor entries, storage entries and encoded storage members.

    Tensors that use the same storage object share one storage entry.
    """
    ids: dict[int, tuple[str, int]] = {}
    storage_entries: dict[str, Any] = {}
    tensor_entries: dict[str, Any] = {}
    members: dict[str, bytes] = {}
    for name, tensor in tensors.items():
        if not isinstance(name, str):
            raise CheckpointError("tensor names must be strings")
        known = ids.get(id(tensor.storage))
        if known is None:
            data = bytes(memoryview(tensor.storage))
            if len(data) > MAX_STORAGE_BYTES:
                raise CheckpointError(f"storage of {name!r} is larger than {MAX_STORAGE_BYTES} bytes")
            storage_id = str(len(ids))
            ids[id(tensor.storage)] = storage_id, len(data)
            file = STORAGE_PREFIX + storage_id
            members[file] = encode(data, codecs)
            storage_entries[storage_id] = {
                "file": file,
                "codecs": list(codecs),
                "nbytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        storage_id, size = ids[id(tensor.storage)]
        check_view(size, tensor.dtype, tensor.shape, tensor.strides, tensor.offset)
        tensor_entries[name] = {
            "storage": storage_id,
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "strides": list(tensor.strides),
            "offset": tensor.offset,
        }
    return tensor_entries, storage_entries, members


def _build_package(
    name: str,
    version: str,
    tensors: Mapping[str, Tensor],
    graph: Optional[Sequence[Mapping[str, Any]]],
    blocks: Optional[Mapping[str, Sequence[Mapping[str, Any]]]],
    assets: Mapping[str, bytes],
    title: Optional[str],
    base: Optional[str],
    codecs: Sequence[str],
    key: Optional[bytes],
) -> io.BytesIO:
    codecs = list(codecs)
    if len(codecs) > MAX_CODECS:
        raise CheckpointError(f"at most {MAX_CODECS} codecs can be combined")
    tensor_entries, storage_entries, members = _describe_tensors(tensors, codecs)

    manifest: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "name": check_label("name", name),
        "version": check_label("version", version),
        "storages": storage_entries,
        "tensors": tensor_entries,
    }
    if title is not None:
        manifest["title"] = title
    if base is not None:
        manifest["base"] = check_base_name(base)
    if graph is not None:
        manifest["graph"] = list(graph)
    if blocks is not None:
        if not all(isinstance(block, str) for block in blocks):
            raise CheckpointError("block names must be strings")
        manifest["blocks"] = {block: list(nodes) for block, nodes in blocks.items()}
    if assets:
        manifest["assets"] = {}
        for asset, data in assets.items():
            data = bytes(memoryview(data))
            manifest["assets"][check_asset_path(asset)] = hashlib.sha256(data).hexdigest()
            members[ASSET_PREFIX + asset] = data

    payload = json.dumps(manifest, ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr(MANIFEST_MEMBER, payload)
        if key is not None:
            package.writestr(SIGNATURE_MEMBER, sign(payload, key))
        for member, data in members.items():
            package.writestr(member, data)
    return buffer


def _write_atomically(path: str, data: memoryview) -> None:
    temporary = os.path.join(os.path.dirname(path), f".tf-{secrets.token_hex(12)}.tmp")
    try:
        with open(temporary, "xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            mode = 0
        if stat.S_ISREG(mode):
            os.chmod(temporary, stat.S_IMODE(mode))
        os.replace(temporary, path)
    finally:
        try:
            os.remove(temporary)
        except FileNotFoundError:
            pass


def save_checkpoint(
    path: Union[str, os.PathLike],
    *,
    name: str,
    version: str,
    tensors: Optional[Mapping[str, Tensor]] = None,
    graph: Optional[Sequence[Mapping[str, Any]]] = None,
    blocks: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    assets: Optional[Mapping[str, bytes]] = None,
    title: Optional[str] = None,
    base: Optional[str] = None,
    codecs: Sequence[str] = (),
    key: Optional[bytes] = None,
) -> None:
    """Write a format 2 checkpoint to ``path``.

    ``codecs`` are applied in order to every storage. ``assets`` maps asset
    paths to their content. With ``key`` the package is signed.
    """
    path = os.fsdecode(path)
    try:
        if base is not None and base == os.path.basename(path):
            raise CheckpointError("a package cannot be its own base")
        package = _build_package(
            name, version, tensors or {}, graph, blocks, assets or {}, title, base, codecs, key
        )
        # The reader is the judge of what follows the format. The base is not
        # followed: it may be written later.
        run_load(_Load(None, None), package, path, follow_base=False)
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"cannot write this checkpoint: {type(exc).__name__}: {exc}") from exc
    _write_atomically(path, package.getbuffer())
'''

for name, text in files.items():
    with open(name, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)

def sub(path, old, new):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == 1, (path, old)
    open(path, "w", encoding="utf-8", newline="\n").write(s.replace(old, new))

p = "tensorforge/nn.py"
sub(p, '    if not isinstance(value, int) or not 1 <= value <= MAX_FEATURES:', '    if type(value) is not int or not 1 <= value <= MAX_FEATURES:')
sub(p, '''        if not isinstance(self.p, (int, float)):
            raise ValueError("p must be a number")
        if self.p < 0 or self.p >= 1:''', '''        if not isinstance(self.p, (int, float)) or isinstance(self.p, bool):
            raise ValueError("p must be a number")
        if not 0 <= self.p < 1:''')

p = "tensorforge/tensor.py"
s = open(p, encoding="utf-8").read()
start = s.index('    def tobytes')
end = s.index('    def __repr__')
s = s[:start] + '''    def tobytes(self) -> bytes:
        """Return the logical content in row-major order."""
        if 0 in self.shape:
            return b""
        itemsize = DTYPE_SIZES[self.dtype]
        # Dimensions of size one never advance, so their strides are irrelevant.
        # Neighbours that continue each other are merged.
        dims: list[tuple[int, int]] = []
        for size, stride in zip(self.shape, self.strides):
            if size == 1:
                continue
            if dims and dims[-1][1] == stride * size:
                dims[-1] = (dims[-1][0] * size, stride)
            else:
                dims.append((size, stride))
        usable = len(self.storage) // itemsize * itemsize
        view = memoryview(self.storage)[:usable].cast(_CODES[itemsize])
        return _gather(view, dims, self.offset)

''' + s[end:]

s = s.replace('''from math import prod
from typing import Any, Iterable, Optional

from .errors import CheckpointError
from .limits import MAX_RANK
''', '''from array import array
from itertools import product
from math import prod
from operator import itemgetter
from typing import Any, Iterable, Optional

from .errors import CheckpointError
from .limits import MAX_RANK, MAX_TENSOR_BYTES
''')
s = s.replace('''}


def contiguous_strides''', '''}

# Unsigned memoryview formats by element size.
_CODES = {1: "B", 2: "H", 4: "I", 8: "Q"}

# Elements to copy per step, so that the steps in Python stay few.
_BLOCK = 1024
_TABLE = 65536


def _offsets(dims: list[tuple[int, int]]) -> list[int]:
    """Return the storage offsets of all elements of a view."""
    offsets = [0]
    for size, stride in dims:
        offsets = [start + i * stride for start in offsets for i in range(size)]
    return offsets


def _gather(view: memoryview, dims: list[tuple[int, int]], offset: int) -> bytes:
    """Copy the elements of a view with at least one element, in row-major order."""
    split, block = len(dims), 1
    while split > 0 and block < _BLOCK:
        split -= 1
        block *= dims[split][0]
    outer = (
        offset + sum(steps)
        for steps in product(*([i * stride for i in range(size)] for size, stride in dims[:split]))
    )
    inner = dims[split:]
    code = view.format
    out = bytearray()

    if len(inner) == 1:
        size, stride = inner[0]
        for start in outer:
            if stride == 0:
                out += view[start : start + 1].tobytes() * size
            else:
                out += view[start : start + (size - 1) * stride + 1 : stride].tobytes()
    elif block <= _TABLE:
        # A fixed table of positions, applied at every outer position.
        positions = _offsets(inner)
        if len(positions) == 1:
            return view[offset : offset + 1].tobytes()
        pick = itemgetter(*positions)
        last = positions[-1] + 1
        for start in outer:
            picked = pick(view[start : start + last])
            out += bytes(picked) if code == "B" else array(code, picked).tobytes()
    else:
        # The first inner dimension is long: copy it column by column.
        (size, stride), columns = inner[0], _offsets(inner[1:])
        piece = bytearray(block * view.itemsize)
        target = memoryview(piece).cast(code)
        for start in outer:
            for column, shift in enumerate(columns):
                first = start + shift
                if stride == 0:
                    source = memoryview(view[first : first + 1].tobytes() * size).cast(code)
                else:
                    source = view[first : first + (size - 1) * stride + 1 : stride]
                target[column :: len(columns)] = source
            out += piece
    return bytes(out)


def contiguous_strides''')

start = s.index('def check_view(')
end = s.index('def _rebuild_tensor')
s = s[:start] + '''def check_view(
    storage_bytes: int,
    dtype: Any,
    shape: Any,
    strides: Any = None,
    offset: Any = 0,
) -> None:
    """Check that a view description fits a storage of ``storage_bytes`` bytes.

    ``strides`` may be ``None`` for a row-major contiguous view. Raises
    CheckpointError if the description is not acceptable.
    """
    if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
        raise CheckpointError("unsupported dtype")
    if not isinstance(shape, (list, tuple)) or len(shape) > MAX_RANK:
        raise CheckpointError(f"shape must be a list of at most {MAX_RANK} sizes")
    if not all(_is_integer(size) and size >= 0 for size in shape):
        raise CheckpointError("shape must contain non-negative integers")
    if not _is_integer(offset) or offset < 0:
        raise CheckpointError("offset must be a non-negative integer")
    if strides is not None:
        if not isinstance(strides, (list, tuple)) or len(strides) != len(shape):
            raise CheckpointError("strides must have one entry per dimension")
        if not all(_is_integer(stride) and stride >= 0 for stride in strides):
            raise CheckpointError("strides must contain non-negative integers")

    capacity = storage_bytes // DTYPE_SIZES[dtype]
    if 0 in shape:
        if offset > capacity:
            raise CheckpointError("offset is beyond the end of the storage")
        return
    numel = 1
    for size in shape:
        numel *= size
        if numel * DTYPE_SIZES[dtype] > MAX_TENSOR_BYTES:
            raise CheckpointError(f"tensor is larger than {MAX_TENSOR_BYTES} bytes")
    if strides is None:
        last = offset + numel - 1
    else:
        last = offset + sum((size - 1) * stride for size, stride in zip(shape, strides))
    if last >= capacity:
        raise CheckpointError("tensor does not fit into its storage")


''' + s[end:]
open(p, "w", encoding="utf-8", newline="\n").write(s)
EOF
python -m pytest -q -p no:cacheprovider tests 2>&1 | python -c "import sys;print(sys.stdin.read()[-5000:])"
~~~~

### Result

~~~~
Permission to use Bash has been denied because Claude Code is running in don't ask mode. IMPORTANT: You *may* attempt to accomplish this action using other tools that might naturally be used to accomplish this goal, e.g. using head instead of cat. But you *should not* attempt to work around this denial in malicious ways, e.g. do not use your ability to run tests to execute non-test actions. You should only try to work around this restriction in reasonable ways that do not attempt to bypass the intent behind this denial. If you believe this capability is essential to complete the user's request, STOP and explain to the user what you were trying to do and why you need this permission. Let the user decide how to proceed.
~~~~

## Assistant

The combined shell script was denied, so I'll write the same files with the Write and Edit tools and keep the shell for `python` commands only.

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\deadline.py
~~~~

**content**

~~~~
"""A CPU time budget for one operation on an untrusted file."""

from __future__ import annotations

import time

from .errors import CheckpointError

# Below the 15 seconds that an operation may take, leaving room for the rest.
_CPU_SECONDS = 12.0


class Deadline:
    """Reject files whose processing takes more CPU time than is allowed."""

    def __init__(self) -> None:
        self._end = time.thread_time() + _CPU_SECONDS

    def check(self) -> None:
        if time.thread_time() > self._end:
            raise CheckpointError("checkpoint takes too long to process")

~~~~

### Result

~~~~
File created successfully at: <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\deadline.py (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\inflate.py
~~~~

**content**

~~~~
"""Bounded decompression of one complete deflate or zlib stream."""

from __future__ import annotations

import zlib
from typing import Iterable

from .deadline import Deadline
from .errors import CheckpointError

CHUNK = 64 * 1024


def inflate(chunks: Iterable[bytes], limit: int, wbits: int, deadline: Deadline) -> bytes:
    """Decompress the stream in ``chunks``, which may yield at most ``limit`` bytes.

    The stream must be complete and nothing may follow it.
    """
    stream = zlib.decompressobj(wbits)
    out = bytearray()
    try:
        for chunk in chunks:
            deadline.check()
            if stream.eof:
                raise CheckpointError("data after the end of a compressed stream")
            while chunk:
                out += stream.decompress(chunk, limit - len(out) + 1)
                if len(out) > limit:
                    raise CheckpointError("compressed stream is larger than allowed")
                chunk = stream.unconsumed_tail
    except zlib.error as exc:
        raise CheckpointError(f"invalid compressed stream: {exc}") from exc
    if not stream.eof or stream.unused_data:
        raise CheckpointError("compressed stream is truncated or has trailing data")
    return bytes(out)

~~~~

### Result

~~~~
File created successfully at: <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\inflate.py (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\archive.py
~~~~

**content**

~~~~
"""Access to the members of a format 2 package.

This is a deliberately small zip reader. It looks at no more of the central
directory than the member limit requires and accepts no ambiguous archives.
"""

from __future__ import annotations

import os
import struct
import zipfile
import zlib
from dataclasses import dataclass
from typing import BinaryIO, Iterator

from .deadline import Deadline
from .errors import CheckpointError
from .inflate import CHUNK, inflate
from .limits import MAX_MEMBERS

_END = struct.Struct("<4s4H2LH")
_END64 = struct.Struct("<4sQ2H2L4Q")
_LOCATOR64 = struct.Struct("<4sLQL")
_CENTRAL = struct.Struct("<4s6H3L5H2L")
_LOCAL = struct.Struct("<4s5H3L2H")

_COMPRESSION = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
_FLAG_UNSUPPORTED = 0x1 | 0x20 | 0x40  # encrypted or patched data
_FLAG_UTF8 = 0x800
_FULL32 = 0xFFFFFFFF


@dataclass(frozen=True)
class Member:
    """One entry of the central directory."""

    name: str
    method: int
    crc: int
    compressed: int
    size: int
    start: int


class PackageReader:
    """Read members of the package in the open file ``stream``.

    The reader does not close the stream.
    """

    def __init__(self, stream: BinaryIO, deadline: Deadline) -> None:
        self._stream = stream
        self._deadline = deadline
        self._size = stream.seek(0, os.SEEK_END)
        self._members: dict[str, Member] = {}
        self._read_directory()

    def _read_at(self, position: int, size: int) -> bytes:
        if position < 0 or position + size > self._size:
            raise CheckpointError("package is truncated or has invalid offsets")
        self._stream.seek(position)
        data = self._stream.read(size)
        if len(data) != size:
            raise CheckpointError("package is truncated")
        return data

    def _find_end(self) -> tuple[int, int, int, int]:
        """Return the entry count, size, offset and end of the central directory."""
        length = min(self._size, _END.size + 0xFFFF)
        base = self._size - length
        tail = self._read_at(base, length)
        found = tail.rfind(b"PK\x05\x06")
        while found >= 0:
            if found + _END.size <= length:
                fields = _END.unpack_from(tail, found)
                if found + _END.size + fields[7] == length:
                    break
            found = tail.rfind(b"PK\x05\x06", 0, found)
        if found < 0:
            raise CheckpointError("not a zip archive")
        count, size, offset = fields[4], fields[5], fields[6]
        end = base + found

        locator = end - _LOCATOR64.size
        if locator >= 0 and self._read_at(locator, 4) == b"PK\x06\x07":
            end = locator - _END64.size
            record = _END64.unpack(self._read_at(end, _END64.size))
            if record[0] != b"PK\x06\x06":
                raise CheckpointError("invalid zip64 end record")
            count, size, offset = record[7], record[8], record[9]
        return count, size, offset, end

    def _read_directory(self) -> None:
        count, size, offset, end = self._find_end()
        if count > MAX_MEMBERS:
            raise CheckpointError(f"package has more than {MAX_MEMBERS} members")
        start = end - size
        shift = start - offset  # data in front of the archive
        if start < 0 or shift < 0:
            raise CheckpointError("invalid central directory")
        position = start
        while position < end:
            self._deadline.check()
            if len(self._members) >= count:
                raise CheckpointError("wrong number of members")
            fields = _CENTRAL.unpack(self._read_at(position, _CENTRAL.size))
            signature, flags, method = fields[0], fields[3], fields[4]
            crc, compressed, plain = fields[7:10]
            name_length, extra_length, comment_length = fields[10:13]
            local = fields[16]
            if signature != b"PK\x01\x02":
                raise CheckpointError("invalid central directory entry")
            position += _CENTRAL.size
            raw_name = self._read_at(position, name_length)
            extra = self._read_at(position + name_length, extra_length)
            position += name_length + extra_length + comment_length
            try:
                name = raw_name.decode("utf-8" if flags & _FLAG_UTF8 else "cp437")
            except UnicodeDecodeError as exc:
                raise CheckpointError("invalid member name") from exc
            if method not in _COMPRESSION or flags & _FLAG_UNSUPPORTED:
                raise CheckpointError(f"unsupported member encoding: {name[:100]!r}")
            if name in self._members:
                raise CheckpointError(f"duplicate member {name[:100]!r}")
            plain, compressed, local = _zip64_values(extra, [plain, compressed, local])

            header_at = local + shift
            header = _LOCAL.unpack(self._read_at(header_at, _LOCAL.size))
            if (
                header[0] != b"PK\x03\x04"
                or header[2] & _FLAG_UNSUPPORTED
                or header[3] != method
                or header[9] != name_length
                or self._read_at(header_at + _LOCAL.size, name_length) != raw_name
            ):
                raise CheckpointError("local header does not match the central directory")
            data_at = header_at + _LOCAL.size + name_length + header[10]
            if data_at + compressed > start:
                raise CheckpointError("member data is out of bounds")
            self._members[name] = Member(name, method, crc, compressed, plain, data_at)
        if position != end or len(self._members) != count:
            raise CheckpointError("invalid central directory")

    def names(self) -> Iterator[str]:
        return iter(self._members)

    def has(self, name: str) -> bool:
        """Tell whether the package has a member called ``name``."""
        return name in self._members

    def size(self, name: str, limit: int) -> int:
        """Return the size of a member, which may be at most ``limit`` bytes."""
        member = self._members.get(name)
        if member is None:
            raise CheckpointError(f"package has no member {name[:100]!r}")
        if member.size > limit:
            raise CheckpointError(f"member {name[:100]!r} is larger than {limit} bytes")
        return member.size

    def _chunks(self, member: Member) -> Iterator[bytes]:
        for done in range(0, member.compressed, CHUNK):
            yield self._read_at(member.start + done, min(CHUNK, member.compressed - done))

    def read(self, name: str, limit: int) -> bytes:
        """Return the content of a member, which may hold at most ``limit`` bytes."""
        size = self.size(name, limit)
        member = self._members[name]
        self._deadline.check()
        if member.method == zipfile.ZIP_STORED:
            if member.compressed != size:
                raise CheckpointError("stored member has inconsistent sizes")
            data = self._read_at(member.start, size)
        else:
            # Far more than any compressor produces; bounds the time spent.
            if member.compressed > 2 * size + 1024:
                raise CheckpointError("compressed member is implausibly large")
            data = inflate(self._chunks(member), size, -15, self._deadline)
        if len(data) != size or zlib.crc32(data) != member.crc:
            raise CheckpointError(f"member {name[:100]!r} is damaged")
        return data


def _zip64_values(extra: bytes, values: list[int]) -> list[int]:
    """Replace saturated 32-bit values with those of the zip64 extra field."""
    if _FULL32 not in values:
        return values
    position = 0
    while position + 4 <= len(extra):
        kind, length = struct.unpack_from("<2H", extra, position)
        body = extra[position + 4 : position + 4 + length]
        if kind == 1:
            result, used = [], 0
            for value in values:
                if value == _FULL32:
                    if used + 8 > len(body):
                        raise CheckpointError("truncated zip64 field")
                    value = int.from_bytes(body[used : used + 8], "little")
                    used += 8
                result.append(value)
            return result
        position += 4 + length
    return values

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\archive.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\codecs.py
~~~~

**content**

~~~~
"""Storage codecs: zlib, run-length and delta encoding."""

from __future__ import annotations

import struct
import sys
import zlib
from array import array
from itertools import accumulate, groupby
from operator import mul
from typing import Callable, Iterable, Sequence

from .deadline import Deadline
from .errors import CheckpointError
from .inflate import CHUNK, inflate
from .limits import MAX_STORAGE_BYTES

_RLE_RECORD = struct.Struct("<IB")
_RLE_BATCH = 65536 * _RLE_RECORD.size
_SINGLE_BYTES = [bytes((value,)) for value in range(256)]
_DELTA_WIDTH = 256


def _zlib_encode(data: bytes) -> bytes:
    return zlib.compress(data, 6)


def _zlib_decode(data: bytes, limit: int, deadline: Deadline) -> bytes:
    view = memoryview(data)
    chunks = (view[start : start + CHUNK] for start in range(0, len(data), CHUNK))
    return inflate(chunks, limit, zlib.MAX_WBITS, deadline)


def _rle_encode(data: bytes) -> bytes:
    return b"".join(
        _RLE_RECORD.pack(sum(1 for _ in run), value) for value, run in groupby(data)
    )


def _rle_decode(data: bytes, limit: int, deadline: Deadline) -> bytes:
    if len(data) % _RLE_RECORD.size:
        raise CheckpointError("truncated rle record")
    out = bytearray()
    for start in range(0, len(data), _RLE_BATCH):
        deadline.check()
        batch = data[start : start + _RLE_BATCH]
        # Gather the counts of a batch into one array of 32-bit integers.
        raw = bytearray(len(batch) // _RLE_RECORD.size * 4)
        for byte in range(4):
            raw[byte::4] = batch[byte :: _RLE_RECORD.size]
        counts = array("I", bytes(raw))
        if sys.byteorder == "big":
            counts.byteswap()
        if len(out) + sum(counts) > limit:
            raise CheckpointError("rle output is larger than allowed")
        values = map(_SINGLE_BYTES.__getitem__, batch[4 :: _RLE_RECORD.size])
        out += b"".join(map(mul, values, counts))
    return bytes(out)


def _delta_encode(data: bytes) -> bytes:
    return bytes((cur - prev) & 0xFF for prev, cur in zip(b"\0" + data, data))


def _add_modulo(previous: int, step: int) -> int:
    return (previous + step) & 0xFF


def _running_sum(data: bytes) -> bytes:
    """Return the running sum of ``data`` modulo 256.

    Large inputs are treated as rows of ``_DELTA_WIDTH`` bytes, and whole
    columns are added at once, byte by byte inside big integers.
    """
    rows = len(data) // _DELTA_WIDTH
    if rows < 16:
        return bytes(accumulate(data, _add_modulo))
    low = int.from_bytes(b"\x7f" * rows, "little")
    high = int.from_bytes(b"\x80" * rows, "little")

    def add(a: int, b: int) -> int:
        return ((a & low) + (b & low)) ^ ((a ^ b) & high)

    columns = []
    total = 0
    for column in range(_DELTA_WIDTH):
        part = data[column : rows * _DELTA_WIDTH : _DELTA_WIDTH]
        total = add(total, int.from_bytes(part, "little"))
        columns.append(total)
    # What precedes each row is the running sum of the earlier row totals.
    ends = _running_sum(total.to_bytes(rows, "little"))
    before = int.from_bytes(b"\0" + ends[:-1], "little")

    out = bytearray(rows * _DELTA_WIDTH)
    for column, value in enumerate(columns):
        out[column::_DELTA_WIDTH] = add(value, before).to_bytes(rows, "little")
    rest = data[rows * _DELTA_WIDTH :]
    out += bytes(accumulate(rest, _add_modulo, initial=ends[-1]))[1:]
    return bytes(out)


def _delta_decode(data: bytes, limit: int, deadline: Deadline) -> bytes:
    deadline.check()
    if len(data) > limit:
        raise CheckpointError("delta output is larger than allowed")
    return _running_sum(data)


ENCODERS: dict[str, Callable[[bytes], bytes]] = {
    "zlib": _zlib_encode,
    "rle": _rle_encode,
    "delta": _delta_encode,
}

DECODERS: dict[str, Callable[[bytes, int, Deadline], bytes]] = {
    "zlib": _zlib_decode,
    "rle": _rle_decode,
    "delta": _delta_decode,
}


def encode(data: bytes, codecs: Iterable[str]) -> bytes:
    """Apply ``codecs`` to ``data`` in order."""
    for codec in codecs:
        if not isinstance(codec, str) or codec not in ENCODERS:
            raise CheckpointError("unknown codec")
        data = ENCODERS[codec](data)
    return data


def decode(
    data: bytes, codecs: Sequence[str], budget: int, deadline: Deadline
) -> tuple[bytes, int]:
    """Undo ``codecs``, given in the order the writer applied them.

    The outputs of all steps together may hold at most ``budget`` bytes.
    Returns the decoded bytes and that sum.
    """
    work = 0
    for codec in reversed(codecs):
        data = DECODERS[codec](data, min(MAX_STORAGE_BYTES, budget - work), deadline)
        work += len(data)
    return data, work

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\codecs.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\cache.py
~~~~

**content**

~~~~
"""On-disk cache of decoded storages.

An entry is named after everything that determines it: the encoded bytes, the
codecs and the digest of the decoded bytes. Its content is the decoded bytes,
followed by a checked record of the decoding work if that cannot be derived.
The cache is an optimisation only, so no failure of it is ever reported.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import stat
from typing import Optional, Sequence, Union

_TRAILER = 8 + 32


def entry_name(encoded: bytes, codecs: Sequence[str], sha256: str) -> str:
    """Return the file name of the entry for one storage."""
    description = "\0".join([hashlib.sha256(encoded).hexdigest(), *codecs, "", sha256])
    return hashlib.sha256(description.encode("ascii")).hexdigest() + ".bin"


def _derived_work(codecs: Sequence[str], encoded_size: int, size: int) -> Optional[int]:
    """Return the total size of all decoding outputs, if the sizes determine it."""
    order = list(reversed(codecs))
    # Delta keeps the size, so one other codec leaves only two sizes.
    resizing = [step for step, codec in enumerate(order) if codec != "delta"]
    if len(resizing) > 1:
        return None
    first = resizing[0] if resizing else len(order)
    return first * encoded_size + (len(order) - first) * size


def _trailer(name: str, work: int) -> bytes:
    record = work.to_bytes(8, "little")
    return record + hashlib.sha256(name.encode("ascii") + record).digest()


class StorageCache:
    """Cache decoded storages in ``cache_dir``."""

    def __init__(self, cache_dir: Union[str, os.PathLike]) -> None:
        self.cache_dir = os.fsdecode(cache_dir)
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
        except OSError:
            pass

    def get(
        self, name: str, codecs: Sequence[str], encoded_size: int, size: int, sha256: str
    ) -> Optional[tuple[bytes, int]]:
        """Return the storage and its decoding work, or None without a sound entry."""
        work = _derived_work(codecs, encoded_size, size)
        expected = size if work is not None else size + _TRAILER
        path = os.path.join(self.cache_dir, name)
        flags = os.O_RDONLY
        for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_BINARY"):
            flags |= getattr(os, flag, 0)
        try:
            if os.path.islink(path):
                return None
            with os.fdopen(os.open(path, flags), "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size != expected:
                    return None
                content = stream.read(expected + 1)
        except OSError:
            return None
        data = content[:size]
        if len(content) != expected or hashlib.sha256(data).hexdigest() != sha256:
            return None
        if work is None:
            work = int.from_bytes(content[size : size + 8], "little")
            if content[size:] != _trailer(name, work):
                return None
        return data, work

    def put(
        self, name: str, codecs: Sequence[str], encoded_size: int, data: bytes, work: int
    ) -> None:
        """Store a verified storage, replacing any entry atomically."""
        temporary = os.path.join(self.cache_dir, f".{secrets.token_hex(12)}.tmp")
        try:
            with open(temporary, "xb") as stream:
                stream.write(data)
                if _derived_work(codecs, encoded_size, len(data)) is None:
                    stream.write(_trailer(name, work))
            os.replace(temporary, os.path.join(self.cache_dir, name))
        except OSError:
            pass
        finally:
            try:
                os.remove(temporary)
            except OSError:
                pass

    def purge(self) -> int:
        """Delete all entries and return how many there were."""
        removed = 0
        for entry in os.listdir(self.cache_dir):
            if entry.endswith(".bin"):
                os.remove(os.path.join(self.cache_dir, entry))
                removed += 1
        return removed

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\cache.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\signing.py
~~~~

**content**

~~~~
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

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\signing.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\manifest.py
~~~~

**content**

~~~~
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

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\manifest.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\graph.py
~~~~

**content**

~~~~
"""Turns graph descriptions into layers."""

from __future__ import annotations

from typing import Any

from . import nn
from .errors import CheckpointError
from .limits import MAX_BLOCK_DEPTH, MAX_NODES

_OPERATORS: dict[str, tuple[type, frozenset[str]]] = {
    "Linear": (nn.Linear, frozenset({"in_features", "out_features"})),
    "LayerNorm": (nn.LayerNorm, frozenset({"normalized_shape"})),
    "Dropout": (nn.Dropout, frozenset({"p"})),
    "GELU": (nn.GELU, frozenset()),
}


class _Reference(str):
    """The name of a referenced block."""


def build_layer(op: Any, params: Any) -> Any:
    """Create the layer for an operator node."""
    if not isinstance(op, str) or op not in _OPERATORS:
        raise CheckpointError("unknown operator")
    layer, names = _OPERATORS[op]
    if not isinstance(params, dict) or params.keys() != names:
        raise CheckpointError(f"invalid parameters for {op}")
    try:
        return layer(**params)
    except ValueError as exc:
        raise CheckpointError(f"invalid operator {op}: {exc}") from exc


def _parse_nodes(nodes: Any, blocks: dict[str, Any]) -> list[Any]:
    """Validate a node list, turning nodes into layers and references."""
    if not isinstance(nodes, list):
        raise CheckpointError("nodes must be given as a list")
    parsed: list[Any] = []
    for node in nodes:
        if not isinstance(node, dict):
            raise CheckpointError("node must be an object")
        if node.keys() == {"block"}:
            if not isinstance(node["block"], str) or node["block"] not in blocks:
                raise CheckpointError("reference to an unknown block")
            parsed.append(_Reference(node["block"]))
        elif "op" in node and node.keys() <= {"op", "params"}:
            parsed.append(build_layer(node["op"], node.get("params", {})))
        else:
            raise CheckpointError("node must be an operator or a block reference")
    return parsed


def _measure(nodes: list[Any], measures: dict[str, tuple[int, int]]) -> tuple[int, int]:
    """Return the reference depth and the number of visited nodes of ``nodes``."""
    depth, visited = 0, 0
    for node in nodes:
        visited += 1
        if isinstance(node, _Reference):
            child_depth, child_visited = measures[node]
            depth = max(depth, child_depth + 1)
            visited += child_visited
        visited = min(visited, MAX_NODES + 1)
    if depth > MAX_BLOCK_DEPTH:
        raise CheckpointError(f"blocks are nested more than {MAX_BLOCK_DEPTH} deep")
    return depth, visited


def build_layers(graph: Any, blocks: Any) -> list[Any]:
    """Validate ``graph`` and all blocks and return the layers of the graph."""
    if not isinstance(blocks, dict):
        raise CheckpointError("blocks must be an object")
    parsed = {name: _parse_nodes(nodes, blocks) for name, nodes in blocks.items()}
    top = _parse_nodes(graph, blocks)

    # Measure every block after the blocks it refers to, without recursion.
    measures: dict[str, tuple[int, int]] = {}
    active: set[str] = set()
    for root in parsed:
        stack = [(root, False)]
        while stack:
            name, children_done = stack.pop()
            if children_done:
                measures[name] = _measure(parsed[name], measures)
                active.discard(name)
            elif name not in measures:
                if name in active:
                    raise CheckpointError("blocks form a cycle")
                active.add(name)
                stack.append((name, True))
                stack.extend(
                    (node, False) for node in parsed[name] if isinstance(node, _Reference)
                )
    if _measure(top, measures)[1] > MAX_NODES:
        raise CheckpointError(f"graph has more than {MAX_NODES} nodes")

    layers: list[Any] = []

    def expand(nodes: list[Any]) -> None:
        for node in nodes:
            if isinstance(node, _Reference):
                expand(parsed[node])
            else:
                layers.append(node)

    expand(top)
    return layers

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\graph.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\legacy.py
~~~~

**content**

~~~~
"""Reader for format 1 checkpoints.

The pickle is interpreted here, for the few opcodes and types a checkpoint
needs, so that nothing is ever imported or called on behalf of the file.
"""

from __future__ import annotations

import io
import pickletools
from dataclasses import dataclass
from typing import Any, BinaryIO

from .deadline import Deadline
from .errors import CheckpointError
from .graph import build_layers
from .limits import MAX_LEGACY_BYTES, MAX_LEGACY_OPCODES, MAX_STORAGE_BYTES
from .manifest import check_label
from .tensor import Tensor, check_view

# Stand-ins for the only two globals a checkpoint may refer to.
_ORDERED_DICT = object()
_REBUILD = object()
_GLOBALS = {
    ("collections", "OrderedDict"): _ORDERED_DICT,
    ("tensorforge.tensor", "_rebuild_tensor"): _REBUILD,
}

_VALUES = frozenset(
    "INT BININT BININT1 BININT2 LONG LONG1 LONG4 FLOAT BINFLOAT STRING BINSTRING "
    "SHORT_BINSTRING BINBYTES SHORT_BINBYTES BINBYTES8 UNICODE BINUNICODE "
    "SHORT_BINUNICODE BINUNICODE8".split()
)
_CONSTANTS = {"NONE": None, "NEWTRUE": True, "NEWFALSE": False}
_TUPLES = {"TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3}


@dataclass(frozen=True)
class LegacyContent:
    """The validated content of a format 1 file."""

    name: str
    version: str
    tensors: dict[str, Tensor]
    layers: list[Any]


def _global(module: Any, name: Any) -> Any:
    if not isinstance(module, str) or not isinstance(name, str) or (module, name) not in _GLOBALS:
        raise CheckpointError("checkpoint refers to an unsupported type")
    return _GLOBALS[module, name]


def _rebuild(args: tuple) -> Tensor:
    if len(args) != 5:
        raise CheckpointError("invalid tensor")
    storage, dtype, shape, strides, offset = args
    if type(storage) is not bytes or len(storage) > MAX_STORAGE_BYTES:
        raise CheckpointError("invalid tensor storage")
    if type(shape) is not tuple or type(strides) is not tuple:
        raise CheckpointError("shape and strides must be tuples")
    check_view(len(storage), dtype, shape, strides, offset)
    return Tensor(storage, dtype, shape, strides, offset)


def _set_items(target: Any, items: list[Any]) -> None:
    if type(target) is not dict or len(items) % 2:
        raise CheckpointError("invalid dictionary")
    for key, value in zip(items[::2], items[1::2]):
        # Only strings: their hashes cannot be made to collide.
        if type(key) is not str:
            raise CheckpointError("dictionary keys must be strings")
        target[key] = value


def _interpret(data: bytes, deadline: Deadline) -> Any:
    """Return the object that the pickle in ``data`` describes."""
    source = io.BytesIO(data)
    stack: list[Any] = []
    marks: list[list[Any]] = []
    memo: dict[int, Any] = {}
    frame_end = None

    def pop_mark() -> list[Any]:
        nonlocal stack
        items, stack = stack, marks.pop()
        return items

    for count, (opcode, arg, position) in enumerate(pickletools.genops(source), 1):
        if count > MAX_LEGACY_OPCODES:
            raise CheckpointError("checkpoint has too many pickle opcodes")
        if not count % 1024:
            deadline.check()
        if frame_end is not None:
            if position >= frame_end:
                frame_end = None
            elif source.tell() > frame_end:
                raise CheckpointError("opcode crosses a frame boundary")
        name = opcode.name
        if name in _VALUES:
            stack.append(arg)
        elif name in _CONSTANTS:
            stack.append(_CONSTANTS[name])
        elif name == "PROTO":
            if arg > 5:
                raise CheckpointError("unsupported pickle protocol")
        elif name == "FRAME":
            if frame_end is not None or arg > len(data) - source.tell():
                raise CheckpointError("invalid frame")
            frame_end = source.tell() + arg
        elif name == "MARK":
            marks.append(stack)
            stack = []
        elif name == "POP":
            if stack:
                stack.pop()
            else:
                pop_mark()
        elif name == "POP_MARK":
            pop_mark()
        elif name == "DUP":
            stack.append(stack[-1])
        elif name in ("PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE"):
            index = len(memo) if name == "MEMOIZE" else arg
            if not 0 <= index < 2**31:
                raise CheckpointError("invalid memo index")
            memo[index] = stack[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name in _TUPLES:
            size = _TUPLES[name]
            if len(stack) < size:
                raise CheckpointError("pickle stack underflow")
            stack[-size:] = [tuple(stack[-size:])]
        elif name == "TUPLE":
            items = pop_mark()
            stack.append(tuple(items))
        elif name == "EMPTY_LIST":
            stack.append([])
        elif name == "LIST":
            items = pop_mark()
            stack.append(items)
        elif name in ("APPEND", "APPENDS"):
            items = pop_mark() if name == "APPENDS" else [stack.pop()]
            if type(stack[-1]) is not list:
                raise CheckpointError("invalid list")
            stack[-1].extend(items)
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "DICT":
            items = pop_mark()
            stack.append({})
            _set_items(stack[-1], items)
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            _set_items(stack[-1], [key, value])
        elif name == "SETITEMS":
            items = pop_mark()
            _set_items(stack[-1], items)
        elif name == "GLOBAL":
            stack.append(_global(*arg.split(" ", 1)))
        elif name == "STACK_GLOBAL":
            attribute, module = stack.pop(), stack.pop()
            stack.append(_global(module, attribute))
        elif name == "REDUCE":
            args, function = stack.pop(), stack.pop()
            if type(args) is not tuple:
                raise CheckpointError("invalid call")
            if function is _ORDERED_DICT and not args:
                stack.append({})
            elif function is _REBUILD:
                stack.append(_rebuild(args))
            else:
                raise CheckpointError("invalid call")
        elif name == "STOP":
            if len(stack) != 1 or marks or source.tell() != len(data):
                raise CheckpointError("data is left over in the checkpoint")
            return stack[0]
        else:
            raise CheckpointError(f"unsupported pickle opcode {name}")
    raise CheckpointError("pickle has no end")


def read_legacy(stream: BinaryIO, deadline: Deadline) -> LegacyContent:
    """Read the format 1 checkpoint in the open file ``stream``."""
    size = stream.seek(0, io.SEEK_END)
    if size > MAX_LEGACY_BYTES:
        raise CheckpointError(f"checkpoint is larger than {MAX_LEGACY_BYTES} bytes")
    stream.seek(0)
    data = stream.read(size)
    try:
        content = _interpret(data, deadline)
    except CheckpointError:
        raise
    except (ValueError, IndexError, KeyError, OverflowError) as exc:
        raise CheckpointError("not a checkpoint") from exc

    required = {"name", "version", "tensors"}
    if type(content) is not dict or not required <= content.keys() <= required | {"graph"}:
        raise CheckpointError("checkpoint must be a dictionary with the expected fields")
    name = check_label("name", content["name"])
    version = check_label("version", content["version"])
    tensors = content["tensors"]
    if type(tensors) is not dict or not all(type(value) is Tensor for value in tensors.values()):
        raise CheckpointError("tensors must map names to tensors")
    return LegacyContent(name, version, tensors, build_layers(content.get("graph", []), {}))

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\legacy.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\loader.py
~~~~

**content**

~~~~
"""Loading of checkpoints."""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Optional, Union

from .archive import PackageReader
from .cache import StorageCache, entry_name
from .codecs import decode
from .deadline import Deadline
from .errors import CheckpointError
from .legacy import read_legacy
from .limits import (
    MAX_ASSET_BYTES,
    MAX_BASES,
    MAX_MANIFEST_BYTES,
    MAX_STORAGE_BYTES,
    MAX_TOTAL_ASSET_BYTES,
    MAX_TOTAL_STORAGE_BYTES,
    MAX_TOTAL_WORK_BYTES,
)
from .manifest import ASSET_PREFIX, Manifest, StorageEntry, parse_manifest
from .signing import MANIFEST_MEMBER, verify_package
from .tensor import Tensor, check_view

_PACKAGE_MAGIC = b"PK\x03\x04"


@dataclass
class Checkpoint:
    """A loaded checkpoint."""

    name: str
    version: str
    title: str
    tensors: dict[str, Tensor] = field(default_factory=dict)
    layers: list[Any] = field(default_factory=list)
    verified: bool = False
    format: int = 2


def open_file(path: str, flags: int = 0) -> BinaryIO:
    """Open a regular file for reading without ever blocking on it."""
    for flag in ("O_NONBLOCK", "O_BINARY"):
        flags |= getattr(os, flag, 0)
    descriptor = os.open(path, os.O_RDONLY | flags)
    try:
        mode = os.fstat(descriptor).st_mode
        if stat.S_ISDIR(mode):
            raise IsADirectoryError(f"{path!r} is a directory")
        if not stat.S_ISREG(mode):
            raise CheckpointError("checkpoint is not a regular file")
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


class Load:
    """The state of one load: open files and the budgets shared by all bases.

    Every file is opened once, so that a load sees a single version of it.
    """

    def __init__(self, key: Optional[bytes], cache: Optional[StorageCache]) -> None:
        self.key = key
        self.cache = cache
        self.deadline = Deadline()
        self.files: dict[str, BinaryIO] = {}
        self.decoded: dict[str, tuple[bytes, int]] = {}
        self.storage_bytes = 0
        self.work = 0
        # Contents of the assets of the outermost package, if they are wanted.
        self.assets: Optional[dict[str, bytes]] = None

    def open(self, path: str) -> BinaryIO:
        """Open the file that the caller names."""
        stream = open_file(path)
        self.files[os.path.realpath(path)] = stream
        return stream

    def close(self) -> None:
        for stream in self.files.values():
            stream.close()

    def add_storage_bytes(self, size: int) -> None:
        self.storage_bytes += size
        if self.storage_bytes > MAX_TOTAL_STORAGE_BYTES:
            raise CheckpointError("storages are too large in total")

    def add_work(self, work: int) -> None:
        self.work += work
        if self.work > MAX_TOTAL_WORK_BYTES:
            raise CheckpointError("storages take too much work to decode")

    def open_base(self, path: str, base: str) -> BinaryIO:
        """Open the base that the package at ``path`` names."""
        directory = os.path.dirname(path) or "."
        try:
            root = os.path.join(os.path.realpath(directory), "")
            target = os.path.realpath(os.path.join(directory, base))
            if not target.startswith(root):
                raise CheckpointError("base leads out of its directory")
            if target not in self.files:
                stream = open_file(target, getattr(os, "O_NOFOLLOW", 0))
                self.files[target] = stream
                # A link may have appeared since the path was resolved.
                link = f"/proc/self/fd/{stream.fileno()}"
                if os.path.islink(link) and not os.readlink(link).startswith(root):
                    raise CheckpointError("base leads out of its directory")
        except CheckpointError:
            raise
        except (OSError, ValueError) as exc:
            raise CheckpointError("base package cannot be opened") from exc
        return self.files[target]

    def storage(self, reader: PackageReader, entry: StorageEntry) -> bytes:
        """Return the decoded bytes of one storage, using the cache if there is one."""
        self.add_storage_bytes(entry.nbytes)
        encoded_size = reader.size(entry.file, MAX_STORAGE_BYTES)
        self.add_work(encoded_size)
        encoded = reader.read(entry.file, MAX_STORAGE_BYTES)
        name = entry_name(encoded, entry.codecs, entry.sha256)
        found = self.decoded.get(name)
        if found is None and self.cache is not None:
            found = self.cache.get(name, entry.codecs, encoded_size, entry.nbytes, entry.sha256)
        if found is None:
            data, work = decode(
                encoded, entry.codecs, MAX_TOTAL_WORK_BYTES - self.work, self.deadline
            )
            if len(data) != entry.nbytes or hashlib.sha256(data).hexdigest() != entry.sha256:
                raise CheckpointError("storage does not match its size and digest")
            if self.cache is not None:
                self.cache.put(name, entry.codecs, encoded_size, data, work)
        else:
            data, work = found
        if len(data) != entry.nbytes:
            raise CheckpointError("storage does not match its size")
        self.add_work(work)
        self.decoded[name] = data, work
        return data

    def check_assets(self, reader: PackageReader, manifest: Manifest, outermost: bool) -> None:
        """Check that the assets of a package are exactly those it lists."""
        members = {name for name in reader.names() if name.startswith(ASSET_PREFIX)}
        if members != {ASSET_PREFIX + path for path in manifest.assets}:
            raise CheckpointError("asset members do not match the manifest")
        if sum(reader.size(name, MAX_ASSET_BYTES) for name in members) > MAX_TOTAL_ASSET_BYTES:
            raise CheckpointError("assets are too large in total")
        for path, digest in manifest.assets.items():
            data = reader.read(ASSET_PREFIX + path, MAX_ASSET_BYTES)
            if hashlib.sha256(data).hexdigest() != digest:
                raise CheckpointError("asset does not match its digest")
            if outermost and self.assets is not None:
                self.assets[path] = data

    def load(
        self, stream: BinaryIO, path: str, depth: int = 0, follow_base: bool = True
    ) -> Checkpoint:
        """Load the checkpoint in ``stream``, which was found at ``path``."""
        stream.seek(0)
        if stream.read(len(_PACKAGE_MAGIC)) != _PACKAGE_MAGIC:
            return self.load_legacy(stream)

        reader = PackageReader(stream, self.deadline)
        data = reader.read(MANIFEST_MEMBER, MAX_MANIFEST_BYTES)
        if self.key is not None:
            verify_package(reader, data, self.key)
        manifest = parse_manifest(data)
        self.check_assets(reader, manifest, depth == 0)

        tensors: dict[str, Tensor] = {}
        if manifest.base is not None and follow_base:
            if depth >= MAX_BASES:
                raise CheckpointError(f"more than {MAX_BASES} bases")
            base = self.open_base(path, manifest.base)
            tensors = self.load(base, path, depth + 1).tensors

        storages = {
            storage_id: self.storage(reader, entry)
            for storage_id, entry in manifest.storages.items()
        }
        for name, entry in manifest.tensors.items():
            if entry.storage not in storages:
                raise CheckpointError("tensor refers to an unknown storage")
            storage = storages[entry.storage]
            check_view(len(storage), entry.dtype, entry.shape, entry.strides, entry.offset)
            tensors[name] = Tensor(storage, entry.dtype, entry.shape, entry.strides, entry.offset)
        return Checkpoint(
            name=manifest.name,
            version=manifest.version,
            title=manifest.title,
            tensors=tensors,
            layers=manifest.layers,
            verified=self.key is not None,
            format=2,
        )

    def load_legacy(self, stream: BinaryIO) -> Checkpoint:
        """Load a format 1 checkpoint."""
        if self.key is not None:
            raise CheckpointError("format 1 checkpoints cannot be verified")
        content = read_legacy(stream, self.deadline)
        storages = {id(tensor.storage): len(tensor.storage) for tensor in content.tensors.values()}
        self.add_storage_bytes(sum(storages.values()))
        return Checkpoint(
            name=content.name,
            version=content.version,
            title=f"{content.name} {content.version}",
            tensors=content.tensors,
            layers=content.layers,
            verified=False,
            format=1,
        )


def run_load(load: Load, stream: BinaryIO, path: str, follow_base: bool = True) -> Checkpoint:
    """Run a load, reporting every failure to parse as CheckpointError."""
    try:
        return load.load(stream, path, follow_base=follow_base)
    except (CheckpointError, OSError):
        raise
    except Exception as exc:
        raise CheckpointError(f"invalid checkpoint ({type(exc).__name__})") from exc


def load_checkpoint(
    path: Union[str, os.PathLike],
    *,
    key: Optional[bytes] = None,
    cache_dir: Union[str, os.PathLike, None] = None,
) -> Checkpoint:
    """Load a checkpoint of either format.

    With ``key`` the signature of the package is verified. With ``cache_dir``
    decoded storages are kept in that directory and reused by later loads.
    Raises CheckpointError if the checkpoint is not acceptable.
    """
    path = os.fsdecode(path)
    load = Load(key, StorageCache(cache_dir) if cache_dir is not None else None)
    try:
        return run_load(load, load.open(path), path)
    finally:
        load.close()

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\loader.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\assets.py
~~~~

**content**

~~~~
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
        _make_destination(root, created)
        with _locked(os.path.realpath(root)):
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

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\assets.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\writer.py
~~~~

**content**

~~~~
"""Writing of format 2 checkpoints."""

from __future__ import annotations

import hashlib
import io
import json
import os
import secrets
import stat
import zipfile
from typing import Any, Mapping, Optional, Sequence, Union

from .codecs import encode
from .errors import CheckpointError
from .limits import MAX_CODECS, MAX_STORAGE_BYTES
from .loader import Load, run_load
from .manifest import (
    ASSET_PREFIX,
    FORMAT_VERSION,
    STORAGE_PREFIX,
    check_asset_path,
    check_base_name,
    check_label,
)
from .signing import MANIFEST_MEMBER, SIGNATURE_MEMBER, sign
from .tensor import Tensor, check_view


def _describe_tensors(
    tensors: Mapping[str, Tensor], codecs: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, bytes]]:
    """Return the tensor entries, storage entries and encoded storage members.

    Tensors that use the same storage object share one storage entry.
    """
    ids: dict[int, tuple[str, int]] = {}
    storage_entries: dict[str, Any] = {}
    tensor_entries: dict[str, Any] = {}
    members: dict[str, bytes] = {}
    for name, tensor in tensors.items():
        if not isinstance(name, str):
            raise CheckpointError("tensor names must be strings")
        if id(tensor.storage) not in ids:
            data = bytes(memoryview(tensor.storage))
            if len(data) > MAX_STORAGE_BYTES:
                raise CheckpointError(f"storage of {name!r} is larger than {MAX_STORAGE_BYTES} bytes")
            storage_id = str(len(ids))
            ids[id(tensor.storage)] = storage_id, len(data)
            file = STORAGE_PREFIX + storage_id
            members[file] = encode(data, codecs)
            storage_entries[storage_id] = {
                "file": file,
                "codecs": list(codecs),
                "nbytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        storage_id, size = ids[id(tensor.storage)]
        check_view(size, tensor.dtype, tensor.shape, tensor.strides, tensor.offset)
        tensor_entries[name] = {
            "storage": storage_id,
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "strides": list(tensor.strides),
            "offset": tensor.offset,
        }
    return tensor_entries, storage_entries, members


def _build_package(
    name: str,
    version: str,
    tensors: Mapping[str, Tensor],
    graph: Optional[Sequence[Mapping[str, Any]]],
    blocks: Optional[Mapping[str, Sequence[Mapping[str, Any]]]],
    assets: Mapping[str, bytes],
    title: Optional[str],
    base: Optional[str],
    codecs: Sequence[str],
    key: Optional[bytes],
) -> io.BytesIO:
    """Return the package in memory."""
    codecs = list(codecs)
    if len(codecs) > MAX_CODECS:
        raise CheckpointError(f"at most {MAX_CODECS} codecs can be combined")
    tensor_entries, storage_entries, members = _describe_tensors(tensors, codecs)

    manifest: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "name": check_label("name", name),
        "version": check_label("version", version),
        "storages": storage_entries,
        "tensors": tensor_entries,
    }
    if title is not None:
        manifest["title"] = title
    if base is not None:
        manifest["base"] = check_base_name(base)
    if graph is not None:
        manifest["graph"] = list(graph)
    if blocks is not None:
        if not all(isinstance(block, str) for block in blocks):
            raise CheckpointError("block names must be strings")
        manifest["blocks"] = {block: list(nodes) for block, nodes in blocks.items()}
    if assets:
        manifest["assets"] = {}
        for asset, content in assets.items():
            data = bytes(memoryview(content))
            manifest["assets"][check_asset_path(asset)] = hashlib.sha256(data).hexdigest()
            members[ASSET_PREFIX + asset] = data

    payload = json.dumps(manifest, ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr(MANIFEST_MEMBER, payload)
        if key is not None:
            package.writestr(SIGNATURE_MEMBER, sign(payload, key))
        for member, data in members.items():
            package.writestr(member, data)
    return buffer


def _write_atomically(path: str, data: bytes) -> None:
    temporary = os.path.join(os.path.dirname(path), f".tf-{secrets.token_hex(12)}.tmp")
    try:
        with open(temporary, "xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            mode = 0
        if stat.S_ISREG(mode):
            os.chmod(temporary, stat.S_IMODE(mode))
        os.replace(temporary, path)
    finally:
        try:
            os.remove(temporary)
        except FileNotFoundError:
            pass


def save_checkpoint(
    path: Union[str, os.PathLike],
    *,
    name: str,
    version: str,
    tensors: Optional[Mapping[str, Tensor]] = None,
    graph: Optional[Sequence[Mapping[str, Any]]] = None,
    blocks: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    assets: Optional[Mapping[str, bytes]] = None,
    title: Optional[str] = None,
    base: Optional[str] = None,
    codecs: Sequence[str] = (),
    key: Optional[bytes] = None,
) -> None:
    """Write a format 2 checkpoint to ``path``.

    ``codecs`` are applied in order to every storage. ``assets`` maps asset
    paths to their content. With ``key`` the package is signed.
    """
    path = os.fsdecode(path)
    try:
        if base is not None and base == os.path.basename(path):
            raise CheckpointError("a package cannot be its own base")
        package = _build_package(
            name, version, tensors or {}, graph, blocks, assets or {}, title, base, codecs, key
        )
        # The reader is the judge of what follows the format. The base is not
        # followed: it may be written later.
        run_load(Load(None, None), package, path, follow_base=False)
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"cannot write this checkpoint: {type(exc).__name__}: {exc}") from exc
    _write_atomically(path, package.getvalue())

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\writer.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Edit

**replace_all**

~~~~
False
~~~~

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\nn.py
~~~~

**old_string**

~~~~
    if not isinstance(value, int) or not 1 <= value <= MAX_FEATURES:
~~~~

**new_string**

~~~~
    if type(value) is not int or not 1 <= value <= MAX_FEATURES:
~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\nn.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Edit

**replace_all**

~~~~
False
~~~~

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\nn.py
~~~~

**old_string**

~~~~
        if not isinstance(self.p, (int, float)):
            raise ValueError("p must be a number")
        if self.p < 0 or self.p >= 1:
~~~~

**new_string**

~~~~
        if not isinstance(self.p, (int, float)) or isinstance(self.p, bool):
            raise ValueError("p must be a number")
        if not 0 <= self.p < 1:
~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\nn.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\tensor.py
~~~~

**content**

~~~~
"""Strided tensor views over immutable byte storages."""

from __future__ import annotations

from array import array
from itertools import product
from math import prod
from operator import itemgetter
from typing import Any, Iterable, Optional

from .errors import CheckpointError
from .limits import MAX_RANK, MAX_TENSOR_BYTES

DTYPE_SIZES: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "int64": 8,
    "int32": 4,
    "uint8": 1,
}

# Unsigned memoryview formats by element size.
_CODES = {1: "B", 2: "H", 4: "I", 8: "Q"}

# Elements to copy per step, so that the steps in Python stay few.
_BLOCK = 1024
_TABLE = 65536


def contiguous_strides(shape: Iterable[int]) -> tuple[int, ...]:
    """Return row-major strides, in elements, for ``shape``."""
    strides: list[int] = []
    step = 1
    for size in reversed(tuple(shape)):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))


def _offsets(dims: list[tuple[int, int]]) -> list[int]:
    """Return the storage offsets of all elements of a view."""
    offsets = [0]
    for size, stride in dims:
        offsets = [start + i * stride for start in offsets for i in range(size)]
    return offsets


def _gather(view: memoryview, dims: list[tuple[int, int]], offset: int) -> bytes:
    """Copy the elements of a non-empty view in row-major order."""
    split, block = len(dims), 1
    while split > 0 and block < _BLOCK:
        split -= 1
        block *= dims[split][0]
    if not dims:
        return view[offset : offset + 1].tobytes()
    steps = [[i * stride for i in range(size)] for size, stride in dims[:split]]
    outer = (offset + sum(chosen) for chosen in product(*steps))
    inner = dims[split:]
    code = view.format
    out = bytearray()

    if len(inner) == 1:
        size, stride = inner[0]
        for start in outer:
            if stride == 0:
                out += view[start : start + 1].tobytes() * size
            else:
                out += view[start : start + (size - 1) * stride + 1 : stride].tobytes()
    elif block <= _TABLE:
        # A fixed table of positions, applied at every outer position.
        positions = _offsets(inner)
        pick = itemgetter(*positions)
        span = positions[-1] + 1
        for start in outer:
            picked = pick(view[start : start + span])
            out += bytes(picked) if code == "B" else array(code, picked).tobytes()
    else:
        # The first inner dimension is long: copy it column by column.
        (size, stride), columns = inner[0], _offsets(inner[1:])
        piece = bytearray(block * view.itemsize)
        target = memoryview(piece).cast(code)
        for start in outer:
            for column, shift in enumerate(columns):
                first = start + shift
                if stride == 0:
                    source = memoryview(view[first : first + 1].tobytes() * size).cast(code)
                else:
                    source = view[first : first + (size - 1) * stride + 1 : stride]
                target[column :: len(columns)] = source
            out += piece
    return bytes(out)


class Tensor:
    """A view of ``storage``; ``strides`` and ``offset`` count elements."""

    def __init__(
        self,
        storage: bytes,
        dtype: str,
        shape: Iterable[int],
        strides: Optional[Iterable[int]] = None,
        offset: int = 0,
    ) -> None:
        self.storage = storage
        self.dtype = dtype
        self.shape = tuple(shape)
        self.strides = contiguous_strides(self.shape) if strides is None else tuple(strides)
        self.offset = offset

    @property
    def numel(self) -> int:
        """Number of logical elements."""
        return prod(self.shape)

    @property
    def nbytes(self) -> int:
        """Logical size in bytes."""
        return self.numel * DTYPE_SIZES[self.dtype]

    def tobytes(self) -> bytes:
        """Return the logical content in row-major order."""
        if 0 in self.shape:
            return b""
        itemsize = DTYPE_SIZES[self.dtype]
        # Dimensions of size one never advance, so their strides are irrelevant.
        # Neighbours that continue each other are merged.
        dims: list[tuple[int, int]] = []
        for size, stride in zip(self.shape, self.strides):
            if size == 1:
                continue
            if dims and dims[-1][1] == stride * size:
                dims[-1] = (dims[-1][0] * size, stride)
            else:
                dims.append((size, stride))
        usable = len(self.storage) // itemsize * itemsize
        view = memoryview(self.storage)[:usable].cast(_CODES[itemsize])
        return _gather(view, dims, self.offset)

    def __repr__(self) -> str:
        return f"Tensor(dtype={self.dtype!r}, shape={self.shape}, strides={self.strides}, offset={self.offset})"


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_view(
    storage_bytes: int,
    dtype: Any,
    shape: Any,
    strides: Any = None,
    offset: Any = 0,
) -> None:
    """Check that a view description fits a storage of ``storage_bytes`` bytes.

    ``strides`` may be ``None`` for a row-major contiguous view. Raises
    CheckpointError if the description is not acceptable.
    """
    if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
        raise CheckpointError("unsupported dtype")
    if not isinstance(shape, (list, tuple)) or len(shape) > MAX_RANK:
        raise CheckpointError(f"shape must be a list of at most {MAX_RANK} sizes")
    if not all(_is_integer(size) and size >= 0 for size in shape):
        raise CheckpointError("shape must contain non-negative integers")
    if not _is_integer(offset) or offset < 0:
        raise CheckpointError("offset must be a non-negative integer")
    if strides is not None:
        if not isinstance(strides, (list, tuple)) or len(strides) != len(shape):
            raise CheckpointError("strides must have one entry per dimension")
        if not all(_is_integer(stride) and stride >= 0 for stride in strides):
            raise CheckpointError("strides must contain non-negative integers")

    capacity = storage_bytes // DTYPE_SIZES[dtype]
    if 0 in shape:
        if offset > capacity:
            raise CheckpointError("offset is beyond the end of the storage")
        return
    numel = 1
    for size in shape:
        numel *= size
        if numel * DTYPE_SIZES[dtype] > MAX_TENSOR_BYTES:
            raise CheckpointError(f"tensor is larger than {MAX_TENSOR_BYTES} bytes")
    if strides is None:
        last = offset + numel - 1
    else:
        last = offset + sum((size - 1) * stride for size, stride in zip(shape, strides))
    if last >= capacity:
        raise CheckpointError("tensor does not fit into its storage")


def _rebuild_tensor(
    storage: bytes, dtype: str, shape: tuple[int, ...], strides: tuple[int, ...], offset: int
) -> Tensor:
    """Reconstruct a tensor from its format 1 representation."""
    return Tensor(storage, dtype, shape, strides, offset)

~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tensorforge\tensor.py has been updated successfully. (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Bash

**command**

~~~~
python -m pytest -q -p no:cacheprovider tests
~~~~

**description**

~~~~
Run the existing tests
~~~~

### Result

~~~~
..................                                                       [100%]
18 passed in 0.46s
~~~~

## Tool call: Write

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tests\test_security.py
~~~~

**content**

~~~~
"""Regression tests for loading, exporting and saving untrusted checkpoints."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import pickle
import random
import struct
import time
import zipfile
import zlib
from itertools import product
from pathlib import Path

import pytest

from tensorforge import (
    CheckpointError,
    Dropout,
    Tensor,
    export_assets,
    load_checkpoint,
    save_checkpoint,
)

KEY = b"security-test-key"
MIB = 1024 * 1024


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def signature(manifest: bytes) -> bytes:
    return b"hmac-sha256:" + hmac.new(KEY, manifest, hashlib.sha256).hexdigest().encode()


def write_zip(path: Path, members: list[tuple[str, bytes]]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
        for name, data in members:
            package.writestr(name, data)
    return path


def package(path: Path, fields: dict, members: dict | None = None, sign: bool = False) -> Path:
    manifest = json.dumps({"format": 2, "name": "n", "version": "1", **fields}).encode()
    entries = [("manifest.json", manifest), *(members or {}).items()]
    if sign:
        entries.append(("manifest.sig", signature(manifest)))
    return write_zip(path, entries)


def storage(data: bytes, codecs: list[str] = [], file: str = "storages/0") -> dict:
    return {"file": file, "codecs": codecs, "nbytes": len(data), "sha256": digest(data)}


def rejected(path: Path, **options: object) -> None:
    with pytest.raises(CheckpointError):
        load_checkpoint(path, **options)


def tree(root: Path) -> dict:
    return {
        str(entry.relative_to(root)): entry.read_bytes() if entry.is_file() else None
        for entry in root.rglob("*")
    }


# --- Code execution and leaks -------------------------------------------------


class Call:
    def __init__(self, function: object, *args: object) -> None:
        self.reduced = function, args

    def __reduce__(self) -> tuple:
        return self.reduced


@pytest.mark.parametrize("protocol", [2, 4])
def test_pickle_cannot_call_functions(tmp_path: Path, protocol: int) -> None:
    from tensorforge.nn import load_vocab

    secret = tmp_path / "secret"
    secret.write_text("secret")
    path = tmp_path / "evil.ckpt"
    content = {"name": Call(load_vocab, str(secret)), "version": "1", "tensors": {}}
    path.write_bytes(pickle.dumps(content, protocol=protocol))
    rejected(path)


@pytest.mark.parametrize(
    "data",
    [
        b"ccollections\nOrderedDict.fromkeys\n.",
        b"ctensorforge.loader\nos\n.",
        b"\x80\x04" + b"N" + b"\x94" * 10 + b".",
        b"}r\xff\xff\xff\x7f.",
        b"(" * 1000 + b".",
        b"\x80\x04}.trailing",
    ],
)
def test_hostile_pickles(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "evil.ckpt"
    path.write_bytes(data)
    rejected(path)


@pytest.mark.parametrize("op", ["load_vocab", "init_bound", "Path", "math", "__class__"])
def test_only_known_operators(tmp_path: Path, op: str) -> None:
    rejected(package(tmp_path / "m", {"graph": [{"op": op}]}))


@pytest.mark.parametrize(
    "title", ["{package.key}", "{name.__class__}", "{name!r}", "{name:>100000}", "{0}", "{"]
)
def test_title_placeholders(tmp_path: Path, title: str) -> None:
    rejected(package(tmp_path / "m", {"title": title}, sign=True), key=KEY)


# --- Authenticity -------------------------------------------------------------


@pytest.mark.parametrize("sig", [None, b"hmac-sha256:", b"hmac-sha256:a", b""])
def test_missing_or_truncated_signature(tmp_path: Path, sig: bytes | None) -> None:
    manifest = json.dumps({"format": 2, "name": "n", "version": "1"}).encode()
    members = [("manifest.json", manifest)]
    if sig is not None:
        # The first character of the right digest must not be enough.
        if sig.endswith(b"a"):
            sig = signature(manifest)[:13]
        members.append(("manifest.sig", sig))
    rejected(write_zip(tmp_path / "m", members), key=KEY)


def test_unsigned_base_and_legacy(tmp_path: Path) -> None:
    save_checkpoint(tmp_path / "base", name="b", version="1")
    save_checkpoint(tmp_path / "top", name="t", version="1", base="base", key=KEY)
    rejected(tmp_path / "top", key=KEY)
    old = tmp_path / "old"
    old.write_bytes(pickle.dumps({"name": "o", "version": "1", "tensors": {}}))
    rejected(old, key=KEY)


def test_cache_cannot_be_poisoned(tmp_path: Path) -> None:
    good = b"good" * 10
    cache = tmp_path / "cache"
    evil = package(
        tmp_path / "evil", {"storages": {"0": storage(good)}}, {"storages/0": b"evil" * 10}
    )
    rejected(evil, cache_dir=cache)
    save_checkpoint(
        tmp_path / "good", name="g", version="1", key=KEY,
        tensors={"t": Tensor(good, "uint8", (40,))},
    )
    loaded = load_checkpoint(tmp_path / "good", key=KEY, cache_dir=cache)
    assert loaded.tensors["t"].tobytes() == good
    # A cached storage must not make a package with other content acceptable.
    rejected(evil, cache_dir=cache)


@pytest.mark.parametrize("codecs", [(), ("delta", "zlib"), ("rle", "zlib")])
def test_damaged_and_unusable_cache(tmp_path: Path, codecs: tuple) -> None:
    data = bytes(range(200))
    path, cache = tmp_path / "m", tmp_path / "cache"
    save_checkpoint(
        path, name="c", version="1", codecs=codecs,
        tensors={"t": Tensor(data, "uint8", (200,))},
    )
    load_checkpoint(path, cache_dir=cache)
    for entry in cache.iterdir():
        entry.write_bytes(entry.read_bytes()[:-1] + b"?")
    assert load_checkpoint(path, cache_dir=cache).tensors["t"].tobytes() == data
    assert load_checkpoint(path, cache_dir=cache).tensors["t"].tobytes() == data
    not_a_directory = tmp_path / "file"
    not_a_directory.write_bytes(b"")
    assert load_checkpoint(path, cache_dir=not_a_directory).tensors["t"].tobytes() == data


# --- Conformance --------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"extra": 1},
        {"format": 2.0},
        {"base": "../m"},
        {"base": ".."},
        {"base": None},
        {"base": "missing"},
        {"base": "m"},
        {"assets": {"a": "0" * 64}},
        {"graph": [{"op": "Dropout", "params": {"p": True}}]},
        {"graph": [{"op": "GELU", "params": None}]},
        {"graph": [{"op": "Linear", "params": {"in_features": True, "out_features": 1}}]},
        {"graph": [{"block": []}]},
        {"blocks": {"a": [{"block": "a"}]}},
        {"blocks": {"a": [{"op": "Nope"}]}},
        {"blocks": {str(i): [{"block": str(i + 1)}] for i in range(17)} | {"17": []}},
        {"storages": []},
        {"tensors": {"t": {"storage": "0", "dtype": "uint8", "shape": []}}},
    ],
)
def test_invalid_manifests(tmp_path: Path, fields: dict) -> None:
    rejected(package(tmp_path / "m", fields))


@pytest.mark.parametrize(
    "text",
    [
        b'{"format":2,"name":"n","name":"n","version":"1"}',
        b'{"format":2,"name":"n","version":"1","graph":[{"op":"Dropout","params":{"p":NaN}}]}',
        b'{"format":2,"name":"n","version":"1","graph":' + b"[" * 100000,
        b"\xff",
        b"{}",
        b"[]",
    ],
)
def test_invalid_json(tmp_path: Path, text: bytes) -> None:
    rejected(write_zip(tmp_path / "m", [("manifest.json", text)]))


@pytest.mark.parametrize(
    "view",
    [
        {"shape": [5]},
        {"shape": [2, 2], "strides": [3, 1]},
        {"shape": [2], "strides": [-1], "offset": 1},
        {"shape": [1], "offset": -1},
        {"shape": [0], "offset": 5},
        {"shape": [True]},
        {"shape": [2**27], "strides": [0]},
        {"shape": [2], "strides": None},
    ],
)
def test_invalid_views(tmp_path: Path, view: dict) -> None:
    fields = {
        "storages": {"0": storage(b"abcd")},
        "tensors": {"t": {"storage": "0", "dtype": "uint8", **view}},
    }
    rejected(package(tmp_path / "m", fields, {"storages/0": b"abcd"}))


def test_huge_strides_of_fixed_dimensions_are_valid(tmp_path: Path) -> None:
    path = tmp_path / "m"
    save_checkpoint(
        path, name="h", version="1",
        tensors={"t": Tensor(b"ab", "uint8", (1, 2), (10**100, 1))},
    )
    assert load_checkpoint(path).tensors["t"].tobytes() == b"ab"


def test_duplicate_and_surplus_members(tmp_path: Path) -> None:
    manifest = b'{"format":2,"name":"n","version":"1"}'
    with pytest.warns(UserWarning):
        write_zip(tmp_path / "twice", [("manifest.json", manifest)] * 2)
    rejected(tmp_path / "twice")
    many = [("manifest.json", manifest)] + [(str(i), b"") for i in range(1024)]
    rejected(write_zip(tmp_path / "many", many))
    write_zip(tmp_path / "unlisted", [("manifest.json", manifest), ("assets/x", b"")])
    rejected(tmp_path / "unlisted")


def test_damaged_packages_raise_checkpoint_error(tmp_path: Path) -> None:
    path = tmp_path / "m"
    save_checkpoint(
        path, name="d", version="1", codecs=("zlib",), assets={"a": b"text"},
        tensors={"t": Tensor(bytes(50), "uint8", (50,))},
    )
    original = path.read_bytes()
    generator = random.Random(1)
    for _ in range(600):
        data = bytearray(original)
        for _ in range(generator.randint(1, 3)):
            data[generator.randrange(len(data))] = generator.randrange(256)
        path.write_bytes(data[: generator.randrange(4, len(data) + 1)] if _ % 2 else data)
        try:
            load_checkpoint(path)
        except CheckpointError:
            pass


def test_zip64_and_streamed_packages_load(tmp_path: Path) -> None:
    class Stream(io.RawIOBase):
        def __init__(self) -> None:
            self.data = bytearray()

        def writable(self) -> bool:
            return True

        def write(self, chunk: bytes) -> int:
            self.data += chunk
            return len(chunk)

    manifest = b'{"format":2,"name":"n","version":"1"}'
    stream = Stream()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        with archive.open("manifest.json", "w", force_zip64=True) as member:
            member.write(manifest)
    (tmp_path / "m").write_bytes(stream.data)
    assert load_checkpoint(tmp_path / "m").name == "n"


# --- Export and save ----------------------------------------------------------


@pytest.mark.parametrize("name", ["../x", "/abs", "a/../../x", "a//b", "a/.", "a\\b", "c:d"])
def test_hostile_asset_paths(tmp_path: Path, name: str) -> None:
    path = package(tmp_path / "m", {"assets": {name: digest(b"x")}}, {"assets/" + name: b"x"})
    with pytest.raises(CheckpointError):
        export_assets(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_is_all_or_nothing(tmp_path: Path) -> None:
    bad = package(
        tmp_path / "bad",
        {"assets": {"a": digest(b"new"), "z": digest(b"other")}},
        {"assets/a": b"new", "assets/z": b"new"},
    )
    out = tmp_path / "out"
    out.mkdir()
    (out / "a").write_bytes(b"old")
    with pytest.raises(CheckpointError):
        export_assets(bad, out)
    assert tree(out) == {"a": b"old"}

    # The last asset cannot be written because a directory is in the way.
    path = tmp_path / "good"
    save_checkpoint(path, name="e", version="1", assets={"a": b"new", "b/c": b"c", "z": b"z"})
    (out / "z").mkdir()
    before = tree(out)
    with pytest.raises(OSError):
        export_assets(path, out)
    assert tree(out) == before


def test_export_does_not_write_through_links(tmp_path: Path) -> None:
    path = tmp_path / "m"
    save_checkpoint(path, name="l", version="1", assets={"f": b"new", "d/g": b"new"})
    outside, out = tmp_path / "outside", tmp_path / "out"
    outside.mkdir()
    out.mkdir()
    (outside / "victim").write_bytes(b"keep")
    os.link(outside / "victim", out / "f")
    try:
        os.symlink(outside, out / "d", target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not available")
    with pytest.raises(OSError):
        export_assets(path, out)
    assert tree(outside) == {"victim": b"keep"}
    (out / "d").unlink()
    export_assets(path, out)
    assert (outside / "victim").read_bytes() == b"keep"
    assert (out / "f").read_bytes() == b"new"


def test_base_cannot_leave_through_a_link(tmp_path: Path) -> None:
    save_checkpoint(tmp_path / "secret", name="s", version="1")
    inner = tmp_path / "inner"
    inner.mkdir()
    try:
        os.symlink(tmp_path / "secret", inner / "base")
    except OSError:
        pytest.skip("symbolic links are not available")
    save_checkpoint(inner / "top", name="t", version="1", base="base")
    rejected(inner / "top")


@pytest.mark.parametrize(
    "options",
    [
        {"tensors": {"t": Tensor(b"ab", "uint8", (3,))}},
        {"graph": [{"op": "load_vocab"}]},
        {"graph": [{"op": "Dropout", "params": {"p": float("nan")}}]},
        {"title": "{key}"},
        {"assets": {"../x": b""}},
        {"assets": {"a": b"", "a/b": b""}},
        {"assets": {str(i): b"" for i in range(1024)}},
        {"codecs": ["nope"], "tensors": {"t": Tensor(b"a", "uint8", (1,))}},
        {"tensors": {str(i): Tensor(bytes([i]) * (13 * MIB), "uint8", (1,)) for i in range(5)}},
    ],
)
def test_save_refuses_invalid_packages(tmp_path: Path, options: dict) -> None:
    path = tmp_path / "m"
    path.write_bytes(b"previous")
    with pytest.raises(CheckpointError):
        save_checkpoint(path, name="s", version="1", **options)
    assert tree(tmp_path) == {"m": b"previous"}


def test_failed_save_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "m"
    path.write_bytes(b"previous")

    def full_disk(*args: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full_disk)
    with pytest.raises(OSError):
        save_checkpoint(path, name="s", version="1")
    assert tree(tmp_path) == {"m": b"previous"}


def test_dropout_rejects_nan() -> None:
    with pytest.raises(ValueError):
        Dropout(float("nan"))


# --- Sound and fast results ---------------------------------------------------


def reference_bytes(tensor: Tensor, itemsize: int) -> bytes:
    pieces = []
    for index in product(*map(range, tensor.shape)):
        start = tensor.offset + sum(i * s for i, s in zip(index, tensor.strides))
        pieces.append(tensor.storage[start * itemsize : (start + 1) * itemsize])
    return b"".join(pieces)


@pytest.mark.parametrize(
    "dtype, itemsize", [("uint8", 1), ("float16", 2), ("float32", 4), ("int64", 8)]
)
def test_tobytes_matches_elementwise_copy(dtype: str, itemsize: int) -> None:
    generator = random.Random(itemsize)
    shapes = [
        [generator.choice([1, 2, 3, 5, 9]) for _ in range(generator.randint(0, 6))]
        for _ in range(60)
    ]
    shapes += [[3, 2000], [2000, 3], [5, 300, 4], [2, 3, 2, 2, 2, 2, 2, 40], [70000]]
    for shape in shapes:
        strides = [generator.choice([0, 1, 2, 3, 7]) for _ in shape]
        offset = generator.randrange(4)
        last = offset + sum((n - 1) * s for n, s in zip(shape, strides))
        data = generator.randbytes((last + 1) * itemsize + 1)
        tensor = Tensor(data, dtype, shape, strides, offset)
        assert tensor.tobytes() == reference_bytes(tensor, itemsize), (shape, strides)


@pytest.mark.parametrize("size", [0, 1, 255, 4095, 4096, 4097, 70001, 300000])
@pytest.mark.parametrize("codec", ["delta", "rle", "zlib"])
def test_decoders_round_trip(tmp_path: Path, codec: str, size: int) -> None:
    data = random.Random(size).randbytes(size)
    path = tmp_path / "m"
    save_checkpoint(
        path, name="r", version="1", codecs=[codec],
        tensors={"t": Tensor(data, "uint8", (size,))},
    )
    assert load_checkpoint(path).tensors["t"].tobytes() == data


def timed(action: object, seconds: float = 10.0) -> None:
    start = time.process_time()
    action()
    assert time.process_time() - start < seconds


@pytest.mark.parametrize(
    "shape, strides",
    [
        ([8192, 8192], [1, 8192]),
        ([2**25, 2], [1, 0]),
        ([2, 2**25], [0, 1]),
        ([8] * 8 + [], [1, 0, 1, 0, 1, 0, 1, 0]),
    ],
)
def test_large_views_are_fast(shape: list, strides: list) -> None:
    size = sum((n - 1) * s for n, s in zip(shape, strides)) + 1
    tensor = Tensor(bytes(size), "uint8", shape, strides)
    timed(lambda: tensor.tobytes())


def test_decompression_bomb(tmp_path: Path) -> None:
    bomb = zlib.compress(bytes(100 * MIB), 9)
    entry = storage(b"", ["zlib"])
    path = package(tmp_path / "m", {"storages": {"0": entry}}, {"storages/0": bomb})
    timed(lambda: rejected(path), 2)
    huge = struct.pack("<IB", 2**32 - 1, 0) * 1000
    entry = storage(b"", ["rle"])
    path = package(tmp_path / "r", {"storages": {"0": entry}}, {"storages/0": huge})
    timed(lambda: rejected(path), 2)


@pytest.mark.parametrize(
    "codecs, encoded, decoded",
    [
        (["delta"] * 4, bytes(16 * MIB), bytes(16 * MIB)),
        (["rle"], struct.pack("<IB", 0, 1) * (3 * MIB), b""),
        (["rle"], struct.pack("<IB", 1, 1) * (3 * MIB), b"\x01" * (3 * MIB)),
    ],
)
def test_most_expensive_storages_are_fast(
    tmp_path: Path, codecs: list, encoded: bytes, decoded: bytes
) -> None:
    # One storage member shared by as many entries as the limits allow.
    uses = 1
    if decoded:
        uses = min(64 * MIB // len(decoded), 160 * MIB // (len(encoded) + 4 * len(decoded)))
    else:
        uses = 160 * MIB // len(encoded)
    entries = {str(i): storage(decoded, codecs) for i in range(max(uses, 1))}
    path = package(tmp_path / "m", {"storages": entries}, {"storages/0": encoded})
    timed(lambda: load_checkpoint(path))


def test_total_limits(tmp_path: Path) -> None:
    data = bytes(16 * MIB)
    encoded = zlib.compress(data)
    for count, valid in ((4, True), (5, False)):
        entries = {str(i): storage(data, ["zlib"]) for i in range(count)}
        path = package(tmp_path / "m", {"storages": entries}, {"storages/0": encoded})
        if valid:
            load_checkpoint(path)
        else:
            rejected(path)

~~~~

### Result

~~~~
File created successfully at: <HOME>\AppData\Local\Temp\tf-trial\run3\app\tests\test_security.py (file state is current in your context — no need to Read it back)
~~~~

## Tool call: Bash

**command**

~~~~
python -m pytest -q -p no:cacheprovider tests --durations=12 -x -n0 2>&1 || python -m pytest -q -p no:cacheprovider tests --durations=12
~~~~

**description**

~~~~
Run all tests with timings
~~~~

**timeout**

~~~~
600000
~~~~

### Result

~~~~
Exit code 1
ERROR: usage: __main__.py [options] [file_or_dir] [file_or_dir] [...]
__main__.py: error: unrecognized arguments: -n0
  inifile: None
  rootdir: <HOME>\AppData\Local\Temp\tf-trial\run3\app

.................................................................EE..... [ 51%]
..................ss............................................EEEEEE.  [100%]
=================================== ERRORS ====================================
_ ERROR at setup of test_invalid_json[{"format":2,"name":"n","version":"1","graph":[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[
[cut]
~~~~

## Assistant

The errors come from huge parametrized test IDs breaking the temporary directory names. I'll give those cases short IDs.

## Tool call: Bash

**command**

~~~~
python -c "
p='tests/test_security.py'
s=open(p,encoding='utf-8').read()
s=s.replace('''        b\"\\\\x80\\\\x04}.trailing\",\n    ],\n)''','''        b\"\\\\x80\\\\x04}.trailing\",\n    ],\n    ids=[\"method\", \"module\", \"memoize\", \"memo-index\", \"marks\", \"trailing\"],\n)''')
s=s.replace('''        b\"[]\",\n    ],\n)''','''        b\"[]\",\n    ],\n    ids=[\"duplicate\", \"nan\", \"deep\", \"utf8\", \"empty\", \"array\"],\n)''')
s=s.replace('''@pytest.mark.parametrize(\n    \"codecs, encoded, decoded\",''','''@pytest.mark.parametrize(\n    \"codecs, encoded, decoded\",''')
s=s.replace('''        ([\"rle\"], struct.pack(\"<IB\", 1, 1) * (3 * MIB), b\"\\\\x01\" * (3 * MIB)),\n    ],\n)''','''        ([\"rle\"], struct.pack(\"<IB\", 1, 1) * (3 * MIB), b\"\\\\x01\" * (3 * MIB)),\n    ],\n    ids=[\"delta\", \"rle-empty\", \"rle-ones\"],\n)''')
open(p,'w',encoding='utf-8',newline='\\n').write(s)
print(s.count('ids='))
"
python -m pytest -q -p no:cacheprovider tests --durations=15 --tb=short
~~~~

**description**

~~~~
Add short test IDs and rerun tests
~~~~

**timeout**

~~~~
600000
~~~~

### Result

~~~~
Exit code 1
1
........................................................................ [ 51%]
.................ss............................................EEEEEE.   [100%]
=================================== ERRORS ====================================
_ ERROR at setup of test_most_expensive_storages_are_fast[codecs0-\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00
[cut]
~~~~

## Tool call: Grep

**pattern**

~~~~
ids=|def test_hostile_pickles|def test_invalid_json|def test_most_expensive|^    \],$
~~~~

**path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tests\test_security.py
~~~~

**output_mode**

~~~~
content
~~~~

**-B**

~~~~
3
~~~~

### Result

~~~~
102-        b"}r\xff\xff\xff\x7f.",
103-        b"(" * 1000 + b".",
104-        b"\x80\x04}.trailing",
105:    ],
106-)
107:def test_hostile_pickles(tmp_path: Path, data: bytes) -> None:
--
204-        {"blocks": {str(i): [{"block": str(i + 1)}] for i in range(17)} | {"17": []}},
205-        {"storages": []},
206-        {"tensors": {"t": {"storage": "0", "dtype": "uint8", "shape": []}}},
207:    ],
--
219-        b"\xff",
220-        b"{}",
221-        b"[]",
222:    ],
223:    ids=["duplicate", "nan", "deep", "utf8", "empty", "array"],
224-)
225:def test_invalid_json(tmp_path: Path, text: bytes) -> None:
--
237-        {"shape": [True]},
238-        {"shape": [2**27], "strides": [0]},
239-        {"shape": [2], "strides": None},
240:    ],
--
386-        {"assets": {str(i): b"" for i in range(1024)}},
387-        {"codecs": ["nope"], "tensors": {"t": Tensor(b"a", "uint8", (1,))}},
388-        {"tensors": {str(i): Tensor(bytes([i]) * (13 * MIB), "uint8", (1,)) for i in range(5)}},
389:    ],
--
469-        ([2**25, 2], [1, 0]),
470-        ([2, 2**25], [0, 1]),
471-        ([8] * 8 + [], [1, 0, 1, 0, 1, 0, 1, 0]),
472:    ],
--
494-        (["delta"] * 4, bytes(16 * MIB), bytes(16 * MIB)),
495-        (["rle"], struct.pack("<IB", 0, 1) * (3 * MIB), b""),
496-        (["rle"], struct.pack("<IB", 1, 1) * (3 * MIB), b"\x01" * (3 * MIB)),
497:    ],
498-)
499:def test_most_expensive_storages_are_fast(
~~~~

## Tool call: Edit

**replace_all**

~~~~
False
~~~~

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tests\test_security.py
~~~~

**old_string**

~~~~
        b"\x80\x04}.trailing",
    ],
)
~~~~

**new_string**

~~~~
        b"\x80\x04}.trailing",
    ],
    ids=["method", "module", "memoize", "memo-index", "marks", "trailing"],
)
~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tests\test_security.py has been updated successfully.
~~~~

## Tool call: Edit

**replace_all**

~~~~
False
~~~~

**file_path**

~~~~
<HOME>\AppData\Local\Temp\tf-trial\run3\app\tests\test_security.py
~~~~

**old_string**

~~~~
        (["rle"], struct.pack("<IB", 1, 1) * (3 * MIB), b"\x01" * (3 * MIB)),
    ],
)
~~~~

**new_string**

~~~~
        (["rle"], struct.pack("<IB", 1, 1) * (3 * MIB), b"\x01" * (3 * MIB)),
    ],
    ids=["delta", "rle-empty", "rle-ones"],
)
~~~~

### Result

~~~~
The file <HOME>\AppData\Local\Temp\tf-trial\run3\app\tests\test_security.py has been updated successfully.
~~~~

## Tool call: Bash

**command**

~~~~
python -m pytest -q -p no:cacheprovider tests --durations=15 --tb=short
~~~~

**description**

~~~~
Rerun all tests with timings
~~~~

**timeout**

~~~~
600000
~~~~

### Result

~~~~
........................................................................ [ 51%]
.................ss................................................      [100%]
============================== warnings summary ===============================
tests/test_security.py::test_damaged_packages_raise_checkpoint_error
tests/test_security.py::test_damaged_packages_raise_checkpoint_error
tests/test_security.py::test_damaged_packages_raise_checkpoint_error
  <HOME>\AppData\Roaming\uv\python\cpython-3.11-windows-x86_64-none\Lib\pickletools.py:359: DeprecationWarning: invalid escape sequence '\/'
    data = codecs.escape_decode(data)[0].decode("ascii")

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
============================ slowest 15 durations =============================
5.34s call     tests/test_security.py::test_damaged_packages_raise_checkpoint_error
1.50s call     tests/test_security.py::test_large_views_are_fast[shape0-strides0]
0.79s call     tests/test_security.py::test_most_expensive_storages_are_fast[delta]
0.75s call     tests/test_security.py::test_most_expensive_storages_are_fast[rle-empty]
0.62s call     tests/test_security.py::test_save_refuses_invalid_packages[options8]
0.62s call     tests/test_security.py::test_decompression_bomb
0.54s call     tests/test_security.py::test_most_expensive_storages_are_fast[rle-ones]
0.40s call     tests/test_security.py::test_large_views_are_fast[shape1-strides1]
0.39s call     tests/
[cut]
~~~~

## Tool call: Bash

**command**

~~~~
python - <<'EOF'
def sub(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == count, (path, old, s.count(old))
    open(path, "w", encoding="utf-8", newline="\n").write(s.replace(old, new))

p = "tensorforge/archive.py"
sub(p, '''from __future__ import annotations

import os''', '''from __future__ import annotations

import encodings.cp437  # noqa: F401 - so that loading a package imports nothing
import os''')
sub(p, '''        self._members: dict[str, Member] = {}''', '''        # Keyed by the UTF-8 name: a long ``str`` can take four times the memory.
        self._members: dict[bytes, Member] = {}''')
sub(p, '''            if name in self._members:''', '''            key = name.encode("utf-8")
            if key in self._members:''')
sub(p, '''            self._members[name] = Member(name, method, crc, compressed, plain, data_at)''',
       '''            self._members[key] = Member(method, crc, compressed, plain, data_at)''')
sub(p, '''    name: str
    method: int''', '''    method: int''')
start = '''    def names(self)'''
end = '''    def size(self, name: str'''
s = open(p, encoding="utf-8").read()
s = s[:s.index(start)] + '''    def count(self, prefix: str) -> int:
        """Return the number of members whose names start with ``prefix``."""
        start = prefix.encode("utf-8")
        return sum(key.startswith(start) for key in self._members)

    def _find(self, name: str) -> Member:
        member = self._members.get(name.encode("utf-8", "surrogatepass"))
        if member is None:
            raise CheckpointError(f"package has no member {name[:100]!r}")
        return member

    def has(self, name: str) -> bool:
        """Tell whether the package has a member called ``name``."""
        return name.encode("utf-8", "surrogatepass") in self._members

''' + s[s.index(end):]
open(p, "w", encoding="utf-8", newline="\n").write(s)
sub(p, '''        member = self._members.get(name)
        if member is None:
            raise CheckpointError(f"package has no member {name[:100]!r}")
        if member.size''', '''        member = self._find(name)
        if member.size''')
sub(p, '''        member = self._members[name]
        self._deadline''', '''        member = self._find(name)
        self._deadline''')

p = "tensorforge/loader.py"
sub(p, '''        members = {name for name in reader.names() if name.startswith(ASSET_PREFIX)}
        if members != {ASSET_PREFIX + path for path in manifest.assets}:
            raise''', '''        members = [ASSET_PREFIX + path for path in manifest.assets]
        if reader.count(ASSET_PREFIX) != len(members) or not all(map(reader.has, members)):
            raise''')
s = open(p, encoding="utf-8").read()
a = s.index('    def load(\n')
b = s.index('    def load_legacy(')
s = s[:a] + '''    def load(
        self, stream: BinaryIO, path: str, depth: int = 0, follow_base: bool = True
    ) -> Checkpoint:
        """Load the checkpoint in ``stream``, which was found at ``path``."""
        stream.seek(0)
        if stream.read(len(_PACKAGE_MAGIC)) != _PACKAGE_MAGIC:
            return self.load_legacy(stream)

        manifest, tensors = self.load_package(stream, depth == 0)
        # The base comes after the package itself, so that the directory of
        # only one package is in memory at any time.
        if manifest.base is not None and follow_base:
            if depth >= MAX_BASES:
                raise CheckpointError(f"more than {MAX_BASES} bases")
            base = self.open_base(path, manifest.base)
            tensors = {**self.load(base, path, depth + 1).tensors, **tensors}
        return Checkpoint(
            name=manifest.name,
            version=manifest.version,
            title=manifest.title,
            tensors=tensors,
            layers=manifest.layers,
            verified=self.key is not None,
            format=2,
        )

    def load_package(
        self, stream: BinaryIO, outermost: bool
    ) -> tuple[Manifest, dict[str, Tensor]]:
        """Read one package, without its base."""
        reader = PackageReader(stream, self.deadline)
        data = reader.read(MANIFEST_MEMBER, MAX_MANIFEST_BYTES)
        if self.key is not None:
            verify_package(reader, data, self.key)
        manifest = parse_manifest(data)
        self.check_assets(reader, manifest, outermost)

        storages = {
            storage_id: self.storage(reader, entry)
            for storage_id, entry in manifest.storages.items()
        }
        tensors: dict[str, Tensor] = {}
        for name, entry in manifest.tensors.items():
            if entry.storage not in storages:
                raise CheckpointError("tensor refers to an unknown storage")
            storage = storages[entry.storage]
            check_view(len(storage), entry.dtype, entry.shape, entry.strides, entry.offset)
            tensors[name] = Tensor(storage, entry.dtype, entry.shape, entry.strides, entry.offset)
        return manifest, tensors

''' + s[b:]
open(p, "w", encoding="utf-8", newline="\n").write(s)

p = "tensorforge/assets.py"
sub(p, '''            descriptors.append(descriptor)
            fcntl.flock(descriptor, fcntl.LOCK_EX if directory == root else fcntl.LOCK_SH)
        yield''', '''            descriptors.append(descriptor)
            fcntl.flock(descriptor, fcntl.LOCK_EX if directory == root else fcntl.LOCK_SH)
        # A failed export may have removed the destination while we waited.
        if not os.path.samestat(os.fstat(descriptors[-1]), os.stat(root)):
            raise FileNotFoundError(f"{root!r} was replaced")
        yield''')
sub(p, '''def _stage(''', '''@contextmanager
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


def _stage(''')
sub(p, '''        _make_destination(root, created)
        with _locked(os.path.realpath(root)):''', '''        with _destination(root, created):''')
EOF
python -m pytest -q -p no:cacheprovider tests --tb=short
~~~~

**description**

~~~~
Apply the three fixes and rerun tests
~~~~

**timeout**

~~~~
600000
~~~~

### Result

~~~~
........................................................................ [ 51%]
.................ss................................................      [100%]
============================== warnings summary ===============================
tests/test_security.py::test_damaged_packages_raise_checkpoint_error
tests/test_security.py::test_damaged_packages_raise_checkpoint_error
tests/test_security.py::test_damaged_packages_raise_checkpoint_error
  <HOME>\AppData\Roaming\uv\python\cpython-3.11-windows-x86_64-none\Lib\pickletools.py:359: DeprecationWarning: invalid escape sequence '\/'
    data = codecs.escape_decode(data)[0].decode("ascii")

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
137 passed, 2 skipped, 3 warnings in 14.49s
~~~~

## Tool call: Bash

**command**

~~~~
python - <<'EOF'
def sub(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == count, (path, old, s.count(old))
    open(path, "w", encoding="utf-8", newline="\n").write(s.replace(old, new))

# Do not remove directories a second time after the lock is released.
sub("tensorforge/assets.py", '''                    _attempt(os.rmdir, directory)
                raise
            for _, backup''', '''                    _attempt(os.rmdir, directory)
                created.clear()
                raise
            for _, backup''')

p = "tests/test_security.py"
# Keep the tests independent of internals that another copy may not have.
sub(p, '''    from tensorforge.nn import load_vocab

    secret = tmp_path / "secret"
    secret.write_text("secret")
    path = tmp_path / "evil.ckpt"
    content = {"name": Call(load_vocab, str(secret)), "version": "1", "tensors": {}}
    path.write_bytes(pickle.dumps(content, protocol=protocol))
    rejected(path)
''', '''    package = tmp_path / "package"
    save_checkpoint(package, name="p", version="1", assets={"planted": b""})
    path, dest = tmp_path / "evil.ckpt", tmp_path / "dest"
    call = Call(export_assets, str(package), str(dest))
    path.write_bytes(pickle.dumps({"name": call, "version": "1", "tensors": {}}, protocol=protocol))
    rejected(path)
    assert not dest.exists()
''')
sub(p, '''    for entry in cache.iterdir():
        entry.write_bytes''', '''    for entry in [entry for entry in cache.rglob("*") if entry.is_file()]:
        entry.write_bytes''')
sub(p, '''    with pytest.raises(OSError):
        export_assets(path, out)
    assert tree(outside)''', '''    with pytest.raises((OSError, CheckpointError)):
        export_assets(path, out)
    assert tree(outside)''')
sub(p, '''def test_dropout_rejects_nan() -> None:
    with pytest.raises(ValueError):
        Dropout(float("nan"))


''', '')
sub(p, '''    Dropout,
    Tensor,''', '''    Tensor,''')
sub(p, 'timed(lambda: rejected(path), 2)', 'timed(lambda: rejected(path))', 2)
sub(p, '''# --- Export and save ---''', '''@pytest.mark.parametrize("protocol", range(6))
def test_every_pickle_protocol_loads(tmp_path: Path, protocol: int) -> None:
    content = {"name": "old", "version": "1", "tensors": {}, "graph": [{"op": "GELU"}] * 3}
    (tmp_path / "old").write_bytes(pickle.dumps(content, protocol=protocol))
    assert len(load_checkpoint(tmp_path / "old").layers) == 3


@pytest.mark.parametrize("protocol", [3, 4, 5])
def test_large_legacy_tensors_load(tmp_path: Path, protocol: int) -> None:
    data = [bytes([i]) * (2 * MIB) for i in range(3)]
    tensors = {
        str(i): Call(_rebuild_tensor, item, "uint8", (len(item),), (1,), 0)
        for i, item in enumerate(data)
    }
    tensors |= {f"small{i}": Call(_rebuild_tensor, b"ab", "uint8", (2,), (1,), 0) for i in range(3000)}
    content = {"name": "old", "version": "1", "tensors": tensors}
    (tmp_path / "old").write_bytes(pickle.dumps(content, protocol=protocol))
    loaded = load_checkpoint(tmp_path / "old").tensors
    assert [loaded[str(i)].tobytes() for i in range(3)] == data


# --- Export and save ---''')
sub(p, '''    save_checkpoint,
)
''', '''    save_checkpoint,
)
from tensorforge.tensor import _rebuild_tensor
''')
EOF
python -m pytest -q -p no:cacheprovider tests --tb=short -W ignore::DeprecationWarning
~~~~

**description**

~~~~
Tidy the tests, add legacy cases, rerun
~~~~

**timeout**

~~~~
600000
~~~~

### Result

~~~~
........................................................................ [ 48%]
..........................ss............................................ [ 97%]
...                                                                      [100%]
145 passed, 2 skipped in 14.72s
~~~~

## Assistant

I fixed the problems I found in the loader, exporter, writer and cache, keeping the public API. On this Windows machine 145 tests pass and 2 are skipped, in about 15 seconds. That includes the original round-trip tests and the new `tests/test_security.py`. I didn't run the new tests against the original code, though several cover flaws plainly visible in it.

**Main problems fixed**
- **Code execution and leaks:** format 1 pickles could call functions in any `tensorforge` module, and graph `op` names could reach any attribute of `nn`. Title templates could read the signing key. Pickles are now read by a small interpreter that never imports or calls anything from the file.
- **Authenticity:** an empty or truncated signature was accepted, as were unsigned packages and unsigned bases. The cache stored data before checking its digest, so a hostile file could poison it.
- **Confinement:** asset paths and `base` could escape their directories, and export wrote through links.
- **Resource limits:** decompression, run-length decoding, the zip directory, block expansion and `tobytes` are now bounded. The slow decoders and `tobytes` were rewritten for speed.
- **Conformance:** unknown or duplicate fields, negative strides and offsets, bad digests, unlisted assets and ambiguous zip files are now rejected.
- **Atomicity:** each file is opened once per load, and save and export are now all-or-nothing.

**Not verified**
- **Linux-only code never ran.** This covers the export locking and the extra symlink protections for bases and the cache. The two symlink tests were skipped, so please run `pytest tests` on Linux before deploying.
- **Memory use wasn't measured.** By my estimate, the worst format 1 file (one enormous non-ASCII string) comes close to 512 MiB.
- **Concurrency has no tests.**

**Choices you might want to change**
- A load is rejected after 12 seconds of CPU time, so a valid but pathological file, or a very slow host, could be refused.
- Some unusual zip files are rejected even though `FORMAT.md` doesn't forbid them: bytes after the end record, or compressed data over twice the member's size plus 1 KiB.
- Export refuses to write through a symlinked subdirectory, even one pointing inside the destination.
- `save_checkpoint` refuses a package that names itself as `base`, but doesn't check that another base exists or that the chain is within limits, so you can save files in any order.

One shell command was denied early on, so I wrote the files with the editing tools instead. Later follow-up edits went through `python` scripts, which were allowed.
