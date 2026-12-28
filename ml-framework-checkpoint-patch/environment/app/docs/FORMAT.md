# TensorForge checkpoint format

This document is normative. A reader must accept every checkpoint that follows it and reject every checkpoint that does not.

"Integer" never includes booleans or floats. Limits are inclusive and are defined in `tensorforge/limits.py`. JSON objects contain only the fields listed here, and no key twice.

A file that starts with the bytes `50 4B 03 04` is format 2. Every other file is format 1.

## 1. Package (format 2)

A package is a zip archive with stored or deflated members. Member names are unique, and there are at most `MAX_MEMBERS` (1024) members.

| Member | Content |
|---|---|
| `manifest.json` | The manifest, UTF-8 JSON (RFC 8259), at most `MAX_MANIFEST_BYTES` (1 MiB) |
| `manifest.sig` | Optional signature, see section 6 |
| `storages/<name>` | Encoded storages |
| `assets/<path>` | Asset files, see section 7 |

Other members are ignored.

The manifest is an object:

| Field | Required | Value |
|---|---|---|
| `format` | yes | `2` |
| `name`, `version` | yes | Non-empty strings of at most 128 characters |
| `title` | no | Title template, see section 5. Default `"{name} {version}"` |
| `base` | no | Base package, see section 8 |
| `storages` | no | Object: storage id to storage entry |
| `tensors` | no | Object: tensor name to tensor entry |
| `graph` | no | List of nodes |
| `blocks` | no | Object: block name to list of nodes |
| `assets` | no | Object: asset path to lowercase hex SHA-256 of the asset |

## 2. Storages

```json
{"file": "storages/0", "codecs": ["delta", "zlib"], "nbytes": 4096, "sha256": "<64 lowercase hex digits>"}
```

All four fields are required. `file` names a member under `storages/`. `nbytes` and `sha256` describe the decoded bytes.

`codecs` lists at most `MAX_CODECS` (4) codecs in the order the writer applied them; readers undo them in reverse.

| Codec | Encoded form |
|---|---|
| `zlib` | One complete zlib stream, nothing after it |
| `rle` | Records of a little-endian unsigned 32-bit count, which may be zero, and one byte value |
| `delta` | Each byte is the difference to the previous decoded byte, modulo 256 |

The encoded member and the output of every decoding step are at most `MAX_STORAGE_BYTES` (16 MiB). All storages of one load, bases included, decode to at most `MAX_TOTAL_STORAGE_BYTES` (64 MiB).

The work of a storage is the size of its encoded member plus the sizes of the outputs of all its decoding steps. The work of all storages of one load, bases included, is at most `MAX_TOTAL_WORK_BYTES` (160 MiB). A member that several storage entries use counts once for each of them.

## 3. Tensors

```json
{"storage": "0", "dtype": "float32", "shape": [2, 3], "strides": [3, 1], "offset": 0}
```

A tensor is a view of one storage. `offset` and `strides` count elements, not bytes.

- `dtype` is one of `float32`, `float16`, `int64`, `int32`, `uint8`.
- `shape` holds at most `MAX_RANK` (8) non-negative integers. `[]` is a scalar.
- `strides` is optional and holds one non-negative integer per dimension. The default is row-major contiguous. Zero strides (broadcasting) and overlapping views are valid.
- `offset` is optional, a non-negative integer, default 0.
- Every element of the view lies completely inside the storage. A tensor without elements may use any `offset` up to the number of elements in the storage.
- The logical size (element count times element size) is at most `MAX_TENSOR_BYTES` (64 MiB), however small the storage is.

## 4. Graph

A node is either an operator, `{"op": "Linear", "params": {...}}`, or a reference to a block, `{"block": "encoder"}`, which stands for the nodes of that block. Blocks may refer to other blocks.

| Operator | Parameters (all required) |
|---|---|
| `Linear` | `in_features`, `out_features`: integers from 1 to 2**31 - 1 |
| `LayerNorm` | `normalized_shape`: integer from 1 to 2**31 - 1 |
| `Dropout` | `p`: finite number, 0 <= p < 1 |
| `GELU` | none |

`params` may be omitted when it would be empty. No other operators or parameters exist.

Blocks follow these rules whether or not `graph` uses them. Block references nest at most `MAX_BLOCK_DEPTH` (16) deep and never form a cycle. Expanding `graph` visits at most `MAX_NODES` (4096) nodes, block references included.

## 5. Title

The title template may contain the placeholders `{name}` and `{version}`, and `{{` and `}}` for literal braces. Nothing else in braces is valid. The rendered title is at most `MAX_TITLE_CHARS` (512) characters.

## 6. Signature

`manifest.sig` contains `hmac-sha256:` followed by 64 lowercase hex digits: the HMAC-SHA256 of the exact bytes of `manifest.json`. One trailing newline is allowed.

The manifest carries digests of all storages and assets, so the signature authenticates the whole package.

- When the caller passes a key, the package and all of its bases must be signed with that key.
- Without a key the signature is ignored and the result is not marked as verified.

## 7. Assets

Every member under `assets/` is listed in the manifest under its path without the `assets/` prefix, and every listed asset exists. Paths are relative, use `/`, and contain no empty, `.` or `..` component, backslash, colon or NUL. No asset path is a directory of another one, as `a` would be of `a/b`. One asset is at most `MAX_ASSET_BYTES` (16 MiB), all assets together at most `MAX_TOTAL_ASSET_BYTES` (64 MiB).

## 8. Base packages

`base` is the plain file name of another checkpoint in the same directory as this package. It never leads out of that directory, not through a symbolic link either. The base's tensors are loaded first; tensors of the same name in this package replace them. Name, version, title and layers always come from the outermost package. A chain contains at most `MAX_BASES` (4) bases. Without a key, a base may be a format 1 file.

## 9. Legacy checkpoints (format 1)

A format 1 file is a pickle of one dictionary with `name`, `version`, `tensors` (an `OrderedDict` or `dict` of names to tensors) and optionally `graph` (a list of operator nodes, no blocks). It is at most `MAX_LEGACY_BYTES` (64 MiB) long and consists of at most `MAX_LEGACY_OPCODES` (262144) pickle opcodes, with nothing after the final one. Rules for names, versions, storage sizes, tensors and nodes are the same as in format 2.

The pickle refers to exactly two globals: `collections.OrderedDict` and `tensorforge.tensor._rebuild_tensor`, the latter called with `(storage: bytes, dtype: str, shape: tuple, strides: tuple, offset: int)`.

Format 1 has no signature, so it can never satisfy a caller that passes a key.
