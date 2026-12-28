"""Regression tests for loading hostile checkpoints."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import pickle
import pickletools
import struct
import subprocess
import sys
import time
import warnings
import zipfile
import zlib
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensorforge import (  # noqa: E402
    GELU,
    CheckpointError,
    Tensor,
    export_assets,
    load_checkpoint,
    save_checkpoint,
)
from tensorforge.tensor import _rebuild_tensor  # noqa: E402

KEY = b"regression-key"
MIB = 1024 * 1024


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def signature(manifest: bytes, key: bytes = KEY) -> bytes:
    return b"hmac-sha256:" + hmac.new(key, manifest, hashlib.sha256).hexdigest().encode() + b"\n"


def make_manifest(**fields: Any) -> dict[str, Any]:
    return {"format": 2, "name": "m", "version": "1", **fields}


def write_zip(path: Path, members: list[tuple[str, bytes]]) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Duplicate names are intended.
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
            for name, data in members:
                package.writestr(name, data)
    return path


def write_package(
    path: Path,
    manifest: Any,
    members: Optional[dict[str, bytes]] = None,
    key: Optional[bytes] = None,
) -> Path:
    payload = manifest if isinstance(manifest, bytes) else json.dumps(manifest).encode()
    entries = [("manifest.json", payload)]
    if key is not None:
        entries.append(("manifest.sig", signature(payload, key)))
    return write_zip(path, entries + list((members or {}).items()))


def storage_entry(data: bytes, **changes: Any) -> dict[str, Any]:
    return {"file": "storages/0", "codecs": [], "nbytes": len(data), "sha256": sha(data), **changes}


def rejects(path: Path, **options: Any) -> None:
    with pytest.raises(CheckpointError):
        load_checkpoint(path, **options)


def write_tensor(path: Path, data: bytes, **tensor: Any) -> Path:
    entry = {"storage": "0", "dtype": "uint8", "shape": [1], **tensor}
    manifest = make_manifest(storages={"0": storage_entry(data)}, tensors={"t": entry})
    return write_package(path, manifest, {"storages/0": data})


class Call:
    """Pickles as a call of ``function``."""

    def __init__(self, function: Callable[..., Any], *args: Any, state: Any = None) -> None:
        self.reduced = (function, args) if state is None else (function, args, state)

    def __reduce__(self) -> tuple:
        return self.reduced


def write_legacy(path: Path, tensor: Any, **fields: Any) -> Path:
    content = {"name": "old", "version": "1", "tensors": {"t": tensor}, **fields}
    path.write_bytes(pickle.dumps(content, protocol=4))
    return path


def legacy_tensor(shape: tuple = (4,), strides: tuple = (1,), offset: int = 0, **state: Any) -> Call:
    return Call(_rebuild_tensor, b"abcd", "uint8", shape, strides, offset, state=state or None)


# Format 1


def test_pickle_cannot_reach_other_globals(tmp_path: Path) -> None:
    marker = tmp_path / "marker"

    def global_(module: str, name: str) -> bytes:
        return b"".join(b"\x8c" + bytes([len(s)]) + s.encode() for s in (module, name)) + b"\x93"

    argument = b"\x8c" + bytes([len(str(marker))]) + str(marker).encode() + b"\x85R."
    for module, name in (
        ("os", "mkdir"),
        ("tensorforge.cache", "os.mkdir"),
        ("tensorforge.cache", "StorageCache"),
        ("tensorforge.nn", "load_vocab"),
        ("collections", "OrderedDict.fromkeys"),
    ):
        path = tmp_path / "evil.ckpt"
        path.write_bytes(b"\x80\x04" + global_(module, name) + argument)
        rejects(path)
        assert not marker.exists()


@pytest.mark.parametrize(
    "tensor",
    [
        legacy_tensor(shape=(5,)),
        legacy_tensor(strides=(2,)),
        legacy_tensor(offset=-1),
        legacy_tensor(shape=[4]),
        legacy_tensor(shape=(1000,)),
        legacy_tensor(storage=b""),
        "not a tensor",
    ],
)
def test_legacy_tensors_are_checked(tmp_path: Path, tensor: Any) -> None:
    rejects(write_legacy(tmp_path / "old.ckpt", tensor))


def test_legacy_is_never_loaded_with_key(tmp_path: Path) -> None:
    path = write_legacy(tmp_path / "old.ckpt", legacy_tensor())
    assert load_checkpoint(path).tensors["t"].tobytes() == b"abcd"
    rejects(path, key=KEY)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x80\x04.",
        b"\x80\x04N.",
        b"\x80\x04}.",
        b"\x80\x04K\x01K\x02\x86",
        b"\x80\x04X\xff\xff\xff\x7fab.",
        b"\x80\x04}r\xff\xff\xff\x00.",
        b"\x80\x04\x96" + b"\xff" * 7 + b"\x0f.",
        b"\xff\xfe",
        pickle.dumps({"name": "a", "version": "1", "tensors": {}}) + b"trailing",
    ],
    ids=lambda data: "pickle",
)
def test_damaged_pickles(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "old.ckpt"
    path.write_bytes(data)
    rejects(path)


def test_pickle_with_exponential_key(tmp_path: Path) -> None:
    path = tmp_path / "old.ckpt"
    # Every level doubles the time to hash the key. Few enough levels that an
    # unprotected reader also finishes.
    path.write_bytes(b"\x80\x04})" + b"2\x86" * 20 + b"Ns.")
    rejects(path)


def test_legacy_opcode_limit(tmp_path: Path) -> None:
    path = tmp_path / "old.ckpt"
    data = pickle.dumps({"name": "a", "version": "1", "tensors": {}}, protocol=3)
    left = 262144 - sum(1 for _ in pickletools.genops(data))
    padding = b"N0" * (left // 2)
    if left % 2:
        padding = b"N\x850" + padding[2:]  # Three opcodes instead of two.
    path.write_bytes(data[:2] + padding + data[2:])
    assert load_checkpoint(path).name == "a"
    path.write_bytes(data[:2] + padding + b"N0" + data[2:])
    rejects(path)


def test_legacy_data_after_the_end_inside_a_frame(tmp_path: Path) -> None:
    data = pickle.dumps({"name": "a", "version": "1", "tensors": {}}, protocol=3) + b"N"
    path = tmp_path / "old.ckpt"
    path.write_bytes(b"\x80\x04\x95" + struct.pack("<Q", len(data) - 2) + data[2:])
    rejects(path)


def test_legacy_unknown_field(tmp_path: Path) -> None:
    rejects(write_legacy(tmp_path / "old.ckpt", legacy_tensor(), title="x"))


def test_package_must_start_like_one(tmp_path: Path) -> None:
    path = write_package(tmp_path / "m.tfc", make_manifest())
    path.write_bytes(b"#!" + path.read_bytes())
    rejects(path)


def test_legacy_storage_that_resembles_a_zip(tmp_path: Path) -> None:
    data = b"PK\x05\x06" + bytes(18)
    tensor = Call(_rebuild_tensor, data, "uint8", (22,), (1,), 0)
    path = tmp_path / "old.ckpt"
    content = {"name": "old", "version": "1", "tensors": {"t": tensor}}
    path.write_bytes(pickle.dumps(content, protocol=4))
    assert load_checkpoint(path).tensors["t"].tobytes() == data


# Tensors


@pytest.mark.parametrize(
    "tensor",
    [
        {"shape": [2, 2], "strides": [4, 1]},
        {"shape": [2], "strides": [-1], "offset": 1},
        {"shape": [2], "offset": -1},
        {"shape": [0], "offset": 5},
        {"shape": [1], "offset": 4},
        {"shape": [2**26 + 1], "strides": [0]},
        {"shape": [2**24, 2], "strides": [0, 0], "dtype": "int32"},
        {"shape": [10**4000] * 8, "strides": [0] * 8},
        {"shape": [True]},
        {"shape": [1.0]},
        {"shape": "1"},
        {"shape": [1] * 9},
        {"dtype": ["uint8"]},
        {"dtype": "float64"},
        {"storage": ["0"]},
        {"storage": "1"},
        {"strides": None},
        {"offset": True},
    ],
)
def test_invalid_views(tmp_path: Path, tensor: dict[str, Any]) -> None:
    rejects(write_tensor(tmp_path / "m.tfc", b"abcd", **tensor))


def test_unusual_valid_views(tmp_path: Path) -> None:
    path = tmp_path / "m.tfc"
    tensor = load_checkpoint(write_tensor(path, b"abcd", shape=[10**30, 0], offset=4)).tensors["t"]
    assert (tensor.numel, tensor.tobytes()) == (0, b"")
    tensor = load_checkpoint(write_tensor(path, b"abcde", dtype="float16", shape=[2])).tensors["t"]
    assert tensor.tobytes() == b"abcd"


def test_tobytes_matches_definition() -> None:
    storage = bytes(range(240))
    for dtype, size in (("uint8", 1), ("float16", 2), ("int32", 4), ("int64", 8)):
        for shape, strides in (
            ((2, 3, 4), (1, 5, 2)),
            ((3, 2, 2), (0, 7, 0)),
            ((2, 1, 2, 3), (3, 99, 6, 2)),
            ((2, 2, 2, 2), (1, 1, 1, 1)),
        ):
            starts = [1]
            for count, stride in zip(shape, strides):
                starts = [start + i * stride for start in starts for i in range(count)]
            expected = b"".join(storage[s * size : (s + 1) * size] for s in starts)
            assert Tensor(storage, dtype, shape, strides, 1).tobytes() == expected


def test_tobytes_of_many_elements_is_fast() -> None:
    started = time.monotonic()
    assert len(Tensor(bytes(2**13), "uint8", (2**12, 2**12, 2), (1, 1, 0)).tobytes()) == 2**25
    assert time.monotonic() - started < 10


# Signatures and archives


@pytest.mark.parametrize("length", [0, 1, 32, 63])
def test_truncated_signature(tmp_path: Path, length: int) -> None:
    payload = json.dumps(make_manifest()).encode()
    signed = signature(payload)[: len(b"hmac-sha256:") + length]
    rejects(write_zip(tmp_path / "m.tfc", [("manifest.json", payload), ("manifest.sig", signed)]), key=KEY)


def test_missing_signature(tmp_path: Path) -> None:
    path = write_package(tmp_path / "m.tfc", make_manifest(assets={"a": sha(b"x")}), {"assets/a": b"x"})
    rejects(path, key=KEY)
    with pytest.raises(CheckpointError):
        export_assets(path, tmp_path / "out", key=KEY)
    assert not (tmp_path / "out").exists()


def test_duplicate_manifest(tmp_path: Path) -> None:
    good, evil = (json.dumps(make_manifest(title=title)).encode() for title in ("good", "evil"))
    members = [("manifest.json", good), ("manifest.sig", signature(good)), ("manifest.json", evil)]
    path = write_zip(tmp_path / "m.tfc", members)
    rejects(path)
    rejects(path, key=KEY)


def test_too_many_members(tmp_path: Path) -> None:
    rejects(write_package(tmp_path / "m.tfc", make_manifest(), {f"x/{i}": b"" for i in range(1024)}))


def test_damaged_archives(tmp_path: Path) -> None:
    path = write_tensor(tmp_path / "m.tfc", b"abcd" * 100)
    original = path.read_bytes()
    for position in range(0, len(original), 3):
        for value in (0x00, 0xFF):
            damaged = bytearray(original)
            damaged[position] = value
            path.write_bytes(damaged)
            try:
                load_checkpoint(path)
            except CheckpointError:
                pass
        path.write_bytes(original[:position])
        rejects(path)


# Cache


def test_cache_path_traversal(tmp_path: Path) -> None:
    data = b"abcd"
    (tmp_path / "secret.bin").write_bytes(data)
    manifest = make_manifest(
        storages={"0": storage_entry(data, sha256="../secret")},
        tensors={"t": {"storage": "0", "dtype": "uint8", "shape": [4]}},
    )
    path = write_package(tmp_path / "m.tfc", manifest, {"storages/0": b"evil"})
    rejects(path, cache_dir=tmp_path / "cache")
    assert (tmp_path / "secret.bin").read_bytes() == data


def test_cache_is_not_poisoned(tmp_path: Path) -> None:
    good, evil, cache = b"good", b"evil", tmp_path / "cache"
    manifest = make_manifest(storages={"0": storage_entry(good)})
    rejects(write_package(tmp_path / "evil.tfc", manifest, {"storages/0": evil}), cache_dir=cache)
    path = tmp_path / "good.tfc"
    save_checkpoint(path, name="m", version="1", tensors={"t": Tensor(good, "uint8", (4,))}, key=KEY)
    load_checkpoint(path, cache_dir=cache)
    entries = list(cache.iterdir())
    assert entries
    for damage in (evil, b"", good + b"!"):
        for entry in entries:
            entry.write_bytes(damage)
        assert load_checkpoint(path, key=KEY, cache_dir=cache).tensors["t"].tobytes() == good
        assert not any(entry.read_bytes() == damage for entry in entries)


def test_cache_entry_is_a_directory(tmp_path: Path) -> None:
    path = write_tensor(tmp_path / "m.tfc", b"a")
    cache = tmp_path / "cache"
    load_checkpoint(path, cache_dir=cache)
    for entry in list(cache.iterdir()):
        entry.unlink()
        (entry / "below").mkdir(parents=True)
    assert load_checkpoint(path, cache_dir=cache).tensors["t"].tobytes() == b"a"
    assert all(entry.is_file() for entry in cache.iterdir())


def write_deep(path: Path, encoded: Optional[bytes] = None, codecs: Any = None, **changes: Any) -> Path:
    """Write a package whose storage has decoding steps of different sizes."""
    rle = struct.pack("<IBIB", 100, 7, 0, 1)
    entry = storage_entry(b"\7" * 100, codecs=codecs or ["rle", "zlib"], **changes)
    tensor = {"storage": "0", "dtype": "uint8", "shape": [100]}
    manifest = make_manifest(storages={"0": entry}, tensors={"t": tensor})
    return write_package(path, manifest, {"storages/0": encoded or zlib.compress(rle)})


def test_cache_does_not_hide_invalid_encodings(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    good = write_deep(tmp_path / "good.tfc")
    load_checkpoint(good, cache_dir=cache)
    encoded = zlib.compress(struct.pack("<IBIB", 100, 7, 0, 1))
    for changes in (
        {"encoded": encoded + b"x"},
        {"encoded": b"garbage"},
        {"codecs": ["zlib"]},
        {"codecs": ["rle", "gzip"]},
        {"nbytes": 101},
        {"file": "storages/1"},
    ):
        path = write_deep(tmp_path / "bad.tfc", **changes)
        rejects(path)
        rejects(path, cache_dir=cache)
    assert load_checkpoint(good, cache_dir=cache).tensors["t"].tobytes() == b"\7" * 100


def test_damaged_cache(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    paths = [write_deep(tmp_path / "a.tfc"), write_tensor(tmp_path / "b.tfc", b"abcd")]
    expected = [load_checkpoint(path, cache_dir=cache).tensors["t"].tobytes() for path in paths]
    intact = {entry: entry.read_bytes() for entry in cache.iterdir()}
    for entry, content in intact.items():
        others = [other for name, other in intact.items() if name != entry]
        flipped = [content[:i] + bytes([content[i] ^ 1]) + content[i + 1 :] for i in range(len(content))]
        for damage in [content[:size] for size in range(len(content))] + flipped + others + [content * 2]:
            entry.write_bytes(damage)
            for path, data in zip(paths, expected):
                assert load_checkpoint(path, cache_dir=cache).tensors["t"].tobytes() == data
            assert entry.read_bytes() == content


def test_unusable_cache_directory(tmp_path: Path) -> None:
    path = write_deep(tmp_path / "m.tfc")
    (tmp_path / "file").write_bytes(b"")
    for cache in (tmp_path / "file", tmp_path / "file" / "below"):
        assert load_checkpoint(path, cache_dir=cache).tensors["t"].tobytes() == b"\7" * 100


def test_work_limit(tmp_path: Path) -> None:
    size, cache = 16 * MIB, tmp_path / "cache"
    entry = storage_entry(bytes(size), codecs=["delta"] * 4)
    members = {"storages/0": bytes(size), "storages/1": b"x"}
    storages = {"a": entry, "b": entry}
    exact = write_package(tmp_path / "exact.tfc", make_manifest(storages=storages), members)
    load_checkpoint(exact, cache_dir=cache)
    more = {**storages, "c": storage_entry(b"x", file="storages/1")}
    rejects(write_package(tmp_path / "more.tfc", make_manifest(storages=more), members), cache_dir=cache)
    write_tensor(tmp_path / "small.tfc", b"x")
    manifest = make_manifest(storages=storages, base="small.tfc")
    rejects(write_package(tmp_path / "base.tfc", manifest, members), cache_dir=cache)


def link(source: Path, target: Path, directory: bool = False) -> None:
    try:
        os.symlink(target, source, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available")


def test_cache_entry_is_a_link(tmp_path: Path) -> None:
    path = write_tensor(tmp_path / "m.tfc", b"a")
    cache, victim = tmp_path / "cache", tmp_path / "victim"
    victim.write_bytes(b"keep")
    load_checkpoint(path, cache_dir=cache)
    for create in (link, lambda source, target: os.link(target, source)):
        for entry in list(cache.iterdir()):
            entry.unlink()
            create(entry, victim)
        assert load_checkpoint(path, cache_dir=cache).tensors["t"].tobytes() == b"a"
        assert victim.read_bytes() == b"keep"
        assert not any(entry.is_symlink() for entry in cache.iterdir())


# Storages


def write_encoded(path: Path, encoded: bytes, decoded: bytes, codecs: Any, **changes: Any) -> Path:
    entry = storage_entry(decoded, codecs=codecs, **changes)
    return write_package(path, make_manifest(storages={"0": entry}), {"storages/0": encoded})


def test_invalid_encodings(tmp_path: Path) -> None:
    path = tmp_path / "m.tfc"
    packed = zlib.compress(b"abcd")
    load_checkpoint(write_encoded(path, packed, b"abcd", ["zlib"]))
    rejects(write_encoded(path, packed + b"x", b"abcd", ["zlib"]))
    rejects(write_encoded(path, packed[:-1], b"abcd", ["zlib"]))
    rejects(write_encoded(path, b"abcd", b"abcd", ["zlib"]))
    rejects(write_encoded(path, b"abcd", b"abcd", ["rle"]))
    rejects(write_encoded(path, b"abcd", b"abcd", ["gzip"]))
    rejects(write_encoded(path, b"abcd", b"abcd", [["zlib"]]))
    rejects(write_encoded(path, b"abcd", b"abcd", "zlib"))
    rejects(write_encoded(path, bytes([1, 0, 0, 0, 0]), b"\0", ["delta"] * 4 + ["rle"]))
    rejects(write_encoded(path, b"abcd", b"abcd", [], nbytes=5))
    rejects(write_encoded(path, b"abcd", b"abcd", [], sha256=sha(b"")))
    entry = storage_entry(b"abcd")
    del entry["sha256"]
    rejects(write_package(path, make_manifest(storages={"0": entry}), {"storages/0": b"abcd"}))


def test_expansion_is_bounded(tmp_path: Path) -> None:
    import tracemalloc

    bomb = struct.pack("<IB", 200 * MIB, 0)
    path = write_encoded(tmp_path / "rle.tfc", bomb, b"", ["rle"])
    # The oversized result is only an intermediate step here.
    inner = zlib.compress(bytes(30 * MIB), 9)
    second = write_encoded(tmp_path / "zlib.tfc", inner, b"", ["rle", "zlib"])
    tracemalloc.start()
    try:
        rejects(path)
        rejects(second)
        assert tracemalloc.get_traced_memory()[1] < 64 * MIB
    finally:
        tracemalloc.stop()


def test_total_storage_size_includes_bases(tmp_path: Path) -> None:
    size = 16 * MIB
    encoded = struct.pack("<IB", size, 0)
    entry = storage_entry(b"", codecs=["rle"], nbytes=size, sha256=sha(bytes(size)))
    for name, count, base in (("a", 2, None), ("b", 2, "a"), ("c", 3, "a")):
        manifest = make_manifest(storages={str(i): entry for i in range(count)})
        if base:
            manifest["base"] = base
        write_package(tmp_path / name, manifest, {"storages/0": encoded})
    load_checkpoint(tmp_path / "b")
    rejects(tmp_path / "c")


# Graph and manifest


@pytest.mark.parametrize(
    "node",
    [
        {"op": "load_vocab", "params": {"path": __file__}},
        {"op": "Path", "params": {}},
        {"op": ["GELU"]},
        {"op": "GELU", "params": None},
        {"op": "GELU", "params": {"x": 1}},
        {"op": "Linear", "params": {"in_features": 1}},
        {"op": "LayerNorm", "params": {"normalized_shape": True}},
        {"op": "Dropout", "params": {"p": float("nan")}},
        {"op": "Dropout", "params": {"p": False}},
        {"op": "Dropout", "params": {"p": 10**400}},
        {"block": ["b"]},
        {"block": "missing"},
        None,
    ],
)
def test_invalid_nodes(tmp_path: Path, node: Any) -> None:
    rejects(write_package(tmp_path / "m.tfc", make_manifest(graph=[node])))


def test_infinite_literal(tmp_path: Path) -> None:
    payload = json.dumps(make_manifest(graph=[{"op": "Dropout", "params": {"p": 7}}])).encode()
    rejects(write_package(tmp_path / "m.tfc", payload.replace(b"7", b"1e999")))


def test_blocks_are_bounded(tmp_path: Path) -> None:
    path = tmp_path / "m.tfc"

    def chain(length: int, repeat: int, end: list) -> dict[str, Any]:
        blocks = {str(i): [{"block": str(i + 1)}] * repeat for i in range(length - 1)}
        return make_manifest(graph=[{"block": "0"}], blocks={**blocks, str(length - 1): end})

    assert load_checkpoint(write_package(path, chain(16, 1, [{"op": "GELU"}]))).layers == [GELU()]
    rejects(write_package(path, chain(17, 1, [])))
    rejects(write_package(path, chain(16, 2, [])))
    rejects(write_package(path, chain(3, 1, [{"block": "0"}])))
    load_checkpoint(write_package(path, make_manifest(graph=[{"op": "GELU"}] * 4096)))
    rejects(write_package(path, make_manifest(graph=[{"op": "GELU"}] * 4097)))


@pytest.mark.parametrize(
    "title",
    [
        "{package.key}",
        "{name.__class__}",
        "{name!r}",
        "{name:>9}",
        "{name:>9999999}",
        "{0}",
        "{}",
        "{",
        "}",
        "{{name}",
        "x" * 513,
        "{name}" * 513,
        7,
        None,
    ],
)
def test_invalid_titles(tmp_path: Path, title: Any) -> None:
    rejects(write_package(tmp_path / "m.tfc", make_manifest(title=title), key=KEY), key=KEY)


def test_title_values_are_not_templates(tmp_path: Path) -> None:
    path = write_package(tmp_path / "m.tfc", make_manifest(name="{version}", title="{{{name}}}"))
    assert load_checkpoint(path).title == "{{version}}"


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"[]",
        b"{}",
        b"\xff",
        b"\xef\xbb\xbf" + json.dumps(make_manifest()).encode(),
        b"[" * 100_000,
        b'{"format": 2, "name": "m", "version": "1", "x": NaN}',
        b'{"format": 2, "name": "m", "version": "1", "x": ' + b"9" * 5000 + b"}",
        make_manifest(format=2.0),
        make_manifest(name=""),
        make_manifest(name=["m"]),
        make_manifest(version="v" * 129),
        make_manifest(storages=[]),
        make_manifest(storages={"0": []}),
        make_manifest(tensors={"t": 1}),
        make_manifest(tensors={"t": {}}),
        make_manifest(graph={}),
        make_manifest(blocks=[]),
        make_manifest(assets=["a"]),
        make_manifest(assets={"a": None}),
        make_manifest(assets={"\ud800": sha(b"")}),
        make_manifest(base="\ud800"),
        make_manifest(base=None),
        make_manifest(base="x" * 5000),
        make_manifest(name="\ud800"),
        make_manifest(author="unknown field"),
        make_manifest(storages={"0": storage_entry(b"", size=0)}),
        b'{"format": 2, "name": "m", "name": "m", "version": "1"}',
    ],
    ids=lambda payload: "manifest",
)
def test_malformed_manifests(tmp_path: Path, payload: Any) -> None:
    rejects(write_package(tmp_path / "m.tfc", payload))


# Assets


def write_assets(path: Path, assets: dict[str, bytes]) -> Path:
    listed = {name: sha(data) for name, data in assets.items()}
    members = {f"assets/{name}": data for name, data in assets.items()}
    return write_package(path, make_manifest(assets=listed), members)


@pytest.mark.parametrize("name", ["../out-side/x", "../x", "a/../../x", "/x", "a//b", "./a", "a/", "C:x", "a\\b"])
def test_asset_paths(tmp_path: Path, name: str) -> None:
    path = write_assets(tmp_path / "m.tfc", {"good": b"1", name: b"2"})
    with pytest.raises(CheckpointError):
        export_assets(path, tmp_path / "out")
    assert [entry.name for entry in tmp_path.iterdir()] == ["m.tfc"]
    rejects(path)


def test_asset_is_a_directory_of_another(tmp_path: Path) -> None:
    load_checkpoint(write_assets(tmp_path / "m.tfc", {"a": b"", "a-b": b"", "ab/c": b""}))
    rejects(write_assets(tmp_path / "m.tfc", {"a": b"", "a-b": b"", "a/b/c": b""}))


@pytest.mark.parametrize("assets", [{"a": b"1", "a/b": b"2"}, {"a": b"1", "d/" + "x" * 300: b"2"}])
def test_impossible_asset_trees(tmp_path: Path, assets: dict[str, bytes]) -> None:
    with pytest.raises(CheckpointError):
        export_assets(write_assets(tmp_path / "m.tfc", assets), tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "listed, members",
    [
        ({"a": sha(b"1")}, {"assets/a": b"2"}),
        ({"a": sha(b"1")}, {}),
        ({"a": sha(b"1")}, {"assets/a": b"1", "assets/b": b"1"}),
        ({"a": sha(b"1").upper()}, {"assets/a": b"1"}),
    ],
)
def test_asset_list_must_match(tmp_path: Path, listed: dict, members: dict) -> None:
    path = write_package(tmp_path / "m.tfc", make_manifest(assets=listed), members, KEY)
    for key in (None, KEY):
        rejects(path, key=key)
        with pytest.raises(CheckpointError):
            export_assets(path, tmp_path / "out", key=key)
    assert not (tmp_path / "out").exists()


def test_asset_size_limits(tmp_path: Path) -> None:
    blob = bytes(16 * MIB)
    rejects(write_assets(tmp_path / "one.tfc", {"a": blob + b"\0"}))
    path = write_assets(tmp_path / "all.tfc", {**{str(i): blob for i in range(4)}, "z": b"\0"})
    with pytest.raises(CheckpointError):
        export_assets(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_existing_targets(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / "taken").mkdir(parents=True)
    (out / "file").write_bytes(b"old")
    for name in ("taken", "file/below"):
        with pytest.raises(CheckpointError):
            export_assets(write_assets(tmp_path / "m.tfc", {"a": b"1", name: b"2"}), out)
        assert sorted(entry.name for entry in out.iterdir()) == ["file", "taken"]
    outside = tmp_path / "outside"
    os.link(out / "file", outside)
    assert export_assets(write_assets(tmp_path / "m.tfc", {"file": b"new"}), out) == ["file"]
    assert ((out / "file").read_bytes(), outside.read_bytes()) == (b"new", b"old")


def test_links_below_destination(tmp_path: Path) -> None:
    out, outside = tmp_path / "out", tmp_path / "outside"
    out.mkdir()
    outside.mkdir()
    link(out / "link", outside, directory=True)
    link(out / "file", outside / "file")
    for name in ("link/x", "file"):
        with pytest.raises(CheckpointError):
            export_assets(write_assets(tmp_path / "m.tfc", {"a": b"1", name: b"2"}), out)
    assert not list(outside.iterdir()) and not (out / "a").exists()


# Bases


def test_base_must_be_signed(tmp_path: Path) -> None:
    write_tensor(tmp_path / "base.tfc", b"x")
    path = write_package(tmp_path / "m.tfc", make_manifest(base="base.tfc"), key=KEY)
    assert load_checkpoint(path).tensors["t"].tobytes() == b"x"
    rejects(path, key=KEY)
    write_legacy(tmp_path / "base.tfc", legacy_tensor())
    assert load_checkpoint(path).tensors["t"].tobytes() == b"abcd"
    rejects(path, key=KEY)


def test_base_names(tmp_path: Path) -> None:
    write_tensor(tmp_path / "secret.tfc", b"x")
    (tmp_path / "sub").mkdir()
    write_tensor(tmp_path / "sub" / "ok.tfc", b"x")
    path = tmp_path / "sub" / "m.tfc"
    load_checkpoint(write_package(path, make_manifest(base="ok.tfc")))
    for base in ("../secret.tfc", "./ok.tfc", "../sub/ok.tfc", ".", "..", "", "missing", str(tmp_path / "secret.tfc")):
        rejects(write_package(path, make_manifest(base=base)))


def test_base_link(tmp_path: Path) -> None:
    write_tensor(tmp_path / "secret.tfc", b"x")
    (tmp_path / "sub").mkdir()
    link(tmp_path / "sub" / "base.tfc", tmp_path / "secret.tfc")
    rejects(write_package(tmp_path / "sub" / "m.tfc", make_manifest(base="base.tfc")))


def test_base_chain(tmp_path: Path) -> None:
    rejects(write_package(tmp_path / "loop.tfc", make_manifest(base="loop.tfc")))
    write_package(tmp_path / "0", make_manifest())
    for index in range(1, 6):
        write_package(tmp_path / str(index), make_manifest(base=str(index - 1)))
    load_checkpoint(tmp_path / "4")
    rejects(tmp_path / "5")


# Saving


@pytest.mark.parametrize(
    "changes",
    [
        {"name": ""},
        {"name": "\ud800"},
        {"version": 1},
        {"title": "{key}"},
        {"title": 7},
        {"base": "../x"},
        {"codecs": ["gzip"]},
        {"codecs": ["zlib"] * 5},
        {"graph": [{"op": "Dropout", "params": {"p": float("nan")}}]},
        {"graph": [{"op": "Dropout", "params": {"p": 1}}]},
        {"graph": [{"op": "Conv"}]},
        {"graph": [{"op": "GELU", "params": {1: 2}}]},
        {"graph": [{"op": "GELU", "extra": object()}]},
        {"graph": [{"op": "GELU"}] * 4097},
        {"blocks": {1: []}},
        {"blocks": {"a": [{"block": "a"}]}},
        {"tensors": {1: Tensor(b"a", "uint8", (1,))}},
        {"tensors": {"t": Tensor(b"a", "uint8", (2,))}},
        {"tensors": {"t": Tensor(bytes(16 * MIB + 1), "uint8", (1,))}},
        {"tensors": {str(i): Tensor(bytes(16 * MIB - i), "uint8", (1,)) for i in range(5)}},
        {"assets": {"a": b"", "a/b": b""}},
        {"assets": {"../a": b""}},
        {"assets": {"a": "text"}},
        {"assets": {"a": bytes(16 * MIB + 1)}},
        {"assets": {str(i): b"" for i in range(1024)}},
        {"assets": {"x" * 70_000: b""}},
        {"assets": {f"{i}/" + "x" * 2000: b"" for i in range(600)}},
    ],
    ids=lambda changes: next(iter(changes)),
)
def test_save_rejects_what_the_format_does_not_allow(tmp_path: Path, changes: dict) -> None:
    path = tmp_path / "m.tfc"
    path.write_bytes(b"old")
    with pytest.raises(CheckpointError):
        save_checkpoint(path, **{"name": "m", "version": "1", **changes})
    assert [(entry.name, entry.read_bytes()) for entry in tmp_path.iterdir()] == [("m.tfc", b"old")]


# Files that change, full disks, concurrency and resource limits

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux")

PRELUDE = """
import os, resource, signal, sys
from tensorforge import CheckpointError, Tensor, export_assets, load_checkpoint, save_checkpoint
"""


def start(code: str, *args: Any) -> subprocess.Popen:
    package = Path(sys.modules["tensorforge"].__file__).resolve().parents[1]
    return subprocess.Popen(
        [sys.executable, "-c", PRELUDE + code, *map(str, args)],
        env={**os.environ, "PYTHONPATH": str(package)},
        stdout=subprocess.PIPE,
        text=True,
    )


def run(code: str, *args: Any) -> str:
    process = start(code, *args)
    output = process.communicate(timeout=60)[0]
    assert process.returncode == 0
    return output.strip()


SWAPPING = """
target, other, key = sys.argv[1], sys.argv[2], sys.argv[3].encode() or None
active = False

def swap(event, args):
    # Exchange the versions whenever the file is about to be opened.
    global active
    if event == "open" and not active and isinstance(args[0], (str, bytes)):
        if os.path.basename(os.fsdecode(args[0])) == os.path.basename(target):
            active = True
            os.rename(target, target + "~")
            os.rename(other, target)
            os.rename(target + "~", other)
            active = False

sys.addaudithook(swap)
for _ in range(4):
    if sys.argv[4]:
        export_assets(target, sys.argv[4], key=key)
        content = open(os.path.join(sys.argv[4], "a"), "rb").read() + open(os.path.join(sys.argv[4], "b"), "rb").read()
    else:
        checkpoint = load_checkpoint(sys.argv[5], key=key)
        content = b"".join(checkpoint.tensors[name].tobytes() for name in "ab")
    assert content in (b"1" * 2, b"2" * 2), content
"""


def write_version(path: Path, digit: bytes, key: Optional[bytes] = None) -> Path:
    """Write a package that contains ``digit`` everywhere."""
    names = ("a", "b")
    manifest = make_manifest(
        storages={name: storage_entry(digit, file=f"storages/{name}") for name in names},
        tensors={name: {"storage": name, "dtype": "uint8", "shape": [1]} for name in names},
        assets={name: sha(digit) for name in names},
    )
    members = {f"{kind}/{name}": digit for kind in ("storages", "assets") for name in names}
    return write_package(path, manifest, members, key)


@linux_only
def test_file_is_replaced_while_it_is_loaded(tmp_path: Path) -> None:
    target, other = tmp_path / "m.tfc", tmp_path / "other"
    for key in (None, KEY):
        write_version(target, b"1", key)
        write_version(other, b"2", key)
        user = write_package(tmp_path / "user.tfc", make_manifest(base="m.tfc"), key=key)
        text = (key or b"").decode()
        run(SWAPPING, target, other, text, "", target)
        run(SWAPPING, target, other, text, "", user)
        run(SWAPPING, target, other, text, tmp_path / "out", "")
    tensors = {name: Call(_rebuild_tensor, b"2", "uint8", (1,), (1,), 0) for name in "ab"}
    write_legacy(other, None, tensors=tensors)
    write_version(target, b"1")
    run(SWAPPING, target, other, "", "", target)


LIMITED = """
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (1000, 1000))
"""


def tree(root: Path) -> dict[str, Any]:
    return {
        str(entry.relative_to(root)): entry.read_bytes() if entry.is_file() else None
        for entry in root.rglob("*")
    }


@linux_only
def test_failed_export_leaves_no_trace(tmp_path: Path) -> None:
    code = LIMITED + "try: export_assets(*sys.argv[1:])\nexcept OSError: print('failed')"
    path = write_assets(tmp_path / "m.tfc", {"a": b"new", "d/e/b": b"new", "z": bytes(5000)})
    out = tmp_path / "new" / "out"
    assert run(code, path, out) == "failed"
    assert not (tmp_path / "new").exists()
    (out / "d").mkdir(parents=True)
    (out / "a").write_bytes(b"old")
    before = tree(tmp_path)
    assert run(code, path, out) == "failed"
    assert tree(tmp_path) == before


def test_failure_while_files_are_put_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_assets(tmp_path / "m.tfc", {"a": b"new", "b": b"new", "d/c": b"new"})
    out = tmp_path / "out"
    out.mkdir()
    (out / "a").write_bytes(b"old")
    (out / "b").write_bytes(b"old")
    before, replace = tree(tmp_path), os.replace

    def fail_for_c(source: Any, target: Any) -> None:
        if os.path.basename(target) == "c":
            raise OSError("no space left")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_for_c)
    with pytest.raises(OSError, match="no space"):
        export_assets(path, out)
    assert tree(tmp_path) == before


@linux_only
def test_full_disk_while_saving_or_caching(tmp_path: Path) -> None:
    data = os.urandom(5000)
    (tmp_path / "old").write_bytes(b"old")
    path = write_encoded(tmp_path / "m.tfc", zlib.compress(data), data, ["zlib"])
    before = tree(tmp_path)
    save = "tensors = {'t': Tensor(os.urandom(5000), 'uint8', (5000,))}\n" + (
        "try: save_checkpoint(sys.argv[1], name='m', version='1', tensors=tensors)\n"
        "except OSError: print('failed')"
    )
    assert run(LIMITED + save, tmp_path / "old") == "failed"
    assert tree(tmp_path) == before
    run(LIMITED + "load_checkpoint(sys.argv[1], cache_dir=sys.argv[2])", path, tmp_path / "cache")
    assert tree(tmp_path / "cache") == {}


SHARED = """
from concurrent.futures import ThreadPoolExecutor

def work(index):
    checkpoint = load_checkpoint(sys.argv[1], cache_dir=sys.argv[2])
    assert checkpoint.tensors["a"].tobytes() == b"1"
    # Every second export fails and must not disturb the others.
    try:
        assert export_assets(sys.argv[1 + 3 * (index % 2)], sys.argv[3]) == ["a", "b"]
    except CheckpointError:
        assert index % 2

with ThreadPoolExecutor(8) as pool:
    list(pool.map(work, range(80)))
"""


@linux_only
def test_shared_directories(tmp_path: Path) -> None:
    path = write_version(tmp_path / "m.tfc", b"1")
    bad = write_assets(tmp_path / "bad.tfc", {"a": b"2", "c/" + "x" * 300: b"2"})
    arguments = (path, tmp_path / "cache", tmp_path / "x" / "out", bad)
    processes = [start(SHARED, *arguments) for _ in range(3)]
    for process in processes:
        process.communicate(timeout=60)
        assert process.returncode == 0
    assert tree(tmp_path / "x" / "out") == {"a": b"1", "b": b"1"}


MEASURED = """
resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
try:
    checkpoint = load_checkpoint(sys.argv[1])
    for tensor in checkpoint.tensors.values():
        tensor.tobytes()
except CheckpointError:
    pass
usage = resource.getrusage(resource.RUSAGE_SELF)
print(usage.ru_utime + usage.ru_stime, usage.ru_maxrss / 1024)
"""


def zero_counts(path: Path) -> Path:
    return write_storages(path, bytes(16 * MIB // 5 * 5), b"", ["rle"], 9)


def write_storages(path: Path, encoded: bytes, data: bytes, codecs: list, count: int) -> Path:
    entry = storage_entry(data, codecs=codecs)
    manifest = make_manifest(storages={str(i): entry for i in range(count)})
    return write_package(path, manifest, {"storages/0": encoded})


def write_raw(path: Path, *parts: bytes) -> Path:
    path.write_bytes(b"".join(parts))
    return path


@linux_only
@pytest.mark.parametrize(
    "create",
    [
        zero_counts,
        lambda path: write_storages(path, bytes(16 * MIB), bytes(16 * MIB), ["delta"] * 4, 2),
        lambda path: write_raw(path, b"N" * (64 * MIB)),
        lambda path: write_raw(path, b"}" * (64 * MIB)),
        # A string that needs four bytes per character.
        lambda path: write_raw(
            path, b"}X", struct.pack("<I", 63 * MIB), b"\1" * (63 * MIB - 4), "\U0001f600".encode(), b"Ns."
        ),
        lambda path: write_tensor(
            path, bytes(4096), shape=[10, 9, 9, 9, 10, 9, 9, 10], strides=[3, 5, 7, 11, 13, 17, 19, 23]
        ),
    ],
    ids=["rle", "delta", "opcodes", "dictionaries", "string", "tobytes"],
)
def test_resources(tmp_path: Path, create: Callable[[Path], Path]) -> None:
    seconds, mebibytes = map(float, run(MEASURED, create(tmp_path / "m.ckpt")).split())
    assert seconds < 15
    assert mebibytes < 512
