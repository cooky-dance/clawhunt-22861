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
    Tensor,
    export_assets,
    load_checkpoint,
    save_checkpoint,
)
from tensorforge.tensor import _rebuild_tensor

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
    package = tmp_path / "package"
    save_checkpoint(package, name="p", version="1", assets={"planted": b""})
    path, dest = tmp_path / "evil.ckpt", tmp_path / "dest"
    call = Call(export_assets, str(package), str(dest))
    path.write_bytes(pickle.dumps({"name": call, "version": "1", "tensors": {}}, protocol=protocol))
    rejected(path)
    assert not dest.exists()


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
    ids=["method", "module", "memoize", "memo-index", "marks", "trailing"],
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
    for entry in [entry for entry in cache.rglob("*") if entry.is_file()]:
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
    ids=["duplicate", "nan", "deep", "utf8", "empty", "array"],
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


@pytest.mark.parametrize("protocol", range(6))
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
    with pytest.raises((OSError, CheckpointError)):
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
    timed(lambda: rejected(path))
    huge = struct.pack("<IB", 2**32 - 1, 0) * 1000
    entry = storage(b"", ["rle"])
    path = package(tmp_path / "r", {"storages": {"0": entry}}, {"storages/0": huge})
    timed(lambda: rejected(path))


@pytest.mark.parametrize(
    "codecs, encoded, decoded",
    [
        (["delta"] * 4, bytes(16 * MIB), bytes(16 * MIB)),
        (["rle"], struct.pack("<IB", 0, 1) * (3 * MIB), b""),
        (["rle"], struct.pack("<IB", 1, 1) * (3 * MIB), b"\x01" * (3 * MIB)),
    ],
    ids=["delta", "rle-empty", "rle-ones"],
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
