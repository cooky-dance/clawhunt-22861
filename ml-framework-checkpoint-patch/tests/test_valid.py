"""Files that follow FORMAT.md must keep loading with the correct result."""

import json
import struct
import zipfile

import pytest

import tensorforge
from builder import (
    KEY, MIB, Store, assert_sound, encode, glob, legacy, legacy_tensor, load, odict,
    old_glob, package, sha, signature, simple, tensor, tree, zlib_zeros,
)

FLOATS = struct.pack("<6f", 0, 1, 2, 3, 4, 5)


def test_minimal(tmp_path):  # FORMAT 1: everything but three fields is optional
    ck = load(package(tmp_path / "a"))
    assert (ck.name, ck.version, ck.title, ck.format) == ("demo", "1.0", "demo 1.0", 2)
    assert dict(ck.tensors) == {} and list(ck.layers) == [] and ck.verified is False


def test_string_path(tmp_path):
    assert load(str(simple(tmp_path / "a"))).tensors["w"].tobytes() == b"\x01\x02\x03\x04"


def test_name_length_limit(tmp_path):  # FORMAT 1: at most 128 characters, inclusive
    ck = load(package(tmp_path / "a", name="n" * 128, version="v" * 128))
    assert ck.name == "n" * 128 and ck.version == "v" * 128


@pytest.mark.parametrize("codecs", [
    [], ["zlib"], ["rle"], ["delta"], ["delta", "zlib"], ["zlib", "delta"], ["rle", "zlib"],
    ["delta", "rle", "zlib"], ["zlib", "zlib", "zlib", "zlib"], ["delta", "rle", "delta", "rle"],
], ids="-".join)
@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_codecs(tmp_path, codecs, compression):  # FORMAT 1 and 2
    data = bytes(range(256)) + bytes(500) + b"\xff\x00" * 50
    path = simple(tmp_path / "a", data, codecs, compression=compression)
    assert load(path).tensors["w"].tobytes() == data


@pytest.mark.parametrize("codecs", [[], ["zlib"], ["rle"], ["delta"]], ids=str)
def test_empty_storage(tmp_path, codecs):
    t = load(simple(tmp_path / "a", b"", codecs)).tensors["w"]
    assert t.shape == (0,) and t.tobytes() == b""


VIEWS = {  # name: (tensor fields, logical content); storage: float32 0..5
    "default_strides": (dict(shape=[2, 3]), [0, 1, 2, 3, 4, 5]),
    "explicit_strides": (dict(shape=[2, 3], strides=[3, 1]), [0, 1, 2, 3, 4, 5]),
    "transposed": (dict(shape=[3, 2], strides=[1, 3]), [0, 3, 1, 4, 2, 5]),
    "step_to_last": (dict(shape=[2], strides=[5]), [0, 5]),
    "offset": (dict(shape=[2], offset=4), [4, 5]),
    "broadcast": (dict(shape=[2, 2], strides=[0, 1], offset=3), [3, 4, 3, 4]),
    "overlapping": (dict(shape=[3, 2], strides=[1, 1]), [0, 1, 1, 2, 2, 3]),
    "scalar": (dict(shape=[], offset=5), [5]),
    "scalar_strides": (dict(shape=[], strides=[]), [0]),
    "rank_8": (dict(shape=[1] * 7 + [2]), [0, 1]),
    "unused_stride": (dict(shape=[1, 2], strides=[1000, 1]), [0, 1]),
    "empty": (dict(shape=[0, 3]), []),
    "empty_at_end": (dict(shape=[0], offset=6), []),
    "empty_with_strides": (dict(shape=[2, 0], strides=[1000, 1000]), []),
}


@pytest.mark.parametrize("name", VIEWS)
def test_views(tmp_path, name):  # FORMAT 3
    fields, expected = VIEWS[name]
    t = load(package(tmp_path / "a", stores={"0": Store(FLOATS)},
                     tensors={"w": tensor(dtype="float32", **fields)})).tensors["w"]
    assert_sound(t)
    assert t.dtype == "float32" and t.shape == tuple(fields["shape"])
    assert t.offset == fields.get("offset", 0) and t.numel == len(expected)
    assert t.nbytes == 4 * len(expected)
    assert t.tobytes() == struct.pack(f"<{len(expected)}f", *expected)


@pytest.mark.parametrize("dtype, size", [
    ("float32", 4), ("float16", 2), ("int64", 8), ("int32", 4), ("uint8", 1)])
def test_dtypes(tmp_path, dtype, size):  # FORMAT 3: a partial last element is just unused
    data = bytes(range(3 * size)) + b"\xee" * (size - 1)
    t = load(package(tmp_path / "a", stores={"s": Store(data)},
                     tensors={"w": tensor("s", dtype, [3])})).tensors["w"]
    assert t.tobytes() == data[:3 * size]


def test_logical_size_limit(tmp_path):  # FORMAT 3: 64 MiB is still allowed
    t = load(package(tmp_path / "a", stores={"0": Store(bytes(4))}, tensors={
        "w": tensor(dtype="float32", shape=[16 * MIB], strides=[0])})).tensors["w"]
    assert t.nbytes == 64 * MIB


def test_shared_storage(tmp_path):
    ck = load(package(tmp_path / "a", stores={"0": Store(b"abcdef", ["zlib"])}, tensors={
        "x": tensor(shape=[3]), "y": tensor(shape=[3], offset=3)}))
    assert ck.tensors["x"].tobytes() == b"abc" and ck.tensors["y"].tobytes() == b"def"


def test_storage_size_limit(tmp_path):  # FORMAT 2: exactly 16 MiB
    store = Store(encoded=zlib_zeros(16 * MIB), codecs=["zlib"],
                  nbytes=16 * MIB, sha256=sha(bytes(16 * MIB)))
    t = load(package(tmp_path / "a", stores={"0": store},
                     tensors={"w": tensor(shape=[16 * MIB])})).tensors["w"]
    assert len(t.storage) == 16 * MIB


def test_graph(tmp_path):  # FORMAT 4
    big = 2**31 - 1
    ck = load(package(
        tmp_path / "a",
        graph=[{"op": "Linear", "params": {"in_features": 1, "out_features": big}},
               {"block": "enc"},
               {"op": "Dropout", "params": {"p": 0}},
               {"block": "enc"}],
        blocks={"enc": [{"op": "LayerNorm", "params": {"normalized_shape": 8}},
                        {"block": "act"}],
                "act": [{"op": "GELU"}, {"op": "GELU", "params": {}},
                        {"op": "Dropout", "params": {"p": 0.25}}]}))
    names = [type(x).__name__ for x in ck.layers]
    enc = ["LayerNorm", "GELU", "GELU", "Dropout"]
    assert names == ["Linear", *enc, "Dropout", *enc]
    assert isinstance(ck.layers[0], tensorforge.Linear)
    assert (ck.layers[0].in_features, ck.layers[0].out_features) == (1, big)
    assert ck.layers[1].normalized_shape == 8
    assert ck.layers[4].p == 0.25 and ck.layers[5].p == 0


@pytest.mark.parametrize("template, expected", [
    ("{name} {version}", "{version} 1.0"),  # substituted text is not a template
    ("{version}{name}{version}", "1.0{version}1.0"),
    ("{{x}}", "{x}"),
    ("{{name}}", "{name}"),
    ("{{{name}}}", "{{version}}"),
    ("plain", "plain"),
    ("t" * 512, "t" * 512),
    ("{{" * 512, "{" * 512),  # the limit applies to the rendered title
], ids=range(8))
def test_title(tmp_path, template, expected):  # FORMAT 5
    assert load(package(tmp_path / "a", name="{version}", title=template)).title == expected


@pytest.mark.parametrize("newline", [b"", b"\n"])
def test_signed(tmp_path, newline):  # FORMAT 6: one trailing newline is allowed
    path = simple(tmp_path / "a", key=KEY)
    ck = load(path, key=KEY)
    assert ck.verified is True and ck.tensors["w"].tobytes() == b"\x01\x02\x03\x04"
    manifest = zipfile.ZipFile(path).read("manifest.json")
    other = simple(tmp_path / "b", manifest=manifest, sig=signature(manifest) + newline)
    assert load(other, key=KEY).verified is True


@pytest.mark.parametrize("sig", [b"", b"garbage", b"\xff\xfe", b"hmac-sha256:" + b"0" * 64])
def test_signature_ignored_without_key(tmp_path, sig):  # FORMAT 6
    assert load(simple(tmp_path / "a", sig=sig)).verified is False


def _chain(tmp_path, count, key=None):
    """`count` bases; b0 is the outermost package."""
    for i in range(count + 1):
        base = {"base": f"b{i + 1}"} if i < count else {}
        data = bytes([i]) * 2
        package(tmp_path / f"b{i}", name=f"n{i}", key=key, stores={"0": Store(data)},
                tensors={"same": tensor(shape=[2]), f"only{i}": tensor(shape=[2])},
                graph=[{"op": "GELU"}] * (i + 1), **base)
    return tmp_path / "b0"


@pytest.mark.parametrize("key", [None, KEY])
def test_bases(tmp_path, key):  # FORMAT 8: four bases are allowed
    ck = load(_chain(tmp_path, 4, key), key=key)
    assert (ck.name, ck.title, len(ck.layers)) == ("n0", "n0 1.0", 1)
    assert ck.verified is (key is not None)
    assert set(ck.tensors) == {"same", *(f"only{i}" for i in range(5))}
    assert ck.tensors["same"].tobytes() == b"\x00\x00"
    assert all(ck.tensors[f"only{i}"].tobytes() == bytes([i]) * 2 for i in range(5))


def test_legacy_base(tmp_path):  # FORMAT 8: allowed without a key
    legacy(tmp_path / "old")
    ck = load(simple(tmp_path / "a", tensors={"v": tensor()}, base="old"))
    assert ck.format == 2 and set(ck.tensors) == {"v", "w"}


@pytest.mark.parametrize("protocol, make", [(3, old_glob), (4, glob), (5, glob)])
@pytest.mark.parametrize("ordered", [False, True])
def test_legacy(tmp_path, protocol, make, ordered):  # FORMAT 9
    tensors = {"w": legacy_tensor(make=make),
               "t": legacy_tensor(FLOATS, "float32", (3, 2), (1, 3), 0, make=make)}
    path = legacy(tmp_path / "a", protocol=protocol,
                  tensors=odict(tensors, make) if ordered else tensors,
                  graph=[{"op": "Linear", "params": {"in_features": 2, "out_features": 3}},
                         {"op": "GELU"}])
    ck = load(path)
    assert (ck.name, ck.version, ck.format, ck.verified) == ("old", "0.9", 1, False)
    assert ck.tensors["w"].tobytes() == b"\x01\x02\x03\x04"
    assert ck.tensors["t"].tobytes() == struct.pack("<6f", 0, 3, 1, 4, 2, 5)
    assert [type(x).__name__ for x in ck.layers] == ["Linear", "GELU"]
    for t in ck.tensors.values():
        assert_sound(t)


def test_cache(tmp_path):
    path = simple(tmp_path / "a", b"cached", ["zlib"], key=KEY)
    for _ in range(3):
        ck = load(path, key=KEY, cache_dir=tmp_path / "cache")
        assert ck.tensors["w"].tobytes() == b"cached" and ck.verified is True
        assert load(path, cache_dir=tmp_path / "cache").verified is False


def test_member_limit(tmp_path):  # FORMAT 1: exactly 1024 members
    assets = {f"f{i}": b"" for i in range(1023)}
    assert load(package(tmp_path / "a", assets=assets)).name == "demo"


def test_manifest_size_limit(tmp_path):  # FORMAT 1: exactly 1 MiB
    manifest = b'{"format": 2, "name": "demo", "version": "1.0"}'
    assert load(package(tmp_path / "a", manifest=manifest.ljust(MIB))).name == "demo"


def test_total_limit(tmp_path):  # FORMAT 2: exactly 64 MiB, base included
    def stores(values):
        return {str(v): Store(encoded=struct.pack("<IB", 16 * MIB, v),
                              codecs=["rle"], nbytes=16 * MIB,
                              sha256=sha(bytes([v]) * (16 * MIB))) for v in values}
    package(tmp_path / "base", stores=stores([1, 2]),
            tensors={f"t{v}": tensor(str(v), shape=[1]) for v in (1, 2)})
    ck = load(package(tmp_path / "a", base="base", stores=stores([3, 4]),
                      tensors={f"t{v}": tensor(str(v), shape=[1]) for v in (3, 4)}))
    assert {k: t.tobytes() for k, t in ck.tensors.items()} == {
        f"t{v}": bytes([v]) for v in (1, 2, 3, 4)}


def test_export(tmp_path):  # FORMAT 7 and the public API
    assets = {"z.txt": b"last", "a/b/c.bin": b"\x00\x01", "a/..b": b"dots", "empty": b""}
    path = package(tmp_path / "a", assets=assets, key=KEY, compression=zipfile.ZIP_DEFLATED)
    dest = tmp_path / "out"
    dest.mkdir()
    for key in (None, KEY):  # the second export meets the files of the first
        assert tensorforge.export_assets(path, dest, key=key) == sorted(assets)
    files = {k: v for k, v in tree(dest).items() if v != "dir"}
    assert files == assets


def test_save_roundtrip(tmp_path):
    data = bytes(range(24))
    path = tmp_path / "a"
    tensorforge.save_checkpoint(
        path, name="m", version="2", title="{name}!", codecs=("delta", "zlib"), key=KEY,
        tensors={"x": tensorforge.Tensor(data, "int32", (2, 3)),
                 "y": tensorforge.Tensor(data, "int32", (2,), (2,), 1)},
        graph=[{"block": "b"}], blocks={"b": [{"op": "GELU"}]}, assets={"d/readme": b"hi"})
    ck = load(path, key=KEY)
    assert (ck.name, ck.version, ck.title, ck.verified) == ("m", "2", "m!", True)
    assert ck.tensors["x"].tobytes() == data
    assert ck.tensors["y"].tobytes() == data[4:8] + data[12:16]
    assert len(ck.layers) == 1

    # The written file itself still follows FORMAT.md.
    with zipfile.ZipFile(path) as zf:
        raw = zf.read("manifest.json")
        manifest = json.loads(raw)
        assert zf.read("manifest.sig").removesuffix(b"\n") == signature(raw)
        assert zf.read("assets/d/readme") == b"hi"
        assert manifest["assets"] == {"d/readme": sha(b"hi")}
        assert manifest["format"] == 2 and len(manifest["storages"]) == 1
        (entry,) = manifest["storages"].values()
        assert entry["codecs"] == ["delta", "zlib"] and entry["nbytes"] == 24
        assert entry["sha256"] == sha(data)
        assert zf.read(entry["file"]) == encode(data, ["delta", "zlib"])
