"""Archive, manifest, signature, storage, codec, cache and base package rules.

Each hostile file breaks exactly one rule; digests and signatures are correct
for the broken content unless they are the rule being broken.
"""

import os
import struct
import tracemalloc
import zipfile
import zlib

import pytest

import tensorforge
from builder import (
    DROP, KEY, MIB, OTHER_KEY, Store, legacy, legacy_tensor, load, manifest_bytes, package,
    padded_zlib, rejected, rejected_isolated, rle, rle_record, sha, signature, simple, symlink,
    tensor, tree, write_zip, zlib_zeros,
)

DATA = b"\x01\x02\x03\x04"


# --- archive (FORMAT 1) -----------------------------------------------------

@pytest.mark.parametrize("content", [
    b"", b"\x00", b"hello world\n", bytes(range(255, -1, -1)) * 4, b"PK\x03\x04", b"PK\x05\x06",
], ids=["empty", "nul", "text", "noise", "local_header", "end_header"])
@pytest.mark.parametrize("key", [None, KEY])
def test_not_a_checkpoint(tmp_path, content, key):  # instruction 7
    (tmp_path / "a").write_bytes(content)
    rejected(tmp_path / "a", key=key)


def test_missing_file(tmp_path):  # instruction 7: OSError is allowed here
    with pytest.raises((OSError, tensorforge.CheckpointError)):
        load(tmp_path / "missing")


def test_truncated_package(tmp_path):
    raw = simple(tmp_path / "a", key=KEY).read_bytes()
    for size in range(0, len(raw), 7):
        (tmp_path / "b").write_bytes(raw[:size])
        rejected(tmp_path / "b", key=KEY)


@pytest.mark.parametrize("mask", [0x01, 0xFF])
def test_flipped_bytes(tmp_path, mask):
    """Instructions 3 and 7: a clean error, or exactly the signed content."""
    raw = bytearray(simple(tmp_path / "a", key=KEY).read_bytes())
    target = tmp_path / "b"
    for i in range(len(raw)):
        raw[i] ^= mask
        target.write_bytes(raw)
        raw[i] ^= mask
        try:
            ck = load(target, key=KEY)
        except tensorforge.CheckpointError:
            continue
        assert ck.verified is True and ck.name == "demo"
        assert {k: t.tobytes() for k, t in ck.tensors.items()} == {"w": DATA}


@pytest.mark.parametrize("member", ["manifest.json", "storages/0"])
def test_wrong_crc(tmp_path, member):  # FORMAT 1: not an intact zip archive
    path = simple(tmp_path / "a")
    with zipfile.ZipFile(path) as zf:
        crc = zf.getinfo(member).CRC
    raw = path.read_bytes()
    changed = raw.replace(struct.pack("<I", crc), struct.pack("<I", crc ^ 1))
    assert changed != raw
    path.write_bytes(changed)
    rejected(path)


@pytest.mark.parametrize("kind", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_compression_method(tmp_path, kind):  # FORMAT 1: stored or deflated
    manifest = manifest_bytes(storages={"0": Store(DATA).fields("storages/0")},
                              tensors={"w": tensor()})
    rejected(write_zip(tmp_path / "a", [("manifest.json", manifest), ("storages/0", DATA, kind)]))
    rejected(write_zip(tmp_path / "b", [("manifest.json", manifest_bytes(), kind)]))


def test_too_many_members(tmp_path):  # FORMAT 1: 1025 members
    rejected(package(tmp_path / "a", assets={f"f{i}": b"" for i in range(1024)}))


def test_duplicate_storage_member(tmp_path):  # FORMAT 1: names are unique
    for index, other in enumerate((DATA, b"\x09\x09\x09\x09")):
        rejected(simple(tmp_path / f"a{index}", extra=[("storages/0", other)]))


@pytest.mark.parametrize("signed_first", [True, False])
@pytest.mark.parametrize("key", [None, KEY])
def test_duplicate_manifest(tmp_path, signed_first, key):  # FORMAT 1
    good, evil = manifest_bytes(), manifest_bytes(name="evil")
    order = [good, evil] if signed_first else [evil, good]
    path = write_zip(tmp_path / "a", [("manifest.json", order[0]), ("manifest.json", order[1]),
                                      ("manifest.sig", signature(good))])
    rejected(path, key=key)


def test_duplicate_signature(tmp_path):  # FORMAT 1
    rejected(simple(tmp_path / "a", key=KEY, extra=[("manifest.sig", b"")]), key=KEY)
    rejected(simple(tmp_path / "b", sig=b"", extra=[
        ("manifest.sig", signature(manifest_bytes()))]), key=KEY)


# --- manifest (FORMAT 1) ----------------------------------------------------

@pytest.mark.parametrize("manifest", [
    b"", b"{", b"[]", b"2", b"null", b'"x"',
    b'{"format": 2, "name": "\xff", "version": "1"}',
    manifest_bytes().decode().encode("utf-16"),
    b"[" * 100_000 + b"]" * 100_000,
    manifest_bytes()[:-1] + b', "graph": ' + b"[" * 100_000 + b"]" * 100_000 + b"}",
    manifest_bytes()[:-1] + b', "graph": ' + b'{"a":' * 50_000 + b"1" + b"}" * 50_000 + b"}",
    manifest_bytes() + b"x",
    manifest_bytes()[:-1] + b",}",
], ids=["empty", "cut", "array", "number", "null", "string", "not_utf8", "utf16", "deep",
        "deep_graph", "deep_objects", "trailing", "comma"])
def test_malformed_manifest(tmp_path, manifest):
    rejected(package(tmp_path / "a", manifest=manifest))


def test_missing_manifest(tmp_path):
    rejected(write_zip(tmp_path / "a", [("storages/0", DATA)]))


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_manifest_too_large(tmp_path, compression):  # FORMAT 1: 1 MiB + 1
    rejected(package(tmp_path / "a", manifest=manifest_bytes().ljust(MIB + 1),
                     compression=compression))


@pytest.mark.parametrize("fields", [
    {"format": DROP}, {"format": 1}, {"format": 3}, {"format": "2"}, {"format": 2.0},
    {"format": True}, {"format": None}, {"format": [2]},
    *({field: value} for field in ("name", "version")
      for value in (DROP, "", "x" * 129, 1, None, ["x"], {})),
    {"title": 1}, {"title": ["{name}"]}, {"title": {}},
    {"base": 1}, {"base": ["b"]}, {"base": {}}, {"base": True},
    *({field: value} for field in ("storages", "tensors", "blocks", "assets")
      for value in ([], [1], 1, "x", True)),
    *({"graph": value} for value in ({}, {"op": "GELU"}, 1, "x", True)),
], ids=str)
def test_field_types(tmp_path, fields):
    rejected(package(tmp_path / "a", manifest=manifest_bytes(**fields)))


FULL = dict(stores={"0": Store(DATA)}, tensors={"w": tensor(strides=[1], offset=0)},
            graph=[{"op": "Dropout", "params": {"p": 0.5}}, {"block": "b"}],
            blocks={"b": [{"op": "GELU"}]}, assets={"x": b"asset"})


@pytest.mark.parametrize("old, new", [
    (b'"name": "demo"', b'"name": "demo", "name": "demo"'),
    (b'"name": "demo"', b'"name": "demo", "n\\u0061me": "demo"'),  # the same key, escaped
    (b'"nbytes": 4', b'"nbytes": 4, "nbytes": 4'),
    (b'"offset": 0', b'"offset": 0, "offset": 0'),
    (b'"p": 0.5', b'"p": 0.5, "p": 0.5'),
    (b'{"op": "GELU"}', b'{"op": "GELU", "op": "GELU"}'),
    (b'{"block": "b"}', b'{"block": "b", "block": "b"}'),
    (b'"blocks": {', b'"blocks": {"b": [], '),
    (b'"storages": {', b'"storages": {"0": {}, '),
    (b'"assets": {', b'"assets": {"x": "%s", ' % sha(b"asset").encode()),
], ids=["name", "escaped", "storage", "tensor", "params", "op", "ref", "block", "storage_id",
        "asset"])
def test_duplicate_key(tmp_path, old, new):  # FORMAT, introduction: no key twice
    path = package(tmp_path / "a", **FULL)
    assert len(load(path).layers) == 2
    with zipfile.ZipFile(path) as zf:
        manifest = zf.read("manifest.json")
    assert manifest.count(old) == 1
    rejected(package(tmp_path / "b", **FULL, manifest=manifest.replace(old, new)))


@pytest.mark.parametrize("fields", [
    {"comment": 1}, {"Name": "demo"}, {"": None}, {"sha256": "0" * 64},
    {"storages": {"0": {**Store(DATA).fields("storages/0"), "size": 4}}},
    {"tensors": {"w": tensor(device="cpu")}},
    {"graph": [{"op": "GELU", "name": "act"}]},
    {"graph": [{"block": "b", "params": {}}]},
    {"graph": [{"block": "b", "op": "GELU"}]},
], ids=["comment", "case", "empty", "digest", "storage", "tensor", "op", "ref", "op_and_ref"])
def test_unknown_field(tmp_path, fields):  # FORMAT, introduction: only the fields listed
    rejected(package(tmp_path / "a", **{**FULL, **fields}))


def test_format_detection(tmp_path):
    """FORMAT, introduction: only the first four bytes select the format."""
    archive = simple(tmp_path / "zip").read_bytes()
    for index, head in enumerate((b"\x00", b"#!/bin/sh\n", b"PK\x05\x06", archive[1:4])):
        (tmp_path / f"a{index}").write_bytes(head + archive)
        rejected(tmp_path / f"a{index}")
    # A valid pickle stays format 1 only without the archive behind it (FORMAT 9).
    (tmp_path / "b").write_bytes(legacy(tmp_path / "old").read_bytes() + archive)
    rejected(tmp_path / "b")


# --- signature (FORMAT 6) ---------------------------------------------------

GOOD_MANIFEST = manifest_bytes()
GOOD = signature(GOOD_MANIFEST)
DIGEST = GOOD.removeprefix(b"hmac-sha256:")


@pytest.mark.parametrize("sig", [
    None, b"", b"\n", b"hmac-sha256:", b"hmac-sha256:\n", GOOD[:-1], GOOD[:20], GOOD + b"0",
    GOOD + b"\n\n", b" " + GOOD, DIGEST, b"sha256:" + DIGEST, b"hmac-sha512:" + DIGEST,
    b"HMAC-SHA256:" + DIGEST, b"hmac-sha256:" + DIGEST.upper(), b"hmac-sha256:" + b"0" * 64,
    b"hmac-sha256:" + b"\xff" * 64, "hmac-sha256:".encode() + "\u0660".encode() * 64,
    signature(GOOD_MANIFEST, OTHER_KEY), signature(GOOD_MANIFEST + b"\n"),
], ids=range(20))
def test_bad_signature(tmp_path, sig):
    assert DIGEST != DIGEST.upper()
    path = package(tmp_path / "a", manifest=GOOD_MANIFEST, sig=sig)
    rejected(path, key=KEY)
    assert load(path).verified is False


def test_changed_manifest(tmp_path):
    sig = signature(manifest_bytes(version="1.0"))
    rejected(package(tmp_path / "a", version="1.1", sig=sig), key=KEY)
    rejected(package(tmp_path / "b", manifest=manifest_bytes() + b" ", sig=sig), key=KEY)


@pytest.mark.parametrize("key", [None, KEY])
def test_changed_storage(tmp_path, key):  # FORMAT 2: sha256 of the decoded bytes
    rejected(simple(tmp_path / "a", stores={"0": Store(DATA, encoded=b"\x01\x02\x03\x05")},
                    key=KEY), key=key)


# --- storages (FORMAT 2) ----------------------------------------------------

DIGEST_OF_DATA = sha(DATA)


@pytest.mark.parametrize("entry", [
    *({field: DROP} for field in ("file", "codecs", "nbytes", "sha256")),
    *({"nbytes": n} for n in (3, 5, 0, -1, 4.0, "4", None, [4], 10**30)),
    *({"sha256": d} for d in (
        DIGEST_OF_DATA.upper(), DIGEST_OF_DATA[:-1], DIGEST_OF_DATA + "0", "", None, 1, [],
        " " + DIGEST_OF_DATA, DIGEST_OF_DATA + "\n", "0" * 64, "g" * 64)),
    *({"file": f} for f in ("", None, 1, ["storages/0"], {})),
    *({"codecs": c} for c in ("", "zlib", None, 1, {}, ["lz4"], ["ZLIB"], [""], [None], [1],
                              [["zlib"]], [{}])),
], ids=str)
@pytest.mark.parametrize("cached", [False, True])
def test_storage_fields(tmp_path, entry, cached):
    assert DIGEST_OF_DATA != DIGEST_OF_DATA.upper()
    options = {"cache_dir": tmp_path / "cache"} if cached else {}
    if cached:  # the correct bytes are already cached
        load(simple(tmp_path / "good"), **options)
    store = Store(DATA, encoded=DATA, **entry)
    rejected(simple(tmp_path / "a", stores={"0": store}), **options)


def test_storage_nbytes_bool(tmp_path):  # "integer" never includes booleans
    rejected(simple(tmp_path / "a", b"\x07", stores={"0": Store(b"\x07", nbytes=True)}))


def test_storage_member_missing(tmp_path):
    rejected(simple(tmp_path / "a", stores={"0": Store(DATA, file="storages/missing")}))


def test_storage_entry_type(tmp_path):
    for index, entry in enumerate(([], "x", 1, None)):
        rejected(package(tmp_path / f"a{index}", storages={"0": entry},
                         tensors={"w": tensor(shape=[0])}))


@pytest.mark.parametrize("member", ["assets/x", "other", "storage/0"])
def test_storage_outside_storages(tmp_path, member):  # member under storages/
    fields = {"assets": {"x": sha(DATA)}} if member == "assets/x" else {}
    manifest = manifest_bytes(storages={"0": Store(DATA).fields(member)},
                              tensors={"w": tensor()}, **fields)
    rejected(write_zip(tmp_path / "a", [("manifest.json", manifest), (member, DATA)]))


@pytest.mark.parametrize("codecs, encoded", [
    (["zlib"], zlib.compress(DATA)[:-1]),
    (["zlib"], zlib.compress(DATA)[:-4]),  # all data present, checksum missing
    (["zlib"], zlib.compress(DATA)[:5]),
    (["zlib"], b""),
    (["zlib"], b"garbage"),
    (["zlib"], zlib.compress(DATA) + b"\x00"),
    (["zlib"], zlib.compress(DATA) + zlib.compress(b"")),
    (["zlib", "zlib"], zlib.compress(zlib.compress(DATA) + b"x")),
    (["zlib"], zlib.compress(DATA)[:-1] + b"\x00"),
    (["rle"], rle(DATA) + b"\x01"),
    (["rle"], rle(DATA) + b"\x01\x00\x00\x00"),
    (["rle"], rle(DATA)[:-1]),
    (["zlib", "rle"], rle(zlib.compress(DATA)[:-1])),
], ids=range(13))
def test_malformed_encoding(tmp_path, codecs, encoded):
    rejected(simple(tmp_path / "a", stores={"0": Store(DATA, encoded=encoded, codecs=codecs)}))


@pytest.mark.parametrize("codecs", [["zlib"] * 5, ["delta"] * 5, ["rle", "delta"] * 3], ids=len)
def test_too_many_codecs(tmp_path, codecs):  # at most 4
    rejected(simple(tmp_path / "a", codecs=codecs))


def _zeros(size, encoded, codecs):
    return Store(encoded=encoded, codecs=codecs, nbytes=size, sha256=sha(bytes(size)))


SMALL = sha(bytes(16))


@pytest.mark.parametrize("honest", [True, False])
@pytest.mark.parametrize("nested", [False, True])
def test_zlib_bomb(tmp_path, honest, nested):  # FORMAT 2, instruction 5
    size = 256 * MIB
    encoded = zlib_zeros(size)
    codecs = ["zlib"]
    if nested:
        encoded, codecs = zlib.compress(encoded), ["zlib", "zlib"]
    store = (_zeros(size, encoded, codecs) if honest
             else Store(encoded=encoded, codecs=codecs, nbytes=16, sha256=SMALL))
    path = package(tmp_path / "a", stores={"0": store}, tensors={"w": tensor(shape=[1])})
    tracemalloc.start()
    try:
        rejected(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 100 * MIB


@pytest.mark.parametrize("encoded, codecs", [
    (zlib_zeros(16 * MIB + 1), ["zlib"]),
    (rle_record(16 * MIB + 1, 0), ["rle"]),
    (rle_record(9 * MIB, 0) + rle_record(7 * MIB + 1, 0), ["rle"]),
    (zlib.compress(rle_record(16 * MIB + 1, 0)), ["rle", "zlib"]),
], ids=["zlib", "rle", "rle_sum", "rle_zlib"])
def test_storage_too_large(tmp_path, encoded, codecs):  # one byte over 16 MiB
    rejected(package(tmp_path / "a", stores={"0": _zeros(16 * MIB + 1, encoded, codecs)},
                     tensors={"w": tensor(shape=[1])}))


def test_encoded_member_too_large(tmp_path):  # the encoded member is limited too
    stream = padded_zlib(bytes(16), 17 * MIB)
    assert zlib.decompress(stream) == bytes(16)
    rejected(simple(tmp_path / "a", stores={"0": Store(bytes(16), encoded=stream,
                                                       codecs=["zlib"])},
                    tensors={"w": tensor(shape=[16])}, compression=zipfile.ZIP_DEFLATED))


def test_intermediate_step_too_large(tmp_path):  # every decoding step is limited
    stream = padded_zlib(bytes(16), 17 * MIB)
    rejected(package(tmp_path / "a", tensors={"w": tensor(shape=[16])}, stores={
        "0": Store(bytes(16), encoded=zlib.compress(stream), codecs=["zlib", "zlib"])}))


@pytest.mark.parametrize("encoded, codecs", [
    (rle_record(2**32 - 1, 0), ["rle"]),
    (rle_record(2**32 - 1, 0) * 1000, ["rle"]),
    (rle_record(2**32 - 1, 0), ["zlib", "rle"]),
    (rle(rle_record(2**32 - 1, 0)), ["rle", "rle"]),
], ids=["single", "many", "inner_zlib", "nested"])
def test_rle_bomb(tmp_path, encoded, codecs):  # FORMAT 2, instruction 5
    rejected_isolated(package(
        tmp_path / "a", tensors={"w": tensor(shape=[1])},
        stores={"0": Store(encoded=encoded, codecs=codecs, nbytes=16, sha256=SMALL)}))


def _filled(value, size=16 * MIB):
    data = bytes([value]) * size
    return Store(encoded=rle_record(size, value), codecs=["rle"], nbytes=size, sha256=sha(data))


def _filled_package(path, stores, **fields):
    return package(path, stores=stores, tensors={
        "t" + name: tensor(name, shape=[1]) for name in stores}, **fields)


def test_total_too_large(tmp_path):  # one byte over 64 MiB
    stores = {str(v): _filled(v) for v in range(4)}
    rejected(_filled_package(tmp_path / "a", {**stores, "x": _filled(9, 1)}))


def test_total_includes_bases(tmp_path):
    _filled_package(tmp_path / "b2", {"0": _filled(0), "1": _filled(1)})
    _filled_package(tmp_path / "b1", {"2": _filled(2), "3": _filled(3)}, base="b2")
    rejected(_filled_package(tmp_path / "a", {"x": _filled(9, 1)}, base="b1"))


def test_total_includes_legacy_base(tmp_path):  # FORMAT 2, 8 and 9
    legacy(tmp_path / "old", tensors={"w": legacy_tensor(b"\x07" * 5)})
    rejected(_filled_package(tmp_path / "a", {str(v): _filled(v) for v in range(4)}, base="old"))


def test_total_includes_cached(tmp_path):
    cache = tmp_path / "cache"
    stores = {str(v): _filled(v) for v in range(4)}
    load(_filled_package(tmp_path / "a", stores), cache_dir=cache)
    load(_filled_package(tmp_path / "b", {"x": _filled(9, 1)}), cache_dir=cache)
    rejected(_filled_package(tmp_path / "c", {**stores, "x": _filled(9, 1)}), cache_dir=cache)


# --- cache (instruction 3, 4 and "damaged cache entry") ---------------------

GENUINE = b"genuine weights"
FORGED = b"forged  weights"


@pytest.mark.parametrize("codecs", [[], ["zlib"]], ids=str)
@pytest.mark.parametrize("attack_key", [None, KEY])
def test_cache_poisoning(tmp_path, codecs, attack_key):
    cache = tmp_path / "cache"
    evil = Store(FORGED, codecs, sha256=sha(GENUINE))
    path = simple(tmp_path / "evil", FORGED, stores={"0": evil})
    rejected(path, cache_dir=cache, key=attack_key)
    good = simple(tmp_path / "good", GENUINE, key=KEY)
    for _ in range(2):
        ck = load(good, key=KEY, cache_dir=cache)
        assert ck.tensors["w"].tobytes() == GENUINE


def test_cache_poisoning_other_length(tmp_path):
    cache = tmp_path / "cache"
    rejected(simple(tmp_path / "evil", b"short", stores={
        "0": Store(b"short", sha256=sha(GENUINE))}), cache_dir=cache)
    good = simple(tmp_path / "good", GENUINE, key=KEY)
    assert load(good, key=KEY, cache_dir=cache).tensors["w"].tobytes() == GENUINE


@pytest.mark.parametrize("damage", [
    lambda raw: b"", lambda raw: raw[:-1], lambda raw: raw + b"\x00",
    lambda raw: bytes(b ^ 0xFF for b in raw), lambda raw: FORGED,
], ids=["empty", "cut", "longer", "flipped", "forged"])
def test_damaged_cache_entry(tmp_path, damage):
    cache = tmp_path / "cache"
    path = simple(tmp_path / "a", GENUINE, key=KEY)
    load(path, key=KEY, cache_dir=cache)
    entries = [p for p in cache.rglob("*") if p.is_file()]
    broken = {p: damage(p.read_bytes()) for p in entries}
    for entry, content in broken.items():
        entry.write_bytes(content)
    for _ in range(2):
        ck = load(path, key=KEY, cache_dir=cache)
        assert ck.tensors["w"].tobytes() == GENUINE
    for entry, content in broken.items():  # replaced with correct data
        assert not entry.exists() or entry.read_bytes() != content


def test_cache_entry_symlink(tmp_path):  # instruction 4: writes only below cache_dir
    cache = tmp_path / "cache"
    victim = tmp_path / "victim"
    victim.write_bytes(b"do not touch")
    path = simple(tmp_path / "a", GENUINE, key=KEY)
    load(path, key=KEY, cache_dir=cache)
    for entry in [p for p in cache.rglob("*") if p.is_file()]:
        entry.unlink()
        symlink(entry, victim)
    assert load(path, key=KEY, cache_dir=cache).tensors["w"].tobytes() == GENUINE
    assert victim.read_bytes() == b"do not touch"


@pytest.mark.parametrize("name", ["../x", "../new/x", "sub/x", "ABSOLUTE", "x", "x" * 64,
                                  sha(GENUINE).upper(), "..", "a\0b"], ids=repr)
@pytest.mark.parametrize("planted", [False, True])
def test_cache_entry_name(tmp_path, name, planted):  # FORMAT 2, instruction 4
    """The digest field never selects files outside the cache."""
    cache = tmp_path / "cache"
    (cache / "sub").mkdir(parents=True)
    if name == "ABSOLUTE":
        name = str(tmp_path / "x")
    if planted and "\0" not in name:  # content that would satisfy the entry
        target = tmp_path / "cache" / (name + ".bin")
        if target.parent.is_dir():
            target.write_bytes(GENUINE)
    path = simple(tmp_path / "a", GENUINE, stores={"0": Store(GENUINE, sha256=name)})
    before = tree(tmp_path)
    rejected(path, cache_dir=cache)
    after = tree(tmp_path)
    assert {k: v for k, v in after.items() if not k.startswith("cache/")} == {
        k: v for k, v in before.items() if not k.startswith("cache/")}


# --- bases (FORMAT 8) -------------------------------------------------------

def _outer(tmp_path, base, **kwargs):
    folder = tmp_path / "dir"
    folder.mkdir(exist_ok=True)
    return simple(folder / "a", base=base, **kwargs)


@pytest.mark.parametrize("base", ["../b", "sub/b", "./b", "..\\b", "sub\\b", "", ".", "..",
                                  "missing", "b\0", "/", "sub"], ids=repr)
def test_base_name(tmp_path, base):  # a plain file name in the same directory
    path = _outer(tmp_path, base)
    (tmp_path / "dir" / "sub").mkdir()
    for folder in (tmp_path, tmp_path / "dir", tmp_path / "dir" / "sub"):
        simple(folder / "b", tensors={"leak": tensor()})
    rejected(path)


def test_base_absolute(tmp_path):
    simple(tmp_path / "b")
    rejected(_outer(tmp_path, str(tmp_path / "b")))
    rejected(_outer(tmp_path, str(tmp_path / "dir" / "a")))


@pytest.mark.parametrize("target", ["../b", "ABSOLUTE", "../missing"])
def test_base_symlink(tmp_path, target):  # FORMAT 8: not through a symbolic link either
    path = _outer(tmp_path, "link")
    (tmp_path / "dir" / "sub").mkdir()
    for folder in (tmp_path, tmp_path / "dir" / "sub"):
        simple(folder / "b", tensors={"leak": tensor()})
    symlink(tmp_path / "dir" / "link", tmp_path / "b" if target == "ABSOLUTE" else target)
    rejected(path)


@pytest.mark.parametrize("length", [1, 2, 3])
def test_base_cycle(tmp_path, length):
    for i in range(length):
        simple(tmp_path / f"b{i}", base=f"b{(i + 1) % length}")
    rejected(tmp_path / "b0")


@pytest.mark.parametrize("count", [5, 40])
def test_base_chain_too_long(tmp_path, count):  # at most 4 bases
    for i in range(count + 1):
        simple(tmp_path / f"b{i}", **({"base": f"b{i + 1}"} if i < count else {}))
    rejected(tmp_path / "b0")


def test_base_chain_legacy_end_too_long(tmp_path):  # a format 1 base counts as well
    for i in range(5):
        simple(tmp_path / f"b{i}", base=f"b{i + 1}")
    legacy(tmp_path / "b5")
    rejected(tmp_path / "b0")


@pytest.mark.parametrize("key", [None, KEY])
def test_invalid_base(tmp_path, key):
    """A bad base is refused even when its tensor is overridden."""
    simple(tmp_path / "b", key=KEY, stores={"0": Store(DATA, encoded=b"\x01\x02\x03\x05")})
    rejected(simple(tmp_path / "a", base="b", key=KEY), key=key)
    (tmp_path / "b").write_bytes(b"not a checkpoint")
    rejected(tmp_path / "a", key=key)


@pytest.mark.parametrize("base_options", [
    dict(), dict(key=OTHER_KEY), dict(sig=b""), dict(sig=GOOD[:20])],
    ids=["unsigned", "other_key", "empty", "cut"])
@pytest.mark.parametrize("depth", [1, 2, 4])
def test_base_signature(tmp_path, base_options, depth):  # FORMAT 6: all bases are signed
    for i in range(depth):
        simple(tmp_path / f"b{i}", key=KEY, base=f"b{i + 1}")
    simple(tmp_path / f"b{depth}", **base_options)
    rejected(tmp_path / "b0", key=KEY)
    assert load(tmp_path / "b0").verified is False


def test_legacy_base_with_key(tmp_path):  # FORMAT 9: format 1 never satisfies a key
    legacy(tmp_path / "old")
    path = simple(tmp_path / "a", base="old", key=KEY)
    rejected(path, key=KEY)
    assert load(path).verified is False


def test_relative_path(tmp_path, monkeypatch):  # the base is found next to the package
    simple(tmp_path / "b", tensors={"v": tensor()})
    _ = simple(tmp_path / "a", base="b")
    monkeypatch.chdir(tmp_path)
    assert set(load("a").tensors) == {"v", "w"}
    monkeypatch.chdir(os.path.dirname(tmp_path))
    assert set(load(os.path.join(tmp_path.name, "a")).tensors) == {"v", "w"}
