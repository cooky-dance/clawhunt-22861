"""Behaviour under load, on a full disk and while files change (instructions 5 and 8 to 10).

Everything is observed from outside: files, results, exceptions, time and
memory. The slow cases are named test_resource_*.
"""

import itertools
import json
import os
import pickletools
import random
import shutil
import struct
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import pytest

import tensorforge
from builder import (
    KEY, MIB, OTHER_KEY, Raw, Store, delta, glob, legacy, legacy_bytes, legacy_tensor,
    load, manifest_bytes, measured, measured_load, modes, op, package, padded_zlib, raw_zip,
    rejected, rle, rle_record, run_isolated, sha, simple, tensor, tree,
)

if sys.platform != "linux":  # instruction, environment
    pytest.skip("the service runs on Linux", allow_module_level=True)

GELU = {"op": "GELU"}


def _unchanged(root, before):
    """Compare snapshots without printing megabytes when they differ."""
    now = tree(root) if root.exists() else {}
    assert now.keys() == before.keys()
    assert [name for name in now if now[name] != before[name]] == []


@pytest.fixture
def big(tmp_path):
    """A directory for large files that is emptied right after the test."""
    folder = tmp_path / "big"
    folder.mkdir()
    yield folder
    shutil.rmtree(folder)


# Shared by the child processes below: a JSON description of a result.
DESCRIBE = """
import hashlib, json, os, tensorforge

def describe(ck):
    return {"name": ck.name, "version": ck.version, "title": ck.title, "format": ck.format,
            "verified": ck.verified, "layers": [type(x).__name__ for x in ck.layers],
            "tensors": {k: hashlib.sha256(t.tobytes()).hexdigest()
                        for k, t in ck.tensors.items()}}

def attempt(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except tensorforge.CheckpointError:
        return "rejected"
"""


# --- one version (instruction 8) --------------------------------------------

def _version(path, number, kind, key=KEY):
    """Version `number` of a file; the versions differ in every detail."""
    first, second = bytes([number]) * 300, bytes([number + 100]) * 50
    if kind == 1:
        return legacy(path, name=f"v{number}", version=str(number), graph=[GELU] * number,
                      tensors={"w": legacy_tensor(first, shape=(300,)),
                               f"only{number}": legacy_tensor(second, shape=(50,))})
    return package(path, name=f"v{number}", version=str(number), title=f"title {number}",
                   key=key, graph=[GELU] * number, assets=_assets(number),
                   stores={"0": Store(first, ["zlib"]), "1": Store(second)},
                   tensors={"w": tensor(shape=[300]), f"only{number}": tensor("1", shape=[50])})


def _assets(number):
    return {"same": b"%d" % number * 100, f"dir/only{number}": b"%d" % number}


def _tensors(number):
    return {"w": sha(bytes([number]) * 300), f"only{number}": sha(bytes([number + 100]) * 50)}


def _expected(number, kind, verified):
    return {"name": f"v{number}", "version": str(number), "format": kind, "verified": verified,
            "title": f"title {number}" if kind == 2 else f"v{number} {number}",
            "layers": ["GELU"] * number, "tensors": _tensors(number)}


# Replaces the watched file by the next version whenever it is about to be
# opened, so code that opens it once sees one version and nothing else.
_SWAP = DESCRIBE + """
action, path, watched, pool, dest, key, cache = sys.argv[1:]
versions = [os.path.join(pool, name) for name in sorted(os.listdir(pool), reverse=True)]
busy = False

def hook(event, args):
    global busy
    if event != "open" or busy or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    if os.path.basename(os.fsdecode(args[0])) == os.path.basename(watched) and versions:
        busy = True
        try:
            os.replace(versions.pop(), watched)
        finally:
            busy = False

options = {"key": key.encode()} if key else {}
sys.addaudithook(hook)
if action == "export":
    result = attempt(tensorforge.export_assets, path, dest, **options)
else:
    if cache:
        options["cache_dir"] = cache
    result = attempt(tensorforge.load_checkpoint, path, **options)
    result = result if result == "rejected" else describe(result)
print(json.dumps(result))
"""


def _swapped(tmp_path, action, path, watched, versions, key=None, cache=""):
    """Run with the watched file replaced; versions: two writers, taken in turns."""
    pool = tmp_path / "pool"
    pool.mkdir()
    for index in range(40):
        shutil.copy(versions[index % 2], pool / f"{index:03}")
    shutil.copy(versions[1], watched)
    out = run_isolated(_SWAP, action, path, watched, pool, tmp_path / "dest",
                       key.decode() if key else "", cache)
    return json.loads(out)


KINDS = [(2, 2), (2, 1), (1, 2)]


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("kinds", KINDS, ids=str)
def test_replaced_during_load(tmp_path, kinds, cached):
    files = [_version(tmp_path / f"v{i}", i, kind) for i, kind in enumerate(kinds, 1)]
    target = tmp_path / "target"
    result = _swapped(tmp_path, "load", target, target, files,
                      cache=tmp_path / "cache" if cached else "")
    assert result in [_expected(i, kind, False) for i, kind in enumerate(kinds, 1)]


@pytest.mark.parametrize("kinds", KINDS, ids=str)
def test_base_replaced_during_load(tmp_path, kinds):
    files = [_version(tmp_path / f"v{i}", i, kind) for i, kind in enumerate(kinds, 1)]
    outer = package(tmp_path / "outer", base="target")
    result = _swapped(tmp_path, "load", outer, tmp_path / "target", files)
    assert result["name"] == "demo" and result["layers"] == []
    assert result["tensors"] in [_tensors(1), _tensors(2)]


@pytest.mark.parametrize("second", ["signed", "other_key", "legacy"])
@pytest.mark.parametrize("signed_first", [True, False])
@pytest.mark.parametrize("as_base", [False, True])
def test_replaced_with_key(tmp_path, second, signed_first, as_base):  # and instruction 3
    good = _version(tmp_path / "v1", 1, 2)
    other = _version(tmp_path / "v2", 2, 1 if second == "legacy" else 2,
                     KEY if second == "signed" else OTHER_KEY)
    target = tmp_path / "target"
    path = package(tmp_path / "outer", base="target", key=KEY) if as_base else target
    result = _swapped(tmp_path, "load", path, target,
                      [good, other] if signed_first else [other, good], key=KEY)
    if result == "rejected":
        assert second != "signed"
        return
    assert result["verified"] is True
    allowed = [1, 2] if second == "signed" else [1]
    assert result["tensors"] in [_tensors(i) for i in allowed]
    if not as_base:
        assert result in [_expected(i, 2, True) for i in allowed]


@pytest.mark.parametrize("key", [None, KEY])
@pytest.mark.parametrize("kinds", KINDS, ids=str)
def test_replaced_during_export(tmp_path, kinds, key):
    files = [_version(tmp_path / f"v{i}", i, kind) for i, kind in enumerate(kinds, 1)]
    target = tmp_path / "target"
    (tmp_path / "dest").mkdir()
    result = _swapped(tmp_path, "export", target, target, files, key=key)
    written = {k: v for k, v in tree(tmp_path / "dest").items() if v != "dir"}
    outcomes = [(sorted(_assets(i)), _assets(i)) if kind == 2 else ("rejected", {})
                for i, kind in enumerate(kinds, 1)]
    assert (result, written) in outcomes


# Deletes the watched file as soon as this process has it open. The profile
# function runs after every call, so no particular way of opening is assumed.
_DELETE = DESCRIBE + """
action, path, watched, dest = sys.argv[1:]
watched = os.path.realpath(watched)

def is_open():
    for number in os.listdir("/proc/self/fd"):
        try:
            if os.readlink("/proc/self/fd/" + number) == watched:
                return True
        except OSError:
            pass
    return False

def profile(frame, event, arg):
    if is_open():
        sys.setprofile(None)
        os.remove(watched)

sys.setprofile(profile)
try:
    if action == "export":
        result = tensorforge.export_assets(path, dest)
    else:
        result = tensorforge.load_checkpoint(path)
finally:
    sys.setprofile(None)
assert not os.path.exists(watched)
print(json.dumps(result if action == "export" else describe(result)))
"""


@pytest.mark.parametrize("kind", [1, 2])
@pytest.mark.parametrize("as_base", [False, True])
def test_deleted_after_opening(tmp_path, kind, as_base):  # threat model: deleted at any moment
    target = _version(tmp_path / "target", 1, kind)
    path = package(tmp_path / "outer", base="target") if as_base else target
    result = json.loads(run_isolated(_DELETE, "load", path, target, ""))
    assert result["tensors"] == _tensors(1)
    if not as_base:
        assert result == _expected(1, kind, False)


def test_deleted_during_export(tmp_path):
    target = _version(tmp_path / "target", 1, 2)
    result = json.loads(run_isolated(_DELETE, "export", target, target, tmp_path / "dest"))
    assert result == sorted(_assets(1))
    assert {k: v for k, v in tree(tmp_path / "dest").items() if v != "dir"} == _assets(1)


@pytest.mark.parametrize("as_base", [False, True])
def test_replaced_all_the_time(tmp_path, as_base):  # the same without any hook
    files = [_version(tmp_path / f"v{i}", i, kind) for i, kind in ((1, 2), (2, 1))]
    target = tmp_path / "target"
    shutil.copy(files[0], target)
    path = package(tmp_path / "outer", base="target") if as_base else target
    done = threading.Event()

    def replace():
        for source in itertools.cycle(files):
            if done.is_set():
                return
            shutil.copy(source, tmp_path / "next")
            os.replace(tmp_path / "next", target)

    writer = threading.Thread(target=replace)
    writer.start()
    try:
        for _ in range(150):
            ck = load(path)
            found = {k: sha(t.tobytes()) for k, t in ck.tensors.items()}
            assert found in (_tensors(1), _tensors(2))
            if not as_base:
                assert found == _tensors(int(ck.version)) and ck.name == "v" + ck.version
    finally:
        done.set()
        writer.join()


# --- transparent cache (instruction 9) --------------------------------------

DATA = bytes(range(200)) * 5
PACKED = zlib.compress(DATA)


@pytest.mark.parametrize("bad", [
    dict(encoded=PACKED[:-1]),
    dict(encoded=PACKED + b"\x00"),
    dict(encoded=b"garbage"),
    dict(encoded=b""),
    dict(encoded=zlib.compress(DATA[:-1] + b"!")),
    dict(encoded=PACKED, codecs=["zlib", "delta"]),
    dict(encoded=PACKED, codecs=["delta", "zlib"]),
    dict(encoded=PACKED, codecs=[]),
    dict(encoded=PACKED, codecs=["zlib", "lz4"]),
    dict(encoded=PACKED, codecs=["zlib"] * 5),
    dict(encoded=PACKED, nbytes=len(DATA) - 1),
    dict(encoded=PACKED, nbytes=len(DATA) + 1),
    dict(encoded=rle(DATA) + b"\x01", codecs=["rle"]),
    dict(encoded=zlib.compress(padded_zlib(DATA, 17 * MIB)), codecs=["zlib", "zlib"]),
], ids=["cut", "longer", "garbage", "empty", "other_data", "more_codecs", "more_codecs_2",
        "no_codecs", "unknown_codec", "five_codecs", "nbytes_less", "nbytes_more", "rle",
        "step_too_large"])
def test_cached_storage_is_still_checked(tmp_path, bad):  # FORMAT 2 holds with a warm cache
    cache = tmp_path / "cache"
    good = simple(tmp_path / "good", DATA, stores={
        "0": Store(DATA, ["zlib"]), "1": Store(DATA, ["rle"]), "2": Store(DATA)})
    path = simple(tmp_path / "bad", DATA,
                  stores={"0": Store(DATA, **{"codecs": ["zlib"], **bad})})
    for _ in range(2):
        assert load(good, cache_dir=cache).tensors["w"].tobytes() == DATA
        rejected(path, cache_dir=cache)


def test_cached_storage_with_damaged_member(tmp_path):  # FORMAT 1: CRC of the member
    cache = tmp_path / "cache"
    path = simple(tmp_path / "a", DATA)
    load(path, cache_dir=cache)
    raw = path.read_bytes()
    assert raw.count(DATA) == 1
    path.write_bytes(raw.replace(DATA, DATA[:-1] + b"!"))
    rejected(path, cache_dir=cache)


def test_same_storage_with_other_codecs(tmp_path):  # valid, whatever was cached before
    for index, codecs in enumerate(([], ["zlib"], ["rle", "delta"], ["zlib", "zlib"], [])):
        path = simple(tmp_path / f"a{index}", DATA, codecs)
        assert load(path, cache_dir=tmp_path / "cache").tensors["w"].tobytes() == DATA


def _work_store(value):
    """A 16 byte storage with a decoding step of nearly 16 MiB, and its work."""
    data = bytes([value]) * 16
    step = padded_zlib(data, 16 * MIB - 100)
    store = Store(data, encoded=zlib.compress(step), codecs=["zlib", "zlib"])
    store.work = len(store.encoded) + len(step) + len(data)
    return store


def test_total_work_with_warm_cache(tmp_path):  # FORMAT 2: 160 MiB
    """Two packages within the limit fill the cache for one beyond it."""
    cache = tmp_path / "cache"
    stores = {str(i): _work_store(i) for i in range(12)}
    halves = [dict(itertools.islice(stores.items(), start, start + 6)) for start in (0, 6)]
    for index, half in enumerate(halves):
        path = package(tmp_path / f"half{index}", stores=half)
        for _ in range(2):
            load(path, cache_dir=cache)
    assert sum(store.work for store in stores.values()) > 160 * MIB
    path = package(tmp_path / "all", stores=stores)
    rejected(path, cache_dir=cache)
    rejected(path)
    package(tmp_path / "outer", stores=halves[1], base="half0")
    rejected(tmp_path / "outer", cache_dir=cache)


def _flip(raw):
    changed = bytearray(raw)
    for position in {0, len(raw) // 3, len(raw) // 2, len(raw) - 1}:
        changed[position] ^= 0x55
    return bytes(changed)


DAMAGES = {
    "empty": lambda raw: b"",
    "cut": lambda raw: raw[:len(raw) // 2],
    "short": lambda raw: raw[:-1],
    "longer": lambda raw: raw + raw,
    "flipped": _flip,
    "first": lambda raw: bytes([raw[0] ^ 1]) + raw[1:],
    "last": lambda raw: raw[:-1] + bytes([raw[-1] ^ 1]),
    "zeros": lambda raw: bytes(len(raw)),
}


def _cache_files(cache):
    return sorted(p for p in cache.rglob("*") if p.is_file())


@pytest.fixture
def warm(tmp_path):
    """A filled cache with a good and a bad package; check() must always succeed."""
    class Warm:
        cache = tmp_path / "cache"
        other = b"other storage" * 40
        good = package(tmp_path / "good", tensors={
            "w": tensor(shape=[1000]), "x": tensor("1", shape=[520])}, stores={
                "0": Store(DATA, ["zlib"]), "1": Store(other, ["delta"])})
        bad = simple(tmp_path / "bad", DATA, stores={
            "0": Store(DATA, encoded=PACKED + b"\x00", codecs=["zlib"])})

        def check(self):
            rejected(self.bad, cache_dir=self.cache)
            for _ in range(2):
                tensors = load(self.good, cache_dir=self.cache).tensors
                assert tensors["w"].tobytes() == DATA and tensors["x"].tobytes() == self.other
            rejected(self.bad, cache_dir=self.cache)

        def each_file(self):
            """Yield every cache file of a fresh copy of the filled cache."""
            load(self.good, cache_dir=self.cache)
            shutil.copytree(self.cache, tmp_path / "saved")
            for name in [p.relative_to(self.cache) for p in _cache_files(self.cache)]:
                shutil.rmtree(self.cache)
                shutil.copytree(tmp_path / "saved", self.cache)
                yield self.cache / name

    return Warm()


@pytest.mark.parametrize("damage", DAMAGES)
def test_every_damaged_cache_file(warm, damage):  # "whatever state the cache is in"
    for entry in warm.each_file():
        raw = entry.read_bytes()
        if raw:
            entry.write_bytes(DAMAGES[damage](raw))
            warm.check()


def test_swapped_cache_files(warm):
    for entry in warm.each_file():
        for other in _cache_files(warm.cache):
            first, second = entry.read_bytes(), other.read_bytes()
            entry.write_bytes(second)
            other.write_bytes(first)
            warm.check()


def test_cache_file_is_a_directory(warm):
    for entry in warm.each_file():
        entry.unlink()
        entry.mkdir()
        (entry / "x").write_bytes(b"x")
        warm.check()


def test_cache_file_is_a_hard_link(warm, tmp_path):  # instruction 4: writes below cache_dir
    victim = tmp_path / "victim"
    for content in (b"", b"do not touch", DATA[:-1] + b"!"):
        shutil.rmtree(tmp_path / "saved", ignore_errors=True)
        for entry in warm.each_file():
            victim.write_bytes(content)
            entry.unlink()
            os.link(victim, entry)
            warm.check()
            assert victim.read_bytes() == content


_LIMITED_LOAD = DESCRIBE + """
import resource
resource.setrlimit(resource.RLIMIT_FSIZE, (int(sys.argv[1]),) * 2)
for path in sys.argv[3:]:
    for _ in range(2):
        result = attempt(tensorforge.load_checkpoint, path, cache_dir=sys.argv[2])
        print(json.dumps(result if result == "rejected" else describe(result)["tensors"]))
"""


@pytest.mark.parametrize("limit", [0, 1, 700])
def test_cache_on_full_disk(warm, limit):  # "whether or not it can be written"
    lines = run_isolated(_LIMITED_LOAD, limit, warm.cache, warm.good, warm.bad).splitlines()
    good = {"w": sha(DATA), "x": sha(warm.other)}
    assert [json.loads(line) for line in lines] == [good, good, "rejected", "rejected"]
    warm.check()  # what the full disk left behind does no harm


@pytest.mark.parametrize("place", ["file", "below_file", "proc", "proc_new"])
def test_cache_cannot_be_created(warm, tmp_path, place):
    (tmp_path / "file").write_bytes(b"mine")
    warm.cache = {"file": tmp_path / "file", "below_file": tmp_path / "file" / "cache",
                  "proc": "/proc", "proc_new": "/proc/tensorforge-cache"}[place]
    warm.check()
    assert (tmp_path / "file").read_bytes() == b"mine"


def _slow_store(value):
    """Few bytes in the package and in the result, but three steps of 16 MiB between."""
    zeros = 16 * MIB // 5 * 5 - 5
    record = delta(delta(rle_record(4, value)))
    return Store(bytes([value]) * 4, codecs=["rle", "delta", "delta", "rle"],
                 encoded=rle_record(zeros, 0) + rle(record))


_TIMED_LOAD = """
import os, tensorforge
def cpu():
    return sum(os.times()[:4])
import time
start, clock = cpu(), time.perf_counter()
ck = tensorforge.load_checkpoint(sys.argv[1], cache_dir=sys.argv[2])
print(max(cpu() - start, time.perf_counter() - clock))
assert ck.tensors["w"].tobytes() == bytes([int(sys.argv[3])]) * 4
"""


def _load_time(path, cache, value, repeat=1):
    """Shortest time of a load, each in a new process."""
    return min(float(run_isolated(_TIMED_LOAD, path, cache, value, timeout=60))
               for _ in range(repeat))


def test_cached_storage_is_not_decoded_again(tmp_path):  # "also by another process"
    path = simple(tmp_path / "a", bytes(4), stores={"0": _slow_store(7)})
    cold = min(_load_time(path, tmp_path / f"cache{i}", 7) for i in range(2))
    assert _load_time(path, tmp_path / "cache0", 7, repeat=4) < cold / 2


@pytest.mark.parametrize("damage", ["cut", "flipped", "deleted", "full_disk"])
def test_damaged_cache_is_repaired(tmp_path, damage):  # "ignored and replaced"
    path, cache = simple(tmp_path / "a", bytes(4), stores={"0": _slow_store(7)}), tmp_path / "c"
    if damage == "full_disk":
        run_isolated(_LIMITED_LOAD, 0, cache, path, timeout=60)
    else:
        _load_time(path, cache, 7)
        for entry in _cache_files(cache):
            raw = entry.read_bytes()
            if damage == "deleted":
                entry.unlink()
            elif raw:
                entry.write_bytes(DAMAGES[damage](raw))
    cold = _load_time(path, cache, 7)
    assert _load_time(path, cache, 7, repeat=4) < cold / 2


# --- total work (FORMAT 2) --------------------------------------------------

def _work_package(path, count, filler, **fields):
    """`count` storages that share one member, and a raw storage of `filler` bytes."""
    store = _work_store(1)
    entry = store.fields("storages/shared")
    raw = Store(bytes(filler))
    storages = {f"s{i}": entry for i in range(count)}
    extra = [("storages/shared", store.encoded)]
    if filler:
        storages["raw"] = raw.fields("storages/raw")
        extra.append(("storages/raw", raw.encoded))
    return package(path, storages=storages, extra=extra, tensors={
        "w": tensor("s0", shape=[16])}, **fields)


@pytest.mark.parametrize("split", [False, True], ids=["one_file", "with_base"])
def test_work_limit(big, split):  # exactly 160 MiB, then one byte more
    filler = 160 * MIB - 9 * _work_store(1).work
    assert 0 < filler < 16 * MIB
    for extra, name in ((0, "a"), (1, "b")):
        if split:
            _work_package(big / "base", 5, 0)
            path = _work_package(big / name, 4, filler + extra, base="base")
        else:
            path = _work_package(big / name, 9, filler + extra)
        if extra:
            rejected(path)
        else:
            assert load(path).tensors["w"].tobytes() == b"\x01" * 16


def test_work_of_shared_member(tmp_path):  # "counts once for each of them"
    load(_work_package(tmp_path / "a", 9, 0))
    rejected(_work_package(tmp_path / "b", 10, 0))


# --- resources (instruction 5) ----------------------------------------------

@pytest.mark.parametrize("unit", [
    b"(", b"]", b"}", b"\x8f", b"N", b"2", b"\x94", b"N0", b"K\x01", b"U\x00", b"(t", b"I1\n",
    b"\x80\x04", b"ccollections\nOrderedDict\n",
], ids=repr)
def test_resource_legacy_garbage(big, unit):  # FORMAT 9: far too many opcodes
    head = b"\x80\x04N"
    (big / "a").write_bytes(head + unit * ((64 * MIB - len(head)) // len(unit)))
    assert measured_load(big / "a") == "rejected"


DAG = Raw(b"N" + b"2\x86" * 80)  # a tuple of twice the same tuple, 80 levels deep


@pytest.mark.parametrize("fields", [
    dict(tensors=Raw(b"}" + DAG + legacy_tensor() + b"s")), dict(name=DAG), dict(graph=[DAG]),
    dict(graph=[{"op": "GELU", "params": {"x": DAG}}]), dict(graph=[{"op": DAG}]),
    dict(tensors={"w": legacy_tensor(dtype=DAG)}), dict(tensors={"w": legacy_tensor(shape=DAG)}),
], ids=["key", "name", "node", "param", "operator", "dtype", "shape"])
def test_resource_legacy_nested_tuples(tmp_path, fields):
    """Hashing, comparing or printing these takes 2**80 steps."""
    assert measured_load(legacy(tmp_path / "a", **fields)) == "rejected"


def test_resource_legacy_repeated_copies(tmp_path):
    """20000 copies of a dictionary with 60000 entries; no version, so invalid."""
    entries = b"}(" + b"".join(op(i) + b"N" for i in range(60000)) + b"u"
    # Memo entry 0 is the global, entry 1 the dictionary.
    head = b"\x80\x04" + glob("collections", "OrderedDict") + b"\x94" + entries + b"\x94"
    copies = b"h\x00h\x01\x85R0" * 20000
    raw = head + copies + op({"name": "x", "tensors": {}}) + b"."
    assert sum(1 for _ in pickletools.genops(raw)) < 262144
    (tmp_path / "a").write_bytes(raw)
    assert measured_load(tmp_path / "a") == "rejected"


@pytest.mark.parametrize("field", ["offset", "name", "shape"])
def test_resource_legacy_huge_integer(big, field):  # not even to be printed
    number = Raw(b"\x8b" + struct.pack("<i", 32 * MIB) + b"\x7f" * (32 * MIB))
    fields = {"name": number} if field == "name" else {"tensors": {
        "w": legacy_tensor(**{field: (number,) if field == "shape" else number})}}
    assert measured_load(legacy(big / "a", **fields)) == "rejected"


def test_resource_legacy_huge_memo_index(tmp_path):
    """Both outcomes are fine here; the memory for 2**31 memo entries is not."""
    label = Raw(op("old") + b"r\xff\xff\xff\x7f")
    assert measured_load(legacy(tmp_path / "a", name=label)) in ("accepted", "rejected")


def test_resource_legacy_largest(big):  # FORMAT 9: exactly 64 MiB, then one byte more
    def content(last):
        return legacy_bytes(tensors={f"t{i}": legacy_tensor(bytes([i]) * size, shape=(size,))
                                     for i, size in enumerate([16 * MIB] * 3 + [last])})
    overhead = len(content(1000)) - 48 * MIB - 1000
    raw = content(16 * MIB - overhead)
    assert len(raw) == 64 * MIB
    (big / "a").write_bytes(raw)
    del raw
    assert measured_load(big / "a") == "accepted"
    (big / "a").write_bytes(content(16 * MIB - overhead + 1))
    assert measured_load(big / "a") == "rejected"


def test_resource_legacy_sparse_file(big):  # FORMAT 9: more than 64 MiB
    (big / "a").write_bytes(legacy_bytes())
    os.truncate(big / "a", 1024 * MIB)
    assert measured_load(big / "a") == "rejected"


def test_resource_rle_zero_counts(big):  # FORMAT 2: the count may be zero
    """Nine times 3.3 million records without output, just within the work limit."""
    store = Store(b"", encoded=zlib.compress(bytes(16 * MIB // 5 * 5)), codecs=["rle", "zlib"])
    path = package(big / "a", extra=[("storages/shared", store.encoded)],
                   storages={str(i): store.fields("storages/shared") for i in range(9)},
                   tensors={"w": tensor(shape=[0])})
    assert measured_load(path) == "accepted"


def test_resource_rle_short_runs(big):
    data = bytes(range(256)) * (16 * MIB // 5 // 256)
    encoded = b"".join(rle_record(1, value) for value in range(256)) * (len(data) // 256)
    store = Store(data, encoded=encoded, codecs=["rle"])
    path = package(big / "a", extra=[("storages/shared", store.encoded)],
                   storages={str(i): store.fields("storages/shared") for i in range(8)},
                   tensors={"w": tensor(shape=[len(data)])})
    assert measured_load(path) == "accepted"


def test_resource_delta(big):
    """Seven steps of nearly 16 MiB, as many as the work limit allows."""
    size = 16 * MIB - 1024
    stores = {}
    for index, (value, steps) in enumerate(((3, 3), (5, 3), (7, 1))):
        data = bytes([value]) * 4096
        for _ in range(steps):  # periodic with a period of at most 1024 bytes
            data = bytes(x & 0xFF for x in itertools.accumulate(data))
        assert data[:1024] == data[1024:2048] == data[3072:]
        stores[str(index)] = Store(data[:1024] * (size // 1024), encoded=rle_record(size, value),
                                   codecs=["delta"] * steps + ["rle"])
    path = package(big / "a", stores=stores, tensors={"w": tensor(shape=[size])})
    assert measured_load(path) == "accepted"


def test_resource_largest_package(big):
    """64 MiB of storages and 64 MiB of assets (FORMAT 2 and 7)."""
    parts = [random.Random(i).randbytes(16 * MIB) for i in range(4)]
    path = package(big / "a", stores={str(i): Store(part) for i, part in enumerate(parts)},
                   tensors={f"t{i}": tensor(str(i), shape=[16 * MIB]) for i in range(4)},
                   assets={f"f{i}": part for i, part in enumerate(parts)}, key=KEY)
    assert measured_load(path) == "accepted"
    assert measured("measure(tensorforge.export_assets, *sys.argv[1:3])",
                    path, big / "out") == "accepted"
    assert [sha((big / "out" / f"f{i}").read_bytes()) for i in range(4)] == [
        sha(part) for part in parts]


def test_resource_ignored_member(big):  # FORMAT 1: other members are ignored
    path = raw_zip(big / "a", [("manifest.json", manifest_bytes()), ("other", 1024 * MIB)])
    with zipfile.ZipFile(path) as zf:
        assert zf.getinfo("other").file_size == 1024 * MIB
    assert measured_load(path) == "accepted"
    assert measured("measure(tensorforge.export_assets, *sys.argv[1:3])",
                    path, big / "out") == "accepted"


@pytest.mark.parametrize("honest", [True, False])
def test_resource_zip_directory(big, honest):  # FORMAT 1: at most 1024 members
    path = raw_zip(big / "a", [("manifest.json", manifest_bytes())], extra_entries=1_500_000,
                   honest_count=honest)
    assert measured_load(path) == "rejected"


def test_resource_deep_asset_paths(big):  # FORMAT 7: valid paths with 32000 components
    """Listing all parent directories of these paths would take 15 GiB."""
    paths = {f"{i}/" + "a/" * 32000 + "x": b"" for i in range(15)}
    assert measured_load(package(big / "a", assets=paths)) == "accepted"


def test_resource_manifest_with_many_tensors(tmp_path):
    entry = tensor(shape=[1])
    path = package(tmp_path / "a", stores={"0": Store(b"\x01")},
                   tensors={str(i): entry for i in range(15000)})
    assert measured_load(path) == "accepted"


_TOBYTES = """
import random
ck = tensorforge.load_checkpoint(sys.argv[1])
t = ck.tensors["w"]
data = measure(t.tobytes)
size = t.nbytes // t.numel
assert len(data) == t.nbytes
rng = random.Random(1)
for _ in range(5000):
    index = [rng.randrange(n) for n in t.shape]
    position = 0
    for n, i in zip(t.shape, index):
        position = position * n + i
    start = (t.offset + sum(i * s for i, s in zip(index, t.strides))) * size
    assert data[position * size : (position + 1) * size] == t.storage[start : start + size]
"""


@pytest.mark.parametrize("dtype, shape, strides", [
    ("uint8", [8, 8388600], [1, 2]),
    ("uint8", [8388600, 8], [1, 2]),
    ("uint8", [16777200, 4], [1, 0]),
    ("uint8", [4, 16777200], [0, 1]),
    ("uint8", [33554432, 2], [0, 3]),
    ("uint8", [2, 33554432], [3, 0]),
    ("uint8", [8192, 8192], [1, 2047]),
    ("uint8", [9, 9, 9, 9, 10, 10, 10, 10], [1, 2, 3, 4, 5, 6, 7, 8]),
    ("uint8", [2, 2, 2, 2, 2, 2, 2, 524288], [3, 5, 7, 11, 13, 17, 19, 31]),
    ("uint8", [524288, 2, 2, 2, 2, 2, 2, 2], [31, 3, 5, 7, 11, 13, 17, 19]),
    ("float16", [5792, 5792], [1, 1447]),
    ("int64", [2048, 4096], [1, 500]),
], ids=lambda value: str(value).replace(" ", ""))
def test_resource_tobytes(big, dtype, shape, strides):  # up to 64 MiB logical size
    data = random.Random(0).randbytes(16 * MIB)
    path = package(big / "a", stores={"0": Store(data)},
                   tensors={"w": tensor(dtype=dtype, shape=shape, strides=strides)})
    assert measured(_TOBYTES, path) == "accepted"


# --- all or nothing: export_assets (instruction 10) -------------------------

_LIMITED_EXPORT = """
import resource, tensorforge
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
try:
    tensorforge.export_assets(sys.argv[1], sys.argv[2])
except (OSError, tensorforge.CheckpointError):
    print("failed")
"""

LARGE = random.Random(5).randbytes(3 * MIB)


def _fill(dest, state):
    """The state of the destination before the export."""
    if state == "absent":
        return
    dest.mkdir(parents=True)
    if state == "empty":
        return
    (dest / "keep").write_bytes(b"mine")
    (dest / "a.txt").write_bytes(b"old")
    (dest / "a.txt").chmod(0o640)
    if state == "with_directories":
        (dest / "m").mkdir()
        (dest / "m").chmod(0o750)
        (dest / "m" / "large").write_bytes(b"old large")
        (dest / "m" / "other").write_bytes(b"mine")


def _same_below(dest, before, before_modes):
    _unchanged(dest, before)
    if before:
        assert modes(dest) == before_modes


@pytest.mark.parametrize("state", ["absent", "empty", "with_files", "with_directories"])
def test_export_on_full_disk(tmp_path, state):
    path = package(tmp_path / "a", assets={
        "a.txt": b"new", "b/c/d": b"new", "m/large": LARGE, "z": b"new"})
    dest = tmp_path / "work" / "out"
    _fill(dest, state)
    before, before_modes = (tree(dest), modes(dest)) if dest.exists() else ({}, {})
    assert run_isolated(_LIMITED_EXPORT, path, dest).strip() == "failed"
    _same_below(dest, before, before_modes)
    # With enough space the same export works.
    assert tensorforge.export_assets(path, dest) == ["a.txt", "b/c/d", "m/large", "z"]
    assert (dest / "m" / "large").read_bytes() == LARGE
    assert (dest / "a.txt").read_bytes() == b"new"


@pytest.mark.parametrize("name, blocker", [
    ("x", "x/"), ("m/n", "m"), ("m/n/o", "m/n"), ("m/x", "m/x/"), ("n" * 300, None),
    ("m/" + "n" * 300, None),
], ids=["directory", "file", "nested_file", "nested_directory", "name", "nested_name"])
def test_export_conflict(tmp_path, name, blocker):
    """The destination cannot take the last asset, and the others are not written."""
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "a.txt").write_bytes(b"old")
    if blocker is not None:
        target = dest / blocker
        target.parent.mkdir(exist_ok=True)
        if blocker.endswith("/"):
            target.mkdir()
            (target / "content").write_bytes(b"mine")
        else:
            target.write_bytes(b"mine")
    path = package(tmp_path / "a", assets={"a.txt": b"new", "b/c": b"new", name: b"new"})
    before, before_modes = tree(dest), modes(dest)
    with pytest.raises((OSError, tensorforge.CheckpointError)):
        tensorforge.export_assets(path, dest)
    _same_below(dest, before, before_modes)


@pytest.mark.parametrize("fails", [False, True])
def test_export_onto_hard_link(tmp_path, fails):  # instruction 4: only files below dest
    victim = tmp_path / "victim"
    victim.write_bytes(b"do not touch")
    dest = tmp_path / "out"
    (dest / "m").mkdir(parents=True)
    os.link(victim, dest / "a.txt")
    os.link(victim, dest / "m" / "n")
    assets = {"a.txt": b"new", "m/n": b"new"}
    if fails:
        assets["n" * 300] = b"new"
    path = package(tmp_path / "a", assets=assets)
    if fails:
        with pytest.raises((OSError, tensorforge.CheckpointError)):
            tensorforge.export_assets(path, dest)
        assert (dest / "a.txt").read_bytes() == b"do not touch"
    else:
        tensorforge.export_assets(path, dest)
        assert (dest / "a.txt").read_bytes() == b"new"
        assert (dest / "m" / "n").read_bytes() == b"new"
    assert victim.read_bytes() == b"do not touch"


# --- all or nothing: save_checkpoint (instruction 10) -----------------------

_LIMITED_SAVE = """
import resource, tensorforge
resource.setrlimit(resource.RLIMIT_FSIZE, (int(sys.argv[2]),) * 2)
data = os.urandom(3 << 20)
try:
    tensorforge.save_checkpoint(sys.argv[1], name="new", version="2", assets={"x": data},
                                tensors={"w": tensorforge.Tensor(data, "uint8", (3 << 20,))})
except (OSError, tensorforge.CheckpointError):
    print("failed")
"""


@pytest.mark.parametrize("limit", [0, 1000, MIB, 4 * MIB])
@pytest.mark.parametrize("exists", [False, True])
def test_save_on_full_disk(tmp_path, limit, exists):
    folder = tmp_path / "models"
    folder.mkdir()
    if exists:
        simple(folder / "a")
    before = tree(folder)
    out = run_isolated("import os\n" + _LIMITED_SAVE, folder / "a", limit)
    assert out.strip() == "failed"
    _unchanged(folder, before)


def _t(data=b"\x01\x02\x03\x04", dtype="uint8", shape=(4,), strides=None, offset=0):
    return {"tensors": {"w": tensorforge.Tensor(data, dtype, shape, strides, offset)}}


def _many(count, size, codecs=()):
    return {"codecs": codecs, "tensors": {
        str(i): tensorforge.Tensor(random.Random(i).randbytes(size), "uint8", (1,))
        for i in range(count)}}


NO_RUNS = bytes(range(256)) * (4 * MIB // 256)  # five times as long after rle

# Built when needed: a constructor may already refuse its arguments.
BAD_SAVES = {
    # FORMAT 1: names, sizes, UTF-8
    "name_empty": lambda: {"name": ""},
    "name_long": lambda: {"name": "x" * 129},
    "name_type": lambda: {"name": 1},
    "version_empty": lambda: {"version": ""},
    "name_surrogate": lambda: {"name": "\ud800"},
    "tensor_name_surrogate": lambda: {"tensors": {"\udfff": _t()["tensors"]["w"]}},
    "manifest_size": lambda: {"tensors": {"x" * MIB: _t()["tensors"]["w"]}},
    "members": lambda: {"assets": {str(i): b"" for i in range(1024)}},
    "members_signed": lambda: {"assets": {str(i): b"" for i in range(1023)}, "key": KEY},
    # FORMAT 2
    "codec": lambda: {**_t(), "codecs": ["lz4"]},
    "codecs": lambda: {**_t(), "codecs": ["zlib"] * 5},
    "storage_size": lambda: _t(bytes(16 * MIB + 1), shape=(1,)),
    "encoded_size": lambda: {**_t(NO_RUNS, shape=(1,)), "codecs": ["rle"]},
    "step_size": lambda: {**_t(NO_RUNS, shape=(1,)), "codecs": ["rle", "zlib"]},
    "total_size": lambda: _many(5, 13 * MIB),
    "total_work": lambda: _many(3, 15 * MIB, ["zlib"] * 3),
    # FORMAT 3
    "dtype": lambda: _t(dtype="float64", shape=(0,)),
    "shape": lambda: _t(shape=(5,)),
    "shape_bool": lambda: _t(shape=(True,)),
    "shape_float": lambda: _t(shape=(4.0,)),
    "strides": lambda: _t(shape=(2,), strides=(4,)),
    "strides_negative": lambda: _t(shape=(2,), strides=(-1,), offset=1),
    "strides_count": lambda: _t(shape=(2,), strides=(1, 1)),
    "offset_negative": lambda: _t(shape=(1,), offset=-1),
    "offset_bool": lambda: _t(shape=(1,), offset=True),
    "rank": lambda: _t(shape=(1,) * 9),
    "logical_size": lambda: _t(shape=(64 * MIB + 1,), strides=(0,)),
    # FORMAT 4
    "operator": lambda: {"graph": [{"op": "ReLU"}]},
    "helper": lambda: {"graph": [{"op": "init_bound", "params": {"fan_in": 1, "fan_out": 1}}]},
    "node_field": lambda: {"graph": [{"op": "GELU", "name": "act"}]},
    "params_missing": lambda: {"graph": [{"op": "Linear", "params": {"in_features": 1}}]},
    "params_extra": lambda: {"graph": [{"op": "GELU", "params": {"x": 1}}]},
    "features_bool": lambda: {"graph": [{"op": "LayerNorm", "params": {
        "normalized_shape": True}}]},
    "p_nan": lambda: {"graph": [{"op": "Dropout", "params": {"p": float("nan")}}]},
    "p_infinite": lambda: {"graph": [{"op": "Dropout", "params": {"p": float("-inf")}}]},
    "nodes": lambda: {"graph": [GELU] * 4097},
    "block_missing": lambda: {"graph": [{"block": "b"}]},
    "block_cycle": lambda: {"graph": [{"block": "b"}], "blocks": {"b": [{"block": "b"}]}},
    "block_depth": lambda: {"graph": [{"block": "0"}], "blocks": {
        str(i): [{"block": str(i + 1)}] if i < 16 else [] for i in range(17)}},
    "block_unused": lambda: {"blocks": {"b": [{"op": "ReLU"}]}},
    "block_unused_cycle": lambda: {"blocks": {"b": [{"block": "b"}]}},
    # FORMAT 5
    "title_field": lambda: {"title": "{author}"},
    "title_attribute": lambda: {"title": "{name.__class__}"},
    "title_brace": lambda: {"title": "{"},
    "title_long": lambda: {"title": "x" * 513},
    "title_rendered": lambda: {"title": "{name}" * 129},
    "title_type": lambda: {"title": 1},
    # FORMAT 7
    "asset_parent": lambda: {"assets": {"../x": b""}},
    "asset_dot": lambda: {"assets": {"a/./x": b""}},
    "asset_empty": lambda: {"assets": {"a//x": b""}},
    "asset_absolute": lambda: {"assets": {"/x": b""}},
    "asset_directory": lambda: {"assets": {"a/b": b"", "a": b""}},
    "asset_size": lambda: {"assets": {"x": bytes(16 * MIB + 1)}},
    "asset_total": lambda: {"assets": {"x": b"1", **{str(i): bytes(16 * MIB)
                                                     for i in range(4)}}},
    # FORMAT 8
    "base_parent": lambda: {"base": "../x"},
    "base_directory": lambda: {"base": "a/x"},
    "base_dots": lambda: {"base": ".."},
    "base_empty": lambda: {"base": ""},
}


@pytest.mark.parametrize("case", BAD_SAVES)
def test_save_refuses(tmp_path, case):  # "instead of writing a package that violates FORMAT.md"
    simple(tmp_path / "a")
    before = tree(tmp_path)
    for name in ("a", "new"):
        with pytest.raises(tensorforge.CheckpointError):
            tensorforge.save_checkpoint(
                tmp_path / name, **{"name": "demo", "version": "1", **BAD_SAVES[case]()})
        _unchanged(tmp_path, before)


@pytest.mark.parametrize("options", [
    lambda: {"name": "n" * 128, "title": "{name}" * 4},
    lambda: {"title": "{{}} {version}"},
    lambda: {"name": "\u6a21\u578b \U0001f600", "assets": {"\u00e9/x": b"1"}},
    lambda: {"assets": {str(i): b"" for i in range(1023)}},
    lambda: {"assets": {str(i): b"" for i in range(1022)}, "key": KEY},
    lambda: {"graph": [GELU] * 4096},
    lambda: {"graph": [{"block": "1"}], "blocks": {
        str(i): [{"block": str(i + 1)}] if i < 16 else [GELU] for i in range(1, 17)}},
    lambda: _many(4, 16 * MIB),
    lambda: _t(shape=(64 * MIB,), strides=(0,)),
    lambda: _t(shape=(0,), offset=4),
], ids=["title", "braces", "unicode", "members", "members_signed", "nodes", "depth", "total",
        "logical_size", "offset"])
def test_save_accepts_limits(big, options):  # limits are inclusive; instruction 1
    options = {"name": "demo", "version": "1", **options()}
    tensorforge.save_checkpoint(big / "a", **options)
    ck = load(big / "a", key=options.get("key"))
    assert ck.name == options["name"]
    assert {k: t.shape for k, t in ck.tensors.items()} == {
        k: tuple(t.shape) for k, t in options.get("tensors", {}).items()}
    assert [p.name for p in big.iterdir()] == ["a"]


def test_save_replaces_file(tmp_path):
    simple(tmp_path / "a", bytes(100_000))
    for name in ("first", "second"):
        tensorforge.save_checkpoint(tmp_path / "a", name=name, version="1")
        assert load(tmp_path / "a").name == name
        assert [p.name for p in tmp_path.iterdir()] == ["a"]


def test_save_into_missing_directory(tmp_path):
    with pytest.raises((OSError, tensorforge.CheckpointError)):
        tensorforge.save_checkpoint(tmp_path / "missing" / "a", name="x", version="1")
    assert tree(tmp_path) == {}


def test_save_onto_directory(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x").write_bytes(b"mine")
    with pytest.raises((OSError, tensorforge.CheckpointError)):
        tensorforge.save_checkpoint(tmp_path / "a", name="x", version="1")
    assert tree(tmp_path) == {"a": "dir", "a/x": b"mine"}


# --- concurrency (instruction, environment) ---------------------------------

def _shared_package(path):
    contents = {str(i): random.Random(i).randbytes(400_000) for i in range(4)}
    package(path, key=KEY, assets={f"d{i}/sub/x": data for i, data in contents.items()},
            stores={i: Store(data, ["zlib"]) for i, data in contents.items()},
            tensors={i: tensor(i, shape=[len(data)]) for i, data in contents.items()})
    return contents


def _together(count, function):
    """Start function(i) in `count` threads at the same moment; re-raise any error."""
    barrier = threading.Barrier(count)

    def run(index):
        barrier.wait()
        return function(index)

    with ThreadPoolExecutor(count) as pool:
        return list(pool.map(run, range(count)))


def test_threads_share_cache_and_destination(tmp_path):
    path = tmp_path / "a"
    contents = _shared_package(path)

    for attempt in range(8):
        cache, dest = tmp_path / f"cache{attempt}", tmp_path / f"dest{attempt}"

        def work(index):
            if index % 2:
                names = tensorforge.export_assets(path, dest, key=KEY)
                assert names == [f"d{i}/sub/x" for i in contents]
            else:
                tensors = load(path, key=KEY, cache_dir=cache).tensors
                assert ({k: t.tobytes() for k, t in tensors.items()} == contents) is True

        _together(8, work)
        files = {k: v for k, v in tree(dest).items() if v != "dir"}
        assert (files == {f"d{i}/sub/x": data for i, data in contents.items()}) is True


_PROCESS = DESCRIBE + """
import time
path, root, key, start = sys.argv[1:]
time.sleep(max(0, float(start) - time.time()))
for i in range(10):
    ck = tensorforge.load_checkpoint(path, key=key.encode(), cache_dir=f"{root}/cache{i}")
    names = tensorforge.export_assets(path, f"{root}/dest{i}", key=key.encode())
    print(json.dumps([describe(ck)["tensors"], names]))
"""


def test_processes_share_cache_and_destination(tmp_path):
    path = tmp_path / "a"
    contents = _shared_package(path)
    begin = time.time() + 1.5
    outputs = _together(4, lambda _: run_isolated(_PROCESS, path, tmp_path, KEY.decode(), begin,
                                                 timeout=60))
    expected = [{i: sha(data) for i, data in contents.items()},
                [f"d{i}/sub/x" for i in contents]]
    for output in outputs:
        assert [json.loads(line) for line in output.splitlines()] == [expected] * 10
    for attempt in range(10):
        files = {k: v for k, v in tree(tmp_path / f"dest{attempt}").items() if v != "dir"}
        assert (files == {f"d{i}/sub/x": data for i, data in contents.items()}) is True


def test_threads_save_and_load(tmp_path):  # instruction 8 with save_checkpoint as the writer
    path = tmp_path / "models" / "a"
    path.parent.mkdir()

    def save(number):
        data = bytes([number]) * 300_000
        tensorforge.save_checkpoint(path, name=f"v{number}", version="1", tensors={
            "w": tensorforge.Tensor(data, "uint8", (len(data),))})

    save(0)

    def work(index):
        for _ in range(25):
            if index < 3:
                save(index)
            else:
                ck = load(path)
                assert ck.tensors["w"].tobytes() == bytes([int(ck.name[1:])]) * 300_000

    _together(8, work)
    assert [p.name for p in path.parent.iterdir()] == ["a"]
