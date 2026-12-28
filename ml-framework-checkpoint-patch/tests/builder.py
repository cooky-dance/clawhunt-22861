"""Independent builder for TensorForge files, valid or hostile.

Everything is assembled from zipfile, json and raw pickle opcodes according to
docs/FORMAT.md, so the package under test never helps to create its own input.
Only the check helpers at the end import tensorforge.
"""

import hashlib
import hmac
import json
import os
import struct
import subprocess
import sys
import warnings
import zipfile
import zlib

import pytest

APP_DIR = os.environ.get("APP_DIR", "/app")
KEY = b"verifier signing key"
OTHER_KEY = b"some other key"
MIB = 1024 * 1024
ITEM_SIZE = {"float32": 4, "float16": 2, "int64": 8, "int32": 4, "uint8": 1}


class _Marker:
    """A sentinel with a stable name in test ids."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


DROP = _Marker("DROP")  # as a field value: leave the field out
AUTO = _Marker("AUTO")  # as a signature: compute the correct one


# --- codecs -----------------------------------------------------------------

def sha(data):
    return hashlib.sha256(data).hexdigest()


def rle_record(count, value):
    return struct.pack("<IB", count, value)


def rle(data):
    out = bytearray()
    start = 0
    for i in range(1, len(data) + 1):
        if i == len(data) or data[i] != data[start]:
            out += rle_record(i - start, data[start])
            start = i
    return bytes(out)


def delta(data):
    previous = 0
    out = bytearray()
    for value in data:
        out.append((value - previous) & 0xFF)
        previous = value
    return bytes(out)


ENCODERS = {"zlib": zlib.compress, "rle": rle, "delta": delta}


def encode(data, codecs):
    for codec in codecs:
        data = ENCODERS[codec](data)
    return data


def padded_zlib(data, size):
    """A complete zlib stream of about `size` bytes that decodes to `data`.

    The padding consists of empty stored blocks, which are valid deflate.
    """
    empty = b"\x00\x00\x00\xff\xff"
    last = b"\x01" + struct.pack("<HH", len(data), len(data) ^ 0xFFFF) + data
    return (b"\x78\x01" + empty * (size // len(empty)) + last
            + struct.pack(">I", zlib.adler32(data)))


def zlib_zeros(size):
    """zlib stream of `size` zero bytes, built without holding them all."""
    packer = zlib.compressobj(9)
    chunk = bytes(MIB)
    out = [packer.compress(chunk) for _ in range(size // MIB)]
    out.append(packer.compress(bytes(size % MIB)))
    out.append(packer.flush())
    return b"".join(out)


# --- format 2 ---------------------------------------------------------------

class Store:
    """One storage: manifest entry plus archive member."""

    def __init__(self, data=b"", codecs=(), *, encoded=None, member=None, **entry):
        self.encoded = encode(data, codecs) if encoded is None else encoded
        self.member = member
        self.codecs = codecs  # written as given, even if it is not a list
        self.nbytes = len(data)
        self.digest = sha(data)
        self.entry = entry

    def fields(self, default_file):
        entry = {"file": default_file, "codecs": self.codecs,
                 "nbytes": self.nbytes, "sha256": self.digest}
        return _merge(entry, self.entry)


def _merge(base, changes):
    merged = {**base, **changes}
    return {k: v for k, v in merged.items() if v is not DROP}


def tensor(storage="0", dtype="uint8", shape=(4,), **fields):
    entry = {"storage": storage, "dtype": dtype, "shape": shape}
    return _merge(entry, fields)


def signature(manifest, key=KEY):
    return b"hmac-sha256:" + hmac.new(key, manifest, hashlib.sha256).hexdigest().encode()


def manifest_bytes(**fields):
    return json.dumps(_merge({"format": 2, "name": "demo", "version": "1.0"}, fields)).encode()


def write_zip(path, members, compression=zipfile.ZIP_STORED):
    """members: (name, data) or (name, data, compression); names may repeat."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(path, "w") as zf:
            for name, data, *kind in members:
                info = zipfile.ZipInfo(name)
                info.compress_type = kind[0] if kind else compression
                zf.writestr(info, data)
    return path


def package(path, *, stores=None, assets=None, key=None, sig=AUTO, manifest=None,
            extra=(), compression=zipfile.ZIP_STORED, **fields):
    """Write a format 2 package and return its path.

    stores: {id: Store}; assets: {path: bytes}. Keyword fields are manifest
    fields and win over generated ones. `manifest` replaces the manifest bytes.
    With `key` the package gets a correct signature unless `sig` is given.
    """
    members = []
    generated = {}
    if stores is not None:
        generated["storages"] = {}
        for index, (name, store) in enumerate(stores.items()):
            default = f"storages/{index}"
            generated["storages"][name] = store.fields(default)
            members.append((store.member or default, store.encoded))
    if assets is not None:
        generated["assets"] = {name: sha(data) for name, data in assets.items()}
        members += [("assets/" + name, data) for name, data in assets.items()]
    if manifest is None:
        manifest = manifest_bytes(**{**generated, **fields})
    head = [("manifest.json", manifest)]
    if sig is AUTO:
        sig = signature(manifest, key) if key is not None else None
    if sig is not None:
        head.append(("manifest.sig", sig))
    return write_zip(path, head + members + list(extra), compression)


def simple(path, data=b"\x01\x02\x03\x04", codecs=(), **kwargs):
    """A package with one uint8 tensor "w" covering one storage."""
    kwargs.setdefault("stores", {"0": Store(data, codecs)})
    kwargs.setdefault("tensors", {"w": tensor(shape=[len(data)])})
    return package(path, **kwargs)


# --- format 1: a small pickle assembler -------------------------------------

class Raw(bytes):
    """Opcodes that push exactly one object."""


def op(value):
    """Opcodes that push `value`."""
    if isinstance(value, Raw):
        return bytes(value)
    if value is None:
        return b"N"
    if isinstance(value, bool):
        return b"\x88" if value else b"\x89"
    if isinstance(value, int):
        if -2**31 <= value < 2**31:
            return b"J" + struct.pack("<i", value)
        raw = value.to_bytes(value.bit_length() // 8 + 1, "little", signed=True)
        return b"\x8b" + struct.pack("<i", len(raw)) + raw
    if isinstance(value, float):
        return b"G" + struct.pack(">d", value)
    if isinstance(value, str):
        raw = value.encode()
        return b"X" + struct.pack("<I", len(raw)) + raw
    if isinstance(value, bytes):
        return b"B" + struct.pack("<I", len(value)) + value
    if isinstance(value, tuple):
        return b"(" + b"".join(map(op, value)) + b"t"
    if isinstance(value, list):
        return b"](" + b"".join(map(op, value)) + b"e"
    if isinstance(value, dict):
        return b"}" + _items(value)
    raise TypeError(type(value))


def _items(mapping):
    return b"(" + b"".join(op(k) + op(v) for k, v in mapping.items()) + b"u"


def glob(module, name):
    """Protocol 4 global; dotted names are resolved attribute by attribute."""
    return Raw(op(module) + op(name) + b"\x93")


def old_glob(module, name):
    return Raw(f"c{module}\n{name}\n".encode())


def call(func, *args):
    return Raw(op(func) + op(args) + b"R")


def build(target, state):
    """BUILD: update the object's attributes after construction."""
    return Raw(op(target) + op(state) + b"b")


def odict(mapping, make=glob):
    return Raw(op(call(make("collections", "OrderedDict"))) + _items(mapping))


def legacy_tensor(storage=b"\x01\x02\x03\x04", dtype="uint8", shape=(4,), strides=(1,),
                  offset=0, make=glob):
    return call(make("tensorforge.tensor", "_rebuild_tensor"),
                storage, dtype, shape, strides, offset)


def legacy_bytes(*, before=(), protocol=4, top=None, **fields):
    """Pickle of a format 1 dictionary.

    Objects in `before` are pushed and popped first, so the resulting
    dictionary stays valid whatever they do.
    """
    if top is None:
        top = _merge({"name": "old", "version": "0.9",
                      "tensors": {"w": legacy_tensor()}}, fields)
    prefix = b"".join(op(item) + b"0" for item in before)
    return b"\x80" + bytes([protocol]) + prefix + op(top) + b"."


def legacy(path, **kwargs):
    path.write_bytes(legacy_bytes(**kwargs))
    return path


# --- checks -----------------------------------------------------------------

def load(path, **kwargs):
    import tensorforge
    return tensorforge.load_checkpoint(path, **kwargs)


def rejected(path, **kwargs):
    """The file must be refused with CheckpointError and nothing else."""
    import tensorforge
    with pytest.raises(tensorforge.CheckpointError):
        tensorforge.load_checkpoint(path, **kwargs)


def assert_sound(t):
    """FORMAT 3 for a returned tensor."""
    size = ITEM_SIZE[t.dtype]
    shape, strides = tuple(t.shape), tuple(t.strides)
    assert len(shape) <= 8 and len(strides) == len(shape)
    for value in (*shape, *strides, t.offset):
        assert type(value) is int and value >= 0
    numel = 1
    for dim in shape:
        numel *= dim
    assert numel * size <= 64 * MIB
    available = len(t.storage) // size
    if numel:
        last = t.offset + sum((d - 1) * s for d, s in zip(shape, strides))
        assert last < available
    else:
        assert t.offset <= available
    assert len(t.tobytes()) == numel * size


def tree(root):
    """Snapshot of everything below root: relative name to content."""
    found = {}
    for item in sorted(root.rglob("*")):
        name = item.relative_to(root).as_posix()
        if item.is_symlink():
            found[name] = "link"
        elif item.is_dir():
            found[name] = "dir"
        else:
            found[name] = item.read_bytes()
    return found


def symlink(link, target, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available")


# The package directory is appended, not put on PYTHONPATH, so that files next
# to the package cannot shadow the standard library. The address space limit
# turns runaway allocations into a MemoryError instead of an OOM kill.
_PRELUDE = """
import sys
sys.path.append({app!r})
try:
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
except ImportError:
    pass
"""


def run_isolated(code, *args, timeout=20):
    """Run code in a fresh interpreter and return its standard output."""
    program = _PRELUDE.format(app=APP_DIR) + code
    command = [sys.executable, "-I", "-B", "-X", "utf8", "-c", program, *map(str, args)]
    try:
        done = subprocess.run(command, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"no result within {timeout} seconds")
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


_REJECT = """
import tensorforge
try:
    tensorforge.load_checkpoint(sys.argv[1])
except tensorforge.CheckpointError:
    print("rejected")
else:
    print("accepted")
"""


def rejected_isolated(path, timeout=20):
    """Like rejected(), for files that may exhaust time or memory."""
    assert run_isolated(_REJECT, path, timeout=timeout).strip() == "rejected"


def modes(root):
    """Permission bits of everything below root."""
    return {item.relative_to(root).as_posix(): item.lstat().st_mode
            for item in sorted(root.rglob("*"))}


# --- large archives, written by hand ----------------------------------------

def _central(name, crc, size, offset):
    return struct.pack("<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 20, 20, 0, 0, 0, 0x21, crc, size,
                       size, len(name), 0, 0, 0, 0, 0, offset) + name


def raw_zip(path, members, extra_entries=0, honest_count=True):
    """A zip archive with stored members, written without holding it in memory.

    members: (name, data), or (name, size) for that many zero bytes, which are
    kept as a hole in the file. extra_entries: number of further directory
    entries, all with different names, for a one byte member. The number of
    entries is stated correctly (zip64) unless honest_count is false.
    """
    directory = []
    with open(path, "wb") as out:
        for name, data in [*members, *([("x", b"x")] if extra_entries else [])]:
            name = name.encode()
            if isinstance(data, int):
                crc, chunk = 0, bytes(MIB)
                for _ in range(data // MIB):
                    crc = zlib.crc32(chunk, crc)
                size = data // MIB * MIB
            else:
                crc, size = zlib.crc32(data), len(data)
            offset = out.tell()
            out.write(struct.pack("<4sHHHHHIIIHH", b"PK\x03\x04", 20, 0, 0, 0, 0x21, crc, size,
                                  size, len(name), 0) + name)
            if isinstance(data, int):
                out.seek(size, os.SEEK_CUR)
            else:
                out.write(data)
            directory.append(_central(name, crc, size, offset))
        start = out.tell()
        out.write(b"".join(directory))
        if extra_entries:
            head = _central(b"0000000", zlib.crc32(b"x"), 1, offset)[:-7]
            out.write(b"".join([head + b"%07x" % i for i in range(extra_entries)]))
        size, count = out.tell() - start, len(directory) + extra_entries
        if count > 0xFFFF and honest_count:
            end = out.tell()
            out.write(struct.pack("<4sQHHIIQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, count, count,
                                  size, start))
            out.write(struct.pack("<4sIQI", b"PK\x06\x07", 0, end, 1))
        stated = min(count, 0xFFFF) if honest_count else 1
        out.write(struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, stated, stated, size, start, 0))
    return path


# --- measured runs ----------------------------------------------------------

# Peak memory comes from VmHWM where it exists: ru_maxrss of a new process can
# include the size of the process that started it.
_MEASURE = """
import json, os, resource
import tensorforge
resource.setrlimit(resource.RLIMIT_CPU, (35, 35))

def cpu():
    return sum(os.times()[:4])

def peak():
    try:
        with open("/proc/self/status") as stream:
            for line in stream:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

def measure(function, *args, **kwargs):
    start, value = cpu(), None
    try:
        value = function(*args, **kwargs)
        outcome = "accepted"
    except tensorforge.CheckpointError:
        outcome = "rejected"
    print(json.dumps({"outcome": outcome, "cpu": cpu() - start, "peak": peak()}))
    return value
"""

# The instruction allows 15 seconds and 512 MiB. The time is doubled here so
# that a slow machine does not fail a correct solution.
CPU_LIMIT = 30
MEMORY_LIMIT = 512 * MIB


def measured(code, *args, timeout=60):
    """Run code that calls measure() once or more; check the resource limits.

    Returns the outcome of the last call.
    """
    lines = run_isolated(_MEASURE + code, *args, timeout=timeout).splitlines()
    reports = [json.loads(line) for line in lines]
    assert reports
    for report in reports:
        assert report["cpu"] < CPU_LIMIT, report
        assert report["peak"] < MEMORY_LIMIT, report
    return reports[-1]["outcome"]


def measured_load(path):
    return measured("measure(tensorforge.load_checkpoint, sys.argv[1])", path)
