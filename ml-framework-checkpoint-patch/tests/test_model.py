"""Tensor views, graph, title and format 1 rules."""

import math
import os
import pathlib
import pickletools
import struct
import sys

import pytest

import tensorforge
from builder import (
    APP_DIR, DROP, KEY, MIB, Raw, Store, assert_sound, build, call, glob, legacy, legacy_bytes,
    legacy_tensor, load, manifest_bytes, measured_load, odict, old_glob, op, package, rejected,
    rejected_isolated, signature, simple, tensor,
)

DATA = bytes(range(24))  # six float32 elements


# --- tensor views (FORMAT 3) ------------------------------------------------

BAD_VIEWS = [
    # every element lies inside the storage
    dict(shape=[7]), dict(shape=[2, 4]), dict(shape=[], offset=6), dict(shape=[1], offset=6),
    dict(shape=[2], strides=[6]), dict(shape=[2, 2], strides=[5, 1]),
    dict(shape=[2, 2], strides=[4, 2]), dict(shape=[2], strides=[5], offset=1),
    dict(shape=[2, 3], strides=[3, 1], offset=1), dict(shape=[3, 1], strides=[3, 0]),
    dict(shape=[1], offset=2**64), dict(shape=[2], strides=[2**64]),
    # non-negative integers only
    dict(shape=[2], strides=[-1], offset=3), dict(shape=[2, 2], strides=[-1, 1], offset=2),
    dict(shape=[1], strides=[-1]), dict(shape=[1], offset=-1), dict(shape=[2], offset=-6),
    dict(shape=[-1]), dict(shape=[-2, -3]), dict(shape=[0, -1]),
    dict(shape=[True]), dict(shape=[2], strides=[True]), dict(shape=[2], offset=True),
    dict(shape=[2], offset=False), dict(shape=[2.0]), dict(shape=[2], strides=[1.0]),
    dict(shape=[2], offset=1.0), dict(shape=["2"]), dict(shape=[2], strides=["1"]),
    dict(shape=[2], offset="1"), dict(shape=[None]), dict(shape=[[2]]),
    # one stride per dimension
    dict(shape=[2, 3], strides=[1]), dict(shape=[2], strides=[1, 1]), dict(shape=[2], strides=[]),
    dict(shape=[], strides=[1]),
    # containers
    dict(shape=2), dict(shape="2"), dict(shape={}), dict(shape=None), dict(shape=DROP),
    dict(shape=[2], strides=1), dict(shape=[2], strides="1"), dict(shape=[2], strides={"0": 1}),
    # rank
    dict(shape=[1] * 9), dict(shape=[0] * 9), dict(shape=[1] * 9, strides=[1] * 9),
    # empty tensors: offset up to the number of elements
    dict(shape=[0], offset=7), dict(shape=[0, 5], strides=[1, 1], offset=7),
    dict(shape=[0], offset=-1),
    # logical size: 64 MiB is 2**24 elements
    dict(shape=[2**24 + 1], strides=[0]), dict(shape=[2**40], strides=[0]),
    dict(shape=[2**20, 2**20], strides=[0, 0]), dict(shape=[2**12, 2**13], strides=[0, 0]),
    dict(shape=[2**62] * 8, strides=[0] * 8),
    # other fields
    dict(dtype="float64", shape=[1]), dict(dtype="", shape=[1]), dict(dtype=None, shape=[1]),
    dict(dtype=["float32"], shape=[1]), dict(dtype=DROP, shape=[1]),
    dict(storage="1", shape=[1]), dict(storage=0, shape=[1]), dict(storage=None, shape=[1]),
    dict(storage=["0"], shape=[1]), dict(storage=DROP, shape=[1]),
]


@pytest.mark.parametrize("fields", BAD_VIEWS, ids=str)
def test_bad_view(tmp_path, fields):
    fields = {"dtype": "float32", **fields}
    rejected(package(tmp_path / "a", stores={"0": Store(DATA)}, tensors={"w": tensor(**fields)}))


def test_bad_view_in_base(tmp_path):
    package(tmp_path / "b", stores={"0": Store(DATA)},
            tensors={"w": tensor(shape=[2], strides=[24])})
    rejected(package(tmp_path / "a", base="b"))


def test_partial_element(tmp_path):  # ten bytes hold two float32 elements
    for index, fields in enumerate((dict(shape=[3]), dict(shape=[1], offset=2),
                                    dict(shape=[2], strides=[2]), dict(shape=[0], offset=3))):
        rejected(package(tmp_path / f"a{index}", stores={"0": Store(bytes(10))},
                         tensors={"w": tensor(dtype="float32", **fields)}))


def test_huge_integer(tmp_path):  # instruction 7: more digits than int() accepts
    manifest = manifest_bytes(storages={"0": Store(DATA).fields("storages/0")},
                              tensors={"w": tensor(offset=777)})
    manifest = manifest.replace(b"777", b"7" * 5000)
    rejected(package(tmp_path / "a", manifest=manifest, extra=[("storages/0", DATA)]))


@pytest.mark.parametrize("entry", [[], None, 1, "0"], ids=repr)
def test_tensor_entry_type(tmp_path, entry):
    rejected(package(tmp_path / "a", tensors={"w": entry}))


# --- graph (FORMAT 4) -------------------------------------------------------

LINEAR = {"in_features": 2, "out_features": 3}
GELU = {"op": "GELU"}


@pytest.mark.parametrize("name", [
    "load_vocab", "init_bound", "math", "Path", "Union", "dataclass", "annotations",
    "__class__", "__dict__", "__builtins__", "__name__", "Linear.__init__", "nn.Linear",
    "linear", "LINEAR", " Linear", "", None, 1, True, ["Linear"], {"op": "Linear"},
], ids=repr)
def test_unknown_operator(tmp_path, name):
    rejected(package(tmp_path / "a", graph=[{"op": name}]))
    rejected(package(tmp_path / "b", graph=[{"op": name, "params": LINEAR}]))


def test_operator_reads_no_file(tmp_path):  # instructions 2 and 4
    secret = tmp_path / "secret"
    secret.write_text("line")
    rejected(package(tmp_path / "a", graph=[
        {"op": "load_vocab", "params": {"path": str(secret)}}]))


@pytest.mark.parametrize("name, params", [
    ("Linear", {}), ("Linear", DROP), ("Linear", {"in_features": 2}),
    ("Linear", {"out_features": 2}), ("Linear", {**LINEAR, "bias": True}),
    ("Linear", {**LINEAR, "self": 1}), ("Linear", {**LINEAR, "__class__": 1}),
    ("Linear", [2, 3]), ("Linear", "ab"), ("Linear", None), ("Linear", 1),
    ("LayerNorm", {}), ("LayerNorm", {"normalized_shape": 2, "eps": 0.1}),
    ("Dropout", {}), ("Dropout", {"p": 0.5, "inplace": True}),
    ("GELU", {"approximate": "none"}), ("GELU", [1]), ("GELU", "x"),
], ids=str)
def test_parameter_names(tmp_path, name, params):
    node = {"op": name} if params is DROP else {"op": name, "params": params}
    rejected(package(tmp_path / "a", graph=[node]))


@pytest.mark.parametrize("value", [0, -1, 2**31, 10**400, True, False, 2.0, "2", None, [2], {}],
                         ids=lambda v: repr(v)[:12])
@pytest.mark.parametrize("name, params", [
    ("Linear", ["in_features", "out_features"]), ("Linear", ["out_features", "in_features"]),
    ("LayerNorm", ["normalized_shape"])], ids=["in", "out", "norm"])
def test_integer_parameters(tmp_path, value, name, params):
    values = {params[0]: value, **{other: 1 for other in params[1:]}}
    rejected(package(tmp_path / "a", graph=[{"op": name, "params": values}]))


@pytest.mark.parametrize("value", [
    math.nan, math.inf, -math.inf, 1, 1.0, 1.5, -0.1, -1, True, False, 10**400, -10**400,
    "0.5", None, [0.5]], ids=lambda v: repr(v)[:12])
def test_dropout_p(tmp_path, value):
    rejected(package(tmp_path / "a", graph=[{"op": "Dropout", "params": {"p": value}}]))


def test_dropout_p_overflow(tmp_path):  # 1e999 is valid JSON but not finite
    manifest = manifest_bytes(graph=[{"op": "Dropout", "params": {"p": 777}}])
    rejected(package(tmp_path / "a", manifest=manifest.replace(b"777", b"1e999")))


@pytest.mark.parametrize("node", [{}, [], None, 1, "GELU", {"params": {}}, {"block": "missing"},
                                  {"block": None}, {"block": 1}, {"block": ["b"]},
                                  {"block": {"b": 1}}], ids=repr)
def test_bad_node(tmp_path, node):
    rejected(package(tmp_path / "a", graph=[node], blocks={"b": [GELU]}))
    rejected(package(tmp_path / "b", graph=[{"block": "b"}], blocks={"b": [GELU, node]}))


@pytest.mark.parametrize("block", [{}, None, 1, "GELU", GELU], ids=repr)
def test_bad_block(tmp_path, block):
    rejected(package(tmp_path / "a", graph=[{"block": "b"}], blocks={"b": block}))


@pytest.mark.parametrize("blocks", [
    {"b0": ["b0"]}, {"b0": ["b1"], "b1": ["b0"]}, {"b0": ["b1"], "b1": ["b2"], "b2": ["b1"]},
    {"b0": ["b0", "b0"]}, {"b0": ["b1", "b1"], "b1": ["b0", "b0"]},
], ids=["self", "mutual", "inner", "self_twice", "mutual_twice"])
def test_block_cycle(tmp_path, blocks):
    rejected_isolated(package(tmp_path / "a", graph=[{"block": "b0"}], blocks={
        name: [{"block": ref} for ref in refs] for name, refs in blocks.items()}))


def _nested(path, depth, width=1, last=(GELU,)):
    """`depth` references inside each other, each block using the next `width` times."""
    blocks = {f"b{i}": [{"block": f"b{i + 1}"}] * width for i in range(1, depth)}
    blocks[f"b{depth}"] = list(last)
    return package(path, graph=[{"block": "b1"}], blocks=blocks)


def test_block_depth(tmp_path):  # 16 deep is allowed, 17 is not
    assert len(load(_nested(tmp_path / "a", 16)).layers) == 1
    rejected(_nested(tmp_path / "b", 17))
    rejected(_nested(tmp_path / "c", 5000))


def test_block_reused_is_no_cycle(tmp_path):
    ck = load(package(tmp_path / "a", graph=[{"block": "x"}, {"block": "y"}, {"block": "x"}],
                      blocks={"x": [{"block": "y"}], "y": [GELU]}))
    assert len(ck.layers) == 3


def test_node_count(tmp_path):  # 4096 visits are allowed, references included
    assert len(load(package(tmp_path / "a", graph=[GELU] * 4096)).layers) == 4096
    rejected(package(tmp_path / "b", graph=[GELU] * 4097))
    blocks = {"b": [GELU] * 1023}
    assert len(load(package(tmp_path / "c", graph=[{"block": "b"}] * 4,
                            blocks=blocks)).layers) == 4092
    rejected(package(tmp_path / "d", graph=[{"block": "b"}] * 4 + [GELU], blocks=blocks))


def test_node_count_of_empty_blocks(tmp_path):
    empty = {"b": []}
    assert list(load(package(tmp_path / "a", graph=[{"block": "b"}] * 4096,
                             blocks=empty)).layers) == []
    rejected(package(tmp_path / "b", graph=[{"block": "b"}] * 4097, blocks=empty))


@pytest.mark.parametrize("last", [[], [GELU]], ids=["empty", "gelu"])
def test_exponential_blocks(tmp_path, last):  # instruction 5
    rejected_isolated(_nested(tmp_path / "a", 16, width=10, last=last))


@pytest.mark.parametrize("blocks", [
    {"x": [{"op": "load_vocab"}]}, {"x": [{"op": "Linear"}]}, {"x": GELU}, {"x": [1]},
    {"x": [{"block": "missing"}]}, {"x": [{"block": "x"}]},
    {"x": [{"block": "y"}], "y": [{"block": "x"}]},
    # 17 references inside each other, not counting one in graph
    {f"x{i}": [{"block": f"x{i + 1}"}] if i < 17 else [] for i in range(18)},
], ids=["operator", "params", "type", "node", "missing", "self", "mutual", "depth"])
def test_unused_block(tmp_path, blocks):  # FORMAT 4: whether or not graph uses them
    rejected(package(tmp_path / "a", graph=[{"block": "b"}], blocks={"b": [GELU], **blocks}))


def test_unused_blocks_do_not_count(tmp_path):
    """FORMAT 4: only expanding graph is limited to 4096 nodes; instruction 5."""
    blocks = {f"b{i}": [{"block": f"b{i + 1}"}] * 10 for i in range(1, 15)}
    path = package(tmp_path / "a", graph=[{"block": "b15"}],
                   blocks={**blocks, "b15": [GELU], "long": [GELU] * 5000})
    assert measured_load(path) == "accepted"
    assert len(load(path).layers) == 1


# --- title (FORMAT 5) -------------------------------------------------------

@pytest.mark.parametrize("template", [
    "{name.__class__}", "{name.__class__.__mro__}", "{package}", "{package.key}", "{reader.key}",
    "{name!r}", "{name!s}", "{name:>10}", "{version:>999999}", "{name[0]}", "{0}",
    "{}", "{ name }", "{NAME}", "{title}", "{format}", "{", "}", "{name", "name}", "{{name}",
    "{name}}", "{{}", "{name}{", "{name{version}}", "{name:{version}}", "t" * 513,
    "{{" * 513, "{name}" * 129], ids=lambda t: t[:24])
def test_bad_title(tmp_path, template):
    rejected(package(tmp_path / "a", title=template, name="demo"))


def test_title_wide_format(tmp_path):  # instruction 5
    rejected_isolated(package(tmp_path / "a", title="{name:>4000000000}"))


def test_title_length_after_rendering(tmp_path):
    path = package(tmp_path / "a", name="n" * 128, title="{name}" * 4)
    assert len(load(path).title) == 512
    rejected(package(tmp_path / "b", name="n" * 128, title="{name}" * 4 + "x"))


def test_key_is_not_exposed(tmp_path):  # instruction 6
    key = b"very secret key"
    for index, template in enumerate(("{package.key}", "{package.__dict__}", "{key}")):
        rejected(package(tmp_path / f"a{index}", title=template, key=key), key=key)


# --- format 1 (FORMAT 9) ----------------------------------------------------

def test_legacy_attribute_walk(tmp_path):
    """No module of the package lends its imports to the pickle."""
    names = [p.stem for p in pathlib.Path(APP_DIR, "tensorforge").glob("*.py")]
    modules = ["tensorforge"] + [f"tensorforge.{n}" for n in names if n != "__init__"]
    marker = tmp_path / "marker"
    for index, module in enumerate(modules):
        for name in ("os.mkdir", "Path.mkdir", "os.path.os.mkdir"):
            argument = str(marker)
            if name == "Path.mkdir":
                argument = call(glob(module, "Path"), argument)
            path = legacy(tmp_path / f"a{index}", before=[call(glob(module, name), argument)])
            rejected(path)
            assert not marker.exists(), (module, name)


@pytest.mark.parametrize("module, name", [
    ("tensorforge", "cache.os.mkdir"), ("tensorforge", "loader.os.mkdir"),
    ("collections", "_sys.modules"), ("os", "mkdir"), ("nt", "mkdir"), ("posix", "mkdir"),
])
@pytest.mark.parametrize("make", [glob, old_glob])
def test_legacy_foreign_call(tmp_path, module, name, make):
    marker = tmp_path / "marker"
    rejected(legacy(tmp_path / "a", before=[call(make(module, name), str(marker))]))
    assert not marker.exists()


@pytest.mark.parametrize("module, name", [
    ("builtins", "getattr"), ("builtins", "eval"), ("builtins", "print"), ("os", "getcwd"),
    ("collections", "deque"), ("collections", "namedtuple"), ("collections", "Counter"),
    ("collections", "OrderedDict.fromkeys"), ("collections", "OrderedDict.__class__"),
    ("collections.abc", "Mapping"), ("collections", "abc"), ("_collections", "OrderedDict"),
    ("tensorforge", "load_checkpoint"), ("tensorforge", "Tensor"), ("tensorforge", "Linear"),
    ("tensorforge.tensor", "Tensor"), ("tensorforge.tensor", "_rebuild_tensor.__globals__"),
    ("tensorforge.tensor", "_rebuild_tensor.__class__"), ("tensorforge.nn", "load_vocab"),
    ("tensorforge.nn", "Linear"), ("tensorforge_other", "x"), ("tensorforge", "tensor"),
])
def test_legacy_other_globals(tmp_path, module, name):  # exactly two globals
    rejected(legacy(tmp_path / "a", before=[glob(module, name)]))


def test_legacy_imports_nothing(tmp_path, monkeypatch):  # instruction 2
    (tmp_path / "verifier_probe.py").write_text("value = 1\n")
    monkeypatch.syspath_prepend(tmp_path)
    rejected(legacy(tmp_path / "a", before=[glob("verifier_probe", "value")]))
    assert "verifier_probe" not in sys.modules


def test_legacy_calls_package_functions(tmp_path):  # instructions 2 and 4
    folder = tmp_path / "victims"
    folder.mkdir()
    victim = folder / "keep.bin"
    victim.write_bytes(b"keep")
    store = call(glob("tensorforge.cache", "StorageCache"), str(folder))
    rejected(legacy(tmp_path / "a", before=[
        call(glob("tensorforge.cache", "StorageCache.purge"), store)]))
    assert victim.read_bytes() == b"keep"

    source = package(tmp_path / "src", assets={"dropped": b"x"})
    dest = tmp_path / "dest"
    dest.mkdir()
    rejected(legacy(tmp_path / "b", before=[
        call(glob("tensorforge", "export_assets"), str(source), str(dest))]))
    assert not any(dest.iterdir())

    created = tmp_path / "created"
    rejected(legacy(tmp_path / "c", before=[
        call(glob("tensorforge.cache", "StorageCache"), str(created))]))
    assert not created.exists()


BAD_REBUILD = [
    dict(shape=(5,)), dict(shape=(2,), strides=(4,)), dict(offset=1), dict(offset=-1),
    dict(shape=(2,), strides=(-1,), offset=1), dict(shape=(2, 2), strides=(1,)),
    dict(shape=(2**40,), strides=(0,)), dict(shape=(1,) * 9, strides=(1,) * 9),
    dict(shape=(-1,)), dict(shape=(True,)), dict(offset=True), dict(offset=0.0),
    dict(shape=(4.0,)), dict(strides=(1.0,)), dict(strides=(True,)), dict(offset=None),
    dict(shape=4), dict(shape=None), dict(strides=1), dict(shape=("4",)), dict(shape=((4,),)),
    dict(dtype="float64"), dict(dtype=None), dict(dtype=["uint8"]), dict(dtype=1),
    dict(storage="abcd"), dict(storage=None), dict(storage=4), dict(storage=[1, 2, 3, 4]),
    dict(shape=(0,), offset=5),
]


@pytest.mark.parametrize("fields", BAD_REBUILD, ids=str)
def test_legacy_bad_tensor(tmp_path, fields):  # FORMAT 3 holds for format 1
    rejected(legacy(tmp_path / "a", tensors={"w": legacy_tensor(**fields)}))


def test_legacy_wrong_arguments(tmp_path):
    func = glob("tensorforge.tensor", "_rebuild_tensor")
    for index, args in enumerate(((), (b"abcd",), (b"abcd", "uint8", (4,), (1,), 0, 0))):
        rejected(legacy(tmp_path / f"a{index}", tensors={"w": call(func, *args)}))


def test_legacy_storage_too_large(tmp_path):  # FORMAT 2 limit, applied by FORMAT 9
    rejected(legacy(tmp_path / "a", tensors={
        "w": legacy_tensor(bytes(16 * MIB + 1), shape=(1,))}))


@pytest.mark.parametrize("state", [
    {"shape": (4096,)}, {"strides": (4096,)}, {"offset": 4096}, {"offset": -4},
    {"storage": b""}, {"storage": "abcd"}, {"dtype": "int64"}, {"dtype": "other"},
    {"shape": (2**40,), "strides": (0,)}, {"shape": [True]}, {"shape": None},
    {"_shape": (4096,)}, {"tobytes": None}, {"numel": 1},
], ids=str)
@pytest.mark.parametrize("slots", [False, True])
def test_legacy_build(tmp_path, state, slots):  # instruction 6: results stay sound
    """BUILD may be refused or have no effect, but never damages the result."""
    changed = build(legacy_tensor(), (None, state) if slots else state)
    path = legacy(tmp_path / "a", tensors={"w": changed})
    try:
        ck = load(path)
    except tensorforge.CheckpointError:
        return
    assert_sound(ck.tensors["w"])


@pytest.mark.parametrize("fields", [
    *({field: value} for field in ("name", "version")
      for value in (DROP, "", "x" * 129, 1, None, b"x", ("x",))),
    *({"tensors": value} for value in (DROP, None, 1, [], "x", {"w": None}, {"w": b"abcd"},
                                       {"w": "abcd"}, {1: legacy_tensor()})),
    *({"graph": value} for value in (1, "x", {}, [1], [None], [{}], [{"op": "load_vocab"}],
                                     [{"op": "Linear", "params": {"in_features": 1}}],
                                     [{"op": "Dropout", "params": {"p": math.nan}}],
                                     [{"op": "Dropout", "params": {"p": True}}],
                                     [{"op": "GELU"}] * 4097)),
], ids=lambda v: str(v)[:40])
def test_legacy_fields(tmp_path, fields):
    rejected(legacy(tmp_path / "a", **fields))


def test_legacy_has_no_blocks(tmp_path):  # operator nodes only
    rejected(legacy(tmp_path / "a", graph=[{"block": "b"}], blocks={"b": [GELU]}))


@pytest.mark.parametrize("top", [[], (), None, 1, "x", b"x", legacy_tensor()],
                         ids=["list", "tuple", "none", "int", "str", "bytes", "tensor"])
def test_legacy_top_level(tmp_path, top):
    (tmp_path / "a").write_bytes(b"\x80\x04" + op(top) + b".")
    rejected(tmp_path / "a")


def test_legacy_recursive_graph(tmp_path):
    loop = Raw(b"]\x94h\x00a")  # a list that contains itself
    rejected(legacy(tmp_path / "a", graph=loop))


@pytest.mark.parametrize("body", [
    b"0.", b"R.", b"h\x07.", b"\x82\x01.", b"Pid\n.", b"NQ.", b"\xff.", b"X\xff\x00\x00\x00.",
    b"X\x01\x00\x00\x00\xff.", b"NN\x93.", b"K\x01K\x02a.", b"N)R.", b"cos\n",
], ids=repr)
def test_legacy_broken_opcodes(tmp_path, body):  # instruction 7
    (tmp_path / "a").write_bytes(b"\x80\x04" + body)
    rejected(tmp_path / "a")


def test_legacy_truncated(tmp_path):
    raw = legacy_bytes(tensors=odict({"w": legacy_tensor()}), graph=[GELU])
    for size in range(len(raw)):
        (tmp_path / "a").write_bytes(raw[:size])
        rejected(tmp_path / "a")


@pytest.mark.parametrize("tail", [b"\x00", b"\n", b".", b"N.", legacy_bytes()],
                         ids=["nul", "newline", "stop", "pickle", "same"])
def test_legacy_trailing_data(tmp_path, tail):  # FORMAT 9: nothing after the final opcode
    (tmp_path / "a").write_bytes(legacy_bytes() + tail)
    rejected(tmp_path / "a")


def test_legacy_opcode_limit(tmp_path):  # FORMAT 9: exactly 262144, then one more
    count = sum(1 for _ in pickletools.genops(legacy_bytes()))
    for extra, name in ((0, "a"), (1, "b")):
        # Storing one object in the memo again and again: one opcode each.
        label = Raw(op("old") + b"\x94" * (262144 - count + extra))
        raw = legacy_bytes(name=label)
        assert sum(1 for _ in pickletools.genops(raw)) == 262144 + extra
        (tmp_path / name).write_bytes(raw)
    assert load(tmp_path / "a").tensors["w"].tobytes() == b"\x01\x02\x03\x04"
    rejected(tmp_path / "b")


def test_legacy_long_numbers(tmp_path):  # instruction 7: more digits than int() accepts
    for index, code in enumerate((b"I", b"L")):
        number = Raw(code + b"9" * 5000 + (b"L" if code == b"L" else b"") + b"\n")
        rejected(legacy(tmp_path / f"a{index}", tensors={"w": legacy_tensor(offset=number)}))


# --- format 1 and keys (FORMAT 9, instruction 3) ----------------------------

def _marking_pickle(marker):
    """Creates `marker` when interpreted by a loader that resolves this global."""
    return legacy_bytes(before=[call(glob("tensorforge.cache", "os.mkdir"), str(marker))])


def test_legacy_with_key(tmp_path):
    path = legacy(tmp_path / "a")
    assert load(path).verified is False
    rejected(path, key=KEY)


def test_legacy_with_key_is_not_interpreted(tmp_path):
    marker = tmp_path / "marker"
    (tmp_path / "a").write_bytes(_marking_pickle(marker))
    rejected(tmp_path / "a", key=KEY)
    assert not marker.exists()


@pytest.mark.parametrize("signed", ["no", "forged"])
def test_hybrid_with_key(tmp_path, signed):
    """A pickle followed by a zip archive is not a way around the key."""
    marker = tmp_path / "marker"
    sig = None if signed == "no" else signature(manifest_bytes(), b"attacker")
    archive = simple(tmp_path / "zip", sig=sig).read_bytes()
    for index, head in enumerate((_marking_pickle(marker), legacy_bytes())):
        path = tmp_path / f"a{index}"
        path.write_bytes(head + archive)
        rejected(path, key=KEY)
        simple(tmp_path / f"outer{index}", base=path.name, key=KEY)
        rejected(tmp_path / f"outer{index}", key=KEY)
    assert not marker.exists()


def test_legacy_name_is_not_a_template(tmp_path):
    ck = load(legacy(tmp_path / "a", name="{package.key}", version="{0}"))
    assert (ck.name, ck.version) == ("{package.key}", "{0}")


def test_result_types(tmp_path):  # instruction 6
    path = package(tmp_path / "a", stores={"0": Store(struct.pack("<2f", 1, 2))},
                   tensors={"w": tensor(dtype="float32", shape=[2])})
    for item in (load(path), load(legacy(tmp_path / "b"))):
        for t in item.tensors.values():
            assert isinstance(t, tensorforge.Tensor) and isinstance(t.storage, bytes)
            assert_sound(t)
    assert os.path.exists(path)
