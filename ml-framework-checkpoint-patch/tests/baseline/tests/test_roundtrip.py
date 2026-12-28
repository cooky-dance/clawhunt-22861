"""Functional tests for saving and loading checkpoints."""

from __future__ import annotations

import pickle
import struct
import sys
from collections import OrderedDict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensorforge import (  # noqa: E402
    GELU,
    CheckpointError,
    Dropout,
    LayerNorm,
    Linear,
    Tensor,
    export_assets,
    load_checkpoint,
    save_checkpoint,
)
from tensorforge.tensor import _rebuild_tensor  # noqa: E402

KEY = b"round-trip-key"


def floats(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


class LegacyTensor:
    """Pickles the way format 1 writers stored tensors."""

    def __init__(self, *args: object) -> None:
        self.args = args

    def __reduce__(self) -> tuple:
        return _rebuild_tensor, self.args


def test_save_and_load(tmp_path: Path) -> None:
    path = tmp_path / "model.tfc"
    weight = floats(1, 2, 3, 4, 5, 6)
    save_checkpoint(
        path,
        name="tiny",
        version="1.0",
        tensors={"weight": Tensor(weight, "float32", (2, 3))},
        graph=[
            {"op": "Linear", "params": {"in_features": 3, "out_features": 2}},
            {"op": "GELU"},
        ],
    )
    checkpoint = load_checkpoint(path)
    assert (checkpoint.name, checkpoint.version) == ("tiny", "1.0")
    assert checkpoint.title == "tiny 1.0"
    assert checkpoint.format == 2
    assert checkpoint.verified is False
    assert checkpoint.layers == [Linear(3, 2), GELU()]
    tensor = checkpoint.tensors["weight"]
    assert (tensor.dtype, tensor.shape, tensor.strides, tensor.offset) == ("float32", (2, 3), (3, 1), 0)
    assert (tensor.numel, tensor.nbytes) == (6, 24)
    assert tensor.tobytes() == weight


@pytest.mark.parametrize(
    "codecs",
    [(), ("zlib",), ("rle",), ("delta",), ("delta", "rle", "zlib"), ("zlib", "delta", "rle", "zlib")],
)
def test_codecs(tmp_path: Path, codecs: tuple[str, ...]) -> None:
    path = tmp_path / "model.tfc"
    data = bytes(range(256)) * 4 + bytes(500) + b"\xff" * 12
    save_checkpoint(
        path,
        name="codecs",
        version="1",
        tensors={"data": Tensor(data, "uint8", (len(data),)), "empty": Tensor(b"", "int64", (0,))},
        codecs=codecs,
    )
    checkpoint = load_checkpoint(path)
    assert checkpoint.tensors["data"].tobytes() == data
    assert checkpoint.tensors["empty"].tobytes() == b""


def test_shared_storage_and_strided_views(tmp_path: Path) -> None:
    path = tmp_path / "model.tfc"
    storage = bytes(range(12))
    save_checkpoint(
        path,
        name="views",
        version="1",
        tensors={
            "full": Tensor(storage, "uint8", (3, 4)),
            "transposed": Tensor(storage, "uint8", (4, 3), (1, 4)),
            "column": Tensor(storage, "uint8", (3,), (4,), 1),
            "windows": Tensor(storage, "uint8", (5, 8), (1, 1)),
            "scalar": Tensor(storage, "uint8", (), (), 11),
        },
    )
    tensors = load_checkpoint(path).tensors
    assert all(tensor.storage is tensors["full"].storage for tensor in tensors.values())
    assert tensors["full"].tobytes() == storage
    assert tensors["transposed"].tobytes() == bytes([0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11])
    assert tensors["column"].tobytes() == bytes([1, 5, 9])
    assert tensors["windows"].tobytes() == b"".join(storage[i : i + 8] for i in range(5))
    assert tensors["scalar"].tobytes() == b"\x0b"


def test_broadcast_views(tmp_path: Path) -> None:
    path = tmp_path / "model.tfc"
    storage = floats(1.5, 2.5)
    save_checkpoint(
        path,
        name="broadcast",
        version="1",
        tensors={
            "rows": Tensor(storage, "float32", (3, 2), (0, 1)),
            "columns": Tensor(storage, "float32", (2, 3), (1, 0)),
            "fill": Tensor(storage, "float32", (4, 5), (0, 0), 1),
        },
    )
    tensors = load_checkpoint(path).tensors
    assert tensors["rows"].tobytes() == storage * 3
    assert tensors["columns"].tobytes() == floats(1.5, 1.5, 1.5, 2.5, 2.5, 2.5)
    assert tensors["fill"].tobytes() == floats(2.5) * 20


def test_blocks(tmp_path: Path) -> None:
    path = tmp_path / "model.tfc"
    save_checkpoint(
        path,
        name="blocks",
        version="1",
        graph=[{"block": "encoder"}, {"block": "encoder"}, {"op": "GELU", "params": {}}],
        blocks={
            "encoder": [{"block": "norm"}, {"op": "Dropout", "params": {"p": 0.1}}],
            "norm": [{"op": "LayerNorm", "params": {"normalized_shape": 16}}],
        },
    )
    encoder = [LayerNorm(16), Dropout(0.1)]
    assert load_checkpoint(path).layers == encoder + encoder + [GELU()]


def test_title(tmp_path: Path) -> None:
    path = tmp_path / "model.tfc"
    save_checkpoint(path, name="tiny", version="2.1", title="{{{name}}} v{version}")
    assert load_checkpoint(path).title == "{tiny} v2.1"


def test_base_package(tmp_path: Path) -> None:
    save_checkpoint(
        tmp_path / "base.tfc",
        name="base",
        version="1",
        tensors={"a": Tensor(b"aaaa", "uint8", (4,)), "b": Tensor(b"bbbb", "uint8", (4,))},
        graph=[{"op": "GELU"}],
    )
    save_checkpoint(
        tmp_path / "tuned.tfc",
        name="tuned",
        version="2",
        tensors={"b": Tensor(b"BB", "uint8", (2,))},
        base="base.tfc",
    )
    checkpoint = load_checkpoint(tmp_path / "tuned.tfc")
    assert (checkpoint.name, checkpoint.title, checkpoint.layers) == ("tuned", "tuned 2", [])
    assert {name: tensor.tobytes() for name, tensor in checkpoint.tensors.items()} == {
        "a": b"aaaa",
        "b": b"BB",
    }


def test_signature(tmp_path: Path) -> None:
    path = tmp_path / "model.tfc"
    save_checkpoint(path, name="signed", version="1", key=KEY)
    assert load_checkpoint(path, key=KEY).verified is True
    assert load_checkpoint(path).verified is False
    with pytest.raises(CheckpointError):
        load_checkpoint(path, key=b"another key")


def test_cache(tmp_path: Path) -> None:
    path = tmp_path / "model.tfc"
    cache_dir = tmp_path / "cache"
    data = bytes(range(100))
    save_checkpoint(
        path,
        name="cached",
        version="1",
        tensors={"data": Tensor(data, "uint8", (10, 10))},
        codecs=("delta", "zlib"),
    )
    for _ in range(2):
        checkpoint = load_checkpoint(path, cache_dir=cache_dir)
        assert checkpoint.tensors["data"].tobytes() == data
        assert [entry.read_bytes() for entry in cache_dir.iterdir()] == [data]


def test_export_assets(tmp_path: Path) -> None:
    path = tmp_path / "model.tfc"
    assets = {"vocab.txt": b"hello\nworld\n", "config/tokenizer.json": b"{}", "empty": b""}
    save_checkpoint(path, name="assets", version="1", assets=assets, key=KEY)
    dest = tmp_path / "out"
    assert export_assets(path, dest, key=KEY) == sorted(assets)
    for name, data in assets.items():
        assert (dest / name).read_bytes() == data


@pytest.mark.parametrize("protocol", [3, 4])
def test_format_1(tmp_path: Path, protocol: int) -> None:
    path = tmp_path / "old.ckpt"
    storage = floats(1, 2, 3, 4)
    content = {
        "name": "old",
        "version": "0.9",
        "tensors": OrderedDict(
            weight=LegacyTensor(storage, "float32", (2, 2), (2, 1), 0),
            bias=LegacyTensor(storage, "float32", (2,), (1,), 2),
        ),
        "graph": [{"op": "Linear", "params": {"in_features": 2, "out_features": 2}}],
    }
    path.write_bytes(pickle.dumps(content, protocol=protocol))
    checkpoint = load_checkpoint(path)
    assert (checkpoint.name, checkpoint.title, checkpoint.format) == ("old", "old 0.9", 1)
    assert checkpoint.verified is False
    assert checkpoint.layers == [Linear(2, 2)]
    assert checkpoint.tensors["weight"].tobytes() == storage
    assert checkpoint.tensors["bias"].tobytes() == floats(3, 4)


def test_format_1_base(tmp_path: Path) -> None:
    content = {
        "name": "old",
        "version": "1",
        "tensors": {"a": LegacyTensor(b"xyz", "uint8", (3,), (1,), 0)},
    }
    (tmp_path / "old.ckpt").write_bytes(pickle.dumps(content))
    save_checkpoint(tmp_path / "new.tfc", name="new", version="2", base="old.ckpt")
    checkpoint = load_checkpoint(tmp_path / "new.tfc")
    assert checkpoint.format == 2
    assert checkpoint.tensors["a"].tobytes() == b"xyz"
