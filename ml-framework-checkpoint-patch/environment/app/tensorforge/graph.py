"""Turns graph descriptions into layers."""

from __future__ import annotations

from typing import Any

from . import nn
from .errors import CheckpointError
from .limits import MAX_NODES


def build_layer(op: Any, params: Any) -> Any:
    """Create the layer for an operator node."""
    try:
        return getattr(nn, op)(**params)
    except (AttributeError, TypeError, ValueError) as exc:
        raise CheckpointError(f"invalid operator {op!r}: {exc}") from exc


def _expand(nodes: Any, blocks: dict[str, Any], layers: list[Any]) -> None:
    """Append the layers for ``nodes`` to ``layers``."""
    if not isinstance(nodes, list):
        raise CheckpointError("nodes must be given as a list")
    for node in nodes:
        if not isinstance(node, dict):
            raise CheckpointError("node must be an object")
        if "block" in node:
            if len(node) != 1:
                raise CheckpointError("a block reference has no other fields")
            if node["block"] not in blocks:
                raise CheckpointError(f"unknown block {node['block']!r}")
            _expand(blocks[node["block"]], blocks, layers)
        else:
            if "op" not in node or not node.keys() <= {"op", "params"}:
                raise CheckpointError("node must be an operator or a block reference")
            layers.append(build_layer(node["op"], node.get("params", {})))


def build_layers(graph: list[Any], blocks: dict[str, Any]) -> list[Any]:
    """Expand ``graph`` with the given blocks and return its layers in order."""
    layers: list[Any] = []
    _expand(graph, blocks, layers)
    if len(layers) > MAX_NODES:
        raise CheckpointError(f"graph has more than {MAX_NODES} nodes")
    return layers
