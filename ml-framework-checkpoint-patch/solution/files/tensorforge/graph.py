"""Turns graph descriptions into layers."""

from __future__ import annotations

from typing import Any, Optional

from . import nn
from .errors import CheckpointError
from .limits import MAX_BLOCK_DEPTH, MAX_NODES

# The operators of the format with their parameters, all of which are required.
_OPERATORS: dict[str, tuple[type, frozenset[str]]] = {
    "Linear": (nn.Linear, frozenset({"in_features", "out_features"})),
    "LayerNorm": (nn.LayerNorm, frozenset({"normalized_shape"})),
    "Dropout": (nn.Dropout, frozenset({"p"})),
    "GELU": (nn.GELU, frozenset()),
}


def build_layer(op: Any, params: Any) -> Any:
    """Create the layer for an operator node."""
    if not isinstance(op, str) or op not in _OPERATORS:
        raise CheckpointError("node has an unknown operator")
    layer, names = _OPERATORS[op]
    if not isinstance(params, dict) or params.keys() != names:
        raise CheckpointError(f"{op} takes exactly the parameters {sorted(names)}")
    try:
        return layer(**params)
    except ValueError as exc:
        raise CheckpointError(f"invalid {op}: {exc}") from exc


def _parse_node(node: Any) -> Optional[str]:
    """Validate the form of a node and return the block it refers to, if any."""
    if not isinstance(node, dict):
        raise CheckpointError("node must be an object")
    if "block" in node:
        if len(node) != 1:
            raise CheckpointError("a block reference has no other fields")
        if not isinstance(node["block"], str):
            raise CheckpointError("a block reference must name a block")
        return node["block"]
    if "op" not in node or not node.keys() <= {"op", "params"}:
        raise CheckpointError("node must be an operator or a block reference")
    return None


def _build_node(node: dict[str, Any]) -> Any:
    return build_layer(node["op"], node.get("params", {}))


def _check_blocks(blocks: dict[str, Any]) -> None:
    """Validate all blocks, whether or not the graph uses them.

    Each block is examined once, however often others refer to it.
    """
    depths: dict[str, int] = {}
    active: set[str] = set()

    def depth_of(name: str, level: int) -> int:
        """Return how deep block references nest inside the block ``name``."""
        if name in depths:
            return depths[name]
        if name not in blocks:
            raise CheckpointError(f"unknown block {name!r}")
        if name in active:
            raise CheckpointError(f"block {name!r} contains itself")
        # Bounds the recursion; ``level`` references lead to this block.
        if level > MAX_BLOCK_DEPTH:
            raise CheckpointError(f"blocks nest more than {MAX_BLOCK_DEPTH} deep")
        nodes = blocks[name]
        if not isinstance(nodes, list):
            raise CheckpointError(f"block {name!r} must be a list of nodes")
        active.add(name)
        depth = 0
        for node in nodes:
            target = _parse_node(node)
            if target is None:
                _build_node(node)
            else:
                depth = max(depth, 1 + depth_of(target, level + 1))
        active.remove(name)
        if depth > MAX_BLOCK_DEPTH:
            raise CheckpointError(f"blocks nest more than {MAX_BLOCK_DEPTH} deep")
        depths[name] = depth
        return depth

    for name in blocks:
        depth_of(name, 0)


def build_layers(graph: Any, blocks: Any) -> list[Any]:
    """Expand ``graph`` with the given blocks and return its layers in order."""
    if not isinstance(graph, list):
        raise CheckpointError("graph must be a list of nodes")
    if not isinstance(blocks, dict):
        raise CheckpointError("blocks must be an object")
    _check_blocks(blocks)

    layers: list[Any] = []
    visited = 0

    def expand(nodes: list[Any], depth: int) -> None:
        nonlocal visited
        for node in nodes:
            visited += 1
            if visited > MAX_NODES:
                raise CheckpointError(f"graph has more than {MAX_NODES} nodes")
            target = _parse_node(node)
            if target is None:
                layers.append(_build_node(node))
                continue
            if target not in blocks:
                raise CheckpointError(f"unknown block {target!r}")
            if depth >= MAX_BLOCK_DEPTH:
                raise CheckpointError(f"blocks nest more than {MAX_BLOCK_DEPTH} deep")
            expand(blocks[target], depth + 1)

    expand(graph, 0)
    return layers
