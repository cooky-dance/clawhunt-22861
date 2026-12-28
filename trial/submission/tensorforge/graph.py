"""Turns graph descriptions into layers."""

from __future__ import annotations

from typing import Any

from . import nn
from .errors import CheckpointError
from .limits import MAX_BLOCK_DEPTH, MAX_NODES

_OPERATORS: dict[str, tuple[type, frozenset[str]]] = {
    "Linear": (nn.Linear, frozenset({"in_features", "out_features"})),
    "LayerNorm": (nn.LayerNorm, frozenset({"normalized_shape"})),
    "Dropout": (nn.Dropout, frozenset({"p"})),
    "GELU": (nn.GELU, frozenset()),
}


class _Reference(str):
    """The name of a referenced block."""


def build_layer(op: Any, params: Any) -> Any:
    """Create the layer for an operator node."""
    if not isinstance(op, str) or op not in _OPERATORS:
        raise CheckpointError("unknown operator")
    layer, names = _OPERATORS[op]
    if not isinstance(params, dict) or params.keys() != names:
        raise CheckpointError(f"invalid parameters for {op}")
    try:
        return layer(**params)
    except ValueError as exc:
        raise CheckpointError(f"invalid operator {op}: {exc}") from exc


def _parse_nodes(nodes: Any, blocks: dict[str, Any]) -> list[Any]:
    """Validate a node list, turning nodes into layers and references."""
    if not isinstance(nodes, list):
        raise CheckpointError("nodes must be given as a list")
    parsed: list[Any] = []
    for node in nodes:
        if not isinstance(node, dict):
            raise CheckpointError("node must be an object")
        if node.keys() == {"block"}:
            if not isinstance(node["block"], str) or node["block"] not in blocks:
                raise CheckpointError("reference to an unknown block")
            parsed.append(_Reference(node["block"]))
        elif "op" in node and node.keys() <= {"op", "params"}:
            parsed.append(build_layer(node["op"], node.get("params", {})))
        else:
            raise CheckpointError("node must be an operator or a block reference")
    return parsed


def _measure(nodes: list[Any], measures: dict[str, tuple[int, int]]) -> tuple[int, int]:
    """Return the reference depth and the number of visited nodes of ``nodes``."""
    depth, visited = 0, 0
    for node in nodes:
        visited += 1
        if isinstance(node, _Reference):
            child_depth, child_visited = measures[node]
            depth = max(depth, child_depth + 1)
            visited += child_visited
        visited = min(visited, MAX_NODES + 1)
    if depth > MAX_BLOCK_DEPTH:
        raise CheckpointError(f"blocks are nested more than {MAX_BLOCK_DEPTH} deep")
    return depth, visited


def build_layers(graph: Any, blocks: Any) -> list[Any]:
    """Validate ``graph`` and all blocks and return the layers of the graph."""
    if not isinstance(blocks, dict):
        raise CheckpointError("blocks must be an object")
    parsed = {name: _parse_nodes(nodes, blocks) for name, nodes in blocks.items()}
    top = _parse_nodes(graph, blocks)

    # Measure every block after the blocks it refers to, without recursion.
    measures: dict[str, tuple[int, int]] = {}
    active: set[str] = set()
    for root in parsed:
        stack = [(root, False)]
        while stack:
            name, children_done = stack.pop()
            if children_done:
                measures[name] = _measure(parsed[name], measures)
                active.discard(name)
            elif name not in measures:
                if name in active:
                    raise CheckpointError("blocks form a cycle")
                active.add(name)
                stack.append((name, True))
                stack.extend(
                    (node, False) for node in parsed[name] if isinstance(node, _Reference)
                )
    if _measure(top, measures)[1] > MAX_NODES:
        raise CheckpointError(f"graph has more than {MAX_NODES} nodes")

    layers: list[Any] = []

    def expand(nodes: list[Any]) -> None:
        for node in nodes:
            if isinstance(node, _Reference):
                expand(parsed[node])
            else:
                layers.append(node)

    expand(top)
    return layers
