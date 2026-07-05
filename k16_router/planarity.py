from __future__ import annotations

from typing import Any, Iterable, Sequence, Tuple

import networkx as nx

Edge = Tuple[int, int]


def check_layer_planarity(
    layer_edges: Sequence[Sequence[int]],
    nodes: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Return an abstract graph planarity diagnosis for one routing layer."""
    graph = nx.Graph()
    if nodes is not None:
        graph.add_nodes_from(int(node) for node in nodes)
    normalized_edges = [_normalize_edge(edge) for edge in layer_edges]
    graph.add_edges_from(normalized_edges)

    is_planar, witness = nx.check_planarity(graph, counterexample=True)
    if is_planar:
        return {
            "is_planar": True,
            "failure_type": None,
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "obstruction_edges": [],
            "obstruction_nodes": [],
            "possible_kuratowski_subgraph": None,
            "reason": "Layer abstract graph is planar.",
        }

    obstruction_graph = witness
    obstruction_edges = sorted(_normalize_edge(edge) for edge in obstruction_graph.edges())
    obstruction_nodes = sorted(int(node) for node in obstruction_graph.nodes())
    return {
        "is_planar": False,
        "failure_type": "TYPE P: abstract_nonplanar_layer",
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "obstruction_edges": [_edge_to_json(edge) for edge in obstruction_edges],
        "obstruction_nodes": obstruction_nodes,
        "possible_kuratowski_subgraph": {
            "nodes": obstruction_nodes,
            "edges": [_edge_to_json(edge) for edge in obstruction_edges],
        },
        "reason": "Layer contains a Kuratowski subdivision, so no single-layer no-crossing routing exists.",
    }


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _edge_to_json(edge: Edge) -> list[int]:
    return [int(edge[0]), int(edge[1])]
