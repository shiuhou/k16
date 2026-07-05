from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

Edge = Tuple[int, int]
Group = Tuple[int, int, int, int]


@dataclass(frozen=True)
class LayerBenchmark:
    name: str
    groups: List[Group]
    inter_edges: List[Edge]
    description: str

    def layer_edges(self) -> List[Edge]:
        return build_layer_from_groups(self.groups, self.inter_edges)

LOCAL_2X2_K4_GROUPS: List[Group] = [
    (0, 1, 4, 5),
    (2, 3, 6, 7),
    (8, 9, 12, 13),
    (10, 11, 14, 15),
]

LOCAL_INTER_EDGES: List[Edge] = [
    (1, 2),
    (5, 6),
    (9, 10),
    (13, 14),
    (4, 8),
    (7, 11),
]

LOCAL_30_EDGE_BENCHMARK = LayerBenchmark(
    name="LOCAL_30_EDGE_BENCHMARK",
    groups=LOCAL_2X2_K4_GROUPS,
    inter_edges=LOCAL_INTER_EDGES,
    description="Local 2x2 K4 groups with short inter-group edges.",
)

HIGH_DEGREE_PORT_STRESS = LayerBenchmark(
    name="HIGH_DEGREE_PORT_STRESS",
    groups=LOCAL_2X2_K4_GROUPS,
    inter_edges=[
        (5, 6),
        (5, 7),
        (5, 10),
        (5, 11),
        (5, 14),
        (5, 15),
    ],
    description="Concentrates all inter-group edges on node 5 to stress dynamic port allocation.",
)

ROW_K4_STRESS = LayerBenchmark(
    name="ROW_K4_STRESS",
    groups=[
        (0, 1, 2, 3),
        (4, 5, 6, 7),
        (8, 9, 10, 11),
        (12, 13, 14, 15),
    ],
    inter_edges=[
        (0, 4),
        (3, 7),
        (4, 8),
        (7, 11),
        (8, 12),
        (11, 15),
    ],
    description="Row-oriented K4s that create many same-row routing demands.",
)

LONG_EDGE_CORNER_STRESS = LayerBenchmark(
    name="LONG_EDGE_CORNER_STRESS",
    groups=[
        (0, 3, 12, 15),
        (1, 2, 13, 14),
        (4, 7, 8, 11),
        (5, 6, 9, 10),
    ],
    inter_edges=[
        (0, 14),
        (3, 13),
        (12, 2),
        (15, 1),
        (4, 10),
        (7, 9),
    ],
    description="Long diagonal/corner edges that pressure outer detours.",
)

DIAGONAL_MIXED_STRESS = LayerBenchmark(
    name="DIAGONAL_MIXED_STRESS",
    groups=[
        (0, 5, 10, 15),
        (3, 6, 9, 12),
        (1, 4, 11, 14),
        (2, 7, 8, 13),
    ],
    inter_edges=[
        (0, 3),
        (5, 6),
        (10, 9),
        (15, 12),
        (1, 2),
        (14, 13),
    ],
    description="Mixed diagonal groups and inter edges to stress route diversity.",
)


def build_k4_edges(group: Sequence[int]) -> List[Edge]:
    """Return all six normalized K4 edges inside a four-node group."""
    return sorted(_normalize_edge(edge) for edge in combinations(group, 2))


def build_layer_from_groups(groups: Sequence[Sequence[int]], inter_edges: Sequence[Edge]) -> List[Edge]:
    """Build a deterministic layer from four local K4s plus inter-group edges."""
    edges = [
        edge
        for group in groups
        for edge in build_k4_edges(group)
    ]
    edges.extend(_normalize_edge(edge) for edge in inter_edges)
    return sorted(edges)


def get_local_30_edge_benchmark() -> List[Edge]:
    """Return the fixed Stage 4 30-edge single-layer benchmark."""
    return LOCAL_30_EDGE_BENCHMARK.layer_edges()


def get_all_layer30_benchmarks() -> List[LayerBenchmark]:
    """Return all deterministic Stage 5 30-edge benchmarks."""
    return [
        LOCAL_30_EDGE_BENCHMARK,
        HIGH_DEGREE_PORT_STRESS,
        ROW_K4_STRESS,
        LONG_EDGE_CORNER_STRESS,
        DIAGONAL_MIXED_STRESS,
    ]


def get_benchmark_by_name(name: str) -> LayerBenchmark:
    """Return one benchmark by exact name."""
    for benchmark in get_all_layer30_benchmarks():
        if benchmark.name == name:
            return benchmark
    raise KeyError(f"unknown layer30 benchmark: {name}")


def verify_4k4_plus_6_structure(
    layer_edges: Sequence[Edge],
    groups: Sequence[Sequence[int]],
    inter_edges: Sequence[Edge],
) -> Dict[str, object]:
    """Validate the fixed 4*K4 + 6 inter-edge benchmark shape."""
    normalized_layer_edges = [_normalize_edge(edge) for edge in layer_edges]
    normalized_inter_edges = [_normalize_edge(edge) for edge in inter_edges]
    group_nodes = [int(node) for group in groups for node in group]
    group_sets = [set(int(node) for node in group) for group in groups]
    group_by_node = {
        node: group_index
        for group_index, group in enumerate(group_sets)
        for node in group
    }
    intra_edges = {
        edge
        for group in groups
        for edge in build_k4_edges(group)
    }
    inter_edge_set = set(normalized_inter_edges)
    duplicate_edges = len(normalized_layer_edges) != len(set(normalized_layer_edges))
    inter_edges_inside_group = [
        edge
        for edge in normalized_inter_edges
        if any(edge[0] in group and edge[1] in group for group in group_sets)
    ]
    inter_edges_duplicate_intra = [
        edge
        for edge in normalized_inter_edges
        if edge in intra_edges
    ]
    inter_edges_not_crossing_groups = [
        edge
        for edge in normalized_inter_edges
        if group_by_node.get(edge[0]) == group_by_node.get(edge[1])
    ]

    checks = {
        "exactly_4_groups": len(groups) == 4,
        "group_size_4": all(len(group) == 4 for group in groups),
        "groups_disjoint": len(group_nodes) == len(set(group_nodes)),
        "covers_16_nodes": set(group_nodes) == set(range(16)),
        "intra_k4_edges_24": len(intra_edges) == 24,
        "inter_edges_6": len(inter_edge_set) == 6,
        "total_edges_30": len(normalized_layer_edges) == 30,
        "no_duplicate_edges": not duplicate_edges,
        "inter_edges_not_inside_group": not inter_edges_inside_group,
        "inter_edges_cross_groups": not inter_edges_not_crossing_groups,
        "inter_edges_not_duplicate_intra": not inter_edges_duplicate_intra,
        "layer_edges_match_components": set(normalized_layer_edges) == intra_edges | inter_edge_set,
    }
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "intra_edge_count": len(intra_edges),
        "inter_edge_count": len(inter_edge_set),
        "total_edge_count": len(normalized_layer_edges),
        "duplicate_edges": duplicate_edges,
        "inter_edges_inside_group": [list(edge) for edge in inter_edges_inside_group],
        "inter_edges_not_crossing_groups": [list(edge) for edge in inter_edges_not_crossing_groups],
        "inter_edges_duplicate_intra": [list(edge) for edge in inter_edges_duplicate_intra],
    }


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)
