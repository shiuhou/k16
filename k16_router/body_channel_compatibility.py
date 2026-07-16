from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

Coordinate = tuple[int, int]
Edge = tuple[int, int]


def extract_body_channel_signature(route_option: Any) -> dict[str, Any]:
    body_vertices = sorted([tuple(point) for point in getattr(route_option, "body_vertices", set())])
    body_grid_edges = sorted(
        [
            [list(edge[0]), list(edge[1])]
            for edge in getattr(route_option, "body_grid_edges", set())
        ]
    )
    return {
        "body_channel_id": str(getattr(route_option, "body_channel_id", "")),
        "body_channel_family": str(getattr(route_option, "body_channel_family", "") or getattr(route_option, "route_family", "")),
        "body_lane_axis": str(getattr(route_option, "body_lane_axis", "")),
        "body_lane_coordinate": int(getattr(route_option, "body_lane_coordinate", 0) or 0),
        "body_lane_offset": int(getattr(route_option, "body_lane_offset", 0) or 0),
        "body_channel_depth": int(getattr(route_option, "body_channel_depth", 0) or 0),
        "body_corridor_id": str(getattr(route_option, "body_corridor_id", "")),
        "body_vertices": [list(point) for point in body_vertices],
        "body_grid_edges": body_grid_edges,
        "body_hotspot_vertices_touched": [list(point) for point in sorted(getattr(route_option, "body_hotspot_vertices_touched", set()))],
        "body_entry_vertex": list(getattr(route_option, "body_entry_vertex")) if getattr(route_option, "body_entry_vertex", None) else None,
        "body_exit_vertex": list(getattr(route_option, "body_exit_vertex")) if getattr(route_option, "body_exit_vertex", None) else None,
        "outer_lane_used": bool(getattr(route_option, "outer_lane_used", False)),
        "long_edge_body_route": bool(getattr(route_option, "long_edge_body_route", False)),
        "route_family": str(getattr(route_option, "route_family", "")),
    }


def analyze_body_channel_pressure(
    layer_edges: Sequence[Edge],
    route_options_by_edge: Mapping[Edge, Sequence[Any]],
) -> dict[str, Any]:
    vertex_usage: Counter[Coordinate] = Counter()
    channel_usage: Counter[str] = Counter()
    corridor_usage: Counter[str] = Counter()
    diversity_by_edge: dict[str, dict[str, Any]] = {}
    signatures_by_edge: dict[Edge, list[dict[str, Any]]] = {}

    for edge in layer_edges:
        normalized = (int(edge[0]), int(edge[1]))
        signatures = [extract_body_channel_signature(option) for option in route_options_by_edge.get(normalized, [])]
        signatures_by_edge[normalized] = signatures
        channels = {signature["body_channel_id"] for signature in signatures if signature.get("body_channel_id")}
        families = {signature["body_channel_family"] for signature in signatures if signature.get("body_channel_id")}
        corridors = {signature["body_corridor_id"] for signature in signatures if signature.get("body_corridor_id")}
        diversity_by_edge[_edge_key(normalized)] = {
            "edge": list(normalized),
            "body_channel_count": len(channels),
            "body_channel_family_count": len(families),
            "body_corridor_count": len(corridors),
            "body_channel_ids": sorted(channels),
        }
        for signature in signatures:
            if signature.get("body_channel_id"):
                channel_usage[str(signature["body_channel_id"])] += 1
            if signature.get("body_corridor_id"):
                corridor_usage[str(signature["body_corridor_id"])] += 1
            for point in signature.get("body_vertices", []):
                vertex_usage[(int(point[0]), int(point[1]))] += 1

    conflict_pairs = _body_channel_conflict_pairs(signatures_by_edge)
    return {
        "top_body_channel_hotspots": [
            {"body_channel_id": channel, "usage_count": count}
            for channel, count in channel_usage.most_common(20)
        ],
        "top_body_vertex_hotspots": [
            {"body_vertex": list(vertex), "usage_count": count}
            for vertex, count in vertex_usage.most_common(20)
        ],
        "body_channel_usage_count": dict(sorted(channel_usage.items())),
        "body_corridor_usage_count": dict(sorted(corridor_usage.items())),
        "body_channel_conflict_pairs": conflict_pairs[:100],
        "suggested_missing_body_lanes": _suggest_missing_lanes(diversity_by_edge),
        "body_channel_diversity_by_edge": diversity_by_edge,
        "route_pairs_sharing_body_vertices": sum(1 for item in conflict_pairs if item["shared_body_vertices"]),
        "route_pairs_crossing_in_body_grid": sum(1 for item in conflict_pairs if item["conflict_type"] == "BODY_TRUE_CROSSING"),
        "route_pairs_touching_at_bend_in_body_grid": sum(1 for item in conflict_pairs if item["conflict_type"] == "BODY_TOUCH_AT_BEND"),
    }


def _body_channel_conflict_pairs(signatures_by_edge: Mapping[Edge, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    edge_items = list(signatures_by_edge.items())
    for index, (edge_a, sigs_a) in enumerate(edge_items):
        vertices_a = {tuple(vertex) for signature in sigs_a for vertex in signature.get("body_vertices", [])}
        if not vertices_a:
            continue
        for edge_b, sigs_b in edge_items[index + 1:]:
            vertices_b = {tuple(vertex) for signature in sigs_b for vertex in signature.get("body_vertices", [])}
            shared = sorted(vertices_a & vertices_b)
            if not shared:
                continue
            pairs.append(
                {
                    "edge_a": list(edge_a),
                    "edge_b": list(edge_b),
                    "shared_body_vertices": [list(vertex) for vertex in shared[:20]],
                    "shared_count": len(shared),
                    "conflict_type": "BODY_CHANNEL_HOTSPOT",
                }
            )
    pairs.sort(key=lambda item: (-int(item["shared_count"]), item["edge_a"], item["edge_b"]))
    return pairs


def _suggest_missing_lanes(diversity_by_edge: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    suggestions = []
    for key, item in sorted(diversity_by_edge.items()):
        if int(item.get("body_channel_count", 0)) >= 2:
            continue
        suggestions.append(
            {
                "edge_key": key,
                "edge": item.get("edge", []),
                "reason": "low_body_channel_diversity",
                "covered_body_channel_count": int(item.get("body_channel_count", 0)),
            }
        )
    return suggestions


def _edge_key(edge: Edge) -> str:
    return f"({min(edge)},{max(edge)})"
