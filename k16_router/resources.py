from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, DefaultDict, Dict, List, Sequence, Tuple

from .geometry import polyline_to_grid_edges, polyline_to_grid_vertices

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]
GridEdge = Tuple[Coordinate, Coordinate]
RouteRecord = Tuple[Edge, Tuple[Coordinate, ...]]


@dataclass(frozen=True)
class ResourceMap:
    """Route resource usage indexed by occupied grid resource."""

    grid_edge_usage: Dict[GridEdge, List[int]]
    grid_vertex_usage: Dict[Coordinate, List[int]]

    def top_congested_edges(self, limit: int = 5) -> List[Dict[str, Any]]:
        return [
            {
                "grid_edge": _grid_edge_to_json(grid_edge),
                "usage_count": len(route_indices),
                "route_indices": list(route_indices),
            }
            for grid_edge, route_indices in _top_resources(self.grid_edge_usage, limit)
        ]

    def top_congested_vertices(self, limit: int = 5) -> List[Dict[str, Any]]:
        return [
            {
                "grid_vertex": _point_to_json(vertex),
                "usage_count": len(route_indices),
                "route_indices": list(route_indices),
            }
            for vertex, route_indices in _top_resources(self.grid_vertex_usage, limit)
        ]


@dataclass(frozen=True)
class OccupancyTable:
    """Grid resource occupancy counts used during greedy routing."""

    grid_edge_usage_count: Dict[GridEdge, int]
    grid_vertex_usage_count: Dict[Coordinate, int]


def normalize_routes(routes: Any) -> List[RouteRecord]:
    """Normalize route dicts or tuple records into edge/polyline pairs."""
    if isinstance(routes, dict):
        route_items = routes.get("routes", [])
    else:
        route_items = routes

    normalized: List[RouteRecord] = []
    for item in route_items or []:
        if isinstance(item, dict):
            edge = item["edge"]
            polyline = item["polyline"]
        else:
            edge, polyline = item

        normalized_edge = (int(edge[0]), int(edge[1]))
        normalized_polyline = tuple((int(point[0]), int(point[1])) for point in polyline)
        normalized.append((normalized_edge, normalized_polyline))
    return normalized


def build_resource_map(routes: Any, track_step: int = 10) -> ResourceMap:
    """Build route-index usage maps for grid edges and grid vertices."""
    edge_usage: DefaultDict[GridEdge, List[int]] = defaultdict(list)
    vertex_usage: DefaultDict[Coordinate, List[int]] = defaultdict(list)

    for route_index, (_edge, polyline) in enumerate(normalize_routes(routes)):
        for grid_edge in sorted(polyline_to_grid_edges(polyline, track_step=track_step)):
            edge_usage[grid_edge].append(route_index)
        for grid_vertex in sorted(polyline_to_grid_vertices(polyline, track_step=track_step)):
            vertex_usage[grid_vertex].append(route_index)

    return ResourceMap(
        grid_edge_usage=dict(edge_usage),
        grid_vertex_usage=dict(vertex_usage),
    )


def build_occupancy_table(routes: Any, track_step: int = 10) -> OccupancyTable:
    """Build count-only occupancy tables for greedy route selection."""
    resource_map = build_resource_map(routes, track_step=track_step)
    return OccupancyTable(
        grid_edge_usage_count={
            grid_edge: len(route_indices)
            for grid_edge, route_indices in resource_map.grid_edge_usage.items()
        },
        grid_vertex_usage_count={
            grid_vertex: len(route_indices)
            for grid_vertex, route_indices in resource_map.grid_vertex_usage.items()
        },
    )


def _point_to_json(point: Coordinate) -> List[int]:
    return [point[0], point[1]]


def _grid_edge_to_json(grid_edge: GridEdge) -> List[List[int]]:
    return [_point_to_json(grid_edge[0]), _point_to_json(grid_edge[1])]


def _top_resources(resource_usage: Dict[Any, List[int]], limit: int) -> List[Tuple[Any, List[int]]]:
    congested = [
        (resource, route_indices)
        for resource, route_indices in resource_usage.items()
        if len(route_indices) > 1
    ]
    return sorted(
        congested,
        key=lambda item: (len(item[1]), item[0]),
        reverse=True,
    )[:limit]
