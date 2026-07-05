from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .geometry import (
    polyline_to_direction_segments,
    polyline_to_grid_edges,
    polyline_to_grid_vertices,
    route_to_polyline_L_shape,
)
from .problem import GRID_COORDS

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]
Route = Dict[str, object]


def generate_simple_routes(
    edges: Sequence[Edge],
    terminals: Sequence[Coordinate] = GRID_COORDS,
    track_step: int = 10,
) -> List[Route]:
    """Generate one horizontal-first L-shape route for each edge."""
    routes: List[Route] = []
    for edge in edges:
        normalized_edge = (int(edge[0]), int(edge[1]))
        start = terminals[normalized_edge[0]]
        end = terminals[normalized_edge[1]]
        polyline = route_to_polyline_L_shape(start, end)
        routes.append(
            {
                "edge": normalized_edge,
                "polyline": polyline,
                "grid_edges": polyline_to_grid_edges(polyline, track_step=track_step),
                "grid_vertices": polyline_to_grid_vertices(polyline, track_step=track_step),
                "direction_segments": polyline_to_direction_segments(polyline),
            }
        )
    return routes
