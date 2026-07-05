from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .geometry import (
    path_length,
    polyline_to_direction_segments,
    polyline_to_grid_edges,
    polyline_to_grid_vertices,
    route_to_polyline_L_shape,
)
from .problem import GRID_COORDS
from .resources import OccupancyTable, build_occupancy_table
from .verifier import generate_conflict_report

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]
Route = Dict[str, object]


def generate_l_shape_variants(
    start: Coordinate,
    end: Coordinate,
    track_step: int = 10,
    occupancy: Optional[OccupancyTable] = None,
) -> List[Tuple[Coordinate, ...]]:
    """Return deterministic horizontal, vertical, and best detour L variants."""
    horizontal_first = route_to_polyline_L_shape(start, end)
    vertical_first = _simplify_polyline((start, (start[0], end[1]), end))
    variants = _unique_polylines([horizontal_first, vertical_first])

    detour = _best_detour_variant(start, end, track_step=track_step, occupancy=occupancy)
    if detour is not None:
        variants = _unique_polylines([*variants, detour])

    return variants[:3]


def generate_grid_aware_routes(
    edges: Sequence[Edge],
    terminals: Sequence[Coordinate] = GRID_COORDS,
    track_step: int = 10,
    reroute_passes: int = 3,
) -> List[Route]:
    """Generate deterministic congestion-aware Manhattan routes without CP-SAT."""
    normalized_edges = [(int(edge[0]), int(edge[1])) for edge in edges]
    routes: List[Route] = []

    for edge in normalized_edges:
        start = terminals[edge[0]]
        end = terminals[edge[1]]
        occupancy = build_occupancy_table(routes, track_step=track_step)
        polyline = _choose_best_polyline(
            edge,
            start,
            end,
            occupancy=occupancy,
            track_step=track_step,
        )
        routes.append(_route_record(edge, polyline, track_step=track_step))

    return _reroute_until_stable(
        routes,
        terminals=terminals,
        track_step=track_step,
        reroute_passes=reroute_passes,
    )


def _choose_best_polyline(
    edge: Edge,
    start: Coordinate,
    end: Coordinate,
    occupancy: OccupancyTable,
    track_step: int,
) -> Tuple[Coordinate, ...]:
    variants = generate_l_shape_variants(start, end, track_step=track_step, occupancy=occupancy)
    return min(
        variants,
        key=lambda polyline: _occupancy_score(edge, polyline, occupancy, track_step=track_step),
    )


def _occupancy_score(
    edge: Edge,
    polyline: Sequence[Coordinate],
    occupancy: OccupancyTable,
    track_step: int,
) -> Tuple[int, int, int, int, int, Tuple[Coordinate, ...]]:
    grid_edges = polyline_to_grid_edges(polyline, track_step=track_step)
    grid_vertices = polyline_to_grid_vertices(polyline, track_step=track_step)
    endpoints = {polyline[0], polyline[-1]}

    occupied_edge_count = sum(1 for grid_edge in grid_edges if occupancy.grid_edge_usage_count.get(grid_edge, 0) > 0)
    occupied_vertex_count = sum(
        1
        for grid_vertex in grid_vertices
        if grid_vertex not in endpoints and occupancy.grid_vertex_usage_count.get(grid_vertex, 0) > 0
    )
    edge_pressure = sum(occupancy.grid_edge_usage_count.get(grid_edge, 0) for grid_edge in grid_edges)
    vertex_pressure = sum(
        occupancy.grid_vertex_usage_count.get(grid_vertex, 0)
        for grid_vertex in grid_vertices
        if grid_vertex not in endpoints
    )

    return (
        occupied_edge_count,
        occupied_vertex_count,
        edge_pressure,
        vertex_pressure,
        path_length(polyline),
        tuple(polyline),
    )


def _reroute_until_stable(
    routes: List[Route],
    terminals: Sequence[Coordinate],
    track_step: int,
    reroute_passes: int,
) -> List[Route]:
    current = list(routes)
    current_score = _global_route_score(current, track_step=track_step)

    for _pass_index in range(reroute_passes):
        changed = False
        for route_index, route in enumerate(list(current)):
            edge = route["edge"]
            start = terminals[edge[0]]
            end = terminals[edge[1]]
            remaining_routes = current[:route_index] + current[route_index + 1:]
            occupancy = build_occupancy_table(remaining_routes, track_step=track_step)
            candidates = generate_l_shape_variants(start, end, track_step=track_step, occupancy=occupancy)

            best_routes = current
            best_score = current_score
            for candidate in candidates:
                candidate_routes = list(current)
                candidate_routes[route_index] = _route_record(edge, candidate, track_step=track_step)
                candidate_score = _global_route_score(candidate_routes, track_step=track_step)
                if candidate_score < best_score:
                    best_score = candidate_score
                    best_routes = candidate_routes

            if best_routes is not current:
                current = best_routes
                current_score = best_score
                changed = True

        if not changed:
            break

    return current


def _global_route_score(routes: Sequence[Route], track_step: int) -> Tuple[int, int, int, int]:
    report = generate_conflict_report(routes, track_step=track_step)
    summary = report["conflict_summary"]
    return (
        summary["total_conflicts"],
        summary["conflict_route_count"],
        summary["grid_edge_conflict_count"],
        sum(path_length(route["polyline"]) for route in routes),
    )


def _best_detour_variant(
    start: Coordinate,
    end: Coordinate,
    track_step: int,
    occupancy: Optional[OccupancyTable],
) -> Optional[Tuple[Coordinate, ...]]:
    if occupancy is None:
        occupancy = OccupancyTable(grid_edge_usage_count={}, grid_vertex_usage_count={})

    candidates = _detour_candidates(start, end, track_step=track_step)
    if not candidates:
        return None

    return min(
        candidates,
        key=lambda polyline: _occupancy_score((-1, -1), polyline, occupancy, track_step=track_step),
    )


def _detour_candidates(start: Coordinate, end: Coordinate, track_step: int) -> List[Tuple[Coordinate, ...]]:
    terminal_xs = [point[0] for point in GRID_COORDS]
    terminal_ys = [point[1] for point in GRID_COORDS]
    detour_rows = [min(terminal_ys) - track_step, max(terminal_ys) + track_step]
    detour_cols = [min(terminal_xs) - track_step, max(terminal_xs) + track_step]

    candidates: List[Tuple[Coordinate, ...]] = []
    for row in detour_rows:
        candidates.append(_simplify_polyline((start, (start[0], row), (end[0], row), end)))
    for col in detour_cols:
        candidates.append(_simplify_polyline((start, (col, start[1]), (col, end[1]), end)))

    direct_variants = set(_unique_polylines([
        route_to_polyline_L_shape(start, end),
        _simplify_polyline((start, (start[0], end[1]), end)),
    ]))
    return [
        candidate
        for candidate in _unique_polylines(candidates)
        if candidate not in direct_variants
    ]


def _route_record(edge: Edge, polyline: Sequence[Coordinate], track_step: int) -> Route:
    normalized_polyline = tuple(polyline)
    return {
        "edge": edge,
        "polyline": normalized_polyline,
        "grid_edges": polyline_to_grid_edges(normalized_polyline, track_step=track_step),
        "grid_vertices": polyline_to_grid_vertices(normalized_polyline, track_step=track_step),
        "direction_segments": polyline_to_direction_segments(normalized_polyline),
    }


def _simplify_polyline(polyline: Sequence[Coordinate]) -> Tuple[Coordinate, ...]:
    deduped: List[Coordinate] = []
    for point in polyline:
        if not deduped or deduped[-1] != point:
            deduped.append(point)

    simplified: List[Coordinate] = []
    for point in deduped:
        simplified.append(point)
        while len(simplified) >= 3:
            a, b, c = simplified[-3:]
            if (a[0] == b[0] == c[0]) or (a[1] == b[1] == c[1]):
                simplified.pop(-2)
            else:
                break
    return tuple(simplified)


def _unique_polylines(polylines: Sequence[Sequence[Coordinate]]) -> List[Tuple[Coordinate, ...]]:
    unique: List[Tuple[Coordinate, ...]] = []
    for polyline in polylines:
        normalized = tuple(polyline)
        if normalized not in unique:
            unique.append(normalized)
    return unique
