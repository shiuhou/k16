from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Set, Tuple

Coordinate = Tuple[int, int]


def manhattan_distance(start: Coordinate, end: Coordinate) -> int:
    """Return the Manhattan distance between two coordinates."""
    return abs(start[0] - end[0]) + abs(start[1] - end[1])


def shortest_path_candidates(start: Coordinate, end: Coordinate) -> List[Tuple[Coordinate, ...]]:
    """Return direct or L-shaped shortest Manhattan candidates for two points."""
    horizontal_first = route_to_polyline_L_shape(start, end)
    if len(horizontal_first) == 2:
        return [horizontal_first]

    vertical_first = (start, (start[0], end[1]), end)
    return [horizontal_first, vertical_first]


def route_to_polyline_L_shape(start: Coordinate, end: Coordinate) -> Tuple[Coordinate, ...]:
    """Return the MVP horizontal-first L-shape polyline between two coordinates."""
    if start[0] == end[0] or start[1] == end[1]:
        return (start, end)

    return (start, (end[0], start[1]), end)


def polyline_to_direction_segments(polyline: Sequence[Coordinate]) -> List[Dict[str, object]]:
    """Return direction, start, end, and length for each Manhattan segment."""
    if not validate_polyline(polyline):
        raise ValueError("polyline must be axis-aligned")

    segments: List[Dict[str, object]] = []
    for start, end in zip(polyline, polyline[1:]):
        if start == end:
            continue

        if start[0] == end[0]:
            direction = "N" if end[1] > start[1] else "S"
        else:
            direction = "E" if end[0] > start[0] else "W"

        segments.append(
            {
                "start": start,
                "end": end,
                "direction": direction,
                "length": manhattan_distance(start, end),
            }
        )
    return segments


def canonicalize_path(path: Sequence[Coordinate]) -> Tuple[Coordinate, ...]:
    """Return a canonical representation of a path."""
    return tuple(path)


def path_length(path: Iterable[Coordinate]) -> int:
    """Return the Manhattan length of a path if it is represented as a sequence of points."""
    points = list(path)
    if len(points) < 2:
        return 0
    return sum(abs(points[i][0] - points[i - 1][0]) + abs(points[i][1] - points[i - 1][1]) for i in range(1, len(points)))


def validate_polyline(polyline: Sequence[Coordinate]) -> bool:
    """Check whether a polyline is a valid Manhattan path composed of axis-aligned segments."""
    if len(polyline) < 2:
        return True

    for prev, curr in zip(polyline, polyline[1:]):
        if prev[0] != curr[0] and prev[1] != curr[1]:
            return False

    return True


def _normalize_edge(a: Coordinate, b: Coordinate) -> Tuple[Coordinate, Coordinate]:
    """Normalize an undirected grid edge so direction does not matter."""
    if a <= b:
        return a, b
    return b, a


def _segment_to_atomic_points(start: Coordinate, end: Coordinate, track_step: int) -> List[Coordinate]:
    """Return segment points spaced exactly one track step apart."""
    if start == end:
        return [start]

    length = manhattan_distance(start, end)
    if length % track_step != 0:
        raise ValueError("polyline segment length must be a multiple of track_step")

    step_count = length // track_step
    if start[0] == end[0]:
        step_y = track_step if end[1] > start[1] else -track_step
        return [(start[0], start[1] + step_y * index) for index in range(step_count + 1)]

    step_x = track_step if end[0] > start[0] else -track_step
    return [(start[0] + step_x * index, start[1]) for index in range(step_count + 1)]


def polyline_to_resources(polyline: Sequence[Coordinate], track_step: int = 1) -> Dict[str, object]:
    """Discretize a polyline into grid vertices and grid edges for Manhattan routing."""
    if track_step <= 0:
        raise ValueError("track_step must be positive")

    if not validate_polyline(polyline):
        raise ValueError("polyline must be axis-aligned")

    vertices: Set[Coordinate] = set()
    edges: Set[Tuple[Coordinate, Coordinate]] = set()

    for start, end in zip(polyline, polyline[1:]):
        atomic_points = _segment_to_atomic_points(start, end, track_step)
        vertices.update(atomic_points)
        for left, right in zip(atomic_points, atomic_points[1:]):
            edges.add(_normalize_edge(left, right))

    return {
        "grid_vertices": vertices,
        "grid_edges": edges,
        "track_step": track_step,
    }


def polyline_to_grid_edges(polyline: Sequence[Coordinate], track_step: int = 1) -> Set[Tuple[Coordinate, Coordinate]]:
    """Return the discrete grid edges occupied by a Manhattan polyline."""
    return set(polyline_to_resources(polyline, track_step=track_step)["grid_edges"])


def polyline_to_grid_vertices(polyline: Sequence[Coordinate], track_step: int = 1) -> Set[Coordinate]:
    """Return the discrete grid vertices occupied by a Manhattan polyline."""
    return set(polyline_to_resources(polyline, track_step=track_step)["grid_vertices"])


def route_to_resources(polyline: Sequence[Coordinate], track_step: int = 1) -> Dict[str, object]:
    """Public wrapper that converts a polyline into discrete routing resources."""
    return polyline_to_resources(polyline, track_step=track_step)
