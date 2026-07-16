from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha1
from typing import Any, Iterable, Mapping, Sequence, Tuple

from .geometry import path_length
from .problem import GRID_COORDS

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]


@dataclass(frozen=True)
class BodyChannelLane:
    lane_id: str
    lane_type: str
    axis: str
    coordinate: int
    offset: int
    protected_vertices: Tuple[Coordinate, ...]
    protected_grid_edges: Tuple[Tuple[Coordinate, Coordinate], ...]
    forbidden_hotspot_vertices: Tuple[Coordinate, ...]
    allowed_edge_classes: Tuple[str, ...]
    preferred_edge_length_class: str
    lane_capacity_hint: int = 2

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["protected_vertices"] = [list(vertex) for vertex in self.protected_vertices]
        data["protected_grid_edges"] = [[list(a), list(b)] for a, b in self.protected_grid_edges]
        data["forbidden_hotspot_vertices"] = [list(vertex) for vertex in self.forbidden_hotspot_vertices]
        return data


def edge_key(edge: Sequence[int]) -> str:
    left, right = normalize_edge(edge)
    return f"({left},{right})"


def normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def build_body_channel_lane_palette(coords: Sequence[Coordinate] = GRID_COORDS) -> list[BodyChannelLane]:
    """Build a reusable macro lane palette for the fixed 4x4 body grid."""
    xs = sorted({int(point[0]) for point in coords})
    ys = sorted({int(point[1]) for point in coords})
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    lanes: list[BodyChannelLane] = []

    for row_index, y in enumerate(ys):
        for offset in (2, -2):
            coord = y + offset
            lane_type = "H_INNER"
            lanes.append(
                _make_lane(
                    lane_id=f"H_INNER_R{row_index}_{'P' if offset > 0 else 'M'}{abs(offset)}",
                    lane_type=lane_type,
                    axis="horizontal",
                    coordinate=coord,
                    offset=offset,
                    sweep_values=range(min_x - 4, max_x + 5),
                    allowed_edge_classes=(
                        "LENGTH20_ROW",
                        "LENGTH30_LONG_ROW",
                        "SHORT_LOCAL",
                        "INTER_GROUP_BRIDGE",
                        "K4_INTERNAL_EDGE",
                    ),
                    preferred_edge_length_class="row",
                )
            )
    for col_index, x in enumerate(xs):
        for offset in (2, -2):
            coord = x + offset
            lanes.append(
                _make_lane(
                    lane_id=f"V_INNER_C{col_index}_{'P' if offset > 0 else 'M'}{abs(offset)}",
                    lane_type="V_INNER",
                    axis="vertical",
                    coordinate=coord,
                    offset=offset,
                    sweep_values=range(min_y - 4, max_y + 5),
                    allowed_edge_classes=(
                        "LENGTH20_COL",
                        "LENGTH30_LONG_COL",
                        "SHORT_LOCAL",
                        "INTER_GROUP_BRIDGE",
                        "K4_INTERNAL_EDGE",
                    ),
                    preferred_edge_length_class="col",
                )
            )
    for level, margin in enumerate((6, 10), start=1):
        lanes.append(
            _make_lane(
                lane_id=f"H_OUTER_TOP_{level}",
                lane_type="H_OUTER",
                axis="horizontal",
                coordinate=min_y - margin,
                offset=-margin,
                sweep_values=range(min_x - margin, max_x + margin + 1),
                allowed_edge_classes=("LENGTH30_LONG_ROW", "LENGTH30_DIAGONAL", "INTER_GROUP_BRIDGE"),
                preferred_edge_length_class="long",
                capacity=3,
            )
        )
        lanes.append(
            _make_lane(
                lane_id=f"H_OUTER_BOTTOM_{level}",
                lane_type="H_OUTER",
                axis="horizontal",
                coordinate=max_y + margin,
                offset=margin,
                sweep_values=range(min_x - margin, max_x + margin + 1),
                allowed_edge_classes=("LENGTH30_LONG_ROW", "LENGTH30_DIAGONAL", "INTER_GROUP_BRIDGE"),
                preferred_edge_length_class="long",
                capacity=3,
            )
        )
        lanes.append(
            _make_lane(
                lane_id=f"V_OUTER_LEFT_{level}",
                lane_type="V_OUTER",
                axis="vertical",
                coordinate=min_x - margin,
                offset=-margin,
                sweep_values=range(min_y - margin, max_y + margin + 1),
                allowed_edge_classes=("LENGTH30_LONG_COL", "LENGTH30_DIAGONAL", "INTER_GROUP_BRIDGE"),
                preferred_edge_length_class="long",
                capacity=3,
            )
        )
        lanes.append(
            _make_lane(
                lane_id=f"V_OUTER_RIGHT_{level}",
                lane_type="V_OUTER",
                axis="vertical",
                coordinate=max_x + margin,
                offset=margin,
                sweep_values=range(min_y - margin, max_y + margin + 1),
                allowed_edge_classes=("LENGTH30_LONG_COL", "LENGTH30_DIAGONAL", "INTER_GROUP_BRIDGE"),
                preferred_edge_length_class="long",
                capacity=3,
            )
        )
    lanes.extend(
        [
            _make_lane(
                lane_id="PERIMETER_RING_1",
                lane_type="PERIMETER",
                axis="mixed",
                coordinate=0,
                offset=8,
                sweep_values=(),
                allowed_edge_classes=("LENGTH30_DIAGONAL", "INTER_GROUP_BRIDGE"),
                preferred_edge_length_class="long",
                capacity=4,
            ),
            _make_lane(
                lane_id="DIAGONAL_PROXY_MAIN",
                lane_type="DIAGONAL_PROXY",
                axis="mixed",
                coordinate=0,
                offset=4,
                sweep_values=(),
                allowed_edge_classes=("LENGTH20_DIAGONAL", "LENGTH30_DIAGONAL", "INTER_GROUP_BRIDGE"),
                preferred_edge_length_class="diagonal",
                capacity=2,
            ),
            _make_lane(
                lane_id="MIXED_DETOUR_CENTER",
                lane_type="MIXED_DETOUR",
                axis="mixed",
                coordinate=0,
                offset=4,
                sweep_values=(),
                allowed_edge_classes=("SHORT_LOCAL", "LENGTH20_DIAGONAL", "INTER_GROUP_BRIDGE"),
                preferred_edge_length_class="mixed",
                capacity=2,
            ),
        ]
    )
    return lanes


def _make_lane(
    *,
    lane_id: str,
    lane_type: str,
    axis: str,
    coordinate: int,
    offset: int,
    sweep_values: Iterable[int],
    allowed_edge_classes: Sequence[str],
    preferred_edge_length_class: str,
    capacity: int = 2,
) -> BodyChannelLane:
    if axis == "horizontal":
        vertices = tuple((int(value), int(coordinate)) for value in sweep_values)
    elif axis == "vertical":
        vertices = tuple((int(coordinate), int(value)) for value in sweep_values)
    else:
        vertices = tuple()
    edges = tuple((vertices[index], vertices[index + 1]) for index in range(max(0, len(vertices) - 1)))
    return BodyChannelLane(
        lane_id=lane_id,
        lane_type=lane_type,
        axis=axis,
        coordinate=int(coordinate),
        offset=int(offset),
        protected_vertices=vertices,
        protected_grid_edges=edges,
        forbidden_hotspot_vertices=tuple(),
        allowed_edge_classes=tuple(allowed_edge_classes),
        preferred_edge_length_class=preferred_edge_length_class,
        lane_capacity_hint=int(capacity),
    )


def classify_layer_edge_demands(
    layer_edges: Sequence[Edge],
    coords: Sequence[Coordinate] = GRID_COORDS,
    *,
    groups: Sequence[Sequence[int]] | None = None,
    legal_edge_counts: Mapping[str, int] | None = None,
) -> dict[Edge, dict[str, Any]]:
    group_by_node: dict[int, int] = {}
    for group_index, group in enumerate(groups or []):
        for node in group:
            group_by_node[int(node)] = group_index
    features: dict[Edge, dict[str, Any]] = {}
    for raw_edge in layer_edges:
        edge = normalize_edge(raw_edge)
        start = tuple(map(int, coords[edge[0]]))
        end = tuple(map(int, coords[edge[1]]))
        dx = abs(end[0] - start[0])
        dy = abs(end[1] - start[1])
        length = dx + dy
        same_row = start[1] == end[1]
        same_col = start[0] == end[0]
        diagonal_like = not same_row and not same_col
        demand_class = _demand_class(dx, dy, length, same_row, same_col)
        group_pair = tuple(sorted((group_by_node.get(edge[0], -1), group_by_node.get(edge[1], -1))))
        inter_or_k4 = "INTER_GROUP_BRIDGE" if group_pair[0] != group_pair[1] else "K4_INTERNAL_EDGE"
        newly_covered = bool(legal_edge_counts is not None and int(legal_edge_counts.get(edge_key(edge), 0)) == 0)
        pressure = _estimated_edge_pressure(dx, dy, length, diagonal_like)
        features[edge] = {
            "edge": list(edge),
            "edge_length": length,
            "same_row": same_row,
            "same_col": same_col,
            "diagonal_like": diagonal_like,
            "endpoint_quadrants": [_quadrant(start), _quadrant(end)],
            "group_pair": list(group_pair),
            "inter_or_k4_edge": inter_or_k4,
            "newly_covered_edge": newly_covered,
            "estimated_body_pressure": pressure,
            "demand_class": demand_class,
            "preferred_lane_types": _preferred_lane_types(demand_class),
        }
    return features


def _demand_class(dx: int, dy: int, length: int, same_row: bool, same_col: bool) -> str:
    if dx <= 10 and dy <= 10:
        return "SHORT_LOCAL"
    if same_row and length == 20:
        return "LENGTH20_ROW"
    if same_col and length == 20:
        return "LENGTH20_COL"
    if same_row and length >= 30:
        return "LENGTH30_LONG_ROW"
    if same_col and length >= 30:
        return "LENGTH30_LONG_COL"
    if length >= 30:
        return "LENGTH30_DIAGONAL"
    return "LENGTH20_DIAGONAL"


def _preferred_lane_types(demand_class: str) -> tuple[str, ...]:
    if "ROW" in demand_class:
        return ("H_INNER", "H_OUTER", "PERIMETER")
    if "COL" in demand_class:
        return ("V_INNER", "V_OUTER", "PERIMETER")
    if "DIAGONAL" in demand_class:
        return ("DIAGONAL_PROXY", "MIXED_DETOUR", "H_OUTER", "V_OUTER", "PERIMETER")
    return ("H_INNER", "V_INNER", "MIXED_DETOUR")


def _quadrant(point: Coordinate) -> str:
    x, y = point
    return ("E" if x >= 20 else "W") + ("S" if y >= 20 else "N")


def _estimated_edge_pressure(dx: int, dy: int, length: int, diagonal_like: bool) -> int:
    return int(length + (10 if diagonal_like else 0) + max(dx, dy) // 2)


def assign_body_channels_for_layer(
    layer_edges: Sequence[Edge],
    lane_palette: Sequence[BodyChannelLane],
    edge_features: Mapping[Edge, Mapping[str, Any]],
    hotspots: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assign each edge to one macro lane without changing route legality rules."""
    forbidden_vertices = {
        _point_tuple(vertex)
        for vertex in (hotspots or {}).get("forbidden_hotspot_vertices", [])
        if _is_point_like(vertex)
    }
    edge_to_lane: dict[str, dict[str, Any]] = {}
    lane_usage: Counter[str] = Counter()
    lane_conflict_score = 0
    funnel_conflict_score = 0

    for raw_edge in layer_edges:
        edge = normalize_edge(raw_edge)
        feature = edge_features.get(edge, {})
        candidate_lanes = _candidate_lanes_for_feature(lane_palette, feature)
        if not candidate_lanes:
            candidate_lanes = list(lane_palette)
        lane = min(
            candidate_lanes,
            key=lambda item: _lane_assignment_cost(item, feature, lane_usage, forbidden_vertices),
        )
        overlap = len(set(lane.protected_vertices) & forbidden_vertices)
        lane_usage[lane.lane_id] += 1
        lane_conflict_score += max(0, lane_usage[lane.lane_id] - lane.lane_capacity_hint) * 5 + overlap * 20
        funnel_key = tuple(feature.get("endpoint_quadrants", []))
        funnel_conflict_score += sum(1 for entry in edge_to_lane.values() if tuple(entry.get("endpoint_quadrants", [])) == funnel_key)
        edge_to_lane[edge_key(edge)] = {
            "edge": list(edge),
            "lane_id": lane.lane_id,
            "body_channel_lane_id": lane.lane_id,
            "lane_type": lane.lane_type,
            "axis": lane.axis,
            "coordinate": lane.coordinate,
            "offset": lane.offset,
            "demand_class": feature.get("demand_class", ""),
            "endpoint_quadrants": list(feature.get("endpoint_quadrants", [])),
            "preferred_lane_types": list(feature.get("preferred_lane_types", [])),
        }

    overloaded = [
        {"lane_id": lane.lane_id, "usage_count": lane_usage[lane.lane_id], "capacity_hint": lane.lane_capacity_hint}
        for lane in lane_palette
        if lane_usage[lane.lane_id] > lane.lane_capacity_hint
    ]
    assignment_id = _assignment_id(edge_to_lane)
    for item in edge_to_lane.values():
        item["lane_assignment_id"] = assignment_id
    return {
        "lane_assignment_id": assignment_id,
        "edge_to_lane_assignment": edge_to_lane,
        "estimated_lane_conflict_score": int(lane_conflict_score),
        "estimated_funnel_conflict_score": int(funnel_conflict_score),
        "lane_usage_histogram": dict(sorted(lane_usage.items())),
        "overloaded_lanes": overloaded,
        "lane_palette": [lane.to_json() for lane in lane_palette],
    }


def _candidate_lanes_for_feature(
    lane_palette: Sequence[BodyChannelLane],
    feature: Mapping[str, Any],
) -> list[BodyChannelLane]:
    demand_class = str(feature.get("demand_class", ""))
    preferred = set(str(item) for item in feature.get("preferred_lane_types", []))
    return [
        lane
        for lane in lane_palette
        if (not preferred or lane.lane_type in preferred)
        and (not lane.allowed_edge_classes or demand_class in lane.allowed_edge_classes or str(feature.get("inter_or_k4_edge", "")) in lane.allowed_edge_classes)
    ]


def _lane_assignment_cost(
    lane: BodyChannelLane,
    feature: Mapping[str, Any],
    lane_usage: Mapping[str, int],
    forbidden_vertices: set[Coordinate],
) -> tuple[int, int, int, str]:
    overlap = len(set(lane.protected_vertices) & forbidden_vertices)
    usage = int(lane_usage.get(lane.lane_id, 0))
    capacity_overflow = max(0, usage + 1 - lane.lane_capacity_hint)
    demand_class = str(feature.get("demand_class", ""))
    preferred_penalty = 0 if demand_class in lane.allowed_edge_classes else 4
    return (overlap * 100 + capacity_overflow * 20 + usage * 3 + preferred_penalty, abs(int(lane.offset)), int(lane.coordinate), lane.lane_id)


def _assignment_id(edge_to_lane: Mapping[str, Mapping[str, Any]]) -> str:
    payload = "|".join(f"{edge}:{data.get('lane_id')}" for edge, data in sorted(edge_to_lane.items()))
    return "assignment_" + sha1(payload.encode("utf-8")).hexdigest()[:12]


def _is_point_like(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2


def _point_tuple(value: Any) -> Coordinate:
    return (int(value[0]), int(value[1]))
