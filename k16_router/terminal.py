from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

Coordinate = Tuple[int, int]
Edge = Tuple[int, int]
BBox = Tuple[int, int, int, int]
Segment = Tuple[Coordinate, Coordinate]


@dataclass(frozen=True)
class Port:
    """A routing-grid entry point attached to one side of a terminal box."""

    port_id: str = ""
    node: int = -1
    side: str = ""
    coord: Coordinate = (0, 0)
    stub_start: Coordinate = (0, 0)
    stub_end: Coordinate = (0, 0)
    name: str = ""
    terminal: str = ""
    position: Coordinate = (0, 0)
    direction: str = "out"


@dataclass
class TerminalBox:
    """Forbidden center region around a fixed node, with dynamic side ports."""

    node: int = 0
    center: Coordinate = (0, 0)
    bbox: BBox = (0, 0, 0, 0)
    ports: List[Port] = field(default_factory=list)
    name: str = ""
    size: float = 1.0


@dataclass(frozen=True)
class LayerTerminal:
    """A terminal assigned to a specific layer."""

    box: TerminalBox
    ports: List[Port]


def compute_node_degrees(layer_edges: Sequence[Edge]) -> Dict[int, int]:
    """Count how many layer edges touch each node."""
    degrees: Dict[int, int] = {}
    for left, right in layer_edges:
        degrees[int(left)] = degrees.get(int(left), 0) + 1
        degrees[int(right)] = degrees.get(int(right), 0) + 1
    return degrees


def build_terminal_boxes(
    coords: Sequence[Coordinate],
    layer_edges: Sequence[Edge],
    config: Any,
) -> Dict[int, TerminalBox]:
    """Build one terminal box per fixed coordinate and populate its ports."""
    box_radius = int(getattr(config, "box_radius", 1))
    terminal_boxes: Dict[int, TerminalBox] = {}
    for node, center in enumerate(coords):
        x, y = int(center[0]), int(center[1])
        terminal_boxes[node] = TerminalBox(
            node=node,
            center=(x, y),
            bbox=(x - box_radius, y - box_radius, x + box_radius, y + box_radius),
            ports=[],
            name=f"n{node}",
            size=float(box_radius * 2),
        )

    generate_ports_for_layer(terminal_boxes, layer_edges, config)
    return terminal_boxes


def generate_ports_for_layer(
    terminal_boxes: Mapping[int, TerminalBox],
    layer_edges: Sequence[Edge],
    config: Any,
) -> Dict[int, TerminalBox]:
    """Populate terminal boxes with enough N/E/S/W ports for layer degree."""
    degrees = compute_node_degrees(layer_edges)
    base_ports_per_side = int(getattr(config, "ports_per_side", 1))
    port_slack = int(getattr(config, "port_slack", 0))
    track_step = int(getattr(config, "track_step", 1))

    for node, box in terminal_boxes.items():
        degree = degrees.get(node, 0)
        required_port_count = max(degree + port_slack, 1)
        ports_per_side = max(base_ports_per_side, ceil(required_port_count / 4))
        ports: List[Port] = []
        for side in ("N", "E", "S", "W"):
            for side_index, coord in enumerate(_side_port_coords(box, side, ports_per_side)):
                stub_end = _stub_end_for_side(coord, side, track_step)
                ports.append(
                    Port(
                        port_id=f"n{node}_{side}{side_index}",
                        node=node,
                        side=side,
                        coord=coord,
                        stub_start=coord,
                        stub_end=stub_end,
                        name=f"n{node}_{side}{side_index}",
                        terminal=f"n{node}",
                        position=coord,
                        direction=side,
                    )
                )
        box.ports = ports
    return dict(terminal_boxes)


def get_ports_for_node(terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox], node: int) -> List[Port]:
    """Return the ports attached to one node."""
    if isinstance(terminal_boxes, Mapping):
        return list(terminal_boxes[int(node)].ports)

    for box in terminal_boxes:
        if box.node == int(node):
            return list(box.ports)
    return []


def point_inside_terminal_box(point: Coordinate, box: TerminalBox) -> bool:
    """Return true when point is inside or on the terminal box boundary."""
    x_min, y_min, x_max, y_max = box.bbox
    return x_min <= point[0] <= x_max and y_min <= point[1] <= y_max


def segment_intersects_terminal_box(segment: Segment, box: TerminalBox) -> bool:
    """Return true when an axis-aligned segment touches box interior or boundary."""
    start, end = segment
    x_min, y_min, x_max, y_max = box.bbox
    if start[0] == end[0]:
        x = start[0]
        y0, y1 = sorted((start[1], end[1]))
        return x_min <= x <= x_max and max(y0, y_min) <= min(y1, y_max)

    if start[1] == end[1]:
        y = start[1]
        x0, x1 = sorted((start[0], end[0]))
        return y_min <= y <= y_max and max(x0, x_min) <= min(x1, x_max)

    raise ValueError("segment must be axis-aligned")


def terminal_boxes_forbidden_regions(
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    allowed_nodes: Iterable[int] = (),
) -> List[TerminalBox]:
    """Return terminal boxes whose boundary/interior should be forbidden."""
    allowed = {int(node) for node in allowed_nodes}
    return [
        box
        for box in _iter_boxes(terminal_boxes)
        if box.node not in allowed
    ]


def _iter_boxes(terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox]) -> List[TerminalBox]:
    if isinstance(terminal_boxes, Mapping):
        return list(terminal_boxes.values())
    return list(terminal_boxes)


def _side_port_coords(box: TerminalBox, side: str, count: int) -> List[Coordinate]:
    x_min, y_min, x_max, y_max = box.bbox
    if side in {"N", "S"}:
        y = y_max if side == "N" else y_min
        return [(x, y) for x in _even_int_positions(x_min, x_max, count)]

    x = x_max if side == "E" else x_min
    return [(x, y) for y in _even_int_positions(y_min, y_max, count)]


def _even_int_positions(start: int, end: int, count: int) -> List[int]:
    if count <= 1:
        return [(start + end) // 2]
    if count == 2:
        return [start, end]

    span = end - start
    return [start + round(span * index / (count - 1)) for index in range(count)]


def _stub_end_for_side(coord: Coordinate, side: str, track_step: int) -> Coordinate:
    x, y = coord
    if side == "N":
        return (x, y + track_step)
    if side == "E":
        return (x + track_step, y)
    if side == "S":
        return (x, y - track_step)
    if side == "W":
        return (x - track_step, y)
    raise ValueError(f"unknown side: {side}")
