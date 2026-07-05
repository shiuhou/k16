from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .problem import RouterConfig
from .resources import ResourceMap
from .route_generation import RouteOption
from .terminal import TerminalBox

Coordinate = Tuple[int, int]
RouteRecord = Tuple[Tuple[int, int], Sequence[Coordinate]]


def _coerce_routes(solution: Any) -> List[RouteRecord]:
    if isinstance(solution, dict):
        routes = solution.get("routes", [])
    else:
        routes = solution

    coerced: List[RouteRecord] = []
    for item in routes or []:
        if isinstance(item, dict):
            edge = item["edge"]
            polyline = item["polyline"]
        else:
            edge, polyline = item
        coerced.append(((int(edge[0]), int(edge[1])), tuple(polyline)))
    return coerced


def _normalize_conflict_edges(conflict_edges: Optional[Iterable[Sequence[int]]]) -> Set[Tuple[int, int]]:
    return {
        (int(edge[0]), int(edge[1]))
        for edge in conflict_edges or []
    }


def plot_layer_solution(
    solution: Any,
    config: Optional[RouterConfig] = None,
    output_path: Optional[str | Path] = None,
    conflict_report: Optional[dict[str, Any]] = None,
    conflict_edges: Optional[Iterable[Sequence[int]]] = None,
    show: bool = False,
) -> Any:
    """Plot a Stage 0 layer route set and optionally write it to disk."""
    routes = _coerce_routes(solution)
    if not routes:
        return None

    import matplotlib.pyplot as plt

    cfg = config or RouterConfig()
    figure, axis = plt.subplots(figsize=(6, 6))
    highlighted_edges = _normalize_conflict_edges(conflict_edges)
    if conflict_report is not None:
        highlighted_edges |= _normalize_conflict_edges(conflict_report.get("conflict_edges", []))

    for edge, polyline in routes:
        xs = [point[0] for point in polyline]
        ys = [point[1] for point in polyline]
        color = "red" if edge in highlighted_edges else "blue"
        axis.plot(xs, ys, marker="o", linewidth=2, color=color, label=f"{edge[0]}-{edge[1]}")

    terminal_xs = [point[0] for point in cfg.terminals]
    terminal_ys = [point[1] for point in cfg.terminals]
    axis.scatter(terminal_xs, terminal_ys, color="black", s=28, zorder=5)
    for index, (x, y) in enumerate(cfg.terminals):
        axis.text(x, y + 0.8, str(index), ha="center", va="bottom", fontsize=8)

    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_title("K16 Stage 0 Manhattan Routes")
    axis.grid(True, linewidth=0.5, alpha=0.4)
    axis.legend(loc="upper right", fontsize=7)

    if output_path is not None:
        figure.savefig(output_path, bbox_inches="tight")

    if show:
        plt.show()

    return figure


def plot_resource_heatmaps(
    resource_map: ResourceMap,
    edge_output_path: Optional[str | Path] = None,
    vertex_output_path: Optional[str | Path] = None,
    show: bool = False,
) -> dict[str, Any]:
    """Plot separate grid-edge and grid-vertex congestion heatmaps."""
    import matplotlib.pyplot as plt

    edge_figure, edge_axis = plt.subplots(figsize=(6, 6))
    edge_axis.set_title("Grid Edge Congestion")
    edge_axis.set_aspect("equal", adjustable="box")
    edge_axis.grid(True, linewidth=0.5, alpha=0.4)

    max_edge_usage = max((len(indices) for indices in resource_map.grid_edge_usage.values()), default=1)
    for grid_edge, route_indices in resource_map.grid_edge_usage.items():
        usage_count = len(route_indices)
        xs = [grid_edge[0][0], grid_edge[1][0]]
        ys = [grid_edge[0][1], grid_edge[1][1]]
        edge_axis.plot(
            xs,
            ys,
            color="red" if usage_count > 1 else "blue",
            linewidth=1.5 + 2.5 * usage_count / max_edge_usage,
            alpha=0.75,
        )

    _plot_reference_nodes(edge_axis)
    if edge_output_path is not None:
        edge_figure.savefig(edge_output_path, bbox_inches="tight")

    vertex_figure, vertex_axis = plt.subplots(figsize=(6, 6))
    vertex_axis.set_title("Grid Vertex Congestion")
    vertex_axis.set_aspect("equal", adjustable="box")
    vertex_axis.grid(True, linewidth=0.5, alpha=0.4)

    if resource_map.grid_vertex_usage:
        xs = [vertex[0] for vertex in resource_map.grid_vertex_usage]
        ys = [vertex[1] for vertex in resource_map.grid_vertex_usage]
        usage_counts = [len(indices) for indices in resource_map.grid_vertex_usage.values()]
        vertex_axis.scatter(
            xs,
            ys,
            c=usage_counts,
            s=[40 + 35 * count for count in usage_counts],
            cmap="Reds",
            edgecolors="black",
            linewidths=0.5,
        )

    _plot_reference_nodes(vertex_axis)
    if vertex_output_path is not None:
        vertex_figure.savefig(vertex_output_path, bbox_inches="tight")

    if show:
        plt.show()

    return {
        "grid_edge_heatmap": edge_figure,
        "grid_vertex_heatmap": vertex_figure,
    }


def _plot_reference_nodes(axis: Any) -> None:
    cfg = RouterConfig()
    terminal_xs = [point[0] for point in cfg.terminals]
    terminal_ys = [point[1] for point in cfg.terminals]
    axis.scatter(terminal_xs, terminal_ys, color="black", s=22, zorder=5)


def plot_terminal_boxes_ports(
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    coords: Sequence[Coordinate],
    output_path: Optional[str | Path] = None,
    show: bool = False,
) -> Any:
    """Plot fixed nodes, terminal boxes, ports, and stubs."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    boxes = _coerce_boxes(terminal_boxes)
    figure, axis = plt.subplots(figsize=(7, 7))
    _draw_terminal_boxes(axis, boxes)
    _draw_ports(axis, boxes)
    _draw_fixed_nodes(axis, coords)

    axis.set_title("Terminal Boxes and Dynamic Ports")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linewidth=0.5, alpha=0.4)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    _set_debug_bounds(axis, coords)

    if output_path is not None:
        figure.savefig(output_path, bbox_inches="tight")
    if show:
        plt.show()
    return figure


def plot_candidate_routes_debug(
    route_options: Mapping[Tuple[int, int], Sequence[RouteOption]],
    terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox],
    coords: Sequence[Coordinate],
    output_path: Optional[str | Path] = None,
    title: str = "Top Candidate Route Per Edge",
    show: bool = False,
) -> Any:
    """Plot terminal boxes and each edge's top scored route option."""
    import matplotlib.pyplot as plt

    boxes = _coerce_boxes(terminal_boxes)
    figure, axis = plt.subplots(figsize=(7, 7))
    _draw_terminal_boxes(axis, boxes)
    _draw_fixed_nodes(axis, coords)

    for edge, options in route_options.items():
        if not options:
            continue
        option = options[0]
        xs = [point[0] for point in option.resource_polyline]
        ys = [point[1] for point in option.resource_polyline]
        axis.plot(xs, ys, marker="o", markersize=2.5, linewidth=1.8, label=f"{edge[0]}-{edge[1]}")

    axis.set_title(title)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, linewidth=0.5, alpha=0.4)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.legend(loc="upper right", fontsize=7)
    _set_debug_bounds(axis, coords)

    if output_path is not None:
        figure.savefig(output_path, bbox_inches="tight")
    if show:
        plt.show()
    return figure


def _coerce_boxes(terminal_boxes: Mapping[int, TerminalBox] | Sequence[TerminalBox]) -> List[TerminalBox]:
    if isinstance(terminal_boxes, Mapping):
        return list(terminal_boxes.values())
    return list(terminal_boxes)


def _draw_terminal_boxes(axis: Any, boxes: Sequence[TerminalBox]) -> None:
    from matplotlib.patches import Rectangle

    for box in boxes:
        x_min, y_min, x_max, y_max = box.bbox
        axis.add_patch(
            Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                fill=False,
                edgecolor="black",
                linewidth=1.2,
                alpha=0.85,
            )
        )


def _draw_ports(axis: Any, boxes: Sequence[TerminalBox]) -> None:
    for box in boxes:
        for port in box.ports:
            axis.scatter([port.coord[0]], [port.coord[1]], color="tab:orange", s=24, zorder=6)
            axis.plot(
                [port.stub_start[0], port.stub_end[0]],
                [port.stub_start[1], port.stub_end[1]],
                color="tab:green",
                linewidth=1.5,
                zorder=4,
            )


def _draw_fixed_nodes(axis: Any, coords: Sequence[Coordinate]) -> None:
    xs = [point[0] for point in coords]
    ys = [point[1] for point in coords]
    axis.scatter(xs, ys, color="black", s=24, zorder=7)
    for node, (x, y) in enumerate(coords):
        axis.text(x, y + 1.4, str(node), ha="center", va="bottom", fontsize=8)


def _set_debug_bounds(axis: Any, coords: Sequence[Coordinate]) -> None:
    xs = [point[0] for point in coords]
    ys = [point[1] for point in coords]
    axis.set_xlim(min(xs) - 24, max(xs) + 24)
    axis.set_ylim(min(ys) - 24, max(ys) + 24)
