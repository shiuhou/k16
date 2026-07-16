from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k16_router.geometry import path_length  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402

Coordinate = tuple[int, int]
GridEdge = tuple[Coordinate, Coordinate]
Transform = Callable[[Coordinate], Coordinate]

DEFAULT_ACTUAL_SKELETONS = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_calibration" / "actual_skeletons.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_templates"


D4_TRANSFORMS: dict[str, Transform] = {
    "identity": lambda p: (p[0], p[1]),
    "rotate_90": lambda p: (-p[1], p[0]),
    "rotate_180": lambda p: (-p[0], -p[1]),
    "rotate_270": lambda p: (p[1], -p[0]),
    "reflect_x": lambda p: (p[0], -p[1]),
    "reflect_y": lambda p: (-p[0], p[1]),
    "reflect_diag": lambda p: (p[1], p[0]),
    "reflect_anti_diag": lambda p: (-p[1], -p[0]),
}


def write_templates_from_actual_skeletons(
    actual_skeletons_file: str | Path = DEFAULT_ACTUAL_SKELETONS,
    templates_file: str | Path | None = None,
    summary_file: str | Path | None = None,
) -> dict[str, Any]:
    actual_path = Path(actual_skeletons_file)
    output_dir = DEFAULT_OUTPUT_DIR if templates_file is None else Path(templates_file).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    templates_path = Path(templates_file) if templates_file is not None else output_dir / "actual_derived_templates_v3.jsonl"
    summary_path = Path(summary_file) if summary_file is not None else output_dir / "template_summary.json"
    raw_records = read_jsonl(actual_path)
    templates_by_key: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    for record in raw_records:
        template = template_from_actual_skeleton(record)
        canonical = canonicalize_template(template)
        key = canonical["canonical_key"]
        if key in templates_by_key:
            duplicate_count += 1
            templates_by_key[key].setdefault("source_count", 1)
            templates_by_key[key]["source_count"] += 1
            continue
        templates_by_key[key] = canonical
    templates = sorted(templates_by_key.values(), key=lambda item: item["template_id"])
    templates_path.write_text("".join(json.dumps(template, sort_keys=True) + "\n" for template in templates), encoding="utf-8")
    if templates_file is None:
        legacy_path = output_dir / "actual_derived_templates.jsonl"
        legacy_path.write_text(templates_path.read_text(encoding="utf-8"), encoding="utf-8")
        v2_path = output_dir / "actual_derived_templates_v2.jsonl"
        v2_path.write_text(templates_path.read_text(encoding="utf-8"), encoding="utf-8")
    summary = {
        "actual_skeletons_file": str(actual_path),
        "template_file": str(templates_path),
        "raw_actual_skeleton_count": len(raw_records),
        "canonical_template_count": len(templates),
        "template_count_by_demand_class": dict(sorted(Counter(template["demand_class"] for template in templates).items())),
        "template_count_by_shape_type": dict(sorted(Counter(template["skeleton_shape_type"] for template in templates).items())),
        "duplicate_template_count": duplicate_count,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def template_from_actual_skeleton(record: Mapping[str, Any]) -> dict[str, Any]:
    edge = _normalize_edge(record.get("edge", record.get("source_edge", (0, 0))))
    start = _coord(edge[0])
    end = _coord(edge[1])
    endpoint_delta = _sub(end, start)
    body_vertices = sorted(_relative_vertices(record.get("body_vertices", []), start))
    body_grid_edges = sorted(_relative_edges(record.get("body_grid_edges", []), start))
    funnel_vertices = sorted(_relative_vertices(record.get("funnel_vertices", []), start))
    ordered_waypoints = _relative_vertices(
        record.get("ordered_body_waypoints", record.get("skeleton_polyline_points", [])),
        start,
    )
    ordered_segments = _relative_edges(record.get("ordered_body_segments", []), start)
    skeleton_polyline_points = _relative_vertices(
        record.get("skeleton_polyline_points", record.get("ordered_body_waypoints", [])),
        start,
    )
    entry = _sub(_point(record.get("body_entry_vertex", start)), start)
    exit_vertex = _sub(_point(record.get("body_exit_vertex", end)), start)
    edge_length = path_length((start, end))
    shape_type = skeleton_shape_type(body_grid_edges, bool(record.get("outer_lane_used", False)))
    template = {
        "template_id": "",
        "source_edge": list(edge),
        "source_endpoint_coords": [list(start), list(end)],
        "endpoint_delta": list(endpoint_delta),
        "edge_length": int(edge_length),
        "same_row": start[1] == end[1],
        "same_col": start[0] == end[0],
        "diagonal_like": start[0] != end[0] and start[1] != end[1],
        "demand_class": demand_class(endpoint_delta),
        "relative_body_vertices": [list(vertex) for vertex in body_vertices],
        "relative_body_grid_edges": [[list(a), list(b)] for a, b in body_grid_edges],
        "relative_funnel_vertices": [list(vertex) for vertex in funnel_vertices],
        "relative_ordered_body_waypoints": [list(vertex) for vertex in ordered_waypoints],
        "relative_ordered_body_segments": [[list(a), list(b)] for a, b in ordered_segments],
        "relative_skeleton_polyline_points": [list(vertex) for vertex in skeleton_polyline_points],
        "skeleton_direction_sequence": list(record.get("skeleton_direction_sequence", _direction_sequence(skeleton_polyline_points))),
        "skeleton_source": str(record.get("skeleton_source", "actual_derived")),
        "body_entry_relative": list(entry),
        "body_exit_relative": list(exit_vertex),
        "outer_lane_used": bool(record.get("outer_lane_used", False)),
        "skeleton_shape_type": shape_type,
        "original_route_family": _original_route_family(record),
        "source_count": 1,
    }
    template["canonical_key"] = canonical_template_key(template)
    template["template_id"] = "actual_tpl_" + sha1(template["canonical_key"].encode("utf-8")).hexdigest()[:12]
    template["skeleton_template_id"] = template["template_id"]
    return template


def canonicalize_template(template: Mapping[str, Any]) -> dict[str, Any]:
    variants = d4_template_variants(template)
    canonical = min(variants, key=lambda item: _canonical_payload(item))
    result = dict(canonical)
    result["canonical_key"] = canonical_template_key(canonical)
    result["template_id"] = "actual_tpl_" + sha1(result["canonical_key"].encode("utf-8")).hexdigest()[:12]
    result["skeleton_template_id"] = result["template_id"]
    result["source_edge"] = list(template.get("source_edge", result.get("source_edge", [0, 0])))
    result["source_endpoint_coords"] = template.get("source_endpoint_coords", [])
    result["original_route_family"] = template.get("original_route_family", "")
    result["source_count"] = int(template.get("source_count", 1) or 1)
    return result


def canonical_template_key(template: Mapping[str, Any]) -> str:
    payloads = [_canonical_payload(variant) for variant in d4_template_variants(template)]
    return min(payloads)


def d4_template_variants(template: Mapping[str, Any]) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = []
    for name, transform in D4_TRANSFORMS.items():
        delta = transform(_point(template.get("endpoint_delta", (0, 0))))
        vertices = sorted(transform(_point(vertex)) for vertex in template.get("relative_body_vertices", []))
        edges = sorted(_normalize_grid_edge((transform(_point(edge[0])), transform(_point(edge[1])))) for edge in template.get("relative_body_grid_edges", []))
        funnels = sorted(transform(_point(vertex)) for vertex in template.get("relative_funnel_vertices", []))
        ordered_waypoints = [transform(_point(vertex)) for vertex in template.get("relative_ordered_body_waypoints", [])]
        ordered_segments = [
            _normalize_grid_edge((transform(_point(segment[0])), transform(_point(segment[1]))))
            for segment in template.get("relative_ordered_body_segments", [])
        ]
        skeleton_points = [transform(_point(vertex)) for vertex in template.get("relative_skeleton_polyline_points", [])]
        entry = transform(_point(template.get("body_entry_relative", (0, 0))))
        exit_vertex = transform(_point(template.get("body_exit_relative", (0, 0))))
        variants.append(
            {
                **dict(template),
                "transform": name,
                "endpoint_delta": list(delta),
                "edge_length": abs(delta[0]) + abs(delta[1]),
                "same_row": delta[1] == 0,
                "same_col": delta[0] == 0,
                "diagonal_like": delta[0] != 0 and delta[1] != 0,
                "demand_class": demand_class(delta),
                "relative_body_vertices": [list(vertex) for vertex in vertices],
                "relative_body_grid_edges": [[list(a), list(b)] for a, b in edges],
                "relative_funnel_vertices": [list(vertex) for vertex in funnels],
                "relative_ordered_body_waypoints": [list(vertex) for vertex in ordered_waypoints],
                "relative_ordered_body_segments": [[list(a), list(b)] for a, b in ordered_segments],
                "relative_skeleton_polyline_points": [list(vertex) for vertex in skeleton_points],
                "skeleton_direction_sequence": list(_direction_sequence(skeleton_points)),
                "body_entry_relative": list(entry),
                "body_exit_relative": list(exit_vertex),
            }
        )
    return variants


def demand_class(endpoint_delta: Coordinate) -> str:
    dx, dy = int(endpoint_delta[0]), int(endpoint_delta[1])
    length = abs(dx) + abs(dy)
    if dy == 0:
        topology = "same_row"
    elif dx == 0:
        topology = "same_col"
    else:
        topology = "diagonal_like"
    return f"length_{length}_{topology}"


def skeleton_shape_type(relative_body_grid_edges: Sequence[GridEdge], outer_lane_used: bool) -> str:
    if outer_lane_used:
        return "outer_lane"
    horizontal = sum(1 for a, b in relative_body_grid_edges if a[1] == b[1])
    vertical = sum(1 for a, b in relative_body_grid_edges if a[0] == b[0])
    if horizontal and not vertical:
        return "horizontal_channel"
    if vertical and not horizontal:
        return "vertical_channel"
    if horizontal and vertical:
        return "mixed_dogleg"
    return "empty"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract actual-route-derived macro body skeleton templates.")
    parser.add_argument("--actual-skeletons-file", type=Path, default=DEFAULT_ACTUAL_SKELETONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return write_templates_from_actual_skeletons(
        parsed.actual_skeletons_file,
        None,
        parsed.output_dir / "template_summary.json",
    )


def _canonical_payload(template: Mapping[str, Any]) -> str:
    payload = {
        "demand_class": template.get("demand_class"),
        "endpoint_delta": template.get("endpoint_delta"),
        "relative_body_vertices": sorted(template.get("relative_body_vertices", [])),
        "relative_body_grid_edges": sorted(template.get("relative_body_grid_edges", [])),
        "relative_ordered_body_waypoints": template.get("relative_ordered_body_waypoints", []),
        "relative_skeleton_polyline_points": template.get("relative_skeleton_polyline_points", []),
        "skeleton_shape_type": template.get("skeleton_shape_type"),
        "outer_lane_used": bool(template.get("outer_lane_used", False)),
    }
    return json.dumps(payload, sort_keys=True)


def _relative_vertices(vertices: Sequence[Sequence[int]], origin: Coordinate) -> list[Coordinate]:
    return [_sub(_point(vertex), origin) for vertex in vertices]


def _relative_edges(edges: Sequence[Sequence[Sequence[int]]], origin: Coordinate) -> list[GridEdge]:
    return [_normalize_grid_edge((_sub(_point(edge[0]), origin), _sub(_point(edge[1]), origin))) for edge in edges]


def _original_route_family(record: Mapping[str, Any]) -> str:
    hints = record.get("compatible_route_family_hints", [])
    if hints:
        return str(hints[0])
    return str(record.get("skeleton_family", ""))


def _normalize_edge(edge: Sequence[int]) -> tuple[int, int]:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _normalize_grid_edge(edge: Sequence[Sequence[int]]) -> GridEdge:
    a, b = _point(edge[0]), _point(edge[1])
    return (a, b) if a <= b else (b, a)


def _coord(node: int) -> Coordinate:
    return _point(GRID_COORDS[int(node)])


def _point(point: Any) -> Coordinate:
    return (int(point[0]), int(point[1]))


def _sub(point: Coordinate, origin: Coordinate) -> Coordinate:
    return (int(point[0] - origin[0]), int(point[1] - origin[1]))


def _direction_sequence(points: Sequence[Coordinate]) -> list[str]:
    result: list[str] = []
    for a, b in zip(points, points[1:]):
        if a == b:
            continue
        if a[0] == b[0]:
            direction = "N" if b[1] > a[1] else "S"
        elif a[1] == b[1]:
            direction = "E" if b[0] > a[0] else "W"
        else:
            direction = "?"
        if not result or result[-1] != direction:
            result.append(direction)
    return result


if __name__ == "__main__":
    main()
