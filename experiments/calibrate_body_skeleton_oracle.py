from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from hashlib import sha1
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import calibrate_known_good_layers as known_good  # noqa: E402
from experiments import extract_actual_derived_skeleton_templates as template_extractor  # noqa: E402
from k16_router import body_skeleton_assignment as bsa  # noqa: E402
from k16_router.cpsat_router import solve_layer_with_escalation  # noqa: E402
from k16_router.geometry import path_length, polyline_to_grid_edges, polyline_to_grid_vertices  # noqa: E402
from k16_router.layer_benchmarks import verify_4k4_plus_6_structure  # noqa: E402
from k16_router.planarity import check_layer_planarity  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402
from k16_router.route_generation import CandidateRouteConfig  # noqa: E402

Coordinate = tuple[int, int]
Edge = tuple[int, int]
GridEdge = tuple[Coordinate, Coordinate]

DEFAULT_KNOWN_LEGAL_FILES = [
    ROOT / "outputs" / "legal_layer_pool" / "calibration" / "known_good_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_c64_smoke" / "legal_layers.jsonl",
    ROOT / "outputs" / "overnight" / "gated_degree_preserving_smoke_20260706_140119" / "gate3_long_pool" / "legal_layers.jsonl",
]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_calibration"
DEFAULT_TEMPLATE_FILE = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_templates" / "actual_derived_templates.jsonl"
DEFAULT_TEMPLATE_SUMMARY = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_templates" / "template_summary.json"


def build_oracle_calibration_config() -> CandidateRouteConfig:
    base = known_good.build_calibration_config()
    return CandidateRouteConfig(
        **{
            **base.__dict__,
            "config_name": "Stage 6D.1A body skeleton oracle calibration",
            "time_limit_seconds": 15,
            "run_optimization_after_feasible": False,
        }
    )


def run_calibration(
    *,
    known_legal_files: Sequence[str | Path] = DEFAULT_KNOWN_LEGAL_FILES,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    max_layers: int | None = None,
    max_skeletons_per_edge: int = 20,
    config: CandidateRouteConfig | None = None,
    use_actual_derived_palette: bool = False,
    actual_derived_template_file: str | Path = DEFAULT_TEMPLATE_FILE,
    previous_summary_file: str | Path | None = DEFAULT_OUTPUT_DIR / "summary.json",
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    summary_path = output_path / "summary.json"
    actual_path = output_path / "actual_skeletons.jsonl"
    recall_path = output_path / "generated_palette_recall.jsonl"
    inconsistent_path = output_path / "inconsistent_layers.jsonl"
    for path in [summary_path, actual_path, recall_path, inconsistent_path]:
        if path.exists():
            path.unlink()
        path.write_text("", encoding="utf-8")

    cfg = config or build_oracle_calibration_config()
    actual_derived_templates: list[Mapping[str, Any]] = []
    if use_actual_derived_palette:
        template_file = Path(actual_derived_template_file)
        if not template_file.exists():
            template_extractor.write_templates_from_actual_skeletons(
                DEFAULT_OUTPUT_DIR / "actual_skeletons.jsonl",
                template_file,
                DEFAULT_TEMPLATE_SUMMARY,
            )
        actual_derived_templates = bsa.load_actual_derived_skeleton_templates(template_file)
    layer_records: list[dict[str, Any]] = []
    actual_assignment_results: list[dict[str, Any]] = []
    palette_assignment_results: list[dict[str, Any]] = []
    recall_records: list[dict[str, Any]] = []
    inconsistent_layers: list[dict[str, Any]] = []

    layers = load_known_legal_layers(known_legal_files)
    if max_layers is not None:
        layers = layers[: max(0, int(max_layers))]

    with actual_path.open("a", encoding="utf-8") as actual_file, recall_path.open("a", encoding="utf-8") as recall_file, inconsistent_path.open("a", encoding="utf-8") as inconsistent_file:
        for layer_index, layer in enumerate(layers):
            evaluated = evaluate_known_legal_layer(
                layer,
                layer_index=layer_index,
                config=cfg,
                max_skeletons_per_edge=max_skeletons_per_edge,
                actual_derived_templates=actual_derived_templates,
            )
            layer_records.append(evaluated["layer_record"])
            actual_assignment_results.append(evaluated["actual_assignment"])
            palette_assignment_results.append(evaluated["generated_palette_assignment"])
            recall_records.extend(evaluated["recall_records"])
            inconsistent_layers.extend(evaluated["inconsistent_layers"])
            for skeleton_record in evaluated["actual_skeleton_records"]:
                actual_file.write(json.dumps(skeleton_record, sort_keys=True) + "\n")
            for recall_record in evaluated["recall_records"]:
                recall_file.write(json.dumps(recall_record, sort_keys=True) + "\n")
            for inconsistent in evaluated["inconsistent_layers"]:
                inconsistent_file.write(json.dumps(inconsistent, sort_keys=True) + "\n")
            actual_file.flush()
            recall_file.flush()
            inconsistent_file.flush()

    summary = build_calibration_summary(
        output_dir=str(output_path),
        layer_records=layer_records,
        actual_assignment_results=actual_assignment_results,
        palette_assignment_results=palette_assignment_results,
        recall_records=recall_records,
        inconsistent_layers=inconsistent_layers,
        used_actual_derived_palette=use_actual_derived_palette,
        previous_summary=_load_summary(previous_summary_file),
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def evaluate_known_legal_layer(
    layer: Mapping[str, Any],
    *,
    layer_index: int,
    config: CandidateRouteConfig,
    max_skeletons_per_edge: int,
    actual_derived_templates: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    edge_list = [_normalize_edge(edge) for edge in layer.get("edge_list", layer.get("edges", []))]
    groups = [list(map(int, group)) for group in layer.get("groups", [])]
    inter_edges = [_normalize_edge(edge) for edge in layer.get("inter_edges", [])]
    edge_hash = edge_set_hash(edge_list)
    structure = verify_4k4_plus_6_structure(edge_list, groups, inter_edges) if groups and inter_edges else {"valid": False, "checks": {}}
    planarity = check_layer_planarity(edge_list, nodes=range(len(GRID_COORDS))) if len(edge_list) == 30 else {"is_planar": False, "reason": "layer does not contain 30 edges"}
    layer_record: dict[str, Any] = {
        "calibration_layer_id": layer_index,
        "source_file": layer.get("_source_file"),
        "source_line": layer.get("_source_line"),
        "source_layer_id": layer.get("layer_id"),
        "edge_set_hash": edge_hash,
        "edge_count": len(edge_list),
        "structure_valid": bool(structure.get("valid")),
        "planarity": planarity,
        "strict_verify_pass": False,
        "cpsat_status": "SKIPPED_PRECHECK",
        "selected_route_count": 0,
        "solve_time": 0.0,
    }
    inconsistent_layers: list[dict[str, Any]] = []
    if len(edge_list) != 30 or not structure.get("valid") or not planarity.get("is_planar"):
        inconsistent_layers.append(
            _inconsistent_record(layer_record, "precheck_failed", {"structure": structure, "planarity": planarity})
        )
        return _empty_evaluation(layer_record, inconsistent_layers)

    saved_solution = layer.get("_saved_solution") if isinstance(layer.get("_saved_solution"), Mapping) else None
    if saved_solution and saved_solution.get("verify_report", {}).get("is_legal") and saved_solution.get("selected_routes"):
        result = saved_solution
        solve_time = 0.0
        selected_routes = _saved_selected_routes_to_options(saved_solution.get("selected_routes", []))
        strict_verify_pass = True
        result_status = str(saved_solution.get("status", saved_solution.get("cpsat_status", "SAVED_STRICT_LEGAL")))
        selected_route_count = int(saved_solution.get("selected_route_count", len(selected_routes)))
    else:
        started = perf_counter()
        result = solve_layer_with_escalation(edge_list, GRID_COORDS, [config])
        solve_time = perf_counter() - started
        selected_routes = list(result.get("selected_route_options", []))
        strict_verify_pass = bool(result.get("verify_report", {}).get("is_legal"))
        result_status = str(result.get("status"))
        selected_route_count = int(result.get("selected_route_count", 0))
    layer_record.update(
        {
            "cpsat_status": result_status,
            "strict_verify_pass": strict_verify_pass,
            "selected_route_count": selected_route_count,
            "solve_time": solve_time,
            "used_saved_solution": bool(saved_solution),
        }
    )
    if not strict_verify_pass:
        inconsistent_layers.append(
            _inconsistent_record(
                layer_record,
                "strict_reroute_failed",
                {
                    "failure_type": _failure_type_for_result(result),
                    "verify_report": result.get("verify_report", {}),
                },
            )
        )
        return _empty_evaluation(layer_record, inconsistent_layers)

    actual_skeletons = [
        extract_actual_body_skeleton(_normalize_edge(selected["edge"]), selected["route_option"], GRID_COORDS)
        for selected in selected_routes
    ]
    actual_assignment = assign_actual_skeletons(edge_list, actual_skeletons)
    if actual_assignment.get("macro_status") not in {"OPTIMAL", "FEASIBLE"}:
        inconsistent_layers.append(
            _inconsistent_record(
                layer_record,
                "actual_skeleton_assignment_infeasible",
                {
                    "macro_status": actual_assignment.get("macro_status"),
                    "unassigned_edges": actual_assignment.get("unassigned_edges", []),
                    "top_blocking_body_vertices": actual_assignment.get("top_blocking_body_vertices", []),
                    "top_blocking_funnel_vertices": actual_assignment.get("top_blocking_funnel_vertices", []),
                },
            )
        )

    generated_palette = bsa.generate_body_skeletons_for_layer(
        edge_list,
        GRID_COORDS,
        max_skeletons_per_edge=max_skeletons_per_edge,
        actual_derived_templates=actual_derived_templates,
        config=bsa.BodySkeletonAssignmentConfig(
            enable_actual_derived_skeleton_palette=bool(actual_derived_templates),
            max_actual_derived_skeletons_per_edge=max(200, max_skeletons_per_edge),
            use_cpsat_fallback=bool(actual_derived_templates),
            cpsat_time_limit_seconds=5.0,
        ),
    )
    generated_assignment = bsa.assign_body_skeletons_for_layer(
        edge_list,
        generated_palette,
        _assignment_config(use_cpsat_fallback=bool(actual_derived_templates)),
    )
    recall_records = []
    actual_by_edge = {skeleton.edge: skeleton for skeleton in actual_skeletons}
    for edge in edge_list:
        recall_records.append(
            {
                "calibration_layer_id": layer_index,
                "edge": _edge_to_json(edge),
                "edge_set_hash": edge_hash,
                **compute_generated_palette_recall(edge, actual_by_edge[edge], generated_palette.get(edge, [])),
            }
        )

    return {
        "layer_record": layer_record,
        "actual_assignment": {"calibration_layer_id": layer_index, **actual_assignment},
        "generated_palette_assignment": {"calibration_layer_id": layer_index, **generated_assignment},
        "actual_skeleton_records": [
            {
                "calibration_layer_id": layer_index,
                "edge_set_hash": edge_hash,
                **skeleton.to_json(),
            }
            for skeleton in actual_skeletons
        ],
        "recall_records": recall_records,
        "inconsistent_layers": inconsistent_layers,
    }


def extract_actual_body_skeleton(
    edge: Sequence[int],
    route_option: Any,
    coords: Sequence[Coordinate] = GRID_COORDS,
) -> bsa.MacroBodySkeleton:
    normalized_edge = _normalize_edge(edge)
    fixed_endpoints = {_coord(coords, normalized_edge[0]), _coord(coords, normalized_edge[1])}
    full_route_points = tuple(_point(point) for point in getattr(route_option, "polyline", ()) or ())
    resource_polyline = tuple(_point(point) for point in getattr(route_option, "resource_polyline", full_route_points))
    if not full_route_points:
        full_route_points = resource_polyline
    grid_vertices = set(getattr(route_option, "grid_vertices", set()) or polyline_to_grid_vertices(resource_polyline, track_step=1))
    terminal_stub_vertices = {_point(vertex) for vertex in getattr(route_option, "terminal_stub_vertices", set())}
    terminal_adjacent_vertices = {_point(vertex) for vertex in getattr(route_option, "terminal_adjacent_vertices", set())}
    terminal_vertices = terminal_stub_vertices | terminal_adjacent_vertices
    body_vertices = set(getattr(route_option, "body_vertices", set()) or (grid_vertices - terminal_vertices))
    body_vertices = {
        _point(vertex)
        for vertex in body_vertices
        if _point(vertex) not in fixed_endpoints and _terminal_local_distance(_point(vertex), fixed_endpoints) > 1
    }
    if getattr(route_option, "body_grid_edges", None):
        body_grid_edges = {_grid_edge(edge) for edge in getattr(route_option, "body_grid_edges")}
    else:
        body_grid_edges = {
            _grid_edge(grid_edge)
            for grid_edge in polyline_to_grid_edges(resource_polyline, track_step=1)
            if _point(grid_edge[0]) in body_vertices and _point(grid_edge[1]) in body_vertices
        }
    ordered_body_vertices = [_point(vertex) for vertex in _ordered_polyline_vertices(resource_polyline, track_step=1) if _point(vertex) in body_vertices]
    skeleton_polyline_points = tuple(_simplify_ordered_points(ordered_body_vertices))
    # The ordered path is authoritative.  Coarse route-family metadata may use
    # the same central bend for both values on U-shaped outer routes.
    entry = _point(ordered_body_vertices[0] if ordered_body_vertices else getattr(route_option, "body_entry_vertex", None) or resource_polyline[0])
    exit_vertex = _point(ordered_body_vertices[-1] if ordered_body_vertices else getattr(route_option, "body_exit_vertex", None) or resource_polyline[-1])
    funnel_vertices = frozenset(ordered_body_vertices[:2] + ordered_body_vertices[-2:])
    family = str(getattr(route_option, "body_skeleton_family", "") or getattr(route_option, "route_family", "ACTUAL_SELECTED_ROUTE"))
    skeleton_id = _actual_skeleton_id(normalized_edge, family, sorted(body_vertices), sorted(body_grid_edges))
    full_route_grid_edges = frozenset(_grid_edge(grid_edge) for grid_edge in polyline_to_grid_edges(resource_polyline, track_step=1)) if resource_polyline else frozenset()
    full_route_grid_vertices = frozenset(_point(vertex) for vertex in polyline_to_grid_vertices(resource_polyline, track_step=1)) if resource_polyline else frozenset()
    full_route_segments = tuple(_grid_edge((a, b)) for a, b in zip(full_route_points, full_route_points[1:]))
    terminal_prefix_points, terminal_suffix_points = _terminal_prefix_suffix_points(full_route_points, entry, exit_vertex)
    return bsa.MacroBodySkeleton(
        skeleton_id=skeleton_id,
        edge=normalized_edge,
        skeleton_family=f"ACTUAL_{family}",
        body_entry_vertex=entry,
        body_exit_vertex=exit_vertex,
        body_vertices=frozenset(body_vertices),
        body_grid_edges=frozenset(body_grid_edges),
        funnel_vertices=funnel_vertices,
        body_entry_corridor_id=f"actual_entry_{entry}",
        body_channel_lane_id=_actual_lane_id(resource_polyline, ordered_body_vertices),
        outer_lane_used=bool(getattr(route_option, "outer_lane_used", False)),
        estimated_length=int(getattr(route_option, "length", 0) or (path_length(resource_polyline) if resource_polyline else 0)),
        estimated_bend_count=int(getattr(route_option, "bend_count", 0) or 0),
        estimated_pressure_score=len(body_vertices) + len(funnel_vertices),
        compatible_route_family_hints=(str(getattr(route_option, "route_family", "ACTUAL_SELECTED_ROUTE")),),
        ordered_body_waypoints=tuple(ordered_body_vertices),
        ordered_body_segments=tuple(_grid_edge((a, b)) for a, b in zip(ordered_body_vertices, ordered_body_vertices[1:])),
        skeleton_polyline_points=skeleton_polyline_points,
        skeleton_direction_sequence=tuple(_direction_sequence(skeleton_polyline_points)),
        skeleton_source="actual_derived",
        full_route_points_ordered=full_route_points,
        full_route_segments_ordered=full_route_segments,
        terminal_prefix_points=tuple(terminal_prefix_points),
        terminal_suffix_points=tuple(terminal_suffix_points),
        full_route_grid_edges=full_route_grid_edges,
        full_route_grid_vertices=full_route_grid_vertices,
        terminal_stub_vertices=frozenset(terminal_stub_vertices),
        terminal_adjacent_vertices=frozenset(terminal_adjacent_vertices),
        edge_orientation="forward",
        source_edge=normalized_edge,
        normalized_edge=normalized_edge,
    )


def assign_actual_skeletons(layer_edges: Sequence[Sequence[int]], actual_skeletons: Sequence[bsa.MacroBodySkeleton]) -> dict[str, Any]:
    skeletons_by_edge = {_normalize_edge(skeleton.edge): [skeleton] for skeleton in actual_skeletons}
    return bsa.assign_body_skeletons_for_layer([_normalize_edge(edge) for edge in layer_edges], skeletons_by_edge, _assignment_config())


def compute_generated_palette_recall(
    edge: Sequence[int],
    actual: bsa.MacroBodySkeleton,
    generated_skeletons: Sequence[bsa.MacroBodySkeleton],
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for skeleton in generated_skeletons:
        body_vertex_jaccard = _jaccard(actual.body_vertices, skeleton.body_vertices)
        body_grid_edge_jaccard = _jaccard(actual.body_grid_edges, skeleton.body_grid_edges)
        funnel_vertex_jaccard = _jaccard(actual.funnel_vertices, skeleton.funnel_vertices)
        entry_match = actual.body_entry_vertex == skeleton.body_entry_vertex
        exit_match = actual.body_exit_vertex == skeleton.body_exit_vertex
        score = (
            0.45 * body_vertex_jaccard
            + 0.25 * body_grid_edge_jaccard
            + 0.15 * funnel_vertex_jaccard
            + (0.075 if entry_match else 0.0)
            + (0.075 if exit_match else 0.0)
        )
        candidate = {
            "best_generated_skeleton_id": skeleton.skeleton_id,
            "best_generated_skeleton_family": skeleton.skeleton_family,
            "best_body_vertex_jaccard": body_vertex_jaccard,
            "best_body_grid_edge_jaccard": body_grid_edge_jaccard,
            "best_funnel_vertex_jaccard": funnel_vertex_jaccard,
            "body_entry_match": entry_match,
            "body_exit_match": exit_match,
            "best_overall_recall": score,
        }
        if best is None or candidate["best_overall_recall"] > best["best_overall_recall"]:
            best = candidate
    if best is None:
        best = {
            "best_generated_skeleton_id": None,
            "best_generated_skeleton_family": None,
            "best_body_vertex_jaccard": 0.0,
            "best_body_grid_edge_jaccard": 0.0,
            "best_funnel_vertex_jaccard": 0.0,
            "body_entry_match": False,
            "body_exit_match": False,
            "best_overall_recall": 0.0,
        }
    return {
        "edge": _edge_to_json(edge),
        "generated_skeleton_count": len(generated_skeletons),
        **best,
        "has_similar_generated_skeleton": best["best_overall_recall"] >= 0.5,
    }


def build_calibration_summary(
    *,
    output_dir: str,
    layer_records: Sequence[Mapping[str, Any]],
    actual_assignment_results: Sequence[Mapping[str, Any]],
    palette_assignment_results: Sequence[Mapping[str, Any]],
    recall_records: Sequence[Mapping[str, Any]],
    inconsistent_layers: Sequence[Mapping[str, Any]],
    used_actual_derived_palette: bool = False,
    previous_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    actual_feasible = sum(1 for result in actual_assignment_results if result.get("macro_status") in {"OPTIMAL", "FEASIBLE"})
    actual_infeasible = sum(1 for result in actual_assignment_results if result.get("macro_status") == "INFEASIBLE")
    palette_feasible = sum(1 for result in palette_assignment_results if result.get("macro_status") in {"OPTIMAL", "FEASIBLE"})
    palette_infeasible = sum(1 for result in palette_assignment_results if result.get("macro_status") == "INFEASIBLE")
    average_recall = sum(float(record.get("best_overall_recall", 0.0)) for record in recall_records) / len(recall_records) if recall_records else 0.0
    no_similar_count = sum(1 for record in recall_records if not record.get("has_similar_generated_skeleton"))
    macro_consistent = actual_infeasible == 0 and all(record.get("strict_verify_pass") for record in layer_records)
    palette_sufficient = macro_consistent and palette_infeasible == 0 and no_similar_count == 0
    if actual_infeasible > 0:
        conclusion = "MACRO_ORACLE_INCONSISTENT_WITH_STRICT_LEGAL_ROUTES"
        action = "Fix macro body resource extraction before trusting macro scan filters."
    elif palette_infeasible > 0:
        conclusion = "SKELETON_PALETTE_INSUFFICIENT"
        action = "Expand generated skeleton palette using actual-route-derived body patterns."
    else:
        conclusion = "MACRO_ORACLE_CALIBRATED"
        action = "Trust macro scan on this family and proceed with bounded structural routing filters."
    previous = dict(previous_summary or {})
    summary = {
        "output_dir": output_dir,
        "used_actual_derived_palette": bool(used_actual_derived_palette),
        "known_legal_layer_count": len(layer_records),
        "strict_verify_pass_count": sum(1 for record in layer_records if record.get("strict_verify_pass")),
        "actual_skeleton_assignment_feasible_count": actual_feasible,
        "actual_skeleton_assignment_infeasible_count": actual_infeasible,
        "generated_palette_macro_feasible_count": palette_feasible,
        "generated_palette_macro_infeasible_count": palette_infeasible,
        "average_skeleton_recall": average_recall,
        "edges_with_no_similar_generated_skeleton_count": no_similar_count,
        "macro_oracle_consistency": macro_consistent,
        "skeleton_palette_recall_sufficient": palette_sufficient,
        "main_calibration_conclusion": conclusion,
        "recommended_next_action": action,
        "cpsat_status_counts": dict(sorted(Counter(str(record.get("cpsat_status")) for record in layer_records).items())),
        "inconsistent_layer_count": len(inconsistent_layers),
    }
    if used_actual_derived_palette:
        summary.update(
            {
                "generated_palette_macro_feasible_count_before": int(previous.get("generated_palette_macro_feasible_count", 0) or 0),
                "generated_palette_macro_feasible_count_after": palette_feasible,
                "average_skeleton_recall_before": float(previous.get("average_skeleton_recall", 0.0) or 0.0),
                "average_skeleton_recall_after": average_recall,
                "edges_with_no_similar_generated_skeleton_count_before": int(previous.get("edges_with_no_similar_generated_skeleton_count", 0) or 0),
                "edges_with_no_similar_generated_skeleton_count_after": no_similar_count,
            }
        )
    return summary


def load_known_legal_layers(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path_like in paths:
        path = Path(path_like)
        if not path.exists():
            continue
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("verify_is_legal") is False or record.get("is_legal") is False:
                continue
            edge_hash = edge_set_hash(record.get("edge_list", record.get("edges", [])))
            if edge_hash in seen:
                continue
            seen.add(edge_hash)
            record["_source_file"] = str(path)
            record["_source_line"] = line_number
            saved_solution = _find_saved_solution(record, path)
            if saved_solution is not None:
                record["_saved_solution"] = saved_solution
            records.append(record)
    return records


def _find_saved_solution(record: Mapping[str, Any], source_path: Path) -> dict[str, Any] | None:
    layer_id = record.get("layer_id")
    if layer_id is None:
        return None
    filename = f"layer_{int(layer_id)}.json"
    parent = source_path.parent
    candidates = [
        parent / "legal_layers" / filename,
        parent / "legal_layer_files" / filename,
        parent / "gate1_template_quick" / "legal_layers" / filename,
        parent / "gate0_known_good" / "legal_layers" / filename,
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            solution = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if edge_set_hash(solution.get("edge_list", [])) == edge_set_hash(record.get("edge_list", [])):
            return solution
    return None


def _load_summary(path_like: str | Path | None) -> dict[str, Any]:
    if path_like is None:
        return {}
    path = Path(path_like)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate macro body skeleton oracle against strict legal layers.")
    parser.add_argument("--known-legal-file", dest="known_legal_files", action="append", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-layers", type=int, default=None)
    parser.add_argument("--max-skeletons-per-edge", type=int, default=20)
    parser.add_argument("--use-actual-derived-palette", action="store_true")
    parser.add_argument("--actual-derived-template-file", type=Path, default=DEFAULT_TEMPLATE_FILE)
    parser.add_argument("--previous-summary-file", type=Path, default=DEFAULT_OUTPUT_DIR / "summary.json")
    parsed = parser.parse_args(argv)
    if parsed.known_legal_files is None:
        parsed.known_legal_files = DEFAULT_KNOWN_LEGAL_FILES
    return parsed


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_calibration(
        known_legal_files=parsed.known_legal_files,
        output_dir=parsed.output_dir,
        max_layers=getattr(parsed, "max_layers", None),
        max_skeletons_per_edge=getattr(parsed, "max_skeletons_per_edge", 20),
        use_actual_derived_palette=bool(getattr(parsed, "use_actual_derived_palette", False)),
        actual_derived_template_file=getattr(parsed, "actual_derived_template_file", DEFAULT_TEMPLATE_FILE),
        previous_summary_file=getattr(parsed, "previous_summary_file", DEFAULT_OUTPUT_DIR / "summary.json"),
    )


def _empty_evaluation(layer_record: Mapping[str, Any], inconsistent_layers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "layer_record": dict(layer_record),
        "actual_assignment": {"calibration_layer_id": layer_record.get("calibration_layer_id"), "macro_status": "SKIPPED"},
        "generated_palette_assignment": {"calibration_layer_id": layer_record.get("calibration_layer_id"), "macro_status": "SKIPPED"},
        "actual_skeleton_records": [],
        "recall_records": [],
        "inconsistent_layers": list(inconsistent_layers),
    }


def _saved_selected_routes_to_options(selected_routes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for route in selected_routes:
        edge = _normalize_edge(route.get("edge", (0, 0)))
        polyline = tuple(_point(point) for point in route.get("polyline", []))
        option = SimpleNamespace(
            edge=edge,
            route_family=str(route.get("route_family", "SAVED_SELECTED_ROUTE")),
            start_port_id=str(route.get("start_port", "")),
            end_port_id=str(route.get("end_port", "")),
            resource_polyline=polyline,
            polyline=polyline,
            grid_vertices=set(),
            grid_edges=set(),
            body_vertices=set(),
            body_grid_edges=set(),
            terminal_stub_vertices=set(),
            terminal_adjacent_vertices=set(),
            body_entry_vertex=None,
            body_exit_vertex=None,
            outer_lane_used=False,
            length=int(route.get("length", 0) or (path_length(polyline) if polyline else 0)),
            bend_count=int(route.get("bend_count", 0) or 0),
            body_skeleton_family="",
        )
        converted.append({"edge": edge, "route_index": int(route.get("route_index", 0)), "route_option": option})
    return converted


def _assignment_config(*, use_cpsat_fallback: bool = False) -> bsa.BodySkeletonAssignmentConfig:
    return bsa.BodySkeletonAssignmentConfig(
        max_skeletons_per_edge=1,
        enforce_body_grid_edge_capacity=True,
        enforce_funnel_vertex_capacity=True,
        lane_capacity_hint=3,
        branch_limit=100000,
        use_cpsat_fallback=use_cpsat_fallback,
        cpsat_time_limit_seconds=5.0,
    )


def _actual_lane_id(resource_polyline: Sequence[Coordinate], ordered_body_vertices: Sequence[Coordinate]) -> str:
    if len(ordered_body_vertices) >= 2:
        first, last = ordered_body_vertices[0], ordered_body_vertices[-1]
    elif len(resource_polyline) >= 2:
        first, last = _point(resource_polyline[0]), _point(resource_polyline[-1])
    else:
        return "actual_empty_lane"
    if first[1] == last[1]:
        return f"Y_{first[1]}"
    if first[0] == last[0]:
        return f"X_{first[0]}"
    return f"DIAG_{first}_{last}"


def _simplify_ordered_points(points: Sequence[Coordinate]) -> list[Coordinate]:
    simplified: list[Coordinate] = []
    for point in points:
        if simplified and simplified[-1] == point:
            continue
        simplified.append(point)
    changed = True
    while changed and len(simplified) >= 3:
        changed = False
        compact = [simplified[0]]
        for index in range(1, len(simplified) - 1):
            prev = compact[-1]
            point = simplified[index]
            nxt = simplified[index + 1]
            if (prev[0] == point[0] == nxt[0]) or (prev[1] == point[1] == nxt[1]):
                changed = True
                continue
            compact.append(point)
        compact.append(simplified[-1])
        simplified = compact
    return simplified


def _ordered_polyline_vertices(polyline: Sequence[Coordinate], track_step: int = 1) -> list[Coordinate]:
    ordered: list[Coordinate] = []
    for start, end in zip(polyline, polyline[1:]):
        segment = _segment_points(_point(start), _point(end), track_step)
        if ordered:
            segment = segment[1:]
        ordered.extend(segment)
    return ordered


def _segment_points(start: Coordinate, end: Coordinate, track_step: int) -> list[Coordinate]:
    if start == end:
        return [start]
    length = abs(end[0] - start[0]) + abs(end[1] - start[1])
    if length % track_step != 0:
        raise ValueError("polyline segment length must be a multiple of track_step")
    steps = length // track_step
    if start[0] == end[0]:
        step = track_step if end[1] > start[1] else -track_step
        return [(start[0], start[1] + step * index) for index in range(steps + 1)]
    step = track_step if end[0] > start[0] else -track_step
    return [(start[0] + step * index, start[1]) for index in range(steps + 1)]


def _direction_sequence(points: Sequence[Coordinate]) -> list[str]:
    directions: list[str] = []
    for a, b in zip(points, points[1:]):
        if a == b:
            continue
        if a[0] == b[0]:
            direction = "N" if b[1] > a[1] else "S"
        elif a[1] == b[1]:
            direction = "E" if b[0] > a[0] else "W"
        else:
            direction = "?"
        if not directions or directions[-1] != direction:
            directions.append(direction)
    return directions


def _terminal_prefix_suffix_points(
    full_route_points: Sequence[Coordinate],
    body_entry_vertex: Coordinate,
    body_exit_vertex: Coordinate,
) -> tuple[list[Coordinate], list[Coordinate]]:
    points = [_point(point) for point in full_route_points]
    if not points:
        return [], []
    try:
        entry_index = points.index(_point(body_entry_vertex))
    except ValueError:
        entry_index = 0
    try:
        exit_index = len(points) - 1 - list(reversed(points)).index(_point(body_exit_vertex))
    except ValueError:
        exit_index = len(points) - 1
    if exit_index < entry_index:
        entry_index, exit_index = exit_index, entry_index
    return points[: entry_index + 1], points[exit_index:]


def _inconsistent_record(layer_record: Mapping[str, Any], reason: str, details: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "calibration_layer_id": layer_record.get("calibration_layer_id"),
        "edge_set_hash": layer_record.get("edge_set_hash"),
        "reason": reason,
        "details": dict(details),
    }


def _failure_type_for_result(result: Mapping[str, Any]) -> str | None:
    failure_report = result.get("failure_report")
    if isinstance(failure_report, Mapping) and failure_report.get("failure_type"):
        return str(failure_report["failure_type"])
    if result.get("status") in {"OPTIMAL", "FEASIBLE"} and not result.get("verify_report", {}).get("is_legal"):
        return "VERIFY_ILLEGAL"
    return str(result.get("status", "UNKNOWN_FAILURE"))


def _actual_skeleton_id(edge: Edge, family: str, body_vertices: Sequence[Coordinate], body_grid_edges: Sequence[GridEdge]) -> str:
    payload = json.dumps(
        {
            "edge": _edge_to_json(edge),
            "family": family,
            "body_vertices": [list(vertex) for vertex in body_vertices],
            "body_grid_edges": [[list(a), list(b)] for a, b in body_grid_edges],
        },
        sort_keys=True,
    )
    return f"actual_{edge[0]}_{edge[1]}_{sha1(payload.encode('utf-8')).hexdigest()[:12]}"


def edge_set_hash(edges: Sequence[Sequence[int]]) -> str:
    return "|".join(f"({left},{right})" for left, right in sorted(_normalize_edge(edge) for edge in edges))


def _jaccard(left: set[Any] | frozenset[Any], right: set[Any] | frozenset[Any]) -> float:
    left_set, right_set = set(left), set(right)
    if not left_set and not right_set:
        return 1.0
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 0.0


def _terminal_local_distance(vertex: Coordinate, endpoints: set[Coordinate]) -> int:
    return min(abs(vertex[0] - endpoint[0]) + abs(vertex[1] - endpoint[1]) for endpoint in endpoints)


def _normalize_edge(edge: Sequence[int]) -> Edge:
    left, right = int(edge[0]), int(edge[1])
    return (left, right) if left <= right else (right, left)


def _grid_edge(edge: Sequence[Sequence[int]]) -> GridEdge:
    a, b = _point(edge[0]), _point(edge[1])
    return (a, b) if a <= b else (b, a)


def _coord(coords: Sequence[Coordinate], node: int) -> Coordinate:
    return _point(coords[int(node)])


def _point(point: Any) -> Coordinate:
    if point is None:
        return (0, 0)
    return (int(point[0]), int(point[1]))


def _edge_to_json(edge: Sequence[int]) -> list[int]:
    left, right = _normalize_edge(edge)
    return [left, right]


if __name__ == "__main__":
    main()
