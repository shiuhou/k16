from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_planar_structural_candidates as structural  # noqa: E402
from k16_router import body_skeleton_assignment as bsa  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402

DEFAULT_PLANAR_CANDIDATES = ROOT / "outputs" / "legal_layer_pool" / "structural_coverage" / "planar_structural_candidates.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_scan"
DEFAULT_LEGAL_LAYER_FILES = structural.DEFAULT_LEGAL_LAYER_FILES
DEFAULT_ACTUAL_DERIVED_TEMPLATE_FILE = ROOT / "outputs" / "legal_layer_pool" / "body_skeleton_templates" / "actual_derived_templates.jsonl"


def run_scan(
    *,
    planar_candidates_file: str | Path = DEFAULT_PLANAR_CANDIDATES,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    quick: bool = False,
    max_candidates: int | None = None,
    sample_size: int | None = None,
    route_feasible: bool = False,
    max_skeletons_per_edge: int = 20,
    use_actual_derived_palette: bool = False,
    actual_derived_template_file: str | Path = DEFAULT_ACTUAL_DERIVED_TEMPLATE_FILE,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    trials_path = output_path / "macro_scan_trials.jsonl"
    feasible_path = output_path / "macro_feasible_candidates.jsonl"
    near_path = output_path / "macro_near_feasible_candidates.jsonl"
    infeasible_path = output_path / "macro_infeasible_candidates.jsonl"
    relaxation_path = output_path / "macro_relaxation_trials.jsonl"
    for path in (trials_path, feasible_path, near_path, infeasible_path, relaxation_path):
        path.write_text("", encoding="utf-8")

    candidates = read_jsonl(planar_candidates_file)
    scan_limit = max_candidates if max_candidates is not None else (100 if quick else len(candidates))
    if sample_size is not None:
        scan_limit = min(scan_limit, sample_size)
    selected_candidates = candidates[:scan_limit]
    current_legal_edges = set(structural.edge_counts(structural.load_legal_pool(DEFAULT_LEGAL_LAYER_FILES)))
    actual_derived_templates = (
        bsa.load_actual_derived_skeleton_templates(actual_derived_template_file)
        if use_actual_derived_palette
        else []
    )
    trials: list[dict[str, Any]] = []
    relaxation_records: list[dict[str, Any]] = []

    with (
        trials_path.open("a", encoding="utf-8") as trials_file,
        feasible_path.open("a", encoding="utf-8") as feasible_file,
        near_path.open("a", encoding="utf-8") as near_file,
        infeasible_path.open("a", encoding="utf-8") as infeasible_file,
        relaxation_path.open("a", encoding="utf-8") as relaxation_file,
    ):
        for candidate in selected_candidates:
            record = run_macro_scan_for_candidate(
                candidate,
                max_skeletons_per_edge=max_skeletons_per_edge,
                actual_derived_templates=actual_derived_templates,
            )
            trials.append(record)
            _append_jsonl_handle(trials_file, record)
            classification = classify_macro_result(record)
            if classification == "macro_feasible":
                _append_jsonl_handle(feasible_file, record)
            elif classification == "macro_near_feasible":
                _append_jsonl_handle(near_file, record)
            else:
                _append_jsonl_handle(infeasible_file, record)

            run_relaxation = quick or not use_actual_derived_palette
            if run_relaxation and classification == "macro_infeasible" and len(relaxation_records) < (5 if quick else 20):
                variants = run_macro_relaxation_variants(
                    candidate,
                    max_skeletons_per_edge=max_skeletons_per_edge,
                    actual_derived_templates=actual_derived_templates,
                )
                relaxation_record = {
                    "candidate_id": candidate.get("candidate_id"),
                    "edge_set_hash": record.get("edge_set_hash"),
                    "variants": variants,
                    "diagnosis": classify_relaxation_diagnosis(variants),
                }
                relaxation_records.append(relaxation_record)
                _append_jsonl_handle(relaxation_file, relaxation_record)

    summary = build_scan_summary(
        input_candidate_count=len(candidates),
        trials=trials,
        current_legal_edges=current_legal_edges,
        relaxation_records=relaxation_records,
        used_actual_derived_palette=use_actual_derived_palette,
    )
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    maybe_route_macro_candidates(
        trials,
        output_dir=output_path,
        route_feasible=bool(route_feasible or (quick and (summary["macro_feasible_count"] > 0 or summary["macro_near_feasible_count"] > 0))),
    )
    print(json.dumps(summary, indent=2))
    return summary


def run_macro_scan_for_candidate(
    candidate_record: Mapping[str, Any],
    *,
    max_skeletons_per_edge: int,
    actual_derived_templates: Sequence[Mapping[str, Any]] = (),
    relax_funnel: bool = False,
    relax_body_vertices: bool = False,
    allow_outer_skeletons: bool = False,
) -> dict[str, Any]:
    edge_list = [structural.normalize_edge(edge) for edge in candidate_record.get("edge_list", [])]
    skeleton_budget = int(max_skeletons_per_edge)
    if allow_outer_skeletons:
        skeleton_budget = max(skeleton_budget, 50)
    skeletons_by_edge = bsa.generate_body_skeletons_for_layer(
        edge_list,
        GRID_COORDS,
        max_skeletons_per_edge=skeleton_budget,
        actual_derived_templates=actual_derived_templates,
        config=bsa.BodySkeletonAssignmentConfig(
            enable_actual_derived_skeleton_palette=bool(actual_derived_templates),
            max_actual_derived_skeletons_per_edge=max(50, skeleton_budget),
            use_cpsat_fallback=bool(actual_derived_templates),
            cpsat_time_limit_seconds=0.2,
        ),
    )
    if relax_body_vertices:
        result = _relaxed_assign_without_body_vertex_capacity(edge_list, skeletons_by_edge, relax_funnel=relax_funnel)
    else:
        result = bsa.assign_body_skeletons_for_layer(
            edge_list,
            skeletons_by_edge,
            bsa.BodySkeletonAssignmentConfig(
                max_skeletons_per_edge=skeleton_budget,
                enforce_funnel_vertex_capacity=not relax_funnel,
                use_cpsat_fallback=bool(actual_derived_templates),
                cpsat_time_limit_seconds=0.2,
            ),
        )
    edge_hash = str(candidate_record.get("edge_set_hash") or structural.edge_set_hash(edge_list))
    edge_keys = {structural.edge_key(edge) for edge in edge_list}
    feature = candidate_record.get("feature_summary", {})
    return {
        "candidate_id": candidate_record.get("candidate_id"),
        "edge_set_hash": edge_hash,
        "edge_list": [list(edge) for edge in edge_list],
        "macro_status": result.get("macro_status", "UNKNOWN"),
        "macro_max_assignable_edge_count": int(result.get("macro_max_assignable_edge_count", 0) or 0),
        "unassigned_edges": result.get("unassigned_edges", []),
        "top_blocking_body_vertices": result.get("top_blocking_body_vertices", []),
        "top_blocking_funnel_vertices": result.get("top_blocking_funnel_vertices", []),
        "edge_pairs_with_high_skeleton_conflict_ratio": result.get("edge_pairs_with_high_skeleton_conflict_ratio", []),
        "skeleton_count_by_edge": result.get("skeleton_count_by_edge", {}),
        "edges_with_low_skeleton_diversity": result.get("edges_with_low_skeleton_diversity", []),
        "selected_skeletons": result.get("selected_skeletons", []),
        "macro_objective_score": result.get("macro_objective_score", 0),
        "estimated_body_pressure": int(candidate_record.get("estimated_vertex_pressure", feature.get("estimated_vertex_pressure", 0)) or 0),
        "newly_coverable_edges": sorted(edge_keys),
        "feature_summary": feature,
    }


def _relaxed_assign_without_body_vertex_capacity(
    layer_edges: Sequence[structural.Edge],
    skeletons_by_edge: Mapping[structural.Edge, Sequence[bsa.MacroBodySkeleton]],
    *,
    relax_funnel: bool = False,
) -> dict[str, Any]:
    selected = []
    used_funnels = set()
    for edge in layer_edges:
        chosen = None
        for skeleton in sorted(skeletons_by_edge.get(edge, []), key=lambda item: (item.estimated_pressure_score, item.estimated_length)):
            if not relax_funnel and used_funnels & skeleton.funnel_vertices:
                continue
            chosen = skeleton
            break
        if chosen is None:
            return {
                "macro_status": "INFEASIBLE",
                "selected_skeletons": [item.to_json() for item in selected],
                "macro_max_assignable_edge_count": len(selected),
                "unassigned_edges": [list(edge)],
                "top_blocking_body_vertices": [],
                "top_blocking_funnel_vertices": [],
                "edge_pairs_with_high_skeleton_conflict_ratio": [],
                "skeleton_count_by_edge": {bsa.edge_key(item): len(skeletons_by_edge.get(item, [])) for item in layer_edges},
                "edges_with_low_skeleton_diversity": [],
                "macro_objective_score": sum(item.estimated_pressure_score for item in selected),
            }
        selected.append(chosen)
        used_funnels.update(chosen.funnel_vertices)
    return {
        "macro_status": "OPTIMAL",
        "selected_skeletons": [item.to_json() for item in selected],
        "selected_skeleton_by_edge": {bsa.edge_key(item.edge): item.to_json() for item in selected},
        "macro_max_assignable_edge_count": len(selected),
        "unassigned_edges": [],
        "top_blocking_body_vertices": [],
        "top_blocking_funnel_vertices": [],
        "edge_pairs_with_high_skeleton_conflict_ratio": [],
        "skeleton_count_by_edge": {bsa.edge_key(item): len(skeletons_by_edge.get(item, [])) for item in layer_edges},
        "edges_with_low_skeleton_diversity": [],
        "macro_objective_score": sum(item.estimated_pressure_score for item in selected),
    }


def run_macro_relaxation_variants(
    candidate: Mapping[str, Any],
    *,
    max_skeletons_per_edge: int,
    actual_derived_templates: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    return {
        "strict_macro": run_macro_scan_for_candidate(candidate, max_skeletons_per_edge=max_skeletons_per_edge, actual_derived_templates=actual_derived_templates),
        "relax_funnel_capacity": run_macro_scan_for_candidate(candidate, max_skeletons_per_edge=max_skeletons_per_edge, actual_derived_templates=actual_derived_templates, relax_funnel=True),
        "relax_body_vertex_capacity": run_macro_scan_for_candidate(candidate, max_skeletons_per_edge=max_skeletons_per_edge, actual_derived_templates=actual_derived_templates, relax_body_vertices=True),
        "allow_more_skeletons_per_edge": run_macro_scan_for_candidate(candidate, max_skeletons_per_edge=max(50, max_skeletons_per_edge), actual_derived_templates=actual_derived_templates),
        "allow_outer_skeletons": run_macro_scan_for_candidate(candidate, max_skeletons_per_edge=max_skeletons_per_edge, actual_derived_templates=actual_derived_templates, allow_outer_skeletons=True),
    }


def classify_macro_result(record: Mapping[str, Any]) -> str:
    status = str(record.get("macro_status", "")).upper()
    max_assignable = int(record.get("macro_max_assignable_edge_count", 0) or 0)
    if status in {"OPTIMAL", "FEASIBLE"} and max_assignable >= 30:
        return "macro_feasible"
    if max_assignable >= 28:
        return "macro_near_feasible"
    return "macro_infeasible"


def classify_relaxation_diagnosis(variants: Mapping[str, Mapping[str, Any]]) -> str:
    strict = variants.get("strict_macro", {})
    if classify_macro_result(strict) == "macro_feasible":
        return "SK0: strict_macro_feasible"
    if classify_macro_result(variants.get("relax_body_vertex_capacity", {})) == "macro_feasible":
        return "SK1: true_body_vertex_capacity_conflict"
    if classify_macro_result(variants.get("relax_funnel_capacity", {})) == "macro_feasible":
        return "SK2: funnel_capacity_conflict"
    if classify_macro_result(variants.get("allow_more_skeletons_per_edge", {})) == "macro_feasible":
        return "SK3: skeleton_palette_too_small"
    if classify_macro_result(variants.get("allow_outer_skeletons", {})) == "macro_feasible":
        return "SK4: outer_or_perimeter_skeletons_missing"
    return "SK5: structural_candidate_too_congested"


def build_scan_summary(
    *,
    input_candidate_count: int,
    trials: Sequence[Mapping[str, Any]],
    current_legal_edges: set[str],
    relaxation_records: Sequence[Mapping[str, Any]],
    used_actual_derived_palette: bool = False,
) -> dict[str, Any]:
    classifications = Counter(classify_macro_result(trial) for trial in trials)
    max_values = [int(trial.get("macro_max_assignable_edge_count", 0) or 0) for trial in trials]
    feasible_trials = [trial for trial in trials if classify_macro_result(trial) == "macro_feasible"]
    near_trials = [trial for trial in trials if classify_macro_result(trial) == "macro_near_feasible"]
    feasible_edges = _covered_edges(feasible_trials)
    near_edges = _covered_edges([*feasible_trials, *near_trials])
    blocking_edges = Counter()
    blocking_vertices = Counter()
    low_diversity = Counter()
    for trial in trials:
        for edge in trial.get("unassigned_edges", []):
            blocking_edges[structural.edge_key(structural.normalize_edge(edge))] += 1
        for item in trial.get("top_blocking_body_vertices", []):
            blocking_vertices[str(tuple(item.get("body_vertex", [])))] += int(item.get("candidate_skeleton_usage", 1) or 1)
        for edge in trial.get("edges_with_low_skeleton_diversity", []):
            low_diversity[str(edge)] += 1
    relaxation_histogram = Counter(str(record.get("diagnosis", "")) for record in relaxation_records)
    recommended = _recommend_next_action(classifications, relaxation_histogram)
    return {
        "input_candidate_count": input_candidate_count,
        "used_actual_derived_palette": bool(used_actual_derived_palette),
        "scanned_candidate_count": len(trials),
        "macro_feasible_count": classifications["macro_feasible"],
        "macro_near_feasible_count": classifications["macro_near_feasible"],
        "macro_infeasible_count": classifications["macro_infeasible"],
        "macro_unknown_count": sum(1 for trial in trials if str(trial.get("macro_status", "")).upper() not in {"OPTIMAL", "FEASIBLE", "INFEASIBLE"}),
        "macro_max_assignable_histogram": {str(key): value for key, value in sorted(Counter(max_values).items())},
        "average_macro_max_assignable_edge_count": sum(max_values) / len(max_values) if max_values else 0.0,
        "best_macro_max_assignable_edge_count": max(max_values) if max_values else 0,
        "candidates_with_macro_max_assignable_30": sum(1 for value in max_values if value >= 30),
        "candidates_with_macro_max_assignable_28_plus": sum(1 for value in max_values if value >= 28),
        "candidates_with_macro_max_assignable_25_plus": sum(1 for value in max_values if value >= 25),
        "macro_feasible_edge_coverage_count": len(feasible_edges),
        "macro_near_feasible_edge_coverage_count": len(near_edges),
        "current_legal_edge_count": len(current_legal_edges),
        "potential_new_edges_from_macro_feasible": len(feasible_edges - current_legal_edges),
        "potential_new_edges_from_macro_near_feasible": len(near_edges - current_legal_edges),
        "top_blocking_edges": [{"edge": edge, "count": count} for edge, count in blocking_edges.most_common(20)],
        "top_blocking_body_vertices": [{"body_vertex": vertex, "count": count} for vertex, count in blocking_vertices.most_common(20)],
        "top_edges_with_low_skeleton_diversity": [{"edge": edge, "count": count} for edge, count in low_diversity.most_common(20)],
        "top_candidates_by_macro_score": top_candidates_by_macro_score(trials),
        "top_candidates_by_new_edge_coverage": top_candidates_by_new_edge_coverage(trials, current_legal_edges),
        "best_candidates_by_macro_score": top_candidates_by_macro_score(trials),
        "best_candidates_by_new_edge_coverage": top_candidates_by_new_edge_coverage(trials, current_legal_edges),
        "best_quotient_profiles_by_macro_feasibility": best_quotient_profiles_by_macro_feasibility(trials),
        "relaxation_diagnosis_histogram": dict(sorted(relaxation_histogram.items())),
        "recommended_next_action": recommended,
        "recommendation": (
            "Current structural family exhausted under macro skeleton oracle."
            if classifications["macro_near_feasible"] == 0 and classifications["macro_feasible"] == 0
            else recommended
        ),
    }


def maybe_route_macro_candidates(
    trials: Sequence[Mapping[str, Any]],
    *,
    output_dir: str | Path,
    route_feasible: bool,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    summary_path = output_path / "routed_macro_candidates_summary.json"
    trials_path = output_path / "routed_macro_candidates_trials.jsonl"
    legal_path = output_path / "legal_layers.jsonl"
    failed_path = output_path / "failed_layers.jsonl"
    for path in (trials_path, legal_path, failed_path):
        path.write_text("", encoding="utf-8")
    route_candidates = [
        trial for trial in trials if classify_macro_result(trial) in {"macro_feasible", "macro_near_feasible"}
    ]
    if not route_feasible or not route_candidates:
        summary = {
            "routed_candidate_count": 0,
            "legal_layer_count": 0,
            "unique_legal_edge_count_before": 40,
            "unique_legal_edge_count_after": 40,
            "newly_covered_edge_count_total": 0,
            "failure_type_histogram": {},
            "grid_vertices_only_infeasible_count": 0,
            "body_grid_edges_only_infeasible_count": 0,
            "macro_feasible_but_detailed_infeasible_count": 0,
            "macro_near_feasible_routed_count": 0,
            "recommended_next_action": "Skip detailed routing because no macro-feasible/near-feasible candidates were selected." if not route_candidates else "Detailed routing disabled for macro scan.",
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    selected = route_candidates[:40]
    # Reuse the strict structural router on only the selected macro-screened candidates.
    temp_candidates = output_path / "_routed_candidates_input.jsonl"
    temp_candidates.write_text("".join(json.dumps(trial, sort_keys=True) + "\n" for trial in selected), encoding="utf-8")
    routed_dir = output_path / "_routed_macro_candidates"
    routed_summary = structural.run_targeted_structural_routing(
        planar_candidates_file=temp_candidates,
        legal_layer_files=DEFAULT_LEGAL_LAYER_FILES,
        output_dir=routed_dir,
        sample_size=len(selected),
        config_name="quick",
        pin_access_upgrade=True,
        terminal_stub_pattern_upgrade=True,
        body_entry_dispersion=True,
        body_channel_dispersion=True,
        coordinated_body_channel=True,
        body_skeleton_assignment=True,
        max_routes_per_edge=16,
        time_limit_per_layer=2.0,
    )
    for src, dst in [
        (routed_dir / "routing_trials.jsonl", trials_path),
        (routed_dir / "legal_layers.jsonl", legal_path),
        (routed_dir / "failed_layers.jsonl", failed_path),
    ]:
        if src.exists():
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    summary = {
        "routed_candidate_count": int(routed_summary.get("tested_layer_count", 0) or 0),
        "legal_layer_count": int(routed_summary.get("legal_layer_count", 0) or 0),
        "unique_legal_edge_count_before": int(routed_summary.get("unique_legal_edge_count_before", 40) or 40),
        "unique_legal_edge_count_after": int(routed_summary.get("unique_legal_edge_count_after", 40) or 40),
        "newly_covered_edge_count_total": int(routed_summary.get("newly_covered_edge_count_total", 0) or 0),
        "failure_type_histogram": routed_summary.get("failure_type_histogram", {}),
        "grid_vertices_only_infeasible_count": int(routed_summary.get("grid_vertices_only_infeasible_count", 0) or 0),
        "body_grid_edges_only_infeasible_count": int(routed_summary.get("body_grid_edges_only_infeasible_count", 0) or 0),
        "macro_feasible_but_detailed_infeasible_count": sum(1 for trial in selected if classify_macro_result(trial) == "macro_feasible"),
        "macro_near_feasible_routed_count": sum(1 for trial in selected if classify_macro_result(trial) == "macro_near_feasible"),
        "recommended_next_action": "Inspect macro-feasible detailed failures; scale only if coverage improved.",
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _covered_edges(trials: Sequence[Mapping[str, Any]]) -> set[str]:
    return {
        structural.edge_key(structural.normalize_edge(edge))
        for trial in trials
        for edge in trial.get("edge_list", [])
    }


def top_candidates_by_macro_score(trials: Sequence[Mapping[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    ordered = sorted(
        trials,
        key=lambda trial: (
            -int(trial.get("macro_max_assignable_edge_count", 0) or 0),
            int(trial.get("macro_objective_score", 0) or 0),
            int(trial.get("estimated_body_pressure", 0) or 0),
            str(trial.get("edge_set_hash", "")),
        ),
    )
    return [
        {
            "candidate_id": trial.get("candidate_id"),
            "edge_set_hash": trial.get("edge_set_hash"),
            "macro_status": trial.get("macro_status"),
            "macro_max_assignable_edge_count": trial.get("macro_max_assignable_edge_count"),
            "macro_objective_score": trial.get("macro_objective_score"),
            "estimated_body_pressure": trial.get("estimated_body_pressure"),
        }
        for trial in ordered[:limit]
    ]


def top_candidates_by_new_edge_coverage(
    trials: Sequence[Mapping[str, Any]],
    current_legal_edges: set[str],
    limit: int = 10,
) -> list[dict[str, Any]]:
    def new_edges(trial: Mapping[str, Any]) -> set[str]:
        return {
            structural.edge_key(structural.normalize_edge(edge))
            for edge in trial.get("edge_list", [])
        } - current_legal_edges

    ordered = sorted(
        trials,
        key=lambda trial: (
            -len(new_edges(trial)),
            -int(trial.get("macro_max_assignable_edge_count", 0) or 0),
            str(trial.get("edge_set_hash", "")),
        ),
    )
    return [
        {
            "candidate_id": trial.get("candidate_id"),
            "edge_set_hash": trial.get("edge_set_hash"),
            "new_edge_coverage_count": len(new_edges(trial)),
            "macro_status": trial.get("macro_status"),
            "macro_max_assignable_edge_count": trial.get("macro_max_assignable_edge_count"),
        }
        for trial in ordered[:limit]
    ]


def best_quotient_profiles_by_macro_feasibility(trials: Sequence[Mapping[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    by_profile: dict[str, dict[str, Any]] = {}
    for trial in trials:
        profile = str(
            trial.get("quotient_profile")
            or trial.get("quotient_pair_count_profile")
            or trial.get("profile_assignment_id")
            or "UNKNOWN"
        )
        item = by_profile.setdefault(
            profile,
            {
                "quotient_profile": profile,
                "candidate_count": 0,
                "macro_feasible_count": 0,
                "best_macro_max_assignable_edge_count": 0,
                "average_macro_max_assignable_edge_count": 0.0,
                "_sum": 0,
            },
        )
        value = int(trial.get("macro_max_assignable_edge_count", 0) or 0)
        item["candidate_count"] += 1
        item["_sum"] += value
        item["best_macro_max_assignable_edge_count"] = max(item["best_macro_max_assignable_edge_count"], value)
        if classify_macro_result(trial) == "macro_feasible":
            item["macro_feasible_count"] += 1
    result = []
    for item in by_profile.values():
        item["average_macro_max_assignable_edge_count"] = item["_sum"] / item["candidate_count"] if item["candidate_count"] else 0.0
        item.pop("_sum", None)
        result.append(item)
    result.sort(key=lambda item: (-item["macro_feasible_count"], -item["best_macro_max_assignable_edge_count"], item["quotient_profile"]))
    return result[:limit]


def _recommend_next_action(classifications: Counter[str], relaxation_histogram: Counter[str]) -> str:
    if classifications["macro_feasible"] or classifications["macro_near_feasible"]:
        return "Route macro-feasible and near-feasible candidates only."
    if relaxation_histogram.get("SK3: skeleton_palette_too_small", 0) or relaxation_histogram.get("SK4: outer_or_perimeter_skeletons_missing", 0):
        return "Expand skeleton palette before detailed routing."
    return "Use body-skeleton macro infeasibility as a structural filter before searching more layers."


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_jsonl_handle(handle: Any, record: Mapping[str, Any]) -> None:
    handle.write(json.dumps(record, sort_keys=True) + "\n")
    handle.flush()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan planar structural candidates with the macro body-skeleton oracle.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--route-feasible", action="store_true")
    parser.add_argument("--max-skeletons-per-edge", type=int, default=20)
    parser.add_argument("--planar-candidates-file", type=Path, default=DEFAULT_PLANAR_CANDIDATES)
    parser.add_argument("--use-actual-derived-palette", action="store_true")
    parser.add_argument("--actual-derived-template-file", type=Path, default=DEFAULT_ACTUAL_DERIVED_TEMPLATE_FILE)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_scan(
        planar_candidates_file=args.planar_candidates_file,
        output_dir=args.output_dir,
        quick=args.quick,
        max_candidates=args.max_candidates,
        sample_size=args.sample_size,
        route_feasible=args.route_feasible,
        max_skeletons_per_edge=args.max_skeletons_per_edge,
        use_actual_derived_palette=args.use_actual_derived_palette,
        actual_derived_template_file=args.actual_derived_template_file,
    )


if __name__ == "__main__":
    main()
