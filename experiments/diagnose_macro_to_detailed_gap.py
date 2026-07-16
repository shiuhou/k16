from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import route_actual_derived_macro_feasible_candidates as macro_routing  # noqa: E402
from experiments import route_planar_structural_candidates as structural  # noqa: E402
from k16_router import body_skeleton_assignment as assignment  # noqa: E402
from k16_router import macro_to_detailed as gap  # noqa: E402
from k16_router.cpsat_router import solve_route_options  # noqa: E402
from k16_router.problem import GRID_COORDS  # noqa: E402

DEFAULT_ROUTING_TRIALS = ROOT / "outputs/legal_layer_pool/actual_derived_macro_routing_compact_v2/routing_trials.jsonl"
DEFAULT_CONSISTENCY = ROOT / "outputs/legal_layer_pool/actual_derived_macro_routing_compact_v2/skeleton_consistency.jsonl"
DEFAULT_FAILED = ROOT / "outputs/legal_layer_pool/actual_derived_macro_routing_compact_v2/failed_layers.jsonl"
DEFAULT_MACRO = ROOT / "outputs/legal_layer_pool/body_skeleton_scan_actual_derived_full/macro_feasible_candidates.jsonl"
# The macro-feasible scan that produced the current selected assignments used this
# existing palette.  A caller may still supply a newer version explicitly.
DEFAULT_TEMPLATES = ROOT / "outputs/legal_layer_pool/body_skeleton_templates/actual_derived_templates.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs/legal_layer_pool/macro_to_detailed_gap_v2"


def run_diagnosis(
    *,
    routing_trials_file: str | Path = DEFAULT_ROUTING_TRIALS,
    consistency_file: str | Path = DEFAULT_CONSISTENCY,
    failed_layers_file: str | Path = DEFAULT_FAILED,
    macro_feasible_file: str | Path = DEFAULT_MACRO,
    template_file: str | Path = DEFAULT_TEMPLATES,
    output_dir: str | Path = DEFAULT_OUTPUT,
    max_candidates: int = 5,
    max_alternative_assignments: int = 8,
    connector_time_limit_seconds: float = 5.0,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "fidelity": output / "resource_leakage.jsonl",
        "zones": output / "zone_conflicts.jsonl",
        "alternatives": output / "alternative_assignments.jsonl",
        "assignment_trials": output / "assignment_trials.jsonl",
        "legal": output / "legal_layers.jsonl",
        "summary": output / "summary.json",
    }
    for path in paths.values():
        path.write_text("", encoding="utf-8")

    routing_trials = read_jsonl(routing_trials_file)
    consistency = read_jsonl(consistency_file)
    failed = read_jsonl(failed_layers_file)
    macro_records = read_jsonl(macro_feasible_file)
    macro_by_identity = _records_by_identity(macro_records)
    consistency_by_identity = _records_by_identity(consistency)
    trial_records = _select_trial_records(routing_trials, max_candidates=max_candidates)
    config = macro_routing.build_actual_derived_routing_config(
        time_limit_per_layer=30.0,
        max_routes_per_edge=200,
        template_file=template_file,
        skeleton_constrained_routing=True,
    )

    fidelity_rows: list[dict[str, Any]] = []
    zone_rows: list[dict[str, Any]] = []
    diagnoses: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    alternative_generation_rows: list[dict[str, Any]] = []
    legal_rows: list[dict[str, Any]] = []
    alternative_candidates = _alternative_candidate_selection(trial_records)

    for trial in trial_records:
        candidate = _candidate_for_trial(trial, macro_by_identity)
        if not candidate:
            continue
        analyzed = analyze_candidate(
            candidate,
            trial,
            config,
            connector_time_limit_seconds=connector_time_limit_seconds,
        )
        diagnoses.append(analyzed["diagnosis"])
        fidelity_rows.extend(analyzed["fidelity_rows"])
        zone_rows.extend(analyzed["zone_rows"])

        if _candidate_identity(candidate) not in alternative_candidates:
            continue
        generation, alternatives, trials_for_assignments, legal_for_assignments = test_alternative_assignments(
            candidate,
            config,
            max_assignments=max_alternative_assignments,
            connector_time_limit_seconds=connector_time_limit_seconds,
        )
        assignment_rows.extend(trials_for_assignments)
        alternative_generation_rows.append(generation)
        legal_rows.extend(legal_for_assignments)
        _append_many(
            paths["alternatives"],
            [generation, *[{"candidate_id": candidate.get("candidate_id"), **alternative} for alternative in alternatives]],
        )

    _append_many(paths["fidelity"], fidelity_rows)
    _append_many(paths["zones"], zone_rows)
    _append_many(paths["assignment_trials"], assignment_rows)
    _append_many(paths["legal"], legal_rows)
    summary = build_summary(
        trial_records=trial_records,
        diagnoses=diagnoses,
        fidelity_rows=fidelity_rows,
        zone_rows=zone_rows,
        assignment_rows=assignment_rows,
        legal_rows=legal_rows,
        alternative_generation_rows=alternative_generation_rows,
        failed_record_count=len(failed),
        max_alternative_assignments=max_alternative_assignments,
    )
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def analyze_candidate(
    candidate: Mapping[str, Any],
    existing_trial: Mapping[str, Any],
    config: Any,
    *,
    connector_time_limit_seconds: float,
) -> dict[str, Any]:
    preparation = macro_routing.prepare_skeleton_constrained_route_options(candidate, GRID_COORDS, config)
    selected = macro_routing.selected_skeleton_override_by_edge(candidate)
    selected_core_vertices = {
        edge: gap.skeleton_resources(skeleton)[0]
        for edge, skeleton in selected.items()
    }
    all_core_vertices = set().union(*selected_core_vertices.values()) if selected_core_vertices else set()
    fidelity_rows: list[dict[str, Any]] = []
    for edge, options in preparation.route_options_by_edge.items():
        skeleton = selected.get(edge)
        if skeleton is None:
            continue
        other_core = all_core_vertices - selected_core_vertices.get(edge, set())
        for index, option in enumerate(options):
            row = gap.route_zone_record(edge, option, skeleton, GRID_COORDS, other_selected_skeleton_vertices=other_core)
            row.update(
                {
                    "candidate_id": candidate.get("candidate_id"),
                    "edge": list(edge),
                    "route_option_index": index,
                    "selected_skeleton_id": skeleton.get("skeleton_id"),
                    "route_family": getattr(option, "route_family", ""),
                }
            )
            fidelity_rows.append(row)
    zone_rows = [
        {"candidate_id": candidate.get("candidate_id"), **row}
        for row in gap.zone_conflicts(selected, preparation.route_options_by_edge, GRID_COORDS)
    ]
    core = gap.solve_skeleton_core_only(selected)
    connector = gap.solve_connector_extension(
        selected,
        preparation.route_options_by_edge,
        GRID_COORDS,
        time_limit_seconds=connector_time_limit_seconds,
    )
    connector_without_cross_zone = gap.solve_connector_extension(
        selected,
        preparation.route_options_by_edge,
        GRID_COORDS,
        time_limit_seconds=connector_time_limit_seconds,
        enforce_cross_zone_core_conflicts=False,
    )
    diagnosis = classify_diagnosis(core, connector, connector_without_cross_zone, existing_trial, fidelity_rows)
    diagnosis.update(
        {
            "candidate_id": candidate.get("candidate_id"),
            "edge_set_hash": candidate.get("edge_set_hash"),
            "skeleton_core_only_status": core["status"],
            "connector_extension_status": connector["connector_extension_status"],
            "connector_extension_max_assignable_edge_count": connector["connector_extension_max_assignable_edge_count"],
            "connector_unassigned_edges": connector["connector_unassigned_edges"],
            "top_connector_blocking_vertices": connector["top_connector_blocking_vertices"],
            "connector_without_cross_zone_status": connector_without_cross_zone["connector_extension_status"],
            "full_detailed_status": existing_trial.get("cpsat_status"),
            "preparation_ready": preparation.skeleton_consistency_ready,
        }
    )
    return {"fidelity_rows": fidelity_rows, "zone_rows": zone_rows, "diagnosis": diagnosis}


def test_alternative_assignments(
    candidate: Mapping[str, Any],
    config: Any,
    *,
    max_assignments: int,
    connector_time_limit_seconds: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    edges = [structural.normalize_edge(edge) for edge in candidate.get("edge_list", [])]
    template_path = Path(str(getattr(config, "actual_derived_template_file", "") or ""))
    generation_base = {
        "candidate_id": candidate.get("candidate_id"),
        "top_k_requested": max_assignments,
        "alternative_assignment_generation_attempted": True,
        "template_file": str(template_path),
    }
    if not template_path.exists():
        return (
            {
                **generation_base,
                "alternative_assignment_generation_status": "SKELETON_POOL_NOT_LOADED",
                "alternative_assignment_failure_reason": "SKELETON_POOL_NOT_LOADED",
                "skeleton_pool_edge_count": 0,
                "skeleton_pool_total_count": 0,
                "edges_with_single_skeleton_only": [],
                "edges_with_multiple_skeletons": [],
                "top_k_generated": 0,
            },
            [],
            [],
            [],
        )
    body_config = assignment.BodySkeletonAssignmentConfig(
        max_skeletons_per_edge=int(getattr(config, "max_skeletons_per_edge", 60) or 60),
        enable_actual_derived_skeleton_palette=True,
        actual_derived_template_file=str(getattr(config, "actual_derived_template_file", "")),
        max_actual_derived_skeletons_per_edge=int(getattr(config, "max_actual_derived_skeletons_per_edge", 200) or 200),
        preserve_actual_derived_skeletons_in_selection=True,
        enable_skeleton_constrained_routing=True,
        cpsat_time_limit_seconds=2.0,
        max_alternative_macro_assignments=max_assignments,
    )
    skeletons = assignment.generate_body_skeletons_for_layer(
        edges,
        GRID_COORDS,
        max_skeletons_per_edge=body_config.max_skeletons_per_edge,
        config=body_config,
    )
    skeletons = assignment.include_selected_macro_skeletons_in_pool(
        skeletons,
        candidate.get("selected_skeletons", []) or [],
    )
    top_k_result = assignment.enumerate_top_k_body_skeleton_assignments(
        edges,
        skeletons,
        body_config,
        max_assignments=max_assignments,
    )
    alternatives = list(top_k_result["assignments"])
    generation = {
        **generation_base,
        "alternative_assignment_generation_status": top_k_result["status"],
        "alternative_assignment_failure_reason": top_k_result.get("alternative_assignment_failure_reason", ""),
        "skeleton_pool_edge_count": top_k_result["skeleton_pool_edge_count"],
        "skeleton_pool_total_count": top_k_result["skeleton_pool_total_count"],
        "edges_with_single_skeleton_only": top_k_result["edges_with_single_skeleton_only"],
        "edges_with_multiple_skeletons": top_k_result["edges_with_multiple_skeletons"],
        "top_k_generated": top_k_result["top_k_generated"],
    }
    rows: list[dict[str, Any]] = []
    legal_rows: list[dict[str, Any]] = []
    for alternative in alternatives:
        alternative_candidate = dict(candidate, selected_skeletons=alternative["selected_skeletons"])
        selected = macro_routing.selected_skeleton_override_by_edge(alternative_candidate)
        exact_config = _envelope_config(config, "EXACT_CORE", radius=0)
        radius1_config = _envelope_config(config, "RADIUS_1_ENVELOPE", radius=1)
        exact_preparation = macro_routing.prepare_skeleton_constrained_route_options(alternative_candidate, GRID_COORDS, exact_config)
        exact_connector = gap.solve_connector_extension(
            selected, exact_preparation.route_options_by_edge, GRID_COORDS, time_limit_seconds=connector_time_limit_seconds
        )
        radius1_preparation = None
        radius1_connector = None
        chosen_preparation = exact_preparation
        chosen_connector = exact_connector
        chosen_policy = "EXACT_CORE"
        if exact_connector["connector_extension_status"] not in {"OPTIMAL", "FEASIBLE"}:
            radius1_preparation = macro_routing.prepare_skeleton_constrained_route_options(alternative_candidate, GRID_COORDS, radius1_config)
            radius1_connector = gap.solve_connector_extension(
                selected, radius1_preparation.route_options_by_edge, GRID_COORDS, time_limit_seconds=connector_time_limit_seconds
            )
            chosen_preparation = radius1_preparation
            chosen_connector = radius1_connector
            chosen_policy = "RADIUS_1_ENVELOPE"
        exact_signatures = _connector_signatures(selected, exact_preparation, "EXACT_CORE")
        radius1_signatures = _connector_signatures(selected, radius1_preparation, "RADIUS_1_ENVELOPE") if radius1_preparation else []
        row = {
            "candidate_id": candidate.get("candidate_id"),
            **alternative,
            "skeleton_consistency_ready": chosen_preparation.skeleton_consistency_ready,
            "exact_core_connector_extension_status": exact_connector["connector_extension_status"],
            "radius1_connector_extension_status": radius1_connector["connector_extension_status"] if radius1_connector else "SKIPPED_EXACT_CORE_FEASIBLE",
            "connector_policy_tested": chosen_policy,
            "connector_extension_status": chosen_connector["connector_extension_status"],
            "connector_extension_max_assignable_edge_count": chosen_connector["connector_extension_max_assignable_edge_count"],
            "top_connector_blocking_vertices": chosen_connector["top_connector_blocking_vertices"],
            "top_cross_zone_blocking_vertices": chosen_connector["top_cross_zone_blocking_vertices"],
            "selected_connector_options": chosen_connector["selected_connector_options"],
            "exact_core_connector_options": exact_signatures,
            "radius1_connector_options": radius1_signatures,
            "exact_core_leaking_route_candidate_count": sum(1 for signature in exact_signatures if not signature["envelope_compliant"]),
            "radius1_leaking_route_candidate_count": sum(1 for signature in radius1_signatures if not signature["envelope_compliant"]),
            "full_detailed_tested": False,
            "full_detailed_status": "SKIPPED_CONNECTOR_EXTENSION_INFEASIBLE",
            "strict_verify_is_legal": False,
        }
        if chosen_preparation.skeleton_consistency_ready and chosen_connector["connector_extension_status"] in {"OPTIMAL", "FEASIBLE"}:
            started = perf_counter()
            detailed = solve_route_options(
                edges,
                chosen_preparation.route_options_by_edge,
                _envelope_config(config, chosen_policy, radius=0 if chosen_policy == "EXACT_CORE" else 1),
                terminal_boxes=chosen_preparation.terminal_boxes,
                coords=GRID_COORDS,
                include_failure_diagnostics=True,
            )
            row.update(
                {
                    "full_detailed_tested": True,
                    "full_detailed_status": detailed.get("status"),
                    "strict_verify_is_legal": bool(detailed.get("verify_report", {}).get("is_legal")),
                    "full_detailed_solve_time": perf_counter() - started,
                }
            )
            if row["strict_verify_is_legal"]:
                legal_rows.append({**alternative_candidate, **row, "selected_routes": detailed.get("selected_routes", [])})
        rows.append(row)
    return generation, alternatives, rows, legal_rows


def _connector_signatures(
    selected: Mapping[tuple[int, int], Mapping[str, Any]],
    preparation: Any | None,
    policy: str,
    *,
    per_edge_limit: int = 20,
) -> list[dict[str, Any]]:
    if preparation is None:
        return []
    signatures: list[dict[str, Any]] = []
    for edge, options in preparation.route_options_by_edge.items():
        skeleton = selected.get(edge)
        if skeleton is None:
            continue
        envelope = gap.build_skeleton_envelope(skeleton, edge, GRID_COORDS, policy=policy)
        for index, option in enumerate(options[:per_edge_limit]):
            signatures.append(gap.connector_option_signature(edge, option, skeleton, GRID_COORDS, index, envelope))
    return signatures


def classify_diagnosis(
    core: Mapping[str, Any],
    connector: Mapping[str, Any],
    connector_without_cross_zone: Mapping[str, Any],
    existing_trial: Mapping[str, Any],
    fidelity_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    leakage = sum(1 for row in fidelity_rows if row.get("extra_body_vertices_outside_macro") or row.get("extra_body_edges_outside_macro"))
    if core.get("status") not in {"OPTIMAL", "FEASIBLE"}:
        code = "M2D0: MACRO_ASSIGNMENT_OR_RESOURCE_EXTRACTION_INCONSISTENT"
    elif connector.get("connector_extension_status") not in {"OPTIMAL", "FEASIBLE"} and connector_without_cross_zone.get("connector_extension_status") in {"OPTIMAL", "FEASIBLE"}:
        code = "M2D3: cross_zone_vertex_conflict"
    elif connector.get("connector_extension_status") not in {"OPTIMAL", "FEASIBLE"}:
        code = "M2D2: connector_extension_infeasible"
    elif existing_trial.get("cpsat_status") not in {"OPTIMAL", "FEASIBLE"}:
        code = "M2D4: full_detailed_conflict_after_feasible_extension"
    elif leakage:
        code = "M2D1: realization_resource_leakage"
    else:
        code = "OK"
    return {"diagnosis_type": code, "resource_leakage_edge_count": leakage}


def build_summary(
    *,
    trial_records: Sequence[Mapping[str, Any]],
    diagnoses: Sequence[Mapping[str, Any]],
    fidelity_rows: Sequence[Mapping[str, Any]],
    zone_rows: Sequence[Mapping[str, Any]],
    assignment_rows: Sequence[Mapping[str, Any]],
    legal_rows: Sequence[Mapping[str, Any]],
    alternative_generation_rows: Sequence[Mapping[str, Any]],
    failed_record_count: int,
    max_alternative_assignments: int,
) -> dict[str, Any]:
    assignment_connector_feasible = [row for row in assignment_rows if row.get("connector_extension_status") in {"OPTIMAL", "FEASIBLE"}]
    full_tested = [row for row in assignment_rows if row.get("full_detailed_tested")]
    diagnosis_hist = Counter(str(row.get("diagnosis_type")) for row in diagnoses)
    zone_hist = Counter(" × ".join(row.get("zone_pair", [])) for row in zone_rows)
    exact_feasible = [row for row in assignment_rows if row.get("exact_core_connector_extension_status") in {"OPTIMAL", "FEASIBLE"}]
    radius1_feasible = [row for row in assignment_rows if row.get("radius1_connector_extension_status") in {"OPTIMAL", "FEASIBLE"}]
    unique_leaking_edges = {
        tuple(row.get("edge", []))
        for row in fidelity_rows
        if row.get("extra_body_vertices_outside_macro") or row.get("extra_body_edges_outside_macro")
    }
    leaking_rows = [
        row for row in fidelity_rows if row.get("extra_body_vertices_outside_macro") or row.get("extra_body_edges_outside_macro")
    ]
    total_extra_vertices = sum(len(row.get("extra_body_vertices_outside_macro", [])) for row in fidelity_rows)
    total_extra_edges = sum(len(row.get("extra_body_edges_outside_macro", [])) for row in fidelity_rows)
    exact_leak_count = sum(int(row.get("exact_core_leaking_route_candidate_count", 0) or 0) for row in assignment_rows)
    radius1_leak_count = sum(int(row.get("radius1_leaking_route_candidate_count", 0) or 0) for row in assignment_rows)
    if legal_rows:
        recommendation = "M2D_ALT2: STRICT_LEGAL_LAYER_FOUND"
    elif alternative_generation_rows and not any(int(row.get("top_k_generated", 0) or 0) for row in alternative_generation_rows):
        recommendation = "ALT0: ALTERNATIVE_ASSIGNMENT_ENUMERATION_FAILED"
    elif assignment_rows and not assignment_connector_feasible:
        recommendation = "M2D_ALT3: MACRO_ASSIGNMENTS_NOT_CONNECTOR_AWARE; implement joint macro-skeleton + connector assignment CP-SAT."
    elif any(row.get("resource_leakage_edge_count", 0) for row in diagnoses):
        recommendation = "Constrain skeleton realizations to exact/enveloped macro resources."
    else:
        recommendation = "Review connector/core cross-zone conflicts before changing route families."
    return {
        "diagnosed_candidate_count": len(trial_records),
        "alternative_assignment_candidate_count": len(alternative_generation_rows),
        "max_alternative_macro_assignments": max_alternative_assignments,
        "top_k_requested": max_alternative_assignments,
        "total_macro_assignments_generated": sum(int(row.get("top_k_generated", 0) or 0) for row in alternative_generation_rows),
        "total_macro_assignments_tested": len(assignment_rows),
        "candidates_with_multiple_assignments": sum(1 for row in alternative_generation_rows if int(row.get("top_k_generated", 0) or 0) > 1),
        "skeleton_core_feasible_count": sum(1 for row in diagnoses if row.get("skeleton_core_only_status") in {"OPTIMAL", "FEASIBLE"}),
        "connector_extension_feasible_count": sum(1 for row in diagnoses if row.get("connector_extension_status") in {"OPTIMAL", "FEASIBLE"}),
        "connector_extension_infeasible_count": sum(1 for row in diagnoses if row.get("connector_extension_status") not in {"OPTIMAL", "FEASIBLE"}),
        "full_detailed_tested_count": len(full_tested),
        "full_detailed_feasible_count": sum(1 for row in full_tested if row.get("full_detailed_status") in {"OPTIMAL", "FEASIBLE"}),
        "strict_legal_count": len(legal_rows),
        "exact_core_connector_feasible_count": len(exact_feasible),
        "radius1_connector_feasible_count": len(radius1_feasible),
        "unique_graph_edges_with_resource_leakage": len(unique_leaking_edges),
        "leaking_route_candidate_count": len(leaking_rows),
        "total_extra_body_vertex_occurrences": total_extra_vertices,
        "total_extra_body_edge_occurrences": total_extra_edges,
        "average_extra_body_vertices_per_leaking_route": total_extra_vertices / len(leaking_rows) if leaking_rows else 0.0,
        "average_extra_body_edges_per_leaking_route": total_extra_edges / len(leaking_rows) if leaking_rows else 0.0,
        "resource_leakage_edge_count": len(leaking_rows),
        "resource_leakage_edge_count_deprecated": True,
        "leakage_reduction_after_envelope": {
            "baseline_leaking_route_candidate_count": len(leaking_rows),
            "exact_core_leaking_route_candidate_count": exact_leak_count,
            "radius1_leaking_route_candidate_count": radius1_leak_count,
            "exact_core_reduction": len(leaking_rows) - exact_leak_count,
            "radius1_reduction": len(leaking_rows) - radius1_leak_count,
        },
        "conflict_zone_pair_histogram": dict(zone_hist),
        "diagnosis_type_histogram": dict(diagnosis_hist),
        "best_assignment_by_connector_feasibility": _best_assignment(assignment_connector_feasible),
        "best_assignment_by_full_detailed_status": _best_assignment(full_tested),
        "main_bottleneck_conclusion": _main_bottleneck_conclusion(diagnoses, alternative_generation_rows, assignment_rows),
        "failed_layer_record_count": failed_record_count,
        "recommended_next_action": recommendation,
    }


def _envelope_config(config: Any, policy: str, *, radius: int) -> Any:
    return replace(
        config,
        skeleton_envelope_policy=policy,
        skeleton_envelope_radius=radius,
        reject_body_resource_leakage=True,
        preserve_envelope_compliant_candidates_in_pruning=True,
    )


def _main_bottleneck_conclusion(
    diagnoses: Sequence[Mapping[str, Any]],
    generation_rows: Sequence[Mapping[str, Any]],
    assignment_rows: Sequence[Mapping[str, Any]],
) -> str:
    if generation_rows and not any(int(row.get("top_k_generated", 0) or 0) for row in generation_rows):
        return "ALT0: ALTERNATIVE_ASSIGNMENT_ENUMERATION_FAILED"
    if assignment_rows and not any(row.get("connector_extension_status") in {"OPTIMAL", "FEASIBLE"} for row in assignment_rows):
        return "ALT1: MACRO_ASSIGNMENTS_NOT_CONNECTOR_AWARE"
    if any(row.get("diagnosis_type") == "M2D3: cross_zone_vertex_conflict" for row in diagnoses):
        return "M2D3: cross_zone_vertex_conflict"
    return "M2D2: connector_extension_infeasible"


def _candidate_for_trial(trial: Mapping[str, Any], macro_by_identity: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    source = macro_by_identity.get(_candidate_identity(trial))
    if source is None:
        source = trial
    candidate = dict(source)
    if not candidate.get("selected_skeletons"):
        candidate["selected_skeletons"] = trial.get("selected_macro_skeletons", [])
    return candidate if candidate.get("edge_list") else None


def _records_by_identity(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {_candidate_identity(record): record for record in records if _candidate_identity(record)}


def _candidate_identity(record: Mapping[str, Any]) -> str:
    if record.get("edge_set_hash"):
        return f"hash:{record['edge_set_hash']}"
    if record.get("candidate_id") is not None:
        return f"id:{record['candidate_id']}"
    return ""


def _select_trial_records(records: Sequence[Mapping[str, Any]], *, max_candidates: int) -> list[dict[str, Any]]:
    return [dict(record) for record in records[: max(0, max_candidates)]]


def _alternative_candidate_selection(records: Sequence[Mapping[str, Any]]) -> set[str]:
    if not records:
        return set()
    ordered = sorted(records, key=lambda row: (int(row.get("macro_objective_score", 10**9) or 10**9), str(row.get("edge_set_hash", ""))))
    selected = [records[0]]
    for record in ordered:
        if _candidate_identity(record) != _candidate_identity(selected[0]):
            selected.append(record)
            break
    return {_candidate_identity(record) for record in selected}


def _best_assignment(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    best = sorted(rows, key=lambda row: (-int(row.get("connector_extension_max_assignable_edge_count", 0) or 0), int(row.get("macro_objective_score", 10**9) or 10**9)))[0]
    return {
        "candidate_id": best.get("candidate_id"),
        "assignment_id": best.get("assignment_id"),
        "selected_skeleton_map_hash": best.get("selected_skeleton_map_hash"),
        "connector_extension_status": best.get("connector_extension_status"),
        "full_detailed_status": best.get("full_detailed_status"),
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    return [json.loads(line) for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_many(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if rows:
        with path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose macro skeleton to detailed strict-routing gaps.")
    parser.add_argument("--routing-trials-file", type=Path, default=DEFAULT_ROUTING_TRIALS)
    parser.add_argument("--consistency-file", type=Path, default=DEFAULT_CONSISTENCY)
    parser.add_argument("--failed-layers-file", type=Path, default=DEFAULT_FAILED)
    parser.add_argument("--macro-feasible-file", type=Path, default=DEFAULT_MACRO)
    parser.add_argument("--template-file", type=Path, default=DEFAULT_TEMPLATES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--max-alternative-assignments", type=int, default=8)
    parser.add_argument("--connector-time-limit-seconds", type=float, default=5.0)
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    parsed = args or parse_args()
    return run_diagnosis(
        routing_trials_file=parsed.routing_trials_file,
        consistency_file=parsed.consistency_file,
        failed_layers_file=parsed.failed_layers_file,
        macro_feasible_file=parsed.macro_feasible_file,
        template_file=parsed.template_file,
        output_dir=parsed.output_dir,
        max_candidates=int(parsed.max_candidates),
        max_alternative_assignments=int(parsed.max_alternative_assignments),
        connector_time_limit_seconds=float(parsed.connector_time_limit_seconds),
    )


if __name__ == "__main__":
    main()
